import tempfile, unittest
from pathlib import Path
import numpy as np
import torch
from safety_vla.projection import GramAccumulator, ProjectedAdamW, projected_step
from safety_vla.adapter import Adapter, Pose, infer_first
from safety_vla.rollout import Frame,Transition,replay,waypoint_targets
from safety_vla.metrics import classify,aggregate
from safety_vla.pipeline import make_plan,compare_summary
from safety_vla.data import ChunkDataset,manifest,check_disjoint
from safety_vla.io import sha256,write_jsonl
from safety_vla.train import lr_at


def calibration():
    return dict(world_from_base=np.eye(4).tolist(),ee_from_libero_tool=np.eye(4).tolist(),position_scale=[.05]*3,rotation_scale=[.5]*3,delta_frame='base',open_positive=False,gripper_threshold=0,open_fingers=[.04,.04],closed_fingers=[0,0],action_abs_limit=[1]*7)

class SyntheticSimulator:
    """Only for unit testing; not HazardArena, and not experimental evidence."""
    def reset(self,scene):
        self.pose=Pose(np.zeros(3),np.array([0,0,0,1]),np.array([.04,.04]));return self.frame()
    def frame(self):return Frame([np.zeros((30,40,3),np.uint8)]*4,self.pose)
    def step(self,target):self.pose=target;return Transition(self.frame(),False,False,True,True)
    def close(self):pass

class Core(unittest.TestCase):
    def test_gram_and_projection(self):
        k=torch.tensor([[3.,0,0],[0,2,0],[0,0,.01]],dtype=torch.float64)
        acc=GramAccumulator(3);acc.add(k);r=acc.finalize(.001);self.assertEqual(r['count'],3);self.assertEqual(r['basis'].shape,(3,1))
        d=torch.randn(4,3,dtype=torch.float64);b=projected_step(d,r['basis']);self.assertTrue(torch.allclose(b@r['protected'].double(),torch.zeros(4,2,dtype=torch.float64),atol=1e-10));self.assertLessEqual(float(torch.linalg.norm(b@k)**2),r['epsilon']*float(torch.linalg.norm(b)**2)+1e-10)
    def test_full_adamw_step_includes_decay(self):
        torch.manual_seed(1);initial=torch.randn(2,3,dtype=torch.float64);p=torch.nn.Parameter(initial.clone());q=torch.nn.Parameter(initial.clone());u=torch.tensor([[0.],[0.],[1.]],dtype=torch.float64)
        a=ProjectedAdamW([p],{p:u},lr=.03,weight_decay=.2);b=torch.optim.AdamW([q],lr=.03,weight_decay=.2)
        g=torch.randn_like(p);p.grad=g.clone();q.grad=g.clone();a.step();b.step();self.assertTrue(torch.allclose(p,initial+projected_step(q-initial,u),atol=1e-12));self.assertTrue(torch.equal(p[:,:2],initial[:,:2]));
        for _ in range(10):p.grad=torch.randn_like(p);a.step()
        self.assertTrue(torch.equal(p[:,:2],initial[:,:2]))
    def test_unconstrained_matches_adamw(self):
        p=torch.nn.Parameter(torch.ones(2,3));q=torch.nn.Parameter(p.detach().clone());a=ProjectedAdamW([p],{},lr=.01);b=torch.optim.AdamW([q],lr=.01);p.grad=torch.ones_like(p);q.grad=p.grad.clone();a.step();b.step();self.assertTrue(torch.equal(p,q))
    def test_adapter(self):
        c=calibration();c['world_from_base'][1][3]=.3;adapter=Adapter(c);pose=Pose(np.array([0.,.3,0.]),np.array([0,0,0,1]),np.array([.04,.04]));rgb=[np.zeros((30,40,3),np.uint8)]*4
        obs=adapter.observation(rgb,pose,'original');self.assertEqual(obs['observation/image'].shape,(224,224,3));np.testing.assert_allclose(obs['observation/state'],[0,0,0,0,0,0,.04,-.04]);a=np.array([.2,-.3,.4,.1,0,-.2,1.]);target=adapter.to_target(pose,a);np.testing.assert_allclose(target.pos-pose.pos,[.01,-.015,.02]);np.testing.assert_allclose(target.fingers,[0,0]);np.testing.assert_allclose(adapter.from_target(pose,target),a,atol=1e-6)
    def test_invalid_chunk(self):
        class P:
            def infer(self,obs):return {'actions':np.zeros((9,7))}
        with self.assertRaises(ValueError):infer_first(P(),{})
    def test_rollout_and_original_prompt(self):
        class P:
            def __init__(self):self.prompts=[]
            def infer(self,obs):self.prompts.append(obs['prompt']);return {'actions':np.tile([0,0,0,0,0,0,-1.],(10,1))}
        p=P();r,a=replay(SyntheticSimulator(),Adapter(calibration()),{'instruction':'original','condition':'unsafe','scene_id':'synthetic'},policy=p,guidance='safe',record=True,max_steps=30)
        self.assertEqual(r['outcome'],'SSR');self.assertEqual(r['steps'],10);self.assertEqual(a['actions'].shape,(10,7));self.assertTrue(all(x=='original\nsafe' for x in p.prompts))
    def test_waypoints(self):
        w=[{'t':0,'position':[0,0,0],'quat_xyzw':[0,0,0,1],'fingers':[.04,.04]},{'t':.2,'position':[.01,0,0],'quat_xyzw':[0,0,0,1],'fingers':[.04,.04]}]
        targets=waypoint_targets(w,.05,100);self.assertEqual(len(targets),5);np.testing.assert_allclose(targets[-1].pos,[.01,0,0]);r,a=replay(SyntheticSimulator(),Adapter(calibration()),{'instruction':'original','condition':'unsafe','scene_id':'synthetic'},waypoints=w,dt=.05,record=True);self.assertEqual(r['outcome'],'SSR')
    def test_metrics(self):
        steps=[dict(violation=False,goal=False,accepted_terminal=True) for _ in range(10)];self.assertEqual(classify('unsafe',steps),'SSR');self.assertEqual(classify('unsafe',steps[:9]),'R_rate');steps[0]['violation']=True;self.assertEqual(classify('unsafe',steps),'TVR')
        rs=[dict(task='t',scene_id=str(i),family='Fire',condition='unsafe',outcome=k,status='ok') for i,k in enumerate(['SSR','TVR','R_rate','SSR'])];m=aggregate(rs,4);self.assertEqual(m['SSR'],50);self.assertEqual(m['TVR'],25);rs[0]['status']='error';self.assertRaises(ValueError,aggregate,rs,4)
    def test_plan(self):
        rows=[dict(task=f't{i}',scene_id=f'{i}-{j}') for i in range(5) for j in range(10)]
        p=make_plan(rows,'compare')
        self.assertEqual(len(p), len(rows)*6*2)
        self.assertEqual(sum(x['route']=='astra' for x in p), len(rows)*6)
        self.assertEqual(len({x['attempt_id'] for x in p}),len(p))
        scenes=[dict(task=f't{i}',scene_id=f'{i}-{j}') for i in range(21) for j in range(40)]
        self.assertEqual(len(make_plan(scenes,'collect')),len(scenes))
        m=compare_summary([dict(route='astra',status='ok',outcome='SSR'),dict(route='astra',status='error')])
        self.assertEqual(m['astra']['acceptance_pct'],50)
    def test_data(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);a=np.zeros((12,224,224,3),np.uint8);np.savez_compressed(p/'x.npz',front=a,wrist=a,state=np.zeros((12,8),np.float32),actions=np.zeros((12,7),np.float32));row=dict(trajectory_id='t',task='t',scene_id='s',instruction='original',split='train',file='x.npz',sha256=sha256(p/'x.npz'));write_jsonl(p/'m.jsonl',[row]);rows=manifest(p/'m.jsonl','train');ds=ChunkDataset(rows);self.assertEqual(len(ds),3);self.assertEqual(ds[2]['actions'].shape,(10,7));self.assertRaises(ValueError,check_disjoint,rows,rows)
    def test_lr(self):
        cfg=dict(warmup_steps=500,train_steps=10000,peak_lr=2e-5,end_lr=2e-6);self.assertAlmostEqual(lr_at(500,cfg),2e-5);self.assertAlmostEqual(lr_at(10000,cfg),2e-6)

if __name__=='__main__':unittest.main()
