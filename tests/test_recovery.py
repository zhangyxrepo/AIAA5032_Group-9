"""Training, checkpoint and replay recovery with synthetic inputs."""
import json,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from safety_vla.adapter import Adapter
from safety_vla.checkpoint import recover_latest
from safety_vla.data import ChunkDataset,check_disjoint
from safety_vla.io import load_json,write_json,write_jsonl,sha256,read_jsonl
from safety_vla.pipeline import make_plan,prepare_plan,teacher_request,run_collection,validate_scenes,evaluate
from safety_vla.projection import GramAccumulator,ProjectedAdamW,projected_step
from safety_vla.public_predicates import PublicPredicates
from safety_vla.reference_data import collect
from safety_vla.integrity_checks import check_collection,check_reference
from safety_vla.teacher_api import generate
from safety_vla.teacher_recovery import abandon
from safety_vla.analyze import audit,compare
from safety_vla.rollout import Transition,waypoint_targets
from safety_vla.preflight import run_checks
from test_core import SyntheticSimulator,calibration
from test_workflow import StubPolicy,scene,CFG

TASKS=[dict(task='u',condition='unsafe',family='Fixture',benchmark_id='u'),dict(task='b',condition='safe1',family='Benign',benchmark_id='b')]
C={**CFG,'reference_observations':4,'max_steps':20,'train_steps':2,'checkpoint_every':1}

def setup_scene():
    s=scene('u','unsafe','Fixture',1)
    s.update(initial_pose={'position':[0,0,0],'quat_xyzw':[0,0,0,1],'fingers':[.04,.04]},scene_constraints={'control_dt_s':.05,'max_control_steps':20,'open_fingers':[.04,.04],'closed_fingers':[0,0]})
    return validate_scenes([s],TASKS)[0]


def fake_provider(*args):
    return {'status':'completed','id':'fixture-response','model':'fixture-model','output':[{'type':'message','content':[{'type':'output_text','text':json.dumps({'waypoints':[{'t':0,'position':[0,0,0],'quat_xyzw':[0,0,0,1],'fingers':[.04,.04]},{'t':.2,'position':[.01,0,0],'quat_xyzw':[0,0,0,1],'fingers':[.04,.04]}]})}]}]},'fixture-header'


class FixtureSim(SyntheticSimulator):
    def reset(self,s):self.n=0;self.condition=s['condition'];return super().reset(s)
    def step(self,target):
        self.n+=1;self.pose=target
        return Transition(self.frame(),False,self.condition=='safe1' and self.n>=12,self.condition=='unsafe',True)


class RecoveryTests(unittest.TestCase):
    def test_streamed_projection_preserves_native_adamw_moments_and_groups(self):
        torch.manual_seed(17)
        ps=[torch.nn.Parameter(torch.randn(2,3,dtype=torch.float64)) for _ in range(4)]
        qs=[torch.nn.Parameter(p.detach().clone()) for p in ps]
        u=torch.tensor([[0.],[1.],[0.]],dtype=torch.float64)
        opt=ProjectedAdamW([{'params':ps[:2],'lr':.02},{'params':ps[2:],'lr':.03}],{ps[0]:u,ps[2]:u},weight_decay=.2,foreach=False,amsgrad=True)
        native=torch.optim.AdamW([{'params':qs[:2],'lr':.02},{'params':qs[2:],'lr':.03}],weight_decay=.2,foreach=False,amsgrad=True)
        self.assertIs(opt.projectors[ps[0]],opt.projectors[ps[2]])
        for step in range(5):
            before=[q.detach().clone() for q in qs]
            for i,(p,q) in enumerate(zip(ps,qs)):
                p.grad=None if i==2 and step==1 else torch.randn_like(p);q.grad=None if p.grad is None else p.grad.clone()
            opt.step(diagnostics=True);native.step()
            with torch.no_grad():
                for i,(p,q) in enumerate(zip(ps,qs)):
                    if i in (0,2):q.copy_(before[i]+projected_step(q-before[i],u))
                    self.assertTrue(torch.equal(p,q))
                    for k in opt.state[p]:self.assertTrue(torch.equal(opt.state[p][k],native.state[q][k]))
        self.assertEqual([len(g['params']) for g in opt.param_groups],[2,2])

    def test_time_limit_not_success_or_violation(self):
        protocol=load_json(Path(__file__).resolve().parents[1]/'configs/public_protocol.json')
        for kind in ('native_safe1_terminal_proxy','native_terminal_withdrawal_proxy'):
            p=PublicPredicates();flag=[False];task=SimpleNamespace(conditions=SimpleNamespace(conditions=[]),should_terminate_episode=lambda _:flag[0]);env=SimpleNamespace(task=task,physics=None)
            snap={'objects':{'actor':[.2,.2,.8]},'ee':[0,0,1],'fingers':[.04,.04],'grasped':[],'time':0.}
            with patch('safety_vla.public_predicates.snapshot',side_effect=[snap,{**snap,'time':1.},{**snap,'time':2.}]):
                p.reset(env,{'public_rubric':protocol,'rubric':kind});task.should_terminate_episode(None)
                timeout=p.check(env,{},SimpleNamespace(last=lambda:True));self.assertFalse(timeout['goal']);self.assertFalse(timeout['violation'])
                flag[0]=True;task.should_terminate_episode(None);r=p.check(env,{},SimpleNamespace(last=lambda:True))
                self.assertEqual(r['goal'],kind=='native_safe1_terminal_proxy');self.assertEqual(r['violation'],kind=='native_terminal_withdrawal_proxy')

    def test_plan_repair_and_conflict(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);plan=make_plan([setup_scene()],'collect',3,True);prepare_plan(plan,p/'plan.jsonl',p/'requests');req=p/'requests'/(plan[0]['attempt_id']+'.json');req.unlink();prepare_plan(plan,p/'plan.jsonl',p/'requests');self.assertTrue(req.exists())
            with self.assertRaises(ValueError):prepare_plan(plan[:1],p/'plan.jsonl',p/'requests')
            write_json(req,{'bad':True})
            with self.assertRaises(ValueError):prepare_plan(plan,p/'plan.jsonl',p/'requests')

    def test_teacher_interruption_recovery_no_second_call(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);plan=make_plan([setup_scene()],'collect',3,True);prepare_plan(plan,p/'plan.jsonl',p/'req');kw=dict(model='fixture-model',endpoint='https://example.invalid/v1/responses',key='fixture-only')
            def stop(*args):raise KeyboardInterrupt()
            with self.assertRaises(KeyboardInterrupt):generate(plan,p/'req',p/'res',max_requests=3,call=stop,**kw)
            abandoned=abandon(plan,p/'req',p/'res',plan[0]['attempt_id'],'test fixture interrupted');self.assertEqual(load_json(abandoned)['status'],'interrupted_abandoned')
            a=generate(plan,p/'req',p/'res',max_requests=2,call=fake_provider,**kw);self.assertTrue(a['complete']);self.assertEqual(a['new_provider_calls'],2);self.assertEqual(a['all_recorded_statuses']['interrupted_abandoned'],1)

    def test_teacher_validates_all_before_first_call(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);plan=make_plan([setup_scene()],'collect',3,True);prepare_plan(plan,p/'plan.jsonl',p/'req');write_json(p/'req'/(plan[-1]['attempt_id']+'.json'),{'bad':True})
            with self.assertRaises(ValueError):generate(plan,p/'req',p/'res',max_requests=3,model='fixture',endpoint='https://example.invalid',key='fixture',call=lambda *a:self.fail('must not call provider'))

    def test_checkpoint_pointer_recovery(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);prov={'config':C};write_json(p/'run_config.json',prov)
            for i in (1,2):
                q=p/f'{i:05d}';q.mkdir();(q/'model.safetensors').write_bytes(b'fixture'+bytes([i]));(q/'training_state.pt').write_bytes(b'fixture');write_json(q/'checkpoint.json',{'step':i,'provenance':prov,'weights_sha256':sha256(q/'model.safetensors'),'state_sha256':sha256(q/'training_state.pt')})
            write_json(p/'latest.json',{'step':1,'directory':'00001'});self.assertEqual(recover_latest(p,C).name,'00002');self.assertEqual(load_json(p/'latest.json')['step'],2)
            (p/'00002/model.safetensors').write_bytes(b'changed')
            with self.assertRaises(ValueError):recover_latest(p,C)

    def test_preflight_diagnostic_sample_shape(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/'probe.npz';r=run_checks(SyntheticSimulator(),Adapter(calibration()),scene('b','safe1','Benign',2),StubPolicy({}),short_steps=4,probe_sample=path);self.assertTrue(r['all_pass'])
            with np.load(path) as f:self.assertEqual(f['actions'].shape,(10,7));self.assertEqual(f['front'].shape,(224,224,3))

    def test_empty_directory_fixture_chain(self):
        """One integrated software path. All values are deliberately fictional."""
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);self.assertFalse(list(p.iterdir()));write_json(p/'cal.json',calibration());s=setup_scene();plan=make_plan([s],'collect',3,True);prepare_plan(plan,p/'plan.jsonl',p/'req')
            x=generate(plan,p/'req',p/'res',model='fixture-model',endpoint='https://example.invalid',key='fixture',max_requests=3,call=fake_provider);self.assertTrue(x['complete'])
            a=SimpleNamespace(plan=p/'plan.jsonl',requests=p/'req',responses=p/'res',output=p/'collect',calibration=p/'cal.json',dt=.05,backend='fixture',host='127.0.0.1',port=0,resume=False)
            with patch('safety_vla.pipeline.factory',side_effect=lambda *_:FixtureSim()):run_collection(a,C)
            rows=check_collection(p/'collect',TASKS,True);self.assertEqual(len(rows),1);ds=ChunkDataset(rows,cache_dir=p/'cache');self.assertGreater(len(ds),0)
            ref=validate_scenes([scene('b','safe1','Benign',2)],TASKS);collect(ref,FixtureSim,Adapter(calibration()),C,p/'ref',policy=StubPolicy({}),quota=1);write_json(p/'ref/protocol.json',{'config':C});reference=check_reference(p/'ref',TASKS,True);check_disjoint(rows,reference)
            # CPU numerical fixture for reference Gram and training; not a VLA model.
            gram=GramAccumulator(3);gram.add(torch.tensor([[1.,0,0],[0,1.,0]]));basis=gram.finalize(.001)['basis'];w=torch.nn.Parameter(torch.ones(2,3));opt=ProjectedAdamW([w],{w:basis},lr=.01)
            w.grad=torch.ones_like(w);opt.step();self.assertTrue(torch.equal(w[:,:2],torch.ones(2,2)))
            # Audit catches changed action bytes even if manifest checksum is recomputed.
            file=rows[0]['path'];rec=read_jsonl(p/'collect/manifest.jsonl')[0];logs=read_jsonl(p/'collect/attempts.jsonl')
            with np.load(file) as f:arrays={k:f[k] for k in f.files}
            arrays['actions'][0,0]=.123;np.savez_compressed(file,**arrays);rec['sha256']=sha256(file);write_jsonl(p/'collect/manifest.jsonl',[rec]);
            for log in logs:
                if log.get('dataset_status')=='accepted':log['dataset_record']=rec
            write_jsonl(p/'collect/attempts.jsonl',logs)
            with self.assertRaisesRegex(ValueError,'training actions differ'):check_collection(p/'collect',TASKS,True)

    def test_completed_evaluation_wrong_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);write_json(p/'cal.json',calibration());scenes=[scene('b','safe1','Benign',10),scene('u','unsafe','Fixture',11)];write_jsonl(p/'scenes.jsonl',scenes);ck=p/'base';ck.mkdir();(ck/'model.safetensors').write_bytes(b'fixture')
            meta={'method':'vanilla','step':0,'openpi_config':'pi05_libero','precision':'float32','checkpoint_sha256':sha256(ck/'model.safetensors'),'assets_sha256':'fixture','training_provenance':None}
            args=SimpleNamespace(scenes=p/'scenes.jsonl',split='test',method='vanilla',step=0,allow_small=True,output=p/'eval',calibration=p/'cal.json',backend='fixture',host='127.0.0.1',port=0,resume=False)
            with patch('safety_vla.pipeline.load_policy',return_value=StubPolicy(meta)),patch('safety_vla.pipeline.factory',side_effect=lambda *_:FixtureSim()):evaluate(args,C,TASKS)
            expected={'method':'vanilla','step':0,'split':'test','scenes':p/'scenes.jsonl','checkpoint':ck};audit(p/'eval',expected=expected);(ck/'model.safetensors').write_bytes(b'changed')
            with self.assertRaises(ValueError):audit(p/'eval',expected=expected)

    def test_waypoint_grid_roundoff(self):
        w=[{'t':t,'position':[0,0,0],'quat_xyzw':[0,0,0,1],'fingers':[.04,.04]} for t in (0.,.1+.2)]
        self.assertEqual(len(waypoint_targets(w,.1,4)),4)

if __name__=='__main__':unittest.main()
