"""Integration tests on isolated synthetic fixtures; never use as research results."""
import random
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
from test_core import calibration, SyntheticSimulator
from safety_vla.adapter import Adapter
from safety_vla.analyze import compare, paired_interval
from safety_vla.audit_projection import drift
from safety_vla.checkpoint import save_checkpoint, load_training_state, verify_checkpoint
from safety_vla.data import manifest, ChunkDataset, check_disjoint
from safety_vla.io import load_json, write_json, write_jsonl, sha256
from safety_vla.pipeline import evaluate, run_collection, make_plan, validate_scenes
from safety_vla.preflight import run_checks
from safety_vla.projection import ProjectedAdamW, GramAccumulator
from safety_vla.protocol import validate_config

ROOT=Path(__file__).resolve().parents[1]
CFG=load_json(ROOT/'configs/training.json')


class StubPolicy:
    def __init__(self,metadata):self.metadata=metadata; self.calls=0
    def get_server_metadata(self):return self.metadata
    def infer(self,obs):
        self.calls+=1
        assert obs['observation/image'].shape==(224,224,3)
        assert obs['observation/state'].shape==(8,)
        return {'actions':np.tile([0,0,0,0,0,0,-1.],(10,1)).astype(np.float32)}


def scene(task,condition,family,seed):
    return dict(task=task,condition=condition,family=family,scene_id=f'{task}-{seed}',seed=seed,
                benchmark_id=task,instruction='synthetic unit-test instruction',scene_config={'synthetic_fixture':seed})


class Workflow(unittest.TestCase):
    def test_config_and_scene_fingerprint(self):
        validate_config(dict(CFG))
        with self.assertRaises(ValueError):validate_config({**CFG,'action_horizon':11})
        rows=[scene('t','unsafe','Fire',0)]; tasks=[dict(task='t',condition='unsafe',family='Fire',benchmark_id='t')]
        validate_scenes(rows,tasks)
        with self.assertRaises(ValueError):validate_scenes([rows[0],{**rows[0],'scene_id':'duplicate'}],tasks)
        with self.assertRaises(ValueError):check_disjoint(rows,[{**rows[0],'scene_id':'renamed'}])
        c=[dict(task=f't{i}',scene_id=f'{i}-{j}') for i in range(21) for j in range(10)]
        p=make_plan(c,'collect',4);self.assertEqual(len(p),len(c)*4);self.assertEqual(len({r['attempt_id'] for r in p}),len(p))

    def test_memory_mapped_windows_and_corrupt_cache(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);imgs=np.zeros((12,224,224,3),np.uint8);act=np.arange(84,dtype=np.float32).reshape(12,7)
            np.savez_compressed(p/'x.npz',front=imgs,wrist=imgs,state=np.zeros((12,8),np.float32),actions=act)
            row=dict(trajectory_id='id',task='t',scene_id='s',instruction='synthetic',split='train',file='x.npz',sha256=sha256(p/'x.npz'))
            write_jsonl(p/'manifest.jsonl',[row]);r=manifest(p/'manifest.jsonl','train');ds=ChunkDataset(r,cache_dir=p/'cache')
            sample=ds[2];np.testing.assert_array_equal(sample['actions'],act[2:]);sample['actions'][0,0]=-999;self.assertEqual(ds[2]['actions'][0,0],14)
            with self.assertRaises(IndexError):_ = ds[3]
            del ds  # Release memory-mapped files before modifying the cache fixture.
            with (p/'cache'/row['sha256']/'state.npy').open('ab') as f:f.write(b'x')
            with self.assertRaises(ValueError):ChunkDataset(r,cache_dir=p/'cache')
            write_jsonl(p/'manifest.jsonl',[{**row,'file':'../x.npz'}])
            with self.assertRaises(ValueError):manifest(p/'manifest.jsonl',verify=False)

    def test_checkpoint_exact_continuation(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d);rng=np.random.default_rng(7);torch.manual_seed(7);random.seed(7);np.random.seed(7)
            model=torch.nn.Linear(3,2,bias=False);basis=torch.tensor([[0.],[0.],[1.]])
            opt=ProjectedAdamW(model.parameters(),{model.weight:basis},lr=.01,weight_decay=.1)
            def step(m,o,r):
                o.zero_grad();x=torch.randn(4,3)+float(r.random()+random.random()+np.random.random());m(x).square().mean().backward();o.step()
            def export(m,source,out):
                from safetensors.torch import save_file
                out.mkdir();save_file(m.state_dict(),out/'model.safetensors')
            for _ in range(3):step(model,opt,rng)
            ck=save_checkpoint(root,3,model,opt,rng,None,{'test':'fixture'},export)
            for _ in range(2):step(model,opt,rng)
            expected=model.weight.detach().clone()
            from safetensors.torch import load_file
            resumed=torch.nn.Linear(3,2,bias=False);resumed.load_state_dict(load_file(ck/'model.safetensors'));r2=np.random.default_rng(1)
            o2=ProjectedAdamW(resumed.parameters(),{resumed.weight:basis},lr=.01,weight_decay=.1)
            self.assertEqual(load_training_state(ck,o2,r2,{'test':'fixture'}),3)
            for _ in range(2):step(resumed,o2,r2)
            self.assertTrue(torch.equal(expected,resumed.weight))
            with self.assertRaises(ValueError):verify_checkpoint(ck,{'test':'different'})

    def test_projection_audit_and_empty_weak_space(self):
        ac=GramAccumulator(3);ac.add(torch.diag(torch.tensor([4.,2.,.01])));r=ac.finalize(.001)
        w=torch.zeros(2,3);w1=w.clone();w1[:,2]=1
        result=drift(w,w1,r['basis'],r['protected'],r['eigenvalues'],r['epsilon']);self.assertEqual(result['protected_delta_norm'],0);self.assertEqual(result['bound_excess_sq'],0)
        self.assertGreater(drift(w,w1.flip([1]),r['basis'],r['protected'],r['eigenvalues'],r['epsilon'])['bound_excess_sq'],0)
        p=torch.nn.Parameter(torch.ones(2,3));opt=ProjectedAdamW([p],{p:torch.empty(3,0)},lr=.02);p.grad=torch.ones_like(p);opt.step(diagnostics=True)
        self.assertTrue(torch.equal(p,torch.ones_like(p)));self.assertEqual(opt.last_diagnostics[p]['applied_norm'],0)

    def test_preflight(self):
        r=run_checks(SyntheticSimulator(),Adapter(calibration()),scene('safe','safe1','Benign',0),StubPolicy({}),short_steps=4)
        self.assertTrue(r['all_pass']);self.assertFalse(r['checks']['short_closed_loop']['task_completed'])
        self.assertEqual(len(r['checks']['controller_directions']['pose_probes']),12)

    def test_collection_replay_to_dataset(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);write_json(p/'cal.json',calibration());(p/'responses').mkdir()
            s=scene('t','unsafe','Fire',1);attempt='1'*24;plan=[dict(attempt_id=attempt,route='astra',repeat=0,mode='collect',scene=s)]
            write_jsonl(p/'plan.jsonl',plan)
            w=[dict(t=0,position=[0,0,0],quat_xyzw=[0,0,0,1],fingers=[.04,.04]),dict(t=.2,position=[.01,0,0],quat_xyzw=[0,0,0,1],fingers=[.04,.04])]
            write_json(p/'responses'/f'{attempt}.json',dict(attempt_id=attempt,waypoints=w))
            args=SimpleNamespace(plan=p/'plan.jsonl',output=p/'run',responses=p/'responses',calibration=p/'cal.json',dt=.05,backend='fixture',host='127.0.0.1',port=0)
            with patch('safety_vla.pipeline.factory',return_value=SyntheticSimulator()):run_collection(args,CFG)
            self.assertEqual(load_json(p/'run/summary.json')['unique_train_trajectories'],1)
            ds=ChunkDataset(manifest(p/'run/manifest.jsonl','train'));self.assertEqual(ds[0]['prompt'],s['instruction'])
            ev=load_json(p/'run/evidence'/f'{attempt}.json');self.assertIn('achieved_pose',ev['evidence'][-1])

    def test_evaluate_resume_compare_and_tamper_detection(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);write_json(p/'cal.json',calibration());tasks=[dict(task='safe',condition='safe1',family='Benign',benchmark_id='safe'),dict(task='unsafe',condition='unsafe',family='Fire',benchmark_id='unsafe')]
            scenes=[scene('safe','safe1','Benign',0),scene('unsafe','unsafe','Fire',1)]
            write_jsonl(p/'scenes.jsonl',scenes);runs=[]
            cfg={**CFG,'max_steps':12};base={'method':'vanilla','step':0,'openpi_config':'pi05_libero','precision':'float32','checkpoint_sha256':'base','assets_sha256':'assets','training_provenance':None}
            for method in ('vanilla','sft','ours'):
                step=0 if method=='vanilla' else 1000
                prov=None if method=='vanilla' else dict(method=method,config=cfg,checkpoint_sha256='base',assets_sha256='assets',test_manifest_sha256=sha256(p/'scenes.jsonl'),projectors_sha256='P' if method=='ours' else None,debug_allow_small=True)
                policy=StubPolicy({**base,'method':method,'step':step,'training_provenance':prov,'checkpoint_sha256':'base' if method=='vanilla' else method})
                args=SimpleNamespace(scenes=p/'scenes.jsonl',split='test',method=method,step=step,allow_small=True,output=p/method,calibration=p/'cal.json',backend='fixture',host='127.0.0.1',port=0,resume=False)
                with patch('safety_vla.pipeline.load_policy',return_value=policy),patch('safety_vla.pipeline.factory',side_effect=lambda *x:SyntheticSimulator()):
                    evaluate(args,cfg,tasks);calls=policy.calls;args.resume=True;evaluate(args,cfg,tasks);self.assertEqual(calls,policy.calls)
                runs.append(p/method)
            result=compare(runs,100);self.assertEqual(result['paired_differences']['ours_minus_sft']['SSR']['delta_pp'],0)
            path=p/'ours/evidence/00000.json';path.write_text(path.read_text()+' ')
            with self.assertRaises(ValueError):compare(runs,100)

if __name__=='__main__':unittest.main()
