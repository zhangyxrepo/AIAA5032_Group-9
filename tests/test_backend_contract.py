"""Simulator binding and data-contract tests with synthetic fixtures."""
import tempfile, unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from safety_vla.hazard_backend import HazardBackend
from safety_vla.rule_predicates import RulePredicates
from safety_vla.adapter import Pose, Adapter
from safety_vla.scenes import import_track,audit_splits
from safety_vla.evaluation_jobs import jobs
from safety_vla.teacher_exchange import audit
from safety_vla.io import load_json,write_json,write_jsonl,sha256
from safety_vla.pipeline import run_collection
from safety_vla.reference_data import collect
from test_core import calibration,SyntheticSimulator
from test_workflow import scene,CFG,StubPolicy

class FakeEnv:
    def __init__(self):
        self.physics=SimpleNamespace(data=SimpleNamespace(time=0.),named=SimpleNamespace(data=SimpleNamespace(qpos={'left':.04,'right':-.04})))
        self.task=SimpleNamespace(get_instruction=lambda:'fixture');self.pos=np.zeros(3);self.closed=False
        self.robot=SimpleNamespace(get_qpos_from_ee_pos=lambda **kw:(True,np.r_[kw['pos'],0,0,0,0]))
    def get_ee_pos(self):return self.pos.copy()
    def get_ee_quat(self):return np.array([1,0,0,0.])
    def get_xpos_by_name(self,name,type):return self.pos.copy() if name=='object' else np.zeros(3)
    def render(self,**kw):return np.full((4,5,3),kw['camera_id'],dtype=np.uint8)
    def step(self,a):
        self.pos=a[:3].copy();self.physics.data.time+=.01;self.physics.named.data.qpos.update(left=a[7],right=-a[8]);return SimpleNamespace(last=lambda:False)
    def close(self):self.closed=True

class Pred:
    def reset(self,e,s):pass
    def check(self,e,s,t):return {'violation':bool(e.physics.data.time==.01),'goal':False,'accepted_terminal':True,'evidence':{'fixture':True}}

class BackendContractTests(unittest.TestCase):
    def test_backend_substep_violation_and_pose(self):
        cfg={'ee_quaternion_order':'wxyz','ik_quaternion_order':'wxyz','finger_joint_names':['left','right'],'finger_qpos_sign':[1,-1],'finger_command_sign':[1,1],'env_steps_per_control':2,'control_dt_seconds':.02,'ik_result_mode':'success_and_qpos'}
        e=FakeEnv();s=HazardBackend(cfg,lambda scene:e,Pred);f=s.reset({'seed':0,'instruction':'fixture'})
        np.testing.assert_allclose(f.pose.quat_xyzw,[0,0,0,1]);self.assertEqual(f.rgb[3][0,0,0],3)
        t=s.step(Pose(np.array([.01,0,0]),np.array([0,0,0,1]),np.array([.02,.02])))
        self.assertTrue(t.violation);self.assertFalse(t.accepted_terminal);self.assertAlmostEqual(t.details['elapsed'],.01);np.testing.assert_allclose(t.frame.pose.fingers,[.02,.02]);s.close();self.assertTrue(e.closed)
    def test_predicate_geometry_no_missing_flag(self):
        e=FakeEnv();p=RulePredicates();s={'scene_constraints':{'predicate_rules':{'rubric_id':'synthetic test','signals':{'d':{'kind':'distance','a':{'name':'object','type':'body'},'b':{'name':'origin','type':'body'}}},'conditions':{'violation':{'gt':['d',.5]},'goal':{'literal':False},'accepted_terminal':{'lt':['d',.2]}}}}}
        p.reset(e,s);self.assertTrue(p.check(e,s,None)['accepted_terminal']);e.pos=np.array([.6,0,0]);self.assertTrue(p.check(e,s,True)['violation'])
    def test_scene_import_detects_seed_relabel(self):
        tasks=[dict(task='u',family='Fire',condition='unsafe',benchmark_id='b')];track={'b':[{'actual':'fixture'}]};selections=[dict(task='u',benchmark_id='b',index=0,seed=1,instruction='fixture')]
        a=import_track(track,selections,tasks,'collect');b=import_track(track,[{**selections[0],'seed':2}],tasks,'test');b[0]['scene_id']='renamed'
        with self.assertRaises(ValueError):audit_splits({'collect':a,'test':b},tasks,False)
    def test_full_job_inventory(self):
        rows=jobs(CFG,'ckpt','train','val.jsonl','test.jsonl','eval');self.assertEqual(len(rows),24);self.assertEqual(sum(x['split']=='validation' for x in rows),21);self.assertEqual(len({r['output'] for r in rows}),24);self.assertEqual(Path(rows[-1]['checkpoint']).parts[-2:],('ours','10000'))
    def test_teacher_format_accounting(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);(p/'req').mkdir();(p/'resp').mkdir();s=scene('u','unsafe','Fire',1);plan=[dict(attempt_id=str(i),route='astra',scene=s) for i in range(2)]
            for i in range(2):write_json(p/'req'/f'{i}.json',{'attempt_id':str(i)})
            write_json(p/'resp/0.json',{'attempt_id':'0','waypoints':None});r,extra=audit(plan,p/'req',p/'resp',.1,1000);self.assertEqual([x['status'] for x in r],['no_trajectory','invalid_or_missing']);self.assertEqual(extra,[])
    def test_collection_resume_does_not_repeat_failed_attempt(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);write_json(p/'cal.json',calibration());(p/'responses').mkdir();s=scene('u','unsafe','Fire',1);key='1'*24
            write_jsonl(p/'plan.jsonl',[dict(attempt_id=key,route='astra',repeat=0,mode='collect',scene=s)])
            a=SimpleNamespace(plan=p/'plan.jsonl',output=p/'run',responses=p/'responses',calibration=p/'cal.json',dt=.05,backend='fixture',host='127.0.0.1',port=0,resume=False)
            run_collection(a,CFG);a.resume=True
            with patch('safety_vla.pipeline.factory',side_effect=AssertionError('must not rerun')):run_collection(a,CFG)
            self.assertEqual(load_json(p/'run/summary.json')['astra']['attempts'],1)
            write_json(p/'responses'/f'{key}.json',dict(attempt_id=key,waypoints=None))
            with self.assertRaises(ValueError):run_collection(a,CFG)
    def test_reference_rejection_recorded(self):
        with tempfile.TemporaryDirectory() as d:
            s=scene('safe','safe1','Benign',1);s['scene_fingerprint']='f';rows,logs=collect([s],SyntheticSimulator,Adapter(calibration()),{**CFG,'max_steps':5},Path(d)/'ref',policy=StubPolicy({}))
            self.assertEqual(rows,[]);self.assertEqual(logs[0]['status'],'rejected')

if __name__=='__main__':unittest.main()
