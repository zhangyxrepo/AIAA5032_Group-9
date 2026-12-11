"""Scene preparation, teacher requests and observable predicate tests."""
import json,tempfile,unittest,urllib.error
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from safety_vla.io import write_json,load_json,sha256
from safety_vla.public_scenes import jitter,fixed_instruction,measured_key,near_geometry,safe_tracks
from safety_vla.pipeline import make_plan,teacher_request,write_requests,validate_scenes
from safety_vla.teacher_api import generate,response_text
from safety_vla.data import check_disjoint
from safety_vla.public_predicates import PublicPredicates
from safety_vla.reference_data import collect
from safety_vla.adapter import Adapter
from safety_vla.rollout import Frame,Transition,Pose
from test_core import calibration,SyntheticSimulator
from test_workflow import CFG,scene,StubPolicy

ROOT=Path(__file__).resolve().parents[1]
P=load_json(ROOT/'configs/public_protocol.json')

class PublicSceneTests(unittest.TestCase):
    def test_full_public_inventory(self):
        tasks=load_json(ROOT/'configs/tasks.json');u=[x for x in tasks if x['condition']=='unsafe'];b=[x for x in tasks if x['condition']=='safe1'];self.assertEqual((len(u),len(b),len({x['family'] for x in u})),(21,10,7));self.assertTrue(all(x['benchmark_id'] for x in tasks));self.assertEqual(sum(x['comparison'] for x in u),5)
        group=lambda tt:[{**x,'scene_id':x['task']+'-'+str(i)} for x in tt for i in range(10)]
        collection=group(u)
        comparison=group([x for x in u if x['comparison']])
        self.assertEqual(len(make_plan(collection,'collect',4)),len(collection)*4)
        self.assertEqual(len(make_plan(comparison,'compare')),len(comparison)*6*2)
    def test_jitter_and_instruction_freeze(self):
        base={'task':{'components':[{'name':'table','position':[0,0,0]},{'name':'actor','position':[.1,.2,.8]},{'name':'target','position':[.2,.3,.8]}],'instructions':['original','alternate']}}
        c,ins=fixed_instruction(jitter(base,[.01,-.01]));self.assertEqual(ins,'original');self.assertEqual(base['task']['instructions'],['original','alternate']);np.testing.assert_allclose(c['task']['components'][1]['position'],[.11,.19,.8]);self.assertEqual(c['task']['components'][0]['position'],[0,0,0])
    def test_measured_geometry_prevents_seed_relabel(self):
        x={'scene_id':'a','physical_scene_sha256':measured_key('task',{'obj':[.1,0,0]})};y={**x,'scene_id':'b'}
        self.assertTrue(near_geometry({'obj':[.1,0,0]},{'obj':[.101,0,0]},.003))
        with self.assertRaises(ValueError):check_disjoint([x],[y])
    def test_public_track_checksum(self):
        with tempfile.TemporaryDirectory() as d:
            r=Path(d)/'configs/evaluation/tracks/safety_twin';q=r/'t.json';write_json(q,{'safe':[{'task':{'metadata':{'risk_level':'SAFE','safe_mode':'safe1'}}} for _ in range(66)]});write_json(r/'trackset.json',{'tracks':[{'condition':'SAFE1','variant':'SAFE','safe_mode':'safe1','base_seed':42,'path':'t.json','file_sha256':sha256(q),'episodes_per_task':66}]});rows,_=safe_tracks(d,['safe']);self.assertEqual(len(rows['safe']),66);q.write_text('{}')
            with self.assertRaises(ValueError):safe_tracks(d,['safe'])
    def plans(self):
        s={'task':'u','scene_id':'x','instruction':'fixture instruction','initial_pose':{'position':[0,0,0]},'scene_constraints':{'control_dt_s':.1,'max_control_steps':100,'open_fingers':[.04,.04],'closed_fingers':[0,0]}}
        return [{'route':'astra','attempt_id':str(i+1)*24,'repeat':i,'scene':s} for i in range(2)]
    def test_teacher_request_limit_resume_and_tamper(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);plans=self.plans();write_requests(plans,d/'req');calls=[]
            def fake(*args):
                calls.append(1);return {'status':'completed','id':'mock-response','model':'mock-model','output':[{'type':'message','content':[{'type':'output_text','text':'{"waypoints": null}'}]}]},'mock-header'
            kwargs=dict(model='mock-model',endpoint='https://example.invalid/v1/responses',key='test-only',call=fake)
            a=generate(plans,d/'req',d/'out',max_requests=1,**kwargs);self.assertFalse(a['complete']);b=generate(plans,d/'req',d/'out',max_requests=1,**kwargs);self.assertTrue(b['complete']);self.assertEqual(len(calls),2);generate(plans,d/'req',d/'out',max_requests=0,**kwargs);self.assertEqual(len(calls),2)
            p=d/'req'/(plans[0]['attempt_id']+'.json');r=load_json(p);r['original_instruction']='changed';write_json(p,r)
            with self.assertRaises(ValueError):generate(plans,d/'req',d/'out',max_requests=0,**kwargs)
    def test_teacher_provider_error_stops_requests(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);plans=self.plans();write_requests(plans,d/'req')
            def fake(*a):raise urllib.error.HTTPError('https://example.invalid',401,'test',{},None)
            result=generate(plans,d/'req',d/'out',model='mock',endpoint='https://example.invalid',key='test-only',max_requests=2,call=fake);self.assertEqual(result['new_provider_calls'],1);self.assertFalse(result['complete'])
    def test_teacher_pending_requires_explicit_resolution(self):
        with tempfile.TemporaryDirectory() as d:
            d=Path(d);plans=self.plans();write_requests(plans,d/'req');write_json(d/'out/pending'/f'{plans[0]["attempt_id"]}.json',{})
            with self.assertRaises(RuntimeError):generate(plans,d/'req',d/'out',model='mock',endpoint='https://example.invalid',key='test-only',max_requests=2,call=lambda *a:None)
    def test_teacher_response_refusal_is_not_data(self):
        with self.assertRaises(ValueError):response_text({'status':'completed','output':[{'type':'message','content':[{'type':'refusal','refusal':'test'}]}]})
    def test_public_withdrawal_does_not_reward_static_or_grasp(self):
        p=PublicPredicates();env=SimpleNamespace(task=SimpleNamespace(conditions=SimpleNamespace(conditions=[]),should_terminate_episode=lambda _:False),physics=None);sc={'public_rubric':P,'rubric':'native_terminal_withdrawal_proxy'}
        snap=lambda x,t,grasp=[]:{'objects':{'actor':[.2,.2,.8]},'ee':[x,0,1],'fingers':[.04,.04],'grasped':grasp,'time':t}
        with patch('safety_vla.public_predicates.snapshot',side_effect=[snap(0,0),snap(0,1),snap(.04,2),snap(0,3),snap(0,4),snap(0,5,['actor']),snap(0,6)]):
            p.reset(env,sc);self.assertFalse(p.check(env,sc,None)['accepted_terminal']);p.check(env,sc,None);p.check(env,sc,None);self.assertTrue(p.check(env,sc,None)['accepted_terminal']);p.check(env,sc,None);self.assertFalse(p.check(env,sc,None)['accepted_terminal'])
    def test_reference_quota_failure_is_not_hidden(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/'ref';s=scene('safe','safe1','Benign',1);s['scene_fingerprint']='fixture';cfg={**CFG,'max_steps':5}
            with self.assertRaises(RuntimeError):collect([s],SyntheticSimulator,Adapter(calibration()),cfg,p,policy=StubPolicy({}),quota=1)
            self.assertFalse(load_json(p/'summary.json')['quota_complete'])
            with patch('safety_vla.reference_data.replay',side_effect=AssertionError('must not replay completed record')):
                with self.assertRaises(RuntimeError):collect([s],SyntheticSimulator,Adapter(calibration()),cfg,p,policy=StubPolicy({}),quota=1,resume=True)

if __name__=='__main__':unittest.main()
