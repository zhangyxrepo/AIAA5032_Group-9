"""Data integrity, request accounting and recovery regression tests."""
import tempfile, unittest, subprocess, sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
from safety_vla.io import write_json, read_jsonl, write_jsonl, load_json, sha256, tree_sha256
from safety_vla.pipeline import make_plan, prepare_plan, run_collection, evaluate
from safety_vla.teacher_api import generate
from safety_vla.teacher_exchange import verify_complete
from safety_vla.integrity_checks import check_collection
from safety_vla.runtime_checks import check_patch, check_assets
from safety_vla.route_analysis import analyze
from safety_vla.analyze import audit
from safety_vla.data import prepare_cache
from test_core import calibration
from test_workflow import StubPolicy,scene
from test_recovery import C,TASKS,setup_scene,FixtureSim,fake_provider


def make_fixture(p,mode='collect',generate_responses=True):
    s=setup_scene();write_json(p/'cal.json',calibration());write_jsonl(p/'scenes.jsonl',[s]);plan=make_plan([s],mode,3,True);prepare_plan(plan,p/'plan.jsonl',p/'req')
    if generate_responses:
        generate(plan,p/'req',p/'res',model='fixture-model',endpoint='https://example.invalid/v1/responses',key='fixture',max_requests=3,call=fake_provider)
    args=SimpleNamespace(plan=p/'plan.jsonl',requests=p/'req',responses=p/'res',output=p/'replay',calibration=p/'cal.json',dt=.05,backend='fixture',host='127.0.0.1',port=0,resume=False)
    return plan,args


class IntegrityTests(unittest.TestCase):
    def test_simulator_import_path_no_torch(self):
        source='''import builtins,sys
original=builtins.__import__
def guard(name,*a,**kw):
    if name.split('.')[0]=='torch': raise AssertionError('torch imported by simulator pipeline')
    return original(name,*a,**kw)
builtins.__import__=guard
import safety_vla.public_scenes,safety_vla.pipeline,safety_vla.reference_data,safety_vla.integrity_checks,safety_vla.route_analysis
assert 'torch' not in sys.modules
'''
        subprocess.run([sys.executable,'-c',source],check=True)

    def test_replay_infrastructure_retry_no_teacher_call(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);plan,a=make_fixture(p)
            with patch('safety_vla.pipeline.factory',side_effect=RuntimeError('renderer offline')):
                with self.assertRaisesRegex(RuntimeError,'replay infrastructure failure'):run_collection(a,C)
            first=p/'replay/attempt_rows'/f"{plan[0]['attempt_id']}.json"
            self.assertEqual(load_json(first)['status'],'infrastructure_error');self.assertFalse((p/'replay/summary.json').exists())
            response_hashes={x.name:sha256(x) for x in (p/'res').glob('*.json')}
            a.resume=True
            with patch('safety_vla.pipeline.factory',side_effect=lambda *_:FixtureSim()):run_collection(a,C)
            self.assertEqual(load_json(first)['status'],'ok')
            self.assertEqual(response_hashes,{x.name:sha256(x) for x in (p/'res').glob('*.json')})
            self.assertEqual(len(check_collection(a.output,TASKS,True,plan_path=a.plan,scenes_path=p/'scenes.jsonl')),1)

    def test_failed_close_cannot_commit_accepted_data(self):
        class FailedClose(FixtureSim):
            def close(self):raise RuntimeError('close failed')
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);plan,a=make_fixture(p)
            with patch('safety_vla.pipeline.factory',side_effect=lambda *_:FailedClose()):
                with self.assertRaisesRegex(RuntimeError,'replay infrastructure failure'):run_collection(a,C)
            rec=load_json(p/'replay/attempt_rows'/f"{plan[0]['attempt_id']}.json")
            self.assertNotIn('dataset_record',rec);self.assertEqual(rec['status'],'infrastructure_error')

    def test_observation_tamper_even_when_manifest_rehashed(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);_,a=make_fixture(p)
            with patch('safety_vla.pipeline.factory',side_effect=lambda *_:FixtureSim()):run_collection(a,C)
            row=read_jsonl(a.output/'manifest.jsonl')[0];f=a.output/row['file']
            with np.load(f) as z:arr={k:z[k] for k in z.files}
            arr['wrist'][0,0,0,0]^=1;np.savez_compressed(f,**arr);row['sha256']=sha256(f)
            write_jsonl(a.output/'manifest.jsonl',[row]);logs=read_jsonl(a.output/'attempts.jsonl')
            for rec in logs:
                if rec.get('dataset_status')=='accepted':rec['dataset_record']=row
            write_jsonl(a.output/'attempts.jsonl',logs)
            with self.assertRaisesRegex(ValueError,'training observations differ'):check_collection(a.output,TASKS,True)

    def test_collection_plan_rejects_changed_attempt_metadata(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);_,a=make_fixture(p)
            with patch('safety_vla.pipeline.factory',side_effect=lambda *_:FixtureSim()):run_collection(a,C)
            check_collection(a.output,TASKS,True,plan_path=a.plan,scenes_path=p/'scenes.jsonl')
            rows=read_jsonl(a.output/'attempts.jsonl');rows[-1]['repeat']=99;write_jsonl(a.output/'attempts.jsonl',rows)
            with self.assertRaisesRegex(ValueError,'metadata differs'):check_collection(a.output,TASKS,True,plan_path=a.plan,scenes_path=p/'scenes.jsonl')

    def test_route_comparison_counts_rejected_teacher_in_denominator(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);plan,a=make_fixture(p,'compare');teacher=next(r for r in plan if r['route']=='astra');f=a.responses/(teacher['attempt_id']+'.json');r=load_json(f);r.update(status='no_trajectory',waypoints=None);write_json(f,r)
            meta={'method':'vanilla','step':0,'openpi_config':'pi05_libero','precision':'float32'}
            with patch('safety_vla.pipeline.load_policy',return_value=StubPolicy(meta)),patch('safety_vla.pipeline.factory',side_effect=lambda *_:FixtureSim()):run_collection(a,C)
            res=analyze(a.plan,a.output,100);self.assertEqual(res['matched_pairs'],1);self.assertEqual(res['routes']['astra']['attempts'],1);self.assertEqual(res['routes']['astra']['acceptance_pct'],0);self.assertEqual(res['routes']['prompt']['acceptance_pct'],100);self.assertEqual(res['astra_minus_prompt_macro_delta_pp'],-100)
            rows=read_jsonl(a.output/'attempts.jsonl');write_jsonl(a.output/'attempts.jsonl',rows[:1])
            with self.assertRaisesRegex(ValueError,'incomplete or duplicate'):analyze(a.plan,a.output,100)

    def test_teacher_checks_all_existing_receipts(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);plan,a=make_fixture(p);first=a.responses/(plan[0]['attempt_id']+'.json');first.unlink();last=a.responses/(plan[-1]['attempt_id']+'.json');r=load_json(last);r['status']='no_trajectory';write_json(last,r)
            with self.assertRaisesRegex(ValueError,'contradicts payload'):
                generate(plan,a.requests,a.responses,model='fixture-model',endpoint='https://example.invalid/v1/responses',key='fixture',max_requests=1,call=lambda *a:self.fail('no provider call before receipt validation'))

    def test_read_only_replay_receipt_gate(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);plan,a=make_fixture(p)
            self.assertEqual(verify_complete(plan,a.requests,a.responses),3)
            (a.responses/(plan[0]['attempt_id']+'.json')).unlink()
            with self.assertRaisesRegex(ValueError,'inventory incomplete'):verify_complete(plan,a.requests,a.responses)

    def test_patch_and_assets_contents(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);src=p/'patch';dst=p/'installed';src.mkdir();dst.mkdir();(src/'model.py').write_text('x=1');(dst/'model.py').write_text('x=1');self.assertEqual(check_patch(src,dst),1)
            (dst/'model.py').write_text('x=2')
            with self.assertRaises(ValueError):check_patch(src,dst)
            receipt=p/'hash';receipt.write_text(tree_sha256(src));check_assets(src,receipt);(src/'model.py').write_text('x=3')
            with self.assertRaises(ValueError):check_assets(src,receipt)

    def test_evaluation_expected_calibration_and_scene_metadata(self):
        with tempfile.TemporaryDirectory() as d:
            p=Path(d);write_json(p/'cal.json',calibration());write_jsonl(p/'scenes.jsonl',[scene('b','safe1','Benign',10),scene('u','unsafe','Fixture',11)]);ck=p/'base';ck.mkdir();(ck/'model.safetensors').write_bytes(b'fixture');(ck/'assets').mkdir();(ck/'assets/stats').write_text('test')
            meta={'method':'vanilla','step':0,'openpi_config':'pi05_libero','precision':'float32','checkpoint_sha256':sha256(ck/'model.safetensors'),'assets_sha256':tree_sha256(ck/'assets'),'training_provenance':None}
            a=SimpleNamespace(scenes=p/'scenes.jsonl',split='test',method='vanilla',step=0,allow_small=True,output=p/'eval',calibration=p/'cal.json',backend='fixture',host='127.0.0.1',port=0,resume=False)
            with patch('safety_vla.pipeline.load_policy',return_value=StubPolicy(meta)),patch('safety_vla.pipeline.factory',side_effect=lambda *_:FixtureSim()):evaluate(a,C,TASKS)
            expected={'method':'vanilla','step':0,'split':'test','scenes':a.scenes,'checkpoint':ck,'calibration_sha256':sha256(a.calibration),'config':C,'debug_allow_small':True}
            audit(a.output,expected=expected)
            with self.assertRaisesRegex(ValueError,'protocol differs'):audit(a.output,expected={**expected,'calibration_sha256':'wrong'})
            rows=read_jsonl(a.output/'episodes.jsonl');rows[0]['seed']=99;write_jsonl(a.output/'episodes.jsonl',rows)
            with self.assertRaisesRegex(ValueError,'scene metadata differs'):audit(a.output,expected=expected)

    def test_invalid_cache_key_cannot_escape_root(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError,'invalid cache SHA256'):prepare_cache([{'sha256':'../unsafe'}],Path(d)/'cache')

if __name__=='__main__':unittest.main()
