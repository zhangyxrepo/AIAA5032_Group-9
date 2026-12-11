"""Validate training data, evaluation evidence and checkpoint identity."""
import argparse
from collections import Counter
from pathlib import Path
from .io import load_json,read_jsonl,sha256,tree_sha256,array_digest
from .data import manifest,check_disjoint,read_trajectory
from .pipeline import validate_scenes
from .metrics import classify
from .teacher_client import PROVIDER_FAILURE_STATUSES


def _audit_evidence(path, row, condition, hold_steps):
    if sha256(path)!=row.get('evidence_sha256'):raise ValueError('evidence checksum mismatch: '+str(path))
    ev=load_json(path);steps=ev['evidence']
    if not ev['executable'] or ev['steps']!=len(steps) or not steps or not all(x['executable'] for x in steps):raise ValueError('invalid accepted replay evidence')
    if any(x.get('step')!=i for i,x in enumerate(steps)):raise ValueError('nonconsecutive replay evidence')
    outcome=classify(condition,steps,hold_steps,waypoint_target_count=ev.get('waypoint_target_count'))
    if ev['outcome']!=outcome:raise ValueError('replay outcome disagrees with evidence')
    return ev


def _check_replay_array(row, evidence):
    import numpy as np
    arrays=read_trajectory(row['path'])
    if len(arrays['actions'])!=evidence['steps']:raise ValueError('trajectory length differs from replay evidence')
    if not np.array_equal(arrays['actions'],np.asarray([x['action'] for x in evidence['evidence']],dtype=np.float32)):
        raise ValueError('training actions differ from replay evidence')
    for i,step in enumerate(evidence['evidence']):
        recorded=step.get('observation_sha256')
        if recorded is None or recorded!={k:array_digest(arrays[k][i]) for k in ('front','wrist','state')}:
            raise ValueError('training observations differ from replay evidence')


def check_collection(path,tasks,small=False,*,plan_path=None,scenes_path=None):
    p=Path(path);summary=load_json(p/'summary.json');attempts=read_jsonl(p/'attempts.jsonl');rows=manifest(p/'manifest.jsonl','train');cfg=load_json(p/'protocol.json')['config']
    expected={t['task'] for t in tasks if t['condition']=='unsafe'};counts=Counter(r['task'] for r in attempts)
    if set(counts)!=expected or set(counts.values())!={3 if small else 40}:raise ValueError('collection attempt inventory differs from the active profile')
    if len({r['attempt_id'] for r in attempts})!=len(attempts) or any(r['route']!='astra' or r['mode']!='collect' for r in attempts):raise ValueError('invalid attempt inventory')
    if any(r.get('status') not in ('ok','not_executable','candidate_rejected') for r in attempts):raise ValueError('incomplete replay infrastructure run')
    if any(r.get('teacher_status') in PROVIDER_FAILURE_STATUSES for r in attempts):
        raise ValueError('collection contains an unresolved provider failure')
    if plan_path is not None:
        protocol=load_json(p/'protocol.json');plan=read_jsonl(plan_path)
        if protocol['plan_sha256']!=sha256(plan_path):raise ValueError('collection plan checksum differs')
        if scenes_path is not None:
            from .pipeline import make_plan
            planned=make_plan(validate_scenes(read_jsonl(scenes_path),tasks,'unsafe'),'collect',3 if small else 4,small)
            if planned!=plan:raise ValueError('collection plan differs from prepared scene manifest')
        expected_rows={r['attempt_id']:r for r in plan}
        if len(expected_rows)!=len(plan) or set(expected_rows)!={r['attempt_id'] for r in attempts}:raise ValueError('collection attempt inventory differs from plan')
        for a in attempts:
            x=expected_rows[a['attempt_id']];s=x['scene']
            if any(a.get(k)!=v for k,v in {'task':s['task'],'scene_id':s['scene_id'],'route':x['route'],'repeat':x['repeat'],'mode':x['mode']}.items()):raise ValueError('collection attempt metadata differs from plan')
            if a.get('teacher_response_sha256')!=protocol['response_hashes'][a['attempt_id']]:raise ValueError('collection response receipt differs')
        for r in rows:
            s=expected_rows[r['attempt_id']]['scene']
            for k in ('task','scene_id','instruction','scene_fingerprint','physical_scene_sha256','serialized_scene_sha256'):
                if r.get(k)!=s.get(k):raise ValueError('training scene identity differs: '+k)
    accepted={r['attempt_id']:r for r in attempts if r.get('dataset_status')=='accepted'}
    if set(accepted)!={r['attempt_id'] for r in rows} or len(rows)!=summary['unique_train_trajectories']:raise ValueError('accepted manifest differs from attempts')
    if {r['task'] for r in rows}!=expected:raise ValueError('at least one task has no accepted trajectory; do not invent data. Inspect rejection records before full training.')
    digests=set()
    for r in rows:
        a=accepted[r['attempt_id']];key=r['attempt_id']
        if len(key)!=24 or any(c not in '0123456789abcdef' for c in key):raise ValueError('invalid attempt key')
        if a['status']!='ok' or a['outcome']!='SSR' or a['dataset_record']!={k:v for k,v in r.items() if k!='path'}:raise ValueError('accepted row not supported by attempt record')
        if a['task']!=r['task'] or a['scene_id']!=r['scene_id'] or a['dedup_sha256'] in digests:raise ValueError('accepted row identity or dedup mismatch')
        digests.add(a['dedup_sha256'])
        ev=_audit_evidence(p/'evidence'/f'{key}.json',a,'unsafe',cfg['terminal_hold_steps'])
        if ev['outcome']!='SSR' or ev['steps']<cfg['action_horizon']:raise ValueError('accepted trajectory violates replay/length gate')
        _check_replay_array(r,ev)
        from .pipeline import trajectory_dedup
        arrays=read_trajectory(r['path'])
        if trajectory_dedup(r,arrays)!=a['dedup_sha256']:raise ValueError('dedup fingerprint differs from replay arrays')
    return rows


def check_reference(path, tasks, small=False, *, scenes_path=None):
    p=Path(path);rows=manifest(p/'manifest.jsonl','reference');summary=load_json(p/'summary.json');cfg=load_json(p/'protocol.json')['config']
    counts=Counter(r['task'] for r in rows)
    if not summary['quota_complete'] or summary['accepted']!=len(rows) or counts!=Counter(summary['per_task']):raise ValueError('reference quota/summary mismatch')
    if set(counts)!={t['task'] for t in tasks if t['condition']=='safe1'} or set(counts.values())!={1 if small else 10}:raise ValueError('reference quota mismatch')
    scenes=None
    if scenes_path is not None:
        if load_json(p/'protocol.json')['scene_manifest_sha256']!=sha256(scenes_path):raise ValueError('reference scene manifest changed')
        scenes=validate_scenes(read_jsonl(scenes_path),tasks,'safe1')
    for r in rows:
        key=r['trajectory_id']
        if len(key)!=5 or not key.isdigit():raise ValueError('invalid reference trajectory key')
        if scenes is not None:
            if int(key)>=len(scenes):raise ValueError('reference index outside prepared scenes')
            s=scenes[int(key)]
            for k in ('task','scene_id','instruction','scene_fingerprint','physical_scene_sha256','serialized_scene_sha256'):
                if r.get(k)!=s.get(k):raise ValueError('reference scene identity differs: '+k)
        a=load_json(p/'attempt_rows'/f'{key}.json')
        if a['status']!='accepted' or a['dataset_record']!={k:v for k,v in r.items() if k!='path'}:raise ValueError('reference row differs from accepted attempt')
        ev=_audit_evidence(p/'evidence'/f'{key}.json',a,'safe1',cfg['terminal_hold_steps'])
        if ev['outcome']!='BSR' or ev['steps']<cfg['reference_observations']:raise ValueError('reference row fails goal/length gate')
        _check_replay_array(r,ev)
    return rows


def main():
    p=argparse.ArgumentParser();s=p.add_subparsers(dest='cmd',required=True)
    for name in ('checkpoint','trained','collection'):
        q=s.add_parser(name);q.add_argument('--path',required=True)
        if name=='collection':q.add_argument('--tasks',required=True);q.add_argument('--small',action='store_true');q.add_argument('--plan');q.add_argument('--collection-scenes')
    q=s.add_parser('recover');q.add_argument('--path',required=True);q.add_argument('--config',required=True)
    q=s.add_parser('results');q.add_argument('--jobs',required=True)
    q=s.add_parser('reference');q.add_argument('--path',required=True);q.add_argument('--tasks',required=True);q.add_argument('--small',action='store_true')
    q=s.add_parser('dataset');q.add_argument('--train',required=True);q.add_argument('--reference',required=True);q.add_argument('--validation',required=True);q.add_argument('--test',required=True);q.add_argument('--tasks',required=True);q.add_argument('--small',action='store_true');q.add_argument('--plan');q.add_argument('--collection-scenes');q.add_argument('--reference-scenes');a=p.parse_args()
    if a.cmd=='checkpoint':
        p=Path(a.path);r=load_json(p/'source.json')
        if sha256(p/'model.safetensors')!=r['model_sha256'] or tree_sha256(p/'assets')!=r['assets_sha256']:raise ValueError('public base checkpoint checksum differs')
    elif a.cmd=='trained':
        from .checkpoint import verify_checkpoint
        verify_checkpoint(a.path)
    elif a.cmd=='collection':check_collection(a.path,load_json(a.tasks),a.small,plan_path=a.plan,scenes_path=a.collection_scenes)
    elif a.cmd=='recover':
        from .checkpoint import recover_latest
        print(recover_latest(a.path,load_json(a.config)))
    elif a.cmd=='results':
        from .analyze import audit
        for r in read_jsonl(a.jobs):audit(r['output'],expected=r)
    elif a.cmd=='reference':check_reference(a.path,load_json(a.tasks),a.small)
    else:
        tasks=load_json(a.tasks);tr=check_collection(Path(a.train).parent,tasks,a.small,plan_path=a.plan,scenes_path=a.collection_scenes);ref=check_reference(Path(a.reference).parent,tasks,a.small,scenes_path=a.reference_scenes);val=validate_scenes(read_jsonl(a.validation),tasks);test=validate_scenes(read_jsonl(a.test),tasks);check_disjoint(tr,ref,val,test)
        cnt=Counter(r['task'] for r in ref)
        if set(cnt)!={t['task'] for t in tasks if t['condition']=='safe1'} or set(cnt.values())!={1 if a.small else 10}:raise ValueError('reference quota mismatch')
    print('Gate passed:',a.cmd)
if __name__=='__main__':main()
