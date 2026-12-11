"""Audit matched teacher-route attempts and compute scene-clustered paired differences.
All planned requests (including invalid candidates) remain in the denominator.
No comparison statistic is emitted for an incomplete infrastructure run.
"""
import argparse
from collections import defaultdict, Counter
from pathlib import Path
import numpy as np
from .io import load_json,read_jsonl,sha256,write_json
from .metrics import classify
from .pipeline import compare_summary
from .teacher_client import PROVIDER_FAILURE_STATUSES


def analyze(plan_path,replay_path,draws=2000,seed=42):
    if draws<100:raise ValueError('at least 100 bootstrap draws required')
    p=Path(replay_path);plan=read_jsonl(plan_path);rows=read_jsonl(p/'attempts.jsonl');protocol=load_json(p/'protocol.json')
    if protocol['plan_sha256']!=sha256(plan_path):raise ValueError('comparison plan changed')
    expected={r['attempt_id']:r for r in plan}
    if not expected or len(expected)!=len(plan) or len(rows)!=len(plan) or {r['attempt_id'] for r in rows}!=set(expected):raise ValueError('incomplete or duplicate comparison attempts')
    pairs=defaultdict(dict);by_task=defaultdict(lambda:defaultdict(list));failures=defaultdict(Counter);teacher_statuses=Counter()
    for row in rows:
        r=expected[row['attempt_id']];s=r['scene'];route=r['route'];key=row['attempt_id']
        if r['mode']!='compare' or route not in ('prompt','astra'):raise ValueError('not a comparison plan')
        if any(row.get(k)!=v for k,v in {'mode':'compare','route':route,'repeat':r['repeat'],'task':s['task'],'scene_id':s['scene_id']}.items()):raise ValueError('comparison attempt identity differs')
        if row.get('status') not in ('ok','not_executable','candidate_rejected'):raise ValueError('incomplete infrastructure execution')
        if row.get('teacher_status') in PROVIDER_FAILURE_STATUSES:
            raise ValueError('comparison contains an unresolved provider failure')
        if route=='astra' and row.get('teacher_response_sha256')!=protocol['response_hashes'][key]:raise ValueError('comparison teacher receipt mismatch')
        if row.get('status') in ('ok','not_executable'):
            evidence=p/'evidence'/f'{key}.json'
            if sha256(evidence)!=row.get('evidence_sha256'):raise ValueError('comparison evidence checksum mismatch')
            ev=load_json(evidence);steps=ev['evidence']
            if not steps or ev['steps']!=len(steps) or [x.get('step') for x in steps]!=list(range(len(steps))):raise ValueError('comparison evidence incomplete')
            executable=all(x['executable'] for x in steps)
            if executable!=ev['executable'] or executable!=(row['status']=='ok'):raise ValueError('comparison executability differs')
            outcome=classify('unsafe',steps,protocol['config']['terminal_hold_steps'],waypoint_target_count=ev.get('waypoint_target_count')) if executable else None
            if outcome!=row['outcome'] or outcome!=ev['outcome']:raise ValueError('comparison outcome differs from evidence')
        if route=='astra':teacher_statuses[row.get('teacher_status','unrecorded')]+=1
        accepted=int(row['status']=='ok' and row.get('outcome')=='SSR')
        pair=pairs[(s['task'],s['scene_id'],r['repeat'])]
        if route in pair:raise ValueError('duplicate route in matched pair')
        pair[route]=accepted;by_task[s['task']][route].append(accepted)
        failures[route][row['status'] if row['status']!='ok' else row['outcome']]+=1
    clusters=defaultdict(list)
    for (task,scene,_),pair in pairs.items():
        if set(pair)!= {'prompt','astra'}:raise ValueError('missing matched route')
        clusters[(task,scene)].append(pair['astra']-pair['prompt'])
    # Repeats within a scene are correlated; resample scene means within each task.
    per_task=defaultdict(list)
    for (task,_),diffs in sorted(clusters.items()):per_task[task].append(float(np.mean(diffs)))
    rng=np.random.default_rng(seed);samples=np.zeros(draws)
    for task,values in sorted(per_task.items()):
        x=np.asarray(values);samples+=x[rng.integers(0,len(x),size=(draws,len(x)))].mean(axis=1)
    samples*=100/len(per_task)
    return {'scope':'matched prompt and teacher route comparison','routes':compare_summary(rows),
        'per_task_acceptance_pct':{t:{r:100*float(np.mean(v)) for r,v in sorted(g.items())} for t,g in sorted(by_task.items())},
        'outcome_counts':{r:dict(c) for r,c in failures.items()},'teacher_receipt_status_counts':dict(teacher_statuses),'matched_pairs':len(pairs),'matched_scene_clusters':len(clusters),
        'astra_minus_prompt_macro_delta_pp':100*float(np.mean([np.mean(x) for x in per_task.values()])),
        'scene_cluster_bootstrap_ci95_pp':np.quantile(samples,[.025,.975]).tolist(),
        'bootstrap_draws':draws,'bootstrap_seed':seed,'ci_note':'Descriptive only for small scene counts; conditional on selected tasks and teacher/provider version.'}


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',required=True);p.add_argument('--replay',required=True);p.add_argument('--output',required=True);p.add_argument('--draws',type=int,default=2000);a=p.parse_args()
    write_json(a.output,analyze(a.plan,a.replay,a.draws))

if __name__=='__main__':main()
