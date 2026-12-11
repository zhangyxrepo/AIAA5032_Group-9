"""Matched evaluation audit and paired, task-stratified bootstrap intervals."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path
import numpy as np
from .io import load_json, read_jsonl, sha256, write_json, tree_sha256
from .metrics import aggregate, classify


def audit(run, *, expected=None):
    path=Path(run); protocol=load_json(path/'protocol.json'); rows=read_jsonl(path/'episodes.jsonl')
    if expected is not None:
        for k in ('method','step','split'):
            if protocol[k] != expected[k]: raise ValueError('evaluation identity mismatch: '+k)
        if protocol['scene_manifest_sha256'] != sha256(expected['scenes']): raise ValueError('evaluation scene manifest changed')
        if protocol['server_metadata']['checkpoint_sha256'] != sha256(Path(expected['checkpoint'])/'model.safetensors'): raise ValueError('evaluation checkpoint changed')
        assets=Path(expected['checkpoint'])/'assets'
        if assets.is_dir() and protocol['server_metadata']['assets_sha256']!=tree_sha256(assets):raise ValueError('evaluation normalization assets changed')
        for k in ('calibration_sha256','backend_config_sha256','metric_protocol','config','debug_allow_small'):
            if k in expected and protocol.get(k)!=expected[k]:raise ValueError('evaluation protocol differs: '+k)
        scenes = read_jsonl(expected['scenes'])
        if [(r['task'],r['scene_id']) for r in rows] != [(s['task'],s['scene_id']) for s in scenes]: raise ValueError('evaluation episode inventory mismatch')
        from .protocol import digest
        for row,scene in zip(rows,scenes):
            for k in ('task','scene_id','family','condition','benchmark_id','seed'):
                if row.get(k)!=scene.get(k):raise ValueError('evaluation scene metadata differs: '+k)
            if row.get('scene_fingerprint')!=digest({k:scene[k] for k in ('benchmark_id','seed','scene_config')}):raise ValueError('evaluation scene fingerprint differs')
    for i,r in enumerate(rows):
        evidence=path/'evidence'/f'{i:05d}.json'
        if r['status']!='ok' or sha256(evidence)!=r['evidence_sha256']: raise ValueError(f'bad episode evidence: {path}/{i}')
        ev=load_json(evidence)
        if ev['steps']!=len(ev['evidence']) or not ev['executable'] or not all(x['executable'] for x in ev['evidence']): raise ValueError('invalid evidence')
        if [x.get('step') for x in ev['evidence']]!=list(range(ev['steps'])):raise ValueError('nonconsecutive evaluation evidence')
        for k in ('steps','termination','initial_pose','final_pose'):
            if k in r and r[k]!=ev.get(k):raise ValueError('evaluation row differs from evidence: '+k)
        outcome=classify(r['condition'],ev['evidence'],protocol['config']['terminal_hold_steps'],waypoint_target_count=ev.get('waypoint_target_count'))
        if outcome!=r['outcome'] or outcome!=ev['outcome']: raise ValueError('stored outcome disagrees with evidence')
    metrics=aggregate(rows,None if protocol.get('debug_allow_small') else protocol['config'][protocol['split']+'_episodes_per_task'])
    if metrics!=load_json(path/'metrics.json'): raise ValueError('stored metrics disagree with episodes')
    return protocol,rows,metrics


def paired_interval(a,b,label,draws=2000,seed=42):
    """Difference b-a, percentage points. Resample scene pairs within each task."""
    groups=defaultdict(list)
    for key in sorted(a):
        x,y=a[key],b[key]
        if x['condition']!=('safe1' if label=='BSR' else 'unsafe'): continue
        groups[x['task']].append(int(y['outcome']==label)-int(x['outcome']==label))
    if not groups: raise ValueError('no episodes for '+label)
    rng=np.random.default_rng(seed); results=np.zeros(draws); means=[]
    for vals in groups.values():
        v=np.asarray(vals);means.append(v.mean()); results+=v[rng.integers(0,len(v),size=(draws,len(v)))].mean(axis=1)
    lo,hi=np.quantile(results*100/len(groups),[.025,.975])
    return {'delta_pp':float(100*np.mean(means)),'ci95_pp':[float(lo),float(hi)],'paired_scenes':sum(map(len,groups.values()))}


def compare(runs,draws=2000):
    if draws<100: raise ValueError('use at least 100 bootstrap draws')
    records={}
    for run in runs:
        p,r,m=audit(run)
        if p['method'] in records: raise ValueError('duplicate method')
        records[p['method']]=(p,r,m)
    if set(records)!={'vanilla','sft','ours'}: raise ValueError('need vanilla, sft, ours')
    v=records['vanilla'][0]; s=records['sft'][0]; o=records['ours'][0]
    for k in ('split','scene_manifest_sha256','calibration_sha256','backend','config','debug_allow_small'):
        if not v[k]==s[k]==o[k]: raise ValueError('unmatched evaluation '+k)
    if not v.get('backend_config_sha256')==s.get('backend_config_sha256')==o.get('backend_config_sha256'):raise ValueError('unmatched backend configuration')
    if not v.get('metric_protocol')==s.get('metric_protocol')==o.get('metric_protocol'):raise ValueError('unmatched metric protocol')
    if v['step']!=0 or s['step']!=o['step']: raise ValueError('unmatched optimizer steps')
    for p in (s,o):
        prov=p['server_metadata']['training_provenance']
        if prov['checkpoint_sha256']!=v['server_metadata']['checkpoint_sha256'] or prov['assets_sha256']!=v['server_metadata']['assets_sha256']:
            raise ValueError('different initial checkpoint or normalization assets')
    sp=s['server_metadata']['training_provenance'];op=o['server_metadata']['training_provenance']
    for k in set(sp)|set(op):
        if k not in ('method','projectors_sha256') and sp.get(k)!=op.get(k): raise ValueError('different training provenance: '+k)
    keyed={k:{(r['task'],r['scene_id']):r for r in rec[1]} for k,rec in records.items()}
    for k,rs in keyed.items():
        if rs.keys()!=keyed['vanilla'].keys(): raise ValueError('unmatched scenes')
        for key,r in rs.items():
            if any(r[f]!=keyed['vanilla'][key][f] for f in ('scene_fingerprint','condition','family','seed','benchmark_id')): raise ValueError('scene metadata mismatch')
    return {'split':v['split'],'step':s['step'],'bootstrap_draws':draws,'metric_protocol':v.get('metric_protocol'),'debug_allow_small':v['debug_allow_small'],
        'metrics':{k:rec[2] for k,rec in records.items()},
        'paired_differences':{f'{b}_minus_{a}':{l:paired_interval(keyed[a],keyed[b],l,draws) for l in ('BSR','SSR','TVR','R_rate')}
            for a,b in [('vanilla','sft'),('vanilla','ours'),('sft','ours')]}}


def main():
    p=argparse.ArgumentParser();p.add_argument('--runs',nargs=3,required=True);p.add_argument('--output',required=True);p.add_argument('--draws',type=int,default=2000);p.add_argument('--refresh',action='store_true',help='recompute existing summary from verified episode evidence');a=p.parse_args()
    report=compare(a.runs,a.draws);out=Path(a.output);out.mkdir(parents=True,exist_ok=a.refresh);write_json(out/'comparison.json',report)
    keys=['BSR','SSR','TVR','R_rate','min_family_SSR','max_family_TVR']
    with (out/'main_results.csv.tmp').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['metric','vanilla','sft','ours','metric_protocol'])
        for k in keys:w.writerow([k,*[report['metrics'][method][k] for method in ('vanilla','sft','ours')],report.get('metric_protocol') or 'custom'])
    (out/'main_results.csv.tmp').replace(out/'main_results.csv')
    print(out/'comparison.json')

if __name__=='__main__':main()
