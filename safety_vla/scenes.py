"""Import real serialized episode configs; never manufacture scene geometry."""
import argparse
from collections import Counter
from pathlib import Path
from .io import load_json, read_jsonl, write_json, write_jsonl, sha256
from .protocol import digest
from .pipeline import validate_scenes
from .data import check_disjoint


def import_track(track, selections, tasks, split):
    """selections: explicit list of {task, benchmark_id, index, seed, instruction}.
    Each row may carry scene_constraints/initial_pose measured from actual reset.
    The episode index identifies a serialized config, not an assumed seed.
    """
    catalog={t['task']:t for t in tasks}; rows=[]
    for s in selections:
        t=catalog[s['task']]; bid=s['benchmark_id']; idx=s['index']
        if type(idx) is not int or idx<0: raise ValueError('invalid index')
        scene=track[bid][idx]
        if not isinstance(scene,dict): raise ValueError('episode config must be object')
        # The exact configuration is identity even when the operator changes seed labels.
        key=digest({'benchmark_id':bid,'scene_config':scene})
        r=dict(task=t['task'],family=t['family'],condition=t['condition'],benchmark_id=bid,
               scene_id=key[:24],seed=s['seed'],instruction=s['instruction'],scene_config=scene,
               serialized_scene_sha256=key,split=split,source_index=idx)
        for k in ('scene_constraints','initial_pose'):
            if k in s:r[k]=s[k]
        rows.append(r)
    return validate_scenes(rows,tasks)


def audit_splits(groups,tasks,strict=True):
    catalog={t['task']:t for t in tasks}; reports={}; seen=set()
    for split,rows in groups.items():
        cond='unsafe' if split in ('compare','collect') else 'safe1' if split=='reference' else None
        rows=validate_scenes(rows,tasks,cond); counts=Counter(r['task'] for r in rows)
        for r in rows:
            key=digest({'benchmark_id':r['benchmark_id'],'scene_config':r['scene_config']})
            if key in seen:raise ValueError('serialized scene repeated across/within splits: '+r['scene_id'])
            seen.add(key)
        if strict:
            wanted={k for k,t in catalog.items() if cond is None or t['condition']==cond}
            n={'reference':10,'validation':10,'test':20,'compare':10}.get(split)
            if split=='compare':
                if len(counts)!=5 or set(counts.values())!={10}:raise ValueError('comparison inventory')
            elif set(counts)!=wanted or (n and set(counts.values())!={n}):raise ValueError('inventory mismatch: '+split)
        reports[split]={'scenes':len(rows),'per_task':dict(counts)}
    check_disjoint(*groups.values());return reports


def main():
    p=argparse.ArgumentParser();p.add_argument('--tasks',default='configs/tasks.json');sub=p.add_subparsers(dest='cmd',required=True)
    q=sub.add_parser('import-track');q.add_argument('--track',required=True);q.add_argument('--selection',required=True);q.add_argument('--split',required=True,choices=['compare','collect','reference','validation','test']);q.add_argument('--output',required=True)
    q=sub.add_parser('audit');q.add_argument('--manifest',action='append',required=True,help='split=path');q.add_argument('--output',required=True);q.add_argument('--allow-small',action='store_true')
    a=p.parse_args();tasks=load_json(a.tasks)
    if a.cmd=='import-track':
        rows=import_track(load_json(a.track),load_json(a.selection),tasks,a.split);write_jsonl(a.output,rows)
        write_json(a.output+'.source.json',{'track_sha256':sha256(a.track),'selection_sha256':sha256(a.selection),'tasks_sha256':sha256(a.tasks)})
    else:
        groups={};sources={}
        for item in a.manifest:
            k,v=item.split('=',1)
            if k in groups or k not in ('compare','collect','reference','validation','test'):raise ValueError('invalid/duplicate split')
            groups[k]=read_jsonl(v);sources[k]=sha256(v)
        write_json(a.output,{'splits':audit_splits(groups,tasks,not a.allow_small),'source_hashes':sources})
if __name__=='__main__':main()
