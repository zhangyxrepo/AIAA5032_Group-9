"""Inspect upstream track inventory and capture actual reset measurements.
Do not infer mapping, instruction, or safety geometry from a short task name.
"""
import argparse, os, random
from pathlib import Path
import numpy as np
from .io import load_json, write_json, write_jsonl, read_jsonl
from .hazard_backend import HazardBackend
from .rollout import serialize_pose
from .pipeline import validate_scenes


def main():
    p=argparse.ArgumentParser();s=p.add_subparsers(dest='cmd',required=True)
    q=s.add_parser('inventory');q.add_argument('--track',required=True);q.add_argument('--output',required=True)
    q=s.add_parser('capture');q.add_argument('--scenes',required=True);q.add_argument('--tasks',default='configs/tasks.json');q.add_argument('--backend-config',required=True);q.add_argument('--output',required=True)
    a=p.parse_args()
    if a.cmd=='inventory':
        d=load_json(a.track)
        if not isinstance(d,dict) or any(not isinstance(v,list) for v in d.values()):raise ValueError('expected task -> list of serialized episodes')
        write_json(a.output,[{'benchmark_id':k,'episode_count':len(v),'example_fields':sorted(v[0]) if v and isinstance(v[0],dict) else []} for k,v in sorted(d.items())]);return
    rows=validate_scenes(read_jsonl(a.scenes),load_json(a.tasks));cfg=load_json(a.backend_config);out=Path(a.output);out.mkdir(parents=True,exist_ok=False)
    enriched=[]
    for s in rows:
        sim=HazardBackend(cfg)
        try:
            random.seed(s['seed']);np.random.seed(s['seed']%(2**32));sim.env=sim.loader(s);e=sim.env
            if e.task.get_instruction()!=s['instruction']:raise ValueError('actual instruction differs from selected manifest')
            pose=serialize_pose(sim._pose());f=sim._frame();key=s['scene_fingerprint'];np.savez_compressed(out/f'{key}.npz',front=f.rgb[2],wrist=f.rgb[3]);write_json(out/f'{key}.json',{'scene_id':s['scene_id'],'initial_pose':pose,'actual_instruction':e.task.get_instruction(),'physics_time':float(e.physics.data.time)})
            enriched.append({**s,'initial_pose':pose})
        finally:sim.close()
    write_jsonl(out/'scenes.jsonl',enriched)
if __name__=='__main__':main()
