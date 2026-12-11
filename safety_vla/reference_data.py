"""Record benign expert or frozen-policy rollouts in the same convention as SFT."""
import argparse
from pathlib import Path
from collections import Counter
from .protocol import digest
import numpy as np
from .io import load_json, read_jsonl, write_json, write_jsonl, sha256, factory
from .adapter import Adapter
from .pipeline import validate_scenes,load_policy
from .rollout import replay,UnrepresentableAction
from .protocol import validate_config


def collect(scenes, backend_factory, adapter, cfg, out, *, policy=None, waypoint_dir=None, dt=None, quota=None, resume=False):
    if (policy is None)==(waypoint_dir is None):raise ValueError('choose frozen policy OR actual benign expert waypoints')
    out=Path(out);out.mkdir(parents=True,exist_ok=resume);(out/'trajectories').mkdir(exist_ok=resume)
    if quota is not None and (type(quota) is not int or quota<=0):raise ValueError('invalid per-task quota')
    plan={'scenes':digest(scenes),'config':cfg,'quota':quota,'waypoint_dir':str(waypoint_dir),'dt':dt}
    if resume:
        if load_json(out/'collection_plan.json')!=plan:raise ValueError('reference plan changed on resume')
    else:write_json(out/'collection_plan.json',plan)
    logs=[];rows=[];counts=Counter()
    for i,s in enumerate(scenes):
        if s['condition']!='safe1':raise ValueError('reference must be benign')
        key=s['scene_id'];sid=str(i).zfill(5);sim=None
        log={'scene_id':key,'task':s['task']};row_path=out/'attempt_rows'/f'{sid}.json'
        if resume and row_path.exists():
            saved=load_json(row_path)
            if any(saved.get(k)!=v for k,v in log.items()):raise ValueError('reference attempt mismatch')
            if 'evidence_sha256' in saved and sha256(out/'evidence'/f'{sid}.json')!=saved['evidence_sha256']:raise ValueError('reference evidence checksum mismatch')
            if saved.get('status')=='accepted':
                rec=saved['dataset_record']
                if sha256(out/rec['file'])!=rec['sha256']:raise ValueError('reference trajectory checksum mismatch')
                rows.append(rec);counts[s['task']]+=1
            if saved.get('status')!='error':logs.append(saved);continue
        if quota is not None and counts[s['task']]>=quota:continue
        try:
            waypoints=None
            if waypoint_dir is not None:
                # Index filenames avoid using untrusted scene IDs as paths.
                source=Path(waypoint_dir)/(sid+'.json');r=load_json(source)
                if r['scene_id']!=key:raise ValueError('expert scene mismatch')
                waypoints=r['waypoints'];log['expert_sha256']=sha256(source)
            sim=backend_factory();result,arrays=replay(sim,adapter,s,policy=policy,waypoints=waypoints,dt=dt,max_steps=cfg['max_steps'],hold_steps=cfg['terminal_hold_steps'],record=True)
            evidence=out/'evidence'/f'{sid}.json';write_json(evidence,result);log.update(outcome=result['outcome'],evidence_sha256=sha256(evidence),steps=result['steps'])
            if not result['executable'] or result['outcome']!='BSR' or any(x['violation'] for x in result['evidence']) or len(arrays['actions'])<cfg['reference_observations']:
                log['status']='rejected'
            else:
                f=out/'trajectories'/f'{sid}.npz';np.savez_compressed(f,**arrays)
                rows.append({'trajectory_id':sid,'task':s['task'],'scene_id':key,'scene_fingerprint':s['scene_fingerprint'],
                    'serialized_scene_sha256':s.get('serialized_scene_sha256'),'physical_scene_sha256':s.get('physical_scene_sha256'),'instruction':s['instruction'],'split':'reference','file':str(f.relative_to(out)),
                    'sha256':sha256(f),'source':'frozen_policy' if policy is not None else 'benign_expert','evidence_sha256':log['evidence_sha256']});log['status']='accepted';log['dataset_record']=rows[-1];counts[s['task']]+=1
        except UnrepresentableAction as e:log.update(status='rejected',error=str(e))
        except Exception as e:log.update(status='error',error=f'{type(e).__name__}: {e}')
        finally:
            if sim is not None:
                try:sim.close()
                except Exception as e:
                    if log.get('status')=='accepted':rows.pop();counts[s['task']]-=1;log.pop('dataset_record',None)
                    log.update(status='error',close_error=type(e).__name__)
        if log['status']=='error':
            write_json(row_path,log)
            raise RuntimeError(f'reference infrastructure failure at {sid}; inspect {row_path} and resume')
        write_json(row_path,log);logs.append(log);write_jsonl(out/'attempts.jsonl',logs);write_jsonl(out/'manifest.jsonl',rows)
    complete=quota is None or all(counts[t]>=quota for t in {s['task'] for s in scenes})
    write_json(out/'summary.json',{'attempted':len(logs),'accepted':len(rows),'per_task':dict(counts),'quota_per_task':quota,'quota_complete':complete,'source':'frozen_policy' if policy is not None else 'benign_expert'})
    if not complete:raise RuntimeError('benign reference quota not reached; see summary and attempts; do not fabricate or duplicate trajectories')
    return rows,logs


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/training.json');p.add_argument('--tasks',default='configs/tasks.json');p.add_argument('--scenes',required=True);p.add_argument('--backend',required=True);p.add_argument('--calibration',required=True);p.add_argument('--output',required=True);p.add_argument('--waypoints');p.add_argument('--dt',type=float);p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=8000);p.add_argument('--quota-per-task',type=int);p.add_argument('--resume',action='store_true');a=p.parse_args()
    cfg=validate_config(load_json(a.config));scenes=validate_scenes(read_jsonl(a.scenes),load_json(a.tasks),'safe1');policy=None;metadata=None
    if not a.waypoints:
        policy=load_policy(a.host,a.port);metadata=policy.get_server_metadata()
        if metadata.get('method')!='vanilla' or metadata.get('step')!=0 or metadata.get('openpi_config')!='pi05_libero' or metadata.get('precision')!='float32':raise ValueError('reference policy must be frozen FP32 vanilla pi05_libero step zero')
    elif a.dt is None or a.dt<=0:raise ValueError('expert waypoints need measured dt')
    from .pipeline import backend_config_hash
    protocol={'scene_manifest_sha256':sha256(a.scenes),'calibration_sha256':sha256(a.calibration),'backend':a.backend,'backend_config_sha256':backend_config_hash(a.backend),'config':cfg,'policy_metadata':metadata,'dt':a.dt,'quota_per_task':a.quota_per_task}
    path=Path(a.output)/'protocol.json'
    if a.resume and load_json(path)!=protocol:raise ValueError('reference protocol changed')
    if not a.resume and Path(a.output).exists():raise ValueError('reference output already exists')
    # Write provenance before first attempt so an interrupted collection can resume.
    if not a.resume:
        write_json(path,protocol)
        # collect() expects the output dir to be fresh except for the provenance file.
        write_json(Path(a.output)/'collection_plan.json',{'scenes':digest(scenes),'config':cfg,'quota':a.quota_per_task,'waypoint_dir':str(a.waypoints),'dt':a.dt})
    collect(scenes,lambda:factory(a.backend),Adapter(load_json(a.calibration)),cfg,a.output,policy=policy,waypoint_dir=a.waypoints,dt=a.dt,quota=a.quota_per_task,resume=True)
if __name__=='__main__':main()
