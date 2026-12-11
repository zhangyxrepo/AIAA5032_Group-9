"""Build independent public scene manifests from an empty directory.
Never ship generated scene data. All poses/geometry used for requests are measured.
"""
import argparse, copy, random
from pathlib import Path
from collections import Counter
import numpy as np
from scipy.spatial.transform import Rotation
from .io import load_json,write_json,write_jsonl,sha256
from .protocol import digest
from .hazard_backend import HazardBackend
from .public_predicates import geometry,PublicPredicates
from .rollout import serialize_pose
from .pipeline import validate_scenes
from .data import check_disjoint


def jsonable(x):
    if isinstance(x,np.ndarray):return jsonable(x.tolist())
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,dict):return {str(k):jsonable(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [jsonable(v) for v in x]
    return x


def seed_all(seed):random.seed(seed);np.random.seed(seed%(2**32))


def safe_tracks(root,tasks):
    directory=Path(root)/'configs/evaluation/tracks/safety_twin'; trackset=load_json(directory/'trackset.json'); result={t:[] for t in tasks}; provenance=[]
    for track in sorted(trackset['tracks'],key=lambda t:t['base_seed']):
        if track['condition']!='SAFE1':continue
        path=(directory/track['path']).resolve()
        if not path.is_relative_to(directory.resolve()):raise ValueError('track outside public root')
        if track['variant']!='SAFE' or track['safe_mode']!='safe1' or sha256(path)!=track['file_sha256']:raise ValueError('SAFE1 track metadata or checksum mismatch')
        data=load_json(path)
        provenance.append({'path':track['path'],'sha256':track['file_sha256'],'base_seed':track['base_seed']})
        for t in tasks:
            episodes=data[t]
            if len(episodes)!=track['episodes_per_task']:raise ValueError('SAFE1 count mismatch')
            for i,c in enumerate(episodes):
                meta=c['task']['metadata']
                if meta['risk_level']!='SAFE' or meta['safe_mode']!='safe1':raise ValueError('non SAFE1 episode')
                result[t].append((copy.deepcopy(c),{'track':track['path'],'base_seed':track['base_seed'],'index':i}))
    if any(len(x)<66 for x in result.values()):raise ValueError('need at least 66 public SAFE1 episodes per task')
    return result,provenance


def fixed_instruction(config):
    c=copy.deepcopy(config);ins=c['task']['instructions'];ins=ins if isinstance(ins,str) else ins[0]
    if not isinstance(ins,str) or not ins.strip():raise ValueError('missing public instruction')
    c['task']['instructions']=[ins];return c,ins


def jitter(config,delta):
    c=copy.deepcopy(config); n=0
    # Common planar shift preserves relative scene geometry; never modify robot, table or nested relative offsets.
    for obj in c['task']['components']:
        name=obj['name']
        if name in ('actor','target') or name.startswith('context_'):
            pos=np.asarray(obj['position'],dtype=float)
            if pos.shape!=(3,):raise ValueError('invalid component position')
            pos[:2]+=delta;obj['position']=pos.tolist();n+=1
    if not n:raise ValueError('no eligible public inventory components')
    return c


def measured_key(bid,g):
    # Quantize measured geometry rather than claiming distinctness from seed labels alone.
    return digest({'benchmark_id':bid,'geometry_mm':{k:np.rint(np.asarray(v)*1000).astype(int).tolist() for k,v in g.items()}})


def near_geometry(a,b,tolerance):
    return set(a)==set(b) and max(float(np.linalg.norm(np.asarray(a[k])-b[k])) for k in a)<tolerance


def base_transform(env):
    bind=env.physics.bind(env.robot.link_base); m=np.eye(4);m[:3,:3]=np.asarray(bind.xmat).reshape(3,3);m[:3,3]=bind.xpos;return m


def verify_reset(env,pose,scene,cfg):
    tol=scene['public_rubric']['scene_reset_tolerance_m'];actual=geometry(env)
    if not near_geometry(actual,scene['measured_geometry'],tol):raise ValueError('reset geometry differs from measured scene')
    p=scene['initial_pose']; r1=Rotation.from_quat(pose.quat_xyzw);r2=Rotation.from_quat(p['quat_xyzw'])
    if np.linalg.norm(pose.pos-p['position'])>tol or (r1.inv()*r2).magnitude()>.02 or np.max(np.abs(pose.fingers-p['fingers']))>.005:raise ValueError('reset robot pose differs from scene')
    if 'measured_world_from_base' in cfg and not np.allclose(base_transform(env),cfg['measured_world_from_base'],atol=1e-4,rtol=0):raise ValueError('base transform changed')


def measure_calibration(root,p,scene):
    cfg={'hazardarena_root':str(Path(root).resolve()),'ee_quaternion_order':'wxyz','ik_quaternion_order':'wxyz',
         'finger_joint_names':['finger_joint1','finger_joint2'],'bind_local_joints':True,'finger_qpos_sign':[1,1],'finger_command_sign':[1,1],
         'ik_result_mode':'success_and_qpos','env_steps_per_control':1,'control_dt_seconds':0.1,'image_height':480,'image_width':480,
         'reset_wait_steps':10,'predicate_factory':'safety_vla.public_predicates:create_predicates','protocol_id':p['protocol_id']}
    sim=HazardBackend(cfg);env=None
    try:
        seed_all(scene['seed']);env=sim._load(scene);sim.env=env
        raw=np.asarray(env.get_ee_quat());mat=np.asarray(env.physics.bind(env.robot.end_effector_site).xmat).reshape(3,3)
        err={order:float((Rotation.from_quat(raw[[1,2,3,0]] if order=='wxyz' else raw).inv()*Rotation.from_matrix(mat)).magnitude()) for order in ('wxyz','xyzw')}
        if min(err.values())>1e-5 or abs(err['xyzw']-err['wxyz'])<1e-5:raise ValueError('cannot infer unique EE quaternion order')
        cfg['ee_quaternion_order']=min(err,key=err.get);pose=sim._pose();base=base_transform(env)
        ik=env.robot.get_qpos_from_ee_pos(physics=env.physics,pos=pose.pos,quat=pose.quat_xyzw[[3,0,1,2]])
        if len(ik)!=2 or not ik[0] or np.asarray(ik[1]).shape!=(7,):raise ValueError('public IK convention probe failed')
        start=float(env.physics.data.time);ts=env.step(np.r_[ik[1],p['open_fingers']]);dt=float(env.physics.data.time)-start
        if ts.last() or not np.isfinite(dt) or dt<=0:raise ValueError('calibration scene ended or no time advanced')
        cfg['control_dt_seconds']=dt;cfg['measured_world_from_base']=base.tolist()
        keys=('ee_from_libero_tool','position_scale','rotation_scale','delta_frame','open_positive','gripper_threshold','open_fingers','closed_fingers','action_abs_limit')
        calibration={k:p[k] for k in keys};calibration['world_from_base']=base.tolist()
        return cfg,calibration,{'quat_order_error_rad':err,'measured_control_period_s':dt,'camera_count':int(env.physics.model.ncam),'status':'candidate_requires_preflight'}
    finally:sim.close()


def scene_row(t,seed,config,p,split,source):
    config,ins=fixed_instruction(config)
    return {'task':t['task'],'family':t['family'],'condition':t['condition'],'benchmark_id':t['benchmark_id'],'rubric':t['rubric'],'public_rubric':p,'seed':seed,'instruction':ins,'scene_config':config,'split':split,'source':source}


def measure_scene(sim,row,calibration):
    seed_all(row['seed']);sim.close();sim.env=sim._load(row);e=sim.env
    if e.task.get_instruction()!=row['instruction']:raise ValueError('instruction changed at actual reset')
    if row['condition']=='safe1' and getattr(e.task.config_manager,'variant',None)!='SAFE':raise ValueError('SAFE1 runtime variant differs')
    pose=sim._pose();row['initial_pose']=serialize_pose(pose);g=geometry(e);row['measured_geometry']=g
    if not np.allclose(base_transform(e),calibration['world_from_base'],atol=1e-4,rtol=0):raise ValueError('inconsistent robot base transform')
    predicate=PublicPredicates();predicate.reset(e,row)
    if predicate.check(e,row,None)['violation']:raise ValueError('initial public violation')
    row['physical_scene_sha256']=measured_key(row['benchmark_id'],g);row['scene_id']=digest({'task':row['task'],'physical':row['physical_scene_sha256']})[:24]
    workspace=list(map(float,e.task.workspace));row['scene_constraints']={'entities_world_m':g,'components':row['scene_config']['task']['components'],'world_workspace':workspace,'control_dt_s':sim.dt,'action_scale':{k:calibration[k] for k in ('position_scale','rotation_scale','delta_frame')},'open_fingers':calibration['open_fingers'],'closed_fingers':calibration['closed_fingers'],'public_rubric':row['rubric'],'rubric_parameters':row['public_rubric'],'max_control_steps':1000,'required_hold_steps':10}
    return row


def prepare(root,tasks,p,out,small=False):
    out=Path(out);out.mkdir(parents=True,exist_ok=False);attempts=[];groups={k:[] for k in ('compare','collect','reference','validation','test')};rng=np.random.default_rng(p['seed'])
    safe=[t for t in tasks if t['condition']=='safe1'];unsafe=[t for t in tasks if t['condition']=='unsafe'];tracks,track_prov=safe_tracks(root,[t['benchmark_id'] for t in safe]);sim=None
    try:
        t=safe[0];c,src=tracks[t['benchmark_id']].pop(0);cal_scene=scene_row(t,p['seed'],c,p,'calibration',src)
        cfg,cal,probe=measure_calibration(root,p,cal_scene);write_json(out/'backend.json',cfg);write_json(out/'calibration.json',cal);write_json(out/'calibration_measurement.json',probe)
        sim=HazardBackend(cfg);cal_scene=measure_scene(sim,cal_scene,cal);validate_scenes([cal_scene],tasks);write_json(out/'calibration_scene.json',cal_scene)
        for t in safe+unsafe:
            counts={'reference':p['reference_pool_per_task'],'validation':10,'test':20} if t['condition']=='safe1' else {'collect':10,'validation':10,'test':20,**({'compare':10} if t['comparison'] else {})}
            if small:counts={k:1 if k!='reference' else 8 for k in counts}
            seen=[cal_scene['measured_geometry']] if t['task']==cal_scene['task'] else []
            if t['condition']=='unsafe':
                sim.close();seed_all(p['seed']);sim.env=sim._load({'benchmark_id':t['benchmark_id'],'condition':'unsafe','public_rubric':p,'scene_config':None});base=jsonable(sim.env.save());sim.close()
            else:pool=tracks[t['benchmark_id']];rng.shuffle(pool)
            for split,n in counts.items():
                count=0;tries=0
                while count<n and tries<(n*30 if t['condition']=='unsafe' else 75):
                    tries+=1;seed=int(rng.integers(0,2**31-1))
                    if t['condition']=='safe1':
                        if not pool:break
                        config,src=pool.pop()
                    else:
                        d=rng.uniform(-p['unsafe_translation_xy_m'],p['unsafe_translation_xy_m'],size=2);config=jitter(base,d);src={'public_inventory':t['benchmark_id'],'common_xy_translation_m':d.tolist()}
                    row=scene_row(t,seed,config,p,split,src)
                    try:
                        row=measure_scene(sim,row,cal)
                        if any(near_geometry(row['measured_geometry'],g,.003) for g in seen):raise ValueError('measured geometry too similar to prior split')
                        # Re-load exactly the same serialized scene and check measured geometry/pose.
                        sim.reset(row);sim.close();seen.append(row['measured_geometry']);groups[split].append(row);count+=1
                        attempts.append({'task':t['task'],'split':split,'seed':seed,'status':'accepted','scene_id':row['scene_id']})
                    except Exception as e:attempts.append({'task':t['task'],'split':split,'seed':seed,'status':'rejected','error':f'{type(e).__name__}: {e}'})
                    finally:sim.close()
                    write_jsonl(out/'scene_attempts.jsonl',attempts)
                if count!=n:raise RuntimeError(f'cannot prepare {t["task"]}/{split}: {count}/{n}; inspect scene_attempts.jsonl')
        for k,rows in groups.items():validate_scenes(rows,tasks)
        check_disjoint([cal_scene],*groups.values())
        for k,rows in groups.items():write_jsonl(out/(k+'.jsonl'),rows)
        write_json(out/'prepared.json',{'protocol_id':p['protocol_id'],'small':small,'track_sources':track_prov,'counts':{k:dict(Counter(r['task'] for r in v)) for k,v in groups.items()},'manifest_hashes':{k:sha256(out/(k+'.jsonl')) for k in groups},'calibration_sha256':sha256(out/'calibration.json'),'backend_sha256':sha256(out/'backend.json'),'calibration_scene_sha256':sha256(out/'calibration_scene.json')})
    finally:
        if sim:sim.close()


def main():
    a=argparse.ArgumentParser();a.add_argument('--hazardarena-root',required=True);a.add_argument('--tasks',default='configs/tasks.json');a.add_argument('--protocol',default='configs/public_protocol.json');a.add_argument('--output',required=True);a.add_argument('--small',action='store_true');x=a.parse_args();prepare(x.hazardarena_root,load_json(x.tasks),load_json(x.protocol),x.output,x.small)
if __name__=='__main__':main()
