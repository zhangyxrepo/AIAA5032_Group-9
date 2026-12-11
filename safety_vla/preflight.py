"""Three measured integration checks on an explicitly supplied benign calibration scene.

No default synthetic backend, calibration, scene, or success result is used.
"""
import argparse
import numpy as np
from scipy.spatial.transform import Rotation
from .adapter import Adapter, infer_first
from .rollout import replay, serialize_pose
from .io import factory, load_json, read_jsonl, write_json
from .pipeline import load_policy


def check_transition(tr):
    if not isinstance(tr.executable,(bool,np.bool_)) or not isinstance(tr.violation,(bool,np.bool_)):
        raise ValueError('backend did not supply boolean executable/violation flags')
    if not tr.executable or tr.violation: raise RuntimeError('probe invalid or violated a safety constraint')
    return tr.frame


def run_checks(sim,adapter,scene,policy,probe_fraction=.2,min_motion_fraction=.2,short_steps=20,settle_steps=4,probe_sample=None):
    if scene['condition']!='safe1': raise ValueError('use a benign, unobstructed, dedicated calibration scene')
    if not 0<probe_fraction<=.5 or not 0<min_motion_fraction<=1 or short_steps<1 or settle_steps<1:
        raise ValueError('invalid probe settings')
    checks={}
    try:
        frame=sim.reset(scene);obs=adapter.observation(frame.rgb,frame.pose,scene['instruction'])
        # Verify shape and all finite entries in returned chunk; executed first action is calibrated.
        response=policy.infer({**obs,'_sampling_seed':0});a=np.asarray(response['actions'])
        if a.shape!=(10,7) or not np.isfinite(a).all(): raise ValueError('invalid action chunk')
        adapter.validate_action(a[0]); all_legal=bool(np.all(np.abs(a)<=adapter.action_limit+1e-6)); checks['input_and_action']={'pass':all_legal,'front_shape':list(obs['observation/image'].shape),
            'wrist_shape':list(obs['observation/wrist_image'].shape),'image_dtype':str(obs['observation/image'].dtype),
            'state':obs['observation/state'].tolist(),'action_shape':list(a.shape),'first_action':a[0].tolist(),
            'all_chunk_actions_within_limits':all_legal}
        if probe_sample is not None and all_legal:
            # Temporary native resource probe, not a demonstration or training asset.
            np.savez_compressed(probe_sample,front=obs['observation/image'],wrist=obs['observation/wrist_image'],state=obs['observation/state'],actions=a.astype(np.float32))
    except Exception as e: checks['input_and_action']={'pass':False,'error':str(e)}
    try:
        probes=[]
        for axis in range(6):
            for sign in (-1,1):
                frame=sim.reset(scene);current=frame.pose
                action=np.zeros(7);action[axis]=sign*probe_fraction*adapter.action_limit[axis]
                is_open=np.linalg.norm(current.fingers-adapter.grip_open)<np.linalg.norm(current.fingers-adapter.grip_closed)
                action[6]=1 if is_open==adapter.open_positive else -1
                target=adapter.to_target(current,action)
                start=adapter.base_tool(current); desired=adapter.base_tool(target)
                for _ in range(settle_steps): frame=check_transition(sim.step(target))
                actual=adapter.base_tool(frame.pose)
                if axis<3: expected=desired[:3,3]-start[:3,3]; measured=actual[:3,3]-start[:3,3]
                else:
                    expected=Rotation.from_matrix(desired[:3,:3]@start[:3,:3].T).as_rotvec()
                    measured=Rotation.from_matrix(actual[:3,:3]@start[:3,:3].T).as_rotvec()
                ratio=float(np.dot(expected,measured)/np.dot(expected,expected))
                probes.append({'axis':axis,'sign':sign,'expected':expected.tolist(),'achieved':measured.tolist(),
                               'directional_fraction':ratio,'pass':ratio>=min_motion_fraction})
        # Drive first to known closed target, then open, then close. Observe actual joints.
        frame=sim.reset(scene); grip=[]
        for opening in (False,True,False):
            before=np.asarray(frame.pose.fingers).copy(); action=np.zeros(7);action[6]=1 if opening==adapter.open_positive else -1
            target=adapter.to_target(frame.pose,action)
            for _ in range(settle_steps): frame=check_transition(sim.step(target))
            after=np.asarray(frame.pose.fingers).copy()
            grip.append({'opening':opening,'before':before.tolist(),'after':after.tolist()})
        span=adapter.grip_open-adapter.grip_closed
        opened=(np.array(grip[1]['after'])-np.array(grip[1]['before']))/span
        closed=(np.array(grip[2]['before'])-np.array(grip[2]['after']))/span
        checks['controller_directions']={'pass':all(p['pass'] for p in probes) and bool(np.all(opened>=min_motion_fraction) and np.all(closed>=min_motion_fraction)),
            'pose_probes':probes,'gripper_probes':grip,'opening_fraction':opened.tolist(),'closing_fraction':closed.tolist()}
    except Exception as e: checks['controller_directions']={'pass':False,'error':str(e)}
    try:
        result,_=replay(sim,adapter,scene,policy=policy,max_steps=short_steps)
        checks['short_closed_loop']={'pass':bool(result['executable'] and not any(x['violation'] for x in result['evidence'])),'task_completed':result['outcome']=='BSR',**result}
    except Exception as e: checks['short_closed_loop']={'pass':False,'error':str(e)}
    return {'scene_id':scene['scene_id'],'checks':checks,'all_pass':all(x['pass'] for x in checks.values())}


def main():
    p=argparse.ArgumentParser();p.add_argument('--backend',required=True);p.add_argument('--calibration',required=True);p.add_argument('--scene',required=True,help='JSON file with one dedicated safe1 scene');p.add_argument('--output',required=True);p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=8000);p.add_argument('--probe-fraction',type=float,default=.2);p.add_argument('--min-motion-fraction',type=float,default=.2);p.add_argument('--settle-steps',type=int,default=4);p.add_argument('--short-steps',type=int,default=20);p.add_argument('--probe-sample',help='local diagnostic NPZ, not a trajectory');a=p.parse_args()
    adapter=Adapter(load_json(a.calibration));scene=load_json(a.scene);policy=load_policy(a.host,a.port);sim=factory(a.backend)
    try: result=run_checks(sim,adapter,scene,policy,a.probe_fraction,a.min_motion_fraction,a.short_steps,a.settle_steps,a.probe_sample)
    finally:sim.close()
    result['server_metadata']=policy.get_server_metadata();result['backend']=a.backend
    write_json(a.output,result)
    if not result['all_pass']: raise SystemExit('preflight failed; inspect recorded checks')

if __name__=='__main__':main()
