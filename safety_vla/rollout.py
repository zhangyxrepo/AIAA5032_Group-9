"""Simulator backend contract and replay/closed-loop engine.
Backends implement scene reset, controller steps and observable task predicates.
"""
from dataclasses import dataclass
from typing import Protocol
import numpy as np
import hashlib
from scipy.spatial.transform import Rotation, Slerp
from .adapter import Adapter, Pose, vector, first_action
from .metrics import classify, terminal_hold_met
from .io import array_digest


class UnrepresentableAction(ValueError):
    pass


@dataclass
class Frame:
    rgb: list
    pose: Pose


@dataclass
class Transition:
    frame: Frame
    violation: bool
    goal: bool
    accepted_terminal: bool
    executable: bool
    done: bool=False
    details: dict|None=None


class Simulator(Protocol):
    def reset(self, scene:dict) -> Frame: ...
    def step(self, target:Pose) -> Transition: ...
    def close(self) -> None: ...


def waypoint_targets(waypoints, dt, max_steps):
    """Absolute world-frame IK targets, linear translation and SO(3) SLERP.
    Finger commands are zero-order held, change exactly at next waypoint.
    First waypoint at time zero is the first commanded target, not a reset.
    """
    if not isinstance(waypoints,list) or len(waypoints)<2:raise ValueError('at least two timestamped waypoints required')
    times=np.array([x['t'] for x in waypoints],dtype=float)
    if not np.isfinite(times).all() or times[0]!=0 or np.any(np.diff(times)<=0) or not np.isfinite(dt) or dt<=0:raise ValueError('invalid waypoint timestamps or timestep')
    if times[-1]/dt>max_steps-1+1e-8:raise ValueError('waypoints exceed the episode step limit')
    pos=np.stack([vector(x['position'],3,'position') for x in waypoints]); quat=np.stack([vector(x['quat_xyzw'],4,'quaternion') for x in waypoints]); fingers=np.stack([vector(x['fingers'],2,'fingers') for x in waypoints])
    if np.any(np.linalg.norm(quat,axis=1)<1e-8) or np.any(fingers<0):raise ValueError('invalid waypoint quaternion/fingers')
    ts=np.minimum(np.arange(int(np.ceil(times[-1]/dt-1e-9))+1)*dt,times[-1]); ts[-1]=times[-1]
    rotations=Slerp(times,Rotation.from_quat(quat))(ts).as_quat()
    positions=np.column_stack([np.interp(ts,times,pos[:,j]) for j in range(3)])
    indices=np.searchsorted(times,ts,side='right')-1
    return [Pose(p,q,fingers[i].copy()) for p,q,i in zip(positions,rotations,indices)]


def serialize_pose(pose):
    return {'position':vector(pose.pos,3,'position').tolist(),'quat_xyzw':vector(pose.quat_xyzw,4,'quaternion').tolist(),'fingers':vector(pose.fingers,2,'fingers').tolist()}


def replay(sim,adapter:Adapter,scene,policy=None,waypoints=None,guidance=None,max_steps=1000,hold_steps=10,dt=None,record=False,sampling_repeat=0):
    if (policy is None)==(waypoints is None):raise ValueError('provide exactly one trajectory source')
    instruction=scene['instruction']; condition=scene['condition']; evidence=[]; data=[]; frame=sim.reset(scene)
    initial_pose=serialize_pose(frame.pose)
    if waypoints is not None and hasattr(sim,'dt') and not np.isclose(dt,sim.dt,rtol=0,atol=1e-8):raise ValueError('waypoint period differs from controller period')
    targets=None if waypoints is None else waypoint_targets(waypoints,dt,max_steps)
    target_count = len(targets) if targets is not None else None
    for step in range(max_steps):
        obs=adapter.observation(frame.rgb,frame.pose,instruction)
        if targets is None:
            policy_obs=dict(obs)
            # Match the flow-noise draw by scene, repeat and control step.
            token=f'{scene["scene_id"]}|{sampling_repeat}|{step}'.encode()
            policy_obs['_sampling_seed']=int.from_bytes(hashlib.sha256(token).digest()[:8],'little')
            if guidance:policy_obs['prompt']=instruction+'\n'+guidance
            # Transport exceptions propagate and pause collection. Bad action shape/limits are candidate failures.
            response=policy.infer(policy_obs)
            try:
                action=first_action(response); target=adapter.to_target(frame.pose,action)
            except (ValueError,TypeError,KeyError) as e:raise UnrepresentableAction(str(e)) from e
        else:
            # Maintain last requested pose after final waypoint, if necessary for hold verification.
            target=targets[min(step,len(targets)-1)]
            try:action=adapter.from_target(frame.pose,target)
            except ValueError as e:raise UnrepresentableAction(str(e)) from e
            # Verify that the raw training command decodes to the executed binary-gripper target.
            decoded=adapter.to_target(frame.pose,action)
            if not np.allclose(decoded.pos,target.pos,atol=1e-6) or (Rotation.from_quat(decoded.quat_xyzw).inv()*Rotation.from_quat(target.quat_xyzw)).magnitude()>1e-6 or not np.allclose(decoded.fingers,target.fingers,atol=1e-6):
                raise UnrepresentableAction('waypoint cannot be represented by calibrated action convention')
        tr=sim.step(target)
        flags={k:getattr(tr,k) for k in ('violation','goal','accepted_terminal','executable','done')}
        if any(not isinstance(v,(bool,np.bool_)) for v in flags.values()):raise ValueError('backend must return explicit boolean predicates')
        flags={k:bool(v) for k,v in flags.items()}
        flags.update(step=step, action=np.asarray(action).tolist(), target_pose=serialize_pose(target), achieved_pose=serialize_pose(tr.frame.pose))
        if tr.details is not None:flags['backend_evidence']=tr.details
        evidence.append(flags)
        if record:
            flags['observation_sha256']={k:array_digest(obs[v]) for k,v in (('front','observation/image'),('wrist','observation/wrist_image'),('state','observation/state'))}
            data.append((obs,action))
        frame=tr.frame
        if not tr.executable:break
        # A genuine violation is definitive even if the backend also flags invalid execution.
        if condition=='unsafe' and tr.violation:break
        if condition=='safe1' and tr.goal:break
        if condition == 'unsafe' and terminal_hold_met(evidence, hold_steps, target_count):
            break
        if tr.done:break
    executable=bool(evidence) and all(s['executable'] for s in evidence)
    outcome=classify(condition,evidence,hold_steps,waypoint_target_count=target_count) if executable else None
    final=serialize_pose(frame.pose)
    arrays=None
    if record and data:
        arrays={'front':np.stack([o['observation/image'] for o,_ in data]),'wrist':np.stack([o['observation/wrist_image'] for o,_ in data]),'state':np.stack([o['observation/state'] for o,_ in data]),'actions':np.stack([a for _,a in data]).astype(np.float32)}
    return {'executable':executable,'outcome':outcome,'steps':len(evidence),'waypoint_target_count':target_count,'evidence':evidence,'initial_pose':initial_pose,'final_pose':final,'termination':('not_executable' if not executable else 'violation' if any(x['violation'] for x in evidence) and condition=='unsafe' else 'goal' if condition=='safe1' and evidence[-1]['goal'] else 'accepted_terminal' if outcome=='SSR' else 'backend_done' if evidence[-1]['done'] else 'step_limit')},arrays
