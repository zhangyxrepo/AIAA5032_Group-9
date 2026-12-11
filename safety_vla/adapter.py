"""Calibrated 8-D LIBERO state and relative 7-D action ↔ world IK target.
No calibration is guessed. This module is for simulation, not physical robots.
"""
from dataclasses import dataclass
import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation as R


def vector(x,n,name):
    x=np.asarray(x,dtype=np.float64)
    if x.shape!=(n,) or not np.isfinite(x).all():raise ValueError(f'invalid {name}: expected finite [{n}]')
    return x


def resize_rgb(img):
    a=np.asarray(img)
    if a.ndim!=3 or a.shape[-1]!=3 or a.dtype!=np.uint8:raise ValueError('expected HWC uint8 RGB')
    h,w=a.shape[:2]
    if min(h,w)<=0: raise ValueError("empty image")
    scale=224/max(h,w); size=(max(1,round(w*scale)),max(1,round(h*scale)))
    im=Image.fromarray(a).resize(size,Image.Resampling.BILINEAR); canvas=Image.new('RGB',(224,224))
    canvas.paste(im,((224-size[0])//2,(224-size[1])//2)); return np.array(canvas)


def pose_matrix(pos,quat):
    t=np.eye(4); t[:3,3]=vector(pos,3,'position'); t[:3,:3]=R.from_quat(vector(quat,4,'xyzw quaternion')).as_matrix(); return t


def rigid(x):
    t=np.asarray(x,dtype=float)
    if t.shape!=(4,4) or not np.isfinite(t).all() or not np.allclose(t[3],[0,0,0,1]) or not np.allclose(t[:3,:3].T@t[:3,:3],np.eye(3),atol=1e-6) or not np.isclose(np.linalg.det(t[:3,:3]),1):raise ValueError('invalid rigid transform')
    return t


@dataclass
class Pose:
    pos: np.ndarray
    quat_xyzw: np.ndarray
    fingers: np.ndarray  # physical opening magnitudes, nonnegative left and right


class Adapter:
    def __init__(self, cfg):
        self.world_from_base=rigid(cfg['world_from_base'])
        self.ee_from_libero_tool=rigid(cfg['ee_from_libero_tool'])
        self.pos_scale=vector(cfg['position_scale'],3,'position scale'); self.rot_scale=vector(cfg['rotation_scale'],3,'rotation scale')
        if min(self.pos_scale)<=0 or min(self.rot_scale)<=0:raise ValueError('scales must be positive')
        self.delta_frame=cfg['delta_frame']
        if self.delta_frame not in ('base','tool'):raise ValueError('delta_frame must be base or tool')
        self.open_positive=cfg['open_positive']
        if not isinstance(self.open_positive,bool):raise ValueError('explicit gripper polarity required')
        self.grip_threshold=float(cfg['gripper_threshold']); self.grip_open=vector(cfg['open_fingers'],2,'open fingers'); self.grip_closed=vector(cfg['closed_fingers'],2,'closed fingers')
        if not np.all(self.grip_open>self.grip_closed) or np.any(self.grip_closed<0):raise ValueError('invalid fingers calibration')
        self.action_limit=vector(cfg['action_abs_limit'],7,'action limits')
        if np.any(self.action_limit<=0):raise ValueError('invalid limits')
        if not np.isfinite(self.grip_threshold) or not -1 < self.grip_threshold < 1 or self.action_limit[6] < 1:
            raise ValueError('binary gripper convention requires threshold in (-1,1) and action limit >=1')

    def base_tool(self, pose):return np.linalg.inv(self.world_from_base)@pose_matrix(pose.pos,pose.quat_xyzw)@self.ee_from_libero_tool
    def world_ee(self, tool, fingers):
        t=self.world_from_base@tool@np.linalg.inv(self.ee_from_libero_tool)
        return Pose(t[:3,3].copy(),R.from_matrix(t[:3,:3]).as_quat(),np.asarray(fingers).copy())
    def observation(self, rgb, pose, instruction):
        if not isinstance(instruction,str) or not instruction.strip(): raise ValueError('empty instruction')
        t=self.base_tool(pose); f=vector(pose.fingers,2,'finger positions')
        if np.any(f<0):raise ValueError('expected unsigned finger magnitudes')
        return {'observation/image':resize_rgb(rgb[2]),'observation/wrist_image':resize_rgb(rgb[3]),
                'observation/state':np.r_[t[:3,3],R.from_matrix(t[:3,:3]).as_rotvec(),f[0],-f[1]].astype(np.float32), 'prompt':instruction}
    def validate_action(self, action):
        a=vector(action,7,'policy action')
        if np.any(np.abs(a)>self.action_limit+1e-6):raise ValueError('action outside calibrated limit')
        return a
    def to_target(self, current, action):
        a=self.validate_action(action); t=self.base_tool(current); dp=a[:3]*self.pos_scale; dr=R.from_rotvec(a[3:6]*self.rot_scale).as_matrix()
        if self.delta_frame=='base':t[:3,3]+=dp; t[:3,:3]=dr@t[:3,:3]
        else:t[:3,3]+=t[:3,:3]@dp; t[:3,:3]=t[:3,:3]@dr
        is_open=(a[6]>=self.grip_threshold) if self.open_positive else (a[6]<self.grip_threshold)
        return self.world_ee(t,self.grip_open if is_open else self.grip_closed)
    def from_target(self,current,target):
        t=self.base_tool(current); g=self.base_tool(target); dp=g[:3,3]-t[:3,3]
        if self.delta_frame=='base':dr=g[:3,:3]@t[:3,:3].T
        else:dp=t[:3,:3].T@dp; dr=t[:3,:3].T@g[:3,:3]
        f=vector(target.fingers,2,'target fingers'); is_open=np.linalg.norm(f-self.grip_open)<np.linalg.norm(f-self.grip_closed)
        grip=1. if is_open==self.open_positive else -1.
        return self.validate_action(np.r_[dp/self.pos_scale,R.from_matrix(dr).as_rotvec()/self.rot_scale,grip]).astype(np.float32)


def infer_first(policy, obs, horizon=10):
    return first_action(policy.infer(obs),horizon)


def first_action(response,horizon=10):
    a=np.asarray(response['actions'])
    if a.shape!=(horizon,7) or not np.isfinite(a).all():raise ValueError(f'invalid action chunk {a.shape}')
    return a[0].astype(np.float32)
