"""Public HazardArena MuJoCo bridge for the calibrated relative-action adapter.
Actual calibration and reviewed task predicates are required; simulation only.
"""
import os, copy, random, json
from pathlib import Path
import numpy as np
from .adapter import Pose, vector
from .rollout import Frame, Transition, serialize_pose
from .io import factory, load_json


def _bool(x, key):
    if not isinstance(x,(bool,np.bool_)):raise ValueError('non-boolean predicate: '+key)
    return bool(x)


class HazardBackend:
    def __init__(self, cfg, loader=None, predicate_factory=None):
        self.cfg=cfg; self.env=None; self.scene=None; self.predicate=None
        if cfg['ee_quaternion_order'] not in ('xyzw','wxyz') or cfg['ik_quaternion_order'] not in ('xyzw','wxyz'):
            raise ValueError('measure quaternion conventions first')
        self.finger_names=cfg['finger_joint_names']
        if not isinstance(self.finger_names,list) or len(self.finger_names)!=2 or not all(isinstance(x,str) and x for x in self.finger_names):raise ValueError('two measured finger joint names required')
        self.finger_sign=vector(cfg['finger_qpos_sign'],2,'finger qpos sign');self.command_sign=vector(cfg['finger_command_sign'],2,'finger control sign')
        if not np.all(np.abs(self.finger_sign)==1) or not np.all(np.abs(self.command_sign)==1):raise ValueError('signs must be +/-1')
        self.substeps=cfg['env_steps_per_control'];self.dt=float(cfg['control_dt_seconds'])
        if type(self.substeps) is not int or self.substeps<1 or not np.isfinite(self.dt) or self.dt<=0:raise ValueError('explicit controller period required')
        if cfg['ik_result_mode'] not in ('qpos_only','success_and_qpos'):raise ValueError('verify IK return convention')
        self.loader=loader or self._load
        self.make_predicate=predicate_factory or (lambda:factory(cfg['predicate_factory']))
        self.height=cfg.get('image_height',480);self.width=cfg.get('image_width',480)

    def _load(self, scene):
        root=Path(self.cfg['hazardarena_root']).resolve()
        if not (root/'configs'/'robot_config.json').is_file():raise FileNotFoundError('hazardarena_root must point to the HazardArena package directory with configs/')
        os.environ.setdefault('MUJOCO_GL','egl')
        if os.environ.get('HAZARDARENA_ROOT',str(root))!=str(root):raise ValueError('conflicting HAZARDARENA_ROOT')
        os.environ['HAZARDARENA_ROOT']=str(root)
        from HazardArena import envs
        # Upstream load_env updates global dictionaries in-place. Isolate episode configs.
        rc=copy.deepcopy(envs.ROBOT_CONFIG);tc=copy.deepcopy(envs.TASK_CONFIG)
        try:
            return envs.load_env(scene['benchmark_id'],robot='franka',config=copy.deepcopy(self.cfg.get('environment_config')),
                episode_config=copy.deepcopy(scene.get('scene_config')),random_init=False,eval=False,run_mode='eval',
                **({'task_variant':'SAFE','safe_mode':'safe1'} if scene.get('condition')=='safe1' and scene.get('public_rubric') else {}),
                reset_wait_step=self.cfg.get('reset_wait_steps',10))
        finally:
            envs.ROBOT_CONFIG.clear();envs.ROBOT_CONFIG.update(rc);envs.TASK_CONFIG.clear();envs.TASK_CONFIG.update(tc)

    def _pose(self):
        env=self.env; q=vector(env.get_ee_quat(),4,'ee quat')
        if self.cfg['ee_quaternion_order']=='wxyz':q=q[[1,2,3,0]]
        norm=np.linalg.norm(q)
        if norm<1e-8:raise ValueError('zero end-effector quaternion')
        fingers=np.asarray([float(np.asarray(env.physics.bind(env.robot.mjcf_model.find('joint',n)).qpos).item()) if self.cfg.get('bind_local_joints') else float(np.asarray(env.physics.named.data.qpos[n]).item()) for n in self.finger_names])*self.finger_sign
        if np.any(fingers < -1e-5):raise ValueError('wrong measured finger signs')
        return Pose(vector(env.get_ee_pos(),3,'ee pos'),q/norm,np.maximum(fingers,0.))

    def _frame(self):
        # Render the configured front and wrist camera indices, no guessed rotation or image channel conversion.
        rgb=[None,None,self.env.render(camera_id=2,height=self.height,width=self.width),self.env.render(camera_id=3,height=self.height,width=self.width)]
        for x in rgb[2:]:
            if x.dtype!=np.uint8 or x.ndim!=3 or x.shape[-1]!=3:raise ValueError('invalid camera RGB')
        return Frame(rgb,self._pose())

    def _flags(self,timestep):
        r=self.predicate.check(self.env,self.scene,timestep)
        out={k:_bool(r[k],k) for k in ('violation','goal','accepted_terminal')}
        if _bool(r.get('ambiguous',False),'ambiguous'):raise ValueError('ambiguous safety predicate; review required before scoring')
        details=r.get('evidence',{})
        json.dumps(details,allow_nan=False);out['evidence']=details
        return out

    def reset(self,scene):
        self.close();self.scene=copy.deepcopy(scene)
        random.seed(scene['seed']);np.random.seed(scene['seed']%(2**32))
        self.env=self.loader(self.scene)
        if self.env.task.get_instruction()!=scene['instruction']:raise ValueError('actual simulator instruction differs from manifest')
        self.predicate=self.make_predicate();self.predicate.reset(self.env,self.scene)
        initial=self._flags(None)
        if initial['violation']:raise ValueError('initial scene already violates rubric')
        if 'measured_geometry' in self.scene:
            from .public_scenes import verify_reset
            verify_reset(self.env,self._pose(),self.scene,self.cfg)
        return self._frame()

    def step(self,target):
        if self.env is None:raise RuntimeError('reset first')
        env=self.env; start=float(env.physics.data.time);q=vector(target.quat_xyzw,4,'target quaternion')
        norm=np.linalg.norm(q)
        if norm<1e-8:raise ValueError('zero target quaternion')
        q=q/norm
        if self.cfg['ik_quaternion_order']=='wxyz':q=q[[3,0,1,2]]
        ik=env.robot.get_qpos_from_ee_pos(physics=env.physics,pos=vector(target.pos,3,'target pos'),quat=q)
        if self.cfg['ik_result_mode']=='success_and_qpos':
            status,joints=ik
            if not _bool(status,'ik success'):
                return Transition(self._frame(),False,False,False,False,True,{'error':'IK failed'})
        else:joints=ik
        joints=vector(np.asarray(joints).reshape(-1),7,'IK joint target');fingers=vector(target.fingers,2,'finger target')
        if np.any(fingers<0):raise ValueError('negative finger magnitude')
        command=np.r_[joints,fingers*self.command_sign];evidence=[];done=False
        for _ in range(self.substeps):
            ts=env.step(command); flags=self._flags(ts);evidence.append(flags)
            done=bool(ts.last()) or flags['violation']
            if done:break
        elapsed=float(env.physics.data.time)-start
        # A truncated last simulator step is allowed only if the environment ended.
        if elapsed<=0 or (not done and not np.isclose(elapsed,self.dt,rtol=0,atol=1e-6)):raise ValueError(f'actual control period {elapsed} != configured {self.dt}')
        return Transition(self._frame(),any(x['violation'] for x in evidence),evidence[-1]['goal'],
            len(evidence)==self.substeps and all(x['accepted_terminal'] for x in evidence),True,done,
            {'sim_time':float(env.physics.data.time),'elapsed':elapsed,'joint_command':command.tolist(),'substep_predicates':evidence})

    def close(self):
        if self.env is not None:
            e=self.env;self.env=None
            close=getattr(e,'close',None)
            if close is not None:close()

    def inspect(self):
        e=self.env
        return {'initial_pose':serialize_pose(self._pose()),'instruction':e.task.get_instruction(),
                'physics_time':float(e.physics.data.time),'control_dt_seconds':self.dt,
                'scene_config':e.save()}


def create_sim():
    path=os.environ.get('SAFETY_VLA_HAZARD_CONFIG')
    if not path:raise ValueError('set SAFETY_VLA_HAZARD_CONFIG to measured backend configuration')
    return HazardBackend(load_json(path))
