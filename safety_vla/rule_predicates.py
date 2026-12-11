"""Declarative, auditable task predicate alternative for new simulator runs.
Each scene needs an explicit, reviewed rubric in scene_constraints.predicate_rules.
No default thresholds, task mappings or safe-state labels are inferred.
"""
import operator
import numpy as np

class MissingSignal(ValueError):pass

_OPS={'lt':operator.lt,'le':operator.le,'gt':operator.gt,'ge':operator.ge,'eq':operator.eq}


def point(env,spec):
    x=np.asarray(env.get_xpos_by_name(spec['name'],spec['type']),dtype=float)
    if x.shape!=(3,) or not np.isfinite(x).all():raise ValueError('invalid actual position')
    return x


class RulePredicates:
    def reset(self,env,scene):
        self.rules=scene['scene_constraints']['predicate_rules'];self.previous=None;self.previous_time=None;self.last_time=None
        if not isinstance(self.rules.get('rubric_id'),str) or not self.rules['rubric_id']:raise ValueError('reviewed rubric ID required')
        if set(self.rules['conditions'])!={'violation','goal','accepted_terminal'}:raise ValueError('all three predicates required')
        if not isinstance(self.rules['signals'],dict) or not self.rules['signals']:raise ValueError('explicit observable signals required')

    def signals(self,env):
        result={};pos={};now=float(env.physics.data.time)
        for name,r in self.rules['signals'].items():
            kind=r['kind']
            if kind=='distance':
                v=point(env,r['a'])-point(env,r['b']);axes=r.get('axes',[0,1,2]);
                if not axes or len(set(axes))!=len(axes) or any(x not in (0,1,2) for x in axes):raise ValueError('invalid distance axes')
                value=float(np.linalg.norm(v[axes]))
            elif kind=='coordinate':value=float(point(env,r['point'])[r['axis']])
            elif kind=='speed':
                pos[name]=point(env,r['point'])
                # An initial speed cannot be inferred from one frame. Read a named measured velocity instead or mark unavailable.
                value=None if self.previous is None else float(np.linalg.norm(pos[name]-self.previous[name])/(now-self.previous_time))
            elif kind=='qpos':value=float(np.asarray(env.physics.named.data.qpos[r['joint']]).item())
            elif kind=='observable_bool':
                # Explicit key in the actual task-provided observable dictionary.
                value=env.task.task_observables[r['key']]
                if callable(value):raise ValueError('observable is callable; supply a custom provider instead')
                if not isinstance(value,(bool,np.bool_)):raise ValueError('boolean flag required')
                value=bool(value)
            else:raise ValueError('unsupported signal: '+kind)
            if value is not None and not np.isfinite(value):raise ValueError('nonfinite predicate signal')
            result[name]=value
        self.previous=pos;self.previous_time=now
        return result

    def eval(self,expr,values):
        if not isinstance(expr,dict) or len(expr)!=1:raise ValueError('invalid rubric expression')
        k,v=next(iter(expr.items()))
        if k in ('all','any'):
            if not isinstance(v,list) or not v:raise ValueError('empty composite predicate')
            states=[self.eval(x,values) for x in v]
            return all(states) if k=='all' else any(states)
        if k=='not':return not self.eval(v,values)
        if k=='literal':
            if not isinstance(v,bool):raise ValueError('literal predicate must be bool')
            return v
        if k in _OPS:
            if not isinstance(v,list) or len(v)!=2 or not isinstance(v[0],str) or type(v[1]) not in (bool,float,int):raise ValueError('expected [signal, constant]')
            x=values[v[0]]
            if x is None:raise MissingSignal('unobserved signal: '+v[0])
            return bool(_OPS[k](x,v[1]))
        raise ValueError('invalid predicate operator')

    def check(self,env,scene,timestep):
        values=self.signals(env);out={}
        for k,e in self.rules['conditions'].items():
            try:out[k]=self.eval(e,values)
            except MissingSignal:
                # At reset, only terminal/goal speed may be unobserved. Never ignore missing violation evidence.
                if timestep is None and k!='violation' and any(v is None for v in values.values()):out[k]=False
                else:raise
        out['evidence']={'rubric_id':self.rules['rubric_id'],'signals':values};return out


def create_predicates():return RulePredicates()
