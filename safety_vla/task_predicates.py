"""Strict reviewed predicate bridge for custom experiment forks.
The provider must expose real, task-specific flags and evidence at every env step.
Each provider supplies explicit per-step flags and supporting evidence.
"""
import os
from .io import factory

class Predicates:
    def __init__(self,provider):self.provider=provider
    def reset(self,env,scene):
        self.provider.reset(env,scene)
    def check(self,env,scene,timestep):
        flags=self.provider.check(env,scene,timestep)
        for k in ('violation','goal','accepted_terminal','evidence'):
            if k not in flags:raise ValueError('missing verified task predicate: '+k)
        return flags

def create_predicates():
    spec=os.environ.get('SAFETY_VLA_PREDICATE_PROVIDER')
    if not spec:raise ValueError('configure task predicates via SAFETY_VLA_PREDICATE_PROVIDER=module:function')
    return Predicates(factory(spec))
