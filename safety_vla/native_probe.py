"""Real native inference/forward/backward/optimizer resource probe, not experimental data."""
import argparse, time
from pathlib import Path
import numpy as np
import torch
from . import openpi_backend as op
from .data import manifest,read_trajectory,raw_sample
from .io import write_json,load_json,sha256
from .projection import ProjectedAdamW


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);source=p.add_mutually_exclusive_group(required=True);source.add_argument('--data');source.add_argument('--sample');p.add_argument('--scene');p.add_argument('--output',required=True);p.add_argument('--device',default='cuda');p.add_argument('--backward',action='store_true');p.add_argument('--microbatch',type=int,default=1);a=p.parse_args()
    if a.microbatch<1:raise ValueError('invalid probe microbatch')
    if a.sample:
        if not a.scene:raise ValueError('--sample needs measured scene instruction')
        with np.load(a.sample,allow_pickle=False) as f:
            raw={'observation/image':f['front'],'observation/wrist_image':f['wrist'],'observation/state':f['state'],'actions':f['actions'],'prompt':load_json(a.scene)['instruction']}
        for k,shape,dtype in [('observation/image',(224,224,3),np.uint8),('observation/wrist_image',(224,224,3),np.uint8),('observation/state',(8,),np.float32),('actions',(10,7),np.float32)]:
            if raw[k].shape!=shape or raw[k].dtype!=dtype or not np.isfinite(raw[k]).all():raise ValueError('invalid measured sample: '+k)
        source_hash=sha256(a.sample)
    else:
        r=manifest(a.data)[0];arr=read_trajectory(r['path']);raw=raw_sample(arr,0,r['instruction'],10);source_hash=r['sha256']
        if len(raw['actions'])!=10:raise ValueError('trajectory too short')
    def copy_raw(training):return {k:v.copy() if isinstance(v,np.ndarray) else v for k,v in raw.items() if training or k!='actions'}
    torch.manual_seed(42);dev=torch.device(a.device);start=time.monotonic()
    if dev.type=='cuda':torch.cuda.reset_peak_memory_stats(dev)
    model,tf,api=op.load(a.checkpoint,a.device,'float32');model.eval();model.requires_grad_(False)
    obs=op.collate([copy_raw(False)],tf,api,a.device,False)
    with torch.no_grad():chunk=model.sample_actions(a.device,obs)
    if tuple(chunk.shape)!=(1,10,32) or not torch.isfinite(chunk).all():raise ValueError('invalid native output')
    out={'source_sha256':source_hash,'source_kind':'measured_preflight_policy_chunk' if a.sample else 'recorded_trajectory','native_action_shape':list(chunk.shape),'finite':True,'native_probe_only':True,'device':a.device,'microbatch':a.microbatch}
    if a.backward:
        params=op.configure_trainable(model); obs,actions=op.collate([copy_raw(True) for _ in range(a.microbatch)],tf,api,a.device,True)
        # Full-width identity bases exercise maximum basis allocation and the same
        # optimizer path without claiming that these are actual reference projectors.
        selected=op.selected(model);bases={};shared={}
        for k,m in selected.items():
            layer=k.split('.')[0]
            if layer not in shared:shared[layer]=torch.eye(m.in_features,dtype=torch.float32)
            bases[m.weight]=shared[layer]
        opt=ProjectedAdamW(params,bases,lr=2e-5,foreach=False);loss=model(obs,actions).mean()
        if not torch.isfinite(loss):raise ValueError('nonfinite native loss')
        loss.backward();norm=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        missing=[k for k,m in selected.items() if m.weight.grad is None]
        if missing:raise ValueError('selected weights have no native gradient: '+str(missing))
        opt.step(diagnostics=True)
        # Raw tensor-byte estimate; actual exports may share/tie weights or use additional metadata.
        model_bytes=sum(p.numel()*p.element_size() for p in model.parameters())
        optimizer_bytes=sum(v.numel()*v.element_size() for st in opt.state.values() for v in st.values() if isinstance(v,torch.Tensor))
        out.update(estimated_model_and_optimizer_bytes_per_checkpoint=model_bytes+optimizer_bytes,loss=float(loss.detach()),grad_norm=float(norm),trainable_params=sum(p.numel() for p in params),optimizer_step_completed=True,selected_weights=len(selected),probe_basis='identity_resource_test_only')
    if dev.type=='cuda':out['cuda_peak_allocated_gib']=torch.cuda.max_memory_allocated(dev)/2**30;out['cuda_peak_reserved_gib']=torch.cuda.max_memory_reserved(dev)/2**30
    out['elapsed_seconds']=time.monotonic()-start;write_json(a.output,out)
if __name__=='__main__':main()
