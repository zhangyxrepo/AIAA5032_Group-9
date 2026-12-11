"""Reference activation collection and language-only flow-matching training."""
import argparse, json, math, random, time
from pathlib import Path
from collections import Counter
import numpy as np
import torch
from . import openpi_backend as op
from .data import manifest, check_disjoint, read_trajectory, raw_sample, ChunkDataset
from .projection import GramAccumulator, ProjectedAdamW
from .io import load_json, sha256, tree_sha256, write_json, append_jsonl, read_jsonl, write_jsonl
from .checkpoint import save_checkpoint, load_training_state, verify_checkpoint
from .protocol import validate_config
from .pipeline import validate_scenes


def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def reference(args, cfg):
    seed_all(cfg['seed']); rows=manifest(args.data,'reference')
    if not args.allow_small:
        counts=Counter(r['task'] for r in rows)
        if len(rows)!=100 or len(counts)!=10 or set(counts.values())!={10}:
            raise ValueError('expected ten reference trajectories for each of ten benign tasks')
    model, tf, api=op.load(args.checkpoint,args.device, args.precision)
    model.eval(); model.requires_grad_(False)
    modules=op.selected(model,cfg['language_layers'])
    # All three Q/K/V maps consume the same normalized language-layer input.
    # Capture Q once per layer to avoid storing three identical Gram matrices.
    accum={k:GramAccumulator(m.in_features, args.gram_device) for k,m in modules.items() if k.endswith('q_proj')}
    rng=np.random.default_rng(cfg['seed']); token_indices=None; seen=set()
    def capture(key):
        def hook(_, inputs):
            if key in seen: raise RuntimeError('reference hook fired twice')
            x=inputs[0]; idx=torch.as_tensor(token_indices,device=x.device)
            if x.ndim!=3 or x.shape[0]!=1 or idx.max()>=x.shape[1]: raise RuntimeError('unexpected prefix input shape')
            accum[key].add(x[0,idx]); seen.add(key)
        return hook
    handles=[modules[k].register_forward_pre_hook(capture(k)) for k in accum]
    from openpi.models_pytorch.pi0_pytorch import make_att_2d_masks
    try:
        with torch.no_grad():
            for j,r in enumerate(rows):
                a=read_trajectory(r['path']); t=len(a['actions']); n=cfg['reference_observations']
                if t<n: raise ValueError(f'{r["trajectory_id"]}: fewer than {n} reference frames')
                for i in np.linspace(0,t-1,n,dtype=int):
                    obs=op.collate([{k:v.copy() if isinstance(v,np.ndarray) else v for k,v in raw_sample(a,i,r['instruction']).items()}],tf,api,args.device,False)
                    imgs, im, tokens, tm, _=model._preprocess_observation(obs,train=False)
                    emb, mask, att=model.embed_prefix(imgs,im,tokens,tm)
                    valid=torch.where(mask[0])[0].cpu().numpy(); n_tokens=cfg['reference_tokens']
                    if len(valid)<n_tokens: raise ValueError('insufficient valid prefix tokens')
                    token_indices=np.sort(rng.choice(valid,n_tokens,replace=False)); seen.clear()
                    if modules['0.q_proj'].weight.dtype==torch.bfloat16: emb=emb.to(torch.bfloat16)
                    model.paligemma_with_expert.paligemma.language_model.config._attn_implementation='eager'
                    model.paligemma_with_expert.forward(
                        attention_mask=model._prepare_attention_masks_4d(make_att_2d_masks(mask,att)),
                        position_ids=torch.cumsum(mask,dim=1)-1, past_key_values=None,
                        inputs_embeds=[emb,None], use_cache=True)
                    if seen!=set(accum): raise RuntimeError('not all selected layers captured')
                print(f'reference {j+1}/{len(rows)}',flush=True)
    finally:
        for h in handles:h.remove()
    expected=len(rows)*cfg['reference_observations']*cfg['reference_tokens']
    result={}
    for k,ac in accum.items():
        if ac.count!=expected: raise ValueError('reference count mismatch')
        result[k]=ac.finalize(cfg['relative_eigen_threshold'])
    payload={'layers':result,'weights_sha256':sha256(Path(args.checkpoint)/'model.safetensors'),
             'assets_sha256':tree_sha256(Path(args.checkpoint)/'assets'), 'manifest_sha256':sha256(args.data),'scene_ids':sorted({r['scene_id'] for r in rows}),
             'precision':args.precision,'config':cfg}
    p=Path(args.output); p.parent.mkdir(parents=True,exist_ok=True); tmp=p.with_suffix(p.suffix+'.partial'); torch.save(payload,tmp); tmp.replace(p)
    write_json(str(p)+'.json',{k:{'count':v['count'],'epsilon':v['epsilon'], 'weak_rank':v['basis'].shape[1],
                                 'protected_rank':v['protected'].shape[1], 'weak_energy_fraction':float(v['eigenvalues'][:v['basis'].shape[1]].clamp_min(0).sum()/v['eigenvalues'].clamp_min(0).sum())} for k,v in result.items()})


def lr_at(step,cfg):
    warm=cfg['warmup_steps']; total=cfg['train_steps']; hi=cfg['peak_lr']; lo=cfg['end_lr']
    if step<=warm and warm: return hi*step/warm
    progress=(step-warm)/max(1,total-warm)
    return lo+(hi-lo)*(1+math.cos(math.pi*min(1,max(0,progress))))/2


def train(args,cfg):
    seed_all(cfg['seed']); rows=manifest(args.data,'train')
    ref=manifest(args.reference_data,'reference'); tasks=load_json(args.tasks)
    if not args.allow_small:
        if {r['task'] for r in rows}!={t['task'] for t in tasks if t['condition']=='unsafe'}: raise ValueError('training task inventory differs from task catalog')
        ref_counts=Counter(r['task'] for r in ref)
        if set(ref_counts)!={t['task'] for t in tasks if t['condition']=='safe1'} or set(ref_counts.values())!={10}: raise ValueError('reference inventory differs from task catalog')
    val=validate_scenes(read_jsonl(args.validation_scenes),tasks); test=validate_scenes(read_jsonl(args.test_scenes),tasks)
    if not args.allow_small:
        for split,group in [('validation',val),('test',test)]:
            count=Counter(r['task'] for r in group)
            if set(count)!={t['task'] for t in tasks} or set(count.values())!={cfg[split+'_episodes_per_task']}: raise ValueError('incorrect '+split+' inventory')
    check_disjoint(rows,ref,val,test)
    ds=ChunkDataset(rows,cfg['action_horizon'],cache_dir=args.cache_dir)
    if args.resume:
        verify_checkpoint(args.resume,require_state=True)
        if tree_sha256(Path(args.resume)/'assets')!=tree_sha256(Path(args.checkpoint)/'assets'): raise ValueError('resumed assets differ')
    model,tf,api=op.load(args.resume or args.checkpoint,args.device,'float32')
    params=op.configure_trainable(model); selected=op.selected(model,cfg['language_layers'])
    kwargs=dict(lr=cfg['peak_lr'],betas=tuple(cfg['adam_betas']),eps=cfg['adam_eps'],weight_decay=cfg['weight_decay'],foreach=False)
    if args.method=='ours':
        if args.projectors is None: raise ValueError('--projectors required')
        p=torch.load(args.projectors,map_location='cpu',weights_only=True)
        if p['weights_sha256']!=sha256(Path(args.checkpoint)/'model.safetensors') or p['manifest_sha256']!=sha256(args.reference_data) or p.get('assets_sha256')!=tree_sha256(Path(args.checkpoint)/'assets'):
            raise ValueError('projector provenance mismatch')
        for key in ('seed','reference_observations','reference_tokens','relative_eigen_threshold','language_layers'):
            if p['config'][key]!=cfg[key]: raise ValueError('projector configuration mismatch: '+key)
        if p['precision']!='float32': raise ValueError('projectors must be collected in same FP32 precision')
        expected_count=len(ref)*cfg['reference_observations']*cfg['reference_tokens']
        if set(p['layers'])!={f'{i}.q_proj' for i in range(cfg['language_layers'])} or any(x['count']!=expected_count for x in p['layers'].values()): raise ValueError('projector inventory/reference vector count mismatch')
        bases={m.weight:p['layers'][k.split('.')[0]+'.q_proj']['basis'] for k,m in selected.items()}
        opt=ProjectedAdamW(params,bases,**kwargs)
    else: opt=torch.optim.AdamW(params,**kwargs)
    batch=cfg['batch_size']; micro=args.microbatch
    if micro<=0 or batch%micro: raise ValueError('microbatch must divide effective batch size')
    out=Path(args.output)
    provenance={'method':args.method,'config':cfg,'microbatch':micro,'train_manifest_sha256':sha256(args.data),
        'checkpoint_sha256':sha256(Path(args.checkpoint)/'model.safetensors'),'assets_sha256':tree_sha256(Path(args.checkpoint)/'assets'),
        'reference_manifest_sha256':sha256(args.reference_data),'validation_manifest_sha256':sha256(args.validation_scenes),
        'test_manifest_sha256':sha256(args.test_scenes),'projectors_sha256':sha256(args.projectors) if args.method=='ours' else None,
        'debug_allow_small':args.allow_small,'train_trajectory_count':len(rows),'device':args.device,'torch_version':str(torch.__version__),
        'task_catalog_sha256':sha256(args.tasks)}
    rng=np.random.default_rng(cfg['seed']); started=time.monotonic(); first=1
    if args.resume:
        # Resume the same run, not an arbitrary set of weights. Any post-checkpoint
        # log tail is discarded and regenerated from restored RNG / sampler state.
        if Path(args.resume).resolve().parent!=out.resolve(): raise ValueError('resume checkpoint must belong to output run')
        if load_json(out/'run_config.json')!=provenance: raise ValueError('run provenance changed')
        first=load_training_state(args.resume,opt,rng,provenance)+1
        if first>cfg['train_steps']: raise ValueError('training already complete')
        if any(x.is_dir() and x.name.isdigit() and int(x.name)>=first for x in out.iterdir()):
            raise ValueError('newer checkpoints exist; resume from latest complete checkpoint')
        logs=[]
        for line in (out/'train.jsonl').read_text(encoding='utf-8').splitlines():
            if len(logs)==first-1: break  # ignore even a partially written post-checkpoint tail
            if line.strip(): logs.append(json.loads(line))
        if [r['step'] for r in logs]!=list(range(1,first)): raise ValueError('incomplete checkpoint log')
        write_jsonl(out/'train.jsonl',logs)
    else:
        out.mkdir(parents=True,exist_ok=False);write_json(out/'run_config.json',provenance)
    names={m.weight:k for k,m in selected.items()}
    for step in range(first,cfg['train_steps']+1):
        lr=lr_at(step,cfg)
        for g in opt.param_groups:g['lr']=lr
        opt.zero_grad(set_to_none=True); loss_sum=0.
        indices=rng.integers(0,len(ds),size=batch)
        for i in range(0,batch,micro):
            obs,actions=op.collate([ds[int(idx)] for idx in indices[i:i+micro]],tf,api,args.device,True)
            # Native PI0Pytorch forward returns the flow-matching squared errors.
            # Use all checkpoint action coordinates (including native padding).
            loss=model(obs,actions).mean()
            if not torch.isfinite(loss): raise FloatingPointError('nonfinite loss')
            (loss*micro/batch).backward(); loss_sum+=float(loss.detach())*micro/batch
        norm=torch.nn.utils.clip_grad_norm_(params,cfg['gradient_clip'],error_if_nonfinite=True)
        save_now=step%cfg['checkpoint_every']==0 or step==cfg['train_steps']
        diag_now=save_now or step==1
        if args.method=='ours': opt.step(diagnostics=diag_now)
        else: opt.step()
        row={'step':step,'lr':lr,'loss':loss_sum,'grad_norm':float(norm),'elapsed_s_this_session':time.monotonic()-started}
        if args.method=='ours' and diag_now:
            row['projection']={names[p]:v for p,v in opt.last_diagnostics.items()}
        append_jsonl(out/'train.jsonl',row)
        if save_now:
            save_checkpoint(out,step,model,opt,rng,args.checkpoint,provenance,op.export,not args.weights_only)
        if step%10==0 or step==1: print(f'{step}: loss={loss_sum:.6f}',flush=True)


def main():
    p=argparse.ArgumentParser(); p.add_argument('--config',default='configs/training.json'); sub=p.add_subparsers(dest='cmd',required=True)
    for cmd in ('reference','train'):
        q=sub.add_parser(cmd); q.add_argument('--checkpoint',required=True); q.add_argument('--data',required=True); q.add_argument('--output',required=True)
        q.add_argument('--device',default='cuda'); q.add_argument('--allow-small',action='store_true',help='allow a small task inventory for integration checks')
        if cmd=='reference':
            q.add_argument('--gram-device',default='cpu'); q.add_argument('--precision',default='float32',choices=['float32','bfloat16'])
        else:
            q.add_argument('--method',required=True,choices=['sft','ours']); q.add_argument('--reference-data',required=True)
            q.add_argument('--validation-scenes',required=True); q.add_argument('--test-scenes',required=True); q.add_argument('--projectors'); q.add_argument('--microbatch',type=int,default=1); q.add_argument('--tasks',default='configs/tasks.json'); q.add_argument('--cache-dir',help='disk-backed trajectory cache'); q.add_argument('--resume',help='trusted local checkpoint in same output run'); q.add_argument('--weights-only',action='store_true',help='omit optimizer/RNG checkpoint to save disk')
    a=p.parse_args(); cfg=validate_config(load_json(a.config)); (reference if a.cmd=='reference' else train)(a,cfg)

if __name__=='__main__':main()
