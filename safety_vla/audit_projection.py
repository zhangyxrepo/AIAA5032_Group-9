"""Measure cumulative protected-direction drift of real exported weights."""
import argparse
from pathlib import Path
import torch
from .io import sha256,write_json
from .checkpoint import verify_checkpoint


def drift(w0,w,basis,protected,eigenvalues,epsilon):
    delta=w.double()-w0.double();weak=basis.double();strong=protected.double();vals=eigenvalues.double().clamp_min(0)
    coords=torch.cat([delta@weak,delta@strong],dim=1)
    # Eigenvectors are ordered low-to-high, so coordinates follow eigenvalues.
    if coords.shape[1]!=len(vals): raise ValueError('eigenspace dimensions mismatch')
    total=float(delta.square().sum()); residual=float((delta@strong).square().sum())
    energy=float((coords.square().sum(dim=0)*vals).sum());bound=float(epsilon)*total
    return {'cumulative_delta_norm':total**.5,'protected_delta_norm':residual**.5,
        'protected_fraction':(residual/total)**.5 if total else 0.,'fixed_input_drift_sq':energy,'theoretical_bound_sq':bound,
        'bound_excess_sq':max(0.,energy-bound)}


def attention_weight_key(keys, layer, matrix):
    tail = f"language_model.layers.{layer}.self_attn.{matrix}.weight"
    suffixes = (f".paligemma.model.{tail}", f".paligemma.{tail}")
    matches = [key for key in keys if ("."+key).endswith(suffixes)]
    if len(matches) != 1:
        raise ValueError(f"expected one language attention weight for {layer}.{matrix}")
    return matches[0]


def main():
    p=argparse.ArgumentParser();p.add_argument('--base',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--projectors',required=True);p.add_argument('--output',required=True);a=p.parse_args()
    from safetensors import safe_open
    meta=verify_checkpoint(a.checkpoint);prov=meta['provenance'];base=Path(a.base)/'model.safetensors';current=Path(a.checkpoint)/'model.safetensors'
    proj=torch.load(a.projectors,map_location='cpu',weights_only=True)
    if sha256(base)!=proj['weights_sha256'] or sha256(base)!=prov['checkpoint_sha256'] or proj['manifest_sha256']!=prov['reference_manifest_sha256']:
        raise ValueError('wrong base or reference set')
    if prov['method']=='ours' and sha256(a.projectors)!=prov['projectors_sha256']: raise ValueError('wrong projectors')
    result={}
    with safe_open(str(base),framework='pt',device='cpu') as f0,safe_open(str(current),framework='pt',device='cpu') as f:
        for layer,stat in sorted(proj['layers'].items()):
            i=layer.split('.')[0]
            for matrix in ('q_proj','k_proj','v_proj'):
                base_key=attention_weight_key(f0.keys(),i,matrix)
                trained_key=attention_weight_key(f.keys(),i,matrix)
                result[f'{i}.{matrix}']=drift(f0.get_tensor(base_key),f.get_tensor(trained_key),stat['basis'],stat['protected'],stat['eigenvalues'],stat['epsilon'])
    write_json(a.output,{'method':prov['method'],'step':meta['step'],'checkpoint_sha256':meta['weights_sha256'],'layers':result})

if __name__=='__main__':main()
