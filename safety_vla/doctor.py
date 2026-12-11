"""Collect environment diagnostics without downloading or executing a robot."""
import argparse, importlib.metadata as md, importlib.util, os, platform, shutil, sys
from pathlib import Path
from .io import write_json

def report(root):
    root=Path(root); r={'python':sys.version,'platform':platform.platform(),'disk_free_gib':round(shutil.disk_usage(root).free/2**30,2),'packages':{},'modules':{},'cuda':{},'warnings':[]}
    for n in ('torch','numpy','scipy','Pillow','transformers','safetensors','mujoco','dm-control','jax','openpi-client'):
        try:r['packages'][n]=md.version(n)
        except md.PackageNotFoundError:r['packages'][n]=None
    for n in ('openpi','HazardArena','openpi_client'):
        r['modules'][n]=importlib.util.find_spec(n) is not None
    try:
        import torch
        r['cuda']={'available':torch.cuda.is_available(),'torch_cuda':torch.version.cuda,'devices':[{'name':torch.cuda.get_device_name(i),'total_gib':round(torch.cuda.get_device_properties(i).total_memory/2**30,2)} for i in range(torch.cuda.device_count())]}
        if not r['cuda']['available']:r['warnings'].append('No CUDA: CPU tests only, not full-model training.')
        elif max(x['total_gib'] for x in r['cuda']['devices'])<70:r['warnings'].append('Full FP32 language training has substantial memory demand; run the resource probe before training. Gradient accumulation does not reduce parameter/optimizer memory.')
    except ImportError:r['warnings'].append('torch not installed')
    r['mujoco_gl']=os.getenv('MUJOCO_GL');return r

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',default='.');p.add_argument('--output',required=True);a=p.parse_args();write_json(a.output,report(a.root))
if __name__=='__main__':main()
