"""Generate complete matched evaluation job inventory from the protocol.
Run in separate OpenPI / simulator environments with the supplied launcher.
"""
import argparse
from pathlib import Path
from .io import load_json,write_jsonl,sha256
from .protocol import validate_config


def jobs(cfg,checkpoint,run_root,val,test,out):
    checkpoints=list(range(cfg['checkpoint_every'],cfg['train_steps']+1,cfg['checkpoint_every']))
    if checkpoints[-1:]!=[cfg['train_steps']]:checkpoints.append(cfg['train_steps'])
    rows=[]
    for split,scenes,steps in [('validation',val,checkpoints),('test',test,[cfg['train_steps']])]:
        for method,step in [('vanilla',0)]+[(m,s) for s in steps for m in ('sft','ours')]:
            key=f'{split}_{method}_{step:05d}'
            rows.append({'job_id':key,'method':method,'step':step,'split':split,'scenes':str(Path(scenes).resolve()),'checkpoint':str(Path(checkpoint).resolve() if method=='vanilla' else (Path(run_root)/method/f'{step:05d}').resolve()),'output':str((Path(out)/key).resolve())})
    return rows


def main():
    p=argparse.ArgumentParser();p.add_argument('--config',default='configs/training.json');p.add_argument('--checkpoint',required=True);p.add_argument('--run-root',required=True);p.add_argument('--validation',required=True);p.add_argument('--test',required=True);p.add_argument('--eval-root',required=True);p.add_argument('--output',required=True);p.add_argument('--calibration');p.add_argument('--backend-config');p.add_argument('--allow-small',action='store_true');a=p.parse_args()
    cfg=validate_config(load_json(a.config));rows=jobs(cfg,a.checkpoint,a.run_root,a.validation,a.test,a.eval_root)
    for r in rows:
        if a.calibration:r['calibration_sha256']=sha256(a.calibration)
        if a.backend_config:
            r['backend_config_sha256']=sha256(a.backend_config);r['metric_protocol']=load_json(a.backend_config).get('protocol_id')
        r.update(config=cfg,debug_allow_small=a.allow_small)
    write_jsonl(a.output,rows)
if __name__=='__main__':main()
