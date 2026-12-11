"""Serve all three methods with the same FP32 OpenPI inference and normalization."""
import argparse
from pathlib import Path
import numpy as np
from .io import sha256, tree_sha256
from .checkpoint import verify_checkpoint


def main():
    p=argparse.ArgumentParser();p.add_argument('--checkpoint',required=True);p.add_argument('--method',choices=['vanilla','sft','ours'],required=True);p.add_argument('--step',type=int,required=True);p.add_argument('--device',default='cuda');p.add_argument('--host',default='127.0.0.1');p.add_argument('--port',type=int,default=8000);a=p.parse_args()
    checkpoint=Path(a.checkpoint)
    if a.method=='vanilla':
        if a.step!=0: raise ValueError('vanilla must be step zero')
        if (checkpoint/'checkpoint.json').exists(): raise ValueError('trained checkpoint cannot be labeled vanilla')
        provenance=None
    else:
        meta=verify_checkpoint(checkpoint)
        provenance=meta['provenance']
        if meta['step']!=a.step or provenance['method']!=a.method: raise ValueError('method/step differs from checkpoint metadata')
        if provenance['assets_sha256']!=tree_sha256(checkpoint/'assets'): raise ValueError('normalization assets differ')
    from openpi.training import config,checkpoints
    from openpi import transforms
    from openpi.policies.policy import Policy
    from openpi.serving.websocket_policy_server import WebsocketPolicyServer
    from .openpi_backend import load
    model,tf,_=load(a.checkpoint,a.device,'float32');model.requires_grad_(False);model.eval()
    cfg=config.get_config('pi05_libero');dc=cfg.data.create(cfg.assets_dirs,cfg.model)
    stats=checkpoints.load_norm_stats(Path(a.checkpoint)/'assets',dc.asset_id)
    metadata={'method':a.method,'step':a.step,'checkpoint_sha256':sha256(Path(a.checkpoint)/'model.safetensors'),'openpi_config':'pi05_libero','precision':'float32','horizon':10,'assets_sha256':tree_sha256(checkpoint/'assets'),'training_provenance':provenance}
    policy=Policy(model,transforms=[tf],output_transforms=[*dc.model_transforms.outputs,transforms.Unnormalize(stats,use_quantiles=dc.use_quantile_norm),*dc.data_transforms.outputs],is_pytorch=True,pytorch_device=a.device,metadata=metadata)
    class SeededPolicy:
        def infer(self,obs):
            obs=dict(obs); seed=obs.pop('_sampling_seed',None)
            noise=None if seed is None else np.random.default_rng(int(seed)).standard_normal((10,32)).astype(np.float32)
            return policy.infer(obs,noise=noise)
        def reset(self):pass
    WebsocketPolicyServer(policy=SeededPolicy(),host=a.host,port=a.port,metadata=metadata).serve_forever()

if __name__=='__main__':main()
