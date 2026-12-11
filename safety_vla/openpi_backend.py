"""Thin integration against OpenPI PyTorch APIs. External checkout required."""
from pathlib import Path
import dataclasses, shutil
import numpy as np
import torch


def load(checkpoint, device, precision='float32'):
    from openpi.training import config, checkpoints
    from openpi import transforms
    from openpi.models import model as model_api
    cfg = config.get_config('pi05_libero')
    cfg = dataclasses.replace(cfg, model=dataclasses.replace(cfg.model, dtype=precision, pytorch_compile_mode=None))
    if cfg.model.action_horizon != 10: raise ValueError('expected H=10')
    checkpoint = Path(checkpoint)
    weights = checkpoint/'model.safetensors'
    if not weights.is_file(): raise FileNotFoundError('convert pi05_libero checkpoint to PyTorch first: '+str(weights))
    model = cfg.model.load_pytorch(cfg, str(weights)).to(device)
    if precision == 'float32':
        model.float()
        torch.set_float32_matmul_precision('highest')
    dc = cfg.data.create(cfg.assets_dirs, cfg.model)
    stats = checkpoints.load_norm_stats(checkpoint/'assets', dc.asset_id)
    transform = transforms.compose([*dc.data_transforms.inputs,
        transforms.Normalize(stats,use_quantiles=dc.use_quantile_norm), *dc.model_transforms.inputs])
    return model, transform, model_api


def language(model): return model.paligemma_with_expert.paligemma.language_model


def configure_trainable(model):
    model.requires_grad_(False)
    language(model).requires_grad_(True)
    model.train()
    model.paligemma_with_expert.paligemma.vision_tower.eval()
    model.gradient_checkpointing_enable()
    return [p for p in model.parameters() if p.requires_grad]


def selected(model, n_layers=18):
    layers=language(model).layers
    if len(layers)!=n_layers: raise ValueError(f'expected {n_layers} Gemma layers, found {len(layers)}')
    return {f'{i}.{key}':getattr(layer.self_attn,key) for i,layer in enumerate(layers)
            for key in ('q_proj','k_proj','v_proj')}


def collate(raws, transform, model_api, device, training):
    transformed=[transform(dict(x)) for x in raws]
    def stack(values):
        if isinstance(values[0],dict): return {k:stack([v[k] for v in values]) for k in values[0]}
        return torch.as_tensor(np.stack(values),device=device)
    batch=stack(transformed)
    actions=batch.pop('actions',None)
    obs=model_api.Observation.from_dict(batch)
    if training:
        if actions is None or actions.shape[1:]!=(10,32): raise ValueError('expected padded OpenPI action [B,10,32]')
        return obs,actions.float()
    return obs


def export(model, source, output):
    from safetensors.torch import save_model
    out=Path(output); out.mkdir(parents=True,exist_ok=False)
    save_model(model, str(out/'model.safetensors'))
    shutil.copytree(Path(source)/'assets',out/'assets')
