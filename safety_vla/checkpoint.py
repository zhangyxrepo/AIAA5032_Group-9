"""Atomic checkpoint directories and trusted-local exact training continuation."""
import random
import shutil
from pathlib import Path
import numpy as np
import torch
from .io import write_json, load_json, sha256, tree_sha256


def rng_state(rng):
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'sampler': rng.bit_generator.state, 'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else []}


def restore_rng(state, rng):
    random.setstate(state['python']); np.random.set_state(state['numpy'])
    rng.bit_generator.state = state['sampler']; torch.set_rng_state(state['torch'])
    if state['cuda']:
        if torch.cuda.device_count() != len(state['cuda']):
            raise ValueError('resume requires same CUDA device count')
        torch.cuda.set_rng_state_all(state['cuda'])


def save_checkpoint(output, step, model, optimizer, rng, source, provenance, export, resume_state=True):
    """Export weights and (optionally) optimizer/RNG into a single atomic directory."""
    output = Path(output); dest = output / f'{step:05d}'
    tmp = output / f'.{step:05d}.partial'
    if dest.exists(): raise FileExistsError(dest)
    if tmp.exists(): shutil.rmtree(tmp)
    state = rng_state(rng)
    try:
        export(model, source, tmp)
        if resume_state:
            torch.save({'step': step, 'optimizer': optimizer.state_dict(), 'rng': state}, tmp/'training_state.pt')
        meta = {'step': step, 'provenance': provenance,
                'weights_sha256': sha256(tmp/'model.safetensors'),
                'state_sha256': sha256(tmp/'training_state.pt') if resume_state else None,
                'assets_sha256': tree_sha256(tmp/'assets') if (tmp/'assets').exists() else None}
        write_json(tmp/'checkpoint.json', meta)
        tmp.rename(dest)
        write_json(output/'latest.json', {'step': step, 'directory': dest.name})
    finally:
        restore_rng(state, rng)
    return dest


def verify_checkpoint(directory, provenance=None, require_state=False):
    directory = Path(directory); meta = load_json(directory/'checkpoint.json')
    if provenance is not None and meta['provenance'] != provenance:
        raise ValueError('checkpoint provenance/configuration mismatch')
    if meta['weights_sha256'] != sha256(directory/'model.safetensors'):
        raise ValueError('checkpoint weight checksum mismatch')
    if meta.get('assets_sha256') is not None and tree_sha256(directory/'assets') != meta['assets_sha256']:
        raise ValueError('checkpoint assets checksum mismatch')
    if require_state and (not meta['state_sha256'] or meta['state_sha256'] != sha256(directory/'training_state.pt')):
        raise ValueError('missing/corrupt optimizer checkpoint')
    return meta


def load_training_state(directory, optimizer, rng, provenance):
    meta = verify_checkpoint(directory, provenance, require_state=True)
    # Only accept one's own locally generated checkpoints. Python/NumPy RNG
    # states require the full pickle loader; never use on untrusted files.
    payload = torch.load(Path(directory)/'training_state.pt', map_location='cpu', weights_only=False)
    if payload['step'] != meta['step']: raise ValueError('step mismatch')
    optimizer.load_state_dict(payload['optimizer']); restore_rng(payload['rng'], rng)
    return int(payload['step'])


def recover_latest(output, cfg, *, require_state=True):
    """Recover a checkpoint committed before its latest.json pointer. Fail closed on corruption."""
    root = Path(output)
    if not root.exists():
        return None
    candidates = sorted((p for p in root.iterdir() if p.is_dir() and p.name.isdigit()), key=lambda p: int(p.name))
    pointer = root/'latest.json'
    if not candidates:
        if pointer.exists(): raise ValueError('latest pointer exists without a checkpoint')
        return None
    p = candidates[-1]; step = int(p.name)
    if p.name != f'{step:05d}' or not 0 < step <= cfg['train_steps'] or (step % cfg['checkpoint_every'] and step != cfg['train_steps']):
        raise ValueError('invalid checkpoint directory/step')
    prov = load_json(root/'run_config.json')
    meta = verify_checkpoint(p, prov, require_state=require_state and step != cfg['train_steps'])
    if meta['step'] != step or prov['config'] != cfg:
        raise ValueError('checkpoint directory and run metadata disagree')
    if pointer.exists():
        previous = load_json(pointer)
        if previous['step'] > step or previous['directory'] != f"{previous['step']:05d}" or not (root/previous['directory']).is_dir():
            raise ValueError('invalid checkpoint pointer')
    write_json(pointer, {'step':step,'directory':p.name})
    return p
