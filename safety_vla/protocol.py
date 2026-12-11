"""Fail-fast protocol validation and canonical identities."""
import hashlib
import json
import math


def digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(',', ':'), allow_nan=False, ensure_ascii=False).encode()).hexdigest()


def validate_config(c):
    positive = ('action_horizon','state_dim','action_dim','train_steps','batch_size',
                'checkpoint_every','reference_trajectories','reference_observations','reference_tokens',
                'language_layers','max_steps','terminal_hold_steps','validation_episodes_per_task',
                'test_episodes_per_task','comparison_attempts_per_task','collection_attempts_per_task')
    for k in positive:
        if type(c.get(k)) is not int or c[k] <= 0: raise ValueError(f'{k}: expected positive integer')
    if (c['openpi_config'],c['action_horizon'],c['state_dim'],c['action_dim']) != ('pi05_libero',10,8,7):
        raise ValueError('this OpenPI adapter requires pi05_libero / H10 / state8 / action7')
    if not 0 <= c['warmup_steps'] < c['train_steps']: raise ValueError('invalid warmup')
    if not 0 < c['end_lr'] <= c['peak_lr'] or not math.isfinite(c['peak_lr']): raise ValueError('invalid LR')
    if not 0 <= c['relative_eigen_threshold'] <= 1: raise ValueError('invalid threshold')
    if c['terminal_hold_steps'] > c['max_steps']: raise ValueError('hold exceeds the episode step limit')
    if c['projection_matrices'] != ['q_proj','k_proj','v_proj']: raise ValueError('unsupported projected matrix inventory')
    if not 0 <= c['weight_decay'] or not math.isfinite(c['weight_decay']) or not 0 < c['gradient_clip'] < float('inf'):
        raise ValueError('invalid optimizer config')
    if len(c['adam_betas']) != 2 or not all(0 <= x < 1 for x in c['adam_betas']) or not 0 < c['adam_eps'] < float('inf'):
        raise ValueError('invalid AdamW config')
    return c
