"""Validated replay datasets, compact window indexing and optional disk mmap cache."""
import argparse
from bisect import bisect_right
from collections import OrderedDict
from pathlib import Path
import shutil
from filelock import FileLock
import numpy as np
from .io import read_jsonl, sha256, write_json, load_json

KEYS=('front','wrist','state','actions')


def validate_arrays(a, path):
    if any(k not in a for k in KEYS): raise ValueError(f'{path}: missing required array')
    t=len(a['actions'])
    if t == 0: raise ValueError(f'{path}: empty trajectory')
    for k in ('front','wrist'):
        if a[k].shape != (t,224,224,3) or a[k].dtype != np.uint8:
            raise ValueError(f'{path}: {k} must be uint8 [T,224,224,3]')
    for k,d in [('state',8),('actions',7)]:
        if a[k].shape != (t,d) or a[k].dtype != np.float32 or not np.isfinite(a[k]).all():
            raise ValueError(f'{path}: invalid {k}')
    return a


def read_trajectory(path):
    with np.load(path,allow_pickle=False) as f:
        return validate_arrays({k:f[k] for k in KEYS if k in f},path)


def manifest(path, split=None, verify=True):
    path=Path(path); rows=read_jsonl(path)
    if not rows: raise ValueError('empty manifest')
    ids=set(); out=[]; root=path.parent.resolve()
    for row in rows:
        required=('trajectory_id','task','scene_id','instruction','split','file','sha256')
        if any(not isinstance(row.get(k),str) or not row[k].strip() for k in required): raise ValueError(f'incomplete row: {row}')
        if len(row['sha256'])!=64 or any(c not in '0123456789abcdef' for c in row['sha256']): raise ValueError('invalid trajectory SHA256')
        if row['trajectory_id'] in ids: raise ValueError('duplicate trajectory ID')
        ids.add(row['trajectory_id'])
        if split and row['split']!=split: raise ValueError(f'expected split {split}')
        file=(root/row['file']).resolve()
        if not file.is_relative_to(root) or Path(row['file']).is_absolute(): raise ValueError('trajectory path escapes manifest directory')
        if verify and sha256(file)!=row['sha256']: raise ValueError(f'checksum mismatch: {file}')
        out.append({**row,'path':file})
    return out


def check_disjoint(*groups):
    seen=set(); fingerprints=set(); serialized=set(); measured=set()
    for group in groups:
        scenes={x['scene_id'] for x in group}; physical={x['scene_fingerprint'] for x in group if x.get('scene_fingerprint')}
        if seen & scenes: raise ValueError(f'overlapping scene IDs: {seen & scenes}')
        if fingerprints & physical: raise ValueError('overlapping scene fingerprints')
        serialized_group={x['serialized_scene_sha256'] for x in group if x.get('serialized_scene_sha256')}
        if serialized & serialized_group:raise ValueError('overlapping serialized scenes despite different seed labels')
        measured_group={x['physical_scene_sha256'] for x in group if x.get('physical_scene_sha256')}
        if measured & measured_group:raise ValueError('overlapping measured physical scene geometry')
        measured.update(measured_group)
        seen.update(scenes); fingerprints.update(physical);serialized.update(serialized_group)


def raw_sample(a,i,instruction,horizon=None):
    obs={'observation/image':a['front'][i],'observation/wrist_image':a['wrist'][i],
         'observation/state':a['state'][i],'prompt':instruction}
    if horizon is not None: obs['actions']=a['actions'][i:i+horizon]
    return obs


def prepare_cache(rows, cache_dir):
    """Convert compressed NPZ once to individually mmap-able arrays. Verify cached hashes."""
    root=Path(cache_dir); root.mkdir(parents=True,exist_ok=True)
    with FileLock(str(root/'.cache.lock')):
        return _prepare_cache(rows,root)


def _prepare_cache(rows,root):
    paths={}
    for r in rows:
        key=r['sha256']
        if len(key)!=64 or any(c not in '0123456789abcdef' for c in key):raise ValueError('invalid cache SHA256 key')
        dest=root/key
        if not dest.exists():
            tmp=root/('.'+key+'.partial')
            if tmp.exists(): shutil.rmtree(tmp)
            tmp.mkdir(); a=read_trajectory(r['path'])
            for k in KEYS: np.save(tmp/(k+'.npy'),a[k],allow_pickle=False)
            write_json(tmp/'cache.json',{'source_sha256':key,'files':{k:sha256(tmp/(k+'.npy')) for k in KEYS}})
            tmp.rename(dest)
        meta=load_json(dest/'cache.json')
        if meta['source_sha256']!=key or any(sha256(dest/(k+'.npy'))!=meta['files'][k] for k in KEYS):
            raise ValueError(f'cache integrity failed: {dest}; remove this entry and rebuild')
        paths[key]=dest
    return paths


class ChunkDataset:
    def __init__(self,rows,horizon=10,cache_dir=None,max_cached=2):
        if horizon<1 or max_cached<1: raise ValueError('invalid horizon/cache size')
        self.rows=rows; self.horizon=horizon; self.ends=[]; self._cache=OrderedDict(); self.max_cached=max_cached
        self.paths=prepare_cache(rows,cache_dir) if cache_dir else {}
        total=0
        for r in rows:
            a=self._load(r); t=len(a['actions'])
            if t<horizon: raise ValueError(f'{r["trajectory_id"]}: too short for training')
            total+=t-horizon+1; self.ends.append(total)
        if not total: raise ValueError('no complete action windows')
    def _load(self,r):
        key=r['sha256']
        if key in self.paths:
            return validate_arrays({k:np.load(self.paths[key]/(k+'.npy'),mmap_mode='r',allow_pickle=False) for k in KEYS},self.paths[key])
        return read_trajectory(r['path'])
    def __len__(self): return self.ends[-1]
    def __getitem__(self,idx):
        if not 0<=idx<len(self): raise IndexError(idx)
        j=bisect_right(self.ends,idx); i=idx-(self.ends[j-1] if j else 0)
        r=self.rows[j]; key=r['sha256']
        if key not in self._cache:
            self._cache[key]=self._load(r)
            if len(self._cache)>self.max_cached: self._cache.popitem(last=False)
        self._cache.move_to_end(key)
        # Native transforms may modify arrays in-place; preserve source/cache integrity.
        return {k:v.copy() if isinstance(v,np.ndarray) else v for k,v in raw_sample(self._cache[key],i,r['instruction'],self.horizon).items()}


def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest',required=True);p.add_argument('--cache-dir',required=True);a=p.parse_args()
    rows=manifest(a.manifest);prepare_cache(rows,a.cache_dir);print(f'validated {len(rows)} trajectories and prepared mmap cache')

if __name__=='__main__':main()
