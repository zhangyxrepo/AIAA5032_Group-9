import json, hashlib, importlib
from pathlib import Path


def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write_json(path, obj):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    temp.replace(path)


def read_jsonl(path):
    return [json.loads(s) for s in Path(path).read_text(encoding='utf-8').splitlines() if s.strip()]


def append_jsonl(path, row):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a', encoding='utf-8') as f:
        f.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')


def write_jsonl(path, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix+'.tmp')
    with tmp.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False)+'\n')
    tmp.replace(path)


def sha256(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda: f.read(2**20), b''): h.update(block)
    return h.hexdigest()


def factory(spec, **kwargs):
    module, name = spec.split(':', 1)
    return getattr(importlib.import_module(module), name)(**kwargs)


def tree_sha256(path):
    """Hash filenames and file contents; order-independent across copies."""
    root=Path(path)
    if not root.is_dir(): raise FileNotFoundError(root)
    files=sorted(p for p in root.rglob('*') if p.is_file())
    if not files: raise ValueError(f'empty asset directory: {root}')
    h=hashlib.sha256()
    for p in files:
        h.update(p.relative_to(root).as_posix().encode()+b'\0'+sha256(p).encode()+b'\n')
    return h.hexdigest()


def array_digest(array):
    """Hash exact array values, dtype and dimensions, independent of memory layout."""
    import numpy as np
    a=np.ascontiguousarray(array)
    h=hashlib.sha256()
    h.update(json.dumps([a.dtype.str,list(a.shape)],separators=(',',':')).encode()+b'\0')
    h.update(a.tobytes(order='C'))
    return h.hexdigest()
