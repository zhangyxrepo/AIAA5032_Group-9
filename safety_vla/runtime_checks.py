"""Check installed public assets and the OpenPI transformers patch, not just versions."""
import argparse
from pathlib import Path
from .io import sha256, tree_sha256


def check_patch(source, installed):
    source=Path(source);installed=Path(installed)
    files=sorted(p for p in source.rglob('*.py') if '__pycache__' not in p.parts)
    if not files:raise ValueError('no upstream transformers patch sources found')
    for p in files:
        target=installed/p.relative_to(source)
        if not target.is_file() or sha256(target)!=sha256(p):raise ValueError('installed transformers patch missing or changed: '+str(p.relative_to(source)))
    return len(files)


def check_assets(source,receipt):
    expected=Path(receipt).read_text().strip()
    if len(expected)!=64 or tree_sha256(source)!=expected:raise ValueError('local public simulator assets differ from setup receipt')


def main():
    p=argparse.ArgumentParser(description=__doc__);s=p.add_subparsers(dest='mode',required=True)
    q=s.add_parser('patch');q.add_argument('--source',required=True)
    q=s.add_parser('assets');q.add_argument('--source',required=True);q.add_argument('--receipt',required=True)
    a=p.parse_args()
    if a.mode=='patch':
        import transformers
        print('verified patch files:',check_patch(a.source,Path(transformers.__file__).parent))
    else:check_assets(a.source,a.receipt);print('verified public simulator asset bytes')

if __name__=='__main__':main()
