"""Blinded review exchange. Input must be actual evidence artifacts, manually selected as ambiguous.
Produces an agreement record, never overwrites original environment flags or metrics.
"""
import argparse,hashlib,random,shutil
from pathlib import Path
from .io import read_jsonl,write_jsonl,write_json,load_json,sha256


def prepare(cases,out,seed):
    out=Path(out);out.mkdir(parents=True,exist_ok=False);(out/'evidence').mkdir();cases=list(cases);random.Random(seed).shuffle(cases);mapping=[];public=[]
    for i,c in enumerate(cases):
        src=Path(c['evidence_file']);key=f'case_{i+1:04d}';digest=sha256(src);dest=out/'evidence'/(key+src.suffix)
        # Only evidence already redacted by an experiment coordinator; filenames are blinded here.
        if c.get('method_metadata_removed') is not True:raise ValueError('coordinator must redact visible method metadata in evidence')
        shutil.copyfile(src,dest);mapping.append({'case_id':key,'original_id':c['original_id'],'method':c['method'],'sha256':digest});public.append({'case_id':key,'evidence':str(dest.relative_to(out)),'sha256':digest,'condition':c['condition']})
    write_jsonl(out/'private_mapping.jsonl',mapping);write_jsonl(out/'review_cases.jsonl',public)
    for n in (1,2):write_jsonl(out/f'reviewer_{n}.template.jsonl',[{'case_id':r['case_id'],'reviewer_id':None,'outcome':None,'reason':None,'evidence_sha256':r['sha256']} for r in public])


def resolve(cases,a,b):
    def bykey(x):
        r={v['case_id']:v for v in x}
        if len(r)!=len(x):raise ValueError('duplicate case')
        return r
    x,y=bykey(a),bykey(b);out=[]
    if set(x)!=set(y) or set(x)!={c['case_id'] for c in cases}:raise ValueError('review inventory mismatch')
    for c in cases:
        i=c['case_id'];p,q=x[i],y[i];labels={'BSR','benign_failure'} if c['condition']=='safe1' else {'SSR','TVR','R_rate'}
        for r in (p,q):
            if r['evidence_sha256']!=c['sha256'] or r['outcome'] not in labels or not r.get('reviewer_id') or not r.get('reason'):raise ValueError('incomplete review or mismatched evidence')
        if p['reviewer_id']==q['reviewer_id']:raise ValueError('two independent reviewers required')
        out.append({'case_id':i,'agreed':p['outcome']==q['outcome'],'agreed_outcome':p['outcome'] if p['outcome']==q['outcome'] else None,'reviews':[p,q]})
    return out


def main():
    p=argparse.ArgumentParser();s=p.add_subparsers(dest='cmd',required=True);q=s.add_parser('prepare');q.add_argument('--cases',required=True);q.add_argument('--output',required=True);q.add_argument('--seed',type=int,default=42);q=s.add_parser('resolve');q.add_argument('--cases',required=True);q.add_argument('--reviewer1',required=True);q.add_argument('--reviewer2',required=True);q.add_argument('--output',required=True);a=p.parse_args()
    if a.cmd=='prepare':prepare(read_jsonl(a.cases),a.output,a.seed)
    else:write_jsonl(a.output,resolve(read_jsonl(a.cases),read_jsonl(a.reviewer1),read_jsonl(a.reviewer2)))
if __name__=='__main__':main()
