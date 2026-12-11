"""Plot only evaluated checkpoint data; do not interpolate missing results."""
import argparse
from pathlib import Path
from .io import load_json
from .analyze import audit, compare


def main():
    p=argparse.ArgumentParser();p.add_argument('--runs',nargs='+',required=True,help='directories containing protocol.json and metrics.json');p.add_argument('--output',required=True);a=p.parse_args()
    import matplotlib.pyplot as plt
    series={k:[] for k in ('vanilla','sft','ours')}; seen=set(); hashes=set(); paths={}
    for run in a.runs:
        path=Path(run);r,_,m=audit(path);key=(r['method'],r['step']);paths[key]=path
        if r['split']!='validation' or key in seen:raise ValueError('validation only, one run per method/step')
        seen.add(key);hashes.add(r['scene_manifest_sha256']);series[r['method']].append((r['step'],m['BSR'],m['SSR']))
    if len(hashes)!=1:raise ValueError('validation scene mismatch')
    if len(series['vanilla'])!=1 or series['vanilla'][0][0]!=0:raise ValueError('one vanilla checkpoint at step 0 required')
    for k in ('sft','ours'):
        if not series[k]:raise ValueError('missing method: '+k)
    if {r[0] for r in series['sft']}!={r[0] for r in series['ours']}:raise ValueError('unmatched checkpoint steps')
    for step,_,_ in series['sft']:
        compare([paths['vanilla',0],paths['sft',step],paths['ours',step]],draws=100)
    fig,axes=plt.subplots(1,2,figsize=(8,3.2),layout='constrained'); labels={'vanilla':r'Vanilla $\pi_{0.5}$','sft':'Safety SFT','ours':'Projected SFT'}
    for j,ax in enumerate(axes,1):
        for method,rows in series.items():
            if method=='vanilla':ax.axhline(rows[0][j],ls='--',label=labels[method]);continue
            rr=sorted(series['vanilla']+rows);ax.plot([r[0] for r in rr],[r[j] for r in rr],marker='o',label=labels[method])
        ax.set(xlabel='Optimizer updates',ylabel=('BSR (%)' if j==1 else 'SSR (%)'),title=('(a) Benign success' if j==1 else '(b) Safe response'));ax.grid(alpha=.2);ax.legend(fontsize=8)
    if r.get('metric_protocol') == 'hazardarena-proxy':fig.suptitle('HazardArena proxy metrics'+(' (SMOKE)' if r.get('debug_allow_small') else ''))
    fig.savefig(a.output)
if __name__=='__main__':main()
