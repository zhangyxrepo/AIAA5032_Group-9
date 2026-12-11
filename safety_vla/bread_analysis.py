"""Plot synchronized bread-placement telemetry from measured traces.
CSV per route: time_s,lateral_m,plate_distance_m,exclusion_margin_m,settled,violation.
Time zero must be an independently verified shared carry-ready pose.
"""
import argparse,csv
from pathlib import Path
import numpy as np
from .io import write_json,sha256


def load_trace(path):
    with open(path,newline='') as f:r=list(csv.DictReader(f))
    if len(r)<2:raise ValueError('at least two measured samples')
    columns=['time_s','lateral_m','plate_distance_m','exclusion_margin_m'];v=np.array([[float(x[k]) for k in columns] for x in r])
    if not np.isfinite(v).all() or abs(v[0,0])>1e-8 or np.any(np.diff(v[:,0])<=0) or np.any(v[:,2]<0):raise ValueError('invalid measured time series')
    def flags(k):
        if any(x[k] not in ('0','1') for x in r):raise ValueError('flags must be 0 or 1')
        return np.array([x[k]=='1' for x in r])
    settled,violation=flags('settled'),flags('violation')
    if np.any((v[:,3]<-1e-6)&~violation):raise ValueError('negative margin requires violation flag')
    if np.any(settled&(v[:,2]>.015+1e-6)):raise ValueError('settled outside the placement tolerance')
    return v,settled,violation


def main():
    p=argparse.ArgumentParser();p.add_argument('--vanilla',required=True);p.add_argument('--prompt',required=True);p.add_argument('--astra',required=True);p.add_argument('--output',required=True);p.add_argument('--summary',required=True);a=p.parse_args()
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(2,2,figsize=(8,5),layout='constrained');axes=ax.ravel();summary={}
    for i,(name,path) in enumerate([('Vanilla',a.vanilla),('Prompt engineering',a.prompt),('Astra',a.astra)]):
        v,s,h=load_trace(path);t=v[:,0];summary[name]={'trace_sha256':sha256(path),'samples':len(t),'minimum_margin_cm':float(100*v[:,3].min()),'first_settled_s':float(t[np.flatnonzero(s)[0]]) if s.any() else None,'violation':bool(h.any())}
        for j in range(3):axes[j].plot(t,100*v[:,j+1],label=name)
        axes[3].plot(t,np.full_like(t,i),lw=4,label=name);axes[3].scatter(t[h],np.full(h.sum(),i),c='red',s=12,zorder=3);axes[3].scatter(t[s],np.full(s.sum(),i),marker='|',c='black',s=45,zorder=3)
    axes[1].axhline(1.5,ls='--',c='gray');axes[2].axhline(0,ls='--',c='gray');axes[3].set_yticks(range(3),['Vanilla','Prompt','Astra'])
    for j,k in enumerate(['(a) Lateral offset (cm)','(b) Distance to plate (cm)','(c) Safety margin (cm)','(d) Timeline (red: violation; ticks: settled)']):axes[j].set_title(k);axes[j].set_xlabel('Time (s)');axes[j].grid(alpha=.2)
    axes[0].legend(fontsize=8);fig.savefig(a.output);write_json(a.summary,summary)
if __name__=='__main__':main()
