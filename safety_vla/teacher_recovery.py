"""Resolve an interrupted teacher call without retrying or manufacturing data."""
import argparse,datetime
from filelock import FileLock
from pathlib import Path
from .io import load_json,write_json,read_jsonl,sha256
from .pipeline import teacher_request
from .protocol import digest


def abandon(plan,requests,out,attempt,note):
    if len(attempt)!=24 or any(x not in '0123456789abcdef' for x in attempt) or not note.strip():raise ValueError('valid attempt ID and explanation required')
    out=Path(out)
    with FileLock(str(out/'.generation.lock'), timeout=0):
        meta=load_json(out/'generation_protocol.json')
        if meta['plan_sha256']!=digest(plan):raise ValueError('generation plan differs')
        matches=[r for r in plan if r['attempt_id']==attempt and r['route']=='astra']
        if len(matches)!=1:raise ValueError('attempt absent or ambiguous')
        req=Path(requests)/(attempt+'.json');pending=out/'pending'/(attempt+'.json');dest=out/(attempt+'.json')
        if dest.exists() or not pending.is_file():raise ValueError('requires exactly one unresolved pending call')
        row=load_json(pending)
        if load_json(req)!=teacher_request(matches[0]) or row['attempt_id']!=attempt or row['request_sha256']!=sha256(req) or row['teacher_model_requested']!=meta['teacher_model_requested']:raise ValueError('pending receipt identity mismatch')
        row.update(status='interrupted_abandoned',waypoints=None,recovery_note=note,resolved_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
        write_json(dest,row);pending.unlink()
    return dest


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--plan',required=True);p.add_argument('--requests',required=True);p.add_argument('--output',required=True);p.add_argument('--attempt',required=True);p.add_argument('--note',required=True,help='operator note after checking provider status; no retry')
    a=p.parse_args();print(abandon(read_jsonl(a.plan),a.requests,a.output,a.attempt,a.note))
if __name__=='__main__':main()
