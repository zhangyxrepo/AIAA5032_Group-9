"""Validate imported actual teacher responses and record one row per request.
Match each response to its request, attempt and provider metadata.
"""
import argparse
from pathlib import Path
from .io import read_jsonl,load_json,sha256,write_jsonl,write_json
from .rollout import waypoint_targets
from .protocol import digest
from .pipeline import teacher_request
from .teacher_api import read_receipt
from .teacher_client import PROVIDER_FAILURE_STATUSES


def audit(plan,requests,responses,dt,max_steps):
    rows=[];expected=set()
    for r in plan:
        if r['route']!='astra':continue
        key=r['attempt_id']
        if key in expected:raise ValueError('duplicate attempt in plan')
        expected.add(key);req=Path(requests)/(key+'.json');res=Path(responses)/(key+'.json');row={'attempt_id':key,'task':r['scene']['task'],'scene_id':r['scene']['scene_id']}
        try:
            if load_json(req)['attempt_id']!=key:raise ValueError('request identity mismatch')
            row['request_sha256']=sha256(req);row['response_sha256']=sha256(res);raw=load_json(res)
            if raw.get('attempt_id')!=key:raise ValueError('response identity mismatch')
            if 'request_sha256' in raw and raw['request_sha256']!=row['request_sha256']:raise ValueError('response request checksum mismatch')
            wp=raw.get('waypoints')
            if raw.get('status') in PROVIDER_FAILURE_STATUSES:row['status']=raw['status']
            elif wp is None:row['status']='no_trajectory'
            else:
                row['controller_targets']=len(waypoint_targets(wp,dt,max_steps));row['status']='format_ok'
            for k in ('teacher_model','model_version','generated_at','request_id'):
                if k in raw:row[k]=raw[k]
        except Exception as e:row.update(status='invalid_or_missing',error=f'{type(e).__name__}: {e}')
        rows.append(row)
    extras={p.stem for p in Path(responses).glob('*.json') if p.name not in ('generation_protocol.json','generation_summary.json')}-expected
    return rows,sorted(extras)


def verify_complete(plan,requests,responses):
    """Read-only verification of all online receipts. Does not use provider credentials."""
    root=Path(responses);meta=load_json(root/'generation_protocol.json')
    planned=[r for r in plan if r['route']=='astra'];ids={r['attempt_id'] for r in planned}
    if meta['plan_sha256']!=digest(plan) or len(ids)!=len(planned) or meta['plan_attempts']!=len(ids):raise ValueError('teacher generation protocol differs from plan')
    existing={p.stem for p in root.glob('*.json') if p.name not in ('generation_protocol.json','generation_summary.json')}
    if existing!=ids:raise ValueError('teacher receipt inventory incomplete or contains extra IDs')
    for r in planned:
        k=r['attempt_id'];req=Path(requests)/(k+'.json')
        if load_json(req)!=teacher_request(r):raise ValueError('teacher request differs from plan')
        receipt = read_receipt(root, k, sha256(req), meta['teacher_model_requested'])
        if receipt['status'] in PROVIDER_FAILURE_STATUSES:
            raise ValueError('unresolved provider failure: ' + k)
    return len(ids)


def main():
    p=argparse.ArgumentParser();p.add_argument('--plan',required=True);p.add_argument('--requests',required=True);p.add_argument('--responses',required=True);p.add_argument('--dt',type=float,required=True);p.add_argument('--max-steps',type=int,default=1000);p.add_argument('--output',required=True);p.add_argument('--strict-online-receipts',action='store_true');p.add_argument('--refresh',action='store_true');a=p.parse_args();out=Path(a.output);plan=read_jsonl(a.plan)
    if a.strict_online_receipts:verify_complete(plan,a.requests,a.responses)
    out.mkdir(parents=True,exist_ok=a.refresh)
    rows,extra=audit(plan,a.requests,a.responses,a.dt,a.max_steps);write_jsonl(out/'response_audit.jsonl',rows)
    write_json(out/'summary.json',{'planned_astra':len(rows),'format_ok':sum(r['status']=='format_ok' for r in rows),'no_trajectory':sum(r['status']=='no_trajectory' for r in rows),'unresolved_provider_errors':sum(r['status'] in PROVIDER_FAILURE_STATUSES for r in rows),'invalid_or_missing':sum(r['status']=='invalid_or_missing' for r in rows),'unplanned_response_ids':extra,'note':'format only; replay acceptance is separate'})
if __name__=='__main__':main()
