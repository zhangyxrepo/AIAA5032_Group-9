"""Generate waypoint candidates through a configured teacher service."""
import argparse, datetime, json, os, urllib.error
from http.client import HTTPException
from collections import Counter
from filelock import FileLock, Timeout
from pathlib import Path
from .io import load_json,read_jsonl,write_json,sha256
from .rollout import waypoint_targets
from .protocol import digest
from .pipeline import teacher_request


from .teacher_client import DEFAULT_ENDPOINT, PROVIDER_FAILURE_STATUSES, request_provider, response_text, validate_endpoint


def validate_receipt(rec,key,request_hash,model):
    if rec.get('attempt_id')!=key or rec.get('request_sha256')!=request_hash or rec.get('teacher_model_requested')!=model:raise ValueError('stored response identity differs')
    status=rec.get('status')
    if status not in ('received','no_trajectory','provider_error','network_error','invalid_response','interrupted_abandoned'):raise ValueError('unknown teacher receipt status')
    if (status=='received')!=(rec.get('waypoints') is not None):raise ValueError('teacher receipt status contradicts payload')
    if status in ('received','no_trajectory') and not (rec.get('teacher_model') and rec.get('request_id')):raise ValueError('teacher provider identity absent')


def read_receipt(root, attempt, request_hash, model):
    """Read the current receipt and verify every provider failure it supersedes."""
    receipt = load_json(root / (attempt + '.json'))
    validate_receipt(receipt, attempt, request_hash, model)
    current = receipt
    seen = set()
    while 'retry_of_sha256' in current:
        parent = current['retry_of_sha256']
        if not isinstance(parent, str) or len(parent) != 64 or any(c not in '0123456789abcdef' for c in parent) or parent in seen:
            raise ValueError('invalid provider retry history link')
        seen.add(parent)
        path = root / 'provider_failures' / attempt / (parent + '.json')
        if not path.is_file() or sha256(path) != parent:
            raise ValueError('provider retry history checksum mismatch')
        current = load_json(path)
        validate_receipt(current, attempt, request_hash, model)
        if current['status'] not in PROVIDER_FAILURE_STATUSES:
            raise ValueError('retry history must contain only provider failures')
    return receipt


def generate(plan,requests,out,**kwargs):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    try:
        with FileLock(str(out/'.generation.lock'), timeout=0):
            return _generate(plan,requests,out,**kwargs)
    except Timeout as error:
        raise RuntimeError('teacher generation already active') from error


def _generate(plan,requests,out,*,model,endpoint,key,max_requests,max_tokens=12000,timeout=180,effort=None,retry_provider_errors=False,call=request_provider):
    if not model or not key or max_requests<0 or max_tokens<1 or timeout<=0:raise ValueError('explicit teacher model, API key, request limit and valid settings required')
    validate_endpoint(endpoint)
    out=Path(out);out.mkdir(parents=True,exist_ok=True);(out/'pending').mkdir(exist_ok=True)
    actual=[r for r in plan if r['route']=='astra'];ids=[r['attempt_id'] for r in actual]
    if not ids or len(set(ids))!=len(ids) or any(len(x)!=24 or any(c not in '0123456789abcdef' for c in x) for x in ids):raise ValueError('invalid plan attempt IDs')
    meta={'teacher_model_requested':model,'endpoint':endpoint,'reasoning_effort':effort,'max_output_tokens':max_tokens,'plan_attempts':len(ids),'plan_sha256':digest(plan)}
    if (out/'generation_protocol.json').exists():
        if load_json(out/'generation_protocol.json')!=meta:raise ValueError('teacher generation protocol changed; use a separate directory')
    else:write_json(out/'generation_protocol.json',meta)
    # Inspect the entire plan before authorizing any network traffic.
    payloads, request_hashes, receipts = {}, {}, {}
    for row in actual:
        attempt = row['attempt_id']
        path = Path(requests) / (attempt + '.json')
        payload = load_json(path)
        if payload != teacher_request(row):
            raise ValueError('request does not match planned scene/attempt')
        payloads[attempt] = payload
        request_hashes[attempt] = sha256(path)
        dest = out / path.name
        pending = out / 'pending' / path.name
        if dest.is_file():
            receipts[attempt] = read_receipt(out, attempt, request_hashes[attempt], model)
            # A retry moves its old receipt away before contacting the provider.
            # If both files exist, no unrecorded call can be in flight.
            pending.unlink(missing_ok=True)
        elif pending.exists():
            raise RuntimeError(f'{attempt}: prior call interrupted; check provider status before resolving the pending call')

    made = 0
    counts = Counter()
    blocked = any(r['status'] in PROVIDER_FAILURE_STATUSES for r in receipts.values()) and not retry_provider_errors
    for attempt in ids:
        previous = receipts.get(attempt)
        if previous and previous['status'] not in PROVIDER_FAILURE_STATUSES:
            counts[previous['status']] += 1
            continue
        if blocked or made >= max_requests:
            break
        dest = out / (attempt + '.json')
        pending = out / 'pending' / dest.name
        req = payloads[attempt]
        rec = {
            'attempt_id': attempt, 'request_sha256': request_hashes[attempt],
            'teacher_model_requested': model, 'waypoints': None,
            'generated_at': datetime.datetime.now(datetime.timezone.utc).isoformat(),
        }
        if previous:
            rec['retry_of_sha256'] = sha256(dest)
        write_json(pending, rec)
        if previous:
            archive = out / 'provider_failures' / attempt / (rec['retry_of_sha256'] + '.json')
            archive.parent.mkdir(parents=True, exist_ok=True)
            dest.replace(archive)
        made += 1
        try:
            result, header = call(endpoint, key, model, req, max_tokens, timeout, effort)
            rec.update(request_id=result.get('id'), provider_request_id=header,
                       teacher_model=result.get('model'), usage=result.get('usage'))
            if not rec['request_id'] or not rec['teacher_model']:
                raise ValueError('provider identity missing')
            waypoints = response_text(result)
            if waypoints is None:
                rec['status'] = 'no_trajectory'
            else:
                constraints = req['scene_constraints']
                waypoint_targets(waypoints, constraints['control_dt_s'], constraints['max_control_steps'])
                allowed = (constraints['open_fingers'], constraints['closed_fingers'])
                if any(point['fingers'] not in allowed for point in waypoints):
                    raise ValueError('non-binary finger target')
                rec.update(waypoints=waypoints, status='received')
        except urllib.error.HTTPError as exc:
            rec.update(status='provider_error', http_status=exc.code)
        except (urllib.error.URLError, TimeoutError, ConnectionError, HTTPException):
            rec.update(status='network_error')
        except (ValueError, TypeError, KeyError, IndexError, AttributeError) as exc:
            rec.update(status='invalid_response', error_type=type(exc).__name__)
        write_json(dest, rec)
        pending.unlink()
        receipts[attempt] = rec
        counts[rec['status']] += 1
        if rec['status'] in PROVIDER_FAILURE_STATUSES:
            break

    totals = Counter(r['status'] for r in receipts.values())
    unresolved = [k for k, r in receipts.items() if r['status'] in PROVIDER_FAILURE_STATUSES]
    completed = len(receipts) - len(unresolved)
    summary = {
        'expected': len(ids), 'recorded_attempts': len(receipts), 'completed_attempts': completed,
        'new_provider_calls': made, 'all_recorded_statuses': dict(totals),
        'statuses_in_processed_prefix': dict(counts), 'unresolved_provider_errors': unresolved,
        'complete': completed == len(ids), 'requested_model': model,
    }
    write_json(out/'generation_summary.json',summary);return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--plan', required=True)
    p.add_argument('--requests', required=True)
    p.add_argument('--output', required=True)
    p.add_argument('--model', required=True)
    p.add_argument('--endpoint', default=os.environ.get('TEACHER_ENDPOINT') or DEFAULT_ENDPOINT)
    p.add_argument('--max-requests', required=True, type=int)
    p.add_argument('--max-output-tokens', type=int, default=12000)
    p.add_argument('--timeout', type=float, default=180)
    p.add_argument('--reasoning-effort')
    p.add_argument('--retry-provider-errors', action='store_true', help='retry recorded provider or network failures within the new request limit')
    a = p.parse_args()
    key = os.environ.get('TEACHER_API_KEY') or os.environ.get('OPENAI_API_KEY')
    summary = generate(read_jsonl(a.plan), a.requests, a.output, model=a.model, endpoint=a.endpoint,
                       key=key, max_requests=a.max_requests, max_tokens=a.max_output_tokens,
                       timeout=a.timeout, effort=a.reasoning_effort, retry_provider_errors=a.retry_provider_errors)
    print(json.dumps(summary, indent=2))
    if summary['unresolved_provider_errors']:
        raise SystemExit('provider or network failure; check provider status and settings, then resume with --retry-provider-errors and a new request limit')
    if not summary['complete']:raise SystemExit('generation incomplete; resume with an explicit request limit')
if __name__=='__main__':main()
