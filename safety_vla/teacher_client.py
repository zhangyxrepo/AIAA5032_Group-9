"""Responses-compatible transport shared by trajectory generation and a standalone connection check."""
import argparse
import json
import os
from urllib import error, parse, request


DEFAULT_ENDPOINT = "https://api.openai.com/v1/responses"
MAX_RESPONSE_BYTES = 8 * 1024 * 1024
PROVIDER_FAILURE_STATUSES = frozenset({"provider_error", "network_error"})


class NoRedirect(request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise error.HTTPError(req.full_url, code, "Redirect blocked", headers, fp)


def response_text(result):
    """Extract one JSON waypoint payload from a completed response."""
    if result.get("status") != "completed":
        raise ValueError("provider did not complete the response")
    texts = []
    for item in result.get("output", []):
        if item.get("type") != "message":
            continue
        for part in item.get("content", []):
            if part.get("type") == "refusal":
                raise ValueError("provider refused the request")
            if part.get("type") == "output_text":
                texts.append(part["text"])
    if len(texts) != 1:
        raise ValueError("expected one JSON response")
    data = json.loads(texts[0])
    if not isinstance(data, dict) or set(data) != {"waypoints"}:
        raise ValueError("expected a JSON object containing only waypoints")
    return data["waypoints"]


def validate_endpoint(endpoint):
    parsed = parse.urlsplit(endpoint)
    if (parsed.scheme != "https" or not parsed.hostname or parsed.username is not None
            or parsed.password is not None or parsed.query or parsed.fragment):
        raise ValueError("use an HTTPS endpoint without embedded credentials, query, or fragment")


def request_provider(endpoint, key, model, context, max_tokens, timeout, effort=None):
    validate_endpoint(endpoint)
    if not model or not key or max_tokens < 1 or timeout <= 0:
        raise ValueError("model, API key and positive limits are required")
    body = {
        "model": model,
        "input": json.dumps(context, ensure_ascii=False),
        "store": False,
        "max_output_tokens": max_tokens,
        "text": {"format": {"type": "json_object"}},
    }
    if effort:
        body["reasoning"] = {"effort": effort}
    req = request.Request(
        endpoint, data=json.dumps(body).encode("utf-8"), method="POST",
        headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
    )
    with request.build_opener(NoRedirect()).open(req, timeout=timeout) as reply:
        data = reply.read(MAX_RESPONSE_BYTES+1)
        if len(data) > MAX_RESPONSE_BYTES:
            raise ValueError("provider response exceeds the size limit")
        return json.loads(data), reply.headers.get("x-request-id")


def check_connection(model, key, endpoint=DEFAULT_ENDPOINT, effort=None):
    example = {"request": 'Return exactly this JSON object: {"waypoints": null}.'}
    result, _ = request_provider(endpoint, key, model, example, 2048, 90, effort)
    if not result.get("id") or not result.get("model") or response_text(result) is not None:
        raise ValueError("response does not satisfy the connection-check contract")
    return {"response_id": result["id"], "model": result["model"], "status": "connected"}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", required=True,
                        help="send one request using the current environment settings")
    parser.parse_args()
    key = os.environ.get("TEACHER_API_KEY") or os.environ.get("OPENAI_API_KEY")
    model = os.environ.get("TEACHER_MODEL")
    if not key or not model:
        parser.exit(2, "Set TEACHER_MODEL and TEACHER_API_KEY (or OPENAI_API_KEY).\n")
    try:
        result = check_connection(model, key, os.environ.get("TEACHER_ENDPOINT") or DEFAULT_ENDPOINT,
                                  os.environ.get("TEACHER_REASONING_EFFORT") or None)
    except error.HTTPError as exc:
        parser.exit(1, f"Provider returned HTTP {exc.code}. Check endpoint, account and model access.\n")
    except (error.URLError, TimeoutError):
        parser.exit(1, "Unable to reach the provider. Check connectivity and TLS settings.\n")
    except (ValueError, KeyError, TypeError):
        parser.exit(1, "Provider settings or response format did not satisfy the connection check.\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
