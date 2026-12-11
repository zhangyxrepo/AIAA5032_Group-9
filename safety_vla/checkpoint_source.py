"""Fetch the exact public base checkpoint objects listed in the source manifest."""
import argparse
import base64
import json
from pathlib import Path, PurePosixPath
from urllib.parse import quote, urlencode
from urllib.request import urlopen

from filelock import FileLock
import google_crc32c


def stream_signature(stream, destination=None):
    checksum = google_crc32c.Checksum()
    size = 0
    while block := stream.read(4 * 1024 * 1024):
        if destination is not None:
            destination.write(block)
        checksum.update(block)
        size += len(block)
    return size, base64.b64encode(checksum.digest()).decode("ascii")


def fetch_object(root, bucket, prefix, name, record):
    rel = PurePosixPath(name)
    target = (root / rel).resolve()
    if rel.is_absolute() or ".." in rel.parts or not target.is_relative_to(root.resolve()):
        raise ValueError("invalid checkpoint object path")
    expected = (record["size"], record["crc32c"])
    if target.is_file() and target.stat().st_size == expected[0]:
        with target.open("rb") as stream:
            if stream_signature(stream) == expected:
                return
    target.parent.mkdir(parents=True, exist_ok=True)
    url = ("https://storage.googleapis.com/storage/v1/b/" + quote(bucket, safe="") +
           "/o/" + quote(prefix+name, safe="") + "?" +
           urlencode({"alt":"media", "generation":record["generation"]}))
    partial = target.with_name(target.name+".partial")
    try:
        with urlopen(url, timeout=180) as src, partial.open("wb") as dst:
            actual = stream_signature(src, dst)
        if actual != expected:
            raise ValueError("public checkpoint object checksum or length differs: "+name)
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    manifest = json.loads(Path(args.manifest).read_text(encoding="utf-8"))
    root = Path(args.output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    with FileLock(str(root.parent/(root.name+".download.lock"))):
        for name, record in manifest["objects"].items():
            fetch_object(root, manifest["bucket"], manifest["prefix"], name, record)


if __name__ == "__main__":
    main()
