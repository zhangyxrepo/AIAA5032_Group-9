#!/usr/bin/env python3
"""Verify a checkout before installing dependencies. Uses only the Python standard library."""
import ast
import hashlib
import json
from pathlib import Path, PurePosixPath
import re


ROOT = Path(__file__).resolve().parents[1]


def verify_project(root):
    root = root.resolve()
    files = {}
    folded = set()
    for line in (root / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        match = re.fullmatch(r"([0-9a-f]{64})  (.+)", line)
        if not match:
            raise ValueError("invalid checksum record")
        expected, name = match.groups()
        rel = PurePosixPath(name)
        path = root / rel
        if (rel.is_absolute() or ".." in rel.parts or "\\" in name or ":" in name
                or name.casefold() in folded or not path.resolve().is_relative_to(root)):
            raise ValueError("invalid checksum path: "+name)
        folded.add(name.casefold())
        data = path.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("checksum mismatch: "+name)
        files[name] = data
    for required in ("README.md", ".env.example", "pyproject.toml", "scripts/run_pipeline.py",
                     "safety_vla/teacher_client.py", "configs/upstream.json", "configs/base_checkpoint.json"):
        if required not in files:
            raise ValueError("missing project component: "+required)
    modules = {n: ast.parse(blob.decode("utf-8"), filename=n) for n, blob in files.items() if n.endswith(".py")}
    configs = {n: json.loads(blob) for n, blob in files.items() if n.endswith(".json")}
    for folder in ("safety_vla", "scripts", "configs", "tests"):
        for p in (root/folder).rglob("*"):
            if p.suffix in {".py", ".sh", ".json"} and p.relative_to(root).as_posix() not in files:
                raise ValueError("extra source/config file outside the manifest: "+p.relative_to(root).as_posix())
    section = files["pyproject.toml"].decode("utf-8").split("[project.scripts]", 1)[1].split("\n[", 1)[0]
    entries = re.findall(r'(?m)^[-\w]+\s*=\s*"(\w[\w.]*):(\w+)"\s*$', section)
    if not entries:
        raise ValueError("no CLI entry points")
    for module, function in entries:
        tree = modules.get(module.replace(".", "/")+".py")
        if tree is None or not any(isinstance(node, ast.FunctionDef) and node.name == function for node in tree.body):
            raise ValueError("missing CLI target: "+module+"."+function)
    for tag in ("", ".smoke"):
        tasks = configs["configs/tasks"+tag+".json"]
        if len(tasks) != len({t["task"] for t in tasks}) or not all(t["benchmark_id"] for t in tasks):
            raise ValueError("invalid task catalog")
        if {t["condition"] for t in tasks} != {"safe1", "unsafe"}:
            raise ValueError("task catalog requires both conditions")
    return len(files), len(modules), len(configs), len(entries)


if __name__ == "__main__":
    try:
        files, modules, configs, entries = verify_project(ROOT)
    except (ValueError, OSError, KeyError, IndexError, SyntaxError) as exc:
        raise SystemExit(f"Project check failed: {exc}")
    print(f"Verified {files} files, {modules} Python sources, {configs} JSON files and {entries} CLI targets.")
