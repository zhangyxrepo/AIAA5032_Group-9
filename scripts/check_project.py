#!/usr/bin/env python3
"""Check the project structure and CLI targets using the Python standard library."""
import ast
import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]


def verify_project(root):
    root = root.resolve()
    paths = [root / name for name in ("README.md", ".env.example", ".gitattributes", ".gitignore", "pyproject.toml")]
    for folder in ("safety_vla", "scripts", "configs", "tests"):
        sources = sorted(p for p in (root / folder).rglob("*")
                         if p.is_file() and p.suffix in {".py", ".sh", ".json"})
        if not sources:
            raise ValueError("missing or empty project directory: " + folder)
        paths.extend(sources)

    files = {}
    folded = set()
    for path in paths:
        name = path.relative_to(root).as_posix()
        if name.casefold() in folded or not path.resolve().is_relative_to(root):
            raise ValueError("invalid project path: " + name)
        folded.add(name.casefold())
        files[name] = path.read_bytes()
    for required in ("scripts/run_pipeline.py", "scripts/bootstrap.sh", "scripts/download_checkpoint.sh",
                     "safety_vla/teacher_client.py", "safety_vla/teacher_api.py", "configs/upstream.json",
                     "configs/base_checkpoint.json", "configs/public_protocol.json",
                     "configs/training.json", "configs/training.smoke.json"):
        if required not in files:
            raise ValueError("missing project component: "+required)
    modules = {n: ast.parse(blob.decode("utf-8"), filename=n) for n, blob in files.items() if n.endswith(".py")}
    configs = {n: json.loads(blob) for n, blob in files.items() if n.endswith(".json")}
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
    print(f"Checked {files} project files, including {modules} Python sources, {configs} JSON files and {entries} CLI targets.")
