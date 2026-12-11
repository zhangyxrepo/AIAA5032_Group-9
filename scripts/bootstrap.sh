#!/usr/bin/env bash
# Ubuntu/Linux: resolve once, lock concrete upstream revisions and package inventories.
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
EXT=$(realpath -m "${EXT_ROOT:-$ROOT/external}"); mkdir -p "$EXT" "$ROOT/runtime"
command -v uv >/dev/null || { echo 'Install uv first: https://docs.astral.sh/uv/getting-started/installation/'; exit 2; }
command -v git >/dev/null
read_pin() {
  python3 -c 'import json,sys; print(json.load(open(sys.argv[1], encoding="utf-8"))[sys.argv[2]])' "$ROOT/configs/upstream.json" "$1"
}
OPENPI_REV=${OPENPI_REV:-$(read_pin openpi_commit)}
HAZARD_REV=${HAZARD_REV:-$(read_pin hazardarena_commit)}
if [[ "${HAZARDARENA_ASSET_REPO:-HazardArena-anon/hazardarena-assets}" == 'HazardArena-anon/hazardarena-assets' ]]; then
  export ASSET_REV="${ASSET_REV:-$(read_pin asset_revision)}"
fi
clone_locked() {
  local url=$1 dest=$2 rev=$3 lock=$4
  if [[ -s "$lock" ]]; then
    local saved; saved=$(cat "$lock")
    [[ -z "$rev" || "$rev" == "$saved" ]] || { echo "Revision differs from $lock" >&2; exit 2; }
    rev=$saved
  fi
  if [[ ! -d "$dest/.git" ]]; then git clone "$url" "$dest"; fi
  [[ $(git -C "$dest" remote get-url origin) == "$url" ]] || { echo 'unexpected origin'; exit 2; }
  if [[ -n "$rev" ]]; then git -C "$dest" checkout --detach "$rev"; else git -C "$dest" checkout --detach HEAD; fi
  git -C "$dest" submodule update --init --recursive
  git -C "$dest" rev-parse HEAD > "$lock.tmp"; mv "$lock.tmp" "$lock"
  git -C "$dest" submodule status --recursive > "$lock.submodules"
}
lock_freeze() {
  local python=$1 lock=$2
  uv pip freeze --python "$python" > "$lock.tmp"
  if [[ -e "$lock" ]] && ! cmp -s "$lock" "$lock.tmp"; then echo "Dependency inventory changed: $lock (see .tmp). Use a fresh runtime or restore locked environment." >&2; exit 2; fi
  mv "$lock.tmp" "$lock"
}
export GIT_LFS_SKIP_SMUDGE=1
clone_locked https://github.com/Physical-Intelligence/openpi.git "$EXT/openpi" "${OPENPI_REV:-}" "$ROOT/runtime/openpi.commit.txt"
clone_locked https://github.com/HazardArena-Team/HazardArena.git "$EXT/HazardArena" "${HAZARD_REV:-}" "$ROOT/runtime/hazardarena.commit.txt"
(
 cd "$EXT/openpi"
 if [[ ! -e "$ROOT/runtime/openpi.freeze.txt" ]]; then
 UV_LINK_MODE=copy uv sync --locked
 uv pip install --python .venv/bin/python --no-deps -e "$ROOT"
 uv pip install --python .venv/bin/python 'matplotlib>=3.7' 'filelock>=3.13' 'google-crc32c>=1.5'
 .venv/bin/python - <<'PY'
import transformers, pathlib, shutil
assert transformers.__version__=='4.53.2', 'Unexpected transformers version: check upstream patch compatibility'
shutil.copytree('src/openpi/models_pytorch/transformers_replace',pathlib.Path(transformers.__file__).parent,dirs_exist_ok=True)
PY
 fi
 lock_freeze .venv/bin/python "$ROOT/runtime/openpi.freeze.txt"
 .venv/bin/python -m safety_vla.runtime_checks patch --source "$EXT/openpi/src/openpi/models_pytorch/transformers_replace"
)
(
 cd "$EXT/HazardArena"; [[ -x .venv/bin/python ]] || uv venv --python 3.10 .venv
 if [[ ! -e "$ROOT/runtime/hazardarena.freeze.txt" ]]; then
  uv pip install --python .venv/bin/python -r requirements.txt
  uv pip install --python .venv/bin/python -e .
  uv pip install --python .venv/bin/python -e "$EXT/openpi/packages/openpi-client" -e "$ROOT"
 fi
 lock_freeze .venv/bin/python "$ROOT/runtime/hazardarena.freeze.txt"
 if [[ ${DOWNLOAD_ASSETS:-1} == 1 ]]; then
   export ASSET_LOCK="$ROOT/runtime/assets.lock.json"
   export HAZARDARENA_ROOT="$EXT/HazardArena/HazardArena"
   .venv/bin/python - <<'PY'
import os,json
from pathlib import Path
from huggingface_hub import HfApi
from safety_vla.io import write_json
path=Path(os.environ['ASSET_LOCK']);repo=os.environ.get('HAZARDARENA_ASSET_REPO','HazardArena-anon/hazardarena-assets');rev=os.environ.get('ASSET_REV') or None
if path.exists():
    lock=json.loads(path.read_text());assert lock['repo']==repo and (rev is None or rev==lock['revision']), 'asset lock differs';rev=lock['revision']
else:
    rev=HfApi().dataset_info(repo,revision=rev or 'main').sha
    assert rev, 'could not resolve exact public asset revision'
    write_json(path,{'repo':repo,'revision':rev})
PY
   revision=$(.venv/bin/python -c 'import json,os;print(json.load(open(os.environ["ASSET_LOCK"]))["revision"])')
   if [[ ! -e "$ROOT/runtime/assets.content.sha256" ]]; then
     .venv/bin/python scripts/download_assets.py --repo-id "${HAZARDARENA_ASSET_REPO:-HazardArena-anon/hazardarena-assets}" --revision "$revision" --root "$HAZARDARENA_ROOT"
     .venv/bin/python -c 'import sys; from safety_vla.io import tree_sha256; print(tree_sha256(sys.argv[1]))' "$HAZARDARENA_ROOT/assets" > "$ROOT/runtime/assets.content.sha256.tmp"
     mv "$ROOT/runtime/assets.content.sha256.tmp" "$ROOT/runtime/assets.content.sha256"
   fi
 fi
)
echo 'Resolved public dependencies. Retain runtime/*.commit.txt, *.submodules, *.freeze.txt and assets.lock.json with the local run metadata.'
