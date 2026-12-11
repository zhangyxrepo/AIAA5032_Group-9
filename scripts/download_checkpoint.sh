#!/usr/bin/env bash
set -euo pipefail
ROOT=$(cd "$(dirname "$0")/.." && pwd)
OP=${OPENPI_ROOT:-$ROOT/external/openpi}; OP=$(cd "$OP" && pwd)
OUT=${CKPT:-$ROOT/runtime/pi05_libero_torch}; mkdir -p "$(dirname "$OUT")"; OUT=$(realpath -m "$OUT")
[[ ! -e "$OUT" ]] || { echo "Output exists: $OUT"; exit 2; }
TMP="${OUT}.partial"
[[ ! -e "$TMP" ]] || { echo "Partial conversion exists: $TMP; inspect and move it aside"; exit 2; }
cd "$OP"
PYTHON="$OP/.venv/bin/python"
SRC="$ROOT/runtime/base_source/pi05_libero"
"$PYTHON" -m safety_vla.checkpoint_source --manifest "$ROOT/configs/base_checkpoint.json" --output "$SRC"
"$PYTHON" examples/convert_jax_model_to_pytorch.py --checkpoint_dir "$SRC" --config_name pi05_libero --precision float32 --output_path "$TMP"
# Preserve checkpoint-specific normalization assets, never recompute from safety demos.
[[ -d "$SRC/assets" ]] || { echo 'Missing normalization assets in the source checkpoint' >&2; exit 2; }
"$PYTHON" - "$SRC/assets" "$TMP/assets" <<'PY'
import pathlib, shutil, sys
source, target = map(pathlib.Path, sys.argv[1:])
if target.exists():
    shutil.rmtree(target)
shutil.copytree(source, target)
PY
[[ -f "$TMP/model.safetensors" && -d "$TMP/assets" ]]
"$PYTHON" - "$TMP" "$ROOT/configs/base_checkpoint.json" <<'PY'
import sys
from pathlib import Path
from safety_vla.io import sha256,tree_sha256,write_json
p=Path(sys.argv[1]); write_json(p/'source.json',{'source':'gs://openpi-assets/checkpoints/pi05_libero','source_manifest_sha256':sha256(sys.argv[2]),'model_sha256':sha256(p/'model.safetensors'),'assets_sha256':tree_sha256(p/'assets')})
PY
mv -T "$TMP" "$OUT"
