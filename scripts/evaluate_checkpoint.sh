#!/usr/bin/env bash
# Run in the simulator environment, after starting safety_vla.serve separately.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${SCENES:?actual scene manifest}" "${BACKEND:?module:function}" "${CALIBRATION:?measured calibration JSON}" "${OUTPUT:?run directory}" "${METHOD:?vanilla, sft, or ours}" "${STEP:?optimizer step}" "${SPLIT:?validation or test}"
opts=()
if [[ ${RESUME:-0} == 1 ]]; then opts+=(--resume); fi
python -m safety_vla.pipeline --config "${CONFIG:-configs/training.json}" --tasks "${TASKS:-configs/tasks.json}" evaluate \
  --split "$SPLIT" --method "$METHOD" --step "$STEP" --scenes "$SCENES" --backend "$BACKEND" \
  --calibration "$CALIBRATION" --output "$OUTPUT" --host "${POLICY_HOST:-127.0.0.1}" --port "${POLICY_PORT:-8000}" "${opts[@]}"
