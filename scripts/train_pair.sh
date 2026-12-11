#!/usr/bin/env bash
# Run two matched methods sequentially in the OpenPI environment.
set -euo pipefail
cd "$(dirname "$0")/.."
: "${CKPT:?converted pi05_libero checkpoint}" "${TRAIN_MANIFEST:?accepted train manifest}" "${REFERENCE_MANIFEST:?benign reference manifest}" "${VAL_SCENES:?validation scenes}" "${TEST_SCENES:?test scenes}" "${RUN_ROOT:?fresh run directory}"
CONFIG=${CONFIG:-configs/training.json}
TASKS=${TASKS:-configs/tasks.json}
mkdir -p "$RUN_ROOT"
python -m safety_vla.train --config "$CONFIG" reference --checkpoint "$CKPT" --data "$REFERENCE_MANIFEST" --output "$RUN_ROOT/projectors.pt" --gram-device "${GRAM_DEVICE:-cpu}" --device "${DEVICE:-cuda}"
common=(--checkpoint "$CKPT" --data "$TRAIN_MANIFEST" --reference-data "$REFERENCE_MANIFEST" --validation-scenes "$VAL_SCENES" --test-scenes "$TEST_SCENES" --tasks "$TASKS" --microbatch "${MICROBATCH:-1}" --cache-dir "$RUN_ROOT/cache" --device "${DEVICE:-cuda}")
if [[ ${WEIGHTS_ONLY:-0} == 1 ]]; then common+=(--weights-only); fi
python -m safety_vla.train --config "$CONFIG" train --method sft "${common[@]}" --output "$RUN_ROOT/sft"
python -m safety_vla.train --config "$CONFIG" train --method ours "${common[@]}" --projectors "$RUN_ROOT/projectors.pt" --output "$RUN_ROOT/ours"
