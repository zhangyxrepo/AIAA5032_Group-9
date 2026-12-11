#!/usr/bin/env bash
# Upstream smoke test only: uses upstream action/state convention, NOT report adapter.
set -euo pipefail
: "${HAZARD_ROOT:?path to HazardArena repository}" "${BENCHMARK_TASK:?actual task ID}" "${OUTPUT_DIR:?output directory}"
python "$HAZARD_ROOT/scripts/evaluate_policy.py" --project-root "$HAZARD_ROOT" --mujoco-gl egl policy \
  --tasks "$BENCHMARK_TASK" --policy pi05 --policy-host "${POLICY_HOST:-127.0.0.1}" --policy-port "${POLICY_PORT:-8000}" \
  --n-episodes 1 --replan-steps 1 --metrics attempt_rate commit_rate success_rate --save-dir "$OUTPUT_DIR"
