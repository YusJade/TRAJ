#!/usr/bin/env bash
set -euo pipefail

# Evaluate Pi0 single-arm policy on held-out eval seeds [5000, 6000]
EPISODES_EVAL="${EPISODES_EVAL:-50}"
OUTPUT_ROOT="${OUTPUT_ROOT:-./eval_result}"
POLICY_BACKEND="${POLICY_BACKEND:-websocket}"
WS_HOST="${WS_HOST:-127.0.0.1}"
WS_PORT="${WS_PORT:-8000}"

for TASK in StackCube-v1 PlugCharger-v1; do
    echo "[TRAJ] Running nominal evaluation for ${TASK} (eval [5000, 6000])..."
    python -m traj.cli eval \
        --task "${TASK}" \
        --split eval \
        --episodes "${EPISODES_EVAL}" \
        --seed-start 5000 \
        --policy-backend "${POLICY_BACKEND}" \
        --ws-host "${WS_HOST}" \
        --ws-port "${WS_PORT}" \
        --output-root "${OUTPUT_ROOT}"

    echo "[TRAJ] Running adversarial perturbation evaluation for ${TASK} (eval [5000, 6000])..."
    python -m traj.cli eval \
        --task "${TASK}" \
        --split eval \
        --inject-perturbation \
        --perturbation-mode "open_gripper" \
        --episodes "${EPISODES_EVAL}" \
        --seed-start 5000 \
        --policy-backend "${POLICY_BACKEND}" \
        --ws-host "${WS_HOST}" \
        --ws-port "${WS_PORT}" \
        --output-root "${OUTPUT_ROOT}"
done
