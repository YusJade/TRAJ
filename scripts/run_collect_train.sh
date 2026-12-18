#!/usr/bin/env bash
set -euo pipefail

# Collect training trajectories (seeds strictly in [3000, 4000]) for StackCube-v1 and PlugCharger-v1
EPISODES_CLEAN="${EPISODES_CLEAN:-50}"
EPISODES_PERTURBED="${EPISODES_PERTURBED:-50}"
EPISODES_ROLLOUT="${EPISODES_ROLLOUT:-50}"
OUTPUT_ROOT="${OUTPUT_ROOT:-./data}"
POLICY_BACKEND="${POLICY_BACKEND:-websocket}"
WS_HOST="${WS_HOST:-127.0.0.1}"
WS_PORT="${WS_PORT:-8000}"

for TASK in StackCube-v1 PlugCharger-v1; do
    echo "============================================================"
    echo "[TRAJ] 1/3 Collecting clean expert demos for ${TASK} (train [3000, 4000])"
    echo "============================================================"
    python -m traj.cli collect-expert \
        --task "${TASK}" \
        --split train \
        --mode clean \
        --episodes "${EPISODES_CLEAN}" \
        --seed-start 3000 \
        --output-root "${OUTPUT_ROOT}"

    echo "============================================================"
    echo "[TRAJ] 2/3 Collecting E1-E4 perturbed expert demos for ${TASK} (train [3000, 4000])"
    echo "============================================================"
    python -m traj.cli collect-expert \
        --task "${TASK}" \
        --split train \
        --mode perturbed \
        --error-types "premature_close:0.25,grasp_slip:0.25,grasp_position_offset:0.25,grasp_orientation_mismatch:0.25" \
        --episodes "${EPISODES_PERTURBED}" \
        --seed-start 3000 \
        --output-root "${OUTPUT_ROOT}"

    echo "============================================================"
    echo "[TRAJ] 3/3 Collecting Pi0 rollout + timeout recovery trajectories for ${TASK}"
    echo "============================================================"
    python -m traj.cli collect-rollout \
        --task "${TASK}" \
        --split train \
        --episodes "${EPISODES_ROLLOUT}" \
        --seed-start 3000 \
        --policy-backend "${POLICY_BACKEND}" \
        --ws-host "${WS_HOST}" \
        --ws-port "${WS_PORT}" \
        --output-root "${OUTPUT_ROOT}"
done
