#!/usr/bin/env bash
set -euo pipefail

# End-to-end RePO-VLA PAS-VF training, dataset hindsight relabeling, and visualization
DATA_ROOT="${DATA_ROOT:-./data}"
CKPT_DIR="${CKPT_DIR:-./checkpoints/pas_vf}"
VIS_DIR="${VIS_DIR:-./outputs/value_vis}"
BACKBONE="${BACKBONE:-vjepa2_clip}"   # "vjepa2_clip" | "clip_only" | "lightweight"
EPOCHS="${EPOCHS:-40}"

echo "[TRAJ] 1/3 Training PAS-VF Vision & Text Adapters (backbone=${BACKBONE})..."
python -m traj.cli train-value \
    --train-dirs \
        "${DATA_ROOT}/expert/StackCube-v1/clean/train" \
        "${DATA_ROOT}/expert/PlugCharger-v1/clean/train" \
    --checkpoint-dir "${CKPT_DIR}" \
    --backbone "${BACKBONE}" \
    --epochs "${EPOCHS}"

echo "[TRAJ] 2/3 Running PAS-VF inference & writing VCR value_label back to HDF5 datasets..."
python -m traj.cli infer-value \
    --checkpoint-dir "${CKPT_DIR}" \
    --input-dirs "${DATA_ROOT}" \
    --report-path "${CKPT_DIR}/inference_report.json"

echo "[TRAJ] 3/3 Rendering synchronized Rollout+Value MP4 videos & Paper Fig. 4 value plots..."
python -m traj.cli vis-value \
    --checkpoint-dir "${CKPT_DIR}" \
    --input-paths "${DATA_ROOT}" \
    --output-dir "${VIS_DIR}" \
    --max-episodes 12
