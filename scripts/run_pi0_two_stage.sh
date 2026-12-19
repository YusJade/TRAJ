#!/usr/bin/env bash
set -euo pipefail

# RePO-VLA Two-Stage Pi0 Fine-Tuning Pipeline (Stage I: RAI -> Stage II: VCR)
# Run using OpenPi's Python environment (which has JAX/Flax + openpi + traj installed or in PYTHONPATH).

OPENPI_ROOT="${OPENPI_ROOT:-/root/rl/openpi}"
OPENPI_PYTHON="${OPENPI_PYTHON:-${OPENPI_ROOT}/.venv/bin/python}"
TRAJ_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DATA_DIR="${DATA_DIR:-${TRAJ_ROOT}/data}"
CONFIG_PATH="${CONFIG_PATH:-${TRAJ_ROOT}/configs/pi0_two_stage.yaml}"
FINETUNE_MODE="${FINETUNE_MODE:-lora}"      # "lora" (1x 24GB-48GB GPU) | "full" (multi-GPU 80GB FSDP)
BASE_PARAMS="${BASE_PARAMS:-/root/rl/openpi_assets/pi0_base/params}"
STAGE1_STEPS="${STAGE1_STEPS:-15000}"
STAGE2_STEPS="${STAGE2_STEPS:-15000}"
BATCH_SIZE="${BATCH_SIZE:-16}"
RAI_LAMBDA="${RAI_LAMBDA:-1.0}"

if [[ ! -x "${OPENPI_PYTHON}" ]]; then
    OPENPI_PYTHON="python3"
fi

export PYTHONPATH="${TRAJ_ROOT}:${OPENPI_ROOT}/src:${OPENPI_ROOT}/packages/openpi-client/src:${PYTHONPATH:-}"
export XLA_PYTHON_CLIENT_MEM_FRACTION="${XLA_PYTHON_CLIENT_MEM_FRACTION:-0.9}"

echo "============================================================"
echo "[TRAJ-Pi0] 1/4 Inspecting Stage I (RAI) & Stage II (VCR) Datasets"
echo "============================================================"
"${OPENPI_PYTHON}" -m traj.cli pi0-inspect \
    --data-dirs "${DATA_DIR}" \
    --config "${CONFIG_PATH}" \
    --rai-lambda "${RAI_LAMBDA}"

echo "============================================================"
echo "[TRAJ-Pi0] 2/4 Computing 32D (7, -1) Delta Norm Stats"
echo "============================================================"
"${OPENPI_PYTHON}" -m traj.cli pi0-stats \
    --data-dirs "${DATA_DIR}" \
    --config "${CONFIG_PATH}" \
    --mode "${FINETUNE_MODE}"

echo "============================================================"
echo "[TRAJ-Pi0] 3/4 Stage I: Recovery-Aware Initialization (RAI, TSER)"
echo "============================================================"
"${OPENPI_PYTHON}" -m traj.cli pi0-train \
    --stage rai \
    --mode "${FINETUNE_MODE}" \
    --data-dirs "${DATA_DIR}" \
    --config "${CONFIG_PATH}" \
    --openpi-root "${OPENPI_ROOT}" \
    --init-params "${BASE_PARAMS}" \
    --rai-lambda "${RAI_LAMBDA}" \
    --batch-size "${BATCH_SIZE}" \
    --steps "${STAGE1_STEPS}" \
    --overwrite

echo "============================================================"
echo "[TRAJ-Pi0] 4/4 Stage II: Value-Conditioned Refinement (VCR)"
echo "============================================================"
"${OPENPI_PYTHON}" -m traj.cli pi0-train \
    --stage vcr \
    --mode "${FINETUNE_MODE}" \
    --data-dirs "${DATA_DIR}" \
    --config "${CONFIG_PATH}" \
    --openpi-root "${OPENPI_ROOT}" \
    --batch-size "${BATCH_SIZE}" \
    --steps "${STAGE2_STEPS}" \
    --overwrite

echo "[TRAJ-Pi0] Two-stage fine-tuning complete!"
echo "To serve the trained Stage II VCR policy (fixed value anchor v=1.0):"
echo "  ${OPENPI_PYTHON} -m traj.cli pi0-serve --checkpoint-dir ./checkpoints/pi0_two_stage/pi0_traj_vcr_${FINETUNE_MODE}/stage2_vcr/${STAGE2_STEPS} --stage vcr --mode ${FINETUNE_MODE} --port 8000"
