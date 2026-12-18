#!/usr/bin/env bash
set -euo pipefail

# GPU Server one-click environment bootstrap for TRAJ (ManiSkill3 + mplib + Pi0 client)
ENV_NAME="${ENV_NAME:-traj}"
PYTHON_VERSION="${PYTHON_VERSION:-3.11}"

echo "[TRAJ] Setting up Python ${PYTHON_VERSION} environment (${ENV_NAME})..."

if command -v uv >/dev/null 2>&1; then
    uv venv --python "${PYTHON_VERSION}" .venv
    source .venv/bin/activate
    uv pip install -e ".[sim,pi0,lerobot,value,dev]"
elif command -v conda >/dev/null 2>&1; then
    conda create -y -n "${ENV_NAME}" "python=${PYTHON_VERSION}"
    eval "$(conda shell.bash hook)"
    conda activate "${ENV_NAME}"
    pip install -e ".[sim,pi0,lerobot,value,dev]"
else
    python3 -m venv .venv
    source .venv/bin/activate
    pip install --upgrade pip
    pip install -e ".[sim,pi0,lerobot,value,dev]"
fi

echo "[TRAJ] Environment installation complete. Run 'pytest' to verify."
