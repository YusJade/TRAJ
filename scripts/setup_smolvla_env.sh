#!/usr/bin/env bash
set -euo pipefail

# One-click SmolVLA + ManiSkill3 environment bootstrap for TRAJ.
# Installs TRAJ ([sim,lerobot,dev]), pins mplib==0.2.1, installs lerobot[smolvla]==0.4.0 + peft,
# optionally prefetches SmolVLA base + SmolVLM2 weights, writes .env.smolvla, and verifies imports + Vulkan GPU.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAJ_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

VENV_DIR="${VENV_DIR:-${TRAJ_ROOT}/.venv-smolvla}"
PYTHON_BIN="${PYTHON_BIN:-}"
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
CUDA_FLAVOR="${CUDA_FLAVOR:-auto}"
CN_MIRROR="${CN_MIRROR:-0}"
SKIP_MODELS="${SKIP_MODELS:-0}"
SKIP_VULKAN_CHECK="${SKIP_VULKAN_CHECK:-0}"
MODELS_DIR="${MODELS_DIR:-${TRAJ_ROOT}/models/smolvla}"
LEROBOT_VERSION="${LEROBOT_VERSION:-0.4.0}"
MPLIB_VERSION="${MPLIB_VERSION:-0.2.1}"
PIP_INDEX_URL="${PIP_INDEX_URL:-}"
DRY_RUN=0

usage() {
    cat <<'EOF'
Usage: bash scripts/setup_smolvla_env.sh [OPTIONS]

Quickly bootstrap a SmolVLA-ready environment for TRAJ on ManiSkill3.

Options:
  --venv-dir <PATH>        Target virtualenv directory (default: <TRAJ>/.venv-smolvla)
  --python <PATH>          Reuse an existing Python interpreter (skips venv creation)
  --python-version <VER>   Python version for new venv (default: 3.12)
  --cuda <auto|cu124|cu121|cpu>
                           PyTorch wheel index when torch is missing (default: auto)
  --cn-mirror              Use Aliyun PyPI mirror + hf-mirror.com + ModelScope fallback
  --models-dir <PATH>      Directory for prefetched SmolVLA/SmolVLM2 weights (default: <TRAJ>/models/smolvla)
  --skip-models            Skip prefetching lerobot/smolvla_base & SmolVLM2 weights
  --skip-vulkan-check      Skip SAPIEN Vulkan GPU check
  --dry-run                Print resolved configuration and commands without installing
  -h, --help               Show this help message

Environment variables:
  VENV_DIR, PYTHON_BIN, PYTHON_VERSION, CUDA_FLAVOR, CN_MIRROR=1,
  PIP_INDEX_URL, HF_ENDPOINT, MODELS_DIR, LEROBOT_VERSION, MPLIB_VERSION
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --venv-dir)          VENV_DIR="$2"; shift 2 ;;
        --python)            PYTHON_BIN="$2"; shift 2 ;;
        --python-version)    PYTHON_VERSION="$2"; shift 2 ;;
        --cuda)              CUDA_FLAVOR="$2"; shift 2 ;;
        --cn-mirror)         CN_MIRROR=1; shift ;;
        --models-dir)        MODELS_DIR="$2"; shift 2 ;;
        --skip-models)       SKIP_MODELS=1; shift ;;
        --skip-vulkan-check) SKIP_VULKAN_CHECK=1; shift ;;
        --dry-run)           DRY_RUN=1; shift ;;
        -h|--help)           usage; exit 0 ;;
        *)
            echo "[TRAJ][SmolVLA][ERROR] Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

if [[ "${CN_MIRROR}" == "1" ]]; then
    PIP_INDEX_URL="${PIP_INDEX_URL:-https://mirrors.aliyun.com/pypi/simple/}"
    export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
fi

PIP_INDEX_ARGS=()
if [[ -n "${PIP_INDEX_URL}" ]]; then
    PIP_INDEX_ARGS=(--index-url "${PIP_INDEX_URL}")
fi

echo "============================================================"
echo "[TRAJ][SmolVLA] Setup Plan"
echo "  TRAJ_ROOT      : ${TRAJ_ROOT}"
echo "  PYTHON_BIN     : ${PYTHON_BIN:-<create venv at ${VENV_DIR}>}"
echo "  PYTHON_VERSION : ${PYTHON_VERSION}"
echo "  CUDA_FLAVOR    : ${CUDA_FLAVOR}"
echo "  CN_MIRROR      : ${CN_MIRROR} (PIP_INDEX_URL=${PIP_INDEX_URL:-default}, HF_ENDPOINT=${HF_ENDPOINT:-default})"
echo "  LEROBOT_VER    : lerobot[smolvla]==${LEROBOT_VERSION}"
echo "  MPLIB_VER      : mplib==${MPLIB_VERSION}"
echo "  PREFETCH_MODELS: $((1 - SKIP_MODELS)) (MODELS_DIR=${MODELS_DIR})"
echo "============================================================"

if [[ "${DRY_RUN}" == "1" ]]; then
    echo "[TRAJ][SmolVLA] --dry-run enabled; exiting before making changes."
    exit 0
fi

# 1. Prepare Python environment
USE_UV=0
if command -v uv >/dev/null 2>&1; then
    USE_UV=1
fi

if [[ -n "${PYTHON_BIN}" ]]; then
    if [[ ! -x "${PYTHON_BIN}" ]]; then
        echo "[TRAJ][SmolVLA][ERROR] --python '${PYTHON_BIN}' is not executable." >&2
        exit 1
    fi
    PY="${PYTHON_BIN}"
    echo "[TRAJ][SmolVLA] Reusing existing Python: ${PY}"
else
    if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
        echo "[TRAJ][SmolVLA] Creating virtualenv at ${VENV_DIR}..."
        if [[ "${USE_UV}" == "1" ]]; then
            uv venv --python "${PYTHON_VERSION}" "${VENV_DIR}"
        else
            python3 -m venv "${VENV_DIR}"
        fi
    else
        echo "[TRAJ][SmolVLA] Reusing existing virtualenv at ${VENV_DIR}"
    fi
    PY="${VENV_DIR}/bin/python"
fi

pip_install() {
    if [[ "${USE_UV}" == "1" ]]; then
        uv pip install --python "${PY}" "$@"
    else
        "${PY}" -m pip install "$@"
    fi
}

# 2. Ensure PyTorch is installed (preserve preinstalled CUDA PyTorch when present)
if ! "${PY}" -c "import torch" >/dev/null 2>&1; then
    if [[ "${CUDA_FLAVOR}" == "auto" ]]; then
        if command -v nvidia-smi >/dev/null 2>&1; then
            CUDA_FLAVOR="cu124"
        else
            CUDA_FLAVOR="cpu"
        fi
    fi
    echo "[TRAJ][SmolVLA] Installing PyTorch (${CUDA_FLAVOR})..."
    if [[ "${CUDA_FLAVOR}" == "cpu" ]]; then
        pip_install --index-url https://download.pytorch.org/whl/cpu torch torchvision
    else
        pip_install --index-url "https://download.pytorch.org/whl/${CUDA_FLAVOR}" torch torchvision
    fi
else
    "${PY}" -c "import torch; print(f'[TRAJ][SmolVLA] Using existing torch {torch.__version__} (cuda={torch.version.cuda}, avail={torch.cuda.is_available()})')"
fi

# 3. Install TRAJ + ManiSkill/LeRobot/SmolVLA dependencies
echo "[TRAJ][SmolVLA] Installing TRAJ editable extras [sim,lerobot,dev]..."
cd "${TRAJ_ROOT}"
pip_install "${PIP_INDEX_ARGS[@]}" -e ".[sim,lerobot,dev]"

echo "[TRAJ][SmolVLA] Pinning mplib==${MPLIB_VERSION} (avoids ArticulatedModel segfault on Ubuntu 22.04)..."
pip_install "${PIP_INDEX_ARGS[@]}" "mplib==${MPLIB_VERSION}"

echo "[TRAJ][SmolVLA] Installing lerobot[smolvla]==${LEROBOT_VERSION} and peft..."
pip_install "${PIP_INDEX_ARGS[@]}" "lerobot[smolvla]==${LEROBOT_VERSION}" "peft>=0.13,<1.0"

# 4. Optionally prefetch SmolVLA base + SmolVLM2 backbone weights
SMOLVLA_BASE_DIR="${MODELS_DIR}/smolvla_base"
SMOLVLM2_MODEL_DIR="${MODELS_DIR}/SmolVLM2-500M-Video-Instruct"

if [[ "${SKIP_MODELS}" == "0" ]]; then
    mkdir -p "${SMOLVLA_BASE_DIR}" "${SMOLVLM2_MODEL_DIR}"
    echo "[TRAJ][SmolVLA] Prefetching SmolVLA base & SmolVLM2 weights into ${MODELS_DIR}..."
    if ! "${PY}" - "${SMOLVLA_BASE_DIR}" "${SMOLVLM2_MODEL_DIR}" <<'PY'
import sys
from huggingface_hub import snapshot_download

base_dir, vlm_dir = sys.argv[1], sys.argv[2]
for repo, dest in (
    ("lerobot/smolvla_base", base_dir),
    ("HuggingFaceTB/SmolVLM2-500M-Video-Instruct", vlm_dir),
):
    print(f"[TRAJ][SmolVLA] Downloading {repo} -> {dest}", flush=True)
    snapshot_download(repo_id=repo, local_dir=dest)
PY
    then
        if [[ "${CN_MIRROR}" == "1" ]]; then
            echo "[TRAJ][SmolVLA] HF download failed; falling back to ModelScope..."
            MS1="https://www.modelscope.cn/models/lerobot/smolvla_base/resolve/master"
            MS2="https://www.modelscope.cn/models/HuggingFaceTB/SmolVLM2-500M-Video-Instruct/resolve/master"
            for f in config.json model.safetensors policy_preprocessor.json \
                policy_preprocessor_step_5_normalizer_processor.safetensors \
                policy_postprocessor.json policy_postprocessor_step_0_unnormalizer_processor.safetensors; do
                curl -fsSL --retry 3 --retry-delay 3 -o "${SMOLVLA_BASE_DIR}/${f}" "${MS1}/${f}"
            done
            for f in added_tokens.json chat_template.json config.json generation_config.json \
                merges.txt model.safetensors preprocessor_config.json processor_config.json \
                special_tokens_map.json tokenizer.json tokenizer_config.json vocab.json; do
                curl -fsSL --retry 3 --retry-delay 3 -o "${SMOLVLM2_MODEL_DIR}/${f}" "${MS2}/${f}"
            done
        else
            echo "[TRAJ][SmolVLA][WARN] Model prefetch failed. Re-run with --cn-mirror or --skip-models." >&2
            exit 1
        fi
    fi
fi

# 5. Write .env.smolvla helper file
ENV_FILE="${TRAJ_ROOT}/.env.smolvla"
{
    echo "# Generated by scripts/setup_smolvla_env.sh on $(date -Is)"
    echo "export TRAJ_ROOT=\"${TRAJ_ROOT}\""
    echo "export PYTHON_BIN=\"${PY}\""
    if [[ -n "${HF_ENDPOINT:-}" ]]; then
        echo "export HF_ENDPOINT=\"${HF_ENDPOINT}\""
    fi
    if [[ -d "${SMOLVLA_BASE_DIR}" && -f "${SMOLVLA_BASE_DIR}/config.json" ]]; then
        echo "export SMOLVLA_BASE_DIR=\"${SMOLVLA_BASE_DIR}\""
    fi
    if [[ -d "${SMOLVLM2_MODEL_DIR}" && -f "${SMOLVLM2_MODEL_DIR}/config.json" ]]; then
        echo "export SMOLVLM2_MODEL_DIR=\"${SMOLVLM2_MODEL_DIR}\""
    fi
    if [[ -z "${PYTHON_BIN}" && -f "${VENV_DIR}/bin/activate" ]]; then
        echo "source \"${VENV_DIR}/bin/activate\""
    fi
} > "${ENV_FILE}"
echo "[TRAJ][SmolVLA] Wrote environment helper -> ${ENV_FILE}"

# 6. Self-check imports, versions, and Vulkan GPU availability
echo "[TRAJ][SmolVLA] Running verification checks..."
"${PY}" - "${SKIP_VULKAN_CHECK}" <<'PY'
import sys
import torch
import torchvision
import transformers
import lerobot
import peft
import mplib
import traj
from traj.policy.smolvla_local import SmolVLALocalPolicy, _import_smolvla_classes

skip_vk = sys.argv[1] == "1"
cfg_cls, pol_cls = _import_smolvla_classes()
print(f"  torch        : {torch.__version__} (cuda={torch.version.cuda}, available={torch.cuda.is_available()})")
if torch.cuda.is_available():
    print(f"  gpu          : {torch.cuda.get_device_name(0)}")
print(f"  torchvision  : {torchvision.__version__}")
print(f"  transformers : {transformers.__version__}")
print(f"  lerobot      : {getattr(lerobot, '__version__', 'unknown')} ({cfg_cls.__name__}, {pol_cls.__name__})")
print(f"  peft         : {peft.__version__}")
print(f"  mplib        : {getattr(mplib, '__version__', 'unknown')}")
print(f"  traj         : {traj.__file__} ({SmolVLALocalPolicy.__name__})")

if not skip_vk:
    try:
        import sapien.render
        summary = sapien.render.get_device_summary()
        print("  sapien.render:")
        for line in str(summary).splitlines():
            print(f"    {line}")
    except Exception as exc:
        print(f"  [WARN] sapien.render Vulkan check failed: {exc}")
        print("         If on a cloud GPU container with ErrorIncompatibleDriver, install NVIDIA GL/Vulkan user libs matching nvidia-smi.")
PY

echo "============================================================"
echo "[TRAJ][SmolVLA] Setup complete!"
echo "  Activate with: source ${ENV_FILE}"
echo "  Quick test   : ${PY} -m traj.cli eval --task StackCube-v1 --policy-backend scripted --sim-backend mock --episodes 1 --no-video"
echo "============================================================"
