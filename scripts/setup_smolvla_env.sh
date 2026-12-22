#!/usr/bin/env bash
set -euo pipefail

# One-click SmolVLA + ManiSkill3 environment bootstrap for TRAJ.
# Installs TRAJ ([sim,lerobot,dev]), pins mplib==0.2.1, installs lerobot[smolvla]==0.4.0 + peft,
# optionally prefetches SmolVLA base + SmolVLM2 weights, writes .env.smolvla, and verifies imports + Vulkan GPU.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAJ_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

ENV_MANAGER="${ENV_MANAGER:-auto}"   # auto | uv | conda | venv
ENV_NAME="${ENV_NAME:-traj-smolvla}" # conda env name when using conda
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
  --env-manager <auto|uv|conda|venv>
                           Environment manager to use (default: auto -> uv > conda > venv)
  --env-name <NAME>        Conda environment name when using conda (default: traj-smolvla)
  --venv-dir <PATH>        Target virtualenv directory for uv/venv (default: <TRAJ>/.venv-smolvla)
  --python <PATH>          Reuse an existing Python interpreter (skips env creation)
  --python-version <VER>   Python version for new env (default: 3.12)
  --cuda <auto|cu124|cu121|cpu>
                           PyTorch wheel index when torch is missing (default: auto)
  --cn-mirror              Use Aliyun PyPI mirror + hf-mirror.com + ModelScope fallback
  --models-dir <PATH>      Directory for prefetched SmolVLA/SmolVLM2 weights (default: <TRAJ>/models/smolvla)
  --skip-models            Skip prefetching lerobot/smolvla_base & SmolVLM2 weights
  --skip-vulkan-check      Skip SAPIEN Vulkan GPU check
  --dry-run                Print resolved environment manager, mirrors, and plan without installing
  -h, --help               Show this help message

Environment variables:
  ENV_MANAGER, ENV_NAME, VENV_DIR, PYTHON_BIN, PYTHON_VERSION, CUDA_FLAVOR,
  CN_MIRROR=1, PIP_INDEX_URL, UV_INDEX_URL, UV_DEFAULT_INDEX, HF_ENDPOINT,
  MODELS_DIR, LEROBOT_VERSION, MPLIB_VERSION
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --env-manager)       ENV_MANAGER="$2"; shift 2 ;;
        --env-name)          ENV_NAME="$2"; shift 2 ;;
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

# ----------------------------------------------------------------------
# 1. Resolve environment manager (uv vs conda vs venv) & installer tool
# ----------------------------------------------------------------------
HAS_UV=0
UV_BIN=""
if command -v uv >/dev/null 2>&1; then
    HAS_UV=1
    UV_BIN="$(command -v uv)"
fi

HAS_CONDA=0
CONDA_BIN=""
if command -v conda >/dev/null 2>&1; then
    HAS_CONDA=1
    CONDA_BIN="$(command -v conda)"
fi

SELECTED_MANAGER=""
PACKAGE_TOOL=""

if [[ -n "${PYTHON_BIN}" ]]; then
    PY_PREFIX="$(cd "$(dirname "${PYTHON_BIN}")/.." 2>/dev/null && pwd || true)"
    if [[ -n "${PY_PREFIX}" && -d "${PY_PREFIX}/conda-meta" ]]; then
        SELECTED_MANAGER="conda (existing env: ${PY_PREFIX})"
    else
        SELECTED_MANAGER="existing-python (${PYTHON_BIN})"
    fi
    if [[ "${ENV_MANAGER}" == "uv" ]]; then
        if [[ "${HAS_UV}" != "1" ]]; then
            echo "[TRAJ][SmolVLA][ERROR] --env-manager uv requested, but 'uv' was not found on PATH." >&2
            exit 1
        fi
        PACKAGE_TOOL="uv"
    elif [[ "${ENV_MANAGER}" == "conda" || "${ENV_MANAGER}" == "venv" ]]; then
        PACKAGE_TOOL="pip"
    else
        if [[ "${HAS_UV}" == "1" ]]; then
            PACKAGE_TOOL="uv"
        else
            PACKAGE_TOOL="pip"
        fi
    fi
else
    case "${ENV_MANAGER}" in
        auto)
            if [[ "${HAS_UV}" == "1" ]]; then
                SELECTED_MANAGER="uv"
                PACKAGE_TOOL="uv"
            elif [[ "${HAS_CONDA}" == "1" ]]; then
                SELECTED_MANAGER="conda"
                PACKAGE_TOOL="pip"
            else
                SELECTED_MANAGER="venv"
                PACKAGE_TOOL="pip"
            fi
            ;;
        uv)
            if [[ "${HAS_UV}" != "1" ]]; then
                echo "[TRAJ][SmolVLA][ERROR] --env-manager uv requested, but 'uv' was not found on PATH." >&2
                exit 1
            fi
            SELECTED_MANAGER="uv"
            PACKAGE_TOOL="uv"
            ;;
        conda)
            if [[ "${HAS_CONDA}" != "1" ]]; then
                echo "[TRAJ][SmolVLA][ERROR] --env-manager conda requested, but 'conda' was not found on PATH." >&2
                exit 1
            fi
            SELECTED_MANAGER="conda"
            PACKAGE_TOOL="$( [[ "${HAS_UV}" == "1" ]] && echo "uv" || echo "pip" )"
            ;;
        venv)
            SELECTED_MANAGER="venv"
            PACKAGE_TOOL="pip"
            ;;
        *)
            echo "[TRAJ][SmolVLA][ERROR] Unsupported --env-manager '${ENV_MANAGER}'. Use auto|uv|conda|venv." >&2
            exit 2
            ;;
    esac
fi

# ----------------------------------------------------------------------
# 2. Resolve mirrors / index URLs explicitly
#    Precedence: env vars > config files (uv.toml / pyproject.toml / pip.conf) > --cn-mirror fallback > official default
#    Note: --cn-mirror NEVER overrides an index already configured in env vars or config files.
# ----------------------------------------------------------------------
detect_config_pypi_index() {
    python3 - "${TRAJ_ROOT}" <<'PY' 2>/dev/null || true
import os
import pathlib
import sys

try:
    import tomllib
except ImportError:
    tomllib = None

traj_root = pathlib.Path(sys.argv[1])

def _pick_uv_toml(path: pathlib.Path):
    if tomllib is None or not path.is_file():
        return None
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    pip_tbl = data.get("pip")
    if isinstance(pip_tbl, dict) and pip_tbl.get("index-url"):
        return str(pip_tbl["index-url"]), f"{path} ([pip].index-url)"
    for idx in data.get("index", []) or []:
        if isinstance(idx, dict) and idx.get("default") and idx.get("url"):
            return str(idx["url"]), f"{path} ([[index]] default=true)"
    if data.get("index-url"):
        return str(data["index-url"]), f"{path} (index-url)"
    return None

def _pick_pyproject(path: pathlib.Path):
    if tomllib is None or not path.is_file():
        return None
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    uv_tbl = (data.get("tool") or {}).get("uv") or {}
    pip_tbl = uv_tbl.get("pip") or {}
    if isinstance(pip_tbl, dict) and pip_tbl.get("index-url"):
        return str(pip_tbl["index-url"]), f"{path} ([tool.uv.pip].index-url)"
    for idx in uv_tbl.get("index", []) or []:
        if isinstance(idx, dict) and idx.get("default") and idx.get("url"):
            return str(idx["url"]), f"{path} ([[tool.uv.index]] default=true)"
    if uv_tbl.get("index-url"):
        return str(uv_tbl["index-url"]), f"{path} ([tool.uv].index-url)"
    return None

xdg_cfg = pathlib.Path(os.environ.get("XDG_CONFIG_HOME", pathlib.Path.home() / ".config"))
candidates = [
    _pick_uv_toml(traj_root / "uv.toml"),
    _pick_uv_toml(xdg_cfg / "uv" / "uv.toml"),
    _pick_pyproject(traj_root / "pyproject.toml"),
]
for hit in candidates:
    if hit:
        print(f"{hit[0]}|{hit[1]}")
        sys.exit(0)
PY
}

PYPI_MIRROR_SOURCE="official default"
EFFECTIVE_PYPI_INDEX="https://pypi.org/simple"
EXPLICIT_INDEX_FOR_INSTALL=""

# 2a. Environment variables (highest priority)
if [[ -n "${PIP_INDEX_URL}" ]]; then
    EFFECTIVE_PYPI_INDEX="${PIP_INDEX_URL}"
    EXPLICIT_INDEX_FOR_INSTALL="${PIP_INDEX_URL}"
    PYPI_MIRROR_SOURCE="PIP_INDEX_URL"
elif [[ "${PACKAGE_TOOL}" == "uv" && -n "${UV_INDEX_URL:-}" ]]; then
    EFFECTIVE_PYPI_INDEX="${UV_INDEX_URL}"
    EXPLICIT_INDEX_FOR_INSTALL="${UV_INDEX_URL}"
    PYPI_MIRROR_SOURCE="UV_INDEX_URL"
elif [[ "${PACKAGE_TOOL}" == "uv" && -n "${UV_DEFAULT_INDEX:-}" ]]; then
    EFFECTIVE_PYPI_INDEX="${UV_DEFAULT_INDEX}"
    EXPLICIT_INDEX_FOR_INSTALL="${UV_DEFAULT_INDEX}"
    PYPI_MIRROR_SOURCE="UV_DEFAULT_INDEX"
else
    # 2b. Config files: uv.toml -> ~/.config/uv/uv.toml -> pyproject.toml -> pip.conf
    CFG_HIT="$(detect_config_pypi_index)"
    if [[ -n "${CFG_HIT}" ]]; then
        EFFECTIVE_PYPI_INDEX="${CFG_HIT%%|*}"
        EXPLICIT_INDEX_FOR_INSTALL="${EFFECTIVE_PYPI_INDEX}"
        PYPI_MIRROR_SOURCE="${CFG_HIT#*|}"
    else
        PIP_CFG_INDEX="$(python3 -m pip config get global.index-url 2>/dev/null || true)"
        if [[ -n "${PIP_CFG_INDEX}" ]]; then
            EFFECTIVE_PYPI_INDEX="${PIP_CFG_INDEX}"
            EXPLICIT_INDEX_FOR_INSTALL="${PIP_CFG_INDEX}"
            PYPI_MIRROR_SOURCE="pip.conf (global.index-url)"
        fi
    fi
fi

# 2c. --cn-mirror only fills in PyPI mirror when no env/config index is set;
#     still enables hf-mirror.com (if HF_ENDPOINT unset) and ModelScope fallback.
if [[ "${CN_MIRROR}" == "1" ]]; then
    if [[ -z "${EXPLICIT_INDEX_FOR_INSTALL}" ]]; then
        EFFECTIVE_PYPI_INDEX="https://mirrors.aliyun.com/pypi/simple/"
        EXPLICIT_INDEX_FOR_INSTALL="${EFFECTIVE_PYPI_INDEX}"
        PYPI_MIRROR_SOURCE="--cn-mirror fallback"
    else
        PYPI_MIRROR_SOURCE="${PYPI_MIRROR_SOURCE} (preserved; not overridden by --cn-mirror)"
    fi
    export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
fi

PIP_INDEX_ARGS=()
if [[ -n "${EXPLICIT_INDEX_FOR_INSTALL}" ]]; then
    PIP_INDEX_ARGS=(--index-url "${EXPLICIT_INDEX_FOR_INSTALL}")
fi

CONDA_MIRROR_INFO="N/A (not using conda)"
if [[ "${SELECTED_MANAGER}" == conda* || "${HAS_CONDA}" == "1" && "${SELECTED_MANAGER}" == conda* ]]; then
    if [[ "${HAS_CONDA}" == "1" ]]; then
        CONDA_CHANNELS="$(conda config --show channels 2>/dev/null | awk '/^[[:space:]]*-/{gsub(/^[[:space:]]*-[[:space:]]*/, ""); print}' | paste -sd ', ' - || true)"
        CONDA_DEFAULT_CH="$(conda config --show default_channels 2>/dev/null | awk '/^[[:space:]]*-/{gsub(/^[[:space:]]*-[[:space:]]*/, ""); print}' | paste -sd ', ' - || true)"
        if [[ -n "${CONDA_DEFAULT_CH}" ]]; then
            CONDA_MIRROR_INFO="channels=[${CONDA_CHANNELS:-defaults}] | default_channels=[${CONDA_DEFAULT_CH}]"
        else
            CONDA_MIRROR_INFO="channels=[${CONDA_CHANNELS:-defaults}]"
        fi
    else
        CONDA_MIRROR_INFO="conda binary not on PATH (using existing conda prefix)"
    fi
fi

RESOLVED_CUDA="${CUDA_FLAVOR}"
if [[ "${RESOLVED_CUDA}" == "auto" ]]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
        RESOLVED_CUDA="cu124"
    else
        RESOLVED_CUDA="cpu"
    fi
fi
if [[ "${RESOLVED_CUDA}" == "cpu" ]]; then
    TORCH_INDEX_URL="https://download.pytorch.org/whl/cpu"
else
    TORCH_INDEX_URL="https://download.pytorch.org/whl/${RESOLVED_CUDA}"
fi

EFFECTIVE_HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co (official default)}"
MS_FALLBACK="$( [[ "${CN_MIRROR}" == "1" ]] && echo "enabled (www.modelscope.cn)" || echo "disabled" )"

echo "============================================================"
echo "[TRAJ][SmolVLA] Environment & Mirror Summary"
echo "  TRAJ_ROOT        : ${TRAJ_ROOT}"
echo "  Env Manager      : ${SELECTED_MANAGER}"
if [[ "${PACKAGE_TOOL}" == "uv" ]]; then
    echo "  Package Installer: uv (${UV_BIN})"
else
    echo "  Package Installer: pip (python -m pip)"
fi
echo "  uv / PyPI Mirror : ${EFFECTIVE_PYPI_INDEX} (source: ${PYPI_MIRROR_SOURCE})"
echo "  Conda Mirror     : ${CONDA_MIRROR_INFO}"
echo "  PyTorch Index    : ${TORCH_INDEX_URL} (used only if torch is not already installed)"
echo "  HF Model Mirror  : ${EFFECTIVE_HF_ENDPOINT} (ModelScope fallback: ${MS_FALLBACK})"
if [[ -n "${PYTHON_BIN}" ]]; then
    echo "  Target Python    : ${PYTHON_BIN}"
elif [[ "${SELECTED_MANAGER}" == "conda" ]]; then
    echo "  Target Conda Env : ${ENV_NAME} (python=${PYTHON_VERSION})"
else
    echo "  Target Venv Dir  : ${VENV_DIR} (python=${PYTHON_VERSION})"
fi
echo "  Packages         : TRAJ[sim,lerobot,dev] + mplib==${MPLIB_VERSION} + lerobot[smolvla]==${LEROBOT_VERSION} + peft"
echo "  Prefetch Models  : $((1 - SKIP_MODELS)) (MODELS_DIR=${MODELS_DIR})"
echo "============================================================"

if [[ "${DRY_RUN}" == "1" ]]; then
    echo "[TRAJ][SmolVLA] --dry-run enabled; exiting before making changes."
    exit 0
fi

# ----------------------------------------------------------------------
# 3. Prepare Python environment
# ----------------------------------------------------------------------
CONDA_ENV_PREFIX=""
if [[ -n "${PYTHON_BIN}" ]]; then
    if [[ ! -x "${PYTHON_BIN}" ]]; then
        echo "[TRAJ][SmolVLA][ERROR] --python '${PYTHON_BIN}' is not executable." >&2
        exit 1
    fi
    PY="${PYTHON_BIN}"
    echo "[TRAJ][SmolVLA] Using existing Python: ${PY}"
elif [[ "${SELECTED_MANAGER}" == "conda" ]]; then
    echo "[TRAJ][SmolVLA] Using conda (${CONDA_BIN}) | ${CONDA_MIRROR_INFO}"
    eval "$(conda shell.bash hook)"
    if ! conda env list | awk '{print $1}' | grep -qx "${ENV_NAME}"; then
        echo "[TRAJ][SmolVLA] Creating conda env '${ENV_NAME}' (python=${PYTHON_VERSION})..."
        conda create -y -n "${ENV_NAME}" "python=${PYTHON_VERSION}"
    else
        echo "[TRAJ][SmolVLA] Reusing existing conda env '${ENV_NAME}'"
    fi
    conda activate "${ENV_NAME}"
    CONDA_ENV_PREFIX="${CONDA_PREFIX}"
    PY="$(command -v python)"
else
    if [[ ! -x "${VENV_DIR}/bin/python" ]]; then
        echo "[TRAJ][SmolVLA] Creating virtualenv via ${SELECTED_MANAGER} at ${VENV_DIR}..."
        if [[ "${SELECTED_MANAGER}" == "uv" ]]; then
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
    if [[ "${PACKAGE_TOOL}" == "uv" ]]; then
        uv pip install --python "${PY}" "$@"
    else
        "${PY}" -m pip install "$@"
    fi
}

echo "[TRAJ][SmolVLA] Installing packages via ${PACKAGE_TOOL} (mirror: ${EFFECTIVE_PYPI_INDEX})..."

# 4. Ensure PyTorch is installed (preserve preinstalled CUDA PyTorch when present)
if ! "${PY}" -c "import torch" >/dev/null 2>&1; then
    echo "[TRAJ][SmolVLA] Installing PyTorch (${RESOLVED_CUDA}) from ${TORCH_INDEX_URL}..."
    pip_install --index-url "${TORCH_INDEX_URL}" torch torchvision
else
    "${PY}" -c "import torch; print(f'[TRAJ][SmolVLA] Using existing torch {torch.__version__} (cuda={torch.version.cuda}, avail={torch.cuda.is_available()})')"
fi

# 5. Install TRAJ + ManiSkill/LeRobot/SmolVLA dependencies
echo "[TRAJ][SmolVLA] Installing TRAJ editable extras [sim,lerobot,dev]..."
cd "${TRAJ_ROOT}"
pip_install "${PIP_INDEX_ARGS[@]}" -e ".[sim,lerobot,dev]"

echo "[TRAJ][SmolVLA] Pinning mplib==${MPLIB_VERSION} (avoids ArticulatedModel segfault on Ubuntu 22.04)..."
pip_install "${PIP_INDEX_ARGS[@]}" "mplib==${MPLIB_VERSION}"

echo "[TRAJ][SmolVLA] Installing lerobot[smolvla]==${LEROBOT_VERSION} and peft..."
pip_install "${PIP_INDEX_ARGS[@]}" "lerobot[smolvla]==${LEROBOT_VERSION}" "peft>=0.13,<1.0"

# 6. Optionally prefetch SmolVLA base + SmolVLM2 backbone weights
SMOLVLA_BASE_DIR="${MODELS_DIR}/smolvla_base"
SMOLVLM2_MODEL_DIR="${MODELS_DIR}/SmolVLM2-500M-Video-Instruct"

if [[ "${SKIP_MODELS}" == "0" ]]; then
    mkdir -p "${SMOLVLA_BASE_DIR}" "${SMOLVLM2_MODEL_DIR}"
    echo "[TRAJ][SmolVLA] Prefetching SmolVLA base & SmolVLM2 weights (mirror: ${EFFECTIVE_HF_ENDPOINT})..."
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
            echo "[TRAJ][SmolVLA] HF download failed; falling back to ModelScope (https://www.modelscope.cn)..."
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

# 7. Write .env.smolvla helper file
ENV_FILE="${TRAJ_ROOT}/.env.smolvla"
{
    echo "# Generated by scripts/setup_smolvla_env.sh on $(date -Is)"
    echo "# Env Manager: ${SELECTED_MANAGER} | Installer: ${PACKAGE_TOOL} | PyPI Mirror: ${EFFECTIVE_PYPI_INDEX}"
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
    if [[ "${SELECTED_MANAGER}" == "conda" && -n "${CONDA_ENV_PREFIX}" ]]; then
        echo "eval \"\$(conda shell.bash hook)\" && conda activate \"${ENV_NAME}\""
    elif [[ -z "${PYTHON_BIN}" && -f "${VENV_DIR}/bin/activate" ]]; then
        echo "source \"${VENV_DIR}/bin/activate\""
    fi
} > "${ENV_FILE}"
echo "[TRAJ][SmolVLA] Wrote environment helper -> ${ENV_FILE}"

# 8. Self-check imports, versions, and Vulkan GPU availability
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
echo "  Env Manager  : ${SELECTED_MANAGER} (installer: ${PACKAGE_TOOL})"
echo "  PyPI Mirror  : ${EFFECTIVE_PYPI_INDEX}"
echo "  Conda Mirror : ${CONDA_MIRROR_INFO}"
echo "  Activate with: source ${ENV_FILE}"
echo "============================================================"
