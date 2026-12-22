#!/usr/bin/env bash
set -euo pipefail

# One-click SmolVLA + ManiSkill3 environment bootstrap for TRAJ (optimized for fast cloud GPU setup).
# - Native `uv sync` (NO `uv pip` compatibility commands), reading pyproject.toml / uv.toml natively.
# - On Linux GPU (`--cuda auto`), pulls PyTorch CUDA wheels directly from the fast PyPI mirror instead of
#   slow overseas `download.pytorch.org` with `--index-strategy unsafe-best-match`.
# - With `--cn-mirror`:
#     * Preserves any PyPI index already configured in env vars or config files (uv.toml/pyproject.toml/pip.conf).
#     * Otherwise defaults to Tsinghua TUNA (or auto-selects fastest domestic mirror if another is >2x faster).
#     * Prefetches SmolVLA + SmolVLM2 from ModelScope FIRST in parallel (much faster than hf-mirror), with HF fallback.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAJ_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

ENV_MANAGER="${ENV_MANAGER:-auto}"   # auto | uv | conda | venv
ENV_NAME="${ENV_NAME:-traj-smolvla}" # conda env name when using conda
VENV_DIR="${VENV_DIR:-${TRAJ_ROOT}/.venv-smolvla}"
PYTHON_BIN="${PYTHON_BIN:-}"
PYTHON_VERSION="${PYTHON_VERSION:-3.12}"
CUDA_FLAVOR="${CUDA_FLAVOR:-auto}"   # auto (use PyPI CUDA wheels on GPU) | cpu | cu124 | cu121 | cu126
CN_MIRROR="${CN_MIRROR:-0}"
CN_PYPI_DEFAULT="https://pypi.tuna.tsinghua.edu.cn/simple"
SKIP_MODELS="${SKIP_MODELS:-0}"
SKIP_VULKAN_CHECK="${SKIP_VULKAN_CHECK:-0}"
MODELS_DIR="${MODELS_DIR:-${TRAJ_ROOT}/models/smolvla}"
PIP_INDEX_URL="${PIP_INDEX_URL:-}"
VERBOSE="${VERBOSE:-0}"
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
  --python <PATH>          Reuse an existing Python interpreter (skips env creation; uses pip)
  --python-version <VER>   Python version for new env (default: 3.12)
  --cuda <auto|cpu|cu124|cu121|cu126>
                           PyTorch wheel source (default: auto -> uses fast PyPI CUDA wheels on Linux GPU;
                           explicit cuXXX/cpu adds download.pytorch.org/whl/<flavor>)
  --cn-mirror              Enable domestic acceleration: Tsinghua TUNA fallback (or auto-fastest if >2x faster,
                           never overriding env/config index) + parallel ModelScope model download + hf-mirror fallback
  --models-dir <PATH>      Directory for prefetched SmolVLA/SmolVLM2 weights (default: <TRAJ>/models/smolvla)
  --skip-models            Skip prefetching lerobot/smolvla_base & SmolVLM2 weights
  --skip-vulkan-check      Skip SAPIEN Vulkan GPU check
  -v, --verbose            Pass -v to uv sync / pip for live network & resolution logging
  --dry-run                Print resolved environment manager, mirrors, and plan without installing
  -h, --help               Show this help message

Environment variables:
  ENV_MANAGER, ENV_NAME, VENV_DIR, PYTHON_BIN, PYTHON_VERSION, CUDA_FLAVOR,
  CN_MIRROR=1, UV_DEFAULT_INDEX, PIP_INDEX_URL, HF_ENDPOINT, MODELS_DIR, VERBOSE=1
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
        -v|--verbose)        VERBOSE=1; shift ;;
        --dry-run)           DRY_RUN=1; shift ;;
        -h|--help)           usage; exit 0 ;;
        *)
            echo "[TRAJ][SmolVLA][ERROR] Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

T_START_ALL=$(date +%s)

# ----------------------------------------------------------------------
# 1. Resolve environment manager (uv vs conda vs venv) — no `uv pip` compat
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
    PACKAGE_TOOL="pip"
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
            PACKAGE_TOOL="pip"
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
    for idx in data.get("index", []) or []:
        if isinstance(idx, dict) and idx.get("default") and idx.get("url"):
            return str(idx["url"]), f"{path} ([[index]] default=true)"
    if data.get("default-index"):
        return str(data["default-index"]), f"{path} (default-index)"
    return None

def _pick_pyproject(path: pathlib.Path):
    if tomllib is None or not path.is_file():
        return None
    try:
        data = tomllib.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    uv_tbl = (data.get("tool") or {}).get("uv") or {}
    for idx in uv_tbl.get("index", []) or []:
        if isinstance(idx, dict) and idx.get("default") and idx.get("url"):
            return str(idx["url"]), f"{path} ([[tool.uv.index]] default=true)"
    if uv_tbl.get("default-index"):
        return str(uv_tbl["default-index"]), f"{path} ([tool.uv].default-index)"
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

select_fast_cn_pypi_mirror() {
    # Default to Tsinghua TUNA; switch to Aliyun/USTC only if >2x faster in TTFB probe.
    python3 - "${CN_PYPI_DEFAULT}" <<'PY' 2>/dev/null || echo "${CN_PYPI_DEFAULT}|--cn-mirror fallback (Tsinghua TUNA)"
import concurrent.futures
import sys
import time
import urllib.request

default_url = sys.argv[1]
candidates = [
    ("Tsinghua TUNA", default_url),
    ("Aliyun", "https://mirrors.aliyun.com/pypi/simple/"),
    ("USTC", "https://pypi.mirrors.ustc.edu.cn/simple/"),
]

def _probe(item):
    name, base = item
    url = base.rstrip("/") + "/pip/"
    t0 = time.monotonic()
    try:
        req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "uv-mirror-probe"})
        with urllib.request.urlopen(req, timeout=2.5) as resp:
            if resp.status < 400:
                return name, base, time.monotonic() - t0
    except Exception:
        pass
    return name, base, 999.0

with concurrent.futures.ThreadPoolExecutor(max_workers=len(candidates)) as ex:
    results = list(ex.map(_probe, candidates))

by_name = {n: (u, dt) for n, u, dt in results}
ts_url, ts_dt = by_name["Tsinghua TUNA"]
best_name, best_url, best_dt = min(results, key=lambda x: x[2])

summary = ", ".join(f"{n}:{dt*1000:.0f}ms" if dt < 99 else f"{n}:err" for n, _, dt in results)
if best_dt < 99 and ts_dt > best_dt * 2.0:
    print(f"{best_url}|--cn-mirror auto-fastest ({best_name}; probe: {summary})")
else:
    print(f"{ts_url}|--cn-mirror default Tsinghua TUNA (probe: {summary})")
PY
}

PYPI_MIRROR_SOURCE="official default"
EFFECTIVE_PYPI_INDEX="https://pypi.org/simple"
HAS_CONFIGURED_INDEX=0
UV_DEFAULT_INDEX_ARGS=()
PIP_INDEX_ARGS=()

# 2a. Environment variables (highest priority)
if [[ "${PACKAGE_TOOL}" == "uv" && -n "${UV_DEFAULT_INDEX:-}" ]]; then
    EFFECTIVE_PYPI_INDEX="${UV_DEFAULT_INDEX}"
    PYPI_MIRROR_SOURCE="UV_DEFAULT_INDEX"
    HAS_CONFIGURED_INDEX=1
elif [[ -n "${PIP_INDEX_URL}" ]]; then
    EFFECTIVE_PYPI_INDEX="${PIP_INDEX_URL}"
    PYPI_MIRROR_SOURCE="PIP_INDEX_URL"
    HAS_CONFIGURED_INDEX=1
    if [[ "${PACKAGE_TOOL}" == "uv" ]]; then
        UV_DEFAULT_INDEX_ARGS=(--default-index "${PIP_INDEX_URL}")
    else
        PIP_INDEX_ARGS=(--index-url "${PIP_INDEX_URL}")
    fi
else
    # 2b. Config files: uv.toml -> ~/.config/uv/uv.toml -> pyproject.toml -> pip.conf
    CFG_HIT="$(detect_config_pypi_index)"
    if [[ -n "${CFG_HIT}" ]]; then
        EFFECTIVE_PYPI_INDEX="${CFG_HIT%%|*}"
        PYPI_MIRROR_SOURCE="${CFG_HIT#*|}"
        HAS_CONFIGURED_INDEX=1
        if [[ "${PACKAGE_TOOL}" != "uv" ]]; then
            PIP_INDEX_ARGS=(--index-url "${EFFECTIVE_PYPI_INDEX}")
        fi
    else
        PIP_CFG_INDEX="$(python3 -m pip config get global.index-url 2>/dev/null || true)"
        if [[ -n "${PIP_CFG_INDEX}" ]]; then
            EFFECTIVE_PYPI_INDEX="${PIP_CFG_INDEX}"
            PYPI_MIRROR_SOURCE="pip.conf (global.index-url)"
            HAS_CONFIGURED_INDEX=1
            if [[ "${PACKAGE_TOOL}" == "uv" ]]; then
                UV_DEFAULT_INDEX_ARGS=(--default-index "${PIP_CFG_INDEX}")
            fi
        fi
    fi
fi

# 2c. --cn-mirror only fills in PyPI mirror when no env/config index is set;
#     also enables parallel ModelScope model downloads + hf-mirror.com fallback.
if [[ "${CN_MIRROR}" == "1" ]]; then
    if [[ "${HAS_CONFIGURED_INDEX}" == "0" ]]; then
        CN_HIT="$(select_fast_cn_pypi_mirror)"
        EFFECTIVE_PYPI_INDEX="${CN_HIT%%|*}"
        PYPI_MIRROR_SOURCE="${CN_HIT#*|}"
        if [[ "${PACKAGE_TOOL}" == "uv" ]]; then
            UV_DEFAULT_INDEX_ARGS=(--default-index "${EFFECTIVE_PYPI_INDEX}")
        else
            PIP_INDEX_ARGS=(--index-url "${EFFECTIVE_PYPI_INDEX}")
        fi
    else
        PYPI_MIRROR_SOURCE="${PYPI_MIRROR_SOURCE} (preserved; not overridden by --cn-mirror)"
    fi
    export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
fi

CONDA_MIRROR_INFO="N/A (not using conda)"
if [[ "${SELECTED_MANAGER}" == conda* ]]; then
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

# PyTorch wheel index strategy:
# On Linux GPU (`--cuda auto`), standard PyPI wheels ALREADY include CUDA 12.x support and download
# directly from the fast domestic PyPI mirror — avoiding slow overseas download.pytorch.org queries.
UV_TORCH_INDEX_ARGS=()
TORCH_INDEX_DESC=""
TORCH_PIP_INDEX_URL=""

if [[ "${CUDA_FLAVOR}" == "auto" ]]; then
    if command -v nvidia-smi >/dev/null 2>&1; then
        TORCH_INDEX_DESC="PyPI CUDA wheels via ${EFFECTIVE_PYPI_INDEX} (fast single-index mode)"
    else
        TORCH_PIP_INDEX_URL="https://download.pytorch.org/whl/cpu"
        TORCH_INDEX_DESC="${TORCH_PIP_INDEX_URL} (CPU-only)"
        UV_TORCH_INDEX_ARGS=(--index "pytorch=${TORCH_PIP_INDEX_URL}" --index-strategy unsafe-best-match)
    fi
else
    TORCH_PIP_INDEX_URL="https://download.pytorch.org/whl/${CUDA_FLAVOR}"
    TORCH_INDEX_DESC="${TORCH_PIP_INDEX_URL} (explicit --cuda ${CUDA_FLAVOR})"
    UV_TORCH_INDEX_ARGS=(--index "pytorch=${TORCH_PIP_INDEX_URL}" --index-strategy unsafe-best-match)
fi

if [[ "${CN_MIRROR}" == "1" ]]; then
    MODEL_SOURCE_DESC="ModelScope parallel (https://www.modelscope.cn) -> fallback ${HF_ENDPOINT}"
else
    MODEL_SOURCE_DESC="${HF_ENDPOINT:-https://huggingface.co (official default)}"
fi

echo "============================================================"
echo "[TRAJ][SmolVLA] Environment & Mirror Summary"
echo "  TRAJ_ROOT        : ${TRAJ_ROOT}"
echo "  Env Manager      : ${SELECTED_MANAGER}"
if [[ "${PACKAGE_TOOL}" == "uv" ]]; then
    echo "  Package Installer: uv sync (native, ${UV_BIN})"
else
    echo "  Package Installer: pip (python -m pip)"
fi
echo "  uv / PyPI Mirror : ${EFFECTIVE_PYPI_INDEX} (source: ${PYPI_MIRROR_SOURCE})"
echo "  Conda Mirror     : ${CONDA_MIRROR_INFO}"
echo "  PyTorch Source   : ${TORCH_INDEX_DESC}"
echo "  Model Source     : ${MODEL_SOURCE_DESC}"
if [[ -n "${PYTHON_BIN}" ]]; then
    echo "  Target Python    : ${PYTHON_BIN}"
elif [[ "${SELECTED_MANAGER}" == "conda" ]]; then
    echo "  Target Conda Env : ${ENV_NAME} (python=${PYTHON_VERSION})"
else
    echo "  Target Venv Dir  : ${VENV_DIR} (python=${PYTHON_VERSION})"
fi
echo "  Extras           : [sim,lerobot,smolvla,dev]"
echo "  Prefetch Models  : $((1 - SKIP_MODELS)) (MODELS_DIR=${MODELS_DIR})"
echo "  Verbose          : ${VERBOSE}"
echo "============================================================"

if [[ "${DRY_RUN}" == "1" ]]; then
    echo "[TRAJ][SmolVLA] --dry-run enabled; exiting before making changes."
    exit 0
fi

# ----------------------------------------------------------------------
# 3. Install environment & dependencies
# ----------------------------------------------------------------------
cd "${TRAJ_ROOT}"
CONDA_ENV_PREFIX=""
T_SYNC_START=$(date +%s)

if [[ "${SELECTED_MANAGER}" == "uv" ]]; then
    CPU_CORES="$(nproc 2>/dev/null || echo 8)"
    # University mirrors (*.edu.cn) enforce strict per-IP concurrency limits (HTTP 429);
    # commercial CDNs handle high concurrency cleanly.
    if [[ -z "${UV_CONCURRENT_DOWNLOADS:-}" ]]; then
        if [[ "${EFFECTIVE_PYPI_INDEX}" == *".edu.cn"* ]]; then
            export UV_CONCURRENT_DOWNLOADS=4
        else
            export UV_CONCURRENT_DOWNLOADS=16
        fi
    fi
    export UV_CONCURRENT_INSTALLS="${UV_CONCURRENT_INSTALLS:-${CPU_CORES}}"
    export UV_HTTP_TIMEOUT="${UV_HTTP_TIMEOUT:-300}"
    export UV_HTTP_RETRIES="${UV_HTTP_RETRIES:-5}"
    export UV_LINK_MODE="${UV_LINK_MODE:-copy}"

    UV_VERBOSE_ARGS=()
    if [[ "${VERBOSE}" == "1" ]]; then
        UV_VERBOSE_ARGS=(-v)
    fi

    echo "[TRAJ][SmolVLA] Syncing environment via native 'uv sync' (mirror: ${EFFECTIVE_PYPI_INDEX}, downloads=${UV_CONCURRENT_DOWNLOADS}, installs=${UV_CONCURRENT_INSTALLS})..."
    UV_PROJECT_ENVIRONMENT="${VENV_DIR}" uv sync \
        --python "${PYTHON_VERSION}" \
        --extra sim \
        --extra lerobot \
        --extra smolvla \
        --extra dev \
        "${UV_DEFAULT_INDEX_ARGS[@]}" \
        "${UV_TORCH_INDEX_ARGS[@]}" \
        "${UV_VERBOSE_ARGS[@]}"
    PY="${VENV_DIR}/bin/python"
else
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
            echo "[TRAJ][SmolVLA] Creating virtualenv via python3 -m venv at ${VENV_DIR}..."
            python3 -m venv "${VENV_DIR}"
        else
            echo "[TRAJ][SmolVLA] Reusing existing virtualenv at ${VENV_DIR}"
        fi
        PY="${VENV_DIR}/bin/python"
    fi

    PIP_VERBOSE_ARGS=()
    if [[ "${VERBOSE}" == "1" ]]; then
        PIP_VERBOSE_ARGS=(-v)
    fi

    echo "[TRAJ][SmolVLA] Installing packages via pip (mirror: ${EFFECTIVE_PYPI_INDEX})..."
    if [[ -n "${TORCH_PIP_INDEX_URL}" ]] && ! "${PY}" -c "import torch" >/dev/null 2>&1; then
        echo "[TRAJ][SmolVLA] Installing PyTorch from ${TORCH_PIP_INDEX_URL}..."
        "${PY}" -m pip install "${PIP_VERBOSE_ARGS[@]}" --index-url "${TORCH_PIP_INDEX_URL}" torch torchvision
    fi
    "${PY}" -m pip install "${PIP_VERBOSE_ARGS[@]}" "${PIP_INDEX_ARGS[@]}" -e ".[sim,lerobot,smolvla,dev]"
fi

T_SYNC_END=$(date +%s)
echo "[TRAJ][SmolVLA] Dependency sync completed in $((T_SYNC_END - T_SYNC_START))s."

# ----------------------------------------------------------------------
# 4. Optionally prefetch SmolVLA base + SmolVLM2 backbone weights
# ----------------------------------------------------------------------
SMOLVLA_BASE_DIR="${MODELS_DIR}/smolvla_base"
SMOLVLM2_MODEL_DIR="${MODELS_DIR}/SmolVLM2-500M-Video-Instruct"

download_models_modelscope_parallel() {
    local d1="$1"
    local d2="$2"
    local ms1="https://www.modelscope.cn/models/lerobot/smolvla_base/resolve/master"
    local ms2="https://www.modelscope.cn/models/HuggingFaceTB/SmolVLM2-500M-Video-Instruct/resolve/master"
    local tasks=(
        "${ms1}|${d1}|config.json"
        "${ms1}|${d1}|model.safetensors"
        "${ms1}|${d1}|policy_preprocessor.json"
        "${ms1}|${d1}|policy_preprocessor_step_5_normalizer_processor.safetensors"
        "${ms1}|${d1}|policy_postprocessor.json"
        "${ms1}|${d1}|policy_postprocessor_step_0_unnormalizer_processor.safetensors"
        "${ms2}|${d2}|added_tokens.json"
        "${ms2}|${d2}|chat_template.json"
        "${ms2}|${d2}|config.json"
        "${ms2}|${d2}|generation_config.json"
        "${ms2}|${d2}|merges.txt"
        "${ms2}|${d2}|model.safetensors"
        "${ms2}|${d2}|preprocessor_config.json"
        "${ms2}|${d2}|processor_config.json"
        "${ms2}|${d2}|special_tokens_map.json"
        "${ms2}|${d2}|tokenizer.json"
        "${ms2}|${d2}|tokenizer_config.json"
        "${ms2}|${d2}|vocab.json"
    )
    local failed=0
    local max_jobs=6
    for t in "${tasks[@]}"; do
        IFS='|' read -r base dest fname <<< "${t}"
        if [[ -s "${dest}/${fname}" ]]; then
            continue
        fi
        (
            tmp="${dest}/.${fname}.part.$$"
            if curl -fsSL --retry 3 --retry-delay 2 -o "${tmp}" "${base}/${fname}"; then
                mv -f "${tmp}" "${dest}/${fname}"
                sz="$(stat -c%s "${dest}/${fname}" 2>/dev/null || echo 0)"
                echo "[TRAJ][SmolVLA] ModelScope OK: $(basename "${dest}")/${fname} (${sz} bytes)"
            else
                rm -f "${tmp}"
                echo "[TRAJ][SmolVLA][WARN] ModelScope FAIL: $(basename "${dest}")/${fname}" >&2
                exit 1
            fi
        ) &
        while (( $(jobs -r | wc -l) >= max_jobs )); do
            wait -n || failed=1
        done
    done
    while (( $(jobs -r | wc -l) > 0 )); do
        wait -n || failed=1
    done
    return "${failed}"
}

download_models_hf() {
    local d1="$1"
    local d2="$2"
    "${PY}" - "${d1}" "${d2}" <<'PY'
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
}

if [[ "${SKIP_MODELS}" == "0" ]]; then
    T_DL_START=$(date +%s)
    mkdir -p "${SMOLVLA_BASE_DIR}" "${SMOLVLM2_MODEL_DIR}"
    if [[ "${CN_MIRROR}" == "1" ]]; then
        echo "[TRAJ][SmolVLA] Prefetching SmolVLA + SmolVLM2 via parallel ModelScope (6 workers)..."
        if ! download_models_modelscope_parallel "${SMOLVLA_BASE_DIR}" "${SMOLVLM2_MODEL_DIR}"; then
            echo "[TRAJ][SmolVLA] ModelScope incomplete; falling back to ${HF_ENDPOINT}..."
            download_models_hf "${SMOLVLA_BASE_DIR}" "${SMOLVLM2_MODEL_DIR}"
        fi
    else
        echo "[TRAJ][SmolVLA] Prefetching SmolVLA + SmolVLM2 via ${HF_ENDPOINT:-https://huggingface.co}..."
        download_models_hf "${SMOLVLA_BASE_DIR}" "${SMOLVLM2_MODEL_DIR}"
    fi
    T_DL_END=$(date +%s)
    echo "[TRAJ][SmolVLA] Model prefetch completed in $((T_DL_END - T_DL_START))s."
fi

# ----------------------------------------------------------------------
# 5. Write .env.smolvla (bash/zsh) and .env.smolvla.fish (fish) helpers
# ----------------------------------------------------------------------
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

ENV_FISH_FILE="${TRAJ_ROOT}/.env.smolvla.fish"
{
    echo "# Generated by scripts/setup_smolvla_env.sh on $(date -Is)"
    echo "# Env Manager: ${SELECTED_MANAGER} | Installer: ${PACKAGE_TOOL} | PyPI Mirror: ${EFFECTIVE_PYPI_INDEX}"
    echo "set -gx TRAJ_ROOT \"${TRAJ_ROOT}\""
    echo "set -gx PYTHON_BIN \"${PY}\""
    if [[ -n "${HF_ENDPOINT:-}" ]]; then
        echo "set -gx HF_ENDPOINT \"${HF_ENDPOINT}\""
    fi
    if [[ -d "${SMOLVLA_BASE_DIR}" && -f "${SMOLVLA_BASE_DIR}/config.json" ]]; then
        echo "set -gx SMOLVLA_BASE_DIR \"${SMOLVLA_BASE_DIR}\""
    fi
    if [[ -d "${SMOLVLM2_MODEL_DIR}" && -f "${SMOLVLM2_MODEL_DIR}/config.json" ]]; then
        echo "set -gx SMOLVLM2_MODEL_DIR \"${SMOLVLM2_MODEL_DIR}\""
    fi
    if [[ "${SELECTED_MANAGER}" == "conda" && -n "${CONDA_ENV_PREFIX}" ]]; then
        echo "conda activate \"${ENV_NAME}\""
    elif [[ -z "${PYTHON_BIN}" && -f "${VENV_DIR}/bin/activate.fish" ]]; then
        echo "source \"${VENV_DIR}/bin/activate.fish\""
    fi
} > "${ENV_FISH_FILE}"
echo "[TRAJ][SmolVLA] Wrote environment helpers -> ${ENV_FILE} and ${ENV_FISH_FILE}"

# ----------------------------------------------------------------------
# 6. Self-check imports, versions, and Vulkan GPU availability
# ----------------------------------------------------------------------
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
        print("         Run `bash scripts/setup_nvidia_vulkan.sh` to install matching NVIDIA GL/Vulkan ICD libs.")
PY

T_END_ALL=$(date +%s)
echo "============================================================"
echo "[TRAJ][SmolVLA] Setup complete in $((T_END_ALL - T_START_ALL))s!"
echo "  Env Manager  : ${SELECTED_MANAGER} (installer: ${PACKAGE_TOOL})"
echo "  PyPI Mirror  : ${EFFECTIVE_PYPI_INDEX}"
echo "  Conda Mirror : ${CONDA_MIRROR_INFO}"
echo "  Activate (bash): source ${ENV_FILE}"
echo "  Activate (fish): source ${ENV_FISH_FILE}"
echo "============================================================"
