#!/usr/bin/env bash
set -euo pipefail

# One-click NVIDIA GL/Vulkan ICD setup for headless Linux / cloud GPU containers (e.g. MatPool).
# Matches the exact host kernel driver version reported by `nvidia-smi`, downloads the official
# NVIDIA .run archive using parallel HTTP Range requests, extracts ONLY the user-space GL/Vulkan
# libraries and `nvidia_icd.json`, runs `ldconfig`, and verifies `sapien.render`.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAJ_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

DRIVER_VERSION="${DRIVER_VERSION:-}"
PYTHON_BIN="${PYTHON_BIN:-}"
THREADS="${THREADS:-32}"
WORK_DIR="${WORK_DIR:-/tmp/nv_vulkan_setup_$$}"
KEEP_TMP=0
FORCE=0
DRY_RUN=0

usage() {
    cat <<'EOF'
Usage: bash scripts/setup_nvidia_vulkan.sh [OPTIONS]

Install matching NVIDIA user-space GL/Vulkan libraries and `nvidia_icd.json`
so SAPIEN / ManiSkill3 renders on the GPU instead of failing with ErrorIncompatibleDriver.

Options:
  --driver <VER>      Override driver version (default: auto-detected via nvidia-smi)
  --python <PATH>     Python interpreter for sapien.render verification (default: .venv-smolvla or python3)
  --threads <N>       Parallel HTTP Range threads for downloading NVIDIA .run (default: 32)
  --force             Re-install even if libGLX_nvidia.so.<DRV> and nvidia_icd.json already exist
  --keep-tmp          Keep downloaded .run and extracted directory under /tmp
  --dry-run           Print detected driver version and download URL without modifying system
  -h, --help          Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --driver)   DRIVER_VERSION="$2"; shift 2 ;;
        --python)   PYTHON_BIN="$2"; shift 2 ;;
        --threads)  THREADS="$2"; shift 2 ;;
        --force)    FORCE=1; shift ;;
        --keep-tmp) KEEP_TMP=1; shift ;;
        --dry-run)  DRY_RUN=1; shift ;;
        -h|--help)  usage; exit 0 ;;
        *)
            echo "[TRAJ][Vulkan][ERROR] Unknown option: $1" >&2
            usage >&2
            exit 2
            ;;
    esac
done

# 1. Detect host NVIDIA driver version
if [[ -z "${DRIVER_VERSION}" ]]; then
    if ! command -v nvidia-smi >/dev/null 2>&1; then
        echo "[TRAJ][Vulkan][ERROR] nvidia-smi not found. Cannot detect host NVIDIA driver version." >&2
        exit 1
    fi
    DRIVER_VERSION="$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -n1 | xargs)"
fi

if [[ -z "${DRIVER_VERSION}" ]]; then
    echo "[TRAJ][Vulkan][ERROR] Failed to determine NVIDIA driver version." >&2
    exit 1
fi

# Resolve Python for verification
if [[ -z "${PYTHON_BIN}" ]]; then
    if [[ -x "${TRAJ_ROOT}/.venv-smolvla/bin/python" ]]; then
        PYTHON_BIN="${TRAJ_ROOT}/.venv-smolvla/bin/python"
    elif [[ -x "${TRAJ_ROOT}/.venv/bin/python" ]]; then
        PYTHON_BIN="${TRAJ_ROOT}/.venv/bin/python"
    else
        PYTHON_BIN="$(command -v python3 || true)"
    fi
fi

# Note: always use download.nvidia.com (us.download.nvidia.com 301s to .cn and may 403)
RUN_URL="https://download.nvidia.com/XFree86/Linux-x86_64/${DRIVER_VERSION}/NVIDIA-Linux-x86_64-${DRIVER_VERSION}.run"
LIB_DIR="/usr/lib/x86_64-linux-gnu"
ICD_SHARE="/usr/share/vulkan/icd.d/nvidia_icd.json"
ICD_ETC="/etc/vulkan/icd.d/nvidia_icd.json"

echo "============================================================"
echo "[TRAJ][Vulkan] Setup Plan"
echo "  Driver Version : ${DRIVER_VERSION}"
echo "  Download URL   : ${RUN_URL}"
echo "  Threads        : ${THREADS}"
echo "  Target Lib Dir : ${LIB_DIR}"
echo "  Target ICD     : ${ICD_SHARE}"
echo "  Verify Python  : ${PYTHON_BIN:-none}"
echo "============================================================"

if [[ "${DRY_RUN}" == "1" ]]; then
    echo "[TRAJ][Vulkan] --dry-run enabled; exiting."
    exit 0
fi

# 2. Idempotency check
if [[ "${FORCE}" == "0" && -f "${LIB_DIR}/libGLX_nvidia.so.${DRIVER_VERSION}" && -f "${ICD_SHARE}" ]]; then
    echo "[TRAJ][Vulkan] NVIDIA GL/Vulkan libs for driver ${DRIVER_VERSION} already installed (use --force to reinstall)."
else
    if [[ "$(id -u)" -ne 0 ]]; then
        echo "[TRAJ][Vulkan][ERROR] Installing into ${LIB_DIR} and /usr/share/vulkan/icd.d requires root privileges (run with sudo)." >&2
        exit 1
    fi

    cleanup() {
        if [[ "${KEEP_TMP}" == "0" && -d "${WORK_DIR}" ]]; then
            rm -rf "${WORK_DIR}"
        fi
    }
    trap cleanup EXIT

    mkdir -p "${WORK_DIR}"
    RUN_FILE="${WORK_DIR}/NVIDIA-Linux-x86_64-${DRIVER_VERSION}.run"
    EXTRACT_DIR="${WORK_DIR}/nv"

    T0=$(date +%s)
    echo "[TRAJ][Vulkan] Downloading NVIDIA driver archive (${THREADS} threads)..."
    python3 - "${RUN_URL}" "${RUN_FILE}" "${THREADS}" <<'PY'
import concurrent.futures
import os
import sys
import time
import urllib.request

url, dst, threads = sys.argv[1], sys.argv[2], max(1, int(sys.argv[3]))

req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "curl/8.0"})
with urllib.request.urlopen(req, timeout=30) as resp:
    total = int(resp.headers.get("Content-Length", "0"))
    accept_ranges = resp.headers.get("Accept-Ranges", "").lower()

if total <= 0 or "bytes" not in accept_ranges or threads == 1:
    print(f"[TRAJ][Vulkan] Single-stream download ({total / (1024*1024):.1f} MiB)...", flush=True)
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "curl/8.0"}), timeout=300) as r:
        with open(dst, "wb") as f:
            while True:
                buf = r.read(1024 * 1024)
                if not buf:
                    break
                f.write(buf)
    sys.exit(0)

print(f"[TRAJ][Vulkan] Multi-range download: {total / (1024*1024):.1f} MiB with {threads} threads...", flush=True)
with open(dst, "wb") as f:
    f.truncate(total)

chunk = (total + threads - 1) // threads
ranges = [(i, i * chunk, min(total - 1, (i + 1) * chunk - 1)) for i in range(threads) if i * chunk < total]

t0 = time.monotonic()

def _fetch(item):
    idx, lo, hi = item
    for attempt in range(4):
        try:
            r_req = urllib.request.Request(
                url,
                headers={"Range": f"bytes={lo}-{hi}", "User-Agent": "curl/8.0"},
            )
            with urllib.request.urlopen(r_req, timeout=60) as resp:
                data = resp.read()
            if len(data) != (hi - lo + 1):
                raise IOError(f"Short read on part {idx}: got {len(data)}, expected {hi - lo + 1}")
            with open(dst, "r+b") as f:
                f.seek(lo)
                f.write(data)
            return len(data)
        except Exception:
            if attempt == 3:
                raise
            time.sleep(1.5 * (attempt + 1))

done_bytes = 0
with concurrent.futures.ThreadPoolExecutor(max_workers=len(ranges)) as ex:
    for n in ex.map(_fetch, ranges):
        done_bytes += n

dt = max(0.01, time.monotonic() - t0)
print(
    f"[TRAJ][Vulkan] Downloaded {done_bytes / (1024*1024):.1f} MiB in {dt:.1f}s "
    f"({done_bytes / (1024*1024) / dt:.1f} MiB/s).",
    flush=True,
)
PY

    echo "[TRAJ][Vulkan] Extracting user-space libraries from ${RUN_FILE}..."
    sh "${RUN_FILE}" --extract-only --target "${EXTRACT_DIR}" >/dev/null

    echo "[TRAJ][Vulkan] Installing missing lib*.so.${DRIVER_VERSION} and nvidia_icd.json..."
    mkdir -p "${LIB_DIR}" /usr/share/vulkan/icd.d /etc/vulkan/icd.d
    copied=0
    skipped_ro=0
    for src in "${EXTRACT_DIR}"/lib*.so."${DRIVER_VERSION}"; do
        [[ -e "${src}" ]] || continue
        dst="${LIB_DIR}/$(basename "${src}")"
        if [[ -e "${dst}" && ! -w "${dst}" ]]; then
            # Skip read-only bind-mounted host compute libs (libcuda, libnvidia-ml, etc.)
            skipped_ro=$((skipped_ro + 1))
            continue
        fi
        if cp -a "${src}" "${dst}" 2>/dev/null; then
            copied=$((copied + 1))
        else
            skipped_ro=$((skipped_ro + 1))
        fi
    done
    echo "[TRAJ][Vulkan] Installed ${copied} user-space libraries (skipped ${skipped_ro} host read-only bind mounts)."
    cp -f "${EXTRACT_DIR}/nvidia_icd.json" "${ICD_SHARE}"
    # Avoid duplicate Vulkan device entries if a stale copy exists in /etc/vulkan/icd.d
    rm -f "${ICD_ETC}"

    ln -sf "libGLX_nvidia.so.${DRIVER_VERSION}" "${LIB_DIR}/libGLX_nvidia.so.0"
    if [[ -f "${LIB_DIR}/libEGL_nvidia.so.${DRIVER_VERSION}" ]]; then
        ln -sf "libEGL_nvidia.so.${DRIVER_VERSION}" "${LIB_DIR}/libEGL_nvidia.so.0"
    fi
    if [[ -f "${EXTRACT_DIR}/10_nvidia.json" ]]; then
        mkdir -p /usr/share/glvnd/egl_vendor.d
        cp -f "${EXTRACT_DIR}/10_nvidia.json" /usr/share/glvnd/egl_vendor.d/10_nvidia.json
    fi

    ldconfig 2>/dev/null || ldconfig
    T1=$(date +%s)
    echo "[TRAJ][Vulkan] Installed NVIDIA GL/Vulkan ICD in $((T1 - T0))s."
fi

# 3. Verify SAPIEN / Vulkan GPU rendering
if [[ -n "${PYTHON_BIN}" && -x "${PYTHON_BIN}" ]]; then
    echo "[TRAJ][Vulkan] Verifying sapien.render via ${PYTHON_BIN}..."
    "${PYTHON_BIN}" - <<'PY'
import sys
try:
    import sapien.render
except ImportError:
    print("  [INFO] sapien not installed in this Python; skipping sapien.render check.")
    sys.exit(0)

summary = sapien.render.get_device_summary()
print(summary)
if "NVIDIA" not in str(summary):
    print("[TRAJ][Vulkan][WARN] NVIDIA GPU not listed in sapien.render device summary!", file=sys.stderr)
    sys.exit(1)
print("[TRAJ][Vulkan] Verified NVIDIA GPU Vulkan rendering OK.")
PY
fi
