# TRAJ: Pi0 Single-Arm Failure-Recovery Trajectory Toolkit on ManiSkill3

`TRAJ` is a single-arm failure-recovery data engine and evaluation toolkit built for **Pi0 (`openpi`)** on **ManiSkill3** (`StackCube-v1` and `PlugCharger-v1`), inspired by the **RePO-VLA / FRBench** architecture.

---

## Core Capabilities

- **Single-Arm Pi0 Native Alignment**: Uses ManiSkill3 `panda_wristcam` in `pd_joint_pos` (`8D qpos`: 7 arm joints + 1 gripper) with dual RGB views (`base_camera` exterior + `hand_camera` wrist), directly matching OpenPi's single-arm `droid_policy` interface.
- **Strict Train/Eval Seed Isolation**:
  - `--split train`: hard-locked to **`[3000, 4000]`**
  - `--split eval`: hard-locked to **`[5000, 6000]`**
- **Two Major Trajectory Families**:
  1. **Expert Successful Demonstrations (`traj collect-expert`)**:
     - **Clean Expert Data (`--mode clean`)**: Unperturbed motion-planner trajectories + automatic per-task horizon statistics (`p95`, `max`) for timeout detection.
     - **Perturbed Expert Data (`--mode perturbed`)**: Hooks critical grasp/lift execution nodes to inject **E1–E4** physical perturbations (`premature_close`, `grasp_slip`, `grasp_position_offset`, `grasp_orientation_mismatch`), verifies physical breakdown, executes hierarchical state-aware recovery, and strictly retains verified recovered successes with split-point labels.
  2. **Autonomous Policy Rollouts (`traj collect-rollout`)**:
     - **Success Trajectories (`data/`)**: Policy completes the task before timeout threshold $T_{\max}$.
     - **Pure Failure Trajectories (`fail/`)**: Clean pre-recovery policy drift prefix when recovery fails (dropping the failed recovery attempt), or full-horizon failures under `--no-recovery`.
     - **Failure-Recovery Trajectories (`recovery/`)**: Policy stall/failure automatically detected via timeout ($t > T_{\max}$), followed by in-place state-aware planner recovery, recorded with exact split-point metadata (`recovery_start_frame`) to separate the failure prefix and recovery suffix.
- **Slicing & OpenPi Export (`traj slice`, `traj export-lerobot`)**:
  - Slices `failure-recovery` episodes into **failure prefixes** and **TSER reset recovery suffixes** ($t=0$ reset for RePO-VLA Stage-I RAI), computes **VCR hindsight value labels** ($1.0 / 0.0 / \text{reliability decay}$), and exports directly to **LeRobot v2** format for OpenPi training.
- **RePO-VLA Value Estimation Architecture / PAS-VF (`traj train-value`, `traj infer-value`, `traj vis-value`)**:
  - **Frozen Dual-Tower + Trainable Adapters**: Supports frozen `V-JEPA 2 + CLIP` (paper default), `CLIP-only` (low-VRAM), and `lightweight` (offline CPU/CI) backbones with `VisionAdapter` $f_\theta$ & `TextAdapter` $g_\phi$ trained via Monotonic Progress Alignment ($\mathcal{L}_{align}$).
  - **Task-Relative Reference Cluster $\mathcal{C}_{ref}$ & VCR Relabeling**: Builds terminal success clusters $\mathcal{C}_{ref}$ grouped by task/instruction, estimates dense progress $V(\tau_{0:t}) = \max_{z \in \mathcal{C}_{ref}} \text{CosSim}(z_t^v, z)$, and writes learned VCR hindsight labels $\hat{v}_t$ back into HDF5 & LeRobot datasets.
  - **Synchronized Video & Paper Fig. 4 Visualization**: Renders dual-camera `Rollout + Animated Value Curve` MP4 videos, RePO-VLA Fig. 4 keyframe-strip static landscape plots, and multi-trajectory comparison plots.
- **RePO-VLA Two-Stage Pi0 Fine-Tuning (`traj pi0-inspect`, `traj pi0-stats`, `traj pi0-train`, `traj pi0-serve`)**:
  - **Stage I — RAI (Recovery-Aware Initialization)**: Streams clean successes + on-the-fly TSER recovery suffixes (`[recovery_start_frame : T]` from perturbed expert & rollout recovery, dropping failure prefixes & pure failures) with Eq. (1) $\lambda$ weighting.
  - **Stage II — VCR (Value-Conditioned Refinement)**: Inherits Stage I weights, injects `e_val = MLP_val(posemb_sincos(v_t))` into `Pi0` Prefix attention over full mixed trajectories with PAS-VF `value_label`, and serves detector-free inference anchored at $v = 1.0$. Supports both **LoRA** (1x 24–48GB GPU) and **Full FSDP** presets.

---

## Installation (GPU Server)

```bash
bash scripts/setup_gpu_env.sh
```

For **SmolVLA** (ManiSkill3 + `mplib==0.2.1` + `lerobot[smolvla]==0.4.0` + `peft` + optional SmolVLA/SmolVLM2 weight prefetch):

```bash
# Default (creates .venv-smolvla and prefetches weights)
bash scripts/setup_smolvla_env.sh

# Mainland China / cloud GPU mirror + reuse existing conda Python
bash scripts/setup_smolvla_env.sh --cn-mirror --python /root/miniconda3/envs/myconda/bin/python

# Activate generated environment variables (.env.smolvla)
source .env.smolvla

# If running on a cloud GPU container missing NVIDIA Vulkan ICD (ErrorIncompatibleDriver)
bash scripts/setup_nvidia_vulkan.sh
```

Or install manually:

```bash
pip install -e ".[sim,pi0,lerobot,dev]"
```

---

## Quick Start

### 1. Collect Clean & Perturbed (E1–E4) Expert Demonstrations (`train` seeds `[3000, 4000]`)

```bash
# Clean expert demonstrations (also writes task_thresholds.json)
traj collect-expert \
  --task StackCube-v1 \
  --split train \
  --mode clean \
  --episodes 50 \
  --seed-start 3000

# Perturbed expert demonstrations with E1-E4 synthetic error injection
traj collect-expert \
  --task StackCube-v1 \
  --split train \
  --mode perturbed \
  --error-types "premature_close:0.25,grasp_slip:0.25,grasp_position_offset:0.25,grasp_orientation_mismatch:0.25" \
  --episodes 50 \
  --seed-start 3000
```

### 2. Collect Autonomous Pi0 Rollouts with Timeout Takeover (`train` seeds `[3000, 4000]`)

```bash
# Connect to OpenPi serve_policy.py WebSocket server (default ws://127.0.0.1:8000)
traj collect-rollout \
  --task PlugCharger-v1 \
  --split train \
  --episodes 50 \
  --seed-start 3000 \
  --policy-backend websocket \
  --ws-host 127.0.0.1 \
  --ws-port 8000

# Optional: pure rollout without planner takeover (--no-recovery)
traj collect-rollout \
  --task PlugCharger-v1 \
  --split train \
  --episodes 50 \
  --seed-start 3000 \
  --no-recovery
```

### 3. Evaluate on Held-Out Seeds (`eval` seeds `[5000, 6000]`)

```bash
# Standard nominal evaluation
traj eval \
  --task StackCube-v1 \
  --split eval \
  --episodes 50 \
  --seed-start 5000 \
  --policy-backend websocket

# Adversarial online perturbation evaluation (measures autonomous recovery rate)
traj eval \
  --task StackCube-v1 \
  --split eval \
  --inject-perturbation \
  --perturbation-mode open_gripper \
  --episodes 50 \
  --seed-start 5000 \
  --policy-backend websocket
```

### 4. Slice Failure Prefixes / TSER Recovery Suffixes & Export to OpenPi LeRobot

```bash
# Slice failure-recovery episodes into failure_prefix/ and recovery_suffix_reset/ (TSER)
traj slice \
  --input-dir data/rollout/StackCube-v1/pi0_single_arm/train/latest/recovery \
  --output-dir data/sliced/StackCube-v1

# Export mixed or sliced episodes to OpenPi single-arm LeRobot v2 dataset
traj export-lerobot \
  --input-dirs data/expert/StackCube-v1/clean/train data/sliced/StackCube-v1/recovery_suffix_reset \
  --repo-id local/pi0_stack_cube_rai \
  --output-dir lerobot_datasets/pi0_stack_cube_rai
```

### 5. Train RePO-VLA PAS-VF Value Estimator, Relabel Dataset & Visualize (`Rollout Video + Value Curve`)

```bash
# 1) Train Vision & Text Adapters + build task-relative C_ref on train [3000, 4000] successes
#    (--backbone vjepa2_clip on GPU server, or --backbone lightweight for instant CPU verification)
traj train-value \
  --train-dirs data/expert/StackCube-v1/clean/train data/expert/PlugCharger-v1/clean/train \
  --checkpoint-dir checkpoints/pas_vf \
  --backbone vjepa2_clip \
  --epochs 40

# 2) Run PAS-VF inference across collected trajectories & write learned pas_vf_progress + VCR value_label back into HDF5
traj infer-value \
  --checkpoint-dir checkpoints/pas_vf \
  --input-dirs data/rollout/StackCube-v1 \
  --report-path checkpoints/pas_vf/inference_report.json

# 3) Render synchronized Rollout+Value MP4 videos & Paper Fig. 4 keyframe-strip value curves
traj vis-value \
  --checkpoint-dir checkpoints/pas_vf \
  --input-paths \
      data/rollout/StackCube-v1/pi0_single_arm/train/latest \
      data/expert/StackCube-v1/perturbed/train \
  --output-dir outputs/value_vis
```

### 6. Two-Stage Pi0 Fine-Tuning (Stage I: RAI $\to$ Stage II: VCR)

Full details and troubleshooting are in [docs/PI0_TWO_STAGE_TRAINING.md](docs/PI0_TWO_STAGE_TRAINING.md).

```bash
# One-click two-stage training (inspect -> 32D (7,-1) delta norm_stats -> Stage I RAI -> Stage II VCR)
OPENPI_ROOT=/root/rl/openpi DATA_DIR=./data FINETUNE_MODE=lora bash scripts/run_pi0_two_stage.sh

# Serve trained Stage II VCR checkpoint over WebSocket with fixed high-value anchor v=1.0
/root/rl/openpi/.venv/bin/python -m traj.cli pi0-serve \
  --checkpoint-dir ./checkpoints/pi0_two_stage/pi0_traj_vcr_lora/stage2_vcr/15000 \
  --stage vcr --mode lora --port 8000 --value-token 1.0
```

---

## Documentation

- Architecture Decisions: [docs/decisions-traj.md](docs/decisions-traj.md)
- HDF5 / Metadata / Split-Point Spec: [docs/DATA_FORMAT.md](docs/DATA_FORMAT.md)
- Two-Stage Pi0 Training Guide (RAI + VCR): [docs/PI0_TWO_STAGE_TRAINING.md](docs/PI0_TWO_STAGE_TRAINING.md)
