# TRAJ Data Format Specification

`TRAJ` follows the trajectory organization of RePO-VLA / `FR_Bench`, adapted for single-arm `Pi0` (`panda_wristcam`, `8D pd_joint_pos`) on ManiSkill3 (`StackCube-v1` and `PlugCharger-v1`).

---

## 1. Seed Partition Rules

| Split | Allowed Seed Range (Inclusive) | Usage |
| --- | --- | --- |
| `train` | `[3000, 4000]` | Clean expert demos, perturbed (E1–E4) expert demos, and training-set policy rollouts |
| `eval` | `[5000, 6000]` | Nominal policy evaluation, adversarial perturbation evaluation, and eval rollout recording |

Any seed outside the active split raises `SeedOutOfRangeError`.

---

## 2. Directory Layout

### 2.1 Expert Demonstrations (`traj collect-expert`)

```text
data/expert/{task}/{clean|perturbed}/{split}/
├── data/
│   └── episode{N}.hdf5
├── video/
│   └── episode{N}.mp4
├── metadata/
│   └── episode{N}_metadata.json
├── task_thresholds.json        # Auto-computed step/frame thresholds (p50, p90, p95, max) on clean runs
└── collection_stats.json
```

### 2.2 Policy Autonomous Rollouts (`traj collect-rollout`)

```text
data/rollout/{task}/{policy_name}/{split}/{timestamp}/
├── data/                       # Policy succeeded autonomously before timeout
│   └── episode{N}.hdf5
├── video/
│   └── episode{N}.mp4
├── metadata/
│   └── episode{N}_metadata.json
├── recovery/                   # Failure-recovery trajectories (policy prefix + planner recovery suffix)
│   ├── data/episode{N}.hdf5
│   ├── video/episode{N}.mp4
│   └── metadata/episode{N}_metadata.json
├── fail/                       # Pure failure trajectories (clean pre-recovery prefix or --no-recovery fail)
│   ├── data/episode{N}.hdf5
│   ├── video/episode{N}.mp4
│   └── metadata/episode{N}_metadata.json
└── rollout_stats.json
```

---

## 3. HDF5 Schema (`episode{N}.hdf5`)

Every HDF5 episode stores single-arm observations, 8D `qpos` actions, split-point attributes, and per-frame phase/value labels:

```text
episode{N}.hdf5
├── observations/
│   ├── qpos                        # float32 [T, 8]  (7 arm joints + 1 gripper position)
│   ├── qvel                        # float32 [T, 8]
│   ├── joint_position              # float32 [T, 7]  (OpenPi DROID compatible)
│   ├── gripper_position            # float32 [T, 1]  (OpenPi DROID compatible)
│   ├── ee_pose                     # float32 [T, 7]  ([x, y, z, qw, qx, qy, qz])
│   └── images/
│       ├── exterior_image_1_left   # uint8 [T, H, W, 3] (ManiSkill base_camera RGB)
│       └── wrist_image_left        # uint8 [T, H, W, 3] (ManiSkill hand_camera RGB)
├── action                          # float32 [T, 8]  (pd_joint_pos target command)
└── error_recovery/
    ├── phase                       # ascii [T] ("normal", "error_injected", "error_detected", "recovery", ...)
    ├── error_stage_precise         # ascii [T] ("pre_error", "error_active", "error_detected", "recovery", "normal")
    ├── is_error_frame              # bool [T]
    ├── is_recovery_frame           # bool [T]
    ├── pas_vf_progress             # float32 [T] (optional: learned PAS-VF continuous semantic progress V(tau_{0:t}) in [0, 1])
    └── value_label                 # float32 [T] (RePO-VLA VCR hindsight value v_t in [0, 1])
```

### Root HDF5 Attributes (`f.attrs`)

| Attribute | Type | Description |
| --- | --- | --- |
| `task_id` | `str` | `"StackCube-v1"` or `"PlugCharger-v1"` |
| `split` | `str` | `"train"` or `"eval"` |
| `seed` | `int` | Verified seed within `[3000, 4000]` or `[5000, 6000]` |
| `source` | `str` | `"expert_clean"`, `"expert_perturbed"`, or `"policy_rollout"` |
| `category` | `str` | `"expert_clean"`, `"expert_perturbed"`, `"rollout_success"`, `"rollout_fail"`, `"rollout_failure_recovery"` |
| `instruction` | `str` | Natural language task prompt |
| `success` | `bool` | Final episode task success |
| `contains_perturbation` | `bool` | Whether E1–E4 synthetic error was injected |
| `perturbation_type` | `str` | `""`, `"premature_close"`, `"grasp_slip"`, `"grasp_position_offset"`, or `"grasp_orientation_mismatch"` |
| `contains_recovery` | `bool` | Whether trajectory contains a planner recovery suffix |
| `recovery_success` | `bool` | Whether planner recovery succeeded |
| `error_onset_frame` | `int` | Frame index where perturbation begins (`-1` if none) |
| `error_detected_frame` | `int` | Frame index where failure was detected (`-1` if none) |
| `recovery_start_frame` | `int` | **Split point `t_rec`**: `frames[:t_rec]` is failure/drift prefix, `frames[t_rec:]` is recovery suffix (`-1` if no recovery) |
| `recovery_end_frame` | `int` | Frame index where recovery finishes (`-1` if no recovery) |
| `rollout_frame_count` | `int` | Prefix length before planner takeover (`T` for pure rollout, `t_rec` for failure-recovery) |
| `recovery_frame_count` | `int` | Suffix length (`T - t_rec` for failure-recovery, `0` otherwise) |
| `total_frame_count` | `int` | Total number of frames `T` |

---

## 4. Perturbation Taxonomy (E1–E4)

| Code | Name | Critical Hook Node | Control Override |
| --- | --- | --- | --- |
| **E1** | `premature_close` | `grasp` approach | Interpolates to `close_ratio` along pre-grasp -> grasp path and closes gripper early |
| **E2** | `grasp_slip` | `lift` ascent | Forces gripper open for `force_open_steps` early during upward lift to break contact |
| **E3** | `grasp_position_offset` | `grasp` target | Perturbs target grasp XYZ by radial XY offset `delta_p ~ U(d_min, d_max)` |
| **E4** | `grasp_orientation_mismatch` | `grasp` target | Applies non-symmetric yaw + pitch/roll tilt + lateral stabilizing shift `delta_p_lat` |

---

## 5. Slicing & RePO-VLA Value Labels (`traj slice`)

Given a failure-recovery trajectory with split index `s = recovery_start_frame`:
1. **Failure Prefix (`failure_prefix`)**: `frames[0 : s]` — adverse-state inducing behavior (`v_t = 0.0`).
2. **Recovery Suffix / TSER (`recovery_suffix_reset`)**: `frames[s : T]` serialized as a brand-new episode starting at `t = 0` (`D_rec^reset` for Stage-I RAI, `v_t = 1.0`).
3. **VCR Hindsight Value Labels (`value_label`)**:
   - Clean success & recovery suffix (`t >= s`): `v_t = 1.0`
   - Failure prefix before recovery (`t < s`): `v_t = 0.0`
   - Pure failure (`rollout_fail`): reliability decay `v_t = V_fail * (1 - t / T)^alpha` (`alpha = 3.0` by default).
