# TRAJ Architecture Decision Log

This document records the aligned design decisions for `TRAJ` (Pi0 single-arm trajectory collection & failure-recovery toolkit on ManiSkill3, adapted from RePO-VLA / FRBench).

## D1. Robot Embodiment, Cameras, and Control Space
- **Decision:** Use `panda_wristcam` with `pd_joint_pos` control (`8D qpos`: 7 arm joint angles + 1 gripper position) and dual RGB views (`base_camera` exterior + `hand_camera` wrist), while also storing 7D `ee_pose` in observations.
- **Rationale:** ManiSkill3's `panda` lacks a wrist camera; `panda_wristcam` provides both third-person and eye-in-hand views required by Pi0 single-arm (`droid_policy`: `exterior_image_1_left`, `wrist_image_left`, `joint_position[7]`, `gripper_position[1]`), and matches `mplib` native joint-space trajectories and FRBench's `qpos` pipeline.

## D2. Storage Format and Downstream Pi0 / RePO-VLA Tooling
- **Decision:** Store raw episodes in FRBench-compatible `data/episode{N}.hdf5` + `video/episode{N}.mp4` + `metadata/episode{N}_metadata.json` + `collection_stats.json`, and ship built-in slicing & export tools (`traj slice` for failure prefix, TSER reset recovery suffix episodes, and VCR hindsight value labels; `traj export-lerobot` for OpenPi single-arm LeRobot v2 datasets).
- **Rationale:** Preserves full per-frame recovery provenance while making Stage-I RAI (`TSER`) and Stage-II VCR (`PAS-VF` / hindsight value conditioning) ready out of the box.

## D3. Perturbed Expert Demonstration Filtering
- **Decision:** Under perturbed expert collection (E1–E4 synthetic injection), strictly retain only episodes where (1) the injected perturbation induces a verified physical failure (`error_detected`), (2) the hierarchical planner executes recovery (`recovery_start_frame` recorded), and (3) the task ultimately succeeds (`end_status == "recovered"` and `task_success == True`). Lucky non-failures or failed recoveries are retried/filtered out by default (with `--keep-all-attempts` available for debugging).
- **Rationale:** Directly matches RePO-VLA Table 8 verified failure-recovery filtering and avoids polluting perturbed expert demonstrations with unperturbed nominal lucky grasps or unresolved failures.

## D4. Policy Autonomous Rollout Outcomes & Timeout Takeover
- **Decision:** Default rollout runs closed-loop policy execution with automatic timeout detection (`t > T_max`, loaded from nominal expert `p95`/`max` statistics or CLI override):
  - Succeeds before `T_max` -> saved under `data/` (**success trajectory**).
  - Exceeds `T_max` without success -> freeze pre-recovery buffer and invoke in-place state-aware recovery planner:
    - Planner recovery succeeds -> save merged `rollout_prefix + recovery_suffix` under `recovery/` with `recovery_start_frame` (**failure-recovery trajectory**).
    - Planner recovery fails -> discard failed recovery actions and save frozen pre-recovery trajectory under `fail/` (**pure failure trajectory**).
  - Also support `--no-recovery` to directly save full-horizon pure failure trajectories when no planner intervention is desired.
- **Rationale:** Eliminates FRBench's blind spot where non-triggered failures were dropped, covering all three policy rollout categories cleanly.

## D5. Pi0 Single-Arm Inference Backends
- **Decision:** Default to OpenPi WebSocket client (`ws://host:port`, msgpack over WebSocket compatible with `openpi-client`, optional `value_token: 1.0`), plus optional local in-process `openpi` loader and built-in scripted/noisy policies for checkpoint-free end-to-end testing.
- **Rationale:** Decouples ManiSkill3 (`PyTorch` + `SAPIEN`) from OpenPi (`JAX` + `Flax`) environments on GPU servers while enabling standalone verification.

## D6. Hard Seed Isolation & Dual Evaluation Modes
- **Decision:** Enforce strict split boundaries in `SeedManager`: `--split train` permits only seeds in `[3000, 4000]`, and `--split eval` permits only seeds in `[5000, 6000]` (raising `SeedOutOfRangeError` on any violation). Support pairing multiple E1–E4 variants per train seed. Evaluation supports both **Nominal Eval** and **Online Perturbation Injection Eval** (forced gripper-open / E1–E4 disturbances during policy rollout).
- **Rationale:** Guarantees zero train/eval scene leakage and reproduces FRBench phase-based nominal vs. adversarial recovery evaluation.

## D7. Task-Specific E1–E4 Physics & Live State-Aware Recovery
- **Decision:** Remove FRBench's symmetric-object skip for E4 (`grasp_orientation_mismatch`): on `StackCube-v1`, apply a non-symmetric yaw (`32°–52°`) + pitch/roll tilt (`16°–28°`) + lateral stabilizing shift so parallel-jaw fingers reliably misgrasp/slip on cube corners. For `PlugCharger-v1` in-place recovery, inspect live `T_obj_to_tcp`: if stably grasped within tilt tolerance, align plug directly to receptacle using live in-hand transform; otherwise open gripper, retreat safely, re-grasp from live pose, and insert.
- **Rationale:** Ensures all four error families (E1–E4) produce realistic physical breakdowns on both tasks and maximizes in-place recovery success from arbitrary policy drift states.

## D8. PAS-VF Frozen Dual-Tower & Pluggable Backbones
- **Decision:** Implement RePO-VLA's frozen dual-tower Value Estimation Architecture (`VisionAdapter` $f_\theta$ + `TextAdapter` $g_\phi$ projecting into L2-normalized semantic space $Z$) with three pluggable frozen backbones: `vjepa2_clip` (HuggingFace V-JEPA 2 + CLIP, paper default), `clip_only` (CLIP ViT + CLIP Text, low-VRAM), and `lightweight` (zero-download spatiotemporal visual + semantic hash encoder), supporting dual-camera (`exterior` + `wrist`) feature fusion and disk caching, plus dual PyTorch / analytical-NumPy AdamW training backends sharing a unified `.npz` checkpoint format.
- **Rationale:** Preserves 1-to-1 fidelity with RePO-VLA Section 3.2 on GPU servers while allowing full adapter training, inference, and visualization verification in offline/CPU environments.

## D9. Prefix Resampling, Task-Relative $C_{ref}$, and Hindsight Relabeling
- **Decision:** Uniformly resample $K=16$ frames across each prefix $\tau_{0:t}$ (left-padding frame 0 when $t < K$). Construct reference cluster $\mathcal{C}_{ref}$ exclusively from completed terminal embeddings $\{z_{T_\tau}^v\}$ of successful training trajectories, grouped by `task_id` / `instruction` (with optional K-Means centroids). Inference outputs both frame-level semantic progress $V(\tau_{0:t}) = \text{clip}(\max_{z \in \mathcal{C}_{ref}} \text{CosSim}(z_t^v, z), 0, 1)$ and learned VCR hindsight labels $\hat{v}_t$ (replacing constant `v_fail_base` with learned $V(\tau_{fail})(1 - t/T)^3$ and writing `pas_vf_progress` + `value_label` back into HDF5/LeRobot datasets).
- **Rationale:** Prevents false `1.0` matches between early failure frames and early nominal prefixes, guarantees task-relative semantic scoring, and closes the loop between PAS-VF and VCR policy training.

## D10. Synchronized Video + Paper Fig. 4 Value Landscape Visualization
- **Decision:** Output both (1) synchronized MP4 videos (`exterior | wrist` top views with live phase/value HUD + animated shaded-phase bottom value plot with moving cursor) and (2) RePO-VLA Fig. 4 style high-resolution static plots (phase-grouped keyframe filmstrip on top + shaded normal/error/recovery value landscape below) plus multi-trajectory (success vs. pure failure vs. failure-recovery) comparison figures.
- **Rationale:** Enables both frame-accurate dynamic diagnosis of drift/recovery transitions and publication-ready static visual analysis.

## D11. Two-Stage RePO-VLA Pi0 Fine-Tuning Architecture (RAI -> VCR)
- **Decision:** Package the two-stage Pi0 training pipeline inside `TRAJ` (`traj/pi0_training/` + `patches/openpi_repo_vla.patch` + `docs/PI0_TWO_STAGE_TRAINING.md`) with both LoRA (default, 1x 24–48GB GPU) and Full FSDP (multi-GPU 80GB) presets:
  - **Dataset Construction (`TrajPi0Dataset`)**: Streams directly from PAS-VF-labeled HDF5s with lazy per-frame image reads. Stage I (RAI) combines clean successes with on-the-fly TSER recovery suffixes (`[recovery_start_frame : T]` from both `expert_perturbed` and `rollout_failure_recovery`, dropping all failure prefixes and `rollout_fail`) weighted by Eq. (1) `rai_lambda`. Stage II (VCR) loads Stage I's checkpoint and trains on full un-sliced mixed trajectories conditioned on unnormalized `value_label` $\hat{v}_t \in [0, 1]$.
  - **Model & Action Space (`ValueConditionedPi0` + `TrajDroidValueInputs`)**: Injects `e_val = MLP_val(posemb_sincos(v_t))` into `Pi0.embed_prefix` (`ar_mask=False`, cached in inference `kv_cache`), fixes 32D action padding, uses `(7, -1)` delta joint transforms, extends `CheckpointWeightLoader` `missing_regex` to `".*lora.*|.*value_.*"`, and anchors deployment inference to fixed `v = 1.0`.
- **Rationale:** Eliminates duplicate multi-GB dataset conversions and `lerobot` version incompatibilities while faithfully implementing RePO-VLA Equations (1) and (5) on top of upstream `Physical-Intelligence/openpi`.
