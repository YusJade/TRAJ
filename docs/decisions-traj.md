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
