"""Held-out evaluation runner on seeds [5000, 6000]: Nominal & Adversarial Perturbation Eval."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

from ..core.recorder import TrajectoryRecorder
from ..core.seed_manager import SeedManager
from ..envs.maniskill_env import canonical_task_id, create_env, load_task_config
from ..policy.base import SingleArmPolicy


def evaluate_policy(
    task: str,
    policy: SingleArmPolicy,
    split: str = "eval",
    num_episodes: int = 20,
    output_root: Path | str = "./eval_result",
    inject_perturbation: bool = False,
    perturbation_mode: str = "open_gripper",
    open_gripper_duration: int = 20,
    open_gripper_start_step: int = 12,
    open_gripper_max_events: int = 1,
    seed_start: Optional[int] = None,
    seed_end: Optional[int] = None,
    allow_train_seeds: bool = False,
    sim_backend: str = "auto",
    save_trajectories: bool = True,
    save_video: bool = True,
    run_tag: Optional[str] = None,
) -> Dict[str, Any]:
    """Evaluate a single-arm Pi0 policy strictly within the `eval` seed range `[5000, 6000]`.

    Supports two FRBench evaluation protocols:
      1. **Nominal (`inject_perturbation=False`)**: unperturbed closed-loop rollout success rate.
      2. **Adversarial / Injected Perturbation (`inject_perturbation=True`)**: transitions
         through `NOMINAL -> ERROR -> RECOVERY` phases by overriding the gripper/action command
         once object grasp is established (forcing an acute slip / premature release for
         `open_gripper_duration` steps) and measuring whether the policy autonomously recovers
         without external planner help.
    """
    if str(split).strip().lower() != "eval":
        raise ValueError("evaluate_policy requires split='eval' (seeds strictly in [5000, 6000]).")

    task_id = canonical_task_id(task)
    task_cfg = load_task_config(task_id)
    seed_mgr = SeedManager(
        split=("train" if allow_train_seeds else "eval"),
        seed_start=seed_start,
        seed_end=seed_end,
    )

    robot_cfg = task_cfg.get("robot", {})
    grip_open_val = float(robot_cfg.get("gripper_open", 0.04))
    video_fps = int(task_cfg.get("episode", {}).get("video_fps", 20))

    mode_label = f"adversarial_{perturbation_mode}" if inject_perturbation else "nominal"
    tag = run_tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = Path(output_root) / task_id / policy.name / mode_label / tag
    out_dir.mkdir(parents=True, exist_ok=True)

    env_split = "train" if allow_train_seeds else "eval"
    env = create_env(task_id=task_id, split=env_split, backend=sim_backend, config=task_cfg)
    policy.bind_env(env)

    episode_results: List[Dict[str, Any]] = []
    num_success = 0
    num_adverse_verified = 0
    num_autonomous_recovered = 0

    try:
        for ep_idx, seed in enumerate(seed_mgr.iter_seeds(allow_wrap=False)):
            if ep_idx >= num_episodes:
                break

            obs = env.reset(seed=seed)
            policy.reset()
            policy.set_instruction(env.instruction)

            recorder = (
                TrajectoryRecorder(
                    task_id=task_id,
                    split="eval",
                    seed=seed,
                    instruction=env.instruction,
                    source=f"eval_{mode_label}",
                    save_video=save_video,
                    video_fps=video_fps,
                )
                if save_trajectories
                else None
            )

            events_fired = 0
            remaining_forced_open = 0
            eval_phase = "NOMINAL"
            adverse_verified = False
            error_onset_frame = -1
            recovery_phase_frame = -1
            succ = False

            while env.step_count < env.max_steps:
                chunk = policy.infer_action_chunk(obs)
                exec_actions = np.asarray(chunk, dtype=np.float32)[: policy.action_horizon_exec]

                for raw_act in exec_actions:
                    if env.step_count >= env.max_steps:
                        break
                    act = raw_act.copy()

                    if inject_perturbation:
                        st = env.get_privileged_state()
                        # Trigger ERROR phase when policy has grasped target (or closed gripper after start_step)
                        if (
                            remaining_forced_open == 0
                            and events_fired < open_gripper_max_events
                            and env.step_count >= open_gripper_start_step
                            and (st["is_grasping_target"] or float(act[7]) <= 0.0)
                        ):
                            remaining_forced_open = max(1, int(open_gripper_duration))
                            events_fired += 1
                            eval_phase = "ERROR"
                            if error_onset_frame < 0:
                                error_onset_frame = env.step_count

                        if remaining_forced_open > 0:
                            if perturbation_mode == "position_jolt":
                                act[0] += 0.035
                                act[1] -= 0.035
                            act[7] = grip_open_val
                            remaining_forced_open -= 1
                            if remaining_forced_open == 0:
                                st_post = env.get_privileged_state()
                                adverse_verified = not st_post["is_grasping_target"]
                                eval_phase = "RECOVERY"
                                recovery_phase_frame = env.step_count + 1

                    obs_before = env.get_obs()
                    if recorder is not None:
                        rec_phase = (
                            "error_attempt"
                            if eval_phase == "ERROR"
                            else ("recovery_autonomous" if eval_phase == "RECOVERY" else "normal")
                        )
                        recorder.record_step(obs_before, act, phase=rec_phase)

                    obs, _, terminated, truncated, _ = env.step(act)
                    if env.is_success():
                        succ = True
                        break
                    if terminated or truncated:
                        break

                if succ:
                    break

            if succ:
                num_success += 1
            if adverse_verified:
                num_adverse_verified += 1
                if succ:
                    num_autonomous_recovered += 1

            hdf5_path_str = None
            if recorder is not None and recorder.num_frames > 0:
                outcome = recorder.finalize(
                    output_dir=out_dir,
                    episode_id=ep_idx,
                    category="rollout_success" if succ else "rollout_fail",
                    success=succ,
                    contains_perturbation=bool(events_fired > 0),
                    perturbation_type=perturbation_mode if events_fired > 0 else "",
                    contains_recovery=bool(adverse_verified and succ),
                    recovery_success=bool(adverse_verified and succ),
                    error_onset_frame=error_onset_frame,
                    error_detected_frame=recovery_phase_frame if adverse_verified else -1,
                    recovery_start_frame=recovery_phase_frame if adverse_verified else -1,
                    recovery_end_frame=recorder.num_frames if (adverse_verified and succ) else -1,
                )
                hdf5_path_str = outcome.hdf5_path

            episode_results.append(
                {
                    "episode_id": ep_idx,
                    "seed": seed,
                    "success": succ,
                    "events_fired": events_fired,
                    "adverse_state_verified": adverse_verified,
                    "error_onset_frame": error_onset_frame,
                    "recovery_phase_frame": recovery_phase_frame,
                    "steps": env.step_count,
                    "hdf5_path": hdf5_path_str,
                }
            )
    finally:
        env.close()

    total = len(episode_results)
    success_rate = (num_success / total) if total > 0 else 0.0
    cond_recovery_rate = (
        (num_autonomous_recovered / num_adverse_verified) if num_adverse_verified > 0 else 0.0
    )

    summary = {
        "task_id": task_id,
        "policy_name": policy.name,
        "split": "eval",
        "mode": mode_label,
        "total_episodes": total,
        "num_success": num_success,
        "success_rate": success_rate,
        "num_adverse_verified": num_adverse_verified,
        "num_autonomous_recovered": num_autonomous_recovered,
        "conditional_recovery_rate": cond_recovery_rate,
        "episodes": episode_results,
    }

    with open(out_dir / "eval_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    with open(out_dir / "_result.txt", "w", encoding="utf-8") as f:
        f.write(f"Task: {task_id}\nPolicy: {policy.name}\nMode: {mode_label}\n")
        f.write(f"Success Rate: {num_success}/{total} ({success_rate * 100:.1f}%)\n")
        if inject_perturbation:
            f.write(
                f"Verified Adverse Recovery Rate: {num_autonomous_recovered}/{num_adverse_verified} "
                f"({cond_recovery_rate * 100:.1f}%)\n"
            )

    return {
        "output_dir": str(out_dir),
        "summary": summary,
    }
