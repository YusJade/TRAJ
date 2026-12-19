"""Autonomous Pi0 policy rollout collector with timeout detection and in-place planner recovery."""

from __future__ import annotations

from datetime import datetime
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

from ..core.recorder import TrajectoryRecorder
from ..core.seed_manager import SeedManager
from ..core.stats import load_task_timeout_threshold
from ..core.types import AttemptRecord, EpisodeOutcome
from ..envs.maniskill_env import canonical_task_id, create_env, load_task_config
from ..planners import create_planner
from ..policy.base import SingleArmPolicy, load_policy_config


def collect_policy_rollouts(
    task: str,
    policy: SingleArmPolicy,
    split: str = "train",
    num_episodes: int = 10,
    output_root: Path | str = "./data",
    enable_recovery: bool = True,
    timeout_threshold: Optional[int] = None,
    threshold_file: Optional[Path | str] = None,
    threshold_stat: str = "p95",
    planning_hold_frames: Optional[int] = None,
    seed_start: Optional[int] = None,
    seed_end: Optional[int] = None,
    sim_backend: str = "auto",
    save_video: Optional[bool] = None,
    run_tag: Optional[str] = None,
) -> Dict[str, Any]:
    """Run closed-loop policy rollouts and partition saved episodes into three categories:

    1. **Success (`data/`)**: Policy completes the task autonomously before `T_max`.
    2. **Failure-Recovery (`recovery/`)**: Policy stalls/fails (`t >= T_max`), planner takes over
       in-place and succeeds. Saved with exact split point `recovery_start_frame` so
       `frames[:recovery_start_frame]` is the failure prefix and `frames[recovery_start_frame:]`
       is the corrective recovery suffix.
    3. **Pure Failure (`fail/`)**:
       - Under `enable_recovery=True`: timeout triggered planner takeover, but recovery failed ->
         failed recovery segment is dropped via pre-recovery snapshot restore, keeping only the
         clean policy failure prefix. (Also covers unrecoverable early drop before `max_steps`.)
       - Under `enable_recovery=False` (`--no-recovery`): full-horizon failed rollout saved directly.
    """
    task_id = canonical_task_id(task)
    task_cfg = load_task_config(task_id)
    pol_cfg = load_policy_config()
    seed_mgr = SeedManager(split=split, seed_start=seed_start, seed_end=seed_end)

    t_max = load_task_timeout_threshold(
        task_id=task_id,
        task_config=task_cfg,
        explicit_threshold=timeout_threshold,
        threshold_file=Path(threshold_file) if threshold_file else None,
        search_root=Path(output_root),
        stat_key=threshold_stat,
    )
    hold_frames = (
        int(planning_hold_frames)
        if planning_hold_frames is not None
        else int(pol_cfg.get("rollout_recovery", {}).get("planning_hold_frames", 4))
    )

    ep_cfg = task_cfg.get("episode", {})
    do_video = bool(ep_cfg.get("save_video", True)) if save_video is None else bool(save_video)
    video_fps = int(ep_cfg.get("video_fps", 20))

    tag = run_tag or datetime.now().strftime("%Y%m%d_%H%M%S")
    base_out = Path(output_root) / "rollout" / task_id / policy.name / seed_mgr.split / tag
    success_dir = base_out
    recovery_dir = base_out / "recovery"
    fail_dir = base_out / "fail"
    base_out.mkdir(parents=True, exist_ok=True)

    env = create_env(task_id=task_id, split=seed_mgr.split, backend=sim_backend, config=task_cfg)
    planner = create_planner(env)
    policy.bind_env(env)

    outcomes: List[EpisodeOutcome] = []
    counts = {
        "rollout_success": 0,
        "rollout_failure_recovery": 0,
        "rollout_fail": 0,
    }

    try:
        for ep_idx, seed in enumerate(seed_mgr.iter_seeds(allow_wrap=False)):
            if ep_idx >= num_episodes:
                break

            obs = env.reset(seed=seed)
            policy.reset()
            policy.set_instruction(env.instruction)

            recorder = TrajectoryRecorder(
                task_id=task_id,
                split=seed_mgr.split,
                seed=seed,
                instruction=env.instruction,
                source="policy_rollout",
                save_video=do_video,
                video_fps=video_fps,
            )

            direct_success = False
            recovery_triggered = False
            recovery_succeeded = False
            split_frame = -1

            while env.step_count < env.max_steps:
                chunk = policy.infer_action_chunk(obs)
                exec_actions = np.asarray(chunk, dtype=np.float32)[: policy.action_horizon_exec]

                for act in exec_actions:
                    if env.step_count >= env.max_steps:
                        break
                    obs_before = env.get_obs()
                    recorder.record_step(obs_before, act, phase="normal")
                    obs, _, terminated, truncated, _ = env.step(act)

                    if env.is_success():
                        direct_success = True
                        break

                    if enable_recovery and (not recovery_triggered) and env.step_count >= t_max:
                        recovery_triggered = True
                        break

                    if terminated or truncated:
                        break

                if direct_success:
                    break

                if recovery_triggered:
                    # Handoff stabilization frames before freezing pre-recovery cache
                    if hold_frames > 0 and env.step_count < env.max_steps:
                        planner.hold_stabilization_frames(
                            num_frames=min(hold_frames, env.max_steps - env.step_count),
                            recorder=recorder,
                            phase="error_detected",
                        )

                    split_frame = recorder.num_frames
                    frozen_pre_recovery = recorder.freeze_snapshot()

                    attempt = AttemptRecord(
                        attempt_id=1,
                        injector="policy_timeout",
                        inject_decision_frame=0,
                        error_onset_frame=0,
                        error_detected_frame=max(0, split_frame - 1),
                        recovery_start_frame=split_frame,
                        onset_reason=f"timeout_t>={t_max}",
                        parameters={"timeout_threshold": t_max},
                    )
                    recovered = planner.recover_from_current_state(
                        recorder=recorder, phase_prefix="recovery", safe_retract=True
                    )
                    recovery_succeeded = bool(recovered and env.is_success())

                    if recovery_succeeded:
                        attempt.recovery_end_frame = recorder.num_frames
                        attempt.end_status = "recovered"
                        recorder.attempts.append(attempt)
                    else:
                        # Drop failed recovery actions; keep ONLY clean pre-recovery policy rollout!
                        recorder.restore_snapshot(frozen_pre_recovery)
                        attempt.recovery_start_frame = recorder.num_frames
                        attempt.recovery_end_frame = recorder.num_frames
                        attempt.end_status = "recovery_failed"
                        recorder.attempts.append(attempt)
                    break

            if direct_success:
                outcome = recorder.finalize(
                    output_dir=success_dir,
                    episode_id=ep_idx,
                    category="rollout_success",
                    success=True,
                    contains_perturbation=False,
                    contains_recovery=False,
                    recovery_success=False,
                )
                counts["rollout_success"] += 1
            elif recovery_triggered and recovery_succeeded:
                outcome = recorder.finalize(
                    output_dir=recovery_dir,
                    episode_id=ep_idx,
                    category="rollout_failure_recovery",
                    success=True,
                    contains_perturbation=False,
                    contains_recovery=True,
                    recovery_success=True,
                    error_onset_frame=0,
                    error_detected_frame=max(0, split_frame - 1),
                    recovery_start_frame=split_frame,
                    recovery_end_frame=recorder.num_frames,
                    extra_metadata={"timeout_threshold": t_max},
                )
                counts["rollout_failure_recovery"] += 1
            else:
                # Pure failure (either --no-recovery, or recovery failed and pre-recovery prefix restored)
                clean_len = recorder.num_frames
                outcome = recorder.finalize(
                    output_dir=fail_dir,
                    episode_id=ep_idx,
                    category="rollout_fail",
                    success=False,
                    contains_perturbation=False,
                    contains_recovery=False,
                    recovery_success=False,
                    error_onset_frame=0,
                    error_detected_frame=max(0, clean_len - 1),
                    recovery_start_frame=-1,
                    recovery_end_frame=-1,
                    extra_metadata={
                        "timeout_threshold": t_max,
                        "recovery_attempted": recovery_triggered,
                    },
                )
                counts["rollout_fail"] += 1

            outcomes.append(outcome)
            print(
                f"[progress] rollout saved {len(outcomes)}/{num_episodes} seed={seed} "
                f"counts={counts}",
                flush=True,
            )
    finally:
        env.close()

    total = len(outcomes)
    stats_doc = {
        "task_id": task_id,
        "policy_name": policy.name,
        "split": seed_mgr.split,
        "enable_recovery": enable_recovery,
        "timeout_threshold": t_max,
        "total_episodes": total,
        "counts": counts,
        "autonomous_success_rate": (counts["rollout_success"] / total) if total > 0 else 0.0,
        "overall_success_with_recovery_rate": (
            (counts["rollout_success"] + counts["rollout_failure_recovery"]) / total
        )
        if total > 0
        else 0.0,
        "recovery_takeover_success_rate": (
            counts["rollout_failure_recovery"]
            / (counts["rollout_failure_recovery"] + (counts["rollout_fail"] if enable_recovery else 0))
        )
        if (enable_recovery and (counts["rollout_failure_recovery"] + counts["rollout_fail"]) > 0)
        else 0.0,
        "episodes": [o.to_summary_dict() for o in outcomes],
    }
    with open(base_out / "rollout_stats.json", "w", encoding="utf-8") as f:
        json.dump(stats_doc, f, indent=2)

    return {
        "output_dir": str(base_out),
        "outcomes": outcomes,
        "stats": stats_doc,
    }
