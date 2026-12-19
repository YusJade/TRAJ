"""Collector for clean and E1-E4 perturbed expert demonstrations."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any, Dict, List, Optional

from ..core.recorder import TrajectoryRecorder
from ..core.seed_manager import SeedExhaustedError, SeedManager
from ..core.stats import compute_and_save_task_thresholds, write_collection_stats
from ..core.types import EpisodeOutcome
from ..envs.maniskill_env import canonical_task_id, create_env, load_task_config
from ..injectors.base import InterceptionController, build_injectors_from_spec
from ..planners import create_planner

logger = logging.getLogger(__name__)


def collect_expert_trajectories(
    task: str,
    split: str = "train",
    mode: str = "clean",
    num_episodes: int = 10,
    output_root: Path | str = "./data",
    error_types: str = "all",
    seed_start: Optional[int] = None,
    seed_end: Optional[int] = None,
    sim_backend: str = "auto",
    save_video: Optional[bool] = None,
    keep_all_attempts: bool = False,
    start_episode_id: int = 0,
) -> Dict[str, Any]:
    """Collect clean or E1-E4 perturbed expert trajectories within strict seed bounds.

    - `mode="clean"`: unperturbed motion-planner trajectories; only `success == True` kept;
      auto-saves `task_thresholds.json` (`p50`, `p90`, `p95`, `max`).
    - `mode="perturbed"`: hooks planner execution nodes to inject E1-E4 perturbations;
      by default (`keep_all_attempts=False`), strictly retains ONLY verified recovered
      successes (`error_detected_frame >= 0`, `end_status == "recovered"`, `success == True`),
      matching RePO-VLA's filtered failure-recovery expert dataset.
    """
    mode_key = str(mode).strip().lower()
    if mode_key not in ("clean", "perturbed"):
        raise ValueError(f"Unsupported expert collection mode '{mode}'. Use 'clean' or 'perturbed'.")

    task_id = canonical_task_id(task)
    task_cfg = load_task_config(task_id)
    seed_mgr = SeedManager(split=split, seed_start=seed_start, seed_end=seed_end)

    ep_cfg = task_cfg.get("episode", {})
    do_video = bool(ep_cfg.get("save_video", True)) if save_video is None else bool(save_video)
    video_fps = int(ep_cfg.get("video_fps", 20))

    out_dir = Path(output_root) / "expert" / task_id / mode_key / seed_mgr.split
    out_dir.mkdir(parents=True, exist_ok=True)

    env = create_env(task_id=task_id, split=seed_mgr.split, backend=sim_backend, config=task_cfg)
    planner = create_planner(env)

    saved_outcomes: List[EpisodeOutcome] = []
    attempt_stats = {
        "total_attempts": 0,
        "saved_episodes": 0,
        "filtered_no_failure": 0,
        "filtered_recovery_failed": 0,
        "filtered_plan_failed": 0,
        "by_error_type": {},
    }

    try:
        if mode_key == "clean":
            for seed in seed_mgr.iter_seeds(allow_wrap=False):
                if len(saved_outcomes) >= num_episodes:
                    break
                attempt_stats["total_attempts"] += 1
                env.reset(seed=seed)
                recorder = TrajectoryRecorder(
                    task_id=task_id,
                    split=seed_mgr.split,
                    seed=seed,
                    instruction=env.instruction,
                    source="expert_clean",
                    save_video=do_video,
                    video_fps=video_fps,
                )
                succ, _ = planner.run_expert_episode(recorder=recorder, interceptor=None)
                if not succ or recorder.num_frames == 0:
                    attempt_stats["filtered_plan_failed"] += 1
                    continue

                ep_id = start_episode_id + len(saved_outcomes)
                outcome = recorder.finalize(
                    output_dir=out_dir,
                    episode_id=ep_id,
                    category="expert_clean",
                    success=True,
                    contains_perturbation=False,
                    contains_recovery=False,
                )
                saved_outcomes.append(outcome)
                print(
                    f"[progress] {mode_key} saved {len(saved_outcomes)}/{num_episodes} "
                    f"seed={seed} ep={ep_id}",
                    flush=True,
                )
                attempt_stats["saved_episodes"] += 1
        else:
            injector_map = build_injectors_from_spec(error_types, task_config=task_cfg)
            active_names = [name for name, (_, w) in injector_map.items() if w > 0.0]
            if not active_names:
                active_names = list(injector_map.keys())
            for name in active_names:
                attempt_stats["by_error_type"][name] = {"attempts": 0, "saved": 0}

            for seed, err_name, cycle_idx in seed_mgr.iter_seed_variants(active_names, max_cycles=8):
                if len(saved_outcomes) >= num_episodes:
                    break
                attempt_stats["total_attempts"] += 1
                attempt_stats["by_error_type"][err_name]["attempts"] += 1

                injector, _ = injector_map[err_name]
                rng_seed = int(seed) * 97 + cycle_idx * 1009 + active_names.index(err_name) * 37
                controller = InterceptionController(injector=injector, rng_seed=rng_seed)

                env.reset(seed=seed)
                recorder = TrajectoryRecorder(
                    task_id=task_id,
                    split=seed_mgr.split,
                    seed=seed,
                    instruction=env.instruction,
                    source="expert_perturbed",
                    save_video=do_video,
                    video_fps=video_fps,
                )
                succ, attempt = planner.run_expert_episode(recorder=recorder, interceptor=controller)
                if attempt is None or recorder.num_frames == 0:
                    attempt_stats["filtered_plan_failed"] += 1
                    continue

                verified_recovered = (
                    attempt.error_detected_frame >= 0
                    and attempt.recovery_start_frame >= 0
                    and attempt.end_status == "recovered"
                    and succ
                )
                if not verified_recovered and not keep_all_attempts:
                    if attempt.end_status == "no_failure":
                        attempt_stats["filtered_no_failure"] += 1
                    else:
                        attempt_stats["filtered_recovery_failed"] += 1
                    continue

                ep_id = start_episode_id + len(saved_outcomes)
                outcome = recorder.finalize(
                    output_dir=out_dir,
                    episode_id=ep_id,
                    category="expert_perturbed",
                    success=bool(succ),
                    contains_perturbation=True,
                    perturbation_type=attempt.injector,
                    contains_recovery=bool(attempt.recovery_start_frame >= 0),
                    recovery_success=bool(attempt.end_status == "recovered" and succ),
                    error_onset_frame=attempt.error_onset_frame,
                    error_detected_frame=attempt.error_detected_frame,
                    recovery_start_frame=attempt.recovery_start_frame,
                    recovery_end_frame=attempt.recovery_end_frame,
                    extra_metadata={"cycle_idx": cycle_idx, "error_params": attempt.parameters},
                )
                saved_outcomes.append(outcome)
                print(
                    f"[progress] {mode_key} saved {len(saved_outcomes)}/{num_episodes} "
                    f"seed={seed} ep={ep_id}",
                    flush=True,
                )
                attempt_stats["saved_episodes"] += 1
                attempt_stats["by_error_type"][err_name]["saved"] += 1
    finally:
        env.close()

    if len(saved_outcomes) < num_episodes:
        raise SeedExhaustedError(
            f"Requested {num_episodes} episodes for {task_id} ({mode_key}, split={seed_mgr.split}), "
            f"but only {len(saved_outcomes)} episodes met acceptance criteria before candidate seeds exhausted."
        )

    threshold_info = None
    if mode_key == "clean" and saved_outcomes:
        threshold_info = compute_and_save_task_thresholds(
            frame_counts=[o.total_frames for o in saved_outcomes],
            output_path=out_dir / "task_thresholds.json",
            task_id=task_id,
        )

    stats_payload = write_collection_stats(
        stats_path=out_dir / "collection_stats.json",
        task_id=task_id,
        split=seed_mgr.split,
        episodes=[o.to_summary_dict() for o in saved_outcomes],
        extra={
            "mode": mode_key,
            "attempt_stats": attempt_stats,
            "task_thresholds": threshold_info,
        },
    )
    return {
        "output_dir": str(out_dir),
        "outcomes": saved_outcomes,
        "stats": stats_payload,
    }
