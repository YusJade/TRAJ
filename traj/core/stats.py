"""Task horizon threshold statistics and collection_stats.json management."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np


def compute_and_save_task_thresholds(
    frame_counts: List[int],
    output_path: Path,
    task_id: str,
) -> Dict[str, Any]:
    """Compute nominal episode duration quantiles (p50, p90, p95, max) for timeout detection."""
    if not frame_counts:
        raise ValueError("Cannot compute thresholds from empty frame_counts.")
    arr = np.asarray(frame_counts, dtype=np.float64)
    stats = {
        "task_id": task_id,
        "count": int(arr.size),
        "min": int(np.min(arr)),
        "mean": float(np.mean(arr)),
        "p50": int(np.ceil(np.percentile(arr, 50))),
        "p90": int(np.ceil(np.percentile(arr, 90))),
        "p95": int(np.ceil(np.percentile(arr, 95))),
        "max": int(np.max(arr)),
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    return stats


def load_task_timeout_threshold(
    task_id: str,
    task_config: Dict[str, Any],
    explicit_threshold: Optional[int] = None,
    threshold_file: Optional[Path] = None,
    search_root: Optional[Path] = None,
    stat_key: str = "p95",
) -> int:
    """Resolve timeout threshold T_max for autonomous failure detection.

    Priority:
      1. `explicit_threshold` if provided (> 0)
      2. `threshold_file` if provided and exists
      3. `search_root / expert / {task_id} / clean / train / task_thresholds.json`
      4. `task_config["episode"]["default_timeout_threshold"]`
    """
    if explicit_threshold is not None and int(explicit_threshold) > 0:
        return int(explicit_threshold)

    candidates: List[Path] = []
    if threshold_file is not None:
        candidates.append(Path(threshold_file))
    if search_root is not None:
        candidates.append(Path(search_root) / "expert" / task_id / "clean" / "train" / "task_thresholds.json")
        alias = task_config.get("task_alias")
        if alias:
            candidates.append(Path(search_root) / "expert" / str(alias) / "clean" / "train" / "task_thresholds.json")

    for candidate in candidates:
        if candidate.is_file():
            with open(candidate, "r", encoding="utf-8") as f:
                data = json.load(f)
            if stat_key in data:
                return int(data[stat_key])
            if "max" in data:
                return int(data["max"])

    return int(task_config.get("episode", {}).get("default_timeout_threshold", 150))


def write_collection_stats(
    stats_path: Path,
    task_id: str,
    split: str,
    episodes: List[Dict[str, Any]],
    extra: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Write or merge episode summaries into collection_stats.json (FRBench format)."""
    existing_by_id: Dict[int, Dict[str, Any]] = {}
    if stats_path.is_file():
        try:
            with open(stats_path, "r", encoding="utf-8") as f:
                prev = json.load(f)
            for ep in prev.get("episodes", []):
                existing_by_id[int(ep["episode_id"])] = ep
        except Exception:
            existing_by_id = {}

    for ep in episodes:
        existing_by_id[int(ep["episode_id"])] = ep

    merged = [existing_by_id[k] for k in sorted(existing_by_id.keys())]
    total = len(merged)
    succ = sum(1 for e in merged if e.get("success"))
    pert = sum(1 for e in merged if e.get("contains_perturbation"))
    rec = sum(1 for e in merged if e.get("contains_recovery") and e.get("recovery_success"))

    payload: Dict[str, Any] = {
        "task_id": task_id,
        "split": split,
        "total_episodes": total,
        "successful_episodes": succ,
        "error_injected_episodes": pert,
        "error_recovery_episodes": rec,
        "success_rate": (succ / total) if total > 0 else 0.0,
        "error_recovery_rate": (rec / pert) if pert > 0 else 0.0,
        "episodes": merged,
    }
    if extra:
        payload.update(extra)

    stats_path.parent.mkdir(parents=True, exist_ok=True)
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    return payload
