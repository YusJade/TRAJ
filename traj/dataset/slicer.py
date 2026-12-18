"""Trajectory slicer for failure prefixes and RePO-VLA TSER reset recovery suffixes."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple
import numpy as np

from .hdf5_io import compute_vcr_value_labels, load_episode_hdf5, save_episode_hdf5


def discover_hdf5_files(input_dir: Path | str) -> List[Path]:
    root = Path(input_dir)
    if root.is_file():
        return [root]
    return sorted(root.rglob("episode*.hdf5"), key=lambda p: str(p))


def slice_single_recovery_episode(
    ep_data: Dict[str, Any],
) -> Tuple[Tuple[Dict[str, Any], Dict[str, Any]], Tuple[Dict[str, Any], Dict[str, Any]]]:
    """Split a `contains_recovery=True` episode at `recovery_start_frame` into:
      1. `(prefix_payload, prefix_attrs)`: `frames[0 : s]` (failure prefix, `v_t = 0.0`)
      2. `(suffix_payload, suffix_attrs)`: `frames[s : T]` (TSER reset recovery suffix, `t` reset to 0, `v_t = 1.0`)
    """
    attrs = dict(ep_data["attrs"])
    total = int(ep_data["qpos"].shape[0])
    split_idx = int(attrs.get("recovery_start_frame", -1))
    if not attrs.get("contains_recovery", False) or not (0 < split_idx < total):
        raise ValueError(
            f"Episode (seed={attrs.get('seed')}) is not sliceable: "
            f"contains_recovery={attrs.get('contains_recovery')}, recovery_start_frame={split_idx}, total={total}."
        )

    def _slice_arrays(lo: int, hi: int, cat: str) -> Dict[str, Any]:
        length = hi - lo
        sliced = {
            "qpos": ep_data["qpos"][lo:hi].copy(),
            "qvel": ep_data["qvel"][lo:hi].copy(),
            "joint_position": ep_data["joint_position"][lo:hi].copy(),
            "gripper_position": ep_data["gripper_position"][lo:hi].copy(),
            "ee_pose": ep_data["ee_pose"][lo:hi].copy(),
            "exterior_rgb": ep_data["exterior_rgb"][lo:hi].copy(),
            "wrist_rgb": ep_data["wrist_rgb"][lo:hi].copy(),
            "action": ep_data["action"][lo:hi].copy(),
            "phase": list(ep_data["phase"][lo:hi]),
            "error_stage_precise": ["error_active" if cat == "failure_prefix" else "recovery"] * length,
            "is_error_frame": np.full((length,), cat == "failure_prefix", dtype=np.bool_),
            "is_recovery_frame": np.full((length,), cat == "recovery_suffix_reset", dtype=np.bool_),
            "value_label": compute_vcr_value_labels(length, category=cat),
        }
        if "pas_vf_progress" in ep_data:
            sliced["pas_vf_progress"] = ep_data["pas_vf_progress"][lo:hi].copy()
        return sliced

    prefix_payload = _slice_arrays(0, split_idx, "failure_prefix")
    prefix_attrs = dict(attrs)
    prefix_attrs.update(
        {
            "category": "failure_prefix",
            "success": False,
            "contains_recovery": False,
            "recovery_success": False,
            "parent_episode_id": int(attrs.get("episode_id", -1)),
            "original_recovery_start_frame": split_idx,
            "recovery_start_frame": -1,
            "recovery_end_frame": -1,
            "rollout_frame_count": split_idx,
            "recovery_frame_count": 0,
            "total_frame_count": split_idx,
        }
    )

    suffix_len = total - split_idx
    suffix_payload = _slice_arrays(split_idx, total, "recovery_suffix_reset")
    suffix_attrs = dict(attrs)
    suffix_attrs.update(
        {
            "category": "recovery_suffix_reset",
            "success": bool(attrs.get("success", True)),
            # TSER serializes corrective suffix as an independent episode starting at t = 0
            "contains_recovery": False,
            "tser_episode_reset": True,
            "parent_episode_id": int(attrs.get("episode_id", -1)),
            "original_recovery_start_frame": split_idx,
            "error_onset_frame": -1,
            "error_detected_frame": -1,
            "recovery_start_frame": 0,
            "recovery_end_frame": suffix_len,
            "rollout_frame_count": 0,
            "recovery_frame_count": suffix_len,
            "total_frame_count": suffix_len,
        }
    )

    return (prefix_payload, prefix_attrs), (suffix_payload, suffix_attrs)


def slice_recovery_directory(
    input_dir: Path | str,
    output_dir: Path | str,
    export_prefix: bool = True,
    export_suffix: bool = True,
) -> Dict[str, Any]:
    """Batch-slice failure-recovery HDF5 episodes into `failure_prefix/` and `recovery_suffix_reset/`."""
    files = discover_hdf5_files(input_dir)
    out_root = Path(output_dir)
    prefix_root = out_root / "failure_prefix"
    suffix_root = out_root / "recovery_suffix_reset"

    sliced_count = 0
    skipped_count = 0
    manifest: List[Dict[str, Any]] = []

    for src_path in files:
        ep = load_episode_hdf5(src_path)
        attrs = ep["attrs"]
        total = int(ep["qpos"].shape[0])
        split_idx = int(attrs.get("recovery_start_frame", -1))
        if not attrs.get("contains_recovery", False) or not (0 < split_idx < total):
            skipped_count += 1
            continue

        (pref_data, pref_attrs), (suff_data, suff_attrs) = slice_single_recovery_episode(ep)
        idx = sliced_count
        record: Dict[str, Any] = {
            "source_hdf5": str(src_path),
            "seed": int(attrs.get("seed", -1)),
            "split_frame": split_idx,
            "total_frames": total,
            "prefix_frames": split_idx,
            "suffix_frames": total - split_idx,
        }

        if export_prefix:
            pref_attrs["episode_id"] = idx
            p_hdf5 = prefix_root / "data" / f"episode{idx}.hdf5"
            save_episode_hdf5(p_hdf5, pref_data, pref_attrs)
            p_meta = prefix_root / "metadata" / f"episode{idx}_metadata.json"
            p_meta.parent.mkdir(parents=True, exist_ok=True)
            with open(p_meta, "w", encoding="utf-8") as f:
                json.dump({"episode_summary": pref_attrs}, f, indent=2)
            record["prefix_hdf5"] = str(p_hdf5)

        if export_suffix:
            suff_attrs["episode_id"] = idx
            s_hdf5 = suffix_root / "data" / f"episode{idx}.hdf5"
            save_episode_hdf5(s_hdf5, suff_data, suff_attrs)
            s_meta = suffix_root / "metadata" / f"episode{idx}_metadata.json"
            s_meta.parent.mkdir(parents=True, exist_ok=True)
            with open(s_meta, "w", encoding="utf-8") as f:
                json.dump({"episode_summary": suff_attrs}, f, indent=2)
            record["suffix_hdf5"] = str(s_hdf5)

        manifest.append(record)
        sliced_count += 1

    out_root.mkdir(parents=True, exist_ok=True)
    summary = {
        "input_dir": str(input_dir),
        "output_dir": str(out_root),
        "sliced_episodes": sliced_count,
        "skipped_episodes": skipped_count,
        "episodes": manifest,
    }
    with open(out_root / "slice_manifest.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
