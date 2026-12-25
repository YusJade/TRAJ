"""Export TRAJ episodes to OpenPi or SmolVLA single-arm LeRobot v2 compatible dataset + stats."""

from __future__ import annotations

import io
import json
from pathlib import Path
import time
from typing import Any, Dict, List, Optional, Sequence
import numpy as np

from ..core.types import build_ee_rot6d_state
from .hdf5_io import load_episode_hdf5
from .slicer import discover_hdf5_files


def _encode_png_bytes(rgb: np.ndarray) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(buf, format="PNG", compress_level=1)
    return buf.getvalue()


def _compute_norm_stats(states: np.ndarray, actions: np.ndarray) -> Dict[str, Any]:
    """Compute OpenPi-compatible z-score & quantile normalization statistics."""

    def _stats_for(arr: np.ndarray) -> Dict[str, Any]:
        return {
            "mean": np.mean(arr, axis=0).astype(np.float64).tolist(),
            "std": np.maximum(np.std(arr, axis=0), 1e-6).astype(np.float64).tolist(),
            "min": np.min(arr, axis=0).astype(np.float64).tolist(),
            "max": np.max(arr, axis=0).astype(np.float64).tolist(),
            "q01": np.quantile(arr, 0.01, axis=0).astype(np.float64).tolist(),
            "q99": np.quantile(arr, 0.99, axis=0).astype(np.float64).tolist(),
        }

    return {
        "norm_stats": {
            "state": _stats_for(states),
            "actions": _stats_for(actions),
        }
    }


def _select_episode_slice(
    attrs: Dict[str, Any],
    total_len: int,
    stage: Optional[str],
    require_pas_vf_labels: bool = False,
) -> Optional[tuple[int, int, str]]:
    """Return `(slice_lo, slice_hi, reason)` or `None` if episode is filtered out."""
    if total_len <= 0:
        return None
    if stage is None:
        return 0, total_len, "all"

    st = str(stage).strip().lower()
    cat = str(attrs.get("category", "")).lower()
    succ = bool(attrs.get("success", False))
    contains_rec = bool(attrs.get("contains_recovery", False))
    rec_start = int(attrs.get("recovery_start_frame", -1))
    pas_labeled = bool(attrs.get("pas_vf_labeled", False))

    if st == "clean":
        if succ and (not contains_rec) and cat in ("expert_clean", "rollout_success", ""):
            return 0, total_len, "clean"
        return None

    if st == "rai":
        if cat in ("rollout_fail", "failure_prefix") or not succ:
            return None
        if cat == "recovery_suffix_reset" or bool(attrs.get("tser_episode_reset", False)):
            return 0, total_len, "rai_reset_suffix"
        if cat in ("expert_perturbed", "rollout_failure_recovery") or contains_rec:
            if 0 <= rec_start < total_len:
                return rec_start, total_len, "rai_tser_suffix"
            return None
        return 0, total_len, "rai_clean"

    if st == "vcr":
        if require_pas_vf_labels and (not pas_labeled) and cat == "rollout_fail":
            raise ValueError(
                f"Stage II VCR export requires PAS-VF labeled trajectories (`traj infer-value`), "
                f"but episode (category='{cat}') has pas_vf_labeled=False."
            )
        return 0, total_len, "vcr_full"

    raise ValueError(f"Unsupported export stage '{stage}'. Expected None, 'clean', 'rai', or 'vcr'.")


def export_to_openpi_lerobot(
    input_dirs: Sequence[Path | str],
    output_dir: Path | str,
    repo_id: str = "local/traj_pi0_single_arm",
    fps: int = 20,
    schema: str = "openpi",
    stage: Optional[str] = None,
    include_value_state: bool = False,
    fixed_value_token: float = 1.0,
    require_pas_vf_labels: bool = False,
    enforce_train_split: bool = False,
    state_representation: str = "qpos",
    control_mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Convert TRAJ single-arm HDF5 episodes into an OpenPi or SmolVLA LeRobot v2 dataset directory.

    Parameters
    ----------
    schema : `"openpi"` | `"smolvla"`
        `"openpi"` preserves original slash-key columns (`observation/state`, `actions`, ...).
        `"smolvla"` writes standard LeRobot v2 dot-key columns (`observation.images.exterior`,
        `observation.images.wrist`, `observation.state`, `action`, ...) plus `meta/stats.json`.
    stage : `None` | `"clean"` | `"rai"` | `"vcr"`
        Optional RePO-VLA filtering & TSER slicing mode.
    include_value_state : bool
        When `True`, appends a scalar value dimension `v_t` to `observation.state`:
        fixed `fixed_value_token` (1.0) for `clean`/`rai`/`None`, or clipped `value_label[t]` for `vcr`.
    state_representation : `"qpos"` | `"ee_rot6d"`
        `"qpos"` uses 8D `[q1..q7, gripper_pos]` (+1D value = 9D).
        `"ee_rot6d"` uses 10D continuous `[tcp_x, tcp_y, tcp_z, rot6d(6), gripper_pos]` (+1D value = 11D).
    """
    schema_key = str(schema).strip().lower()
    if schema_key not in ("openpi", "smolvla"):
        raise ValueError(f"Unsupported schema '{schema}'. Expected 'openpi' or 'smolvla'.")
    state_rep_key = str(state_representation or "qpos").strip().lower()
    if state_rep_key not in ("qpos", "ee_rot6d"):
        raise ValueError(
            f"Unsupported state_representation '{state_representation}'. Expected 'qpos' or 'ee_rot6d'."
        )

    hdf5_files: List[Path] = []
    for d in input_dirs:
        hdf5_files.extend(discover_hdf5_files(d))
    if not hdf5_files:
        raise ValueError(f"No episode*.hdf5 files found under {list(input_dirs)}.")

    out_root = Path(output_dir)
    meta_dir = out_root / "meta"
    chunk_dir = out_root / "data" / "chunk-000"
    meta_dir.mkdir(parents=True, exist_ok=True)
    chunk_dir.mkdir(parents=True, exist_ok=True)

    try:
        import pyarrow as pa  # type: ignore
        import pyarrow.parquet as pq  # type: ignore

        has_pyarrow = True
    except ImportError:
        has_pyarrow = False

    task_to_idx: Dict[str, int] = {}
    episodes_meta: List[Dict[str, Any]] = []
    all_states: List[np.ndarray] = []
    all_actions: List[np.ndarray] = []
    skipped_episodes = 0
    total_frames = 0
    global_index = 0
    ep_idx = 0
    img_shape = (224, 224, 3)

    total_files = len(hdf5_files)
    log_every = max(1, min(25, total_files // 10 or 1))
    t_export_start = time.monotonic()
    print(
        f"[export-lerobot] Starting export: {total_files} HDF5 files -> {out_root} "
        f"(schema={schema_key}, format={'parquet' if has_pyarrow else 'npz'})",
        flush=True,
    )

    for file_idx, fpath in enumerate(hdf5_files, start=1):
        ep = load_episode_hdf5(fpath)
        attrs = ep["attrs"]
        split = str(attrs.get("split", "train")).lower()
        if enforce_train_split and split != "train":
            raise ValueError(f"Refusing non-train episode {fpath} (split='{split}') during training export.")

        qpos_full = np.asarray(ep["qpos"], dtype=np.float32)
        sel = _select_episode_slice(
            attrs=attrs,
            total_len=int(qpos_full.shape[0]),
            stage=stage,
            require_pas_vf_labels=require_pas_vf_labels,
        )
        if sel is None:
            skipped_episodes += 1
            continue
        s_lo, s_hi, slice_mode = sel

        prompt = str(attrs.get("instruction", attrs.get("task_id", "manipulation task")))
        if prompt not in task_to_idx:
            task_to_idx[prompt] = len(task_to_idx)
        task_index = task_to_idx[prompt]

        qpos = qpos_full[s_lo:s_hi]
        joint_pos = np.asarray(ep["joint_position"], dtype=np.float32)[s_lo:s_hi]
        grip_pos = np.asarray(ep["gripper_position"], dtype=np.float32)[s_lo:s_hi]
        ee_pose = np.asarray(ep["ee_pose"], dtype=np.float32)[s_lo:s_hi]
        actions = np.asarray(ep["action"], dtype=np.float32)[s_lo:s_hi]
        ext_imgs = np.asarray(ep["exterior_rgb"], dtype=np.uint8)[s_lo:s_hi]
        wrist_imgs = np.asarray(ep["wrist_rgb"], dtype=np.uint8)[s_lo:s_hi]
        if "value_label" in ep:
            val_labels = np.asarray(ep["value_label"], dtype=np.float32)[s_lo:s_hi]
        else:
            # Clean / RAI stages do not condition on PAS-VF labels (fixed v_t=1.0).
            if stage is not None and str(stage).strip().lower() == "vcr":
                raise ValueError(
                    f"Stage II VCR export requires `value_label` in {fpath}; run `traj infer-value` first."
                )
            val_labels = np.zeros(int(qpos_full.shape[0]), dtype=np.float32)[s_lo:s_hi]
        pas_prog = (
            np.asarray(ep["pas_vf_progress"], dtype=np.float32)[s_lo:s_hi]
            if "pas_vf_progress" in ep
            else val_labels.copy()
        )
        img_shape = tuple(int(x) for x in ext_imgs.shape[1:4])
        n_steps = int(qpos.shape[0])

        if state_rep_key == "ee_rot6d":
            grip_flat = grip_pos.reshape(n_steps, -1)[:, 0]
            base_state = np.stack(
                [build_ee_rot6d_state(ee_pose[t], float(grip_flat[t])) for t in range(n_steps)],
                axis=0,
            ).astype(np.float32)
        else:
            base_state = qpos.astype(np.float32)

        if include_value_state:
            if stage is not None and str(stage).strip().lower() == "vcr":
                v_col = np.clip(val_labels, 0.0, 1.0).reshape(n_steps, 1).astype(np.float32)
            else:
                v_col = np.full((n_steps, 1), float(fixed_value_token), dtype=np.float32)
            state_out = np.concatenate([base_state, v_col], axis=-1).astype(np.float32)
        else:
            state_out = base_state.astype(np.float32)

        all_states.append(state_out)
        all_actions.append(actions)

        frame_indices = np.arange(n_steps, dtype=np.int64)
        ep_indices = np.full((n_steps,), ep_idx, dtype=np.int64)
        global_indices = np.arange(global_index, global_index + n_steps, dtype=np.int64)
        timestamps = (frame_indices.astype(np.float32) / float(fps)).astype(np.float32)
        task_indices = np.full((n_steps,), task_index, dtype=np.int64)
        next_done = np.zeros((n_steps,), dtype=np.bool_)
        next_done[-1] = True

        if has_pyarrow:
            if schema_key == "smolvla":
                table_dict = {
                    "observation.images.exterior": [
                        {"bytes": _encode_png_bytes(ext_imgs[t]), "path": f"frame_{t:06d}_ext.png"}
                        for t in range(n_steps)
                    ],
                    "observation.images.wrist": [
                        {"bytes": _encode_png_bytes(wrist_imgs[t]), "path": f"frame_{t:06d}_wrist.png"}
                        for t in range(n_steps)
                    ],
                    "observation.state": [state_out[t].tolist() for t in range(n_steps)],
                    "action": [actions[t].tolist() for t in range(n_steps)],
                    "value_label": val_labels.tolist(),
                    "pas_vf_progress": pas_prog.tolist(),
                    "task": [prompt] * n_steps,
                    "timestamp": timestamps.tolist(),
                    "frame_index": frame_indices.tolist(),
                    "episode_index": ep_indices.tolist(),
                    "index": global_indices.tolist(),
                    "task_index": task_indices.tolist(),
                    "next.done": next_done.tolist(),
                }
            else:
                table_dict = {
                    "observation/exterior_image_1_left": [
                        {"bytes": _encode_png_bytes(ext_imgs[t]), "path": f"frame_{t:06d}_ext.png"}
                        for t in range(n_steps)
                    ],
                    "observation/wrist_image_left": [
                        {"bytes": _encode_png_bytes(wrist_imgs[t]), "path": f"frame_{t:06d}_wrist.png"}
                        for t in range(n_steps)
                    ],
                    "observation/joint_position": [joint_pos[t].tolist() for t in range(n_steps)],
                    "observation/gripper_position": [grip_pos[t].tolist() for t in range(n_steps)],
                    "observation/state": [state_out[t].tolist() for t in range(n_steps)],
                    "actions": [actions[t].tolist() for t in range(n_steps)],
                    "value_label": val_labels.tolist(),
                    "pas_vf_progress": pas_prog.tolist(),
                    "prompt": [prompt] * n_steps,
                    "timestamp": timestamps.tolist(),
                    "frame_index": frame_indices.tolist(),
                    "episode_index": ep_indices.tolist(),
                    "index": global_indices.tolist(),
                    "task_index": task_indices.tolist(),
                    "next.done": next_done.tolist(),
                }
            pq.write_table(pa.table(table_dict), chunk_dir / f"episode_{ep_idx:06d}.parquet")
        else:
            np.savez_compressed(
                chunk_dir / f"episode_{ep_idx:06d}.npz",
                exterior_image_1_left=ext_imgs,
                wrist_image_left=wrist_imgs,
                joint_position=joint_pos,
                gripper_position=grip_pos,
                state=state_out,
                actions=actions,
                value_label=val_labels,
                pas_vf_progress=pas_prog,
                timestamp=timestamps,
                frame_index=frame_indices,
                episode_index=ep_indices,
                index=global_indices,
                task_index=task_indices,
                done=next_done,
            )

        episodes_meta.append(
            {
                "episode_index": ep_idx,
                "tasks": [prompt],
                "length": n_steps,
                "seed": int(attrs.get("seed", -1)),
                "split": split,
                "category": str(attrs.get("category", "")),
                "contains_recovery": bool(attrs.get("contains_recovery", False)),
                "recovery_start_frame": int(attrs.get("recovery_start_frame", -1)),
                "slice_mode": slice_mode,
                "slice_range": [s_lo, s_hi],
            }
        )
        total_frames += n_steps
        global_index += n_steps
        ep_idx += 1

        if file_idx == 1 or file_idx % log_every == 0 or file_idx == total_files:
            elapsed = time.monotonic() - t_export_start
            rate = file_idx / max(elapsed, 1e-6)
            eta = (total_files - file_idx) / max(rate, 1e-6)
            pct = 100.0 * file_idx / float(total_files)
            print(
                f"[export-lerobot] {file_idx}/{total_files} ({pct:.1f}%) | "
                f"exported={ep_idx} skipped={skipped_episodes} frames={total_frames} | "
                f"elapsed={elapsed:.1f}s eta={eta:.1f}s",
                flush=True,
            )

    if not episodes_meta:
        raise ValueError(f"No episodes remained after stage='{stage}' filtering from {list(input_dirs)}.")

    print(
        f"[export-lerobot] Computing normalization stats & writing metadata "
        f"({ep_idx} episodes, {total_frames} frames)...",
        flush=True,
    )

    states_cat = np.concatenate(all_states, axis=0)
    actions_cat = np.concatenate(all_actions, axis=0)
    state_dim = int(states_cat.shape[-1])
    action_dim = int(actions_cat.shape[-1])
    resolved_control_mode = (
        str(control_mode).strip()
        if control_mode
        else ("pd_ee_delta_pose" if action_dim == 7 else "pd_joint_pos")
    )

    with open(meta_dir / "tasks.jsonl", "w", encoding="utf-8") as f:
        for prompt, idx in sorted(task_to_idx.items(), key=lambda kv: kv[1]):
            f.write(json.dumps({"task_index": idx, "task": prompt}) + "\n")

    with open(meta_dir / "episodes.jsonl", "w", encoding="utf-8") as f:
        for item in episodes_meta:
            f.write(json.dumps(item) + "\n")

    shard_ext = "parquet" if has_pyarrow else "npz"
    if schema_key == "smolvla":
        features = {
            "observation.images.exterior": {"dtype": "image", "shape": list(img_shape), "names": ["height", "width", "channel"]},
            "observation.images.wrist": {"dtype": "image", "shape": list(img_shape), "names": ["height", "width", "channel"]},
            "observation.state": {"dtype": "float32", "shape": [state_dim]},
            "action": {"dtype": "float32", "shape": [action_dim]},
            "value_label": {"dtype": "float32", "shape": [1]},
            "pas_vf_progress": {"dtype": "float32", "shape": [1]},
        }
    else:
        features = {
            "observation/exterior_image_1_left": {"dtype": "image", "shape": list(img_shape)},
            "observation/wrist_image_left": {"dtype": "image", "shape": list(img_shape)},
            "observation/joint_position": {"dtype": "float32", "shape": [7]},
            "observation/gripper_position": {"dtype": "float32", "shape": [1]},
            "observation/state": {"dtype": "float32", "shape": [state_dim]},
            "actions": {"dtype": "float32", "shape": [action_dim]},
            "value_label": {"dtype": "float32", "shape": [1]},
            "pas_vf_progress": {"dtype": "float32", "shape": [1]},
        }

    info_doc = {
        "codebase_version": "v2.0",
        "repo_id": repo_id,
        "schema": schema_key,
        "stage": stage or "all",
        "include_value_state": bool(include_value_state),
        "control_mode": resolved_control_mode,
        "state_representation": state_rep_key,
        "robot_type": "panda_wristcam",
        "fps": int(fps),
        "total_episodes": len(episodes_meta),
        "total_frames": total_frames,
        "total_tasks": len(task_to_idx),
        "chunks_size": 1000,
        "data_path": f"data/chunk-{{episode_chunk:03d}}/episode_{{episode_index:06d}}.{shard_ext}",
        "features": features,
    }
    with open(meta_dir / "info.json", "w", encoding="utf-8") as f:
        json.dump(info_doc, f, indent=2)

    norm_stats = _compute_norm_stats(states_cat, actions_cat)
    with open(out_root / "norm_stats.json", "w", encoding="utf-8") as f:
        json.dump(norm_stats, f, indent=2)

    if schema_key == "smolvla":
        smol_stats = {
            "observation.state": norm_stats["norm_stats"]["state"],
            "action": norm_stats["norm_stats"]["actions"],
            "_meta": {
                "control_mode": resolved_control_mode,
                "state_representation": state_rep_key,
                "state_dim": state_dim,
                "action_dim": action_dim,
            },
        }
        with open(meta_dir / "stats.json", "w", encoding="utf-8") as f:
            json.dump(smol_stats, f, indent=2)

    return {
        "output_dir": str(out_root),
        "repo_id": repo_id,
        "schema": schema_key,
        "stage": stage or "all",
        "control_mode": resolved_control_mode,
        "state_representation": state_rep_key,
        "state_dim": state_dim,
        "action_dim": action_dim,
        "format": shard_ext,
        "total_episodes": len(episodes_meta),
        "skipped_episodes": skipped_episodes,
        "total_frames": total_frames,
    }
