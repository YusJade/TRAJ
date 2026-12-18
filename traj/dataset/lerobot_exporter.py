"""Export TRAJ episodes to OpenPi single-arm LeRobot v2 compatible dataset + norm_stats.json."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any, Dict, List, Sequence
import numpy as np

from .hdf5_io import load_episode_hdf5
from .slicer import discover_hdf5_files


def _encode_png_bytes(rgb: np.ndarray) -> bytes:
    from PIL import Image

    buf = io.BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(buf, format="PNG")
    return buf.getvalue()


def _compute_norm_stats(states: np.ndarray, actions: np.ndarray) -> Dict[str, Any]:
    """Compute OpenPi-compatible z-score & quantile normalization statistics."""
    def _stats_for(arr: np.ndarray) -> Dict[str, Any]:
        return {
            "mean": np.mean(arr, axis=0).astype(np.float64).tolist(),
            "std": np.maximum(np.std(arr, axis=0), 1e-6).astype(np.float64).tolist(),
            "q01": np.quantile(arr, 0.01, axis=0).astype(np.float64).tolist(),
            "q99": np.quantile(arr, 0.99, axis=0).astype(np.float64).tolist(),
        }

    return {
        "norm_stats": {
            "state": _stats_for(states),
            "actions": _stats_for(actions),
        }
    }


def export_to_openpi_lerobot(
    input_dirs: Sequence[Path | str],
    output_dir: Path | str,
    repo_id: str = "local/traj_pi0_single_arm",
    fps: int = 20,
) -> Dict[str, Any]:
    """Convert TRAJ single-arm HDF5 episodes into an OpenPi LeRobot v2 dataset directory.

    Produces:
      - `meta/info.json`
      - `meta/tasks.jsonl`
      - `meta/episodes.jsonl`
      - `norm_stats.json` (ready for OpenPi `AssetsConfig`)
      - `data/chunk-000/episode_{idx:06d}.parquet` (if `pyarrow` is installed) or `.npz` shard
    """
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
    total_frames = 0
    global_index = 0
    img_shape = (224, 224, 3)

    for ep_idx, fpath in enumerate(hdf5_files):
        ep = load_episode_hdf5(fpath)
        attrs = ep["attrs"]
        prompt = str(attrs.get("instruction", attrs.get("task_id", "manipulation task")))
        if prompt not in task_to_idx:
            task_to_idx[prompt] = len(task_to_idx)
        task_index = task_to_idx[prompt]

        qpos = np.asarray(ep["qpos"], dtype=np.float32)
        joint_pos = np.asarray(ep["joint_position"], dtype=np.float32)
        grip_pos = np.asarray(ep["gripper_position"], dtype=np.float32)
        actions = np.asarray(ep["action"], dtype=np.float32)
        ext_imgs = np.asarray(ep["exterior_rgb"], dtype=np.uint8)
        wrist_imgs = np.asarray(ep["wrist_rgb"], dtype=np.uint8)
        val_labels = np.asarray(ep["value_label"], dtype=np.float32)
        pas_prog = (
            np.asarray(ep["pas_vf_progress"], dtype=np.float32)
            if "pas_vf_progress" in ep
            else val_labels.copy()
        )
        img_shape = tuple(int(x) for x in ext_imgs.shape[1:4])

        n_steps = int(qpos.shape[0])
        all_states.append(qpos)
        all_actions.append(actions)

        frame_indices = np.arange(n_steps, dtype=np.int64)
        ep_indices = np.full((n_steps,), ep_idx, dtype=np.int64)
        global_indices = np.arange(global_index, global_index + n_steps, dtype=np.int64)
        timestamps = (frame_indices.astype(np.float32) / float(fps)).astype(np.float32)
        task_indices = np.full((n_steps,), task_index, dtype=np.int64)
        next_done = np.zeros((n_steps,), dtype=np.bool_)
        next_done[-1] = True

        if has_pyarrow:
            table = pa.table(
                {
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
                    "observation/state": [qpos[t].tolist() for t in range(n_steps)],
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
            )
            pq.write_table(table, chunk_dir / f"episode_{ep_idx:06d}.parquet")
        else:
            np.savez_compressed(
                chunk_dir / f"episode_{ep_idx:06d}.npz",
                exterior_image_1_left=ext_imgs,
                wrist_image_left=wrist_imgs,
                joint_position=joint_pos,
                gripper_position=grip_pos,
                state=qpos,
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
                "split": str(attrs.get("split", "train")),
                "category": str(attrs.get("category", "")),
                "contains_recovery": bool(attrs.get("contains_recovery", False)),
                "recovery_start_frame": int(attrs.get("recovery_start_frame", -1)),
            }
        )
        total_frames += n_steps
        global_index += n_steps

    with open(meta_dir / "tasks.jsonl", "w", encoding="utf-8") as f:
        for prompt, idx in sorted(task_to_idx.items(), key=lambda kv: kv[1]):
            f.write(json.dumps({"task_index": idx, "task": prompt}) + "\n")

    with open(meta_dir / "episodes.jsonl", "w", encoding="utf-8") as f:
        for item in episodes_meta:
            f.write(json.dumps(item) + "\n")

    shard_ext = "parquet" if has_pyarrow else "npz"
    info_doc = {
        "codebase_version": "v2.0",
        "repo_id": repo_id,
        "robot_type": "panda_wristcam",
        "fps": int(fps),
        "total_episodes": len(episodes_meta),
        "total_frames": total_frames,
        "total_tasks": len(task_to_idx),
        "chunks_size": 1000,
        "data_path": f"data/chunk-{{episode_chunk:03d}}/episode_{{episode_index:06d}}.{shard_ext}",
        "features": {
            "observation/exterior_image_1_left": {"dtype": "image", "shape": list(img_shape)},
            "observation/wrist_image_left": {"dtype": "image", "shape": list(img_shape)},
            "observation/joint_position": {"dtype": "float32", "shape": [7]},
            "observation/gripper_position": {"dtype": "float32", "shape": [1]},
            "observation/state": {"dtype": "float32", "shape": [8]},
            "actions": {"dtype": "float32", "shape": [8]},
            "value_label": {"dtype": "float32", "shape": [1]},
            "pas_vf_progress": {"dtype": "float32", "shape": [1]},
        },
    }
    with open(meta_dir / "info.json", "w", encoding="utf-8") as f:
        json.dump(info_doc, f, indent=2)

    states_cat = np.concatenate(all_states, axis=0)
    actions_cat = np.concatenate(all_actions, axis=0)
    norm_stats = _compute_norm_stats(states_cat, actions_cat)
    with open(out_root / "norm_stats.json", "w", encoding="utf-8") as f:
        json.dump(norm_stats, f, indent=2)

    return {
        "output_dir": str(out_root),
        "repo_id": repo_id,
        "format": shard_ext,
        "total_episodes": len(episodes_meta),
        "total_frames": total_frames,
    }
