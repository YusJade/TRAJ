"""HDF5 + video + JSON episode serialization aligned with FRBench & OpenPi single-arm."""

from __future__ import annotations

import io
import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional
import zipfile
import numpy as np

try:
    import h5py  # type: ignore
except ImportError:  # pragma: no cover - optional fallback for offline CI without h5py wheel
    h5py = None

logger = logging.getLogger(__name__)


def compute_error_stage_precise(
    num_frames: int,
    error_onset_frame: int = -1,
    error_detected_frame: int = -1,
    recovery_start_frame: int = -1,
    recovery_end_frame: int = -1,
    contains_recovery: bool = False,
    contains_perturbation: bool = False,
) -> List[str]:
    """Reconstruct FRBench-style `error_stage_precise` timeline labels across [0, T)."""
    stages = ["normal"] * num_frames
    if num_frames == 0:
        return stages

    if contains_perturbation and error_onset_frame >= 0:
        det = error_detected_frame if error_detected_frame >= error_onset_frame else error_onset_frame
        rec_start = recovery_start_frame if recovery_start_frame >= det else det
        rec_end = recovery_end_frame if recovery_end_frame >= rec_start else num_frames
        for t in range(num_frames):
            if t < error_onset_frame:
                stages[t] = "pre_error"
            elif t < det:
                stages[t] = "error_active"
            elif t < rec_start:
                stages[t] = "error_detected"
            elif t < rec_end:
                stages[t] = "recovery"
            else:
                stages[t] = "normal"
    elif contains_recovery and recovery_start_frame >= 0:
        rec_end = recovery_end_frame if recovery_end_frame >= recovery_start_frame else num_frames
        for t in range(num_frames):
            if t < recovery_start_frame:
                stages[t] = "error_active"
            elif t < rec_end:
                stages[t] = "recovery"
            else:
                stages[t] = "normal"
    return stages


def compute_vcr_value_labels(
    num_frames: int,
    category: str,
    recovery_start_frame: int = -1,
    error_onset_frame: int = -1,
    v_fail_base: float = 0.6,
    decay_alpha: float = 3.0,
) -> np.ndarray:
    """Compute RePO-VLA Section 3.3.1 dense hindsight value labels v_t in [0, 1].

    - Nominal clean success (`expert_clean`, `rollout_success`): v_t = 1.0
    - Failure-recovery (`rollout_failure_recovery`, `expert_perturbed`):
        - For rollout failure-recovery: frames [0, recovery_start_frame) -> 0.0, [recovery_start_frame, T) -> 1.0
        - For expert perturbed: frames [0, error_onset_frame) -> 1.0,
          [error_onset_frame, recovery_start_frame) -> 0.0, [recovery_start_frame, T) -> 1.0
    - Pure failure (`rollout_fail`): reliability decay v_t = V(tau_fail) * (1 - t / T)^alpha
    """
    if num_frames <= 0:
        return np.zeros((0,), dtype=np.float32)

    labels = np.ones((num_frames,), dtype=np.float32)
    cat = str(category).lower()

    if cat in ("expert_clean", "rollout_success", "recovery_suffix_reset"):
        return labels

    if cat == "expert_perturbed":
        onset = max(0, error_onset_frame) if error_onset_frame >= 0 else 0
        rec_start = recovery_start_frame if recovery_start_frame >= onset else onset
        labels[onset:rec_start] = 0.0
        return labels

    if cat == "rollout_failure_recovery":
        rec_start = max(0, min(num_frames, recovery_start_frame))
        labels[:rec_start] = 0.0
        labels[rec_start:] = 1.0
        return labels

    if cat == "failure_prefix":
        labels[:] = 0.0
        return labels

    # Pure failure: Eq. (4) reliability decay v_t = V(tau_fail) * (1 - t / T)^alpha
    t_idx = np.arange(num_frames, dtype=np.float32)
    denom = float(max(1, num_frames))
    decay = float(v_fail_base) * np.power(np.clip(1.0 - t_idx / denom, 0.0, 1.0), float(decay_alpha))
    return decay.astype(np.float32)


def save_episode_hdf5(
    hdf5_path: Path | str,
    episode_data: Dict[str, Any],
    attrs: Dict[str, Any],
) -> Path:
    """Write a complete single-arm trajectory episode to HDF5."""
    path = Path(hdf5_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    qpos = np.asarray(episode_data["qpos"], dtype=np.float32)
    qvel = np.asarray(episode_data.get("qvel", np.zeros_like(qpos)), dtype=np.float32)
    joint_position = np.asarray(episode_data.get("joint_position", qpos[:, :7]), dtype=np.float32)
    gripper_position = np.asarray(episode_data.get("gripper_position", qpos[:, 7:8]), dtype=np.float32)
    ee_pose = np.asarray(episode_data["ee_pose"], dtype=np.float32)
    exterior_rgb = np.asarray(episode_data["exterior_rgb"], dtype=np.uint8)
    wrist_rgb = np.asarray(episode_data["wrist_rgb"], dtype=np.uint8)
    action = np.asarray(episode_data["action"], dtype=np.float32)

    phases = [str(p) for p in episode_data["phase"]]
    stages_precise = [str(s) for s in episode_data["error_stage_precise"]]
    is_error = np.asarray(episode_data["is_error_frame"], dtype=np.bool_)
    is_recovery = np.asarray(episode_data["is_recovery_frame"], dtype=np.bool_)
    value_label = np.asarray(episode_data["value_label"], dtype=np.float32)
    pas_vf_progress = (
        np.asarray(episode_data["pas_vf_progress"], dtype=np.float32)
        if episode_data.get("pas_vf_progress") is not None
        else None
    )

    if h5py is not None:
        str_dt = h5py.string_dtype(encoding="utf-8")
        with h5py.File(path, "w") as f:
            obs_grp = f.create_group("observations")
            obs_grp.create_dataset("qpos", data=qpos, compression="gzip")
            obs_grp.create_dataset("qvel", data=qvel, compression="gzip")
            obs_grp.create_dataset("joint_position", data=joint_position, compression="gzip")
            obs_grp.create_dataset("gripper_position", data=gripper_position, compression="gzip")
            obs_grp.create_dataset("ee_pose", data=ee_pose, compression="gzip")

            img_grp = obs_grp.create_group("images")
            img_grp.create_dataset("exterior_image_1_left", data=exterior_rgb, compression="gzip")
            img_grp.create_dataset("wrist_image_left", data=wrist_rgb, compression="gzip")

            f.create_dataset("action", data=action, compression="gzip")

            er_grp = f.create_group("error_recovery")
            er_grp.create_dataset("phase", data=np.asarray(phases, dtype=object), dtype=str_dt)
            er_grp.create_dataset(
                "error_stage_precise", data=np.asarray(stages_precise, dtype=object), dtype=str_dt
            )
            er_grp.create_dataset("is_error_frame", data=is_error)
            er_grp.create_dataset("is_recovery_frame", data=is_recovery)
            er_grp.create_dataset("value_label", data=value_label)
            if pas_vf_progress is not None:
                er_grp.create_dataset("pas_vf_progress", data=pas_vf_progress)

            for k, v in attrs.items():
                if v is None:
                    f.attrs[k] = ""
                elif isinstance(v, (bool, np.bool_)):
                    f.attrs[k] = bool(v)
                elif isinstance(v, (int, np.integer)):
                    f.attrs[k] = int(v)
                elif isinstance(v, (float, np.floating)):
                    f.attrs[k] = float(v)
                elif isinstance(v, str):
                    f.attrs[k] = v
                else:
                    f.attrs[k] = json.dumps(v)
        return path

    # Pure-NumPy ZIP fallback when h5py C-extension is absent in lightweight CI
    logger.warning("h5py is not installed; writing portable archive fallback at %s", path)
    arrays = {
        "qpos": qpos,
        "qvel": qvel,
        "joint_position": joint_position,
        "gripper_position": gripper_position,
        "ee_pose": ee_pose,
        "exterior_rgb": exterior_rgb,
        "wrist_rgb": wrist_rgb,
        "action": action,
        "is_error_frame": is_error,
        "is_recovery_frame": is_recovery,
        "value_label": value_label,
    }
    if pas_vf_progress is not None:
        arrays["pas_vf_progress"] = pas_vf_progress
    meta = {
        "attrs": attrs,
        "phase": phases,
        "error_stage_precise": stages_precise,
    }
    with zipfile.ZipFile(path, mode="w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("__meta__.json", json.dumps(meta))
        for name, arr in arrays.items():
            buf = io.BytesIO()
            np.save(buf, arr, allow_pickle=False)
            zf.writestr(f"{name}.npy", buf.getvalue())
    return path


def load_episode_hdf5(hdf5_path: Path | str) -> Dict[str, Any]:
    """Load an episode HDF5 (or portable fallback archive) into a standard dictionary."""
    path = Path(hdf5_path)
    if not path.is_file():
        raise FileNotFoundError(f"Episode file not found: {path}")

    if h5py is not None and not zipfile.is_zipfile(path):
        with h5py.File(path, "r") as f:
            attrs = {}
            for k, v in f.attrs.items():
                if isinstance(v, bytes):
                    attrs[k] = v.decode("utf-8")
                elif isinstance(v, np.generic):
                    attrs[k] = v.item()
                else:
                    attrs[k] = v

            def _decode_str_list(ds) -> List[str]:
                raw = ds[()]
                out: List[str] = []
                for item in raw:
                    out.append(item.decode("utf-8") if isinstance(item, (bytes, np.bytes_)) else str(item))
                return out

            res_dict: Dict[str, Any] = {
                "attrs": attrs,
                "qpos": f["observations/qpos"][()],
                "qvel": f["observations/qvel"][()],
                "joint_position": f["observations/joint_position"][()],
                "gripper_position": f["observations/gripper_position"][()],
                "ee_pose": f["observations/ee_pose"][()],
                "exterior_rgb": f["observations/images/exterior_image_1_left"][()],
                "wrist_rgb": f["observations/images/wrist_image_left"][()],
                "action": f["action"][()],
                "phase": _decode_str_list(f["error_recovery/phase"]),
                "error_stage_precise": _decode_str_list(f["error_recovery/error_stage_precise"]),
                "is_error_frame": f["error_recovery/is_error_frame"][()],
                "is_recovery_frame": f["error_recovery/is_recovery_frame"][()],
                "value_label": f["error_recovery/value_label"][()],
            }
            if "pas_vf_progress" in f["error_recovery"]:
                res_dict["pas_vf_progress"] = f["error_recovery/pas_vf_progress"][()]
            return res_dict

    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path, mode="r") as zf:
            meta = json.loads(zf.read("__meta__.json").decode("utf-8"))
            out: Dict[str, Any] = {
                "attrs": meta["attrs"],
                "phase": meta["phase"],
                "error_stage_precise": meta["error_stage_precise"],
            }
            for key in (
                "qpos",
                "qvel",
                "joint_position",
                "gripper_position",
                "ee_pose",
                "exterior_rgb",
                "wrist_rgb",
                "action",
                "is_error_frame",
                "is_recovery_frame",
                "value_label",
            ):
                out[key] = np.load(io.BytesIO(zf.read(f"{key}.npy")), allow_pickle=False)
            if "pas_vf_progress.npy" in zf.namelist():
                out["pas_vf_progress"] = np.load(
                    io.BytesIO(zf.read("pas_vf_progress.npy")), allow_pickle=False
                )
            return out

    raise RuntimeError(f"Cannot open HDF5 file {path} because h5py is not installed.")


def update_episode_value_hdf5(
    hdf5_path: Path | str,
    pas_vf_progress: np.ndarray,
    value_label: np.ndarray,
    pas_vf_episode_score: Optional[float] = None,
) -> Path:
    """Write learned PAS-VF `pas_vf_progress` and updated VCR `value_label` back into an episode HDF5."""
    path = Path(hdf5_path)
    prog = np.asarray(pas_vf_progress, dtype=np.float32)
    vlab = np.asarray(value_label, dtype=np.float32)

    if h5py is not None and not zipfile.is_zipfile(path):
        with h5py.File(path, "r+") as f:
            er_grp = f["error_recovery"]
            if "pas_vf_progress" in er_grp:
                del er_grp["pas_vf_progress"]
            er_grp.create_dataset("pas_vf_progress", data=prog)

            if "value_label" in er_grp:
                del er_grp["value_label"]
            er_grp.create_dataset("value_label", data=vlab)

            f.attrs["pas_vf_labeled"] = True
            if pas_vf_episode_score is not None:
                f.attrs["pas_vf_episode_score"] = float(pas_vf_episode_score)
        return path

    ep = load_episode_hdf5(path)
    ep["pas_vf_progress"] = prog
    ep["value_label"] = vlab
    attrs = dict(ep.pop("attrs"))
    attrs["pas_vf_labeled"] = True
    if pas_vf_episode_score is not None:
        attrs["pas_vf_episode_score"] = float(pas_vf_episode_score)
    return save_episode_hdf5(path, ep, attrs)


def save_episode_video(
    video_path: Path | str,
    exterior_frames: np.ndarray,
    wrist_frames: Optional[np.ndarray] = None,
    fps: int = 20,
) -> Optional[Path]:
    """Write side-by-side (exterior | wrist) MP4 video if imageio/cv2 is available."""
    path = Path(video_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if exterior_frames.size == 0:
        return None

    frames = exterior_frames
    if wrist_frames is not None and wrist_frames.shape == exterior_frames.shape:
        frames = np.concatenate([exterior_frames, wrist_frames], axis=2)

    try:
        import imageio.v2 as iio  # type: ignore

        iio.mimsave(str(path), list(frames), fps=fps)
        return path
    except Exception:
        try:
            import cv2  # type: ignore

            h, w = frames.shape[1], frames.shape[2]
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
            if writer.isOpened():
                for frame in frames:
                    writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
                writer.release()
                return path
        except Exception:
            pass
    return None
