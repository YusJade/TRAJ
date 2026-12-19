"""Memory-efficient Two-Stage (Stage I: RAI, Stage II: VCR) Dataset Loader for OpenPi Pi0.

Reads directly from PAS-VF-labeled TRAJ HDF5 directories (and optionally exported Parquet shards):
  - **Stage I (`stage="rai"`)**:
      * Nominal set D_expert: `expert_clean` + `rollout_success` (full `[0, T)` horizon)
      * Reset recovery set D_rec^reset (on-the-fly TSER): slices `[recovery_start_frame, T)` from
        `expert_perturbed` and `rollout_failure_recovery` (and includes pre-sliced `recovery_suffix_reset`),
        dropping all failure prefixes and `rollout_fail` episodes so failure history never leaks into
        the recovery episode!
      * Supports Eq. (1) mixing weight `rai_lambda` via per-sample weights / deterministic weighted resampling.
  - **Stage II (`stage="vcr"`)**:
      * Full mixed set D_total = D_succ U D_rec^raw U D_fail (`[0, T)` raw trajectories),
        reading per-frame `error_recovery/value_label` v_hat_t in `[0, 1]`.
"""

from __future__ import annotations

from dataclasses import dataclass
import io
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zipfile
import numpy as np

from ..core.seed_manager import validate_seed
from ..dataset.hdf5_io import load_episode_hdf5
from ..dataset.slicer import discover_hdf5_files
from .transforms import compute_openpi_norm_stats_from_arrays, save_openpi_norm_stats

try:
    import h5py  # type: ignore
except ImportError:  # pragma: no cover
    h5py = None

logger = logging.getLogger(__name__)


@dataclass
class _EpisodeSliceMeta:
    """Lightweight in-RAM descriptor of one (full or TSER-sliced) episode."""

    file_path: Path
    source_format: str  # "hdf5" | "zip" | "parquet"
    task_id: str
    category: str
    seed: int
    prompt: str
    slice_start: int
    slice_end: int  # exclusive
    is_recovery_slice: bool
    pas_vf_labeled: bool
    qpos: np.ndarray  # float32 [slice_len, 8]
    actions: np.ndarray  # float32 [slice_len, 8]
    value_labels: np.ndarray  # float32 [slice_len]


def _read_single_frame_images_from_hdf5(
    file_path: Path,
    source_format: str,
    abs_frame_idx: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Read ONLY frame `abs_frame_idx` RGB pair from disk to keep RAM footprint tiny."""
    if source_format == "hdf5" and h5py is not None:
        with h5py.File(file_path, "r") as f:
            ext = f["observations/images/exterior_image_1_left"][abs_frame_idx]
            wrist = f["observations/images/wrist_image_left"][abs_frame_idx]
        return np.asarray(ext, dtype=np.uint8), np.asarray(wrist, dtype=np.uint8)

    if source_format == "parquet":
        import pyarrow.parquet as pq  # type: ignore
        from PIL import Image

        tbl = pq.read_table(
            file_path,
            columns=["observation/exterior_image_1_left", "observation/wrist_image_left"],
        )
        row_ext = tbl["observation/exterior_image_1_left"][abs_frame_idx].as_py()
        row_wrist = tbl["observation/wrist_image_left"][abs_frame_idx].as_py()
        ext = np.asarray(Image.open(io.BytesIO(row_ext["bytes"])).convert("RGB"), dtype=np.uint8)
        wrist = np.asarray(Image.open(io.BytesIO(row_wrist["bytes"])).convert("RGB"), dtype=np.uint8)
        return ext, wrist

    ep = load_episode_hdf5(file_path)
    return (
        np.asarray(ep["exterior_rgb"][abs_frame_idx], dtype=np.uint8),
        np.asarray(ep["wrist_rgb"][abs_frame_idx], dtype=np.uint8),
    )


def _load_lowdim_episode_header(fpath: Path) -> Dict[str, Any]:
    """Load only attributes + low-dim arrays (`qpos`, `action`, `value_label`) without decoding all RGB frames."""
    if h5py is not None and not zipfile.is_zipfile(fpath):
        with h5py.File(fpath, "r") as f:
            attrs = {}
            for k, v in f.attrs.items():
                if isinstance(v, bytes):
                    attrs[k] = v.decode("utf-8")
                elif isinstance(v, np.generic):
                    attrs[k] = v.item()
                else:
                    attrs[k] = v
            qpos = np.asarray(f["observations/qpos"][()], dtype=np.float32)
            action = np.asarray(f["action"][()], dtype=np.float32)
            vlab = np.asarray(f["error_recovery/value_label"][()], dtype=np.float32)
        return {"attrs": attrs, "qpos": qpos, "action": action, "value_label": vlab, "format": "hdf5"}

    ep = load_episode_hdf5(fpath)
    return {
        "attrs": ep["attrs"],
        "qpos": np.asarray(ep["qpos"], dtype=np.float32),
        "action": np.asarray(ep["action"], dtype=np.float32),
        "value_label": np.asarray(ep["value_label"], dtype=np.float32),
        "format": "zip",
    }


class TrajPi0Dataset:
    """Random-access single-arm dataset compatible with `openpi.training.data_loader.Dataset` & PyTorch `DataLoader`."""

    def __init__(
        self,
        data_dirs: Sequence[Path | str],
        stage: str = "rai",
        action_horizon: int = 50,
        rai_lambda: float = 1.0,
        fixed_rai_value: float = 1.0,
        require_pas_vf_labels: bool = False,
        enforce_train_split: bool = True,
    ) -> None:
        self.stage = str(stage).strip().lower()
        if self.stage not in ("rai", "vcr"):
            raise ValueError(f"Unsupported stage '{stage}'. Expected 'rai' (Stage I) or 'vcr' (Stage II).")
        self.action_horizon = max(1, int(action_horizon))
        self.rai_lambda = float(rai_lambda)
        self.fixed_rai_value = float(fixed_rai_value)
        self.require_pas_vf_labels = bool(require_pas_vf_labels)
        self.enforce_train_split = bool(enforce_train_split)

        files: List[Path] = []
        for d in data_dirs:
            files.extend(discover_hdf5_files(d))
        # Deduplicate while preserving deterministic path order
        seen = set()
        unique_files: List[Path] = []
        for p in files:
            rp = p.resolve()
            if rp not in seen:
                seen.add(rp)
                unique_files.append(p)
        if not unique_files:
            raise ValueError(f"No episode*.hdf5 files found under {list(data_dirs)}.")

        self.episodes: List[_EpisodeSliceMeta] = []
        self.skipped_by_reason: Dict[str, int] = {}

        for fpath in unique_files:
            hdr = _load_lowdim_episode_header(fpath)
            attrs = hdr["attrs"]
            split = str(attrs.get("split", "train")).lower()
            seed = int(attrs.get("seed", 3000))
            if self.enforce_train_split:
                if split != "train":
                    raise ValueError(f"Refusing non-train episode {fpath} (split='{split}') in Pi0 training.")
                validate_seed(seed, "train")

            cat = str(attrs.get("category", "")).lower()
            succ = bool(attrs.get("success", False))
            contains_rec = bool(attrs.get("contains_recovery", False))
            rec_start = int(attrs.get("recovery_start_frame", -1))
            pas_labeled = bool(attrs.get("pas_vf_labeled", False))
            task_id = str(attrs.get("task_id", "StackCube-v1"))
            prompt = str(attrs.get("instruction", task_id))

            qpos = hdr["qpos"]
            actions = hdr["action"]
            vlab = hdr["value_label"]
            total_len = int(qpos.shape[0])
            if total_len == 0:
                self._bump_skip("empty_episode")
                continue

            if self.stage == "rai":
                # Stage I (RAI): keep clean nominal successes + TSER-sliced corrective suffixes
                if cat in ("rollout_fail", "failure_prefix") or not succ:
                    self._bump_skip(f"rai_excluded_{cat or 'unsuccessful'}")
                    continue

                if cat == "recovery_suffix_reset" or bool(attrs.get("tser_episode_reset", False)):
                    s_lo, s_hi, is_rec = 0, total_len, True
                elif cat in ("expert_perturbed", "rollout_failure_recovery") or contains_rec:
                    if not (0 <= rec_start < total_len):
                        self._bump_skip("invalid_recovery_start_frame")
                        continue
                    s_lo, s_hi, is_rec = rec_start, total_len, True
                else:
                    # expert_clean or rollout_success
                    s_lo, s_hi, is_rec = 0, total_len, False

                slice_v = np.full((s_hi - s_lo,), self.fixed_rai_value, dtype=np.float32)
            else:
                # Stage II (VCR): keep full raw mixed trajectories with PAS-VF hindsight value_label
                if self.require_pas_vf_labels and cat == "rollout_fail" and not pas_labeled:
                    raise ValueError(
                        f"Stage II VCR requires PAS-VF labeled trajectories (`traj infer-value`), "
                        f"but {fpath} has pas_vf_labeled=False."
                    )
                s_lo, s_hi = 0, total_len
                is_rec = bool(contains_rec or cat in ("expert_perturbed", "rollout_failure_recovery"))
                slice_v = np.clip(vlab[s_lo:s_hi].copy(), 0.0, 1.0)

            self.episodes.append(
                _EpisodeSliceMeta(
                    file_path=fpath,
                    source_format=hdr["format"],
                    task_id=task_id,
                    category=cat,
                    seed=seed,
                    prompt=prompt,
                    slice_start=s_lo,
                    slice_end=s_hi,
                    is_recovery_slice=is_rec,
                    pas_vf_labeled=pas_labeled,
                    qpos=qpos[s_lo:s_hi].copy(),
                    actions=actions[s_lo:s_hi].copy(),
                    value_labels=slice_v,
                )
            )

        if not self.episodes:
            raise ValueError(f"No valid episodes retained for stage='{self.stage}' from {list(data_dirs)}.")

        # Build flat sample table: (ep_idx, rel_frame_idx)
        self._index_map: List[Tuple[int, int]] = []
        for ep_idx, ep_meta in enumerate(self.episodes):
            ep_len = ep_meta.slice_end - ep_meta.slice_start
            for rel_t in range(ep_len):
                self._index_map.append((ep_idx, rel_t))

    def _bump_skip(self, reason: str) -> None:
        self.skipped_by_reason[reason] = self.skipped_by_reason.get(reason, 0) + 1

    def __len__(self) -> int:
        return len(self._index_map)

    def _get_action_chunk(self, ep_meta: _EpisodeSliceMeta, rel_t: int) -> np.ndarray:
        """Return `[action_horizon, 8]` future actions strictly bounded within this episode slice."""
        ep_len = int(ep_meta.actions.shape[0])
        end_t = min(ep_len, rel_t + self.action_horizon)
        valid = ep_meta.actions[rel_t:end_t]
        rem = self.action_horizon - int(valid.shape[0])
        if rem > 0:
            pad_tail = np.repeat(ep_meta.actions[ep_len - 1 : ep_len], rem, axis=0)
            return np.concatenate([valid, pad_tail], axis=0).astype(np.float32)
        return valid.astype(np.float32).copy()

    def __getitem__(self, index: int) -> Dict[str, Any]:
        ep_idx, rel_t = self._index_map[int(index)]
        ep_meta = self.episodes[ep_idx]
        abs_t = ep_meta.slice_start + rel_t

        ext_rgb, wrist_rgb = _read_single_frame_images_from_hdf5(
            ep_meta.file_path, ep_meta.source_format, abs_t
        )
        qpos_t = ep_meta.qpos[rel_t]
        act_chunk = self._get_action_chunk(ep_meta, rel_t)
        v_t = ep_meta.value_labels[rel_t : rel_t + 1]

        return {
            "observation/exterior_image_1_left": ext_rgb,
            "observation/wrist_image_left": wrist_rgb,
            "observation/joint_position": qpos_t[:7].copy(),
            "observation/gripper_position": qpos_t[7:8].copy(),
            "actions": act_chunk,
            "value_label": v_t.copy(),
            "prompt": ep_meta.prompt,
        }

    def sample_weights(self) -> np.ndarray:
        """Return per-sample sampling weights implementing RePO-VLA Eq. (1) `lambda` in Stage I RAI."""
        weights = np.ones((len(self._index_map),), dtype=np.float64)
        if self.stage == "rai" and abs(self.rai_lambda - 1.0) > 1e-8:
            for idx, (ep_idx, _) in enumerate(self._index_map):
                if self.episodes[ep_idx].is_recovery_slice:
                    weights[idx] = max(0.0, self.rai_lambda)
        return weights

    def summary(self) -> Dict[str, Any]:
        by_cat: Dict[str, Dict[str, int]] = {}
        nominal_frames = 0
        recovery_frames = 0
        all_v: List[np.ndarray] = []

        for ep in self.episodes:
            length = ep.slice_end - ep.slice_start
            entry = by_cat.setdefault(ep.category, {"episodes": 0, "frames": 0})
            entry["episodes"] += 1
            entry["frames"] += length
            if ep.is_recovery_slice:
                recovery_frames += length
            else:
                nominal_frames += length
            all_v.append(ep.value_labels)

        v_cat = np.concatenate(all_v, axis=0)
        return {
            "stage": self.stage,
            "total_episodes": len(self.episodes),
            "total_samples": len(self._index_map),
            "action_horizon": self.action_horizon,
            "rai_lambda": self.rai_lambda if self.stage == "rai" else None,
            "nominal_frames": nominal_frames,
            "recovery_slice_frames": recovery_frames,
            "by_category": by_cat,
            "skipped_by_reason": dict(self.skipped_by_reason),
            "value_label_stats": {
                "min": float(np.min(v_cat)),
                "max": float(np.max(v_cat)),
                "mean": float(np.mean(v_cat)),
                "frac_zero": float(np.mean(v_cat <= 1e-6)),
                "frac_one": float(np.mean(v_cat >= 1.0 - 1e-6)),
            },
        }

    def compute_and_save_norm_stats(
        self,
        output_dir: Path | str,
        action_dim: int = 32,
        use_delta_joint_actions: bool = True,
    ) -> Dict[str, Any]:
        """Fast low-dim OpenPi 32D `norm_stats.json` calculation without image decoding."""
        states = np.empty((len(self._index_map), 8), dtype=np.float32)
        chunks = np.empty((len(self._index_map), self.action_horizon, 8), dtype=np.float32)
        for idx, (ep_idx, rel_t) in enumerate(self._index_map):
            ep_meta = self.episodes[ep_idx]
            states[idx] = ep_meta.qpos[rel_t]
            chunks[idx] = self._get_action_chunk(ep_meta, rel_t)

        payload = compute_openpi_norm_stats_from_arrays(
            states_8d=states,
            action_chunks_8d=chunks,
            action_dim=action_dim,
            use_delta_joint_actions=use_delta_joint_actions,
        )
        saved_path = save_openpi_norm_stats(payload, output_dir)
        return {
            "norm_stats_path": str(saved_path),
            "num_samples": len(self._index_map),
            "use_delta_joint_actions": use_delta_joint_actions,
            "action_dim": action_dim,
            "norm_stats": payload["norm_stats"],
        }


class WeightedIndexDataset:
    """Deterministic epoch-level weighted index wrapper implementing Eq. (1) `lambda` in OpenPi."""

    def __init__(self, base_dataset: TrajPi0Dataset, seed: int = 42) -> None:
        self.base = base_dataset
        weights = base_dataset.sample_weights()
        if np.allclose(weights, weights[0]):
            self._indices = np.arange(len(base_dataset), dtype=np.int64)
        else:
            probs = weights / np.sum(weights)
            rng = np.random.default_rng(seed)
            self._indices = rng.choice(len(base_dataset), size=len(base_dataset), replace=True, p=probs)

    def __len__(self) -> int:
        return int(self._indices.shape[0])

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        return self.base[int(self._indices[int(idx)])]
