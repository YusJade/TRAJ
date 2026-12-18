"""PAS-VF Trajectory Inference & RePO-VLA VCR Hindsight Dataset Relabeling."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
import numpy as np

from ..dataset.hdf5_io import compute_vcr_value_labels, load_episode_hdf5, update_episode_value_hdf5
from ..dataset.slicer import discover_hdf5_files
from .adapters import PASVFAdapterModel
from .encoders import FrozenDualTowerEncoder, create_frozen_encoder, extract_or_load_episode_features
from .trainer import load_pas_vf_config


class PASVFInferenceEngine:
    """Evaluates continuous semantic progress `V(tau_{0:t})` and VCR labels `v_hat_t` using a trained PAS-VF."""

    def __init__(
        self,
        checkpoint_dir: Path | str,
        encoder: Optional[FrozenDualTowerEncoder] = None,
        config: Optional[Dict[str, Any]] = None,
        cache_dir: Optional[Path | str] = None,
    ) -> None:
        self.checkpoint_dir = Path(checkpoint_dir)
        self.model = PASVFAdapterModel.load_checkpoint(self.checkpoint_dir)
        self.config = config or load_pas_vf_config()

        if encoder is not None:
            self.encoder = encoder
        else:
            merged_cfg = dict(self.config)
            if self.model.backbone_config:
                merged_cfg["backbone"] = dict(self.model.backbone_config)
            self.encoder = create_frozen_encoder(merged_cfg)

        self.cache_dir = cache_dir or self.config.get("backbone", {}).get("cache_dir")
        self.group_by = str(self.config.get("reference_cluster", {}).get("group_by", "task_id")).strip().lower()
        self.decay_alpha = float(self.config.get("hindsight_labeling", {}).get("decay_alpha", 3.0))

    def infer_episode(
        self,
        episode_data: Dict[str, Any],
        source_path: Optional[Path | str] = None,
        decay_alpha: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Run PAS-VF inference on one loaded episode dict.

        Returns:
          - `pas_vf_progress`: float32 `[T]` continuous semantic progress `V(tau_{0:t})` in `[0, 1]`
          - `text_similarity`: float32 `[T]` direct `CosSim(z_t^v, z^l)` curve
          - `vcr_value_label`: float32 `[T]` VCR training label `v_hat_t` (using learned `V(tau_fail)` for pure fails)
          - `episode_score`: float `V(tau)` at final frame `T-1` (`max_{z in C_ref} CosSim(z_{T-1}^v, z)`)
        """
        attrs = episode_data.get("attrs", {})
        feats = extract_or_load_episode_features(
            encoder=self.encoder,
            episode_data=episode_data,
            source_path=source_path,
            cache_dir=self.cache_dir,
        )

        group_key = (
            str(attrs.get("instruction", attrs.get("task_id", "default")))
            if self.group_by == "instruction"
            else str(attrs.get("task_id", "default"))
        )
        est = self.model.estimate_progress_curve(
            vis_prefixes=feats["visual_prefixes"],
            group_key=group_key,
            txt_embed=feats["text_embed"],
        )
        progress = est["progress"]  # [T]
        text_sim = est["text_similarity"]  # [T]
        num_frames = int(progress.shape[0])

        # Eq. (3): Self-referential episode score V(tau_fail) = max_{z in C_ref} CosSim(z_{tau_fail}^v, z)
        episode_score = float(progress[-1]) if num_frames > 0 else 0.0

        alpha = float(decay_alpha if decay_alpha is not None else self.decay_alpha)
        vcr_labels = compute_vcr_value_labels(
            num_frames=num_frames,
            category=str(attrs.get("category", "rollout_fail")),
            recovery_start_frame=int(attrs.get("recovery_start_frame", -1)),
            error_onset_frame=int(attrs.get("error_onset_frame", -1)),
            v_fail_base=episode_score,
            decay_alpha=alpha,
        )

        return {
            "pas_vf_progress": progress,
            "text_similarity": text_sim,
            "vcr_value_label": vcr_labels,
            "episode_score": episode_score,
            "peak_progress": float(np.max(progress)) if num_frames > 0 else 0.0,
            "group_key": group_key,
        }

    def infer_directory(
        self,
        input_dirs: Sequence[Path | str],
        write_back: bool = True,
        output_report_path: Optional[Path | str] = None,
        decay_alpha: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Batch-evaluate PAS-VF across one or more directories and optionally write back into HDF5."""
        files: List[Path] = []
        for d in input_dirs:
            files.extend(discover_hdf5_files(d))
        if not files:
            raise ValueError(f"No HDF5 episodes found under {list(input_dirs)}.")

        records: List[Dict[str, Any]] = []
        for fpath in files:
            ep = load_episode_hdf5(fpath)
            res = self.infer_episode(ep, source_path=fpath, decay_alpha=decay_alpha)
            if write_back:
                update_episode_value_hdf5(
                    hdf5_path=fpath,
                    pas_vf_progress=res["pas_vf_progress"],
                    value_label=res["vcr_value_label"],
                    pas_vf_episode_score=res["episode_score"],
                )
            attrs = ep["attrs"]
            records.append(
                {
                    "hdf5_path": str(fpath),
                    "task_id": str(attrs.get("task_id", "")),
                    "split": str(attrs.get("split", "")),
                    "seed": int(attrs.get("seed", -1)),
                    "category": str(attrs.get("category", "")),
                    "success": bool(attrs.get("success", False)),
                    "num_frames": int(res["pas_vf_progress"].shape[0]),
                    "initial_progress": float(res["pas_vf_progress"][0]),
                    "peak_progress": res["peak_progress"],
                    "terminal_progress": res["episode_score"],
                    "mean_vcr_label": float(np.mean(res["vcr_value_label"])),
                    "wrote_back_hdf5": bool(write_back),
                }
            )

        report = {
            "checkpoint_dir": str(self.checkpoint_dir),
            "total_episodes": len(records),
            "write_back": bool(write_back),
            "episodes": records,
        }
        if output_report_path is not None:
            out_p = Path(output_report_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            with open(out_p, "w", encoding="utf-8") as f:
                json.dump(report, f, indent=2)
        return report
