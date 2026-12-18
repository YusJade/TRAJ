"""Episode step buffer, pre-recovery snapshot freezing, and disk finalization."""

from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

from .types import AttemptRecord, EpisodeOutcome, FrameRecord
from ..dataset.hdf5_io import (
    compute_error_stage_precise,
    compute_vcr_value_labels,
    save_episode_hdf5,
    save_episode_video,
)


class TrajectoryRecorder:
    """Buffers single-arm observations, actions, and recovery timeline labels for one episode."""

    def __init__(
        self,
        task_id: str,
        split: str,
        seed: int,
        instruction: str,
        source: str,
        save_video: bool = True,
        video_fps: int = 20,
    ) -> None:
        self.task_id = task_id
        self.split = split
        self.seed = int(seed)
        self.instruction = instruction
        self.source = source
        self.save_video = save_video
        self.video_fps = int(video_fps)

        self.frames: List[FrameRecord] = []
        self.attempts: List[AttemptRecord] = []
        self.current_phase: str = "normal"

    @property
    def num_frames(self) -> int:
        return len(self.frames)

    def set_phase(self, phase: str) -> None:
        self.current_phase = str(phase)

    def record_step(
        self,
        obs: Dict[str, Any],
        action: np.ndarray,
        phase: Optional[str] = None,
    ) -> int:
        """Append one transition and return its 0-based frame index."""
        ph = str(phase if phase is not None else self.current_phase)
        is_rec = ph.startswith("recovery")
        is_err = ph.startswith("error") or is_rec
        frame = FrameRecord(
            qpos=np.asarray(obs["qpos"], dtype=np.float32).copy(),
            qvel=np.asarray(obs.get("qvel", np.zeros(8, dtype=np.float32)), dtype=np.float32).copy(),
            ee_pose=np.asarray(obs["ee_pose"], dtype=np.float32).copy(),
            exterior_rgb=np.asarray(obs["exterior_rgb"], dtype=np.uint8).copy(),
            wrist_rgb=np.asarray(obs["wrist_rgb"], dtype=np.uint8).copy(),
            action=np.asarray(action, dtype=np.float32).copy(),
            phase=ph,
            is_error_frame=is_err,
            is_recovery_frame=is_rec,
            timestamp=float(len(self.frames)),
        )
        self.frames.append(frame)
        return len(self.frames) - 1

    def freeze_snapshot(self) -> List[FrameRecord]:
        """Freeze a deep copy of frames collected so far (used before planner takeover)."""
        return deepcopy(self.frames)

    def restore_snapshot(self, frozen_frames: List[FrameRecord]) -> None:
        """Discard any failed recovery frames and restore the clean pre-recovery rollout."""
        self.frames = deepcopy(frozen_frames)

    def trim_to_length(self, max_frames: int) -> None:
        if 0 <= max_frames < len(self.frames):
            self.frames = self.frames[:max_frames]

    def finalize(
        self,
        output_dir: Path | str,
        episode_id: int,
        category: str,
        success: bool,
        contains_perturbation: bool = False,
        perturbation_type: str = "",
        contains_recovery: bool = False,
        recovery_success: bool = False,
        error_onset_frame: int = -1,
        error_detected_frame: int = -1,
        recovery_start_frame: int = -1,
        recovery_end_frame: int = -1,
        extra_metadata: Optional[Dict[str, Any]] = None,
    ) -> EpisodeOutcome:
        """Write `data/episode{N}.hdf5`, `video/episode{N}.mp4`, and `metadata/episode{N}_metadata.json`."""
        if not self.frames:
            raise RuntimeError("Cannot finalize an empty TrajectoryRecorder with 0 frames.")

        out_root = Path(output_dir)
        hdf5_path = out_root / "data" / f"episode{episode_id}.hdf5"
        video_path = out_root / "video" / f"episode{episode_id}.mp4"
        meta_path = out_root / "metadata" / f"episode{episode_id}_metadata.json"

        total_frames = len(self.frames)
        if contains_recovery and recovery_start_frame >= 0 and recovery_end_frame < 0:
            recovery_end_frame = total_frames

        rollout_frames = (
            int(recovery_start_frame)
            if (contains_recovery and 0 <= recovery_start_frame <= total_frames)
            else total_frames
        )
        recovery_frames = (
            max(0, total_frames - int(recovery_start_frame))
            if (contains_recovery and 0 <= recovery_start_frame <= total_frames)
            else 0
        )

        qpos = np.stack([f.qpos for f in self.frames], axis=0)
        qvel = np.stack([f.qvel for f in self.frames], axis=0)
        ee_pose = np.stack([f.ee_pose for f in self.frames], axis=0)
        exterior_rgb = np.stack([f.exterior_rgb for f in self.frames], axis=0)
        wrist_rgb = np.stack([f.wrist_rgb for f in self.frames], axis=0)
        action = np.stack([f.action for f in self.frames], axis=0)
        phases = [f.phase for f in self.frames]
        is_error = np.array([f.is_error_frame for f in self.frames], dtype=np.bool_)
        is_recovery = np.array([f.is_recovery_frame for f in self.frames], dtype=np.bool_)

        stages_precise = compute_error_stage_precise(
            num_frames=total_frames,
            error_onset_frame=error_onset_frame,
            error_detected_frame=error_detected_frame,
            recovery_start_frame=recovery_start_frame,
            recovery_end_frame=recovery_end_frame,
            contains_recovery=contains_recovery,
            contains_perturbation=contains_perturbation,
        )
        value_labels = compute_vcr_value_labels(
            num_frames=total_frames,
            category=category,
            recovery_start_frame=recovery_start_frame,
            error_onset_frame=error_onset_frame,
        )

        attrs: Dict[str, Any] = {
            "episode_id": int(episode_id),
            "task_id": self.task_id,
            "split": self.split,
            "seed": int(self.seed),
            "source": self.source,
            "category": category,
            "instruction": self.instruction,
            "success": bool(success),
            "contains_perturbation": bool(contains_perturbation),
            "perturbation_type": str(perturbation_type),
            "contains_recovery": bool(contains_recovery),
            "recovery_success": bool(recovery_success),
            "error_onset_frame": int(error_onset_frame),
            "error_detected_frame": int(error_detected_frame),
            "recovery_start_frame": int(recovery_start_frame),
            "recovery_end_frame": int(recovery_end_frame),
            "rollout_frame_count": int(rollout_frames),
            "recovery_frame_count": int(recovery_frames),
            "total_frame_count": int(total_frames),
        }

        episode_payload = {
            "qpos": qpos,
            "qvel": qvel,
            "joint_position": qpos[:, :7],
            "gripper_position": qpos[:, 7:8],
            "ee_pose": ee_pose,
            "exterior_rgb": exterior_rgb,
            "wrist_rgb": wrist_rgb,
            "action": action,
            "phase": phases,
            "error_stage_precise": stages_precise,
            "is_error_frame": is_error,
            "is_recovery_frame": is_recovery,
            "value_label": value_labels,
        }
        save_episode_hdf5(hdf5_path, episode_payload, attrs)

        written_video: Optional[Path] = None
        if self.save_video:
            written_video = save_episode_video(
                video_path, exterior_rgb, wrist_rgb, fps=self.video_fps
            )

        outcome = EpisodeOutcome(
            episode_id=episode_id,
            task_id=self.task_id,
            split=self.split,
            seed=self.seed,
            source=self.source,
            category=category,
            success=success,
            total_frames=total_frames,
            contains_perturbation=contains_perturbation,
            perturbation_type=perturbation_type,
            contains_recovery=contains_recovery,
            recovery_success=recovery_success,
            error_onset_frame=error_onset_frame,
            error_detected_frame=error_detected_frame,
            recovery_start_frame=recovery_start_frame,
            recovery_end_frame=recovery_end_frame,
            hdf5_path=str(hdf5_path),
            video_path=str(written_video) if written_video else None,
            metadata_path=str(meta_path),
        )

        meta_path.parent.mkdir(parents=True, exist_ok=True)
        meta_doc = {
            "episode_summary": outcome.to_summary_dict(),
            "split_info": {
                "has_split_point": bool(contains_recovery and recovery_start_frame >= 0),
                "split_frame": int(recovery_start_frame) if contains_recovery else -1,
                "failure_prefix_slice": [0, int(recovery_start_frame)] if (contains_recovery and recovery_start_frame >= 0) else None,
                "recovery_suffix_slice": [int(recovery_start_frame), int(total_frames)] if (contains_recovery and recovery_start_frame >= 0) else None,
            },
            "error_recovery_data": {
                "attempts": [a.to_dict() for a in self.attempts],
                "final_phase": phases[-1],
                "frame_count": total_frames,
            },
            "extra": extra_metadata or {},
            "collection_timestamp": datetime.now(timezone.utc).isoformat(),
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta_doc, f, indent=2)

        return outcome
