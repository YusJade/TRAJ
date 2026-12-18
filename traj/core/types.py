"""Data structures and SE(3) pose utilities for TRAJ."""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Dict, List, Optional
import numpy as np


# ---------------------------------------------------------------------------
# SE(3) Pose [x, y, z, qw, qx, qy, qz] helpers (pure NumPy, SAPIEN-compatible)
# ---------------------------------------------------------------------------

def quat_normalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype=np.float64)
    norm = np.linalg.norm(q)
    if norm < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / norm


def quat_conjugate(q: np.ndarray) -> np.ndarray:
    q = quat_normalize(q)
    return np.array([q[0], -q[1], -q[2], -q[3]], dtype=np.float64)


def quat_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product in wxyz convention."""
    w1, x1, y1, z1 = quat_normalize(q1)
    w2, x2, y2, z2 = quat_normalize(q2)
    return quat_normalize(
        np.array(
            [
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
            ],
            dtype=np.float64,
        )
    )


def quat_rotate_vec(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    v = np.asarray(v, dtype=np.float64)
    vq = np.array([0.0, v[0], v[1], v[2]], dtype=np.float64)
    # Manual unnormalized Hamilton product because vq has non-unit length
    w1, x1, y1, z1 = quat_normalize(q)
    w2, x2, y2, z2 = vq
    t = np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )
    w3, x3, y3, z3 = quat_conjugate(q)
    out = np.array(
        [
            t[0] * x3 + t[1] * w3 + t[2] * z3 - t[3] * y3,
            t[0] * y3 - t[1] * z3 + t[2] * w3 + t[3] * x3,
            t[0] * z3 + t[1] * y3 - t[2] * x3 + t[3] * w3,
        ],
        dtype=np.float64,
    )
    return out


def euler_to_quat_wxyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Intrinsic XYZ / extrinsic ZYX Euler angles (radians) -> wxyz quaternion."""
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return quat_normalize(
        np.array(
            [
                cr * cp * cy + sr * sp * sy,
                sr * cp * cy - cr * sp * sy,
                cr * sp * cy + sr * cp * sy,
                cr * cp * sy - sr * sp * cy,
            ],
            dtype=np.float64,
        )
    )


def quat_angle_diff_deg(q1: np.ndarray, q2: np.ndarray) -> float:
    """Geodesic angular difference between two wxyz quaternions in degrees."""
    q1n = quat_normalize(q1)
    q2n = quat_normalize(q2)
    dot = min(1.0, max(-1.0, abs(float(np.dot(q1n, q2n)))))
    return math.degrees(2.0 * math.acos(dot))


def pose7_compose(p1: np.ndarray, p2: np.ndarray) -> np.ndarray:
    """Compose two 7D poses [x, y, z, qw, qx, qy, qz]: T_1 * T_2."""
    p1 = np.asarray(p1, dtype=np.float64)
    p2 = np.asarray(p2, dtype=np.float64)
    pos = p1[:3] + quat_rotate_vec(p1[3:7], p2[:3])
    quat = quat_multiply(p1[3:7], p2[3:7])
    return np.concatenate([pos, quat])


def pose7_inverse(p: np.ndarray) -> np.ndarray:
    """Invert a 7D pose [x, y, z, qw, qx, qy, qz]."""
    p = np.asarray(p, dtype=np.float64)
    q_inv = quat_conjugate(p[3:7])
    pos_inv = -quat_rotate_vec(q_inv, p[:3])
    return np.concatenate([pos_inv, q_inv])


# ---------------------------------------------------------------------------
# Trajectory & Planner primitives
# ---------------------------------------------------------------------------

@dataclass
class PrimitiveCommand:
    """A semantic motion-planner primitive node that can be hooked by E1-E4 injectors."""

    stage_name: str  # e.g. "pre_grasp", "grasp", "lift", "align", "place", "insert", "retreat"
    primitive_type: str  # "move_pose" | "set_gripper" | "hold"
    target_pose: Optional[np.ndarray] = None  # [x, y, z, qw, qx, qy, qz]
    gripper_state: Optional[float] = None  # +1.0 open / -1.0 closed (normalized or joint target)
    use_screw: bool = True
    steps: int = 16
    phase: str = "normal"
    error_onset_marker: Optional[str] = None
    target_object: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class AttemptRecord:
    """FRBench-aligned attempt metadata for an injected or policy-induced failure."""

    attempt_id: int
    injector: str  # e.g. "premature_close", "grasp_slip", ..., or "policy_timeout"
    inject_decision_frame: int = -1
    error_onset_frame: int = -1
    error_detected_frame: int = -1
    recovery_start_frame: int = -1
    recovery_end_frame: int = -1
    end_status: str = "no_failure"  # "recovered" | "recovery_failed" | "no_failure"
    onset_reason: str = ""
    parameters: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "attempt_id": self.attempt_id,
            "injector": self.injector,
            "inject_decision_frame": self.inject_decision_frame,
            "error_onset_frame": self.error_onset_frame,
            "error_detected_frame": self.error_detected_frame,
            "recovery_start_frame": self.recovery_start_frame,
            "recovery_end_frame": self.recovery_end_frame,
            "end_status": self.end_status,
            "onset_reason": self.onset_reason,
            "metadata": dict(self.parameters),
        }


@dataclass
class FrameRecord:
    """Single recorded simulation step aligned with Pi0 single-arm observations & actions."""

    qpos: np.ndarray  # float32 [8]
    qvel: np.ndarray  # float32 [8]
    ee_pose: np.ndarray  # float32 [7]
    exterior_rgb: np.ndarray  # uint8 [H, W, 3]
    wrist_rgb: np.ndarray  # uint8 [H, W, 3]
    action: np.ndarray  # float32 [8]
    phase: str = "normal"
    is_error_frame: bool = False
    is_recovery_frame: bool = False
    timestamp: float = 0.0


@dataclass
class EpisodeOutcome:
    """Summary returned after saving or discarding a collected episode."""

    episode_id: int
    task_id: str
    split: str
    seed: int
    source: str
    category: str
    success: bool
    total_frames: int
    contains_perturbation: bool = False
    perturbation_type: str = ""
    contains_recovery: bool = False
    recovery_success: bool = False
    error_onset_frame: int = -1
    error_detected_frame: int = -1
    recovery_start_frame: int = -1
    recovery_end_frame: int = -1
    hdf5_path: Optional[str] = None
    video_path: Optional[str] = None
    metadata_path: Optional[str] = None

    def to_summary_dict(self) -> Dict[str, Any]:
        rollout_frames = (
            self.recovery_start_frame
            if (self.contains_recovery and self.recovery_start_frame >= 0)
            else self.total_frames
        )
        recovery_frames = (
            max(0, self.total_frames - self.recovery_start_frame)
            if (self.contains_recovery and self.recovery_start_frame >= 0)
            else 0
        )
        return {
            "episode_id": self.episode_id,
            "task_id": self.task_id,
            "split": self.split,
            "seed": self.seed,
            "source": self.source,
            "category": self.category,
            "success": self.success,
            "total_frames": self.total_frames,
            "contains_perturbation": self.contains_perturbation,
            "perturbation_type": self.perturbation_type,
            "contains_recovery": self.contains_recovery,
            "recovery_success": self.recovery_success,
            "error_onset_frame": self.error_onset_frame,
            "error_detected_frame": self.error_detected_frame,
            "recovery_start_frame": self.recovery_start_frame,
            "recovery_end_frame": self.recovery_end_frame,
            "rollout_frame_count": rollout_frames,
            "recovery_frame_count": recovery_frames,
            "hdf5_path": self.hdf5_path,
            "video_path": self.video_path,
            "metadata_path": self.metadata_path,
        }
