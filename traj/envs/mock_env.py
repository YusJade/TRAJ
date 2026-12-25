"""Physics-aware Mock single-arm ManiSkill environment for GPU-free testing & dry runs.

Accurately models:
- 7-DoF arm + 1-DoF gripper (`8D pd_joint_pos`) invertible kinematics to 7D TCP pose
- Contact & grasp conditions (distance tolerance, orientation mismatch limit, premature close collision)
- Slip / drop under forced gripper opening during lift, with gravity returning dropped objects to tabletop
- Task completion checks for `StackCube-v1` (cubeA stacked & released on cubeB) and
  `PlugCharger-v1` (plug coaxially inserted into receptacle within positional & angular clearance)
- Dual RGB camera rendering (`exterior_rgb` + `wrist_rgb`) reflecting live robot & object positions
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple
import numpy as np

from ..core.seed_manager import validate_seed
from ..core.types import (
    build_ee_rot6d_state,
    euler_to_quat_wxyz,
    pose7_compose,
    pose7_inverse,
    quat_angle_diff_deg,
    quat_normalize,
)
from .maniskill_env import SingleArmEnvBase


# Top-down Panda grasp orientation: gripper pointing -Z
DOWN_GRASP_QUAT = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)


class MockSingleArmManiSkillEnv(SingleArmEnvBase):
    """Deterministic kinematic + contact mock of ManiSkill3 StackCube-v1 and PlugCharger-v1."""

    def __init__(
        self,
        task_id: str,
        split: str,
        config: Optional[Dict[str, Any]] = None,
    ) -> None:
        super().__init__(task_id=task_id, split=split, config=config)
        self._qpos = np.zeros(8, dtype=np.float64)
        self._qvel = np.zeros(8, dtype=np.float64)
        self._tcp_pose = np.array([0.0, 0.0, 0.25, *DOWN_GRASP_QUAT], dtype=np.float64)

        # Scene actors
        self._cube_half_size = 0.02
        self._target_pose = np.zeros(7, dtype=np.float64)  # cubeA or charger_base
        self._secondary_pose = np.zeros(7, dtype=np.float64)  # cubeB or receptacle
        self._goal_pose = np.zeros(7, dtype=np.float64)
        self._plug_offset_in_charger = np.array([0.03, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)

        # Grasp attachment state
        self._is_grasping = False
        self._T_tcp_to_target: Optional[np.ndarray] = None
        self._off_table = False

    # ------------------------------------------------------------------
    # Bijective mapping between 7D arm qpos and 7D TCP pose for mock arm
    # ------------------------------------------------------------------
    @staticmethod
    def _qpos_to_tcp_pose(qpos8: np.ndarray) -> np.ndarray:
        pos = np.asarray(qpos8[:3], dtype=np.float64)
        # Encode quaternion offset from DOWN_GRASP_QUAT via Euler angles in joints [3, 4, 5]
        roll, pitch, yaw = float(qpos8[3]), float(qpos8[4]), float(qpos8[5])
        q_local = euler_to_quat_wxyz(roll, pitch, yaw)
        # Compose with base top-down grasp frame
        pose_base = np.array([pos[0], pos[1], pos[2], *DOWN_GRASP_QUAT], dtype=np.float64)
        pose_rot = np.array([0.0, 0.0, 0.0, *q_local], dtype=np.float64)
        return pose7_compose(pose_base, pose_rot)

    def solve_ik_to_qpos(self, target_ee_pose: np.ndarray, gripper_cmd: float) -> Optional[np.ndarray]:
        target_ee_pose = np.asarray(target_ee_pose, dtype=np.float64)
        pos = target_ee_pose[:3]
        # Invert pose_base * pose_rot -> q_local = DOWN_GRASP_QUAT^{-1} * q_target
        base_only = np.array([0.0, 0.0, 0.0, *DOWN_GRASP_QUAT], dtype=np.float64)
        rel = pose7_compose(pose7_inverse(base_only), np.array([0.0, 0.0, 0.0, *quat_normalize(target_ee_pose[3:7])]))
        qw, qx, qy, qz = rel[3:7]
        # Extract roll, pitch, yaw
        sinr_cosp = 2.0 * (qw * qx + qy * qz)
        cosr_cosp = 1.0 - 2.0 * (qx * qx + qy * qy)
        roll = np.arctan2(sinr_cosp, cosr_cosp)

        sinp = np.clip(2.0 * (qw * qy - qz * qx), -1.0, 1.0)
        pitch = np.arcsin(sinp)

        siny_cosp = 2.0 * (qw * qz + qx * qy)
        cosy_cosp = 1.0 - 2.0 * (qy * qy + qz * qz)
        yaw = np.arctan2(siny_cosp, cosy_cosp)

        q7 = np.array([pos[0], pos[1], pos[2], roll, pitch, yaw, 0.0], dtype=np.float32)
        return np.concatenate([q7, np.array([float(gripper_cmd)], dtype=np.float32)])

    def plan_pose_trajectory(
        self,
        target_ee_pose: np.ndarray,
        gripper_cmd: float,
        use_screw: bool = True,
        num_steps: int = 12,
    ) -> Optional[np.ndarray]:
        goal_q = self.solve_ik_to_qpos(target_ee_pose, gripper_cmd)
        if goal_q is None:
            return None
        start_q = self._qpos.astype(np.float32)
        dist = float(np.linalg.norm(goal_q[:6] - start_q[:6]))
        steps = max(4, min(24, int(np.ceil(dist / 0.02)) if dist > 1e-4 else 4))
        if num_steps:
            steps = max(4, min(steps, int(num_steps)))
        alphas = np.linspace(1.0 / steps, 1.0, steps, dtype=np.float32)[:, None]
        arm_interp = start_q[:7][None, :] * (1.0 - alphas) + goal_q[:7][None, :] * alphas
        grip_col = np.full((steps, 1), float(gripper_cmd), dtype=np.float32)
        return np.concatenate([arm_interp, grip_col], axis=1)

    def reset(self, seed: int) -> Dict[str, Any]:
        valid_seed = validate_seed(seed, self.split)
        self.current_seed = valid_seed
        self.step_count = 0
        self._is_grasping = False
        self._T_tcp_to_target = None
        self._off_table = False

        rng = np.random.default_rng(valid_seed)
        # Initial home pose: gripper open (+1.0)
        self._qpos = np.array([0.0, 0.0, 0.24, 0.0, 0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        self._home_qpos = self._qpos[:7].astype(np.float32).copy()
        self._qvel = np.zeros(8, dtype=np.float64)
        self._tcp_pose = self._qpos_to_tcp_pose(self._qpos)
        self._home_ee_pose = self._tcp_pose.copy()

        if self.task_id == "StackCube-v1":
            ax, ay = rng.uniform(-0.10, -0.02), rng.uniform(-0.10, 0.10)
            bx, by = rng.uniform(0.03, 0.11), rng.uniform(-0.10, 0.10)
            yaw_a = rng.uniform(-0.35, 0.35)
            yaw_b = rng.uniform(-0.35, 0.35)
            self._target_pose = np.array([ax, ay, self._cube_half_size, *euler_to_quat_wxyz(0.0, 0.0, yaw_a)])
            self._secondary_pose = np.array([bx, by, self._cube_half_size, *euler_to_quat_wxyz(0.0, 0.0, yaw_b)])
            self._goal_pose = self._secondary_pose.copy()
            self._goal_pose[2] = self._cube_half_size * 3.0
        else:  # PlugCharger-v1
            cx, cy = rng.uniform(-0.10, -0.02), rng.uniform(-0.08, 0.08)
            yaw_c = rng.uniform(-0.4, 0.4)
            self._target_pose = np.array([cx, cy, 0.02, *euler_to_quat_wxyz(0.0, 0.0, yaw_c)])
            rx, ry, rz = 0.14, float(rng.uniform(-0.05, 0.05)), 0.08
            self._secondary_pose = np.array([rx, ry, rz, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            # Goal pose for plug prongs inside receptacle
            self._goal_pose = np.array([rx - 0.005, ry, rz, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)

        return self.get_obs()

    def _desired_grasp_tcp_quat(self) -> np.ndarray:
        """Expected top-down TCP quaternion aligned with target object's yaw."""
        # Target object pose has local orientation q_obj; top-down grasp matches object yaw
        obj_pose = np.array([0.0, 0.0, 0.0, *self._target_pose[3:7]], dtype=np.float64)
        down_pose = np.array([0.0, 0.0, 0.0, *DOWN_GRASP_QUAT], dtype=np.float64)
        return pose7_compose(obj_pose, down_pose)[3:7]

    def step(self, action: np.ndarray) -> Tuple[Dict[str, Any], float, bool, bool, Dict[str, Any]]:
        act = np.asarray(action, dtype=np.float64).reshape(-1)
        if act.shape[0] != self.action_dim:
            raise ValueError(f"Expected {self.action_dim}D {self.control_mode} action, got shape {act.shape}.")

        prev_qpos = self._qpos.copy()
        prev_grip_closed = prev_qpos[7] <= 0.0

        if self.control_mode == "pd_ee_delta_pose":
            pos_lim, rot_lim = self.get_ee_delta_limits()
            dpos = np.clip(act[:3], -1.0, 1.0) * pos_lim
            drot = np.clip(act[3:6], -1.0, 1.0) * rot_lim
            q_delta = euler_to_quat_wxyz(float(drot[0]), float(drot[1]), float(drot[2]))
            next_pos = self._tcp_pose[:3] + dpos
            next_quat = pose7_compose(
                np.array([0.0, 0.0, 0.0, *q_delta], dtype=np.float64),
                np.array([0.0, 0.0, 0.0, *self._tcp_pose[3:7]], dtype=np.float64),
            )[3:7]
            target_tcp = np.concatenate([next_pos, next_quat])
            ik_q = self.solve_ik_to_qpos(target_tcp, float(np.clip(act[6], -1.0, 1.0)))
            if ik_q is not None:
                self._qpos[:7] = ik_q[:7].astype(np.float64)
            self._qpos[7] = float(np.clip(act[6], -1.0, 1.0))
            self._qvel = self._qpos - prev_qpos
            self._tcp_pose = target_tcp
        else:
            # PD step towards commanded joint targets
            max_delta = 0.06
            delta_arm = np.clip(act[:7] - self._qpos[:7], -max_delta, max_delta)
            self._qpos[:7] = self._qpos[:7] + delta_arm
            self._qpos[7] = float(np.clip(act[7], -1.0, 1.0))
            self._qvel = self._qpos - prev_qpos
            self._tcp_pose = self._qpos_to_tcp_pose(self._qpos)

        now_grip_closed = self._qpos[7] <= 0.0

        if self._is_grasping:
            if not now_grip_closed:
                # Gripper opened -> release object!
                self._is_grasping = False
                self._T_tcp_to_target = None
                self._settle_dropped_object()
            else:
                assert self._T_tcp_to_target is not None
                self._target_pose = pose7_compose(self._tcp_pose, self._T_tcp_to_target)
        else:
            # Attempt grasp only when transitioning from open -> closed (prevents premature-close bulldozing!)
            if (not prev_grip_closed) and now_grip_closed and (not self._off_table):
                pos_err = float(np.linalg.norm(self._tcp_pose[:3] - self._target_pose[:3]))
                xy_err = float(np.linalg.norm(self._tcp_pose[:2] - self._target_pose[:2]))
                z_err = abs(float(self._tcp_pose[2] - self._target_pose[2]))

                expected_q = self._desired_grasp_tcp_quat()
                ang_err = quat_angle_diff_deg(self._tcp_pose[3:7], expected_q)
                if self.task_id == "StackCube-v1":
                    # Cube has 4-fold yaw symmetry around Z, so check min over 0/90/180/270 deg Z rotations
                    ang_candidates = []
                    for k in range(4):
                        q_sym = pose7_compose(
                            np.array([0.0, 0.0, 0.0, *self._target_pose[3:7]]),
                            np.array([0.0, 0.0, 0.0, *euler_to_quat_wxyz(0.0, 0.0, k * np.pi / 2.0)]),
                        )[3:7]
                        q_grasp_sym = pose7_compose(
                            np.array([0.0, 0.0, 0.0, *q_sym]),
                            np.array([0.0, 0.0, 0.0, *DOWN_GRASP_QUAT]),
                        )[3:7]
                        ang_candidates.append(quat_angle_diff_deg(self._tcp_pose[3:7], q_grasp_sym))
                    ang_err = min(ang_candidates)

                if xy_err <= 0.020 and z_err <= 0.022 and pos_err <= 0.026 and ang_err <= 24.0:
                    self._is_grasping = True
                    self._T_tcp_to_target = pose7_compose(pose7_inverse(self._tcp_pose), self._target_pose)
                elif pos_err <= 0.048:
                    # Physical disturbance from misgrasp / corner collision nudges object slightly on table
                    push_dir = self._target_pose[:2] - self._tcp_pose[:2]
                    norm = float(np.linalg.norm(push_dir))
                    if norm > 1e-6:
                        self._target_pose[:2] += (push_dir / norm) * 0.008
                    self._settle_dropped_object()
            elif not self._is_grasping:
                self._settle_dropped_object()

        self.step_count += 1
        succ = self.is_success()
        reward = 1.0 if succ else 0.0
        terminated = False
        truncated = self.step_count >= self.max_steps
        info = {"success": succ, "is_grasping": self._is_grasping}
        return self.get_obs(), reward, terminated, truncated, info

    def _settle_dropped_object(self) -> None:
        if abs(self._target_pose[0]) > 0.45 or abs(self._target_pose[1]) > 0.45:
            self._off_table = True
            self._target_pose[2] = -0.20
            return

        if self.task_id == "StackCube-v1":
            xy_to_b = float(np.linalg.norm(self._target_pose[:2] - self._secondary_pose[:2]))
            if xy_to_b <= self._cube_half_size * 1.15 and self._target_pose[2] >= self._cube_half_size * 2.2:
                self._target_pose[2] = self._cube_half_size * 3.0
            else:
                self._target_pose[2] = self._cube_half_size
        else:
            # If already inserted into receptacle slot, stays supported in slot; else drops to tabletop
            plug_pose = self._current_plug_pose()
            pos_to_goal = float(np.linalg.norm(plug_pose[:3] - self._goal_pose[:3]))
            ang_to_goal = quat_angle_diff_deg(plug_pose[3:7], self._goal_pose[3:7])
            if pos_to_goal <= 0.014 and ang_to_goal <= 15.0:
                pass
            else:
                # Flatten onto tabletop keeping current yaw
                qw, qx, qy, qz = self._target_pose[3:7]
                yaw = float(np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)))
                self._target_pose[2] = 0.02
                self._target_pose[3:7] = euler_to_quat_wxyz(0.0, 0.0, yaw)

    def _current_plug_pose(self) -> np.ndarray:
        return pose7_compose(self._target_pose, self._plug_offset_in_charger)

    def force_knock_target_off_table(self) -> None:
        """Helper used in unrecoverable policy-failure simulation."""
        self._is_grasping = False
        self._T_tcp_to_target = None
        self._off_table = True
        self._target_pose = np.array([0.8, 0.8, -0.25, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    def is_success(self) -> bool:
        if self._off_table:
            return False
        if self.task_id == "StackCube-v1":
            xy_dist = float(np.linalg.norm(self._target_pose[:2] - self._secondary_pose[:2]))
            z_ok = abs(float(self._target_pose[2] - self._cube_half_size * 3.0)) <= 0.008
            return bool(xy_dist <= 0.018 and z_ok and (not self._is_grasping))
        else:  # PlugCharger-v1
            plug_pose = self._current_plug_pose()
            pos_err = float(np.linalg.norm(plug_pose[:3] - self._goal_pose[:3]))
            ang_err = quat_angle_diff_deg(plug_pose[3:7], self._goal_pose[3:7])
            return bool(pos_err <= 0.014 and ang_err <= 15.0)

    def _render_synthetic_cameras(self) -> Tuple[np.ndarray, np.ndarray]:
        h, w = self.image_size
        ext = np.full((h, w, 3), 235, dtype=np.uint8)
        wrist = np.full((h, w, 3), 220, dtype=np.uint8)

        def _world_to_px(xy: np.ndarray) -> Tuple[int, int]:
            px = int(np.clip((xy[0] + 0.25) / 0.50 * (w - 1), 4, w - 5))
            py = int(np.clip((xy[1] + 0.25) / 0.50 * (h - 1), 4, h - 5))
            return px, py

        # Draw goal/secondary in green, target in red, TCP in blue
        sx, sy = _world_to_px(self._secondary_pose[:2])
        ext[max(0, sy - 6) : min(h, sy + 6), max(0, sx - 6) : min(w, sx + 6)] = np.array([40, 180, 60], dtype=np.uint8)

        if not self._off_table:
            tx, ty = _world_to_px(self._target_pose[:2])
            ext[max(0, ty - 5) : min(h, ty + 5), max(0, tx - 5) : min(w, tx + 5)] = np.array(
                [210, 45, 45], dtype=np.uint8
            )
            # Wrist ego view relative to TCP
            rel_xy = self._target_pose[:2] - self._tcp_pose[:2]
            wx = int(np.clip(w // 2 + rel_xy[0] * 400, 5, w - 6))
            wy = int(np.clip(h // 2 + rel_xy[1] * 400, 5, h - 6))
            wrist[max(0, wy - 8) : min(h, wy + 8), max(0, wx - 8) : min(w, wx + 8)] = np.array(
                [210, 45, 45], dtype=np.uint8
            )
        else:
            # Dropped off table edge: visible in corner gutter far from goal
            ext[h - 12 : h - 3, 3:12] = np.array([150, 35, 35], dtype=np.uint8)

        ex, ey = _world_to_px(self._tcp_pose[:2])
        ext[max(0, ey - 3) : min(h, ey + 3), max(0, ex - 3) : min(w, ex + 3)] = np.array(
            [40, 90, 220], dtype=np.uint8
        )
        return ext, wrist

    def get_obs(self) -> Dict[str, Any]:
        ext_rgb, wrist_rgb = self._render_synthetic_cameras()
        qpos32 = self._qpos.astype(np.float32)
        qvel32 = self._qvel.astype(np.float32)
        return {
            "qpos": qpos32,
            "qvel": qvel32,
            "joint_position": qpos32[:7].copy(),
            "gripper_position": qpos32[7:8].copy(),
            "ee_pose": self._tcp_pose.astype(np.float32).copy(),
            "ee_rot6d": build_ee_rot6d_state(self._tcp_pose, float(qpos32[7])),
            "exterior_rgb": ext_rgb,
            "wrist_rgb": wrist_rgb,
            "instruction": self.instruction,
        }

    def get_privileged_state(self) -> Dict[str, Any]:
        state: Dict[str, Any] = {
            "task_id": self.task_id,
            "tcp_pose": self._tcp_pose.copy(),
            "arm_qpos": self._qpos[:7].copy(),
            "gripper_width": 0.08 if self._qpos[7] > 0.0 else 0.0,
            "table_z": 0.0,
            "is_success": self.is_success(),
            "target_pose": self._target_pose.copy(),
            "is_grasping_target": bool(self._is_grasping),
            "target_on_table": bool(not self._off_table),
        }
        if self.task_id == "StackCube-v1":
            state.update(
                {
                    "cubeA_pose": self._target_pose.copy(),
                    "cubeB_pose": self._secondary_pose.copy(),
                    "cube_half_size": self._cube_half_size,
                }
            )
        else:
            state.update(
                {
                    "charger_base_pose": self._target_pose.copy(),
                    "plug_pose": self._current_plug_pose(),
                    "goal_pose": self._goal_pose.copy(),
                    "receptacle_pose": self._secondary_pose.copy(),
                }
            )
        return state
