"""Base stage-based motion planner with execution node hooking and in-place recovery."""

from __future__ import annotations

import abc
from typing import Callable, List, Optional, Tuple
import numpy as np

from ..core.recorder import TrajectoryRecorder
from ..core.types import AttemptRecord, PrimitiveCommand, pose7_compose
from ..envs.maniskill_env import SingleArmEnvBase

DOWN_GRASP_QUAT = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)

StageInterceptor = Callable[
    [str, List[PrimitiveCommand], SingleArmEnvBase, TrajectoryRecorder],
    Tuple[List[PrimitiveCommand], Optional[AttemptRecord]],
]


def compute_top_down_grasp_pose(
    obj_pose7: np.ndarray,
    z_offset: float = 0.0,
    yaw_symmetry_fold: int = 4,
) -> np.ndarray:
    """Compute top-down Panda TCP grasp pose with canonicalized minimal-rotation yaw.

    For 4-fold symmetric cubes (`yaw_symmetry_fold=4`), folds raw object yaw from
    `[-pi, pi]` into `[-pi/4, pi/4]` (`[-45 deg, +45 deg]`) so wrist joint_7 never
    exhibits multimodal 90/180/270-degree flips across nearby grasp locations.
    """
    obj_pose7 = np.asarray(obj_pose7, dtype=np.float64)
    qw, qx, qy, qz = [float(x) for x in obj_pose7[3:7]]
    # Extract yaw around world Z axis
    yaw = float(np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)))
    if yaw_symmetry_fold >= 2:
        period = (2.0 * np.pi) / float(yaw_symmetry_fold)
        yaw = float(((yaw + 0.5 * period) % period) - 0.5 * period)
    rot_only = np.array([0.0, 0.0, 0.0, np.cos(0.5 * yaw), 0.0, 0.0, np.sin(0.5 * yaw)], dtype=np.float64)
    down_only = np.array([0.0, 0.0, 0.0, *DOWN_GRASP_QUAT], dtype=np.float64)
    grasp_q = pose7_compose(rot_only, down_only)[3:7]
    pos = obj_pose7[:3].copy()
    pos[2] += float(z_offset)
    return np.concatenate([pos, grasp_q])


class BaseTaskPlanner(abc.ABC):
    """Hierarchical motion planner supporting stage-level E1-E4 interception and live recovery."""

    def __init__(self, env: SingleArmEnvBase) -> None:
        self.env = env
        robot_cfg = env.config.get("robot", {})
        self.gripper_open_val: float = float(robot_cfg.get("gripper_open", 0.04))
        self.gripper_closed_val: float = float(robot_cfg.get("gripper_closed", -1.0))
        self._current_gripper_cmd: float = self.gripper_open_val

    def _execute_primitive_ee_delta(
        self,
        cmd: PrimitiveCommand,
        recorder: Optional[TrajectoryRecorder] = None,
        attempt_to_mark_onset: Optional[AttemptRecord] = None,
    ) -> bool:
        """Execute one `PrimitiveCommand` via closed-loop Cartesian servo inside `pd_ee_delta_pose`."""
        onset_recorded = False

        def _record_and_step(act7: np.ndarray) -> None:
            nonlocal onset_recorded
            obs_before = self.env.get_obs()
            if recorder is not None:
                frame_idx = recorder.record_step(obs_before, act7, phase=cmd.phase)
                if (
                    cmd.error_onset_marker
                    and attempt_to_mark_onset is not None
                    and not onset_recorded
                    and attempt_to_mark_onset.error_onset_frame < 0
                ):
                    attempt_to_mark_onset.error_onset_frame = frame_idx
                    attempt_to_mark_onset.onset_reason = f"marker:{cmd.error_onset_marker}"
                    onset_recorded = True
            self.env.step(act7)

        if cmd.primitive_type == "move_pose":
            if cmd.target_pose is None:
                raise ValueError("move_pose command requires target_pose.")
            substage = str(cmd.metadata.get("substage", "")) if isinstance(cmd.metadata, dict) else ""
            # Tighter precision and gentler speed during vertical approach / place
            is_precision = bool(cmd.use_screw) or substage in ("approach_grasp", "place")
            pos_tol = 0.0025 if is_precision else 0.005
            rot_tol = 0.025 if is_precision else 0.04
            max_pos_step = 0.028 if is_precision else 0.042
            max_rot_step = 0.075 if is_precision else 0.095
            max_servo_steps = 45
            prev_err = float("inf")
            stall_count = 0

            for _ in range(max_servo_steps):
                if self.env.step_count >= self.env.max_steps:
                    break
                act7, pos_err, rot_err = self.env.compute_ee_delta_action(
                    target_ee_pose=cmd.target_pose,
                    gripper_cmd=self._current_gripper_cmd,
                    kp_pos=1.6,
                    kp_rot=1.6,
                    max_pos_step=max_pos_step,
                    max_rot_step=max_rot_step,
                )
                if pos_err <= pos_tol and rot_err <= rot_tol:
                    break
                _record_and_step(act7)
                # Track convergence stall so we don't burn frames if physically blocked/settled
                combined_err = pos_err + 0.1 * rot_err
                if combined_err >= prev_err - 3e-4 and pos_err < 0.010 and rot_err < 0.08:
                    stall_count += 1
                    if stall_count >= 4:
                        break
                else:
                    stall_count = 0
                prev_err = min(prev_err, combined_err)
            return True

        if cmd.primitive_type in ("set_gripper", "hold"):
            n_steps = max(1, int(cmd.steps))
            act7 = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, float(self._current_gripper_cmd)], dtype=np.float32)
            for _ in range(n_steps):
                if self.env.step_count >= self.env.max_steps:
                    break
                _record_and_step(act7)
            return True

        raise ValueError(f"Unknown primitive_type '{cmd.primitive_type}'.")

    def execute_primitive(
        self,
        cmd: PrimitiveCommand,
        recorder: Optional[TrajectoryRecorder] = None,
        attempt_to_mark_onset: Optional[AttemptRecord] = None,
    ) -> bool:
        """Convert one `PrimitiveCommand` into env steps (`pd_joint_pos` or `pd_ee_delta_pose`) and record transitions."""
        if self.env.step_count >= self.env.max_steps:
            return False

        if cmd.gripper_state is not None:
            self._current_gripper_cmd = float(cmd.gripper_state)

        if getattr(self.env, "control_mode", "pd_joint_pos") == "pd_ee_delta_pose":
            return self._execute_primitive_ee_delta(
                cmd=cmd,
                recorder=recorder,
                attempt_to_mark_onset=attempt_to_mark_onset,
            )

        if cmd.primitive_type == "move_pose":
            if cmd.target_pose is None:
                raise ValueError("move_pose command requires target_pose.")
            traj = self.env.plan_pose_trajectory(
                target_ee_pose=cmd.target_pose,
                gripper_cmd=self._current_gripper_cmd,
                use_screw=cmd.use_screw,
            )
            if traj is None or len(traj) == 0:
                return False
            actions = traj
        elif cmd.primitive_type == "set_gripper":
            obs_now = self.env.get_obs()
            hold_q = np.asarray(obs_now["qpos"], dtype=np.float32).copy()
            hold_q[7] = float(self._current_gripper_cmd)
            n_steps = max(1, int(cmd.steps))
            actions = np.repeat(hold_q[None, :], n_steps, axis=0)
        elif cmd.primitive_type == "hold":
            obs_now = self.env.get_obs()
            hold_q = np.asarray(obs_now["qpos"], dtype=np.float32).copy()
            hold_q[7] = float(self._current_gripper_cmd)
            n_steps = max(1, int(cmd.steps))
            actions = np.repeat(hold_q[None, :], n_steps, axis=0)
        else:
            raise ValueError(f"Unknown primitive_type '{cmd.primitive_type}'.")

        onset_recorded = False
        for act in actions:
            if self.env.step_count >= self.env.max_steps:
                break
            obs_before = self.env.get_obs()
            if recorder is not None:
                frame_idx = recorder.record_step(obs_before, act, phase=cmd.phase)
                if (
                    cmd.error_onset_marker
                    and attempt_to_mark_onset is not None
                    and not onset_recorded
                    and attempt_to_mark_onset.error_onset_frame < 0
                ):
                    attempt_to_mark_onset.error_onset_frame = frame_idx
                    attempt_to_mark_onset.onset_reason = f"marker:{cmd.error_onset_marker}"
                    onset_recorded = True
            self.env.step(act)
        return True

    def execute_commands(
        self,
        commands: List[PrimitiveCommand],
        recorder: Optional[TrajectoryRecorder] = None,
        attempt: Optional[AttemptRecord] = None,
    ) -> bool:
        for cmd in commands:
            ok = self.execute_primitive(cmd, recorder=recorder, attempt_to_mark_onset=attempt)
            if not ok:
                return False
        return True

    def hold_stabilization_frames(
        self,
        num_frames: int,
        recorder: Optional[TrajectoryRecorder] = None,
        phase: str = "normal",
    ) -> None:
        if num_frames <= 0:
            return
        if getattr(self.env, "control_mode", "pd_joint_pos") != "pd_ee_delta_pose":
            obs = self.env.get_obs()
            self._current_gripper_cmd = float(obs["qpos"][7])
        cmd = PrimitiveCommand(
            stage_name="hold",
            primitive_type="hold",
            gripper_state=self._current_gripper_cmd,
            steps=int(num_frames),
            phase=phase,
        )
        self.execute_primitive(cmd, recorder=recorder)

    @abc.abstractmethod
    def run_expert_episode(
        self,
        recorder: TrajectoryRecorder,
        interceptor: Optional[StageInterceptor] = None,
    ) -> Tuple[bool, Optional[AttemptRecord]]:
        """Execute full expert plan with optional E1-E4 stage interception & automatic recovery."""

    def _safe_retract_to_home(
        self,
        recorder: Optional[TrajectoryRecorder],
        phase_prefix: str,
    ) -> None:
        """Smoothly retract arm back to home pose with gripper open."""
        if getattr(self.env, "control_mode", "pd_joint_pos") == "pd_ee_delta_pose":
            home_ee = getattr(self.env, "_home_ee_pose", None)
            if home_ee is None:
                return
            self._current_gripper_cmd = self.gripper_open_val
            retract_cmd = PrimitiveCommand(
                stage_name="safe_retract",
                primitive_type="move_pose",
                target_pose=np.asarray(home_ee, dtype=np.float64),
                gripper_state=self.gripper_open_val,
                use_screw=False,
                phase=f"{phase_prefix}_safe_retract",
            )
            self.execute_primitive(retract_cmd, recorder=recorder)
            return

        home = getattr(self.env, "_home_qpos", None)
        if home is None:
            return
        obs = self.env.get_obs()
        cur = np.asarray(obs["qpos"], dtype=np.float32)[:7]
        home_arr = np.asarray(home, dtype=np.float32)[:7]
        if float(np.linalg.norm(cur - home_arr)) < 1e-3:
            return
        steps = 24
        self._current_gripper_cmd = self.gripper_open_val
        for i in range(1, steps + 1):
            if self.env.step_count >= self.env.max_steps:
                break
            a = i / steps
            a = a * a * (3.0 - 2.0 * a)
            q = cur + (home_arr - cur) * a
            act = np.concatenate([q, [self.gripper_open_val]]).astype(np.float32)
            obs_before = self.env.get_obs()
            if recorder is not None:
                recorder.record_step(obs_before, act, phase=f"{phase_prefix}_safe_retract")
            self.env.step(act)

    @abc.abstractmethod
    def recover_from_current_state(
        self,
        recorder: Optional[TrajectoryRecorder] = None,
        phase_prefix: str = "recovery",
        safe_retract: bool = False,
    ) -> bool:
        """Execute live state-aware recovery from the current environment state to task completion."""
