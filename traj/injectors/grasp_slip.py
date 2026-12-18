"""E2: grasp_slip - forcefully opens gripper during lift to break contact and induce object slip."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np

from ..core.types import PrimitiveCommand
from ..envs.maniskill_env import SingleArmEnvBase
from .base import ErrorInjector


class GraspSlipInjector(ErrorInjector):
    """E2 (`grasp_slip`): releases gripper for a deterministic window during upward lift."""

    def __init__(
        self,
        probability: float = 1.0,
        force_open_steps: int = 24,
        lift_trigger_ratio: float = 0.25,
    ) -> None:
        super().__init__(name="grasp_slip", target_stage="lift", probability=probability)
        self.force_open_steps = max(6, int(force_open_steps))
        self.lift_trigger_ratio = float(np.clip(lift_trigger_ratio, 0.1, 0.7))

    def mutate_stage_commands(
        self,
        commands: List[PrimitiveCommand],
        env: SingleArmEnvBase,
        rng: np.random.Generator,
    ) -> Tuple[List[PrimitiveCommand], Dict[str, Any]]:
        robot_cfg = env.config.get("robot", {})
        grip_open = float(robot_cfg.get("gripper_open", 0.04))
        grip_closed = float(robot_cfg.get("gripper_closed", -1.0))

        st = env.get_privileged_state()
        origin_pose = st["tcp_pose"].copy()
        lift_z = 0.10
        for cmd in commands:
            if "origin_pose" in cmd.metadata:
                origin_pose = np.asarray(cmd.metadata["origin_pose"], dtype=np.float64).copy()
            if "lift_z" in cmd.metadata:
                lift_z = float(cmd.metadata["lift_z"])

        first_z = max(0.02, lift_z * self.lift_trigger_ratio)
        pose_slip = origin_pose.copy()
        pose_slip[2] += first_z
        pose_top = origin_pose.copy()
        pose_top[2] += lift_z

        mutated = [
            PrimitiveCommand(
                stage_name="lift",
                primitive_type="move_pose",
                target_pose=pose_slip,
                gripper_state=grip_closed,
                use_screw=True,
                phase="normal",
            ),
            PrimitiveCommand(
                stage_name="lift",
                primitive_type="set_gripper",
                gripper_state=grip_open,
                steps=self.force_open_steps,
                phase="error_attempt",
                error_onset_marker="grasp_slip",
            ),
            PrimitiveCommand(
                stage_name="lift",
                primitive_type="move_pose",
                target_pose=pose_top,
                gripper_state=grip_open,
                use_screw=True,
                phase="error_attempt",
            ),
        ]
        params = {
            "error_code": "E2",
            "force_open_steps": self.force_open_steps,
            "lift_trigger_ratio": self.lift_trigger_ratio,
            "slip_height_m": float(first_z),
        }
        return mutated, params
