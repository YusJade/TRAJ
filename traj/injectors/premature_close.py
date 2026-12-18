"""E1: premature_close - closes gripper early along the pre-grasp -> grasp path."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple
import numpy as np

from ..core.types import PrimitiveCommand
from ..envs.maniskill_env import SingleArmEnvBase
from .base import ErrorInjector


class PrematureCloseInjector(ErrorInjector):
    """E1 (`premature_close`): overrides gripper to close mid-approach before reaching target."""

    def __init__(
        self,
        probability: float = 1.0,
        close_ratio: float = 0.45,
        hold_steps: int = 12,
    ) -> None:
        super().__init__(name="premature_close", target_stage="grasp", probability=probability)
        self.close_ratio = float(np.clip(close_ratio, 0.1, 0.85))
        self.hold_steps = max(4, int(hold_steps))

    def mutate_stage_commands(
        self,
        commands: List[PrimitiveCommand],
        env: SingleArmEnvBase,
        rng: np.random.Generator,
    ) -> Tuple[List[PrimitiveCommand], Dict[str, Any]]:
        robot_cfg = env.config.get("robot", {})
        grip_open = float(robot_cfg.get("gripper_open", 0.04))
        grip_closed = float(robot_cfg.get("gripper_closed", -1.0))

        pre_pose = None
        grasp_pose = None
        for cmd in commands:
            if "pre_grasp_pose" in cmd.metadata:
                pre_pose = np.asarray(cmd.metadata["pre_grasp_pose"], dtype=np.float64).copy()
            if "grasp_pose" in cmd.metadata:
                grasp_pose = np.asarray(cmd.metadata["grasp_pose"], dtype=np.float64).copy()

        if pre_pose is None or grasp_pose is None:
            st = env.get_privileged_state()
            grasp_pose = st["target_pose"].copy()
            pre_pose = grasp_pose.copy()
            pre_pose[2] += 0.08

        ratio = float(np.clip(self.close_ratio + rng.uniform(-0.05, 0.05), 0.15, 0.65))
        mid_pose = pre_pose.copy()
        mid_pose[:3] = pre_pose[:3] + (grasp_pose[:3] - pre_pose[:3]) * ratio

        # Descend with already-closed fingers so fingers collide/miss instead of enclosing object
        mutated = [
            PrimitiveCommand(
                stage_name="grasp",
                primitive_type="set_gripper",
                gripper_state=grip_open,
                steps=3,
                phase="normal",
            ),
            PrimitiveCommand(
                stage_name="grasp",
                primitive_type="move_pose",
                target_pose=pre_pose,
                gripper_state=grip_open,
                use_screw=False,
                phase="normal",
            ),
            PrimitiveCommand(
                stage_name="grasp",
                primitive_type="move_pose",
                target_pose=mid_pose,
                gripper_state=grip_open,
                use_screw=True,
                phase="error_attempt",
            ),
            PrimitiveCommand(
                stage_name="grasp",
                primitive_type="set_gripper",
                gripper_state=grip_closed,
                steps=self.hold_steps,
                phase="error_attempt",
                error_onset_marker="premature_close",
            ),
            PrimitiveCommand(
                stage_name="grasp",
                primitive_type="move_pose",
                target_pose=grasp_pose,
                gripper_state=grip_closed,
                use_screw=True,
                phase="error_attempt",
            ),
        ]
        params = {
            "error_code": "E1",
            "close_ratio": ratio,
            "hold_steps": self.hold_steps,
            "early_close_z": float(mid_pose[2]),
        }
        return mutated, params
