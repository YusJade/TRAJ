"""E3: grasp_position_offset - applies cm-level translational XY offset to grasp target pose."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Dict, List, Tuple
import numpy as np

from ..core.types import PrimitiveCommand
from ..envs.maniskill_env import SingleArmEnvBase
from .base import ErrorInjector


class GraspPositionOffsetInjector(ErrorInjector):
    """E3 (`grasp_position_offset`): shifts target grasp pose by `delta_p_trans`."""

    def __init__(
        self,
        probability: float = 1.0,
        offset_range_m: Tuple[float, float] = (0.025, 0.048),
    ) -> None:
        super().__init__(name="grasp_position_offset", target_stage="grasp", probability=probability)
        d_min, d_max = float(offset_range_m[0]), float(offset_range_m[1])
        self.offset_range_m = (min(d_min, d_max), max(d_min, d_max))

    def mutate_stage_commands(
        self,
        commands: List[PrimitiveCommand],
        env: SingleArmEnvBase,
        rng: np.random.Generator,
    ) -> Tuple[List[PrimitiveCommand], Dict[str, Any]]:
        angle = float(rng.uniform(0.0, 2.0 * np.pi))
        mag = float(rng.uniform(self.offset_range_m[0], self.offset_range_m[1]))
        offset = np.array([mag * np.cos(angle), mag * np.sin(angle), 0.0], dtype=np.float64)

        mutated: List[PrimitiveCommand] = []
        onset_marked = False
        for cmd in commands:
            c = deepcopy(cmd)
            if c.primitive_type == "move_pose" and c.target_pose is not None:
                c.target_pose = np.asarray(c.target_pose, dtype=np.float64).copy()
                c.target_pose[:3] += offset
                if c.metadata.get("substage") == "approach_grasp":
                    c.phase = "error_attempt"
            elif c.primitive_type == "set_gripper" and c.metadata.get("substage") == "close_gripper":
                c.phase = "error_attempt"
                if not onset_marked:
                    c.error_onset_marker = "grasp_position_offset"
                    onset_marked = True
            mutated.append(c)

        params = {
            "error_code": "E3",
            "offset_x_mm": float(offset[0] * 1000.0),
            "offset_y_mm": float(offset[1] * 1000.0),
            "offset_magnitude_mm": float(mag * 1000.0),
        }
        return mutated, params
