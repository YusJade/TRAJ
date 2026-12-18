"""E4: grasp_orientation_mismatch - non-symmetric yaw + tilt + lateral shift for symmetric & asymmetric objects."""

from __future__ import annotations

from copy import deepcopy
import math
from typing import Any, Dict, List, Tuple
import numpy as np

from ..core.types import PrimitiveCommand, euler_to_quat_wxyz, pose7_compose
from ..envs.maniskill_env import SingleArmEnvBase
from .base import ErrorInjector


class GraspOrientationMismatchInjector(ErrorInjector):
    """E4 (`grasp_orientation_mismatch`): applies R'_t = R_t * Delta_R_err and p'_t = p_t + delta_p_lat.

    Unlike original FRBench (which skipped symmetric objects), this injector uses a non-90-deg
    diagonal yaw (`32°–55°`) combined with a roll/pitch tilt (`12°–28°`) and lateral stabilizing
    shift so both `StackCube-v1` (4-fold Z-symmetric cube) and `PlugCharger-v1` reliably experience
    realistic finger-corner collision / misgrasp without trivial table penetration.
    """

    def __init__(
        self,
        probability: float = 1.0,
        yaw_range_deg: Tuple[float, float] = (34.0, 52.0),
        tilt_range_deg: Tuple[float, float] = (15.0, 26.0),
        lateral_shift_m: float = 0.015,
    ) -> None:
        super().__init__(name="grasp_orientation_mismatch", target_stage="grasp", probability=probability)
        self.yaw_range_deg = (min(yaw_range_deg), max(yaw_range_deg))
        self.tilt_range_deg = (min(tilt_range_deg), max(tilt_range_deg))
        self.lateral_shift_m = float(lateral_shift_m)

    def mutate_stage_commands(
        self,
        commands: List[PrimitiveCommand],
        env: SingleArmEnvBase,
        rng: np.random.Generator,
    ) -> Tuple[List[PrimitiveCommand], Dict[str, Any]]:
        yaw_sign = 1.0 if rng.uniform() < 0.5 else -1.0
        tilt_sign = 1.0 if rng.uniform() < 0.5 else -1.0
        yaw_deg = yaw_sign * float(rng.uniform(self.yaw_range_deg[0], self.yaw_range_deg[1]))
        tilt_deg = tilt_sign * float(rng.uniform(self.tilt_range_deg[0], self.tilt_range_deg[1]))

        delta_q = euler_to_quat_wxyz(
            roll=math.radians(tilt_deg),
            pitch=math.radians(0.4 * tilt_deg),
            yaw=math.radians(yaw_deg),
        )
        delta_rot_pose = np.array([0.0, 0.0, 0.0, *delta_q], dtype=np.float64)

        lat_angle = float(rng.uniform(0.0, 2.0 * np.pi))
        lateral_shift = np.array(
            [
                self.lateral_shift_m * math.cos(lat_angle),
                self.lateral_shift_m * math.sin(lat_angle),
                0.004,  # tiny upward clearance to prevent tilted finger from jamming into tabletop
            ],
            dtype=np.float64,
        )

        mutated: List[PrimitiveCommand] = []
        onset_marked = False
        for cmd in commands:
            c = deepcopy(cmd)
            if c.primitive_type == "move_pose" and c.target_pose is not None:
                orig = np.asarray(c.target_pose, dtype=np.float64)
                rotated = pose7_compose(orig, delta_rot_pose)
                rotated[:3] = orig[:3] + lateral_shift
                c.target_pose = rotated
                if c.metadata.get("substage") == "approach_grasp":
                    c.phase = "error_attempt"
            elif c.primitive_type == "set_gripper" and c.metadata.get("substage") == "close_gripper":
                c.phase = "error_attempt"
                if not onset_marked:
                    c.error_onset_marker = "grasp_orientation_mismatch"
                    onset_marked = True
            mutated.append(c)

        params = {
            "error_code": "E4",
            "yaw_deg": yaw_deg,
            "tilt_deg": tilt_deg,
            "lateral_shift_mm": float(self.lateral_shift_m * 1000.0),
        }
        return mutated, params
