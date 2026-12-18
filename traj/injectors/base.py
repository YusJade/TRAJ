"""Base ErrorInjector interface, error spec parser, and stage interception controller."""

from __future__ import annotations

import abc
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from ..core.recorder import TrajectoryRecorder
from ..core.types import AttemptRecord, PrimitiveCommand
from ..envs.maniskill_env import SingleArmEnvBase

ALL_ERROR_TYPES: Tuple[str, ...] = (
    "premature_close",
    "grasp_slip",
    "grasp_position_offset",
    "grasp_orientation_mismatch",
)


class ErrorInjector(abc.ABC):
    """Base class for E1-E4 physical perturbation operators."""

    def __init__(self, name: str, target_stage: str, probability: float = 1.0) -> None:
        self.name = name
        self.target_stage = target_stage  # "grasp" or "lift"
        self.probability = float(probability)

    @abc.abstractmethod
    def mutate_stage_commands(
        self,
        commands: List[PrimitiveCommand],
        env: SingleArmEnvBase,
        rng: np.random.Generator,
    ) -> Tuple[List[PrimitiveCommand], Dict[str, Any]]:
        """Override nominal stage commands to induce a reproducible physical breakdown."""


def parse_error_specs(spec_str: str) -> List[Tuple[str, float, List[float]]]:
    """Parse FRBench-style error specs, e.g. `premature_close:0.5,grasp_slip:0.5`."""
    if not spec_str or str(spec_str).strip().lower() == "all":
        return [(name, 0.25, []) for name in ALL_ERROR_TYPES]

    parsed: List[Tuple[str, float, List[float]]] = []
    for raw_item in str(spec_str).split(","):
        item = raw_item.strip()
        if not item:
            continue
        parts = [p.strip() for p in item.split(":")]
        name = parts[0]
        if name not in ALL_ERROR_TYPES:
            raise ValueError(f"Unknown error type '{name}'. Valid E1-E4 types: {list(ALL_ERROR_TYPES)}.")
        prob = float(parts[1]) if len(parts) >= 2 and parts[1] else 1.0
        extras = [float(x) for x in parts[2:] if x]
        parsed.append((name, prob, extras))
    if not parsed:
        raise ValueError(f"Empty error_types specification: '{spec_str}'.")
    return parsed


def build_injectors_from_spec(
    spec_str: str,
    task_config: Optional[Dict[str, Any]] = None,
) -> Dict[str, Tuple[ErrorInjector, float]]:
    """Build mapping `{error_name: (injector_instance, weight)}` from CLI spec & task YAML."""
    from .grasp_orientation_mismatch import GraspOrientationMismatchInjector
    from .grasp_position_offset import GraspPositionOffsetInjector
    from .grasp_slip import GraspSlipInjector
    from .premature_close import PrematureCloseInjector

    pert_cfg = (task_config or {}).get("perturbations", {})
    specs = parse_error_specs(spec_str)
    out: Dict[str, Tuple[ErrorInjector, float]] = {}

    for name, weight, extras in specs:
        cfg = dict(pert_cfg.get(name, {}))
        if name == "premature_close":
            close_ratio = extras[0] if len(extras) >= 1 else float(cfg.get("close_ratio", 0.45))
            hold_steps = int(extras[1]) if len(extras) >= 2 else int(cfg.get("hold_steps", 12))
            inj: ErrorInjector = PrematureCloseInjector(close_ratio=close_ratio, hold_steps=hold_steps)
        elif name == "grasp_slip":
            open_steps = int(extras[0]) if len(extras) >= 1 else int(cfg.get("force_open_steps", 24))
            ratio = extras[1] if len(extras) >= 2 else float(cfg.get("lift_trigger_ratio", 0.25))
            inj = GraspSlipInjector(force_open_steps=open_steps, lift_trigger_ratio=ratio)
        elif name == "grasp_position_offset":
            default_rng = cfg.get("offset_range_m", [0.025, 0.045])
            d_min = extras[0] if len(extras) >= 1 else float(default_rng[0])
            d_max = extras[1] if len(extras) >= 2 else (2.0 * d_min if len(extras) == 1 else float(default_rng[1]))
            inj = GraspPositionOffsetInjector(offset_range_m=(d_min, d_max))
        elif name == "grasp_orientation_mismatch":
            yaw_rng = cfg.get("yaw_range_deg", [35.0, 55.0])
            tilt_rng = cfg.get("tilt_range_deg", [15.0, 26.0])
            lat_shift = float(cfg.get("lateral_shift_m", 0.015))
            y_min = extras[0] if len(extras) >= 1 else float(yaw_rng[0])
            y_max = extras[1] if len(extras) >= 2 else float(yaw_rng[1])
            inj = GraspOrientationMismatchInjector(
                yaw_range_deg=(y_min, y_max),
                tilt_range_deg=(float(tilt_rng[0]), float(tilt_rng[1])),
                lateral_shift_m=lat_shift,
            )
        else:
            raise ValueError(f"Unsupported error type: {name}")
        out[name] = (inj, max(0.0, float(weight)))
    return out


class InterceptionController:
    """Single-episode stage hook that fires exactly one chosen E1-E4 injector."""

    def __init__(self, injector: ErrorInjector, rng_seed: int) -> None:
        self.injector = injector
        self.rng = np.random.default_rng(int(rng_seed))
        self.has_injected = False

    def __call__(
        self,
        stage_name: str,
        commands: List[PrimitiveCommand],
        env: SingleArmEnvBase,
        recorder: TrajectoryRecorder,
    ) -> Tuple[List[PrimitiveCommand], Optional[AttemptRecord]]:
        if self.has_injected or stage_name != self.injector.target_stage:
            return commands, None

        self.has_injected = True
        decision_frame = recorder.num_frames
        mutated_cmds, params = self.injector.mutate_stage_commands(commands, env, self.rng)
        attempt = AttemptRecord(
            attempt_id=1,
            injector=self.injector.name,
            inject_decision_frame=decision_frame,
            parameters=params,
        )
        return mutated_cmds, attempt
