"""State-aware expert & recovery motion planner for ManiSkill3 StackCube-v1."""

from __future__ import annotations

from typing import List, Optional, Tuple
import numpy as np

from ..core.recorder import TrajectoryRecorder
from ..core.types import AttemptRecord, PrimitiveCommand
from ..envs.maniskill_env import SingleArmEnvBase
from .base import BaseTaskPlanner, StageInterceptor, compute_top_down_grasp_pose


class StackCubePlanner(BaseTaskPlanner):
    """Hierarchical motion planner for StackCube-v1 (`cubeA` -> stack on `cubeB`)."""

    def __init__(self, env: SingleArmEnvBase) -> None:
        super().__init__(env)
        p_cfg = env.config.get("planner", {})
        self.pre_grasp_height: float = float(p_cfg.get("pre_grasp_height", 0.08))
        self.lift_height: float = float(p_cfg.get("lift_height", 0.10))
        self.stack_clearance: float = float(p_cfg.get("stack_clearance", 0.004))
        self.retreat_height: float = float(p_cfg.get("retreat_height", 0.08))
        self.max_recovery_attempts: int = int(p_cfg.get("max_recovery_attempts", 2))

    def _build_grasp_stage(self, cube_a_pose: np.ndarray, phase: str = "normal") -> List[PrimitiveCommand]:
        pre_pose = compute_top_down_grasp_pose(cube_a_pose, z_offset=self.pre_grasp_height)
        grasp_pose = compute_top_down_grasp_pose(cube_a_pose, z_offset=0.0)
        return [
            PrimitiveCommand(
                stage_name="grasp",
                primitive_type="set_gripper",
                gripper_state=self.gripper_open_val,
                steps=4,
                phase=phase,
                target_object="cubeA",
            ),
            PrimitiveCommand(
                stage_name="grasp",
                primitive_type="move_pose",
                target_pose=pre_pose,
                gripper_state=self.gripper_open_val,
                use_screw=False,
                phase=phase,
                target_object="cubeA",
                metadata={"substage": "pre_grasp", "pre_grasp_pose": pre_pose.copy(), "grasp_pose": grasp_pose.copy()},
            ),
            PrimitiveCommand(
                stage_name="grasp",
                primitive_type="move_pose",
                target_pose=grasp_pose,
                gripper_state=self.gripper_open_val,
                use_screw=True,
                phase=phase,
                target_object="cubeA",
                metadata={"substage": "approach_grasp", "pre_grasp_pose": pre_pose.copy(), "grasp_pose": grasp_pose.copy()},
            ),
            PrimitiveCommand(
                stage_name="grasp",
                primitive_type="set_gripper",
                gripper_state=self.gripper_closed_val,
                steps=6,
                phase=phase,
                target_object="cubeA",
                metadata={"substage": "close_gripper"},
            ),
        ]

    def _build_lift_stage(self, tcp_pose: np.ndarray, phase: str = "normal") -> List[PrimitiveCommand]:
        lift_pose = tcp_pose.copy()
        lift_pose[2] += self.lift_height
        return [
            PrimitiveCommand(
                stage_name="lift",
                primitive_type="move_pose",
                target_pose=lift_pose,
                gripper_state=self.gripper_closed_val,
                use_screw=True,
                phase=phase,
                target_object="cubeA",
                metadata={"lift_z": self.lift_height, "origin_pose": tcp_pose.copy()},
            )
        ]

    def _build_place_stage(
        self,
        cube_b_pose: np.ndarray,
        cube_half_size: float,
        phase: str = "normal",
    ) -> List[PrimitiveCommand]:
        align_pose = compute_top_down_grasp_pose(cube_b_pose, z_offset=self.lift_height + 2.0 * cube_half_size)
        stack_z_offset = 2.0 * cube_half_size + self.stack_clearance
        place_pose = compute_top_down_grasp_pose(cube_b_pose, z_offset=stack_z_offset)
        retreat_pose = place_pose.copy()
        retreat_pose[2] += self.retreat_height
        return [
            PrimitiveCommand(
                stage_name="place",
                primitive_type="move_pose",
                target_pose=align_pose,
                gripper_state=self.gripper_closed_val,
                use_screw=False,
                phase=phase,
            ),
            PrimitiveCommand(
                stage_name="place",
                primitive_type="move_pose",
                target_pose=place_pose,
                gripper_state=self.gripper_closed_val,
                use_screw=True,
                phase=phase,
            ),
            PrimitiveCommand(
                stage_name="place",
                primitive_type="set_gripper",
                gripper_state=self.gripper_open_val,
                steps=6,
                phase=phase,
            ),
            PrimitiveCommand(
                stage_name="retreat",
                primitive_type="move_pose",
                target_pose=retreat_pose,
                gripper_state=self.gripper_open_val,
                use_screw=True,
                phase=phase,
            ),
        ]

    def run_expert_episode(
        self,
        recorder: TrajectoryRecorder,
        interceptor: Optional[StageInterceptor] = None,
    ) -> Tuple[bool, Optional[AttemptRecord]]:
        active_attempt: Optional[AttemptRecord] = None

        # Stage 1: Grasp cubeA
        st = self.env.get_privileged_state()
        grasp_cmds = self._build_grasp_stage(st["cubeA_pose"], phase="normal")
        if interceptor is not None and active_attempt is None:
            grasp_cmds, active_attempt = interceptor("grasp", grasp_cmds, self.env, recorder)
        self.execute_commands(grasp_cmds, recorder=recorder, attempt=active_attempt)

        # Verify grasp if an error was injected during grasp
        st_after_grasp = self.env.get_privileged_state()
        if active_attempt is not None and not st_after_grasp["is_grasping_target"]:
            active_attempt.error_detected_frame = max(0, recorder.num_frames - 1)
            if active_attempt.error_onset_frame < 0:
                active_attempt.error_onset_frame = active_attempt.inject_decision_frame
            active_attempt.recovery_start_frame = recorder.num_frames
            recovered = self.recover_from_current_state(recorder=recorder, phase_prefix="recovery")
            active_attempt.recovery_end_frame = recorder.num_frames
            active_attempt.end_status = "recovered" if (recovered and self.env.is_success()) else "recovery_failed"
            recorder.attempts.append(active_attempt)
            return self.env.is_success(), active_attempt

        # Stage 2: Lift cubeA
        lift_cmds = self._build_lift_stage(st_after_grasp["tcp_pose"], phase="normal")
        if interceptor is not None and active_attempt is None:
            lift_cmds, active_attempt = interceptor("lift", lift_cmds, self.env, recorder)
        self.execute_commands(lift_cmds, recorder=recorder, attempt=active_attempt)

        st_after_lift = self.env.get_privileged_state()
        if active_attempt is not None:
            # Check whether grasp/lift broke down
            lifted_ok = st_after_lift["is_grasping_target"] and (
                st_after_lift["cubeA_pose"][2] >= st_after_lift["cube_half_size"] + 0.04
            )
            if not lifted_ok:
                active_attempt.error_detected_frame = max(0, recorder.num_frames - 1)
                if active_attempt.error_onset_frame < 0:
                    active_attempt.error_onset_frame = active_attempt.inject_decision_frame
                active_attempt.recovery_start_frame = recorder.num_frames
                recovered = self.recover_from_current_state(recorder=recorder, phase_prefix="recovery")
                active_attempt.recovery_end_frame = recorder.num_frames
                active_attempt.end_status = "recovered" if (recovered and self.env.is_success()) else "recovery_failed"
                recorder.attempts.append(active_attempt)
                return self.env.is_success(), active_attempt
            else:
                active_attempt.end_status = "no_failure"
                recorder.attempts.append(active_attempt)

        # Stage 3: Place cubeA onto cubeB
        place_cmds = self._build_place_stage(
            st_after_lift["cubeB_pose"],
            float(st_after_lift["cube_half_size"]),
            phase="normal",
        )
        if interceptor is not None and active_attempt is None:
            place_cmds, active_attempt = interceptor("place", place_cmds, self.env, recorder)
        self.execute_commands(place_cmds, recorder=recorder, attempt=active_attempt)
        return self.env.is_success(), active_attempt

    def recover_from_current_state(
        self,
        recorder: Optional[TrajectoryRecorder] = None,
        phase_prefix: str = "recovery",
        safe_retract: bool = False,
    ) -> bool:
        """Re-perceive live poses of cubeA and cubeB, clear collisions, re-grasp if needed, and stack."""
        if safe_retract:
            self._safe_retract_to_home(recorder, phase_prefix)
        for _attempt in range(self.max_recovery_attempts):
            st = self.env.get_privileged_state()
            if st["is_success"]:
                return True
            if not st["target_on_table"]:
                return False

            if not st["is_grasping_target"]:
                # 1. Open gripper and retreat vertically above workspace obstacles
                safe_pose = st["tcp_pose"].copy()
                safe_pose[2] = max(
                    safe_pose[2] + 0.06,
                    float(st["cubeA_pose"][2]) + self.pre_grasp_height + 0.02,
                    float(st["cubeB_pose"][2]) + self.pre_grasp_height + 0.02,
                )
                retreat_cmds = [
                    PrimitiveCommand(
                        stage_name="recovery_open",
                        primitive_type="set_gripper",
                        gripper_state=self.gripper_open_val,
                        steps=5,
                        phase=f"{phase_prefix}_open",
                    ),
                    PrimitiveCommand(
                        stage_name="recovery_retreat",
                        primitive_type="move_pose",
                        target_pose=safe_pose,
                        gripper_state=self.gripper_open_val,
                        use_screw=True,
                        phase=f"{phase_prefix}_reposition",
                    ),
                ]
                self.execute_commands(retreat_cmds, recorder=recorder)

                # 2. Re-perceive live cubeA pose after gripper release & settle
                st_live = self.env.get_privileged_state()
                if not st_live["target_on_table"]:
                    return False

                grasp_cmds = self._build_grasp_stage(st_live["cubeA_pose"], phase=f"{phase_prefix}_grasp")
                self.execute_commands(grasp_cmds, recorder=recorder)

                st_grasped = self.env.get_privileged_state()
                if not st_grasped["is_grasping_target"]:
                    continue

                lift_cmds = self._build_lift_stage(st_grasped["tcp_pose"], phase=f"{phase_prefix}_lift")
                self.execute_commands(lift_cmds, recorder=recorder)

            st_ready = self.env.get_privileged_state()
            if not st_ready["is_grasping_target"]:
                continue

            place_cmds = self._build_place_stage(
                st_ready["cubeB_pose"],
                float(st_ready["cube_half_size"]),
                phase=f"{phase_prefix}_place",
            )
            self.execute_commands(place_cmds, recorder=recorder)
            if self.env.is_success():
                return True

        return self.env.is_success()
