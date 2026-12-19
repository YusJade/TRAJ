"""State-aware expert & recovery motion planner for ManiSkill3 PlugCharger-v1."""

from __future__ import annotations

from typing import List, Optional, Tuple
import numpy as np

from ..core.recorder import TrajectoryRecorder
from ..core.types import (
    AttemptRecord,
    PrimitiveCommand,
    pose7_compose,
    pose7_inverse,
    quat_angle_diff_deg,
)
from ..envs.maniskill_env import SingleArmEnvBase
from .base import BaseTaskPlanner, StageInterceptor, compute_top_down_grasp_pose


class PlugChargerPlanner(BaseTaskPlanner):
    """Hierarchical motion planner for PlugCharger-v1 (`charger` -> coaxial insertion into `receptacle`)."""

    def __init__(self, env: SingleArmEnvBase) -> None:
        super().__init__(env)
        p_cfg = env.config.get("planner", {})
        self.pre_grasp_height: float = float(p_cfg.get("pre_grasp_height", 0.08))
        self.lift_height: float = float(p_cfg.get("lift_height", 0.10))
        self.pre_insert_standoff: float = float(p_cfg.get("pre_insert_standoff", 0.055))
        self.max_in_hand_tilt_deg: float = float(p_cfg.get("max_in_hand_tilt_deg", 30.0))
        self.retreat_height: float = float(p_cfg.get("retreat_height", 0.10))
        self.max_recovery_attempts: int = int(p_cfg.get("max_recovery_attempts", 2))

    def _build_grasp_stage(self, charger_pose: np.ndarray, phase: str = "normal") -> List[PrimitiveCommand]:
        pre_pose = compute_top_down_grasp_pose(charger_pose, z_offset=self.pre_grasp_height)
        grasp_pose = compute_top_down_grasp_pose(charger_pose, z_offset=0.0)
        return [
            PrimitiveCommand(
                stage_name="grasp",
                primitive_type="set_gripper",
                gripper_state=self.gripper_open_val,
                steps=4,
                phase=phase,
                target_object="charger",
            ),
            PrimitiveCommand(
                stage_name="grasp",
                primitive_type="move_pose",
                target_pose=pre_pose,
                gripper_state=self.gripper_open_val,
                use_screw=False,
                phase=phase,
                target_object="charger",
                metadata={"substage": "pre_grasp", "pre_grasp_pose": pre_pose.copy(), "grasp_pose": grasp_pose.copy()},
            ),
            PrimitiveCommand(
                stage_name="grasp",
                primitive_type="move_pose",
                target_pose=grasp_pose,
                gripper_state=self.gripper_open_val,
                use_screw=True,
                phase=phase,
                target_object="charger",
                metadata={"substage": "approach_grasp", "pre_grasp_pose": pre_pose.copy(), "grasp_pose": grasp_pose.copy()},
            ),
            PrimitiveCommand(
                stage_name="grasp",
                primitive_type="set_gripper",
                gripper_state=self.gripper_closed_val,
                steps=6,
                phase=phase,
                target_object="charger",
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
                target_object="charger",
                metadata={"lift_z": self.lift_height, "origin_pose": tcp_pose.copy()},
            )
        ]

    def _build_insert_stage_from_live_grasp(
        self,
        tcp_pose: np.ndarray,
        plug_pose: np.ndarray,
        goal_pose: np.ndarray,
        phase: str = "normal",
    ) -> List[PrimitiveCommand]:
        """Compute exact TCP pre-insertion & insertion poses using live `T_plug_to_tcp`."""
        T_plug_to_tcp = pose7_compose(pose7_inverse(plug_pose), tcp_pose)
        standoff_local = np.array([-self.pre_insert_standoff, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        pre_goal_plug = pose7_compose(goal_pose, standoff_local)

        tcp_pre_insert = pose7_compose(pre_goal_plug, T_plug_to_tcp)
        tcp_insert = pose7_compose(goal_pose, T_plug_to_tcp)

        return [
            PrimitiveCommand(
                stage_name="align_insert",
                primitive_type="move_pose",
                target_pose=tcp_pre_insert,
                gripper_state=self.gripper_closed_val,
                use_screw=False,
                phase=phase,
                target_object="charger",
            ),
            PrimitiveCommand(
                stage_name="insert",
                primitive_type="move_pose",
                target_pose=tcp_insert,
                gripper_state=self.gripper_closed_val,
                use_screw=True,
                phase=phase,
                target_object="charger",
            ),
            PrimitiveCommand(
                stage_name="hold_inserted",
                primitive_type="hold",
                gripper_state=self.gripper_closed_val,
                steps=4,
                phase=phase,
            ),
        ]

    def _is_in_hand_pose_usable(self, st: dict) -> bool:
        """Check if charger is grasped AND not overly tilted relative to nominal top-down grasp."""
        if not st.get("is_grasping_target", False):
            return False
        ideal_grasp_tcp = compute_top_down_grasp_pose(st["charger_base_pose"], z_offset=0.0)
        tilt_deg = quat_angle_diff_deg(st["tcp_pose"][3:7], ideal_grasp_tcp[3:7])
        return tilt_deg <= self.max_in_hand_tilt_deg

    def run_expert_episode(
        self,
        recorder: TrajectoryRecorder,
        interceptor: Optional[StageInterceptor] = None,
    ) -> Tuple[bool, Optional[AttemptRecord]]:
        active_attempt: Optional[AttemptRecord] = None

        # Stage 1: Grasp charger
        st = self.env.get_privileged_state()
        grasp_cmds = self._build_grasp_stage(st["charger_base_pose"], phase="normal")
        if interceptor is not None and active_attempt is None:
            grasp_cmds, active_attempt = interceptor("grasp", grasp_cmds, self.env, recorder)
        self.execute_commands(grasp_cmds, recorder=recorder, attempt=active_attempt)

        st_after_grasp = self.env.get_privileged_state()
        if active_attempt is not None and not self._is_in_hand_pose_usable(st_after_grasp):
            active_attempt.error_detected_frame = max(0, recorder.num_frames - 1)
            if active_attempt.error_onset_frame < 0:
                active_attempt.error_onset_frame = active_attempt.inject_decision_frame
            active_attempt.recovery_start_frame = recorder.num_frames
            recovered = self.recover_from_current_state(recorder=recorder, phase_prefix="recovery")
            active_attempt.recovery_end_frame = recorder.num_frames
            active_attempt.end_status = "recovered" if (recovered and self.env.is_success()) else "recovery_failed"
            recorder.attempts.append(active_attempt)
            return self.env.is_success(), active_attempt

        # Stage 2: Lift charger
        lift_cmds = self._build_lift_stage(st_after_grasp["tcp_pose"], phase="normal")
        if interceptor is not None and active_attempt is None:
            lift_cmds, active_attempt = interceptor("lift", lift_cmds, self.env, recorder)
        self.execute_commands(lift_cmds, recorder=recorder, attempt=active_attempt)

        st_after_lift = self.env.get_privileged_state()
        if active_attempt is not None:
            lifted_ok = self._is_in_hand_pose_usable(st_after_lift) and (
                st_after_lift["charger_base_pose"][2] >= 0.055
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

        # Stage 3: Coaxial align & insert
        insert_cmds = self._build_insert_stage_from_live_grasp(
            tcp_pose=st_after_lift["tcp_pose"],
            plug_pose=st_after_lift["plug_pose"],
            goal_pose=st_after_lift["goal_pose"],
            phase="normal",
        )
        self.execute_commands(insert_cmds, recorder=recorder)
        return self.env.is_success(), active_attempt

    def recover_from_current_state(
        self,
        recorder: Optional[TrajectoryRecorder] = None,
        phase_prefix: str = "recovery",
        safe_retract: bool = False,
    ) -> bool:
        """Live state-aware recovery for PlugCharger-v1.

        - If charger is stably held within `max_in_hand_tilt_deg`: backs off to safe standoff and
          aligns directly to receptacle socket using live `T_plug_to_tcp`.
        - If dropped, missed, or tilted beyond limit: safely releases gripper, retreats upward to
          let charger settle on table, re-perceives live `charger_base_pose`, re-grasps, lifts,
          and inserts.
        """
        if safe_retract and not self.env.get_privileged_state().get("is_grasping_target", False):
            self._safe_retract_to_home(recorder, phase_prefix)
        for attempt_idx in range(self.max_recovery_attempts):
            st = self.env.get_privileged_state()
            if st["is_success"]:
                return True
            if not st["target_on_table"]:
                return False

            # Force a clean re-grasp on retry if direct in-hand insertion failed on attempt 0
            usable_in_hand = (attempt_idx == 0) and self._is_in_hand_pose_usable(st)

            if usable_in_hand:
                # Back off from receptacle wall before re-aligning coaxially
                backoff_pose = st["tcp_pose"].copy()
                backoff_pose[0] -= 0.04
                backoff_pose[2] = max(backoff_pose[2], 0.10)
                self.execute_primitive(
                    PrimitiveCommand(
                        stage_name="recovery_backoff",
                        primitive_type="move_pose",
                        target_pose=backoff_pose,
                        gripper_state=self.gripper_closed_val,
                        use_screw=True,
                        phase=f"{phase_prefix}_reposition",
                    ),
                    recorder=recorder,
                )
            else:
                # Safely release & retreat +Z so charger settles cleanly on tabletop
                retreat_pose = st["tcp_pose"].copy()
                retreat_pose[0] = min(retreat_pose[0], 0.06)
                retreat_pose[2] = max(retreat_pose[2] + 0.06, float(st["charger_base_pose"][2]) + self.retreat_height)
                release_cmds = [
                    PrimitiveCommand(
                        stage_name="recovery_open",
                        primitive_type="set_gripper",
                        gripper_state=self.gripper_open_val,
                        steps=6,
                        phase=f"{phase_prefix}_open",
                    ),
                    PrimitiveCommand(
                        stage_name="recovery_retreat",
                        primitive_type="move_pose",
                        target_pose=retreat_pose,
                        gripper_state=self.gripper_open_val,
                        use_screw=True,
                        phase=f"{phase_prefix}_reposition",
                    ),
                ]
                self.execute_commands(release_cmds, recorder=recorder)

                st_live = self.env.get_privileged_state()
                if not st_live["target_on_table"]:
                    return False

                grasp_cmds = self._build_grasp_stage(st_live["charger_base_pose"], phase=f"{phase_prefix}_grasp")
                self.execute_commands(grasp_cmds, recorder=recorder)

                st_grasped = self.env.get_privileged_state()
                if not st_grasped["is_grasping_target"]:
                    continue

                lift_cmds = self._build_lift_stage(st_grasped["tcp_pose"], phase=f"{phase_prefix}_lift")
                self.execute_commands(lift_cmds, recorder=recorder)

            st_ready = self.env.get_privileged_state()
            if not st_ready["is_grasping_target"]:
                continue

            insert_cmds = self._build_insert_stage_from_live_grasp(
                tcp_pose=st_ready["tcp_pose"],
                plug_pose=st_ready["plug_pose"],
                goal_pose=st_ready["goal_pose"],
                phase=f"{phase_prefix}_insert",
            )
            self.execute_commands(insert_cmds, recorder=recorder)
            if self.env.is_success():
                return True

        return self.env.is_success()
