"""Configurable checkpoint-free single-arm policy for end-to-end rollout & recovery verification."""

from __future__ import annotations

from typing import Any, Dict, List, Optional
import numpy as np

from ..planners import create_planner
from ..planners.base import compute_top_down_grasp_pose
from .base import SingleArmPolicy


class ScriptedTestPolicy(SingleArmPolicy):
    """Deterministic test policy supporting four realistic behaviors:

    - `always_succeed`: tracks nominal expert trajectory chunks to succeed before timeout
    - `stall`: approaches target slightly off-center and oscillates/stalls until timeout triggers recovery
    - `unrecoverable_fail`: knocks/loses target off table and stalls so planner recovery also fails -> pure fail
    - `mixed`: cycles through `(always_succeed, stall, unrecoverable_fail)` by episode seed (`seed % 3`)
    """

    def __init__(
        self,
        behavior: str = "mixed",
        action_horizon_exec: int = 8,
        value_token: Optional[float] = 1.0,
    ) -> None:
        super().__init__(
            name=f"scripted_{behavior}",
            action_horizon_exec=action_horizon_exec,
            value_token=value_token,
        )
        self.behavior = str(behavior).strip().lower()
        self._env: Any = None
        self._plan_queue: List[np.ndarray] = []
        self._step_idx: int = 0

    def bind_env(self, env: Any) -> None:
        self._env = env

    def reset(self) -> None:
        self._plan_queue = []
        self._step_idx = 0

    def _effective_mode(self) -> str:
        if self.behavior != "mixed":
            return self.behavior
        seed = int(getattr(self._env, "current_seed", 0) or 0)
        rem = seed % 3
        if rem == 0:
            return "always_succeed"
        if rem == 1:
            return "stall"
        return "unrecoverable_fail"

    def _build_nominal_plan_step_by_step(self, obs: Dict[str, Any]) -> np.ndarray:
        """Closed-loop reactive oracle step so it can also recover from online eval perturbations!"""
        st = self._env.get_privileged_state()
        planner = create_planner(self._env)
        grip_open = planner.gripper_open_val
        grip_closed = planner.gripper_closed_val

        if self._env.task_id == "StackCube-v1":
            if not st["is_grasping_target"]:
                xy_err = float(np.linalg.norm(st["tcp_pose"][:2] - st["cubeA_pose"][:2]))
                z_diff = float(st["tcp_pose"][2] - st["cubeA_pose"][2])
                # If gripper was forced open or far away, hover above cubeA first
                if xy_err > 0.015:
                    tgt = compute_top_down_grasp_pose(st["cubeA_pose"], z_offset=0.07)
                    traj = self._env.plan_pose_trajectory(tgt, grip_open, use_screw=True)
                elif abs(z_diff) > 0.012:
                    tgt = compute_top_down_grasp_pose(st["cubeA_pose"], z_offset=0.0)
                    traj = self._env.plan_pose_trajectory(tgt, grip_open, use_screw=True)
                else:
                    q = np.asarray(obs["qpos"], dtype=np.float32).copy()
                    q[7] = grip_closed
                    traj = np.repeat(q[None, :], 4, axis=0)
            else:
                cube_b = st["cubeB_pose"]
                half_h = float(st["cube_half_size"])
                xy_to_b = float(np.linalg.norm(st["tcp_pose"][:2] - cube_b[:2]))
                stack_z = float(cube_b[2]) + 2.0 * half_h + 0.004
                if st["tcp_pose"][2] < stack_z + 0.04 and xy_to_b > 0.015:
                    lift_p = st["tcp_pose"].copy()
                    lift_p[2] = stack_z + 0.08
                    traj = self._env.plan_pose_trajectory(lift_p, grip_closed, use_screw=True)
                elif xy_to_b > 0.012:
                    above_b = compute_top_down_grasp_pose(cube_b, z_offset=2.0 * half_h + 0.08)
                    traj = self._env.plan_pose_trajectory(above_b, grip_closed, use_screw=False)
                elif abs(float(st["tcp_pose"][2] - stack_z)) > 0.008:
                    place_p = compute_top_down_grasp_pose(cube_b, z_offset=2.0 * half_h + 0.004)
                    traj = self._env.plan_pose_trajectory(place_p, grip_closed, use_screw=True)
                else:
                    q = np.asarray(obs["qpos"], dtype=np.float32).copy()
                    q[7] = grip_open
                    traj = np.repeat(q[None, :], 4, axis=0)
        else:  # PlugCharger-v1
            from ..core.types import pose7_compose, pose7_inverse

            if not st["is_grasping_target"]:
                xy_err = float(np.linalg.norm(st["tcp_pose"][:2] - st["charger_base_pose"][:2]))
                z_diff = float(st["tcp_pose"][2] - st["charger_base_pose"][2])
                if xy_err > 0.015:
                    tgt = compute_top_down_grasp_pose(st["charger_base_pose"], z_offset=0.07)
                    traj = self._env.plan_pose_trajectory(tgt, grip_open, use_screw=True)
                elif abs(z_diff) > 0.012:
                    tgt = compute_top_down_grasp_pose(st["charger_base_pose"], z_offset=0.0)
                    traj = self._env.plan_pose_trajectory(tgt, grip_open, use_screw=True)
                else:
                    q = np.asarray(obs["qpos"], dtype=np.float32).copy()
                    q[7] = grip_closed
                    traj = np.repeat(q[None, :], 4, axis=0)
            else:
                T_plug_to_tcp = pose7_compose(pose7_inverse(st["plug_pose"]), st["tcp_pose"])
                pre_goal = pose7_compose(
                    st["goal_pose"], np.array([-0.055, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)
                )
                tcp_pre = pose7_compose(pre_goal, T_plug_to_tcp)
                tcp_ins = pose7_compose(st["goal_pose"], T_plug_to_tcp)
                if st["tcp_pose"][2] < 0.06:
                    lift_p = st["tcp_pose"].copy()
                    lift_p[2] = 0.10
                    traj = self._env.plan_pose_trajectory(lift_p, grip_closed, use_screw=True)
                elif float(np.linalg.norm(st["tcp_pose"][1:3] - tcp_ins[1:3])) > 0.015:
                    traj = self._env.plan_pose_trajectory(tcp_pre, grip_closed, use_screw=False)
                else:
                    traj = self._env.plan_pose_trajectory(tcp_ins, grip_closed, use_screw=True)

        if traj is None or len(traj) == 0:
            q = np.asarray(obs["qpos"], dtype=np.float32)
            return np.repeat(q[None, :], self.action_horizon_exec, axis=0)
        return traj[: self.action_horizon_exec]

    def infer_action_chunk(self, obs: Dict[str, Any]) -> np.ndarray:
        qpos = np.asarray(obs["qpos"], dtype=np.float32).copy()
        mode = self._effective_mode()
        self._step_idx += 1

        if mode == "always_succeed" and self._env is not None:
            return self._build_nominal_plan_step_by_step(obs)

        if mode == "unrecoverable_fail" and self._env is not None:
            if self._step_idx == 2 and hasattr(self._env, "force_knock_target_off_table"):
                self._env.force_knock_target_off_table()

        # "stall" (or post-knock drift): oscillate gently above workspace without completing task
        chunk = np.repeat(qpos[None, :], self.action_horizon_exec, axis=0)
        wobble = 0.015 * np.sin(float(self._step_idx))
        chunk[:, 0] += wobble
        chunk[:, 1] -= wobble
        chunk[:, 7] = 0.04
        return chunk
