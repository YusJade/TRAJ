"""ManiSkill3 single-arm wrapper for StackCube-v1 and PlugCharger-v1 (panda_wristcam, pd_joint_pos)."""

from __future__ import annotations

import abc
import os
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import numpy as np
import yaml

from ..core.seed_manager import validate_seed
from ..core.types import (
    build_ee_rot6d_state,
    pose7_compose,
    pose7_inverse,
    quat_wxyz_to_rotmat,
    rotmat_to_euler_xyz,
    rotmat_to_rotvec,
    rotvec_to_rotmat,
)

SUPPORTED_TASKS: Dict[str, str] = {
    "stackcube-v1": "StackCube-v1",
    "stack_cube": "StackCube-v1",
    "plugcharger-v1": "PlugCharger-v1",
    "plug_charger": "PlugCharger-v1",
}

TASK_CONFIG_FILES: Dict[str, str] = {
    "StackCube-v1": "stack_cube.yaml",
    "PlugCharger-v1": "plug_charger.yaml",
}


def canonical_task_id(task: str) -> str:
    key = str(task).strip().lower()
    if key not in SUPPORTED_TASKS:
        raise ValueError(
            f"Unsupported task '{task}'. TRAJ supports ManiSkill tasks: ['StackCube-v1', 'PlugCharger-v1']."
        )
    return SUPPORTED_TASKS[key]


def load_task_config(task: str, config_dir: Optional[Path] = None) -> Dict[str, Any]:
    task_id = canonical_task_id(task)
    base_dir = Path(config_dir) if config_dir else Path(__file__).resolve().parents[2] / "configs"
    cfg_path = base_dir / TASK_CONFIG_FILES[task_id]
    with open(cfg_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _to_numpy_unbatched(val: Any) -> np.ndarray:
    if hasattr(val, "detach"):
        val = val.detach().cpu().numpy()
    arr = np.asarray(val)
    if arr.ndim >= 2 and arr.shape[0] == 1:
        return arr[0]
    return arr


def _resize_rgb(img: np.ndarray, size_hw: Tuple[int, int]) -> np.ndarray:
    arr = np.asarray(img)
    if arr.dtype != np.uint8:
        if np.issubdtype(arr.dtype, np.floating) and arr.max() <= 1.05:
            arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
        else:
            arr = np.clip(arr, 0, 255).astype(np.uint8)
    if arr.ndim == 3 and arr.shape[-1] > 3:
        arr = arr[..., :3]
    target_h, target_w = int(size_hw[0]), int(size_hw[1])
    if arr.shape[0] == target_h and arr.shape[1] == target_w:
        return arr
    try:
        from PIL import Image

        return np.asarray(Image.fromarray(arr).resize((target_w, target_h), Image.BILINEAR), dtype=np.uint8)
    except Exception:
        # Nearest-neighbor NumPy resize fallback
        y_idx = np.linspace(0, arr.shape[0] - 1, target_h).astype(int)
        x_idx = np.linspace(0, arr.shape[1] - 1, target_w).astype(int)
        return arr[np.ix_(y_idx, x_idx)]


class SingleArmEnvBase(abc.ABC):
    """Unified interface for ManiSkill3 single-arm environments (real & mock)."""

    def __init__(self, task_id: str, split: str, config: Optional[Dict[str, Any]] = None) -> None:
        self.task_id = canonical_task_id(task_id)
        self.split = str(split).strip().lower()
        self.config = config or load_task_config(self.task_id)
        self.instruction: str = str(self.config.get("instruction", self.task_id))
        self.max_steps: int = int(self.config.get("episode", {}).get("max_steps", 260))
        robot_cfg = self.config.get("robot", {})
        self.control_mode: str = str(robot_cfg.get("control_mode", "pd_joint_pos"))
        self.action_dim: int = 7 if self.control_mode == "pd_ee_delta_pose" else 8
        img_cfg = robot_cfg.get("image_size", [224, 224])
        self.image_size: Tuple[int, int] = (int(img_cfg[0]), int(img_cfg[1]))
        self.current_seed: Optional[int] = None
        self.step_count: int = 0
        self._home_ee_pose: Optional[np.ndarray] = None

    def get_robot_base_pose7(self) -> np.ndarray:
        """Return robot base 7D pose [x, y, z, qw, qx, qy, qz] in world frame."""
        return np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0], dtype=np.float64)

    def get_ee_delta_limits(self) -> Tuple[float, float]:
        """Return (pos_upper_m, rot_upper_rad) scaling factors for normalized [-1, 1] pd_ee_delta_pose actions."""
        return 0.1, 0.1

    def get_ee_delta_rot_transpose(self) -> bool:
        """Whether the underlying controller applies `R_xyz(delta_rot).T` (ManiSkill3 convention)."""
        return False

    def compute_ee_delta_action(
        self,
        target_ee_pose: np.ndarray,
        gripper_cmd: float,
        kp_pos: float = 1.6,
        kp_rot: float = 1.6,
        max_pos_step: float = 0.04,
        max_rot_step: float = 0.08,
    ) -> Tuple[np.ndarray, float, float]:
        """Compute normalized 7D `pd_ee_delta_pose` action `[dx, dy, dz, drx, dry, drz, grip]` in [-1, 1].

        Matches ManiSkill3 `PDEEPoseController` with `frame=root_translation:root_aligned_body_rotation`
        and `euler_angles_to_matrix(delta_rot, 'XYZ')`:
          p_target_base = p_curr_base + delta_pos
          R_target_base = R_applied(delta_rot) @ R_curr_base
        Returns `(action7, pos_err_m, rot_err_rad)`.
        """
        obs = self.get_obs()
        curr_world = np.asarray(obs["ee_pose"], dtype=np.float64).reshape(7)
        target_world = np.asarray(target_ee_pose, dtype=np.float64).reshape(7)

        base_inv = pose7_inverse(self.get_robot_base_pose7())
        curr_base = pose7_compose(base_inv, curr_world)
        target_base = pose7_compose(base_inv, target_world)

        pos_err_vec = target_base[:3] - curr_base[:3]
        pos_err = float(np.linalg.norm(pos_err_vec))

        R_curr = quat_wxyz_to_rotmat(curr_base[3:7])
        R_target = quat_wxyz_to_rotmat(target_base[3:7])
        R_delta = R_target @ R_curr.T
        rotvec = rotmat_to_rotvec(R_delta)
        rot_err = float(np.linalg.norm(rotvec))

        pos_cmd = pos_err_vec * float(kp_pos)
        pos_cmd_norm = float(np.linalg.norm(pos_cmd))
        if pos_cmd_norm > float(max_pos_step) and pos_cmd_norm > 1e-12:
            pos_cmd = pos_cmd * (float(max_pos_step) / pos_cmd_norm)

        rotvec_cmd = rotvec * float(kp_rot)
        rot_cmd_norm = float(np.linalg.norm(rotvec_cmd))
        if rot_cmd_norm > float(max_rot_step) and rot_cmd_norm > 1e-12:
            rotvec_cmd = rotvec_cmd * (float(max_rot_step) / rot_cmd_norm)
        R_step = rotvec_to_rotmat(rotvec_cmd)
        euler_xyz_cmd = rotmat_to_euler_xyz(R_step.T if self.get_ee_delta_rot_transpose() else R_step)

        pos_limit, rot_limit = self.get_ee_delta_limits()
        norm_pos = np.clip(pos_cmd / max(pos_limit, 1e-6), -1.0, 1.0)
        norm_rot = np.clip(euler_xyz_cmd / max(rot_limit, 1e-6), -1.0, 1.0)
        grip = float(np.clip(gripper_cmd, -1.0, 1.0))

        act7 = np.concatenate([norm_pos, norm_rot, np.array([grip], dtype=np.float64)], axis=0).astype(np.float32)
        return act7, pos_err, rot_err

    @abc.abstractmethod
    def reset(self, seed: int) -> Dict[str, Any]:
        """Validate `seed` against `self.split`, reset scene, and return normalized obs dict."""

    @abc.abstractmethod
    def step(self, action: np.ndarray) -> Tuple[Dict[str, Any], float, bool, bool, Dict[str, Any]]:
        """Apply 8D `pd_joint_pos` action `[7 arm joints, 1 gripper]` and return `(obs, rew, term, trunc, info)`."""

    @abc.abstractmethod
    def get_obs(self) -> Dict[str, Any]:
        """Return current observation dict with `qpos[8]`, `qvel[8]`, `ee_pose[7]`, `exterior_rgb`, `wrist_rgb`."""

    @abc.abstractmethod
    def get_privileged_state(self) -> Dict[str, Any]:
        """Return ground-truth object poses, grasp flags, and task geometry for motion planning."""

    @abc.abstractmethod
    def is_success(self) -> bool:
        """Return whether the task success predicate currently holds."""

    @abc.abstractmethod
    def solve_ik_to_qpos(self, target_ee_pose: np.ndarray, gripper_cmd: float) -> Optional[np.ndarray]:
        """Compute 8D target `qpos` (`[q1..q7, gripper_cmd]`) for a desired 7D TCP pose."""

    def close(self) -> None:
        pass


class ManiSkillSingleArmEnv(SingleArmEnvBase):
    """Real ManiSkill3 environment wrapper (`panda_wristcam` + `pd_joint_pos`)."""

    def __init__(
        self,
        task_id: str,
        split: str,
        config: Optional[Dict[str, Any]] = None,
        sim_backend: str = "auto",
    ) -> None:
        super().__init__(task_id=task_id, split=split, config=config)
        import gymnasium as gym
        import mani_skill.envs  # noqa: F401

        robot_cfg = self.config.get("robot", {})
        make_kwargs: Dict[str, Any] = {
            "obs_mode": "rgbd",
            "control_mode": robot_cfg.get("control_mode", "pd_joint_pos"),
            "robot_uids": robot_cfg.get("robot_uid", "panda_wristcam"),
            "render_mode": "rgb_array",
            "max_episode_steps": self.max_steps,
        }
        if sim_backend and sim_backend != "auto":
            make_kwargs["sim_backend"] = sim_backend
        render_backend = os.environ.get("TRAJ_RENDER_BACKEND", "")
        if render_backend:
            make_kwargs["render_backend"] = render_backend

        self._env = gym.make(self.task_id, **make_kwargs)
        self._last_obs_raw: Any = None
        self._last_info: Dict[str, Any] = {}
        self._mplib_planner: Any = None
        self._home_qpos: Optional[np.ndarray] = None

    @property
    def unwrapped(self) -> Any:
        return self._env.unwrapped

    def _init_mplib_planner(self) -> Any:
        if self._mplib_planner is not None:
            return self._mplib_planner
        try:
            import mplib

            robot = self.unwrapped.agent.robot
            link_names = [link.get_name() for link in robot.get_links()]
            joint_names = [joint.get_name() for joint in robot.get_active_joints()]
            self._mplib_planner = mplib.Planner(
                urdf=self.unwrapped.agent.urdf_path,
                srdf=self.unwrapped.agent.urdf_path.replace(".urdf", ".srdf"),
                user_link_names=link_names,
                user_joint_names=joint_names,
                move_group="panda_hand_tcp",
                joint_vel_limits=np.ones(7),
                joint_acc_limits=np.ones(7),
            )
            base_p = np.asarray(_to_numpy_unbatched(robot.pose.p), dtype=np.float64)
            base_q = np.asarray(_to_numpy_unbatched(robot.pose.q), dtype=np.float64)
            if hasattr(mplib, "Pose"):
                self._mplib_planner.set_base_pose(mplib.Pose(p=base_p, q=base_q))
            else:
                self._mplib_planner.set_base_pose(np.concatenate([base_p, base_q]))
        except Exception:
            self._mplib_planner = None
        return self._mplib_planner

    def _pose_to_vec7(self, pose_obj: Any) -> np.ndarray:
        p = _to_numpy_unbatched(pose_obj.p).astype(np.float64)
        q = _to_numpy_unbatched(pose_obj.q).astype(np.float64)
        return np.concatenate([p[:3], q[:4]])

    def _extract_obs(self, raw_obs: Any) -> Dict[str, Any]:
        robot = self.unwrapped.agent.robot
        raw_qpos = _to_numpy_unbatched(robot.get_qpos()).astype(np.float32)
        raw_qvel = _to_numpy_unbatched(robot.get_qvel()).astype(np.float32)

        # Panda has 7 arm joints + 2 coupled finger joints -> pack into 8D [7 arm, 1 mean finger]
        arm_qpos = raw_qpos[:7]
        grip_qpos = np.array([float(np.mean(raw_qpos[7:]))], dtype=np.float32)
        qpos8 = np.concatenate([arm_qpos, grip_qpos])

        arm_qvel = raw_qvel[:7]
        grip_qvel = np.array([float(np.mean(raw_qvel[7:]))], dtype=np.float32)
        qvel8 = np.concatenate([arm_qvel, grip_qvel])

        ee_pose = self._pose_to_vec7(self.unwrapped.agent.tcp.pose).astype(np.float32)
        ee_rot6d = build_ee_rot6d_state(ee_pose, float(grip_qpos[0]))

        cam_container = raw_obs.get("sensor_data") or raw_obs.get("image") or {}
        ext_cam_name = self.config.get("robot", {}).get("cameras", {}).get("exterior", "base_camera")
        wrist_cam_name = self.config.get("robot", {}).get("cameras", {}).get("wrist", "hand_camera")

        if ext_cam_name in cam_container and "rgb" in cam_container[ext_cam_name]:
            ext_rgb = _resize_rgb(_to_numpy_unbatched(cam_container[ext_cam_name]["rgb"]), self.image_size)
        else:
            rendered = _to_numpy_unbatched(self._env.render())
            ext_rgb = _resize_rgb(rendered, self.image_size)

        if wrist_cam_name in cam_container and "rgb" in cam_container[wrist_cam_name]:
            wrist_rgb = _resize_rgb(_to_numpy_unbatched(cam_container[wrist_cam_name]["rgb"]), self.image_size)
        else:
            wrist_rgb = np.zeros_like(ext_rgb)

        return {
            "qpos": qpos8,
            "qvel": qvel8,
            "joint_position": arm_qpos,
            "gripper_position": grip_qpos,
            "ee_pose": ee_pose,
            "ee_rot6d": ee_rot6d,
            "exterior_rgb": ext_rgb,
            "wrist_rgb": wrist_rgb,
            "instruction": self.instruction,
        }

    def reset(self, seed: int) -> Dict[str, Any]:
        valid_seed = validate_seed(seed, self.split)
        self.current_seed = valid_seed
        self.step_count = 0
        self._mplib_planner = None
        raw_obs, info = self._env.reset(seed=valid_seed)
        self._last_obs_raw = raw_obs
        self._last_info = dict(info) if isinstance(info, dict) else {}
        obs = self._extract_obs(raw_obs)
        self._home_qpos = np.asarray(obs["qpos"][:7], dtype=np.float32).copy()
        self._home_ee_pose = np.asarray(obs["ee_pose"], dtype=np.float64).copy()
        return obs

    def get_robot_base_pose7(self) -> np.ndarray:
        return self._pose_to_vec7(self.unwrapped.agent.robot.pose)

    def get_ee_delta_limits(self) -> Tuple[float, float]:
        try:
            arm_cfg = self.unwrapped.agent.controller.controllers["arm"].config
            pos_lim = float(np.max(np.abs(np.asarray(getattr(arm_cfg, "pos_upper", 0.1), dtype=np.float64))))
            rot_lim = float(np.max(np.abs(np.asarray(getattr(arm_cfg, "rot_upper", 0.1), dtype=np.float64))))
            return pos_lim, rot_lim
        except Exception:
            return 0.1, 0.1

    def get_ee_delta_rot_transpose(self) -> bool:
        return True

    def step(self, action: np.ndarray) -> Tuple[Dict[str, Any], float, bool, bool, Dict[str, Any]]:
        act = np.asarray(action, dtype=np.float32).reshape(-1)
        if act.shape[0] != self.action_dim:
            raise ValueError(
                f"Expected {self.action_dim}D {self.control_mode} action, got shape {act.shape}."
            )
        raw_obs, reward, terminated, truncated, info = self._env.step(act)
        self.step_count += 1
        self._last_obs_raw = raw_obs
        self._last_info = dict(info) if isinstance(info, dict) else {}
        rew_f = float(_to_numpy_unbatched(reward).item())
        term_b = bool(_to_numpy_unbatched(terminated).item())
        trunc_b = bool(_to_numpy_unbatched(truncated).item())
        return self._extract_obs(raw_obs), rew_f, term_b, trunc_b, self._last_info

    def get_obs(self) -> Dict[str, Any]:
        if self._last_obs_raw is None:
            raise RuntimeError("Call reset(seed) before get_obs().")
        return self._extract_obs(self._last_obs_raw)

    def is_success(self) -> bool:
        if "success" in self._last_info:
            return bool(_to_numpy_unbatched(self._last_info["success"]).item())
        eval_res = self.unwrapped.evaluate()
        if isinstance(eval_res, dict) and "success" in eval_res:
            return bool(_to_numpy_unbatched(eval_res["success"]).item())
        return False

    def get_privileged_state(self) -> Dict[str, Any]:
        u = self.unwrapped
        tcp_pose = self._pose_to_vec7(u.agent.tcp.pose)
        raw_qpos = _to_numpy_unbatched(u.agent.robot.get_qpos()).astype(np.float64)
        gripper_width = float(np.sum(raw_qpos[7:9]))

        state: Dict[str, Any] = {
            "task_id": self.task_id,
            "tcp_pose": tcp_pose,
            "arm_qpos": raw_qpos[:7],
            "gripper_width": gripper_width,
            "table_z": 0.0,
            "is_success": self.is_success(),
        }

        if self.task_id == "StackCube-v1":
            cube_a_pose = self._pose_to_vec7(u.cubeA.pose)
            cube_b_pose = self._pose_to_vec7(u.cubeB.pose)
            half_size = getattr(u, "cube_half_size", np.array([0.02, 0.02, 0.02]))
            half_arr = _to_numpy_unbatched(half_size).astype(np.float64)
            half_z = float(half_arr[2]) if half_arr.ndim > 0 and half_arr.size >= 3 else float(half_arr.item())
            is_grasping = bool(_to_numpy_unbatched(u.agent.is_grasping(u.cubeA)).item())
            state.update(
                {
                    "target_pose": cube_a_pose,
                    "cubeA_pose": cube_a_pose,
                    "cubeB_pose": cube_b_pose,
                    "cube_half_size": half_z,
                    "is_grasping_target": is_grasping,
                    "target_on_table": bool(cube_a_pose[2] > -0.05 and abs(cube_a_pose[0]) < 0.6 and abs(cube_a_pose[1]) < 0.6),
                }
            )
        else:  # PlugCharger-v1
            charger_base_pose = (
                self._pose_to_vec7(u.charger_base_pose)
                if hasattr(u, "charger_base_pose")
                else self._pose_to_vec7(u.charger.pose)
            )
            plug_pose = self._pose_to_vec7(u.obj_pose) if hasattr(u, "obj_pose") else charger_base_pose
            goal_pose = self._pose_to_vec7(u.goal_pose)
            receptacle_pose = self._pose_to_vec7(u.receptacle.pose)
            is_grasping = bool(_to_numpy_unbatched(u.agent.is_grasping(u.charger)).item())
            state.update(
                {
                    "target_pose": charger_base_pose,
                    "charger_base_pose": charger_base_pose,
                    "plug_pose": plug_pose,
                    "goal_pose": goal_pose,
                    "receptacle_pose": receptacle_pose,
                    "is_grasping_target": is_grasping,
                    "target_on_table": bool(charger_base_pose[2] > -0.05 and abs(charger_base_pose[0]) < 0.6 and abs(charger_base_pose[1]) < 0.6),
                }
            )
        return state

    def plan_pose_trajectory(
        self,
        target_ee_pose: np.ndarray,
        gripper_cmd: float,
        use_screw: bool = True,
    ) -> Optional[np.ndarray]:
        """Plan a multi-step 8D `pd_joint_pos` path to `target_ee_pose` via `mplib`."""
        planner = self._init_mplib_planner()
        if planner is None:
            q = self.solve_ik_to_qpos(target_ee_pose, gripper_cmd)
            return q[None, :] if q is not None else None

        import mplib

        raw_qpos = _to_numpy_unbatched(self.unwrapped.agent.robot.get_qpos()).astype(np.float64)
        mp_pose = mplib.Pose(p=target_ee_pose[:3], q=target_ee_pose[3:7])
        plan_global_fn = getattr(planner, "plan_pose", None) or planner.plan_qpos_to_pose

        # Always prefer deterministic continuous screw planning first so the redundant
        # 7-DoF arm stays on the nearest smooth IK branch (eliminating multimodal elbow flips).
        res = planner.plan_screw(mp_pose, raw_qpos, time_step=1.0 / 20.0)
        if res.get("status") != "Success":
            # Fallback: pick nearest IK solution to current/home qpos before global planning
            try:
                ik_status, ik_sols = planner.IK(mp_pose, raw_qpos, n_init_qpos=20)
                if ik_status == "Success" and ik_sols is not None and len(ik_sols) > 0:
                    home = getattr(self, "_home_qpos", raw_qpos[:7])
                    ref_q = 0.7 * raw_qpos[:7] + 0.3 * np.asarray(home, dtype=np.float64)[:7]
                    best_q = min(ik_sols, key=lambda q: float(np.linalg.norm(np.asarray(q)[:7] - ref_q)))
                    plan_qpos_fn = getattr(planner, "plan_qpos", None)
                    if plan_qpos_fn is not None:
                        res = plan_qpos_fn([np.asarray(best_q, dtype=np.float64)], raw_qpos, time_step=1.0 / 20.0)
            except Exception:
                pass
        if res.get("status") != "Success":
            res = plan_global_fn(mp_pose, raw_qpos, time_step=1.0 / 20.0)
        if res.get("status") != "Success":
            return None
        positions = np.asarray(res["position"], dtype=np.float32)[:, :7]
        grip_col = np.full((positions.shape[0], 1), float(gripper_cmd), dtype=np.float32)
        return np.concatenate([positions, grip_col], axis=1)

    def solve_ik_to_qpos(self, target_ee_pose: np.ndarray, gripper_cmd: float) -> Optional[np.ndarray]:
        planner = self._init_mplib_planner()
        if planner is None:
            return None
        raw_qpos = _to_numpy_unbatched(self.unwrapped.agent.robot.get_qpos()).astype(np.float64)
        status, solutions = planner.IK(target_ee_pose, raw_qpos)
        if status != "Success" or solutions is None or len(solutions) == 0:
            return None
        sol = np.asarray(solutions[0][:7], dtype=np.float32)
        return np.concatenate([sol, np.array([float(gripper_cmd)], dtype=np.float32)])

    def close(self) -> None:
        self._env.close()


def create_env(
    task_id: str,
    split: str,
    backend: str = "auto",
    config: Optional[Dict[str, Any]] = None,
) -> SingleArmEnvBase:
    """Instantiate ManiSkillSingleArmEnv or MockSingleArmManiSkillEnv."""
    from .mock_env import MockSingleArmManiSkillEnv

    mode = str(backend).strip().lower()
    if mode == "mock":
        return MockSingleArmManiSkillEnv(task_id=task_id, split=split, config=config)
    if mode == "maniskill":
        return ManiSkillSingleArmEnv(task_id=task_id, split=split, config=config)

    # Auto-detect ManiSkill3 availability
    try:
        import mani_skill  # noqa: F401

        return ManiSkillSingleArmEnv(task_id=task_id, split=split, config=config)
    except ImportError:
        return MockSingleArmManiSkillEnv(task_id=task_id, split=split, config=config)
