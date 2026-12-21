"""Base interface and OpenPi DROID single-arm observation encoder for Pi0 policies."""

from __future__ import annotations

import abc
from pathlib import Path
from typing import Any, Dict, Optional
import numpy as np
import yaml


def load_policy_config(config_path: Optional[Path | str] = None) -> Dict[str, Any]:
    path = (
        Path(config_path)
        if config_path is not None
        else Path(__file__).resolve().parents[2] / "configs" / "pi0_single_arm.yaml"
    )
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def encode_pi0_droid_obs(
    obs: Dict[str, Any],
    instruction: str,
    value_token: Optional[float] = None,
) -> Dict[str, Any]:
    """Pack ManiSkill single-arm obs into OpenPi `droid_policy.DroidInputs` schema.

    Matches `openpi/policies/droid_policy.py`:
      - `observation/exterior_image_1_left`: uint8 [H, W, 3]
      - `observation/wrist_image_left`: uint8 [H, W, 3]
      - `observation/joint_position`: float32 [7]
      - `observation/gripper_position`: float32 [1]
      - `prompt`: str
    Optionally attaches `value_token` (e.g. `1.0` for RePO-VLA VCR inference).
    """
    qpos = np.asarray(obs["qpos"], dtype=np.float32).reshape(-1)
    joint_pos = np.asarray(obs.get("joint_position", qpos[:7]), dtype=np.float32).reshape(7)
    grip_pos = np.asarray(obs.get("gripper_position", qpos[7:8]), dtype=np.float32).reshape(1)
    ext_img = np.asarray(obs["exterior_rgb"], dtype=np.uint8)
    wrist_img = np.asarray(obs["wrist_rgb"], dtype=np.uint8)

    payload: Dict[str, Any] = {
        "observation/exterior_image_1_left": ext_img,
        "observation/wrist_image_left": wrist_img,
        "observation/joint_position": joint_pos,
        "observation/gripper_position": grip_pos,
        "prompt": str(instruction),
    }
    if value_token is not None:
        payload["value_token"] = float(value_token)
    return payload


class SingleArmPolicy(abc.ABC):
    """Abstract single-arm policy returning 8D `pd_joint_pos` action chunks `[H, 8]`."""

    def __init__(
        self,
        name: str = "pi0_single_arm",
        action_horizon_exec: int = 8,
        value_token: Optional[float] = 1.0,
    ) -> None:
        self.name = name
        self.action_horizon_exec = max(1, int(action_horizon_exec))
        self.value_token = value_token
        self.instruction: str = ""

    def reset(self) -> None:
        """Reset per-episode internal buffers if any."""

    def set_instruction(self, instruction: str) -> None:
        self.instruction = str(instruction)

    def bind_env(self, env: Any) -> None:
        """Optional hook used only by scripted/oracle test policies."""

    @abc.abstractmethod
    def infer_action_chunk(self, obs: Dict[str, Any]) -> np.ndarray:
        """Given normalized env `obs`, return float32 action chunk of shape `[H, 8]`."""


def create_policy(
    backend: str = "websocket",
    policy_config: Optional[Dict[str, Any]] = None,
    ws_host: Optional[str] = None,
    ws_port: Optional[int] = None,
    checkpoint_dir: Optional[str] = None,
    train_config_name: Optional[str] = None,
    scripted_behavior: str = "mixed",
    value_token: Optional[float] = None,
    action_horizon_exec: Optional[int] = None,
) -> SingleArmPolicy:
    """Factory creating WebSocket, Local OpenPi, Local SmolVLA, or Scripted single-arm policy."""
    from .pi0_local import Pi0LocalPolicy
    from .pi0_websocket import Pi0WebsocketPolicy
    from .scripted_policy import ScriptedTestPolicy
    from .smolvla_local import SmolVLALocalPolicy

    cfg = policy_config or load_policy_config()
    horizon = int(action_horizon_exec if action_horizon_exec is not None else cfg.get("action_horizon_exec", 8))
    vc_cfg = cfg.get("value_conditioning", {})
    v_tok = (
        value_token
        if value_token is not None
        else (float(vc_cfg.get("value_token", 1.0)) if vc_cfg.get("enabled", True) else None)
    )

    mode = str(backend).strip().lower()
    if mode == "websocket":
        ws_cfg = cfg.get("websocket", {})
        host = ws_host or str(ws_cfg.get("host", "127.0.0.1"))
        port = int(ws_port if ws_port is not None else ws_cfg.get("port", 8000))
        timeout_s = float(ws_cfg.get("timeout_s", 30.0))
        return Pi0WebsocketPolicy(
            host=host,
            port=port,
            timeout_s=timeout_s,
            action_horizon_exec=horizon,
            value_token=v_tok,
        )
    if mode == "local":
        loc_cfg = cfg.get("local", {})
        t_cfg = train_config_name or str(loc_cfg.get("train_config_name", "pi0_droid_finetune"))
        ckpt = checkpoint_dir or str(loc_cfg.get("checkpoint_dir", "checkpoints/pi0_single_arm/latest"))
        return Pi0LocalPolicy(
            train_config_name=t_cfg,
            checkpoint_dir=ckpt,
            action_horizon_exec=horizon,
            value_token=v_tok,
        )
    if mode in ("smolvla", "smolvla_local"):
        ckpt = checkpoint_dir or "checkpoints/smolvla/latest"
        return SmolVLALocalPolicy(
            checkpoint_dir=ckpt,
            action_horizon_exec=horizon,
            value_token=v_tok,
            use_value_state=True,
        )
    if mode in ("scripted", "mock"):
        return ScriptedTestPolicy(
            behavior=scripted_behavior,
            action_horizon_exec=horizon,
            value_token=v_tok,
        )
    raise ValueError(
        f"Unsupported policy backend '{backend}'. Expected 'websocket', 'local', 'smolvla', or 'scripted'."
    )
