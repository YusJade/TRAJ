"""In-process LeRobot SmolVLA policy wrapper for single-arm StackCube-v1 (RTX 3050 8GB friendly)."""

from __future__ import annotations

from typing import Any, Dict, Optional
import numpy as np

from .base import SingleArmPolicy


def encode_smolvla_obs(
    obs: Dict[str, Any],
    instruction: str,
    value_token: Optional[float] = 1.0,
    use_value_state: bool = True,
) -> Dict[str, Any]:
    """Pack ManiSkill single-arm obs into LeRobot SmolVLA numpy dict before torch conversion.

    Produces:
      - `observation.images.exterior`: float32 [1, 3, H, W] in [0, 1]
      - `observation.images.wrist`: float32 [1, 3, H, W] in [0, 1]
      - `observation.state`: float32 [1, 9] (`[q1..q7, gripper_pos, v_t]`) when `use_value_state=True`,
        else float32 [1, 8]
      - `task`: [instruction]
    """
    qpos = np.asarray(obs["qpos"], dtype=np.float32).reshape(-1)[:8]
    if use_value_state:
        v_val = 1.0 if value_token is None else float(np.clip(value_token, 0.0, 1.0))
        state = np.concatenate([qpos, np.array([v_val], dtype=np.float32)], axis=0)
    else:
        state = qpos

    def _to_chw_float(img: Any) -> np.ndarray:
        arr = np.asarray(img)
        if arr.ndim == 3 and arr.shape[-1] == 3:
            arr = np.transpose(arr, (2, 0, 1))
        arr = arr.astype(np.float32)
        if arr.max() > 1.05:
            arr = arr / 255.0
        return np.clip(arr, 0.0, 1.0)[None, ...]

    return {
        "observation.images.exterior": _to_chw_float(obs["exterior_rgb"]),
        "observation.images.wrist": _to_chw_float(obs["wrist_rgb"]),
        "observation.state": state[None, :].astype(np.float32),
        "task": [str(instruction)],
    }


def _import_smolvla_policy_cls() -> Any:
    """Import `SmolVLAPolicy` across LeRobot 0.2 / 0.3 / 0.4 package layouts."""
    for mod_path in (
        "lerobot.policies.smolvla.modeling_smolvla",
        "lerobot.common.policies.smolvla.modeling_smolvla",
    ):
        try:
            mod = __import__(mod_path, fromlist=["SmolVLAPolicy"])
            return getattr(mod, "SmolVLAPolicy")
        except ImportError:
            continue
    raise ImportError(
        "Could not import SmolVLAPolicy from lerobot. Install LeRobot with SmolVLA support: "
        "`pip install 'lerobot[smolvla]'`."
    )


class SmolVLALocalPolicy(SingleArmPolicy):
    """Loads a local LeRobot SmolVLA checkpoint in-process (PyTorch bf16/fp32, ~1.5 GB VRAM)."""

    def __init__(
        self,
        checkpoint_dir: str,
        action_horizon_exec: int = 8,
        value_token: Optional[float] = 1.0,
        use_value_state: bool = True,
        device: str = "auto",
        use_bf16: bool = True,
        policy_obj: Any = None,
    ) -> None:
        super().__init__(
            name="smolvla_local",
            action_horizon_exec=action_horizon_exec,
            value_token=value_token,
        )
        self.checkpoint_dir = str(checkpoint_dir)
        self.use_value_state = bool(use_value_state)
        self.device = str(device)
        self.use_bf16 = bool(use_bf16)
        self._policy: Any = policy_obj
        self._resolved_device: Optional[str] = None

    def _resolve_device(self) -> str:
        if self._resolved_device is not None:
            return self._resolved_device
        if self.device != "auto":
            self._resolved_device = self.device
            return self._resolved_device
        try:
            import torch

            self._resolved_device = "cuda" if torch.cuda.is_available() else "cpu"
        except ImportError:
            self._resolved_device = "cpu"
        return self._resolved_device

    def _ensure_loaded(self) -> Any:
        if self._policy is not None:
            return self._policy
        import torch

        SmolVLAPolicy = _import_smolvla_policy_cls()
        dev = self._resolve_device()
        policy = SmolVLAPolicy.from_pretrained(self.checkpoint_dir)
        policy.eval()
        policy.to(dev)
        self._policy = policy
        return self._policy

    def reset(self) -> None:
        if self._policy is not None and hasattr(self._policy, "reset"):
            self._policy.reset()

    def infer_action_chunk(self, obs: Dict[str, Any]) -> np.ndarray:
        policy = self._ensure_loaded()
        batch_np = encode_smolvla_obs(
            obs,
            instruction=self.instruction,
            value_token=self.value_token,
            use_value_state=self.use_value_state,
        )

        # Support injected mock/callable policies in unit tests without requiring torch
        if not hasattr(policy, "parameters"):
            out = policy.predict_action_chunk(batch_np) if hasattr(policy, "predict_action_chunk") else policy.select_action(batch_np)
            arr = np.asarray(out, dtype=np.float32)
            if arr.ndim == 3:
                arr = arr[0]
            if arr.ndim == 1:
                arr = arr[None, :]
            return arr[:, :8]

        import torch

        dev = self._resolve_device()
        batch: Dict[str, Any] = {}
        for k, v in batch_np.items():
            if isinstance(v, np.ndarray):
                batch[k] = torch.from_numpy(v).to(dev)
            else:
                batch[k] = v

        use_amp = self.use_bf16 and dev.startswith("cuda") and torch.cuda.is_bf16_supported()
        with torch.inference_mode():
            ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_amp else torch.no_grad()
            with ctx:
                if hasattr(policy, "predict_action_chunk"):
                    pred = policy.predict_action_chunk(batch)
                else:
                    pred = policy.select_action(batch)

        arr = pred.detach().float().cpu().numpy() if hasattr(pred, "detach") else np.asarray(pred, dtype=np.float32)
        if arr.ndim == 3:
            arr = arr[0]
        if arr.ndim == 1:
            arr = arr[None, :]
        return arr[:, :8].astype(np.float32)
