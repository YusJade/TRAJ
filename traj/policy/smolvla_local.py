"""In-process LeRobot SmolVLA policy wrapper for single-arm StackCube-v1 (RTX 3050 8GB friendly)."""

from __future__ import annotations

from typing import Any, Dict, Optional
import numpy as np

from ..core.types import build_ee_rot6d_state
from .base import SingleArmPolicy


def encode_smolvla_obs(
    obs: Dict[str, Any],
    instruction: str,
    value_token: Optional[float] = 1.0,
    use_value_state: bool = True,
    state_representation: str = "qpos",
) -> Dict[str, Any]:
    """Pack ManiSkill single-arm obs into LeRobot SmolVLA numpy dict before torch conversion.

    Produces:
      - `observation.images.exterior`: float32 [1, 3, H, W] in [0, 1]
      - `observation.images.wrist`: float32 [1, 3, H, W] in [0, 1]
      - `observation.state`:
          * `state_representation == "qpos"`: float32 [1, 9] (`[q1..q7, gripper_pos, v_t]`) or [1, 8]
          * `state_representation == "ee_rot6d"`: float32 [1, 11] (`[tcp_xyz(3), rot6d(6), gripper_pos(1), v_t]`) or [1, 10]
      - `task`: [instruction]
    """
    rep = str(state_representation or "qpos").strip().lower()
    if rep == "ee_rot6d":
        if "ee_rot6d" in obs:
            base_state = np.asarray(obs["ee_rot6d"], dtype=np.float32).reshape(-1)[:10]
        else:
            ee_pose = np.asarray(obs["ee_pose"], dtype=np.float32).reshape(-1)[:7]
            grip = float(np.asarray(obs.get("gripper_position", obs["qpos"][7:8]), dtype=np.float32).reshape(-1)[0])
            base_state = build_ee_rot6d_state(ee_pose, grip)
    else:
        base_state = np.asarray(obs["qpos"], dtype=np.float32).reshape(-1)[:8]

    if use_value_state:
        v_val = 1.0 if value_token is None else float(np.clip(value_token, 0.0, 1.0))
        state = np.concatenate([base_state, np.array([v_val], dtype=np.float32)], axis=0)
    else:
        state = base_state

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


def _import_smolvla_classes() -> tuple[Any, Any]:
    """Import `SmolVLAConfig` and `SmolVLAPolicy` across LeRobot package layouts."""
    for base in ("lerobot.policies.smolvla", "lerobot.common.policies.smolvla"):
        try:
            cfg_mod = __import__(f"{base}.configuration_smolvla", fromlist=["SmolVLAConfig"])
            pol_mod = __import__(f"{base}.modeling_smolvla", fromlist=["SmolVLAPolicy"])
            return getattr(cfg_mod, "SmolVLAConfig"), getattr(pol_mod, "SmolVLAPolicy")
        except ImportError:
            continue
    raise ImportError(
        "Could not import SmolVLA from lerobot. Install LeRobot with SmolVLA support: "
        "`pip install 'lerobot[smolvla]'`."
    )


def _import_smolvla_policy_cls() -> Any:
    """Backward-compatible helper returning `SmolVLAPolicy`."""
    return _import_smolvla_classes()[1]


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
        stats_path: Optional[str] = None,
        policy_obj: Any = None,
        state_representation: Optional[str] = None,
        action_dim: Optional[int] = None,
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
        self.stats_path = stats_path
        self._stats: Optional[Dict[str, Any]] = None
        self._tokenizer: Any = None
        self._state_representation_override = state_representation
        self._action_dim_override = action_dim
        self._resolved_state_representation: str = str(state_representation or "qpos")
        self._resolved_action_dim: int = int(action_dim) if action_dim is not None else 8
        self._resolved_control_mode: str = "pd_joint_pos"
        self._load_stats_only()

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

        import os

        SmolVLAConfig, SmolVLAPolicy = _import_smolvla_classes()
        from lerobot.configs.policies import PreTrainedConfig

        dev = self._resolve_device()
        config = PreTrainedConfig.from_pretrained(self.checkpoint_dir)
        if not isinstance(config, SmolVLAConfig):
            raise TypeError(f"Expected a SmolVLAConfig at {self.checkpoint_dir}, got {type(config)}")
        vlm_dir = os.environ.get("SMOLVLM2_MODEL_DIR")
        if vlm_dir and os.path.isdir(vlm_dir) and hasattr(config, "vlm_model_name"):
            config.vlm_model_name = vlm_dir
        policy = SmolVLAPolicy.from_pretrained(self.checkpoint_dir, config=config)
        policy.eval()
        policy.to(dev)
        self._policy = policy
        self._load_aux()
        return self._policy

    def _load_stats_only(self) -> None:
        import json
        from pathlib import Path

        if self._stats is None:
            stats_file = (
                Path(self.stats_path)
                if self.stats_path
                else Path(self.checkpoint_dir) / "smolvla_norm_stats.json"
            )
            if stats_file.is_file():
                self._stats = json.loads(stats_file.read_text(encoding="utf-8"))

        stats = self._stats or {}
        meta = stats.get("_meta") if isinstance(stats.get("_meta"), dict) else {}

        if self._state_representation_override:
            self._resolved_state_representation = str(self._state_representation_override).strip().lower()
        elif meta.get("state_representation"):
            self._resolved_state_representation = str(meta["state_representation"]).strip().lower()
        elif isinstance(stats.get("observation.state"), dict) and len(stats["observation.state"].get("mean", [])) in (10, 11):
            self._resolved_state_representation = "ee_rot6d"
        else:
            self._resolved_state_representation = "qpos"

        if self._action_dim_override is not None:
            self._resolved_action_dim = int(self._action_dim_override)
        elif meta.get("action_dim"):
            self._resolved_action_dim = int(meta["action_dim"])
        elif isinstance(stats.get("action"), dict) and len(stats["action"].get("mean", [])) > 0:
            self._resolved_action_dim = len(stats["action"]["mean"])
        else:
            self._resolved_action_dim = 8

        if meta.get("control_mode"):
            self._resolved_control_mode = str(meta["control_mode"])
        elif self._resolved_action_dim == 7:
            self._resolved_control_mode = "pd_ee_delta_pose"
        else:
            self._resolved_control_mode = "pd_joint_pos"

    @property
    def state_representation(self) -> str:
        return self._resolved_state_representation

    @property
    def action_dim(self) -> int:
        return self._resolved_action_dim

    @property
    def control_mode(self) -> str:
        return self._resolved_control_mode

    def _load_aux(self) -> None:
        self._load_stats_only()
        if self._tokenizer is None:
            tok = None
            try:
                tok = self._policy.model.vlm_with_expert.processor.tokenizer
            except Exception:
                tok = None
            if tok is None:
                from transformers import AutoTokenizer

                tok = AutoTokenizer.from_pretrained(self._policy.config.vlm_model_name)
            self._tokenizer = tok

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
            state_representation=self._resolved_state_representation,
        )

        # Support injected mock/callable policies in unit tests without requiring torch
        if not hasattr(policy, "parameters"):
            out = policy.predict_action_chunk(batch_np) if hasattr(policy, "predict_action_chunk") else policy.select_action(batch_np)
            arr = np.asarray(out, dtype=np.float32)
            if arr.ndim == 3:
                arr = arr[0]
            if arr.ndim == 1:
                arr = arr[None, :]
            return arr[:, : self._resolved_action_dim]

        import torch

        dev = self._resolve_device()
        batch: Dict[str, Any] = {}
        for k, v in batch_np.items():
            if isinstance(v, np.ndarray):
                batch[k] = torch.from_numpy(v).to(dev)
            else:
                batch[k] = v

        # Normalize state with the training dataset statistics (PAS-VF MEAN_STD pipeline).
        stats = self._stats or {}
        if stats.get("observation.state") and "observation.state" in batch:
            st = stats["observation.state"]
            mean = torch.tensor(st["mean"], dtype=torch.float32, device=dev)
            std = torch.tensor(st["std"], dtype=torch.float32, device=dev).clamp_min(1e-6)
            batch["observation.state"] = (batch["observation.state"] - mean) / std

        # Tokenize the task string exactly as LeRobot's TokenizerProcessorStep does.
        task = batch_np.get("task", [self.instruction])
        batch.pop("task", None)
        tasks = task if isinstance(task, (list, tuple)) else [task]
        tasks = [t if str(t).endswith("\n") else f"{t}\n" for t in tasks]
        config = getattr(policy, "config", None)
        max_len = int(getattr(config, "tokenizer_max_length", 48) or 48)
        padding = str(getattr(config, "pad_language_to", "max_length") or "max_length")
        if self._tokenizer is not None:
            tok_out = self._tokenizer(
                tasks,
                max_length=max_len,
                truncation=True,
                padding=padding,
                padding_side="right",
                return_tensors="pt",
            )
            batch["observation.language.tokens"] = tok_out["input_ids"].to(dev)
            batch["observation.language.attention_mask"] = tok_out["attention_mask"].to(dev).to(torch.bool)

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
        if stats.get("action"):
            at = stats["action"]
            mean = np.asarray(at["mean"], dtype=np.float32)
            std = np.maximum(np.asarray(at["std"], dtype=np.float32), 1e-6)
            if arr.shape[-1] == mean.shape[0]:
                arr = arr * std + mean
        return arr[:, : self._resolved_action_dim].astype(np.float32)
