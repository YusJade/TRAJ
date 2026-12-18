"""In-process OpenPi local checkpoint policy wrapper for single-arm Pi0."""

from __future__ import annotations

from typing import Any, Dict, Optional
import numpy as np

from .base import SingleArmPolicy, encode_pi0_droid_obs


class Pi0LocalPolicy(SingleArmPolicy):
    """Loads an OpenPi checkpoint directly inside the current Python process."""

    def __init__(
        self,
        train_config_name: str,
        checkpoint_dir: str,
        action_horizon_exec: int = 8,
        value_token: Optional[float] = 1.0,
    ) -> None:
        super().__init__(
            name="pi0_local",
            action_horizon_exec=action_horizon_exec,
            value_token=value_token,
        )
        self.train_config_name = train_config_name
        self.checkpoint_dir = checkpoint_dir
        self._policy: Any = None

    def _ensure_loaded(self) -> Any:
        if self._policy is not None:
            return self._policy
        from openpi.policies import policy_config as _policy_config  # type: ignore
        from openpi.training import config as _config  # type: ignore

        cfg = _config.get_config(self.train_config_name)
        self._policy = _policy_config.create_trained_policy(cfg, self.checkpoint_dir)
        return self._policy

    def infer_action_chunk(self, obs: Dict[str, Any]) -> np.ndarray:
        policy = self._ensure_loaded()
        payload = encode_pi0_droid_obs(obs, instruction=self.instruction, value_token=self.value_token)
        out = policy.infer(payload)
        actions = out["actions"] if isinstance(out, dict) and "actions" in out else out
        arr = np.asarray(actions, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        return arr[:, :8]
