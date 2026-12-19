"""Single-arm 8D transforms (`(7, -1)` delta joints + 32D padding + value token) & OpenPi norm_stats."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict
import numpy as np


def pad_to_dim(arr: np.ndarray, target_dim: int, axis: int = -1) -> np.ndarray:
    """Zero-pad `arr` along `axis` up to `target_dim` (no-op if already >= target_dim)."""
    x = np.asarray(arr)
    cur = x.shape[axis]
    if cur >= target_dim:
        return x
    pad_widths = [(0, 0)] * x.ndim
    pad_widths[axis] = (0, target_dim - cur)
    return np.pad(x, pad_widths, mode="constant", constant_values=0.0)


def parse_uint8_hwc(image: Any) -> np.ndarray:
    arr = np.asarray(image)
    if np.issubdtype(arr.dtype, np.floating):
        if arr.max() <= 1.05:
            arr = (255.0 * np.clip(arr, 0.0, 1.0)).astype(np.uint8)
        else:
            arr = np.clip(arr, 0.0, 255.0).astype(np.uint8)
    if arr.ndim == 3 and arr.shape[0] == 3 and arr.shape[-1] != 3:
        arr = np.transpose(arr, (1, 2, 0))
    return arr


@dataclass(frozen=True)
class TrajDroidValueInputs:
    """OpenPi-compatible input transform for `panda_wristcam` 8D `qpos` + VCR `value` token.

    Fixes upstream `DroidInputs` by padding training `actions` from 8D -> `action_dim` (32D),
    masks out the unused 3rd camera (`right_wrist_0_rgb`), and passes unnormalized `value` in `[0, 1]`.
    """

    action_dim: int = 32
    model_type: str = "pi0"  # "pi0" | "pi0_fast"
    default_value_token: float = 1.0

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        if "observation/state" in data:
            raw_state = np.asarray(data["observation/state"], dtype=np.float32).reshape(-1)[:8]
        else:
            jpos = np.asarray(data["observation/joint_position"], dtype=np.float32).reshape(7)
            gpos = np.asarray(data["observation/gripper_position"], dtype=np.float32).reshape(1)
            raw_state = np.concatenate([jpos, gpos], axis=0)
        state = pad_to_dim(raw_state, self.action_dim, axis=-1).astype(np.float32)

        base_img = parse_uint8_hwc(data["observation/exterior_image_1_left"])
        wrist_img = parse_uint8_hwc(data["observation/wrist_image_left"])
        zero_img = np.zeros_like(base_img)

        if str(self.model_type).lower() == "pi0_fast":
            images = {
                "base_0_rgb": base_img,
                "base_1_rgb": zero_img,
                "wrist_0_rgb": wrist_img,
            }
            image_masks = {
                "base_0_rgb": np.bool_(True),
                "base_1_rgb": np.bool_(True),
                "wrist_0_rgb": np.bool_(True),
            }
        else:
            images = {
                "base_0_rgb": base_img,
                "left_wrist_0_rgb": wrist_img,
                "right_wrist_0_rgb": zero_img,
            }
            image_masks = {
                "base_0_rgb": np.bool_(True),
                "left_wrist_0_rgb": np.bool_(True),
                "right_wrist_0_rgb": np.bool_(False),
            }

        raw_val = data.get("value_label", data.get("value_token", data.get("value", self.default_value_token)))
        val_arr = np.clip(np.asarray(raw_val, dtype=np.float32).reshape(1), 0.0, 1.0)

        inputs: Dict[str, Any] = {
            "state": state,
            "image": images,
            "image_mask": image_masks,
            "value": val_arr,
        }

        if "actions" in data:
            act = np.asarray(data["actions"], dtype=np.float32)
            inputs["actions"] = pad_to_dim(act, self.action_dim, axis=-1).astype(np.float32)

        if "prompt" in data:
            inputs["prompt"] = data["prompt"]

        return inputs


@dataclass(frozen=True)
class TrajDroidOutputs:
    """Slices predicted 32D OpenPi action chunks back to 8D `[7 arm joints, 1 gripper]`."""

    effective_action_dim: int = 8

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        return {"actions": np.asarray(data["actions"][:, : self.effective_action_dim], dtype=np.float32)}


@dataclass(frozen=True)
class DeltaJointActions:
    """Converts first `arm_dof=7` joint targets into delta actions `a - q_t`; keeps gripper absolute (`mask=(7, -1)`)."""

    enabled: bool = True
    arm_dof: int = 7

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        if not self.enabled or "actions" not in data:
            return data
        out = dict(data)
        state = np.asarray(out["state"], dtype=np.float32)
        actions = np.asarray(out["actions"], dtype=np.float32).copy()
        d = int(self.arm_dof)
        actions[..., :d] -= np.expand_dims(state[..., :d], axis=-2)
        out["actions"] = actions
        return out


@dataclass(frozen=True)
class AbsoluteJointActions:
    """Inverse of `DeltaJointActions`: adds current `state[:7]` back to predicted delta joint actions."""

    enabled: bool = True
    arm_dof: int = 7

    def __call__(self, data: Dict[str, Any]) -> Dict[str, Any]:
        if not self.enabled or "actions" not in data:
            return data
        out = dict(data)
        state = np.asarray(out["state"], dtype=np.float32)
        actions = np.asarray(out["actions"], dtype=np.float32).copy()
        d = int(self.arm_dof)
        actions[..., :d] += np.expand_dims(state[..., :d], axis=-2)
        out["actions"] = actions
        return out


def compute_openpi_norm_stats_from_arrays(
    states_8d: np.ndarray,
    action_chunks_8d: np.ndarray,
    action_dim: int = 32,
    use_delta_joint_actions: bool = True,
    arm_dof: int = 7,
) -> Dict[str, Any]:
    """Compute exact 32D `norm_stats.json` matching `openpi.shared.normalize` (`state` & `actions`).

    Applies `(7, -1)` delta transform before computing `actions` mean/std/q01/q99 when
    `use_delta_joint_actions=True`, matching OpenPi's `transform_dataset` execution order!
    """
    states_pad = pad_to_dim(np.asarray(states_8d, dtype=np.float64), action_dim, axis=-1)
    acts = np.asarray(action_chunks_8d, dtype=np.float64).copy()
    if use_delta_joint_actions:
        acts[..., :arm_dof] -= states_pad[:, None, :arm_dof]
    acts_flat = pad_to_dim(acts.reshape(-1, acts.shape[-1]), action_dim, axis=-1)

    def _calc(x: np.ndarray) -> Dict[str, Any]:
        return {
            "mean": np.mean(x, axis=0).tolist(),
            "std": np.maximum(np.std(x, axis=0), 1e-6).tolist(),
            "q01": np.quantile(x, 0.01, axis=0).tolist(),
            "q99": np.quantile(x, 0.99, axis=0).tolist(),
        }

    return {
        "norm_stats": {
            "state": _calc(states_pad),
            "actions": _calc(acts_flat),
        }
    }


def save_openpi_norm_stats(norm_stats_payload: Dict[str, Any], output_dir: Path | str) -> Path:
    """Save `norm_stats.json` under `output_dir` in OpenPi's exact schema."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    target = out / "norm_stats.json"
    with open(target, "w", encoding="utf-8") as f:
        json.dump(norm_stats_payload, f, indent=2)
    return target
