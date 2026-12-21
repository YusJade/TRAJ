"""Unit tests for SmolVLA LeRobot export (9D value state), local policy wrapper, and trainer helpers."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import numpy as np
import pytest

from traj.collectors.eval_runner import evaluate_policy
from traj.dataset.hdf5_io import save_episode_hdf5
from traj.dataset.lerobot_exporter import export_to_openpi_lerobot
from traj.policy import SmolVLALocalPolicy, create_policy, encode_smolvla_obs


def _make_dummy_episode(
    out_dir: Path,
    ep_id: int,
    *,
    category: str,
    success: bool,
    contains_recovery: bool = False,
    recovery_start_frame: int = -1,
    pas_vf_labeled: bool = True,
    split: str = "train",
    n_steps: int = 12,
) -> Path:
    t = n_steps
    qpos = np.linspace(0.0, 0.5, t * 8, dtype=np.float32).reshape(t, 8)
    action = np.linspace(-0.2, 0.2, t * 8, dtype=np.float32).reshape(t, 8)
    action[:, 7] = -1.0
    ext = np.full((t, 64, 64, 3), 120, dtype=np.uint8)
    wrist = np.full((t, 64, 64, 3), 60, dtype=np.uint8)
    vlab = np.linspace(0.1, 0.95, t, dtype=np.float32) if success else np.linspace(0.1, 0.2, t, dtype=np.float32)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"episode{ep_id}.hdf5"
    save_episode_hdf5(
        path,
        {
            "qpos": qpos,
            "joint_position": qpos[:, :7],
            "gripper_position": qpos[:, 7:8],
            "ee_pose": np.zeros((t, 7), dtype=np.float32),
            "phase": ["normal"] * t,
            "error_stage_precise": ["none"] * t,
            "is_error_frame": np.zeros(t, dtype=np.bool_),
            "is_recovery_frame": np.zeros(t, dtype=np.bool_),
            "action": action,
            "exterior_rgb": ext,
            "wrist_rgb": wrist,
            "value_label": vlab,
            "pas_vf_progress": vlab,
        },
        attrs={
            "task_id": "StackCube-v1",
            "instruction": "Stack the red cube on the green cube.",
            "split": split,
            "seed": 3000 + ep_id,
            "category": category,
            "success": success,
            "contains_recovery": contains_recovery,
            "recovery_start_frame": recovery_start_frame,
            "pas_vf_labeled": pas_vf_labeled,
        },
    )
    return path


def test_export_smolvla_9d_value_state_stages(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _make_dummy_episode(raw / "clean" / "data", 0, category="expert_clean", success=True, n_steps=10)
    _make_dummy_episode(
        raw / "recovery" / "data",
        1,
        category="rollout_failure_recovery",
        success=True,
        contains_recovery=True,
        recovery_start_frame=4,
        n_steps=12,
    )
    _make_dummy_episode(raw / "fail" / "data", 2, category="rollout_fail", success=False, n_steps=8)

    # 1) Clean stage: only clean episode, 9D state with v_t == 1.0
    out_clean = tmp_path / "lr_clean"
    res_clean = export_to_openpi_lerobot(
        [raw], out_clean, schema="smolvla", stage="clean", include_value_state=True, enforce_train_split=True
    )
    assert res_clean["total_episodes"] == 1
    assert res_clean["state_dim"] == 9
    assert (out_clean / "meta" / "stats.json").is_file()
    stats = json.loads((out_clean / "meta" / "stats.json").read_text(encoding="utf-8"))
    assert len(stats["observation.state"]["mean"]) == 9
    assert stats["observation.state"]["mean"][8] == pytest.approx(1.0)

    # 2) RAI stage: clean (10 frames) + TSER suffix of recovery (12 - 4 = 8 frames), fail excluded
    out_rai = tmp_path / "lr_rai"
    res_rai = export_to_openpi_lerobot([raw], out_rai, schema="smolvla", stage="rai", include_value_state=True)
    assert res_rai["total_episodes"] == 2
    assert res_rai["total_frames"] == 18

    # 3) VCR stage: all 3 episodes (10 + 12 + 8 = 30 frames), 9th dim uses real value_label (< 1.0 mean)
    out_vcr = tmp_path / "lr_vcr"
    res_vcr = export_to_openpi_lerobot(
        [raw], out_vcr, schema="smolvla", stage="vcr", include_value_state=True, require_pas_vf_labels=True
    )
    assert res_vcr["total_episodes"] == 3
    assert res_vcr["total_frames"] == 30
    vcr_stats = json.loads((out_vcr / "meta" / "stats.json").read_text(encoding="utf-8"))
    assert 0.1 < vcr_stats["observation.state"]["mean"][8] < 0.9


def test_smolvla_local_policy_and_mock_eval(tmp_path: Path) -> None:
    class _DummySmolVLA:
        def __init__(self) -> None:
            self.last_batch = None

        def reset(self) -> None:
            pass

        def predict_action_chunk(self, batch):
            self.last_batch = batch
            return np.zeros((1, 10, 8), dtype=np.float32)

    dummy = _DummySmolVLA()
    pol = SmolVLALocalPolicy(checkpoint_dir="unused", action_horizon_exec=4, value_token=1.0, policy_obj=dummy)
    pol.set_instruction("Stack the red cube on the green cube.")
    obs = {
        "qpos": np.zeros(8, dtype=np.float32),
        "exterior_rgb": np.full((64, 64, 3), 255, dtype=np.uint8),
        "wrist_rgb": np.zeros((64, 64, 3), dtype=np.uint8),
    }
    encoded = encode_smolvla_obs(obs, instruction="Stack", value_token=0.75, use_value_state=True)
    assert encoded["observation.state"].shape == (1, 9)
    assert encoded["observation.state"][0, 8] == pytest.approx(0.75)
    assert encoded["observation.images.exterior"].shape == (1, 3, 64, 64)
    assert encoded["observation.images.exterior"].max() == pytest.approx(1.0)

    chunk = pol.infer_action_chunk(obs)
    assert chunk.shape == (10, 8)
    assert dummy.last_batch["observation.state"][0, 8] == pytest.approx(1.0)

    # Factory check
    factory_pol = create_policy(backend="smolvla", checkpoint_dir=str(tmp_path / "ckpt"), action_horizon_exec=4)
    assert isinstance(factory_pol, SmolVLALocalPolicy)
    assert factory_pol.action_horizon_exec == 4

    # Full mock eval loop with injected SmolVLALocalPolicy
    res = evaluate_policy(
        task="StackCube-v1",
        policy=pol,
        split="eval",
        num_episodes=1,
        output_root=tmp_path / "eval_out",
        sim_backend="mock",
        save_video=False,
    )
    assert res["summary"]["total_episodes"] == 1


def test_train_smolvla_dataset_and_cli(tmp_path: Path) -> None:
    raw = tmp_path / "raw"
    _make_dummy_episode(raw / "clean" / "data", 0, category="expert_clean", success=True, n_steps=10)
    ds_dir = tmp_path / "smol_ds"
    export_to_openpi_lerobot([raw], ds_dir, schema="smolvla", stage="clean", include_value_state=True)

    script_path = Path(__file__).resolve().parents[1] / "scripts" / "train_smolvla.py"
    spec = importlib.util.spec_from_file_location("train_smolvla", script_path)
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)

    ds = mod.SmolVLAShardDataset(ds_dir, chunk_size=12)
    assert len(ds) == 10
    item = ds[0]
    assert item["observation.state"].shape == (9,)
    assert item["action"].shape == (12, 8)
    assert item["observation.images.exterior"].shape == (3, 64, 64)

    args = mod.build_parser().parse_args(
        ["--dataset-dir", str(ds_dir), "--output-dir", str(tmp_path / "out"), "--use-vlm-lora", "--benchmark-only"]
    )
    assert args.use_vlm_lora is True
    assert args.benchmark_only is True
