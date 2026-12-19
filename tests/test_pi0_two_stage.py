"""Tests for RePO-VLA Two-Stage Pi0 Training Pipeline (Stage I: RAI -> Stage II: VCR)."""

from pathlib import Path
import json
import subprocess
import numpy as np
import pytest

from traj.cli import main as cli_main
from traj.collectors.eval_runner import evaluate_policy
from traj.collectors.expert_collector import collect_expert_trajectories
from traj.collectors.rollout_collector import collect_policy_rollouts
from traj.dataset.hdf5_io import load_episode_hdf5
from traj.pi0_training import (
    AbsoluteJointActions,
    DeltaJointActions,
    TrajDroidOutputs,
    TrajDroidValueInputs,
    TrajPi0Dataset,
    WeightedIndexDataset,
)
from traj.policy.base import create_policy
from traj.value.inference import PASVFInferenceEngine
from traj.value.trainer import train_pas_vf


def test_droid_value_transforms_and_delta_roundtrip():
    raw_sample = {
        "observation/exterior_image_1_left": np.full((224, 224, 3), 120, dtype=np.uint8),
        "observation/wrist_image_left": np.full((224, 224, 3), 80, dtype=np.uint8),
        "observation/joint_position": np.linspace(0.1, 0.7, 7, dtype=np.float32),
        "observation/gripper_position": np.array([1.0], dtype=np.float32),
        "actions": np.tile(np.linspace(0.2, 0.9, 8, dtype=np.float32), (50, 1)),
        "value_label": np.array([0.42], dtype=np.float32),
        "prompt": "Pick up the red cube and stack it stably onto the green cube.",
    }
    raw_sample["actions"][:, 7] = -1.0  # Gripper close target

    in_tf = TrajDroidValueInputs(action_dim=32, model_type="pi0")
    delta_tf = DeltaJointActions(enabled=True, arm_dof=7)
    abs_tf = AbsoluteJointActions(enabled=True, arm_dof=7)
    out_tf = TrajDroidOutputs(effective_action_dim=8)

    packed = in_tf(raw_sample)
    assert packed["state"].shape == (32,)
    assert packed["actions"].shape == (50, 32)
    assert np.allclose(packed["actions"][:, 8:], 0.0)
    assert packed["image_mask"]["base_0_rgb"] == np.bool_(True)
    assert packed["image_mask"]["left_wrist_0_rgb"] == np.bool_(True)
    assert packed["image_mask"]["right_wrist_0_rgb"] == np.bool_(False)
    assert np.allclose(packed["value"], [0.42])

    delta_packed = delta_tf(packed)
    # First 7 arm joints become relative delta (0.2 - 0.1 = 0.1, ...), 8th dim gripper stays absolute (-1.0)!
    assert np.allclose(delta_packed["actions"][0, :7], raw_sample["actions"][0, :7] - raw_sample["observation/joint_position"])
    assert np.allclose(delta_packed["actions"][:, 7], -1.0)

    restored = out_tf(abs_tf(delta_packed))
    assert restored["actions"].shape == (50, 8)
    assert np.allclose(restored["actions"], raw_sample["actions"], atol=1e-6)


def test_two_stage_rai_and_vcr_datasets_and_cli(tmp_path: Path):
    data_root = tmp_path / "data"

    # 1. Collect clean, perturbed, and mixed rollout trajectories
    collect_expert_trajectories(
        task="StackCube-v1",
        split="train",
        mode="clean",
        num_episodes=4,
        output_root=data_root,
        seed_start=3000,
        sim_backend="mock",
        save_video=False,
    )
    pert = collect_expert_trajectories(
        task="StackCube-v1",
        split="train",
        mode="perturbed",
        error_types="grasp_slip:1.0",
        num_episodes=1,
        output_root=data_root,
        seed_start=3010,
        sim_backend="mock",
        save_video=False,
    )
    rol = collect_policy_rollouts(
        task="StackCube-v1",
        policy=create_policy(backend="scripted", scripted_behavior="mixed"),
        split="train",
        num_episodes=3,
        output_root=data_root,
        enable_recovery=True,
        timeout_threshold=45,
        planning_hold_frames=4,
        seed_start=3000,
        sim_backend="mock",
        save_video=False,
        run_tag="two_stage",
    )

    # 2. Train PAS-VF & write back learned value_label
    ckpt_dir = tmp_path / "pas_vf"
    train_pas_vf(
        train_dirs=[data_root / "expert" / "StackCube-v1" / "clean" / "train"],
        checkpoint_dir=ckpt_dir,
        backbone_override="lightweight",
        epochs_override=30,
    )
    PASVFInferenceEngine(checkpoint_dir=ckpt_dir).infer_directory(
        input_dirs=[data_root],
        write_back=True,
    )

    # 3. Verify Stage I (RAI): excludes pure fail, TSER-slices perturbed & rollout_failure_recovery
    ds_rai = TrajPi0Dataset(data_dirs=[data_root], stage="rai", action_horizon=20, rai_lambda=2.5)
    sum_rai = ds_rai.summary()
    # 4 clean + 1 perturbed + 1 rollout_success + 1 rollout_failure_recovery = 7 retained; 1 rollout_fail dropped
    assert sum_rai["total_episodes"] == 7
    assert "rollout_fail" not in sum_rai["by_category"]
    assert sum_rai["recovery_slice_frames"] > 0

    # Verify TSER slice starts strictly at `recovery_start_frame` of raw perturbed episode
    raw_pert = load_episode_hdf5(pert["outcomes"][0].hdf5_path)
    t_rec = int(raw_pert["attrs"]["recovery_start_frame"])
    pert_meta = [e for e in ds_rai.episodes if e.category == "expert_perturbed"][0]
    assert pert_meta.slice_start == t_rec
    assert np.allclose(pert_meta.qpos[0], raw_pert["qpos"][t_rec])

    # Verify Eq. (1) lambda sample weights & WeightedIndexDataset
    w = ds_rai.sample_weights()
    assert np.isclose(np.max(w), 2.5) and np.isclose(np.min(w), 1.0)
    w_ds = WeightedIndexDataset(ds_rai, seed=0)
    item0 = w_ds[0]
    assert item0["actions"].shape == (20, 8)
    assert item0["observation/exterior_image_1_left"].shape == (224, 224, 3)

    # 4. Verify Stage II (VCR): retains all 8 raw episodes including rollout_fail with PAS-VF decay labels
    ds_vcr = TrajPi0Dataset(data_dirs=[data_root], stage="vcr", action_horizon=20, require_pas_vf_labels=True)
    sum_vcr = ds_vcr.summary()
    assert sum_vcr["total_episodes"] == 8
    assert "rollout_fail" in sum_vcr["by_category"]
    assert sum_vcr["value_label_stats"]["frac_zero"] > 0.0
    assert sum_vcr["value_label_stats"]["frac_one"] > 0.0
    assert sum_vcr["total_samples"] > sum_rai["total_samples"]

    # 5. Rejects eval split [5000, 6000]
    eval_out = evaluate_policy(
        task="StackCube-v1",
        policy=create_policy(backend="scripted", scripted_behavior="always_succeed"),
        split="eval",
        num_episodes=1,
        seed_start=5000,
        sim_backend="mock",
        output_root=tmp_path / "eval_leak_check",
        save_video=False,
    )
    with pytest.raises(ValueError):
        TrajPi0Dataset(data_dirs=[eval_out["output_dir"]], stage="rai")

    # 6. Test `pi0-inspect` and `pi0-stats` CLI commands
    cfg_file = tmp_path / "two_stage_test.yaml"
    cfg_file.write_text(
        json.dumps(
            {
                "model": {"action_dim": 32, "action_horizon": 20, "use_delta_joint_actions": True, "finetune_mode": "lora"},
                "data": {"repo_id": "traj_test", "assets_base_dir": str(tmp_path / "assets")},
                "stage1_rai": {"rai_lambda": 1.5},
                "stage2_vcr": {"require_pas_vf_labels": True},
            }
        ),
        encoding="utf-8",
    )
    assert cli_main(["pi0-inspect", "--data-dirs", str(data_root), "--config", str(cfg_file)]) == 0
    assert cli_main(["pi0-stats", "--data-dirs", str(data_root), "--config", str(cfg_file), "--mode", "lora"]) == 0
    stats_json = tmp_path / "assets" / "pi0_traj_vcr_lora" / "traj_test" / "norm_stats.json"
    assert stats_json.is_file()
    doc = json.loads(stats_json.read_text(encoding="utf-8"))
    assert len(doc["norm_stats"]["state"]["mean"]) == 32
    assert len(doc["norm_stats"]["actions"]["mean"]) == 32


def test_real_110_vjepa2_bundle_and_openpi_git_patch(tmp_path: Path):
    repo_root = Path(__file__).resolve().parents[1]
    patch_file = repo_root / "patches" / "openpi_repo_vla.patch"
    assert patch_file.is_file()

    # Check patch applicability against sibling FR_Bench/policy/pi0 if present
    sibling_openpi = repo_root.parent / "FR_Bench" / "policy" / "pi0"
    if (sibling_openpi / "src" / "openpi").is_dir():
        proc = subprocess.run(
            ["git", "apply", "--check", "--directory=policy/pi0", str(patch_file)],
            cwd=str(repo_root.parent / "FR_Bench"),
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"openpi_repo_vla.patch failed git apply --check: {proc.stderr}"

    # Validate against real 110-episode V-JEPA2 bundle if present in workspace
    real_bundle_data = repo_root.parent / "stackcube_pasvf_vjepa2_bundle" / "data"
    if real_bundle_data.is_dir():
        ds_rai = TrajPi0Dataset(data_dirs=[real_bundle_data], stage="rai", action_horizon=50)
        ds_vcr = TrajPi0Dataset(
            data_dirs=[real_bundle_data], stage="vcr", action_horizon=50, require_pas_vf_labels=True
        )
        s_rai = ds_rai.summary()
        s_vcr = ds_vcr.summary()
        # 70 clean + 10 perturbed (TSER) + 21 rollout_recovery (TSER) = 101 in RAI; 110 in VCR
        assert s_rai["total_episodes"] == 101
        assert s_vcr["total_episodes"] == 110
        sample = ds_vcr[0]
        assert sample["actions"].shape == (50, 8)
        assert sample["observation/exterior_image_1_left"].shape == (224, 224, 3)

        stats = ds_vcr.compute_and_save_norm_stats(tmp_path / "real_stats", action_dim=32, use_delta_joint_actions=True)
        assert Path(stats["norm_stats_path"]).is_file()
