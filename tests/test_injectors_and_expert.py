"""Tests for clean expert demos and E1-E4 perturbed expert demos on StackCube & PlugCharger."""

from pathlib import Path
import json
import numpy as np
import pytest

from traj.collectors.expert_collector import collect_expert_trajectories
from traj.dataset.hdf5_io import load_episode_hdf5
from traj.injectors.base import ALL_ERROR_TYPES


@pytest.mark.parametrize("task_id", ["StackCube-v1", "PlugCharger-v1"])
def test_clean_expert_collection(tmp_path: Path, task_id: str):
    res = collect_expert_trajectories(
        task=task_id,
        split="train",
        mode="clean",
        num_episodes=3,
        output_root=tmp_path,
        seed_start=3000,
        seed_end=3020,
        sim_backend="mock",
        save_video=False,
    )
    outcomes = res["outcomes"]
    assert len(outcomes) == 3

    thresh_file = Path(res["output_dir"]) / "task_thresholds.json"
    assert thresh_file.is_file()
    thresh = json.loads(thresh_file.read_text(encoding="utf-8"))
    assert thresh["p95"] >= thresh["p50"] > 0

    ep = load_episode_hdf5(outcomes[0].hdf5_path)
    attrs = ep["attrs"]
    assert attrs["task_id"] == task_id
    assert attrs["split"] == "train"
    assert 3000 <= attrs["seed"] <= 4000
    assert attrs["category"] == "expert_clean"
    assert attrs["success"] is True
    assert attrs["contains_perturbation"] is False
    assert attrs["contains_recovery"] is False
    assert ep["qpos"].shape[1] == 8
    assert ep["action"].shape[1] == 8
    assert ep["joint_position"].shape[1] == 7
    assert ep["gripper_position"].shape[1] == 1
    assert ep["exterior_rgb"].shape[1:] == (224, 224, 3)
    assert ep["wrist_rgb"].shape[1:] == (224, 224, 3)
    assert np.allclose(ep["value_label"], 1.0)


@pytest.mark.parametrize("task_id", ["StackCube-v1", "PlugCharger-v1"])
@pytest.mark.parametrize("error_type", list(ALL_ERROR_TYPES))
def test_perturbed_expert_each_e1_to_e4(tmp_path: Path, task_id: str, error_type: str):
    res = collect_expert_trajectories(
        task=task_id,
        split="train",
        mode="perturbed",
        error_types=f"{error_type}:1.0",
        num_episodes=2,
        output_root=tmp_path,
        seed_start=3000,
        seed_end=3030,
        sim_backend="mock",
        save_video=False,
    )
    outcomes = res["outcomes"]
    assert len(outcomes) == 2

    for out in outcomes:
        assert out.success is True
        assert out.contains_perturbation is True
        assert out.perturbation_type == error_type
        assert out.contains_recovery is True
        assert out.recovery_success is True
        assert 0 <= out.error_onset_frame <= out.error_detected_frame < out.recovery_start_frame < out.total_frames

        ep = load_episode_hdf5(out.hdf5_path)
        # Error segment [onset, recovery_start) gets value_label 0.0; recovery suffix gets 1.0
        vals = ep["value_label"]
        assert np.allclose(vals[out.error_onset_frame : out.recovery_start_frame], 0.0)
        assert np.allclose(vals[out.recovery_start_frame :], 1.0)
