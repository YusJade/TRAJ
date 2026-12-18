"""Tests for failure-prefix / TSER recovery-suffix slicing, LeRobot export, and unified CLI."""

from pathlib import Path
import json
import numpy as np

from traj.cli import main as cli_main
from traj.dataset.hdf5_io import load_episode_hdf5
from traj.dataset.lerobot_exporter import export_to_openpi_lerobot
from traj.dataset.slicer import slice_recovery_directory


def test_slicer_and_lerobot_export_via_cli(tmp_path: Path):
    data_root = tmp_path / "data"

    # 1. Collect clean expert via CLI
    rc1 = cli_main(
        [
            "collect-expert",
            "--task",
            "StackCube-v1",
            "--split",
            "train",
            "--mode",
            "clean",
            "--episodes",
            "2",
            "--seed-start",
            "3000",
            "--sim-backend",
            "mock",
            "--output-root",
            str(data_root),
            "--no-video",
        ]
    )
    assert rc1 == 0

    # 2. Collect stalling rollout with timeout planner recovery via CLI
    rc2 = cli_main(
        [
            "collect-rollout",
            "--task",
            "StackCube-v1",
            "--split",
            "train",
            "--episodes",
            "2",
            "--policy-backend",
            "scripted",
            "--scripted-behavior",
            "stall",
            "--timeout-threshold",
            "32",
            "--seed-start",
            "3010",
            "--sim-backend",
            "mock",
            "--output-root",
            str(data_root),
            "--no-video",
            "--run-tag",
            "cli_run",
        ]
    )
    assert rc2 == 0

    rec_dir = data_root / "rollout" / "StackCube-v1" / "scripted_stall" / "train" / "cli_run" / "recovery"
    sliced_dir = tmp_path / "sliced"
    slice_summary = slice_recovery_directory(rec_dir, sliced_dir)
    assert slice_summary["sliced_episodes"] == 2

    parent_ep = load_episode_hdf5(rec_dir / "data" / "episode0.hdf5")
    pref_ep = load_episode_hdf5(sliced_dir / "failure_prefix" / "data" / "episode0.hdf5")
    suff_ep = load_episode_hdf5(sliced_dir / "recovery_suffix_reset" / "data" / "episode0.hdf5")

    split_idx = parent_ep["attrs"]["recovery_start_frame"]
    assert pref_ep["qpos"].shape[0] == split_idx
    assert suff_ep["qpos"].shape[0] == parent_ep["qpos"].shape[0] - split_idx
    assert np.allclose(pref_ep["qpos"], parent_ep["qpos"][:split_idx])
    assert np.allclose(suff_ep["qpos"], parent_ep["qpos"][split_idx:])
    assert np.allclose(pref_ep["value_label"], 0.0)
    assert np.allclose(suff_ep["value_label"], 1.0)
    assert suff_ep["attrs"]["tser_episode_reset"] is True
    assert suff_ep["attrs"]["contains_recovery"] is False

    # 3. Export mixed RAI dataset (clean expert + TSER recovery suffix) to OpenPi LeRobot v2
    lerobot_dir = tmp_path / "lerobot_rai"
    clean_dir = data_root / "expert" / "StackCube-v1" / "clean" / "train"
    export_res = export_to_openpi_lerobot(
        input_dirs=[clean_dir, sliced_dir / "recovery_suffix_reset"],
        output_dir=lerobot_dir,
        repo_id="local/pi0_stack_cube_rai",
    )
    assert export_res["total_episodes"] == 4
    info_doc = json.loads((lerobot_dir / "meta" / "info.json").read_text(encoding="utf-8"))
    assert info_doc["robot_type"] == "panda_wristcam"
    assert info_doc["features"]["actions"]["shape"] == [8]
    assert info_doc["features"]["observation/joint_position"]["shape"] == [7]
    assert info_doc["features"]["observation/gripper_position"]["shape"] == [1]

    norm_doc = json.loads((lerobot_dir / "norm_stats.json").read_text(encoding="utf-8"))
    assert len(norm_doc["norm_stats"]["state"]["mean"]) == 8
    assert len(norm_doc["norm_stats"]["actions"]["mean"]) == 8
