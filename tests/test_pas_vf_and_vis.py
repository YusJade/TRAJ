"""Tests for RePO-VLA PAS-VF Value Estimation Architecture: gradients, training, C_ref, relabeling, and vis."""

from pathlib import Path
import numpy as np
import pytest

from traj.cli import main as cli_main
from traj.collectors.eval_runner import evaluate_policy
from traj.collectors.expert_collector import collect_expert_trajectories
from traj.collectors.rollout_collector import collect_policy_rollouts
from traj.dataset.hdf5_io import load_episode_hdf5
from traj.policy.base import create_policy
from traj.value.adapters import PASVFAdapterModel
from traj.value.encoders import sample_prefix_indices
from traj.value.inference import PASVFInferenceEngine
from traj.value.trainer import train_pas_vf


def test_prefix_sampling_and_analytical_gradients():
    # Prefix left-padding when t+1 < K and uniform span when t+1 >= K
    idx_short = sample_prefix_indices(prefix_end_inclusive=3, num_frames=8)
    assert idx_short.tolist() == [0, 0, 0, 0, 0, 1, 2, 3]

    idx_long = sample_prefix_indices(prefix_end_inclusive=31, num_frames=16)
    assert idx_long.shape == (16,)
    assert idx_long[0] == 0 and idx_long[-1] == 31
    assert np.all(np.diff(idx_long) >= 0)

    # Finite-difference check on analytical backprop through L2-norm + Cosine Similarity MSE
    rng = np.random.default_rng(123)
    model = PASVFAdapterModel(visual_dim=12, text_dim=10, latent_dim=8, hidden_dim=16, seed=7)
    xv = rng.standard_normal((5, 12)).astype(np.float32)
    xt = rng.standard_normal((5, 10)).astype(np.float32)
    y = np.linspace(0.2, 1.0, 5, dtype=np.float32)
    w = np.array([0.1, 0.2, 0.3, 0.2, 0.2], dtype=np.float32)

    _, grads, _ = model.alignment_loss_and_grads_numpy(xv, xt, y, w)
    eps = 1e-3
    for pname in ("v_W1", "v_b1", "v_W2", "v_b2", "t_W1", "t_b1", "t_W2", "t_b2"):
        p = model.params[pname]
        flat_idx = min(3, p.size - 1)
        multi_idx = np.unravel_index(flat_idx, p.shape)
        orig = float(p[multi_idx])

        p[multi_idx] = orig + eps
        loss_pos, _, _ = model.alignment_loss_and_grads_numpy(xv, xt, y, w)
        p[multi_idx] = orig - eps
        loss_neg, _, _ = model.alignment_loss_and_grads_numpy(xv, xt, y, w)
        p[multi_idx] = orig

        num_grad = (loss_pos - loss_neg) / (2.0 * eps)
        ana_grad = float(grads[pname][multi_idx])
        assert abs(num_grad - ana_grad) < 2e-3, f"Gradient mismatch on {pname}: {num_grad} vs {ana_grad}"


def test_multitask_pas_vf_training_relabeling_and_visualization(tmp_path: Path):
    data_root = tmp_path / "data"

    # 1. Collect clean training trajectories for BOTH StackCube-v1 and PlugCharger-v1
    for task_id in ("StackCube-v1", "PlugCharger-v1"):
        collect_expert_trajectories(
            task=task_id,
            split="train",
            mode="clean",
            num_episodes=5,
            output_root=data_root,
            seed_start=3000,
            seed_end=3020,
            sim_backend="mock",
            save_video=False,
        )

    # 2. Collect mixed rollout trajectories (success, failure-recovery, pure failure)
    mixed_policy = create_policy(backend="scripted", scripted_behavior="mixed")
    rol = collect_policy_rollouts(
        task="StackCube-v1",
        policy=mixed_policy,
        split="train",
        num_episodes=3,
        output_root=data_root,
        enable_recovery=True,
        timeout_threshold=45,
        planning_hold_frames=4,
        seed_start=3000,
        seed_end=3010,
        sim_backend="mock",
        save_video=False,
        run_tag="pas_test",
    )

    # 3. Verify eval split [5000, 6000] is strictly rejected by PAS-VF trainer (no eval leakage)
    eval_res = evaluate_policy(
        task="StackCube-v1",
        policy=create_policy(backend="scripted", scripted_behavior="always_succeed"),
        split="eval",
        num_episodes=1,
        seed_start=5000,
        sim_backend="mock",
        output_root=tmp_path / "eval_out",
        save_video=False,
    )
    with pytest.raises(ValueError):
        train_pas_vf(
            train_dirs=[eval_res["output_dir"]],
            checkpoint_dir=tmp_path / "bad_ckpt",
            backbone_override="lightweight",
        )

    # 4. Train multi-task PAS-VF on clean training successes
    ckpt_dir = tmp_path / "pas_vf_ckpt"
    train_res = train_pas_vf(
        train_dirs=[
            data_root / "expert" / "StackCube-v1" / "clean" / "train",
            data_root / "expert" / "PlugCharger-v1" / "clean" / "train",
        ],
        checkpoint_dir=ckpt_dir,
        backbone_override="lightweight",
        epochs_override=45,
        batch_size_override=64,
        lr_override=2e-3,
    )
    summary = train_res["summary"]
    assert summary["best_val_mse"] < 0.035
    assert summary["best_val_spearman"] > 0.85
    assert "StackCube-v1" in summary["reference_cluster_sizes"]
    assert "PlugCharger-v1" in summary["reference_cluster_sizes"]

    # 5. Run inference & write back learned pas_vf_progress + VCR value_label into rollout HDF5s
    engine = PASVFInferenceEngine(checkpoint_dir=ckpt_dir)
    report = engine.infer_directory(
        input_dirs=[rol["output_dir"]],
        write_back=True,
        output_report_path=ckpt_dir / "report.json",
    )
    assert report["total_episodes"] == 3

    by_cat = {r["category"]: r for r in report["episodes"]}
    # Successful & recovered episodes climb strongly and beat stalled pure failure by a wide margin
    assert by_cat["rollout_success"]["terminal_progress"] > 0.85
    assert by_cat["rollout_failure_recovery"]["terminal_progress"] > 0.70
    assert (
        by_cat["rollout_failure_recovery"]["terminal_progress"]
        > by_cat["rollout_failure_recovery"]["initial_progress"] + 0.45
    )
    assert (
        by_cat["rollout_failure_recovery"]["terminal_progress"]
        > by_cat["rollout_fail"]["terminal_progress"] + 0.20
    )

    # Check HDF5 write-back on pure failure episode
    fail_hdf5 = Path(by_cat["rollout_fail"]["hdf5_path"])
    reloaded_fail = load_episode_hdf5(fail_hdf5)
    assert reloaded_fail["attrs"]["pas_vf_labeled"] is True
    assert "pas_vf_progress" in reloaded_fail
    expected_v0 = float(reloaded_fail["pas_vf_progress"][-1])
    assert abs(float(reloaded_fail["value_label"][0]) - expected_v0) < 1e-5

    # 6. End-to-end CLI visualization (`Rollout Video + Value Curve` + Fig. 4 static plot + comparison)
    vis_dir = tmp_path / "vis_out"
    rc = cli_main(
        [
            "vis-value",
            "--checkpoint-dir",
            str(ckpt_dir),
            "--input-paths",
            str(rol["output_dir"]),
            "--output-dir",
            str(vis_dir),
            "--fps",
            "15",
        ]
    )
    assert rc == 0
    fig4_files = list(vis_dir.glob("*_fig4.png"))
    vid_files = list(vis_dir.glob("*_rollout_value.mp4")) + list(vis_dir.glob("*_rollout_value.gif"))
    assert len(fig4_files) == 3
    assert len(vid_files) == 3
    assert (vis_dir / "comparison_value_landscape.png").is_file()
