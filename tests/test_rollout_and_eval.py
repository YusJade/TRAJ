"""Tests for Pi0 autonomous rollouts (success / pure fail / failure-recovery), WebSocket, and eval [5000, 6000]."""

from pathlib import Path
import threading
import numpy as np
import pytest

from traj.collectors.eval_runner import evaluate_policy
from traj.collectors.rollout_collector import collect_policy_rollouts
from traj.dataset.hdf5_io import load_episode_hdf5
from traj.policy.base import create_policy
from traj.policy.pi0_websocket import Pi0WebsocketPolicy, pack_msgpack_numpy, unpack_msgpack_numpy


@pytest.mark.parametrize("task_id", ["StackCube-v1", "PlugCharger-v1"])
def test_rollout_three_categories_and_split_point(tmp_path: Path, task_id: str):
    # `mixed` cycles seed % 3 -> 3000: always_succeed, 3001: stall (recovered), 3002: unrecoverable_fail (pure fail)
    policy = create_policy(backend="scripted", scripted_behavior="mixed")
    res = collect_policy_rollouts(
        task=task_id,
        policy=policy,
        split="train",
        num_episodes=3,
        output_root=tmp_path,
        enable_recovery=True,
        timeout_threshold=40,
        planning_hold_frames=4,
        seed_start=3000,
        seed_end=3010,
        sim_backend="mock",
        save_video=False,
        run_tag="unit_test",
    )
    counts = res["stats"]["counts"]
    assert counts["rollout_success"] == 1
    assert counts["rollout_failure_recovery"] == 1
    assert counts["rollout_fail"] == 1

    by_cat = {o.category: o for o in res["outcomes"]}

    # 1. Autonomous success
    s_ep = load_episode_hdf5(by_cat["rollout_success"].hdf5_path)
    assert s_ep["attrs"]["success"] is True
    assert s_ep["attrs"]["contains_recovery"] is False
    assert np.allclose(s_ep["value_label"], 1.0)

    # 2. Failure-recovery with split point
    r_out = by_cat["rollout_failure_recovery"]
    r_ep = load_episode_hdf5(r_out.hdf5_path)
    split_pt = r_ep["attrs"]["recovery_start_frame"]
    assert r_ep["attrs"]["contains_recovery"] is True
    assert r_ep["attrs"]["recovery_success"] is True
    assert split_pt == 44  # 40 rollout steps + 4 planning hold frames
    assert r_ep["attrs"]["rollout_frame_count"] == split_pt
    assert r_ep["attrs"]["recovery_frame_count"] == r_out.total_frames - split_pt
    assert np.allclose(r_ep["value_label"][:split_pt], 0.0)
    assert np.allclose(r_ep["value_label"][split_pt:], 1.0)

    # 3. Pure failure: failed recovery segment must be dropped cleanly!
    f_out = by_cat["rollout_fail"]
    f_ep = load_episode_hdf5(f_out.hdf5_path)
    assert f_ep["attrs"]["success"] is False
    assert f_ep["attrs"]["contains_recovery"] is False
    assert f_out.total_frames == 44  # Frozen pre-recovery length, zero recovery pollution!
    # Reliability decay strictly decreases towards 0
    assert f_ep["value_label"][0] > f_ep["value_label"][-1] >= 0.0


def test_rollout_no_recovery_pure_failure(tmp_path: Path):
    policy = create_policy(backend="scripted", scripted_behavior="stall")
    res = collect_policy_rollouts(
        task="StackCube-v1",
        policy=policy,
        split="train",
        num_episodes=1,
        output_root=tmp_path,
        enable_recovery=False,
        seed_start=3005,
        seed_end=3010,
        sim_backend="mock",
        save_video=False,
    )
    assert res["stats"]["counts"]["rollout_fail"] == 1
    out = res["outcomes"][0]
    assert out.category == "rollout_fail"
    assert out.contains_recovery is False


def test_pi0_websocket_client_roundtrip():
    websockets = pytest.importorskip("websockets")
    pytest.importorskip("msgpack")
    from websockets.sync.server import serve

    received_payloads = []

    def handler(ws):
        ws.send(pack_msgpack_numpy({"server": "mock_openpi", "action_dim": 8}))
        for msg in ws:
            obs = unpack_msgpack_numpy(msg)
            received_payloads.append(obs)
            actions = np.tile(np.linspace(0.01, 0.08, 8, dtype=np.float32), (10, 1))
            ws.send(pack_msgpack_numpy({"actions": actions}))

    server = serve(handler, "127.0.0.1", 0)
    port = server.socket.getsockname()[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        client_policy = Pi0WebsocketPolicy(
            host="127.0.0.1",
            port=port,
            action_horizon_exec=8,
            value_token=1.0,
            lazy_connect=False,
        )
        client_policy.set_instruction("Pick up the red cube and stack it stably onto the green cube.")
        fake_obs = {
            "qpos": np.zeros(8, dtype=np.float32),
            "exterior_rgb": np.zeros((224, 224, 3), dtype=np.uint8),
            "wrist_rgb": np.zeros((224, 224, 3), dtype=np.uint8),
        }
        chunk = client_policy.infer_action_chunk(fake_obs)
        assert chunk.shape == (10, 8)
        assert len(received_payloads) == 1
        sent = received_payloads[0]
        assert sent["observation/joint_position"].shape == (7,)
        assert sent["observation/gripper_position"].shape == (1,)
        assert sent["observation/exterior_image_1_left"].shape == (224, 224, 3)
        assert sent["observation/wrist_image_left"].shape == (224, 224, 3)
        assert sent["value_token"] == 1.0
    finally:
        server.shutdown()


def test_eval_runner_nominal_and_adversarial_on_5000_6000(tmp_path: Path):
    policy = create_policy(backend="scripted", scripted_behavior="always_succeed")

    # Rejects non-eval split
    with pytest.raises(ValueError):
        evaluate_policy(task="StackCube-v1", policy=policy, split="train", output_root=tmp_path)

    nom = evaluate_policy(
        task="StackCube-v1",
        policy=policy,
        split="eval",
        num_episodes=2,
        seed_start=5000,
        seed_end=5010,
        sim_backend="mock",
        output_root=tmp_path,
        save_video=False,
    )
    assert nom["summary"]["success_rate"] == 1.0
    assert all(5000 <= ep["seed"] <= 6000 for ep in nom["summary"]["episodes"])

    adv = evaluate_policy(
        task="PlugCharger-v1",
        policy=policy,
        split="eval",
        num_episodes=2,
        inject_perturbation=True,
        perturbation_mode="open_gripper",
        open_gripper_duration=12,
        open_gripper_start_step=8,
        seed_start=5000,
        seed_end=5010,
        sim_backend="mock",
        output_root=tmp_path,
        save_video=False,
    )
    assert adv["summary"]["num_adverse_verified"] >= 1
    assert adv["summary"]["conditional_recovery_rate"] == 1.0
