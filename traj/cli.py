"""Unified command-line interface for TRAJ."""

from __future__ import annotations

import argparse
import json
import sys
from typing import List, Optional

from .collectors.eval_runner import evaluate_policy
from .collectors.expert_collector import collect_expert_trajectories
from .collectors.rollout_collector import collect_policy_rollouts
from .dataset.lerobot_exporter import export_to_openpi_lerobot
from .dataset.slicer import slice_recovery_directory
from .injectors.base import ALL_ERROR_TYPES
from .policy.base import create_policy


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="traj",
        description="TRAJ: Pi0 single-arm failure-recovery trajectory collection & evaluation toolkit on ManiSkill3.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # 1. collect-expert
    p_exp = sub.add_parser("collect-expert", help="Collect clean or E1-E4 perturbed expert demonstrations.")
    p_exp.add_argument("--task", required=True, help="ManiSkill task: StackCube-v1 or PlugCharger-v1")
    p_exp.add_argument("--split", default="train", choices=["train", "eval"], help="Seed partition (train [3000,4000], eval [5000,6000])")
    p_exp.add_argument("--mode", default="clean", choices=["clean", "perturbed"], help="Expert mode: clean or perturbed (E1-E4)")
    p_exp.add_argument(
        "--error-types",
        default="all",
        help=f"Comma-separated E1-E4 specs (default 'all': {','.join(ALL_ERROR_TYPES)})",
    )
    p_exp.add_argument("--episodes", type=int, default=20, help="Number of verified episodes to collect")
    p_exp.add_argument("--seed-start", type=int, default=None, help="Start seed inside allowed split bounds")
    p_exp.add_argument("--seed-end", type=int, default=None, help="End seed inside allowed split bounds")
    p_exp.add_argument("--sim-backend", default="auto", choices=["auto", "maniskill", "mock"])
    p_exp.add_argument("--output-root", default="./data")
    p_exp.add_argument("--no-video", action="store_true", help="Disable MP4 video writing")
    p_exp.add_argument("--keep-all-attempts", action="store_true", help="Debug flag: keep non-failed or failed-recovery attempts")

    # 2. collect-rollout
    p_rol = sub.add_parser("collect-rollout", help="Collect autonomous Pi0 rollouts (success / pure fail / failure-recovery).")
    p_rol.add_argument("--task", required=True, help="ManiSkill task: StackCube-v1 or PlugCharger-v1")
    p_rol.add_argument("--split", default="train", choices=["train", "eval"])
    p_rol.add_argument("--episodes", type=int, default=20)
    p_rol.add_argument("--policy-backend", default="websocket", choices=["websocket", "local", "scripted"])
    p_rol.add_argument("--ws-host", default="127.0.0.1")
    p_rol.add_argument("--ws-port", type=int, default=8000)
    p_rol.add_argument("--checkpoint-dir", default=None)
    p_rol.add_argument("--train-config-name", default=None)
    p_rol.add_argument("--scripted-behavior", default="mixed", choices=["mixed", "always_succeed", "stall", "unrecoverable_fail"])
    p_rol.add_argument("--value-token", type=float, default=1.0)
    p_rol.add_argument("--no-recovery", action="store_true", help="Disable planner takeover (collect pure rollout success/fail only)")
    p_rol.add_argument("--timeout-threshold", type=int, default=None, help="Explicit step timeout T_max override")
    p_rol.add_argument("--threshold-stat", default="p95", choices=["p50", "p90", "p95", "max"])
    p_rol.add_argument("--seed-start", type=int, default=None)
    p_rol.add_argument("--seed-end", type=int, default=None)
    p_rol.add_argument("--sim-backend", default="auto", choices=["auto", "maniskill", "mock"])
    p_rol.add_argument("--output-root", default="./data")
    p_rol.add_argument("--no-video", action="store_true")
    p_rol.add_argument("--run-tag", default=None)

    # 3. eval
    p_ev = sub.add_parser("eval", help="Evaluate Pi0 policy on held-out eval seeds [5000, 6000].")
    p_ev.add_argument("--task", required=True, help="ManiSkill task: StackCube-v1 or PlugCharger-v1")
    p_ev.add_argument("--split", default="eval", choices=["eval"])
    p_ev.add_argument("--episodes", type=int, default=50)
    p_ev.add_argument("--inject-perturbation", action="store_true", help="Enable online adversarial perturbation evaluation")
    p_ev.add_argument("--perturbation-mode", default="open_gripper", choices=["open_gripper", "position_jolt"])
    p_ev.add_argument("--open-gripper-duration", type=int, default=20)
    p_ev.add_argument("--open-gripper-start-step", type=int, default=12)
    p_ev.add_argument("--policy-backend", default="websocket", choices=["websocket", "local", "scripted"])
    p_ev.add_argument("--ws-host", default="127.0.0.1")
    p_ev.add_argument("--ws-port", type=int, default=8000)
    p_ev.add_argument("--checkpoint-dir", default=None)
    p_ev.add_argument("--train-config-name", default=None)
    p_ev.add_argument("--scripted-behavior", default="always_succeed")
    p_ev.add_argument("--value-token", type=float, default=1.0)
    p_ev.add_argument("--seed-start", type=int, default=None)
    p_ev.add_argument("--seed-end", type=int, default=None)
    p_ev.add_argument("--sim-backend", default="auto", choices=["auto", "maniskill", "mock"])
    p_ev.add_argument("--output-root", default="./eval_result")
    p_ev.add_argument("--no-video", action="store_true")
    p_ev.add_argument("--run-tag", default=None)

    # 4. slice
    p_sl = sub.add_parser("slice", help="Slice failure-recovery trajectories into failure_prefix and TSER recovery_suffix_reset.")
    p_sl.add_argument("--input-dir", required=True, help="Directory containing failure-recovery HDF5 episodes")
    p_sl.add_argument("--output-dir", required=True, help="Destination root for sliced episodes")
    p_sl.add_argument("--no-prefix", action="store_true", help="Skip writing failure_prefix episodes")
    p_sl.add_argument("--no-suffix", action="store_true", help="Skip writing recovery_suffix_reset episodes")

    # 5. export-lerobot
    p_lr = sub.add_parser("export-lerobot", help="Export TRAJ HDF5 episodes into OpenPi single-arm LeRobot v2 format.")
    p_lr.add_argument("--input-dirs", nargs="+", required=True, help="One or more episode directories")
    p_lr.add_argument("--output-dir", required=True, help="Destination LeRobot dataset directory")
    p_lr.add_argument("--repo-id", default="local/traj_pi0_single_arm")
    p_lr.add_argument("--fps", type=int, default=20)

    return parser


def main(argv: Optional[List[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.command == "collect-expert":
        res = collect_expert_trajectories(
            task=args.task,
            split=args.split,
            mode=args.mode,
            num_episodes=args.episodes,
            output_root=args.output_root,
            error_types=args.error_types,
            seed_start=args.seed_start,
            seed_end=args.seed_end,
            sim_backend=args.sim_backend,
            save_video=not args.no_video,
            keep_all_attempts=args.keep_all_attempts,
        )
        print(json.dumps({"output_dir": res["output_dir"], "total_episodes": res["stats"]["total_episodes"]}, indent=2))
        return 0

    if args.command == "collect-rollout":
        policy = create_policy(
            backend=args.policy_backend,
            ws_host=args.ws_host,
            ws_port=args.ws_port,
            checkpoint_dir=args.checkpoint_dir,
            train_config_name=args.train_config_name,
            scripted_behavior=args.scripted_behavior,
            value_token=args.value_token,
        )
        res = collect_policy_rollouts(
            task=args.task,
            policy=policy,
            split=args.split,
            num_episodes=args.episodes,
            output_root=args.output_root,
            enable_recovery=not args.no_recovery,
            timeout_threshold=args.timeout_threshold,
            threshold_stat=args.threshold_stat,
            seed_start=args.seed_start,
            seed_end=args.seed_end,
            sim_backend=args.sim_backend,
            save_video=not args.no_video,
            run_tag=args.run_tag,
        )
        print(json.dumps({"output_dir": res["output_dir"], "counts": res["stats"]["counts"]}, indent=2))
        return 0

    if args.command == "eval":
        policy = create_policy(
            backend=args.policy_backend,
            ws_host=args.ws_host,
            ws_port=args.ws_port,
            checkpoint_dir=args.checkpoint_dir,
            train_config_name=args.train_config_name,
            scripted_behavior=args.scripted_behavior,
            value_token=args.value_token,
        )
        res = evaluate_policy(
            task=args.task,
            policy=policy,
            split=args.split,
            num_episodes=args.episodes,
            output_root=args.output_root,
            inject_perturbation=args.inject_perturbation,
            perturbation_mode=args.perturbation_mode,
            open_gripper_duration=args.open_gripper_duration,
            open_gripper_start_step=args.open_gripper_start_step,
            seed_start=args.seed_start,
            seed_end=args.seed_end,
            sim_backend=args.sim_backend,
            save_video=not args.no_video,
            run_tag=args.run_tag,
        )
        print(json.dumps(res["summary"], indent=2))
        return 0

    if args.command == "slice":
        summary = slice_recovery_directory(
            input_dir=args.input_dir,
            output_dir=args.output_dir,
            export_prefix=not args.no_prefix,
            export_suffix=not args.no_suffix,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "export-lerobot":
        summary = export_to_openpi_lerobot(
            input_dirs=args.input_dirs,
            output_dir=args.output_dir,
            repo_id=args.repo_id,
            fps=args.fps,
        )
        print(json.dumps(summary, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
