"""Unified command-line interface for TRAJ."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import List, Optional, Tuple

from .collectors.eval_runner import evaluate_policy
from .collectors.expert_collector import collect_expert_trajectories
from .collectors.rollout_collector import collect_policy_rollouts
from .dataset.hdf5_io import load_episode_hdf5
from .dataset.lerobot_exporter import export_to_openpi_lerobot
from .dataset.slicer import discover_hdf5_files, slice_recovery_directory
from .injectors.base import ALL_ERROR_TYPES
from .pi0_training.runner import (
    inspect_two_stage_datasets,
    prepare_two_stage_norm_stats,
    run_openpi_stage_training,
    serve_trained_pi0_policy,
)
from .policy.base import create_policy
from .value.inference import PASVFInferenceEngine
from .value.trainer import load_pas_vf_config, train_pas_vf
from .value.visualizer import (
    render_fig4_episode_plot,
    render_multi_episode_comparison,
    render_rollout_value_video,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="traj",
        description="TRAJ: Pi0 single-arm failure-recovery trajectory & PAS-VF value estimation toolkit on ManiSkill3.",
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
    p_rol.add_argument("--policy-backend", default="websocket", choices=["websocket", "local", "smolvla", "scripted"])
    p_rol.add_argument("--action-horizon-exec", type=int, default=None, help="Override action chunk execution steps (default 8)")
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
    p_ev.add_argument("--policy-backend", default="websocket", choices=["websocket", "local", "smolvla", "scripted"])
    p_ev.add_argument("--action-horizon-exec", type=int, default=None, help="Override action chunk execution steps (default 8)")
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
    p_ev.add_argument("--no-trajectories", action="store_true", help="Do not save per-episode eval HDF5 trajectories (keep summary only)")
    p_ev.add_argument("--allow-train-seeds", action="store_true", help="Diagnostic only: allow train seeds [3000,4000) in eval (Stage 0 overfit smoke)")
    p_ev.add_argument("--run-tag", default=None)

    # 4. slice
    p_sl = sub.add_parser("slice", help="Slice failure-recovery trajectories into failure_prefix and TSER recovery_suffix_reset.")
    p_sl.add_argument("--input-dir", required=True, help="Directory containing failure-recovery HDF5 episodes")
    p_sl.add_argument("--output-dir", required=True, help="Destination root for sliced episodes")
    p_sl.add_argument("--no-prefix", action="store_true", help="Skip writing failure_prefix episodes")
    p_sl.add_argument("--no-suffix", action="store_true", help="Skip writing recovery_suffix_reset episodes")

    # 5. export-lerobot
    p_lr = sub.add_parser("export-lerobot", help="Export TRAJ HDF5 episodes into OpenPi or SmolVLA LeRobot v2 format.")
    p_lr.add_argument("--input-dirs", nargs="+", required=True, help="One or more episode directories")
    p_lr.add_argument("--output-dir", required=True, help="Destination LeRobot dataset directory")
    p_lr.add_argument("--repo-id", default="local/traj_pi0_single_arm")
    p_lr.add_argument("--fps", type=int, default=20)
    p_lr.add_argument("--schema", default="openpi", choices=["openpi", "smolvla"], help="Column schema: openpi or smolvla")
    p_lr.add_argument("--stage", default=None, choices=["clean", "rai", "vcr"], help="Optional RePO-VLA stage filtering/slicing")
    p_lr.add_argument("--include-value-state", action="store_true", help="Append 9th value scalar dim to observation.state")
    p_lr.add_argument("--fixed-value-token", type=float, default=1.0, help="Fixed value scalar for clean/rai (default 1.0)")
    p_lr.add_argument("--require-pas-vf-labels", action="store_true", help="Require PAS-VF labels on rollout_fail in vcr stage")
    p_lr.add_argument("--enforce-train-split", action="store_true", help="Reject any non-train episode during export")

    # 6. train-value (RePO-VLA PAS-VF training)
    p_tv = sub.add_parser("train-value", help="Train RePO-VLA PAS-VF Vision & Text Adapters on successful train episodes.")
    p_tv.add_argument("--train-dirs", nargs="+", required=True, help="Directories containing train [3000,4000] successful episodes")
    p_tv.add_argument("--checkpoint-dir", default="./checkpoints/pas_vf", help="Output directory for PAS-VF weights & C_ref")
    p_tv.add_argument("--config", default=None, help="Optional path to pas_vf.yaml")
    p_tv.add_argument("--backbone", default=None, choices=["vjepa2_clip", "clip_only", "lightweight"])
    p_tv.add_argument("--training-backend", default=None, choices=["auto", "torch", "numpy"])
    p_tv.add_argument("--epochs", type=int, default=None)
    p_tv.add_argument("--batch-size", type=int, default=None)
    p_tv.add_argument("--lr", type=float, default=None)

    # 7. infer-value (PAS-VF trajectory scoring & VCR hindsight relabeling)
    p_iv = sub.add_parser("infer-value", help="Run PAS-VF value inference and optionally write back VCR value_label into HDF5.")
    p_iv.add_argument("--checkpoint-dir", required=True, help="Trained PAS-VF checkpoint directory")
    p_iv.add_argument("--input-dirs", nargs="+", required=True, help="Episode files or directories to score")
    p_iv.add_argument("--config", default=None, help="Optional path to pas_vf.yaml")
    p_iv.add_argument("--no-write-back", action="store_true", help="Do not modify input HDF5 files in-place")
    p_iv.add_argument("--decay-alpha", type=float, default=None, help="Reliability decay exponent alpha (default 3.0)")
    p_iv.add_argument("--report-path", default=None, help="Optional JSON summary output path")

    # 8. vis-value (Synchronized Rollout+Value MP4 & Paper Fig. 4 static plots)
    p_vv = sub.add_parser("vis-value", help="Visualize PAS-VF value estimation: Rollout+Value MP4 video & Fig. 4 curves.")
    p_vv.add_argument("--input-paths", nargs="+", required=True, help="One or more episode HDF5 files or directories")
    p_vv.add_argument("--output-dir", required=True, help="Directory to save rendered MP4 videos and PNG plots")
    p_vv.add_argument("--checkpoint-dir", default=None, help="Optional PAS-VF checkpoint (if omitted, reads cached pas_vf_progress in HDF5)")
    p_vv.add_argument("--config", default=None, help="Optional path to pas_vf.yaml")
    p_vv.add_argument("--max-episodes", type=int, default=10, help="Maximum number of episodes to render")
    p_vv.add_argument("--fps", type=int, default=20)
    p_vv.add_argument("--num-keyframes", type=int, default=8)
    p_vv.add_argument("--no-video", action="store_true", help="Only render static Fig. 4 PNG plots")
    p_vv.add_argument("--no-vcr-curve", action="store_true", help="Hide secondary VCR label curve")

    # 9. pi0-inspect (Inspect Stage I RAI & Stage II VCR dataset slices & value stats)
    p_pi = sub.add_parser("pi0-inspect", help="Inspect Stage I (RAI TSER) and Stage II (VCR) Pi0 training datasets.")
    p_pi.add_argument("--data-dirs", nargs="+", required=True, help="PAS-VF labeled TRAJ HDF5 directories")
    p_pi.add_argument("--config", default=None, help="Optional path to configs/pi0_two_stage.yaml")
    p_pi.add_argument("--rai-lambda", type=float, default=None, help="Optional Eq. (1) lambda override")

    # 10. pi0-stats (Compute OpenPi 32D (7, -1) delta norm_stats.json for RAI & VCR)
    p_ps = sub.add_parser("pi0-stats", help="Compute OpenPi 32D (7, -1) delta norm_stats.json for RAI & VCR.")
    p_ps.add_argument("--data-dirs", nargs="+", required=True, help="PAS-VF labeled TRAJ HDF5 directories")
    p_ps.add_argument("--config", default=None, help="Optional path to configs/pi0_two_stage.yaml")
    p_ps.add_argument("--mode", default=None, choices=["lora", "full"], help="Finetune mode preset")

    # 11. pi0-train (Run Stage I RAI or Stage II VCR OpenPi training)
    p_pt = sub.add_parser("pi0-train", help="Launch RePO-VLA Stage I (RAI) or Stage II (VCR) Pi0 fine-tuning.")
    p_pt.add_argument("--stage", required=True, choices=["rai", "vcr"], help="Training stage: rai (Stage I) or vcr (Stage II)")
    p_pt.add_argument("--mode", default=None, choices=["lora", "full"], help="LoRA (1x 24-48GB GPU) or Full FSDP")
    p_pt.add_argument("--data-dirs", nargs="+", default=None, help="TRAJ HDF5 data directories")
    p_pt.add_argument("--config", default=None, help="Optional path to configs/pi0_two_stage.yaml")
    p_pt.add_argument("--openpi-root", default=None, help="Path to cloned openpi repository")
    p_pt.add_argument("--init-params", default=None, help="Explicit checkpoint params path override")
    p_pt.add_argument("--rai-lambda", type=float, default=None, help="Stage I Eq. (1) recovery mixing weight lambda")
    p_pt.add_argument("--batch-size", type=int, default=None)
    p_pt.add_argument("--steps", type=int, default=None)
    p_pt.add_argument("--overwrite", action="store_true")
    p_pt.add_argument("--resume", action="store_true")
    p_pt.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging")

    # 12. pi0-serve (Serve trained Stage I / Stage II checkpoint over WebSocket with v=1.0 anchor)
    p_sv = sub.add_parser("pi0-serve", help="Serve a trained RAI or VCR Pi0 policy over WebSocket (default v=1.0).")
    p_sv.add_argument("--checkpoint-dir", required=True, help="Trained step checkpoint directory")
    p_sv.add_argument("--stage", default="vcr", choices=["rai", "vcr"])
    p_sv.add_argument("--mode", default="lora", choices=["lora", "full"])
    p_sv.add_argument("--port", type=int, default=8000)
    p_sv.add_argument("--value-token", type=float, default=1.0, help="Fixed high-value inference anchor (default 1.0)")
    p_sv.add_argument("--config", default=None)
    p_sv.add_argument("--openpi-root", default=None)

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
            action_horizon_exec=args.action_horizon_exec,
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
            save_trajectories=not getattr(args, "no_trajectories", False),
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
            action_horizon_exec=args.action_horizon_exec,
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
            allow_train_seeds=bool(getattr(args, "allow_train_seeds", False)),
            sim_backend=args.sim_backend,
            save_trajectories=not getattr(args, "no_trajectories", False),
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
            schema=args.schema,
            stage=args.stage,
            include_value_state=args.include_value_state,
            fixed_value_token=args.fixed_value_token,
            require_pas_vf_labels=args.require_pas_vf_labels,
            enforce_train_split=args.enforce_train_split,
        )
        print(json.dumps(summary, indent=2))
        return 0

    if args.command == "train-value":
        cfg = load_pas_vf_config(args.config)
        res = train_pas_vf(
            train_dirs=args.train_dirs,
            checkpoint_dir=args.checkpoint_dir,
            config=cfg,
            backbone_override=args.backbone,
            epochs_override=args.epochs,
            batch_size_override=args.batch_size,
            lr_override=args.lr,
            training_backend_override=args.training_backend,
        )
        print(json.dumps({"checkpoint_dir": res["checkpoint_dir"], "summary": res["summary"]}, indent=2))
        return 0

    if args.command == "infer-value":
        cfg = load_pas_vf_config(args.config)
        engine = PASVFInferenceEngine(checkpoint_dir=args.checkpoint_dir, config=cfg)
        report = engine.infer_directory(
            input_dirs=args.input_dirs,
            write_back=not args.no_write_back,
            output_report_path=args.report_path,
            decay_alpha=args.decay_alpha,
        )
        print(json.dumps({"total_episodes": report["total_episodes"], "write_back": report["write_back"]}, indent=2))
        return 0

    if args.command == "vis-value":
        cfg = load_pas_vf_config(args.config)
        engine = PASVFInferenceEngine(checkpoint_dir=args.checkpoint_dir, config=cfg) if args.checkpoint_dir else None

        files: List[Path] = []
        for p in args.input_paths:
            files.extend(discover_hdf5_files(p))
        files = files[: max(1, int(args.max_episodes))]
        if not files:
            raise ValueError(f"No HDF5 episodes found in {args.input_paths}.")

        out_root = Path(args.output_dir)
        out_root.mkdir(parents=True, exist_ok=True)

        rendered_items = []
        comp_items: List[Tuple[dict, Optional[dict], str]] = []
        for idx, fpath in enumerate(files):
            ep = load_episode_hdf5(fpath)
            inf_res = engine.infer_episode(ep, source_path=fpath) if engine is not None else None
            attrs = ep.get("attrs", {})
            stem = f"{idx:02d}_{attrs.get('task_id', 'task')}_{attrs.get('category', 'ep')}_seed{attrs.get('seed', 0)}"

            fig_path = render_fig4_episode_plot(
                ep_data=ep,
                output_path=out_root / f"{stem}_fig4.png",
                inference_result=inf_res,
                num_keyframes=args.num_keyframes,
                show_vcr_label=not args.no_vcr_curve,
            )
            vid_path = None
            if not args.no_video:
                vid_path = render_rollout_value_video(
                    ep_data=ep,
                    output_path=out_root / f"{stem}_rollout_value.mp4",
                    inference_result=inf_res,
                    fps=args.fps,
                    show_vcr_label=not args.no_vcr_curve,
                )
            label = f"{attrs.get('category', 'ep')} (seed={attrs.get('seed', 0)})"
            comp_items.append((ep, inf_res, label))
            rendered_items.append(
                {
                    "source_hdf5": str(fpath),
                    "fig4_plot": str(fig_path),
                    "rollout_value_video": str(vid_path) if vid_path else None,
                }
            )

        comp_path = None
        if len(comp_items) >= 2:
            comp_path = render_multi_episode_comparison(
                episodes_with_results=comp_items,
                output_path=out_root / "comparison_value_landscape.png",
            )

        print(
            json.dumps(
                {
                    "output_dir": str(out_root),
                    "rendered_count": len(rendered_items),
                    "comparison_plot": str(comp_path) if comp_path else None,
                    "items": rendered_items,
                },
                indent=2,
            )
        )
        return 0

    if args.command == "pi0-inspect":
        report = inspect_two_stage_datasets(
            data_dirs=args.data_dirs,
            config_path=args.config,
            rai_lambda=args.rai_lambda,
        )
        print(json.dumps(report, indent=2))
        return 0

    if args.command == "pi0-stats":
        res = prepare_two_stage_norm_stats(
            data_dirs=args.data_dirs,
            config_path=args.config,
            finetune_mode=args.mode,
        )
        print(json.dumps(res, indent=2))
        return 0

    if args.command == "pi0-train":
        run_openpi_stage_training(
            stage=args.stage,
            data_dirs=args.data_dirs,
            config_path=args.config,
            openpi_root=args.openpi_root,
            finetune_mode=args.mode,
            init_params=args.init_params,
            batch_size=args.batch_size,
            num_steps=args.steps,
            rai_lambda=args.rai_lambda,
            overwrite=args.overwrite,
            resume=args.resume,
            wandb_enabled=args.wandb,
        )
        return 0

    if args.command == "pi0-serve":
        serve_trained_pi0_policy(
            checkpoint_dir=args.checkpoint_dir,
            stage=args.stage,
            finetune_mode=args.mode,
            port=args.port,
            default_value_token=args.value_token,
            config_path=args.config,
            openpi_root=args.openpi_root,
        )
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
