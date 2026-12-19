"""High-level orchestration for RePO-VLA Two-Stage Pi0 inspection, norm_stats, training, and serving."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any, Dict, Optional, Sequence
import yaml

from .dataset import TrajPi0Dataset
from .openpi_bridge import build_openpi_train_config


def load_two_stage_config(config_path: Optional[Path | str] = None) -> Dict[str, Any]:
    path = (
        Path(config_path)
        if config_path is not None
        else Path(__file__).resolve().parents[2] / "configs" / "pi0_two_stage.yaml"
    )
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def inspect_two_stage_datasets(
    data_dirs: Sequence[Path | str],
    config_path: Optional[Path | str] = None,
    rai_lambda: Optional[float] = None,
) -> Dict[str, Any]:
    """Build and summarize both Stage I (RAI) and Stage II (VCR) datasets without starting JAX training."""
    cfg = load_two_stage_config(config_path)
    horizon = int(cfg.get("model", {}).get("action_horizon", 50))
    lam = float(rai_lambda if rai_lambda is not None else cfg.get("stage1_rai", {}).get("rai_lambda", 1.0))

    ds_rai = TrajPi0Dataset(
        data_dirs=data_dirs,
        stage="rai",
        action_horizon=horizon,
        rai_lambda=lam,
        require_pas_vf_labels=False,
    )
    ds_vcr = TrajPi0Dataset(
        data_dirs=data_dirs,
        stage="vcr",
        action_horizon=horizon,
        require_pas_vf_labels=False,
    )
    return {
        "stage1_rai": ds_rai.summary(),
        "stage2_vcr": ds_vcr.summary(),
    }


def prepare_two_stage_norm_stats(
    data_dirs: Sequence[Path | str],
    config_path: Optional[Path | str] = None,
    finetune_mode: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute and write OpenPi 32D `norm_stats.json` for both Stage I RAI and Stage II VCR config asset paths."""
    cfg = load_two_stage_config(config_path)
    m_cfg = cfg.get("model", {})
    d_cfg = cfg.get("data", {})

    mode = str(finetune_mode or m_cfg.get("finetune_mode", "lora")).strip().lower()
    action_dim = int(m_cfg.get("action_dim", 32))
    horizon = int(m_cfg.get("action_horizon", 50))
    use_delta = bool(m_cfg.get("use_delta_joint_actions", True))
    assets_base = Path(d_cfg.get("assets_base_dir", "./assets/pi0_traj"))
    repo_id = str(d_cfg.get("repo_id", "traj_pi0_single_arm"))

    results: Dict[str, Any] = {}
    for stage in ("rai", "vcr"):
        ds = TrajPi0Dataset(
            data_dirs=data_dirs,
            stage=stage,
            action_horizon=horizon,
            require_pas_vf_labels=False,
        )
        cfg_name = f"pi0_traj_{stage}_{mode}"
        target_dir = assets_base / cfg_name / repo_id
        stats_res = ds.compute_and_save_norm_stats(
            output_dir=target_dir,
            action_dim=action_dim,
            use_delta_joint_actions=use_delta,
        )
        results[stage] = {
            "config_name": cfg_name,
            "norm_stats_path": stats_res["norm_stats_path"],
            "num_samples": stats_res["num_samples"],
        }
    return results


def run_openpi_stage_training(
    stage: str,
    data_dirs: Optional[Sequence[str]] = None,
    config_path: Optional[Path | str] = None,
    openpi_root: Optional[Path | str] = None,
    finetune_mode: Optional[str] = None,
    init_params: Optional[str] = None,
    batch_size: Optional[int] = None,
    num_steps: Optional[int] = None,
    rai_lambda: Optional[float] = None,
    overwrite: bool = False,
    resume: bool = False,
    wandb_enabled: bool = False,
) -> None:
    """Auto-prepare `norm_stats.json`, install the RePO-VLA bridge, and launch OpenPi's `scripts/train.py`."""
    cfg = load_two_stage_config(config_path)
    roots = list(data_dirs) if data_dirs else list(cfg.get("data", {}).get("roots", ["./data"]))
    mode = str(finetune_mode or cfg.get("model", {}).get("finetune_mode", "lora")).strip().lower()

    # Auto-generate norm_stats.json if not yet computed
    assets_base = Path(cfg.get("data", {}).get("assets_base_dir", "./assets/pi0_traj"))
    repo_id = str(cfg.get("data", {}).get("repo_id", "traj_pi0_single_arm"))
    expected_stats = assets_base / f"pi0_traj_{stage}_{mode}" / repo_id / "norm_stats.json"
    if not expected_stats.is_file():
        prepare_two_stage_norm_stats(data_dirs=roots, config_path=config_path, finetune_mode=mode)

    train_cfg, bridge = build_openpi_train_config(
        stage=stage,
        two_stage_cfg=cfg,
        openpi_root=openpi_root,
        finetune_mode_override=mode,
        data_dirs_override=roots,
        init_params_override=init_params,
        batch_size_override=batch_size,
        num_steps_override=num_steps,
        rai_lambda_override=rai_lambda,
        wandb_enabled=wandb_enabled,
    )
    train_cfg.overwrite = bool(overwrite)
    train_cfg.resume = bool(resume)

    resolved_openpi = Path(bridge["openpi_root"])
    train_script = resolved_openpi / "scripts" / "train.py"
    if not train_script.is_file():
        raise FileNotFoundError(f"Could not locate OpenPi train.py at {train_script}")

    spec = importlib.util.spec_from_file_location("openpi_train_script", train_script)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main(train_cfg)


def serve_trained_pi0_policy(
    checkpoint_dir: str,
    stage: str = "vcr",
    finetune_mode: str = "lora",
    port: int = 8000,
    default_value_token: float = 1.0,
    config_path: Optional[Path | str] = None,
    openpi_root: Optional[Path | str] = None,
) -> None:
    """Serve a trained Stage I (RAI) or Stage II (VCR) Pi0 checkpoint over WebSocket (`ws://0.0.0.0:port`).

    At deployment, Stage II VCR defaults to the normalized high-value anchor `v = 1.0`
    (detector-free autonomous recovery, RePO-VLA Sec. 3.3.2).
    """
    cfg = load_two_stage_config(config_path)
    cfg.setdefault("stage2_vcr", {})["deployment_value_token"] = float(default_value_token)
    train_cfg, _ = build_openpi_train_config(
        stage=stage,
        two_stage_cfg=cfg,
        openpi_root=openpi_root,
        finetune_mode_override=finetune_mode,
    )

    from openpi.policies import policy_config as _policy_config  # type: ignore
    from openpi.serving import websocket_policy_server  # type: ignore

    policy = _policy_config.create_trained_policy(train_cfg, checkpoint_dir)
    server = websocket_policy_server.WebsocketPolicyServer(
        policy=policy,
        host="0.0.0.0",
        port=int(port),
        metadata={
            "stage": stage,
            "finetune_mode": finetune_mode,
            "default_value_token": float(default_value_token),
        },
    )
    server.serve_forever()
