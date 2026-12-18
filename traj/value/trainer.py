"""Monotonic Progress Alignment Trainer & Reference Cluster Builder for RePO-VLA PAS-VF."""

from __future__ import annotations

from copy import deepcopy
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence
import numpy as np
import yaml

from ..core.seed_manager import validate_seed
from ..dataset.hdf5_io import load_episode_hdf5
from ..dataset.slicer import discover_hdf5_files
from .adapters import NumpyAdamW, PASVFAdapterModel, spherical_kmeans
from .encoders import FrozenDualTowerEncoder, create_frozen_encoder, extract_or_load_episode_features


def load_pas_vf_config(config_path: Optional[Path | str] = None) -> Dict[str, Any]:
    path = (
        Path(config_path)
        if config_path is not None
        else Path(__file__).resolve().parents[2] / "configs" / "pas_vf.yaml"
    )
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _spearman_rank_corr(x: np.ndarray, y: np.ndarray) -> float:
    """Compute Spearman rank correlation in pure NumPy/SciPy without NaN issues."""
    if x.size < 3:
        return 1.0
    rx = np.argsort(np.argsort(x)).astype(np.float64)
    ry = np.argsort(np.argsort(y)).astype(np.float64)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(rx, ry) / denom)


def _evaluate_episodes(
    model: PASVFAdapterModel,
    episodes: List[Dict[str, Any]],
) -> Dict[str, float]:
    if not episodes:
        return {"mse": 0.0, "spearman": 1.0}

    mses: List[float] = []
    corrs: List[float] = []
    for ep in episodes:
        vis = ep["visual_prefixes"]
        txt = ep["text_embed"]
        n = int(vis.shape[0])
        targets = np.arange(1, n + 1, dtype=np.float32) / float(n)
        z_v = model.project_visual(vis)
        z_l = model.project_text(txt)
        preds = z_v @ z_l
        mses.append(float(np.mean((preds - targets) ** 2)))
        corrs.append(_spearman_rank_corr(preds, targets))
    return {
        "mse": float(np.mean(mses)),
        "spearman": float(np.mean(corrs)),
    }


def train_pas_vf(
    train_dirs: Sequence[Path | str],
    checkpoint_dir: Path | str,
    config: Optional[Dict[str, Any]] = None,
    backbone_override: Optional[str] = None,
    epochs_override: Optional[int] = None,
    batch_size_override: Optional[int] = None,
    lr_override: Optional[float] = None,
    training_backend_override: Optional[str] = None,
    encoder: Optional[FrozenDualTowerEncoder] = None,
) -> Dict[str, Any]:
    """Train PAS-VF Vision & Text Adapters on successful `train` trajectories (`[3000, 4000]`).

    1. Filters input HDF5 files to clean/unperturbed successful trajectories in `split == 'train'`
       (strictly validating every seed lies inside `[3000, 4000]` to prevent eval leakage).
    2. Extracts (or loads cached) frozen dual-tower features `{E_v(tau_{0:t}), E_t(l)}`.
    3. Optimizes Monotonic Progress Alignment Loss (RePO-VLA Eq. 2):
         L_align = E_{tau in T_succ}[ (1 / T_tau) sum_{t=1}^{T_tau} (CosSim(z_t^v, z^l) - t / T_tau)^2 ]
    4. Builds task/instruction-grouped terminal reference clusters C_ref = {z_{T_tau}^v} (Eq. 3).
    5. Saves best adapter weights, C_ref clusters, and `training_history.json` to `checkpoint_dir`.
    """
    cfg = deepcopy(config or load_pas_vf_config())
    if backbone_override:
        cfg.setdefault("backbone", {})["type"] = str(backbone_override)
    if epochs_override is not None:
        cfg.setdefault("training", {})["epochs"] = int(epochs_override)
    if batch_size_override is not None:
        cfg.setdefault("training", {})["batch_size"] = int(batch_size_override)
    if lr_override is not None:
        cfg.setdefault("training", {})["learning_rate"] = float(lr_override)
    if training_backend_override:
        cfg.setdefault("training", {})["backend"] = str(training_backend_override)

    b_cfg = cfg.get("backbone", {})
    a_cfg = cfg.get("adapters", {})
    t_cfg = cfg.get("training", {})
    c_cfg = cfg.get("reference_cluster", {})

    frozen_enc = encoder or create_frozen_encoder(cfg)
    cache_dir = b_cfg.get("cache_dir")

    # Discover & validate successful training trajectories
    candidate_files: List[Path] = []
    for d in train_dirs:
        candidate_files.extend(discover_hdf5_files(d))
    if not candidate_files:
        raise ValueError(f"No HDF5 files found in train_dirs={list(train_dirs)}.")

    group_by = str(c_cfg.get("group_by", "task_id")).strip().lower()
    encoded_episodes: List[Dict[str, Any]] = []

    for fpath in candidate_files:
        ep = load_episode_hdf5(fpath)
        attrs = ep["attrs"]
        split = str(attrs.get("split", "train")).lower()
        if split != "train":
            raise ValueError(
                f"Refusing to train PAS-VF on non-train episode {fpath} (split='{split}')."
            )
        validate_seed(int(attrs["seed"]), "train")

        # Monotonic Progress Alignment (Eq. 2) trains ONLY on nominal successful trajectories T_succ
        is_succ = bool(attrs.get("success", False))
        has_err = bool(attrs.get("contains_perturbation", False)) or bool(attrs.get("contains_recovery", False))
        cat = str(attrs.get("category", ""))
        if (not is_succ) or has_err or cat in ("rollout_fail", "failure_prefix", "rollout_failure_recovery", "expert_perturbed"):
            continue

        feats = extract_or_load_episode_features(
            encoder=frozen_enc,
            episode_data=ep,
            source_path=fpath,
            cache_dir=cache_dir,
        )
        group_key = (
            str(attrs.get("instruction", attrs.get("task_id", "default")))
            if group_by == "instruction"
            else str(attrs.get("task_id", "default"))
        )
        encoded_episodes.append(
            {
                "path": str(fpath),
                "task_id": str(attrs.get("task_id", "default")),
                "instruction": str(attrs.get("instruction", "")),
                "group_key": group_key,
                "visual_prefixes": feats["visual_prefixes"],
                "text_embed": feats["text_embed"],
            }
        )

    if not encoded_episodes:
        raise ValueError(
            "No clean/unperturbed successful training episodes (T_succ) found in provided train_dirs."
        )

    seed = int(t_cfg.get("seed", 42))
    rng = np.random.default_rng(seed)
    indices = np.arange(len(encoded_episodes))
    rng.shuffle(indices)

    val_ratio = float(t_cfg.get("val_ratio", 0.15))
    n_val = int(round(len(encoded_episodes) * val_ratio)) if len(encoded_episodes) >= 4 else 0
    val_eps = [encoded_episodes[i] for i in indices[:n_val]]
    train_eps = [encoded_episodes[i] for i in indices[n_val:]]

    # Flatten prefix samples with 1/T_tau episode normalization weights matching Eq. (2)
    stride = max(1, int(t_cfg.get("prefix_stride", 1)))
    vis_list: List[np.ndarray] = []
    txt_list: List[np.ndarray] = []
    target_list: List[np.ndarray] = []
    weight_list: List[np.ndarray] = []

    for ep in train_eps:
        vp = ep["visual_prefixes"]
        te = ep["text_embed"]
        n_frames = int(vp.shape[0])
        sel = np.arange(0, n_frames, stride, dtype=np.int64)
        if sel[-1] != n_frames - 1:
            sel = np.append(sel, n_frames - 1)
        m = int(sel.size)
        vis_list.append(vp[sel])
        txt_list.append(np.repeat(te[None, :], m, axis=0))
        target_list.append((sel.astype(np.float32) + 1.0) / float(n_frames))
        weight_list.append(np.full((m,), 1.0 / float(m * len(train_eps)), dtype=np.float32))

    all_vis = np.concatenate(vis_list, axis=0)
    all_txt = np.concatenate(txt_list, axis=0)
    all_targets = np.concatenate(target_list, axis=0)
    all_weights = np.concatenate(weight_list, axis=0)

    model = PASVFAdapterModel(
        visual_dim=frozen_enc.visual_dim,
        text_dim=frozen_enc.text_dim,
        latent_dim=int(a_cfg.get("latent_dim", 256)),
        hidden_dim=int(a_cfg.get("hidden_dim", 512)),
        seed=seed,
    )
    # Remove static camera background mean & normalize feature variance across training prefixes
    vis_mean = np.mean(all_vis, axis=0)
    vis_std = np.maximum(np.std(all_vis, axis=0), 1e-4)
    model.set_visual_standardizer(vis_mean, vis_std)
    model.backbone_config = dict(b_cfg)
    model.backbone_config["type"] = frozen_enc.backbone_type

    epochs = max(1, int(t_cfg.get("epochs", 40)))
    batch_size = max(1, int(t_cfg.get("batch_size", 64)))
    lr = float(t_cfg.get("learning_rate", 1e-3))
    wd = float(t_cfg.get("weight_decay", 1e-4))
    req_backend = str(t_cfg.get("backend", "auto")).strip().lower()

    use_torch = False
    if req_backend in ("auto", "torch"):
        try:
            import torch  # noqa: F401

            use_torch = True
        except ImportError:
            if req_backend == "torch":
                raise
            use_torch = False

    n_samples = int(all_vis.shape[0])
    total_steps = max(1, epochs * int(math.ceil(n_samples / batch_size)))
    global_step = 0
    best_val_mse = float("inf")
    best_params = deepcopy(model.params)
    history: List[Dict[str, Any]] = []

    if use_torch:
        import torch

        device = "cuda" if torch.cuda.is_available() else "cpu"
        torch_mod = model.build_torch_module(device=device)
        optimizer = torch.optim.AdamW(torch_mod.parameters(), lr=lr, weight_decay=wd)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps, eta_min=lr * 0.05)

        t_vis = torch.from_numpy(all_vis).to(device)
        t_txt = torch.from_numpy(all_txt).to(device)
        t_y = torch.from_numpy(all_targets).to(device)
        t_w = torch.from_numpy(all_weights).to(device)

        for ep_num in range(1, epochs + 1):
            perm = rng.permutation(n_samples)
            torch_mod.train()
            ep_losses = []
            for start in range(0, n_samples, batch_size):
                b_idx = perm[start : start + batch_size]
                idx_t = torch.from_numpy(b_idx).to(device)
                optimizer.zero_grad()
                _, _, sim = torch_mod(t_vis[idx_t], t_txt[idx_t])
                bw = t_w[idx_t]
                bw = bw / torch.clamp(bw.sum(), min=1e-8)
                loss = torch.sum(bw * ((sim - t_y[idx_t]) ** 2))
                loss.backward()
                optimizer.step()
                scheduler.step()
                global_step += 1
                ep_losses.append(float(loss.detach().cpu().item()))

            model.params = torch_mod.export_to_numpy()
            train_metrics = _evaluate_episodes(model, train_eps)
            val_metrics = _evaluate_episodes(model, val_eps) if val_eps else train_metrics
            if val_metrics["mse"] <= best_val_mse:
                best_val_mse = val_metrics["mse"]
                best_params = deepcopy(model.params)
            history.append(
                {
                    "epoch": ep_num,
                    "batch_loss": float(np.mean(ep_losses)),
                    "train_mse": train_metrics["mse"],
                    "train_spearman": train_metrics["spearman"],
                    "val_mse": val_metrics["mse"],
                    "val_spearman": val_metrics["spearman"],
                }
            )
    else:
        opt = NumpyAdamW(model.params, lr=lr, weight_decay=wd)
        for ep_num in range(1, epochs + 1):
            perm = rng.permutation(n_samples)
            ep_losses = []
            for start in range(0, n_samples, batch_size):
                b_idx = perm[start : start + batch_size]
                loss, grads, _ = model.alignment_loss_and_grads_numpy(
                    vis_batch=all_vis[b_idx],
                    txt_batch=all_txt[b_idx],
                    target_progress=all_targets[b_idx],
                    sample_weights=all_weights[b_idx],
                )
                cosine_scale = 0.05 + 0.475 * (1.0 + math.cos(math.pi * min(1.0, global_step / total_steps)))
                opt.step(model.params, grads, lr_scale=cosine_scale)
                global_step += 1
                ep_losses.append(loss)

            train_metrics = _evaluate_episodes(model, train_eps)
            val_metrics = _evaluate_episodes(model, val_eps) if val_eps else train_metrics
            if val_metrics["mse"] <= best_val_mse:
                best_val_mse = val_metrics["mse"]
                best_params = deepcopy(model.params)
            history.append(
                {
                    "epoch": ep_num,
                    "batch_loss": float(np.mean(ep_losses)),
                    "train_mse": train_metrics["mse"],
                    "train_spearman": train_metrics["spearman"],
                    "val_mse": val_metrics["mse"],
                    "val_spearman": val_metrics["spearman"],
                }
            )

    model.params = best_params

    # Build task-relative terminal reference clusters C_ref (Eq. 3) from ALL successful train episodes
    tail_m = max(1, int(c_cfg.get("terminal_tail_frames", 3)))
    max_centroids = int(c_cfg.get("max_centroids", 16))
    grouped_terminals: Dict[str, List[np.ndarray]] = {}
    all_terminals: List[np.ndarray] = []

    for ep in encoded_episodes:
        gk = ep["group_key"]
        z_v_all = model.project_visual(ep["visual_prefixes"])  # [T, Z]
        term_slice = z_v_all[max(0, z_v_all.shape[0] - tail_m) :]
        grouped_terminals.setdefault(gk, []).append(term_slice)
        all_terminals.append(term_slice)
        if gk not in model.text_anchors:
            model.text_anchors[gk] = model.project_text(ep["text_embed"])

    for gk, chunks in grouped_terminals.items():
        stacked = np.concatenate(chunks, axis=0)
        if max_centroids > 0 and stacked.shape[0] > max_centroids:
            model.reference_clusters[gk] = spherical_kmeans(stacked, k=max_centroids, seed=seed)
        else:
            model.reference_clusters[gk] = stacked

    global_stacked = np.concatenate(all_terminals, axis=0)
    model.reference_clusters["__global__"] = (
        spherical_kmeans(global_stacked, k=max_centroids, seed=seed)
        if (max_centroids > 0 and global_stacked.shape[0] > max_centroids)
        else global_stacked
    )

    final_metrics = _evaluate_episodes(model, val_eps if val_eps else train_eps)
    summary = {
        "backend_used": "torch" if use_torch else "numpy",
        "backbone_type": frozen_enc.backbone_type,
        "num_train_episodes": len(train_eps),
        "num_val_episodes": len(val_eps),
        "total_prefix_samples": n_samples,
        "group_by": group_by,
        "reference_cluster_sizes": {k: int(v.shape[0]) for k, v in model.reference_clusters.items()},
        "best_val_mse": final_metrics["mse"],
        "best_val_spearman": final_metrics["spearman"],
    }

    ckpt_path = model.save_checkpoint(checkpoint_dir, extra_meta=summary)
    with open(ckpt_path / "training_history.json", "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "history": history}, f, indent=2)

    return {
        "checkpoint_dir": str(ckpt_path),
        "model": model,
        "summary": summary,
        "history": history,
    }
