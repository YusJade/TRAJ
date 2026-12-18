"""Trainable Vision & Text Adapters, Shared Semantic Manifold Z, and C_ref Clustering.

Supports both PyTorch (`torch.nn.Module` on CUDA/CPU) and an exact analytical NumPy
backpropagation + AdamW backend sharing the identical weight dictionary and `.npz`
checkpoint format so models train and run seamlessly on GPU servers and CPU laptops alike.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple
import numpy as np


def l2_normalize_rows(x: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.maximum(norms, eps)


def spherical_kmeans(embeddings: np.ndarray, k: int, max_iter: int = 30, seed: int = 42) -> np.ndarray:
    """Cluster unit-norm embeddings into `k` unit-norm centroids via spherical K-Means."""
    embs = l2_normalize_rows(np.asarray(embeddings, dtype=np.float32))
    n = int(embs.shape[0])
    if k <= 0 or n <= k:
        return embs.copy()

    rng = np.random.default_rng(seed)
    init_idx = rng.choice(n, size=k, replace=False)
    centroids = embs[init_idx].copy()

    for _ in range(max_iter):
        sims = embs @ centroids.T  # [N, K]
        assign = np.argmax(sims, axis=1)
        new_centroids = np.zeros_like(centroids)
        for c_idx in range(k):
            mask = assign == c_idx
            if np.any(mask):
                new_centroids[c_idx] = embs[mask].mean(axis=0)
            else:
                new_centroids[c_idx] = embs[rng.integers(0, n)]
        new_centroids = l2_normalize_rows(new_centroids)
        if np.allclose(new_centroids, centroids, atol=1e-5):
            centroids = new_centroids
            break
        centroids = new_centroids
    return centroids.astype(np.float32)


class PASVFAdapterModel:
    """Lightweight Vision Adapter f_theta and Text Adapter g_phi projecting into Z (RePO-VLA Fig. 3).

    Architecture for each tower:
      Linear(in_dim, hidden_dim) -> ReLU -> Linear(hidden_dim, latent_dim) -> L2Normalize
    """

    def __init__(
        self,
        visual_dim: int,
        text_dim: int,
        latent_dim: int = 256,
        hidden_dim: int = 512,
        seed: int = 42,
    ) -> None:
        self.visual_dim = int(visual_dim)
        self.text_dim = int(text_dim)
        self.latent_dim = int(latent_dim)
        self.hidden_dim = int(hidden_dim)

        rng = np.random.default_rng(seed)
        self.params: Dict[str, np.ndarray] = {
            "v_W1": (rng.standard_normal((self.visual_dim, self.hidden_dim)) * math.sqrt(2.0 / self.visual_dim)).astype(np.float32),
            "v_b1": np.zeros((self.hidden_dim,), dtype=np.float32),
            "v_W2": (rng.standard_normal((self.hidden_dim, self.latent_dim)) * math.sqrt(1.0 / self.hidden_dim)).astype(np.float32),
            "v_b2": np.zeros((self.latent_dim,), dtype=np.float32),
            "t_W1": (rng.standard_normal((self.text_dim, self.hidden_dim)) * math.sqrt(2.0 / self.text_dim)).astype(np.float32),
            "t_b1": np.zeros((self.hidden_dim,), dtype=np.float32),
            "t_W2": (rng.standard_normal((self.hidden_dim, self.latent_dim)) * math.sqrt(1.0 / self.hidden_dim)).astype(np.float32),
            "t_b2": np.zeros((self.latent_dim,), dtype=np.float32),
        }

        self.vis_mean = np.zeros((self.visual_dim,), dtype=np.float32)
        self.vis_std = np.ones((self.visual_dim,), dtype=np.float32)

        # Task/instruction-grouped reference clusters C_ref[group_key] -> float32 [M_k, latent_dim]
        self.reference_clusters: Dict[str, np.ndarray] = {}
        self.text_anchors: Dict[str, np.ndarray] = {}
        self.backbone_config: Dict[str, Any] = {}

    def set_visual_standardizer(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.vis_mean = np.asarray(mean, dtype=np.float32).reshape(self.visual_dim)
        self.vis_std = np.maximum(np.asarray(std, dtype=np.float32).reshape(self.visual_dim), 1e-5)

    def _standardize_visual(self, vis_feats: np.ndarray) -> np.ndarray:
        return (np.asarray(vis_feats, dtype=np.float32) - self.vis_mean) / self.vis_std

    def project_visual(self, vis_feats: np.ndarray) -> np.ndarray:
        """Compute z^v = f_theta(E_v(tau)) in unit sphere Z: `[..., D_v] -> [..., Z]`."""
        x = self._standardize_visual(vis_feats)
        h = np.maximum(0.0, x @ self.params["v_W1"] + self.params["v_b1"])
        u = h @ self.params["v_W2"] + self.params["v_b2"]
        return l2_normalize_rows(u)

    def project_text(self, txt_feats: np.ndarray) -> np.ndarray:
        """Compute z^l = g_phi(E_t(l)) in unit sphere Z: `[..., D_l] -> [..., Z]`."""
        x = np.asarray(txt_feats, dtype=np.float32)
        single = x.ndim == 1
        if single:
            x = x[None, :]
        h = np.maximum(0.0, x @ self.params["t_W1"] + self.params["t_b1"])
        u = h @ self.params["t_W2"] + self.params["t_b2"]
        z = l2_normalize_rows(u)
        return z[0] if single else z

    def alignment_loss_and_grads_numpy(
        self,
        vis_batch: np.ndarray,
        txt_batch: np.ndarray,
        target_progress: np.ndarray,
        sample_weights: Optional[np.ndarray] = None,
    ) -> Tuple[float, Dict[str, np.ndarray], np.ndarray]:
        """Exact forward + analytical backpropagation for Monotonic Progress Alignment (Eq. 2).

        L_align = sum_i w_i * (CosSim(z_i^v, z_i^l) - y_i)^2, where sum_i w_i = 1.
        """
        eps = 1e-8
        xv = self._standardize_visual(vis_batch)
        xt = np.asarray(txt_batch, dtype=np.float32)
        y = np.asarray(target_progress, dtype=np.float32).reshape(-1)
        bsz = int(xv.shape[0])

        if sample_weights is None:
            w = np.full((bsz,), 1.0 / max(1, bsz), dtype=np.float32)
        else:
            w_raw = np.asarray(sample_weights, dtype=np.float32).reshape(-1)
            w = w_raw / max(float(np.sum(w_raw)), eps)

        # Forward vision tower
        v_a1 = xv @ self.params["v_W1"] + self.params["v_b1"]
        v_h = np.maximum(0.0, v_a1)
        v_u = v_h @ self.params["v_W2"] + self.params["v_b2"]
        v_norm = np.maximum(np.linalg.norm(v_u, axis=-1, keepdims=True), eps)
        z_v = v_u / v_norm

        # Forward text tower
        t_a1 = xt @ self.params["t_W1"] + self.params["t_b1"]
        t_h = np.maximum(0.0, t_a1)
        t_u = t_h @ self.params["t_W2"] + self.params["t_b2"]
        t_norm = np.maximum(np.linalg.norm(t_u, axis=-1, keepdims=True), eps)
        z_l = t_u / t_norm

        cos_sim = np.sum(z_v * z_l, axis=-1)  # [B]
        diff = cos_sim - y
        loss = float(np.sum(w * (diff ** 2)))

        # Backward through cosine similarity & L2 normalization
        d_sim = (2.0 * w * diff)[:, None]  # [B, 1]
        dz_v = d_sim * z_l
        dz_l = d_sim * z_v

        du_v = (dz_v - z_v * np.sum(dz_v * z_v, axis=-1, keepdims=True)) / v_norm
        du_l = (dz_l - z_l * np.sum(dz_l * z_l, axis=-1, keepdims=True)) / t_norm

        grads: Dict[str, np.ndarray] = {}
        grads["v_W2"] = (v_h.T @ du_v).astype(np.float32)
        grads["v_b2"] = du_v.sum(axis=0).astype(np.float32)
        dv_h = du_v @ self.params["v_W2"].T
        dv_a1 = dv_h * (v_a1 > 0.0)
        grads["v_W1"] = (xv.T @ dv_a1).astype(np.float32)
        grads["v_b1"] = dv_a1.sum(axis=0).astype(np.float32)

        grads["t_W2"] = (t_h.T @ du_l).astype(np.float32)
        grads["t_b2"] = du_l.sum(axis=0).astype(np.float32)
        dt_h = du_l @ self.params["t_W2"].T
        dt_a1 = dt_h * (t_a1 > 0.0)
        grads["t_W1"] = (xt.T @ dt_a1).astype(np.float32)
        grads["t_b1"] = dt_a1.sum(axis=0).astype(np.float32)

        return loss, grads, cos_sim

    def build_torch_module(self, device: str = "cpu") -> Any:
        """Create a synchronized PyTorch `nn.Module` initialized from `self.params`."""
        import torch
        import torch.nn as nn
        import torch.nn.functional as F

        outer = self

        class _TorchPASVF(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.register_buffer("vis_mean", torch.from_numpy(outer.vis_mean.copy()))
                self.register_buffer("vis_std", torch.from_numpy(outer.vis_std.copy()))
                self.v_fc1 = nn.Linear(outer.visual_dim, outer.hidden_dim)
                self.v_fc2 = nn.Linear(outer.hidden_dim, outer.latent_dim)
                self.t_fc1 = nn.Linear(outer.text_dim, outer.hidden_dim)
                self.t_fc2 = nn.Linear(outer.hidden_dim, outer.latent_dim)
                with torch.no_grad():
                    self.v_fc1.weight.copy_(torch.from_numpy(outer.params["v_W1"].T))
                    self.v_fc1.bias.copy_(torch.from_numpy(outer.params["v_b1"]))
                    self.v_fc2.weight.copy_(torch.from_numpy(outer.params["v_W2"].T))
                    self.v_fc2.bias.copy_(torch.from_numpy(outer.params["v_b2"]))
                    self.t_fc1.weight.copy_(torch.from_numpy(outer.params["t_W1"].T))
                    self.t_fc1.bias.copy_(torch.from_numpy(outer.params["t_b1"]))
                    self.t_fc2.weight.copy_(torch.from_numpy(outer.params["t_W2"].T))
                    self.t_fc2.bias.copy_(torch.from_numpy(outer.params["t_b2"]))

            def forward(self, xv: torch.Tensor, xt: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                xv_norm = (xv - self.vis_mean) / self.vis_std
                zv = F.normalize(self.v_fc2(F.relu(self.v_fc1(xv_norm))), p=2, dim=-1, eps=1e-8)
                zl = F.normalize(self.t_fc2(F.relu(self.t_fc1(xt))), p=2, dim=-1, eps=1e-8)
                sim = (zv * zl).sum(dim=-1)
                return zv, zl, sim

            def export_to_numpy(self) -> Dict[str, np.ndarray]:
                with torch.no_grad():
                    return {
                        "v_W1": self.v_fc1.weight.detach().cpu().numpy().T.copy(),
                        "v_b1": self.v_fc1.bias.detach().cpu().numpy().copy(),
                        "v_W2": self.v_fc2.weight.detach().cpu().numpy().T.copy(),
                        "v_b2": self.v_fc2.bias.detach().cpu().numpy().copy(),
                        "t_W1": self.t_fc1.weight.detach().cpu().numpy().T.copy(),
                        "t_b1": self.t_fc1.bias.detach().cpu().numpy().copy(),
                        "t_W2": self.t_fc2.weight.detach().cpu().numpy().T.copy(),
                        "t_b2": self.t_fc2.bias.detach().cpu().numpy().copy(),
                    }

        return _TorchPASVF().to(device)

    def estimate_progress_curve(
        self,
        vis_prefixes: np.ndarray,
        group_key: str,
        txt_embed: Optional[np.ndarray] = None,
    ) -> Dict[str, np.ndarray]:
        """Estimate continuous progress curve `V(tau_{0:t})` via `max_{z in C_ref} CosSim(z_t^v, z)` (Eq. 3)."""
        z_v = self.project_visual(vis_prefixes)  # [T, Z]

        cluster: Optional[np.ndarray] = None
        if group_key in self.reference_clusters:
            cluster = self.reference_clusters[group_key]
        elif "__global__" in self.reference_clusters:
            cluster = self.reference_clusters["__global__"]
        elif self.reference_clusters:
            cluster = np.concatenate(list(self.reference_clusters.values()), axis=0)

        z_l: Optional[np.ndarray] = None
        if txt_embed is not None:
            z_l = self.project_text(txt_embed)
        elif group_key in self.text_anchors:
            z_l = self.text_anchors[group_key]

        text_sim = (
            np.clip(z_v @ z_l, 0.0, 1.0).astype(np.float32)
            if z_l is not None
            else np.zeros((z_v.shape[0],), dtype=np.float32)
        )

        if cluster is not None and cluster.size > 0:
            sims = z_v @ cluster.T  # [T, M_ref]
            ref_progress = np.clip(np.max(sims, axis=-1), 0.0, 1.0).astype(np.float32)
        else:
            ref_progress = text_sim.copy()

        return {
            "progress": ref_progress,
            "text_similarity": text_sim,
            "z_v": z_v,
        }

    def save_checkpoint(self, checkpoint_dir: Path | str, extra_meta: Optional[Dict[str, Any]] = None) -> Path:
        ckpt_root = Path(checkpoint_dir)
        ckpt_root.mkdir(parents=True, exist_ok=True)

        arrays: Dict[str, np.ndarray] = {
            "vis_mean": np.asarray(self.vis_mean, dtype=np.float32),
            "vis_std": np.asarray(self.vis_std, dtype=np.float32),
        }
        for k, v in self.params.items():
            arrays[f"param__{k}"] = np.asarray(v, dtype=np.float32)

        cluster_keys = sorted(self.reference_clusters.keys())
        for idx, gk in enumerate(cluster_keys):
            arrays[f"cref__{idx}"] = np.asarray(self.reference_clusters[gk], dtype=np.float32)

        anchor_keys = sorted(self.text_anchors.keys())
        for idx, gk in enumerate(anchor_keys):
            arrays[f"tanchor__{idx}"] = np.asarray(self.text_anchors[gk], dtype=np.float32)

        np.savez_compressed(ckpt_root / "pas_vf_weights.npz", **arrays)

        meta = {
            "visual_dim": self.visual_dim,
            "text_dim": self.text_dim,
            "latent_dim": self.latent_dim,
            "hidden_dim": self.hidden_dim,
            "cluster_keys": cluster_keys,
            "anchor_keys": anchor_keys,
            "backbone_config": self.backbone_config,
            "extra": extra_meta or {},
        }
        with open(ckpt_root / "pas_vf_meta.json", "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2)
        return ckpt_root

    @classmethod
    def load_checkpoint(cls, checkpoint_dir: Path | str) -> "PASVFAdapterModel":
        ckpt_root = Path(checkpoint_dir)
        with open(ckpt_root / "pas_vf_meta.json", "r", encoding="utf-8") as f:
            meta = json.load(f)

        model = cls(
            visual_dim=int(meta["visual_dim"]),
            text_dim=int(meta["text_dim"]),
            latent_dim=int(meta["latent_dim"]),
            hidden_dim=int(meta["hidden_dim"]),
        )
        model.backbone_config = dict(meta.get("backbone_config", {}))

        npz = np.load(ckpt_root / "pas_vf_weights.npz", allow_pickle=False)
        if "vis_mean" in npz and "vis_std" in npz:
            model.set_visual_standardizer(npz["vis_mean"], npz["vis_std"])
        for k in list(model.params.keys()):
            model.params[k] = npz[f"param__{k}"].astype(np.float32)

        for idx, gk in enumerate(meta.get("cluster_keys", [])):
            model.reference_clusters[gk] = npz[f"cref__{idx}"].astype(np.float32)

        for idx, gk in enumerate(meta.get("anchor_keys", [])):
            model.text_anchors[gk] = npz[f"tanchor__{idx}"].astype(np.float32)

        return model


class NumpyAdamW:
    """Decoupled AdamW optimizer with cosine learning-rate decay for NumPy parameter dicts."""

    def __init__(
        self,
        params: Dict[str, np.ndarray],
        lr: float = 1e-3,
        weight_decay: float = 1e-4,
        betas: Tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
    ) -> None:
        self.base_lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.beta1, self.beta2 = float(betas[0]), float(betas[1])
        self.eps = float(eps)
        self.step_num = 0
        self.m = {k: np.zeros_like(v) for k, v in params.items()}
        self.v = {k: np.zeros_like(v) for k, v in params.items()}

    def step(
        self,
        params: Dict[str, np.ndarray],
        grads: Dict[str, np.ndarray],
        lr_scale: float = 1.0,
    ) -> None:
        self.step_num += 1
        lr = self.base_lr * float(lr_scale)
        b1_corr = 1.0 - (self.beta1 ** self.step_num)
        b2_corr = 1.0 - (self.beta2 ** self.step_num)

        for k, p in params.items():
            g = grads[k]
            self.m[k] = self.beta1 * self.m[k] + (1.0 - self.beta1) * g
            self.v[k] = self.beta2 * self.v[k] + (1.0 - self.beta2) * (g * g)
            m_hat = self.m[k] / b1_corr
            v_hat = self.v[k] / b2_corr
            if self.weight_decay > 0.0 and p.ndim >= 2:
                p -= lr * self.weight_decay * p
            p -= lr * m_hat / (np.sqrt(v_hat) + self.eps)
