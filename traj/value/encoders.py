"""Frozen Dual-Tower Foundation Encoders (V-JEPA 2 + CLIP, CLIP-only, Lightweight) & Prefix Cache.

Implements Section 3.2 of RePO-VLA:
  - Uniform K-frame prefix resampling over tau_{0:t} (left-padded with frame 0 when t+1 < K)
  - Frozen visual spatiotemporal encoder E_v(tau_{0:t}) supporting dual-camera (`exterior` + `wrist`) fusion
  - Frozen language instruction encoder E_t(l)
  - On-disk feature cache so adapter training runs at high speed without re-running heavy backbones
"""

from __future__ import annotations

import abc
import hashlib
import re
from pathlib import Path
from typing import Any, Dict, Optional
import numpy as np


def sample_prefix_indices(prefix_end_inclusive: int, num_frames: int = 16) -> np.ndarray:
    """Sample `K = num_frames` indices uniformly across `[0, prefix_end_inclusive]`.

    When `prefix_end_inclusive + 1 < K`, left-pads with index `0` so the clip always
    has length `K`, starts at frame `0`, and terminates at `prefix_end_inclusive`.
    """
    k = max(2, int(num_frames))
    t = max(0, int(prefix_end_inclusive))
    avail = t + 1
    if avail < k:
        pad = np.zeros((k - avail,), dtype=np.int64)
        seq = np.arange(avail, dtype=np.int64)
        return np.concatenate([pad, seq], axis=0)
    return np.round(np.linspace(0, t, k)).astype(np.int64)


class FrozenDualTowerEncoder(abc.ABC):
    """Abstract base for frozen visual-spatiotemporal + text foundation towers."""

    def __init__(
        self,
        backbone_type: str,
        camera_fusion: str = "both",
        prefix_num_frames: int = 16,
    ) -> None:
        self.backbone_type = backbone_type
        self.camera_fusion = str(camera_fusion).strip().lower()
        if self.camera_fusion not in ("both", "exterior"):
            raise ValueError(f"Unsupported camera_fusion '{camera_fusion}'. Expected 'both' or 'exterior'.")
        self.prefix_num_frames = max(2, int(prefix_num_frames))

    @property
    @abc.abstractmethod
    def visual_dim(self) -> int:
        """Output feature dimension of E_v(tau_{0:t})."""

    @property
    @abc.abstractmethod
    def text_dim(self) -> int:
        """Output feature dimension of E_t(l)."""

    @property
    @abc.abstractmethod
    def signature(self) -> str:
        """Unique string identifying backbone weights & hyperparameters for caching."""

    @abc.abstractmethod
    def encode_episode_prefixes(
        self,
        exterior_rgb: np.ndarray,
        wrist_rgb: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        """Encode all prefixes `{tau_{0:t}}_{t=0}^{T-1}` -> float32 `[T, visual_dim]`."""

    @abc.abstractmethod
    def encode_text(self, instruction: str) -> np.ndarray:
        """Encode instruction `l` -> float32 `[text_dim]`."""


# ---------------------------------------------------------------------------
# 1. Paper Default: Frozen V-JEPA 2 (Spatiotemporal Video) + Frozen CLIP Text
# ---------------------------------------------------------------------------

class VJEPA2ClipDualTower(FrozenDualTowerEncoder):
    """Frozen V-JEPA 2 video encoder + Frozen CLIP text encoder (RePO-VLA Sec. 3.2)."""

    def __init__(
        self,
        vjepa2_model_id: str = "facebook/vjepa2-vitl-fpc64-256",
        clip_model_id: str = "openai/clip-vit-large-patch14",
        camera_fusion: str = "both",
        prefix_num_frames: int = 16,
        device: Optional[str] = None,
        batch_size: int = 8,
    ) -> None:
        super().__init__(
            backbone_type="vjepa2_clip",
            camera_fusion=camera_fusion,
            prefix_num_frames=prefix_num_frames,
        )
        import os

        vjepa2_model_id = os.environ.get("VJEPA2_MODEL_DIR", vjepa2_model_id)
        clip_model_id = os.environ.get("CLIP_MODEL_DIR", clip_model_id)
        import torch
        from transformers import AutoModel, AutoTokenizer, AutoVideoProcessor, CLIPTextModelWithProjection

        self.vjepa2_model_id = vjepa2_model_id
        self.clip_model_id = clip_model_id
        self.batch_size = max(1, int(batch_size))
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self._video_processor = AutoVideoProcessor.from_pretrained(vjepa2_model_id)
        self._video_model = AutoModel.from_pretrained(vjepa2_model_id).to(self.device).eval()
        self._video_model.requires_grad_(False)

        self._tokenizer = AutoTokenizer.from_pretrained(clip_model_id)
        self._text_model = CLIPTextModelWithProjection.from_pretrained(clip_model_id).to(self.device).eval()
        self._text_model.requires_grad_(False)

        single_v_dim = int(self._video_model.config.hidden_size)
        self._vis_dim = single_v_dim * (2 if self.camera_fusion == "both" else 1)
        self._txt_dim = int(self._text_model.config.projection_dim)

    @property
    def visual_dim(self) -> int:
        return self._vis_dim

    @property
    def text_dim(self) -> int:
        return self._txt_dim

    @property
    def signature(self) -> str:
        return f"vjepa2_clip:{self.vjepa2_model_id}:{self.clip_model_id}:{self.camera_fusion}:K{self.prefix_num_frames}"

    def _encode_single_camera_prefixes(self, frames: np.ndarray) -> np.ndarray:
        import torch

        num_steps = int(frames.shape[0])
        clips = [frames[sample_prefix_indices(t, self.prefix_num_frames)] for t in range(num_steps)]
        feats = []
        with torch.no_grad():
            for start in range(0, num_steps, self.batch_size):
                batch_clips = clips[start : start + self.batch_size]
                inputs = self._video_processor(batch_clips, return_tensors="pt")
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                if str(self.device).startswith("cuda"):
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        outputs = self._video_model(**inputs)
                        hidden = outputs.last_hidden_state.mean(dim=1)
                else:
                    outputs = self._video_model(**inputs)
                    hidden = outputs.last_hidden_state.mean(dim=1)
                feats.append(hidden.detach().cpu().to(torch.float32).numpy())
        return np.concatenate(feats, axis=0)

    def encode_episode_prefixes(
        self,
        exterior_rgb: np.ndarray,
        wrist_rgb: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        ext_feat = self._encode_single_camera_prefixes(exterior_rgb)
        if self.camera_fusion == "both":
            w_arr = wrist_rgb if wrist_rgb is not None else np.zeros_like(exterior_rgb)
            wrist_feat = self._encode_single_camera_prefixes(w_arr)
            return np.concatenate([ext_feat, wrist_feat], axis=-1).astype(np.float32)
        return ext_feat.astype(np.float32)

    def encode_text(self, instruction: str) -> np.ndarray:
        import torch

        with torch.no_grad():
            inputs = self._tokenizer([str(instruction)], padding=True, truncation=True, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            out = self._text_model(**inputs)
            return out.text_embeds[0].detach().cpu().to(torch.float32).numpy()


# ---------------------------------------------------------------------------
# 2. Low-VRAM Alternative: Frozen CLIP Image + Temporal Pooling + CLIP Text
# ---------------------------------------------------------------------------

class ClipOnlyDualTower(FrozenDualTowerEncoder):
    """Low-VRAM Frozen CLIP ViT frame encoder with spatiotemporal prefix pooling + CLIP Text."""

    def __init__(
        self,
        clip_model_id: str = "openai/clip-vit-base-patch32",
        camera_fusion: str = "both",
        prefix_num_frames: int = 16,
        device: Optional[str] = None,
        batch_size: int = 32,
    ) -> None:
        super().__init__(
            backbone_type="clip_only",
            camera_fusion=camera_fusion,
            prefix_num_frames=prefix_num_frames,
        )
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.clip_model_id = clip_model_id
        self.batch_size = max(1, int(batch_size))
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")

        self._processor = CLIPProcessor.from_pretrained(clip_model_id)
        self._model = CLIPModel.from_pretrained(clip_model_id).to(self.device).eval()
        self._model.requires_grad_(False)

        proj_dim = int(self._model.config.projection_dim)
        # Temporal summary concatenates [mean_pool, mid_frame, current_frame, displacement(current - start)]
        per_cam_dim = proj_dim * 4
        self._vis_dim = per_cam_dim * (2 if self.camera_fusion == "both" else 1)
        self._txt_dim = proj_dim

    @property
    def visual_dim(self) -> int:
        return self._vis_dim

    @property
    def text_dim(self) -> int:
        return self._txt_dim

    @property
    def signature(self) -> str:
        return f"clip_only:{self.clip_model_id}:{self.camera_fusion}:K{self.prefix_num_frames}"

    def _encode_frames(self, frames: np.ndarray) -> np.ndarray:
        import torch

        n = int(frames.shape[0])
        chunks = []
        with torch.no_grad():
            for i in range(0, n, self.batch_size):
                imgs = [frames[j] for j in range(i, min(n, i + self.batch_size))]
                inputs = self._processor(images=imgs, return_tensors="pt")
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                emb = self._model.get_image_features(**inputs)
                chunks.append(emb.detach().cpu().to(torch.float32).numpy())
        frame_embs = np.concatenate(chunks, axis=0)

        # Aggregate K-frame prefix dynamics
        prefix_embs = []
        mid_k = self.prefix_num_frames // 2
        for t in range(n):
            idx = sample_prefix_indices(t, self.prefix_num_frames)
            seq = frame_embs[idx]  # [K, D]
            summary = np.concatenate(
                [seq.mean(axis=0), seq[mid_k], seq[-1], seq[-1] - seq[0]],
                axis=-1,
            )
            prefix_embs.append(summary)
        return np.stack(prefix_embs, axis=0).astype(np.float32)

    def encode_episode_prefixes(
        self,
        exterior_rgb: np.ndarray,
        wrist_rgb: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        ext_feat = self._encode_frames(exterior_rgb)
        if self.camera_fusion == "both":
            w_arr = wrist_rgb if wrist_rgb is not None else np.zeros_like(exterior_rgb)
            wrist_feat = self._encode_frames(w_arr)
            return np.concatenate([ext_feat, wrist_feat], axis=-1).astype(np.float32)
        return ext_feat

    def encode_text(self, instruction: str) -> np.ndarray:
        import torch

        with torch.no_grad():
            inputs = self._processor(text=[str(instruction)], padding=True, truncation=True, return_tensors="pt")
            inputs = {k: v.to(self.device) for k, v in inputs.items()}
            emb = self._model.get_text_features(**inputs)
            return emb[0].detach().cpu().to(torch.float32).numpy()


# ---------------------------------------------------------------------------
# 3. Zero-Download Spatiotemporal Encoder (Offline / CPU Verification & Local Runs)
# ---------------------------------------------------------------------------

class LightweightDualTower(FrozenDualTowerEncoder):
    """Deterministic frozen visual-spatiotemporal + text foundation encoder requiring zero downloads.

    Extracts purely visual cues from RGB frames (8x8 spatial pyramid + RGB dominant-color centroids,
    spreads, and inter-color spatial distances, aggregated across the K-frame prefix trajectory
    via fixed orthogonal random projection) and encodes instructions via deterministic token+trigram
    semantic hashing. Never accesses privileged simulator state or frame indices.
    """

    def __init__(
        self,
        camera_fusion: str = "both",
        prefix_num_frames: int = 16,
        vis_proj_dim: int = 256,
        text_proj_dim: int = 192,
        seed: int = 202605,
    ) -> None:
        super().__init__(
            backbone_type="lightweight",
            camera_fusion=camera_fusion,
            prefix_num_frames=prefix_num_frames,
        )
        self._vis_dim = int(vis_proj_dim) * (2 if self.camera_fusion == "both" else 1)
        self._txt_dim = int(text_proj_dim)
        self._per_cam_proj_dim = int(vis_proj_dim)

        # Single-frame raw visual descriptor has 8*8*3 (192) + 21 color-moment features = 213 dims;
        # Prefix spatiotemporal summary stacks 5 temporal statistics -> 213 * 5 = 1065 dims.
        self._raw_frame_dim = 213
        self._raw_prefix_dim = self._raw_frame_dim * 5
        rng = np.random.default_rng(seed)
        mat = rng.standard_normal((self._raw_prefix_dim, self._per_cam_proj_dim)).astype(np.float32)
        q, _ = np.linalg.qr(mat)
        self._vis_proj = q[:, : self._per_cam_proj_dim].astype(np.float32)

        self._hash_buckets = 512
        tmat = rng.standard_normal((self._hash_buckets, self._txt_dim)).astype(np.float32)
        tq, _ = np.linalg.qr(tmat)
        self._txt_proj = tq[:, : self._txt_dim].astype(np.float32)

    @property
    def visual_dim(self) -> int:
        return self._vis_dim

    @property
    def text_dim(self) -> int:
        return self._txt_dim

    @property
    def signature(self) -> str:
        return f"lightweight:{self.camera_fusion}:K{self.prefix_num_frames}:V{self._vis_dim}:L{self._txt_dim}"

    def _extract_frame_descriptors(self, frames: np.ndarray) -> np.ndarray:
        """Vectorized per-frame visual feature extraction: `[T, H, W, 3] -> [T, 213]`."""
        arr = np.asarray(frames, dtype=np.float32) / 255.0
        t_len, h, w, _ = arr.shape

        # 1. 8x8x3 coarse spatial RGB grid via block averaging
        bh = max(1, h // 8)
        bw = max(1, w // 8)
        cropped = arr[:, : bh * 8, : bw * 8, :]
        grid = cropped.reshape(t_len, 8, bh, 8, bw, 3).mean(axis=(2, 4)).reshape(t_len, 192)

        # 2. Dominant RGB object centroids & pairwise visual proximity (red target, green goal, blue gripper)
        ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)[None, :, None]
        xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)[None, None, :]

        r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
        red_mask = np.clip(r - 0.5 * (g + b), 0.0, 1.0) + 1e-5
        green_mask = np.clip(g - 0.5 * (r + b), 0.0, 1.0) + 1e-5
        blue_mask = np.clip(b - 0.5 * (r + g), 0.0, 1.0) + 1e-5

        moments = []
        centroids = []
        for mask in (red_mask, green_mask, blue_mask):
            mass = mask.sum(axis=(1, 2))
            cx = (mask * xs).sum(axis=(1, 2)) / mass
            cy = (mask * ys).sum(axis=(1, 2)) / mass
            sx = np.sqrt(((mask * (xs - cx[:, None, None]) ** 2).sum(axis=(1, 2)) / mass) + 1e-6)
            sy = np.sqrt(((mask * (ys - cy[:, None, None]) ** 2).sum(axis=(1, 2)) / mass) + 1e-6)
            mean_mass = np.clip(mass / float(h * w), 0.0, 1.0)
            moments.append(np.stack([cx, cy, sx, sy, mean_mass], axis=-1))  # [T, 5]
            centroids.append(np.stack([cx, cy], axis=-1))

        # Pairwise distances & relative offsets among red/green/blue centroids (6 dims)
        rg_diff = centroids[0] - centroids[1]
        rb_diff = centroids[0] - centroids[2]
        gb_diff = centroids[1] - centroids[2]
        dists = np.stack(
            [
                np.linalg.norm(rg_diff, axis=-1),
                np.linalg.norm(rb_diff, axis=-1),
                np.linalg.norm(gb_diff, axis=-1),
                rg_diff[:, 0],
                rg_diff[:, 1],
                rb_diff[:, 1],
            ],
            axis=-1,
        )  # [T, 6]

        return np.concatenate([grid, *moments, dists], axis=-1).astype(np.float32)

    def _encode_camera_prefixes(self, frames: np.ndarray) -> np.ndarray:
        per_frame = self._extract_frame_descriptors(frames)  # [T, 213]
        n = int(per_frame.shape[0])
        k = self.prefix_num_frames
        mid1 = k // 3
        mid2 = (2 * k) // 3

        raw_prefixes = np.empty((n, self._raw_prefix_dim), dtype=np.float32)
        for t in range(n):
            idx = sample_prefix_indices(t, k)
            seq = per_frame[idx]  # [K, 213]
            raw_prefixes[t] = np.concatenate(
                [
                    seq.mean(axis=0),
                    seq[mid1],
                    seq[mid2],
                    seq[-1],
                    seq[-1] - seq[0],
                ],
                axis=-1,
            )
        return raw_prefixes @ self._vis_proj

    def encode_episode_prefixes(
        self,
        exterior_rgb: np.ndarray,
        wrist_rgb: Optional[np.ndarray] = None,
    ) -> np.ndarray:
        ext = self._encode_camera_prefixes(exterior_rgb)
        if self.camera_fusion == "both":
            w_arr = wrist_rgb if wrist_rgb is not None else np.zeros_like(exterior_rgb)
            wrist = self._encode_camera_prefixes(w_arr)
            return np.concatenate([ext, wrist], axis=-1).astype(np.float32)
        return ext.astype(np.float32)

    def encode_text(self, instruction: str) -> np.ndarray:
        text = re.sub(r"\s+", " ", str(instruction).strip().lower())
        tokens = re.findall(r"[a-z0-9]+", text)
        ngrams = list(tokens) + [text[i : i + 3] for i in range(max(1, len(text) - 2))]
        vec = np.zeros((self._hash_buckets,), dtype=np.float32)
        for ng in ngrams:
            digest = hashlib.md5(ng.encode("utf-8")).digest()
            bucket = int.from_bytes(digest[:4], "little") % self._hash_buckets
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            vec[bucket] += sign
        norm = float(np.linalg.norm(vec))
        if norm > 1e-8:
            vec /= norm
        return (vec @ self._txt_proj).astype(np.float32)


# ---------------------------------------------------------------------------
# Factory & On-Disk Prefix Feature Cache
# ---------------------------------------------------------------------------

def create_frozen_encoder(config: Optional[Dict[str, Any]] = None) -> FrozenDualTowerEncoder:
    """Instantiate the requested frozen dual-tower backbone (with graceful fallback if requested)."""
    b_cfg = (config or {}).get("backbone", config or {})
    b_type = str(b_cfg.get("type", "vjepa2_clip")).strip().lower()
    fusion = str(b_cfg.get("camera_fusion", "both"))
    k_frames = int(b_cfg.get("prefix_num_frames", 16))

    if b_type == "lightweight":
        return LightweightDualTower(camera_fusion=fusion, prefix_num_frames=k_frames)
    if b_type == "clip_only":
        return ClipOnlyDualTower(
            clip_model_id=str(b_cfg.get("clip_model_id", "openai/clip-vit-base-patch32")),
            camera_fusion=fusion,
            prefix_num_frames=k_frames,
        )
    if b_type == "vjepa2_clip":
        return VJEPA2ClipDualTower(
            vjepa2_model_id=str(b_cfg.get("vjepa2_model_id", "facebook/vjepa2-vitl-fpc64-256")),
            clip_model_id=str(b_cfg.get("clip_model_id", "openai/clip-vit-large-patch14")),
            camera_fusion=fusion,
            prefix_num_frames=k_frames,
        )
    raise ValueError(
        f"Unknown backbone type '{b_type}'. Expected 'vjepa2_clip', 'clip_only', or 'lightweight'."
    )


def extract_or_load_episode_features(
    encoder: FrozenDualTowerEncoder,
    episode_data: Dict[str, Any],
    source_path: Optional[Path | str] = None,
    cache_dir: Optional[Path | str] = None,
) -> Dict[str, np.ndarray]:
    """Return cached or freshly computed `{visual_prefixes: [T, D_v], text_embed: [D_l]}`."""
    cache_file: Optional[Path] = None
    if cache_dir is not None and source_path is not None:
        src = Path(source_path).resolve()
        mtime_ns = src.stat().st_mtime_ns if src.exists() else 0
        key_raw = f"{src}:{mtime_ns}:{encoder.signature}"
        digest = hashlib.sha256(key_raw.encode("utf-8")).hexdigest()[:24]
        cache_root = Path(cache_dir)
        cache_root.mkdir(parents=True, exist_ok=True)
        cache_file = cache_root / f"feat_{digest}.npz"
        if cache_file.is_file():
            loaded = np.load(cache_file, allow_pickle=False)
            return {
                "visual_prefixes": loaded["visual_prefixes"].astype(np.float32),
                "text_embed": loaded["text_embed"].astype(np.float32),
            }

    attrs = episode_data.get("attrs", {})
    instruction = str(attrs.get("instruction", attrs.get("task_id", "")))
    vis_pref = encoder.encode_episode_prefixes(
        exterior_rgb=episode_data["exterior_rgb"],
        wrist_rgb=episode_data.get("wrist_rgb"),
    )
    txt_emb = encoder.encode_text(instruction)

    if cache_file is not None:
        np.savez_compressed(cache_file, visual_prefixes=vis_pref, text_embed=txt_emb)

    return {
        "visual_prefixes": vis_pref,
        "text_embed": txt_emb,
    }
