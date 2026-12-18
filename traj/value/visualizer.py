"""Visualization suite for RePO-VLA PAS-VF:
1. Synchronized Rollout Video + Animated Value Curve (`render_rollout_value_video`)
2. Paper Fig. 4 Keyframe-Strip + Shaded Value Landscape Static Plot (`render_fig4_episode_plot`)
3. Multi-Episode Comparison Plot (`render_multi_episode_comparison`)
"""

from __future__ import annotations

import io
from pathlib import Path
import shutil
import subprocess
import tempfile
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np


PHASE_PALETTE: Dict[str, Tuple[str, str]] = {
    # stage_group -> (fill_hex, border_hex)
    "normal": ("#DCEFE2", "#2E7D32"),
    "error": ("#FADBD8", "#C62828"),
    "failure": ("#FADBD8", "#C62828"),
    "recovery": ("#D6EAF8", "#1565C0"),
}


def classify_frame_stage(
    frame_idx: int,
    num_frames: int,
    ep_data: Dict[str, Any],
) -> str:
    """Classify frame into high-level visual stage: `'normal'`, `'error'`, `'recovery'`, or `'failure'`."""
    attrs = ep_data.get("attrs", {})
    cat = str(attrs.get("category", "")).lower()
    rec_start = int(attrs.get("recovery_start_frame", -1))
    err_onset = int(attrs.get("error_onset_frame", -1))
    contains_rec = bool(attrs.get("contains_recovery", False))
    contains_pert = bool(attrs.get("contains_perturbation", False))

    if cat == "rollout_fail" or cat == "failure_prefix":
        # Early approach (~first 35%) shown as normal approach prior, late drift as failure (matching Fig. 4b)
        cutoff = max(1, int(round(num_frames * 0.35))) if cat == "rollout_fail" else 0
        return "normal" if frame_idx < cutoff else "failure"

    if contains_rec and rec_start >= 0:
        if contains_pert and err_onset >= 0:
            if frame_idx < err_onset:
                return "normal"
            if frame_idx < rec_start:
                return "error"
            return "recovery"
        return "error" if frame_idx < rec_start else "recovery"

    phases = ep_data.get("phase", [])
    if frame_idx < len(phases):
        p = str(phases[frame_idx]).lower()
        if p.startswith("recovery"):
            return "recovery"
        if p.startswith("error"):
            return "error"
    return "normal"


def extract_stage_spans(ep_data: Dict[str, Any]) -> List[Tuple[int, int, str]]:
    """Group frame stages into contiguous `[(start_idx, end_idx_inclusive, stage_name)]` spans."""
    n = int(ep_data["qpos"].shape[0])
    if n == 0:
        return []
    labels = [classify_frame_stage(t, n, ep_data) for t in range(n)]
    spans: List[Tuple[int, int, str]] = []
    cur_start = 0
    cur_lab = labels[0]
    for t in range(1, n):
        if labels[t] != cur_lab:
            spans.append((cur_start, t - 1, cur_lab))
            cur_start = t
            cur_lab = labels[t]
    spans.append((cur_start, n - 1, cur_lab))
    return spans


def _resolve_curves(
    ep_data: Dict[str, Any],
    inference_result: Optional[Dict[str, Any]] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    if inference_result is not None:
        prog = np.asarray(inference_result["pas_vf_progress"], dtype=np.float32)
        vcr = np.asarray(inference_result["vcr_value_label"], dtype=np.float32)
        return prog, vcr
    vcr = np.asarray(ep_data["value_label"], dtype=np.float32)
    prog = (
        np.asarray(ep_data["pas_vf_progress"], dtype=np.float32)
        if "pas_vf_progress" in ep_data
        else vcr.copy()
    )
    return prog, vcr


def render_fig4_episode_plot(
    ep_data: Dict[str, Any],
    output_path: Path | str,
    inference_result: Optional[Dict[str, Any]] = None,
    num_keyframes: int = 8,
    show_vcr_label: bool = True,
    dpi: int = 160,
) -> Path:
    """Render RePO-VLA Figure 4 style keyframe filmstrip + shaded progress landscape static figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.gridspec import GridSpec

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    prog, vcr = _resolve_curves(ep_data, inference_result)
    ext_rgb = np.asarray(ep_data["exterior_rgb"], dtype=np.uint8)
    attrs = ep_data.get("attrs", {})
    n_frames = int(prog.shape[0])
    k = min(max(3, int(num_keyframes)), n_frames)
    kf_indices = np.round(np.linspace(0, n_frames - 1, k)).astype(int)
    spans = extract_stage_spans(ep_data)

    fig = plt.figure(figsize=(13.5, 6.2), dpi=dpi, facecolor="white")
    gs = GridSpec(2, k, height_ratios=[1.05, 1.85], hspace=0.30, wspace=0.08, figure=fig)

    task_id = attrs.get("task_id", "Task")
    cat = attrs.get("category", "episode")
    seed = attrs.get("seed", -1)
    pert = attrs.get("perturbation_type", "")
    pert_tag = f" | Perturbation: {pert}" if pert else ""
    fig.suptitle(
        f"PAS-VF Value Landscape — {task_id} ({cat}, seed={seed}{pert_tag})",
        fontsize=13,
        fontweight="bold",
        y=0.97,
    )

    # Top row: Keyframe filmstrip framed by stage color
    for col, f_idx in enumerate(kf_indices):
        ax_img = fig.add_subplot(gs[0, col])
        ax_img.imshow(ext_rgb[f_idx])
        stage = classify_frame_stage(int(f_idx), n_frames, ep_data)
        _, border_hex = PHASE_PALETTE.get(stage, ("#EEEEEE", "#555555"))
        ax_img.set_xticks([])
        ax_img.set_yticks([])
        for spine in ax_img.spines.values():
            spine.set_edgecolor(border_hex)
            spine.set_linewidth(3.0)
        ax_img.set_title(f"t={f_idx + 1}\n[{stage}]", fontsize=8.5, color=border_hex, fontweight="bold", pad=4)

    # Bottom row: Shaded value curve
    ax = fig.add_subplot(gs[1, :])
    xs = np.arange(1, n_frames + 1, dtype=np.float32)

    for s_lo, s_hi, stage in spans:
        fill_hex, border_hex = PHASE_PALETTE.get(stage, ("#F2F2F2", "#666666"))
        x0 = max(1.0, float(s_lo + 1) - 0.5)
        x1 = min(float(n_frames) + 0.5, float(s_hi + 1) + 0.5)
        ax.axvspan(x0, x1, color=fill_hex, alpha=0.65, zorder=1)
        if (s_hi - s_lo + 1) >= max(3, n_frames // 14):
            ax.text(
                0.5 * (x0 + x1),
                1.025,
                stage.upper(),
                ha="center",
                va="bottom",
                fontsize=8.5,
                fontweight="bold",
                color=border_hex,
            )

    rec_start = int(attrs.get("recovery_start_frame", -1))
    if bool(attrs.get("contains_recovery", False)) and 0 < rec_start < n_frames:
        ax.axvline(rec_start + 1, color="#1565C0", linestyle="--", linewidth=1.6, zorder=3, label=f"Split t_rec={rec_start}")

    err_onset = int(attrs.get("error_onset_frame", -1))
    if bool(attrs.get("contains_perturbation", False)) and 0 < err_onset < n_frames:
        ax.axvline(err_onset + 1, color="#C62828", linestyle=":", linewidth=1.5, zorder=3, label=f"Error onset={err_onset}")

    ax.plot(xs, prog, color="#1B4F9C", linewidth=2.6, zorder=4, label="PAS-VF Semantic Progress V(τ_0:t)")
    if show_vcr_label:
        ax.plot(
            xs,
            vcr,
            color="#E67E22",
            linewidth=1.8,
            linestyle="--",
            alpha=0.9,
            zorder=4,
            label="VCR Hindsight Label v̂_t",
        )

    ax.set_xlim(0.5, float(n_frames) + 0.5)
    ax.set_ylim(-0.04, 1.10)
    ax.set_xlabel("Time (Frame)", fontsize=10.5)
    ax.set_ylabel("Estimated Value / Progress", fontsize=10.5)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4, zorder=0)
    ax.legend(loc="lower right", frameon=True, facecolor="white", framealpha=0.9, fontsize=9)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.savefig(out_path, bbox_inches="tight", dpi=dpi)
    plt.close(fig)
    return out_path


def render_multi_episode_comparison(
    episodes_with_results: Sequence[Tuple[Dict[str, Any], Optional[Dict[str, Any]], str]],
    output_path: Path | str,
    title: str = "PAS-VF Progress Landscape Comparison (Success vs. Recovery vs. Pure Failure)",
    dpi: int = 160,
) -> Path:
    """Plot multiple trajectories (e.g. success, failure-recovery, pure failure) over normalized time."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(13.0, 4.6), dpi=dpi, facecolor="white")
    colors = ["#2E7D32", "#1565C0", "#C62828", "#8E44AD", "#D35400"]

    for idx, (ep_data, inf_res, label) in enumerate(episodes_with_results):
        prog, vcr = _resolve_curves(ep_data, inf_res)
        xs_norm = np.linspace(0.0, 1.0, len(prog))
        c = colors[idx % len(colors)]
        axes[0].plot(xs_norm, prog, linewidth=2.3, color=c, label=label)
        axes[1].plot(xs_norm, vcr, linewidth=2.1, linestyle="-", color=c, label=label)

    axes[0].plot([0.0, 1.0], [0.0, 1.0], linestyle=":", color="#888888", linewidth=1.2, label="Ideal y = t/T")
    axes[0].set_title("PAS-VF Semantic Progress V(τ_0:t)", fontsize=11, fontweight="bold")
    axes[0].set_xlabel("Normalized Episode Time (t / T)")
    axes[0].set_ylabel("Semantic Progress V(τ_0:t)")
    axes[0].set_ylim(-0.04, 1.06)
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend(fontsize=8.5, loc="lower right")

    axes[1].set_title("VCR Hindsight Value Labels v̂_t", fontsize=11, fontweight="bold")
    axes[1].set_xlabel("Normalized Episode Time (t / T)")
    axes[1].set_ylabel("VCR Value Token Target v̂_t")
    axes[1].set_ylim(-0.04, 1.06)
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend(fontsize=8.5, loc="best")

    fig.suptitle(title, fontsize=12.5, fontweight="bold", y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", dpi=dpi)
    plt.close(fig)
    return out_path


def _write_video_frames(frames: List[np.ndarray], out_path: Path, fps: int = 20) -> Path:
    """Write RGB frames to MP4 using imageio/cv2/ffmpeg CLI, falling back to animated GIF if codecs absent."""
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # 1. Try system ffmpeg CLI directly (fastest & universally playable H.264/MPEG4 MP4)
    ffmpeg_bin = shutil.which("ffmpeg")
    if ffmpeg_bin and out_path.suffix.lower() == ".mp4":
        try:
            from PIL import Image

            with tempfile.TemporaryDirectory() as tmpdir:
                tdir = Path(tmpdir)
                for idx, frm in enumerate(frames):
                    Image.fromarray(frm).save(tdir / f"f_{idx:05d}.png")
                cmd = [
                    ffmpeg_bin,
                    "-y",
                    "-framerate",
                    str(int(fps)),
                    "-i",
                    str(tdir / "f_%05d.png"),
                    "-c:v",
                    "libx264",
                    "-pix_fmt",
                    "yuv420p",
                    "-loglevel",
                    "error",
                    str(out_path),
                ]
                res = subprocess.run(cmd, check=False)
                if res.returncode == 0 and out_path.is_file() and out_path.stat().st_size > 0:
                    return out_path
        except Exception:
            pass

    # 2. Try imageio v2
    try:
        import imageio.v2 as iio  # type: ignore

        iio.mimsave(str(out_path), frames, fps=fps)
        if out_path.is_file() and out_path.stat().st_size > 0:
            return out_path
    except Exception:
        pass

    # 3. Try OpenCV VideoWriter
    try:
        import cv2  # type: ignore

        h, w = frames[0].shape[0], frames[0].shape[1]
        writer = cv2.VideoWriter(str(out_path), cv2.VideoWriter_fourcc(*"mp4v"), float(fps), (w, h))
        if writer.isOpened():
            for frm in frames:
                writer.write(cv2.cvtColor(frm, cv2.COLOR_RGB2BGR))
            writer.release()
            if out_path.is_file() and out_path.stat().st_size > 0:
                return out_path
    except Exception:
        pass

    # 4. Pure-Pillow animated GIF fallback if no MP4 codec is installed on host
    from PIL import Image

    gif_path = out_path.with_suffix(".gif")
    pil_frames = [Image.fromarray(f) for f in frames]
    duration_ms = max(20, int(round(1000.0 / max(1, fps))))
    pil_frames[0].save(
        gif_path,
        save_all=True,
        append_images=pil_frames[1:],
        duration=duration_ms,
        loop=0,
    )
    return gif_path


def render_rollout_value_video(
    ep_data: Dict[str, Any],
    output_path: Path | str,
    inference_result: Optional[Dict[str, Any]] = None,
    fps: int = 20,
    show_vcr_label: bool = True,
) -> Path:
    """Render synchronized Rollout Video (Exterior + Wrist cameras + HUD) + Animated Value Curve.

    Pre-renders the Matplotlib chart canvas & pixel coordinate mapping once, then composites
    each timestep's progressive value curve, cursor dot, and dual-camera views in milliseconds.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from PIL import Image, ImageDraw

    prog, vcr = _resolve_curves(ep_data, inference_result)
    ext_rgb = np.asarray(ep_data["exterior_rgb"], dtype=np.uint8)
    wrist_rgb = np.asarray(ep_data["wrist_rgb"], dtype=np.uint8)
    attrs = ep_data.get("attrs", {})
    n_frames = int(prog.shape[0])
    spans = extract_stage_spans(ep_data)

    # Canvas geometry: width = 640 (two 320x240 camera views side-by-side), header = 44, chart = 256 -> 640x540
    cam_w, cam_h = 320, 240
    canvas_w = cam_w * 2
    header_h = 44
    chart_h = 256
    canvas_h = header_h + cam_h + chart_h

    # Pre-render static Matplotlib chart background (640 x 256 px at 100 dpi)
    dpi = 100
    fig = plt.figure(figsize=(canvas_w / dpi, chart_h / dpi), dpi=dpi, facecolor="white")
    ax = fig.add_axes([0.10, 0.20, 0.86, 0.68])

    xs = np.arange(1, n_frames + 1, dtype=np.float32)
    for s_lo, s_hi, stage in spans:
        fill_hex, border_hex = PHASE_PALETTE.get(stage, ("#F2F2F2", "#666666"))
        x0 = max(1.0, float(s_lo + 1) - 0.5)
        x1 = min(float(n_frames) + 0.5, float(s_hi + 1) + 0.5)
        ax.axvspan(x0, x1, color=fill_hex, alpha=0.62, zorder=1)
        if (s_hi - s_lo + 1) >= max(3, n_frames // 12):
            ax.text(
                0.5 * (x0 + x1),
                1.02,
                stage.upper(),
                ha="center",
                va="bottom",
                fontsize=7.5,
                fontweight="bold",
                color=border_hex,
            )

    rec_start = int(attrs.get("recovery_start_frame", -1))
    if bool(attrs.get("contains_recovery", False)) and 0 < rec_start < n_frames:
        ax.axvline(rec_start + 1, color="#1565C0", linestyle="--", linewidth=1.3, zorder=2)

    # Faint ghost trace of full trajectory for visual reference
    ax.plot(xs, prog, color="#CBD5E1", linewidth=1.4, zorder=2, label="PAS-VF V(τ_0:t)")
    if show_vcr_label:
        ax.plot(xs, vcr, color="#FDEBD0", linewidth=1.2, linestyle="--", zorder=2, label="VCR v̂_t")

    ax.set_xlim(0.5, float(n_frames) + 0.5)
    ax.set_ylim(-0.05, 1.12)
    ax.set_xlabel("Frame t", fontsize=8.5, labelpad=2)
    ax.set_ylabel("Value", fontsize=8.5, labelpad=2)
    ax.tick_params(labelsize=7.5)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.canvas.draw()
    rgba = np.asarray(fig.canvas.buffer_rgba(), dtype=np.uint8)
    base_chart_rgb = rgba[:, :, :3].copy()

    # Map data coordinates (t, value) -> image pixel coordinates (px, py) on `base_chart_rgb`
    prog_pts_disp = ax.transData.transform(np.column_stack([xs, prog]))
    vcr_pts_disp = ax.transData.transform(np.column_stack([xs, vcr]))
    y_bot_disp = ax.transData.transform([[1.0, -0.05]])[0, 1]
    y_top_disp = ax.transData.transform([[1.0, 1.05]])[0, 1]
    plt.close(fig)

    # Matplotlib display Y has origin at bottom; image pixel Y has origin at top
    prog_px = [(float(pt[0]), float(chart_h - pt[1])) for pt in prog_pts_disp]
    vcr_px = [(float(pt[0]), float(chart_h - pt[1])) for pt in vcr_pts_disp]
    py_top = float(chart_h - y_top_disp)
    py_bot = float(chart_h - y_bot_disp)

    task_id = str(attrs.get("task_id", "Task"))
    seed = int(attrs.get("seed", -1))
    cat = str(attrs.get("category", ""))

    badge_rgb_map = {
        "normal": (46, 125, 50),
        "error": (198, 40, 40),
        "failure": (198, 40, 40),
        "recovery": (21, 101, 192),
    }

    video_frames: List[np.ndarray] = []
    for t in range(n_frames):
        canvas = Image.new("RGB", (canvas_w, canvas_h), (18, 23, 33))
        draw = ImageDraw.Draw(canvas)

        stage = classify_frame_stage(t, n_frames, ep_data)
        b_col = badge_rgb_map.get(stage, (80, 80, 80))

        # Top HUD bar
        hud_left = f" {task_id} | seed={seed} ({cat}) | Frame {t + 1}/{n_frames}"
        hud_right = f"PAS-VF: {prog[t]:.3f}   VCR v_hat: {vcr[t]:.3f} "
        draw.text((10, 14), hud_left, fill=(240, 244, 248))
        draw.rounded_rectangle([355, 9, 442, 34], radius=5, fill=b_col)
        draw.text((365, 14), stage.upper(), fill=(255, 255, 255))
        draw.text((454, 14), hud_right, fill=(147, 197, 253))

        # Dual camera views
        ext_pil = Image.fromarray(ext_rgb[t]).resize((cam_w, cam_h), Image.BILINEAR)
        wrist_pil = Image.fromarray(wrist_rgb[t]).resize((cam_w, cam_h), Image.BILINEAR)
        canvas.paste(ext_pil, (0, header_h))
        canvas.paste(wrist_pil, (cam_w, header_h))

        draw.rectangle([4, header_h + 4, 118, header_h + 22], fill=(15, 23, 42))
        draw.text((8, header_h + 7), "Exterior Camera", fill=(226, 232, 240))
        draw.rectangle([cam_w + 4, header_h + 4, cam_w + 104, header_h + 22], fill=(15, 23, 42))
        draw.text((cam_w + 8, header_h + 7), "Wrist Camera", fill=(226, 232, 240))

        # Animated chart region
        chart_img = Image.fromarray(base_chart_rgb.copy())
        c_draw = ImageDraw.Draw(chart_img)

        cur_x, cur_y = prog_px[t]
        c_draw.line([(cur_x, py_top), (cur_x, py_bot)], fill=(148, 163, 184), width=1)

        if show_vcr_label and t >= 1:
            c_draw.line(vcr_px[: t + 1], fill=(230, 126, 34), width=2)
        if t >= 1:
            c_draw.line(prog_px[: t + 1], fill=(27, 79, 156), width=3)

        if show_vcr_label:
            vx, vy = vcr_px[t]
            c_draw.ellipse([vx - 3, vy - 3, vx + 3, vy + 3], fill=(230, 126, 34))
        c_draw.ellipse([cur_x - 5, cur_y - 5, cur_x + 5, cur_y + 5], fill=(27, 79, 156), outline=(255, 255, 255), width=2)

        canvas.paste(chart_img, (0, header_h + cam_h))
        video_frames.append(np.asarray(canvas, dtype=np.uint8))

    return _write_video_frames(video_frames, Path(output_path), fps=fps)
