#!/usr/bin/env python3
"""SmolVLA training script for RePO-VLA StackCube-v1 on RTX 3050 8 GB (PyTorch native).

Features:
  - Default `train_expert_only=True` (~100M trainable Action Expert + state_proj, ~5-6 GB VRAM)
  - Optional `--use-vlm-lora` (PEFT LoRA on SmolVLM2 + gradient checkpointing)
  - 9D State VCR value conditioning (`[q1..q7, gripper_pos, v_t]`)
  - Exponential Moving Average (`--ema-decay 0.99`) saved cleanly for deployment
  - `--benchmark-only` Stage 0 VRAM & sec/step check
  - Periodic subprocess fast-fail evaluation (`--eval-interval`) + `--early-stop-zero-step`
"""

from __future__ import annotations

import argparse
import copy
import io
import json
import math
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


class EMAModel:
    """Lightweight Exponential Moving Average tracker for trainable PyTorch parameters."""

    def __init__(self, model: Any, decay: float = 0.99) -> None:
        self.decay = float(decay)
        self.shadow: Dict[str, Any] = {}
        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.detach().clone().float()

    def update(self, model: Any) -> None:
        if self.decay <= 0.0:
            return
        d = self.decay
        for name, param in model.named_parameters():
            if name in self.shadow:
                self.shadow[name].mul_(d).add_(param.detach().float(), alpha=1.0 - d)

    def apply_to(self, model: Any) -> Dict[str, Any]:
        """Swap EMA weights into `model` and return backup of original weights."""
        backup: Dict[str, Any] = {}
        for name, param in model.named_parameters():
            if name in self.shadow:
                backup[name] = param.detach().clone()
                param.data.copy_(self.shadow[name].to(dtype=param.dtype, device=param.device))
        return backup

    def restore(self, model: Any, backup: Dict[str, Any]) -> None:
        for name, param in model.named_parameters():
            if name in backup:
                param.data.copy_(backup[name])


class SmolVLAShardDataset:
    """Lightweight PyTorch-compatible Dataset reading `export-lerobot --schema smolvla` shards."""

    def __init__(self, dataset_dir: Path | str, chunk_size: int = 50) -> None:
        self.root = Path(dataset_dir)
        self.chunk_size = max(1, int(chunk_size))
        info = json.loads((self.root / "meta" / "info.json").read_text(encoding="utf-8"))
        self.info = info
        self.stats = json.loads((self.root / "meta" / "stats.json").read_text(encoding="utf-8"))
        self.episodes_meta: List[Dict[str, Any]] = []
        with open(self.root / "meta" / "episodes.jsonl", "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.episodes_meta.append(json.loads(line))

        self.shard_files = sorted((self.root / "data" / "chunk-000").glob("episode_*.*"))
        if not self.shard_files:
            raise ValueError(f"No episode shard files found under {self.root / 'data' / 'chunk-000'}.")

        self._episodes: List[Dict[str, Any]] = []
        self._index_map: List[Tuple[int, int]] = []
        for ep_i, sp in enumerate(self.shard_files):
            ep_data = self._load_shard(sp, ep_i)
            self._episodes.append(ep_data)
            n = int(ep_data["state"].shape[0])
            for t in range(n):
                self._index_map.append((ep_i, t))

    def _load_shard(self, path: Path, ep_i: int) -> Dict[str, Any]:
        task_str = (
            self.episodes_meta[ep_i]["tasks"][0]
            if ep_i < len(self.episodes_meta) and self.episodes_meta[ep_i].get("tasks")
            else "Stack the red cube on the green cube."
        )
        if path.suffix == ".parquet":
            import pyarrow.parquet as pq  # type: ignore

            tbl = pq.read_table(path).to_pydict()
            return {
                "format": "parquet",
                "ext": tbl["observation.images.exterior"],
                "wrist": tbl["observation.images.wrist"],
                "state": np.asarray(tbl["observation.state"], dtype=np.float32),
                "action": np.asarray(tbl["action"], dtype=np.float32),
                "task": tbl["task"][0] if tbl.get("task") else task_str,
            }
        npz = np.load(path)
        return {
            "format": "npz",
            "ext": np.asarray(npz["exterior_image_1_left"], dtype=np.uint8),
            "wrist": np.asarray(npz["wrist_image_left"], dtype=np.uint8),
            "state": np.asarray(npz["state"], dtype=np.float32),
            "action": np.asarray(npz["actions"], dtype=np.float32),
            "task": task_str,
        }

    @staticmethod
    def _decode_img(entry: Any) -> np.ndarray:
        if isinstance(entry, dict) and "bytes" in entry:
            from PIL import Image

            arr = np.asarray(Image.open(io.BytesIO(entry["bytes"])).convert("RGB"), dtype=np.uint8)
        else:
            arr = np.asarray(entry, dtype=np.uint8)
        if arr.ndim == 3 and arr.shape[-1] == 3:
            arr = np.transpose(arr, (2, 0, 1))
        return (arr.astype(np.float32) / 255.0).clip(0.0, 1.0)

    def __len__(self) -> int:
        return len(self._index_map)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        ep_i, t = self._index_map[idx]
        ep = self._episodes[ep_i]
        n = int(ep["state"].shape[0])
        end_t = min(n, t + self.chunk_size)
        valid_act = ep["action"][t:end_t]
        pad_len = self.chunk_size - int(valid_act.shape[0])
        if pad_len > 0:
            pad_act = np.repeat(valid_act[-1:], pad_len, axis=0)
            act_chunk = np.concatenate([valid_act, pad_act], axis=0)
            is_pad = np.concatenate(
                [np.zeros(valid_act.shape[0], dtype=np.bool_), np.ones(pad_len, dtype=np.bool_)]
            )
        else:
            act_chunk = valid_act
            is_pad = np.zeros(self.chunk_size, dtype=np.bool_)

        return {
            "observation.images.exterior": self._decode_img(ep["ext"][t]),
            "observation.images.wrist": self._decode_img(ep["wrist"][t]),
            "observation.state": ep["state"][t].copy(),
            "action": act_chunk.astype(np.float32),
            "action_is_pad": is_pad,
            "task": ep["task"],
        }


def _import_smolvla() -> Tuple[Any, Any]:
    for base in ("lerobot.policies.smolvla", "lerobot.common.policies.smolvla"):
        try:
            m_cfg = __import__(f"{base}.configuration_smolvla", fromlist=["SmolVLAConfig"])
            m_pol = __import__(f"{base}.modeling_smolvla", fromlist=["SmolVLAPolicy"])
            return getattr(m_cfg, "SmolVLAConfig"), getattr(m_pol, "SmolVLAPolicy")
        except ImportError:
            continue
    raise ImportError("SmolVLA not found. Install with `pip install 'lerobot[smolvla]'`.")


def _apply_optional_vlm_lora(policy: Any, lora_r: int, lora_alpha: int) -> int:
    """Attach PEFT LoRA adapters to SmolVLM2 backbone & enable gradient checkpointing."""
    from peft import LoraConfig, get_peft_model  # type: ignore

    vlm = getattr(getattr(policy, "model", policy), "vlm_with_expert", None)
    target_mod = getattr(vlm, "vlm", None) if vlm is not None else None
    if target_mod is None:
        raise RuntimeError("Could not locate `model.vlm_with_expert.vlm` to attach VLM LoRA.")
    if hasattr(target_mod, "gradient_checkpointing_enable"):
        target_mod.gradient_checkpointing_enable()
    lora_cfg = LoraConfig(
        r=int(lora_r),
        lora_alpha=int(lora_alpha),
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
    )
    vlm.vlm = get_peft_model(target_mod, lora_cfg)
    return sum(p.numel() for p in vlm.vlm.parameters() if p.requires_grad)


def _run_subprocess_eval(
    ckpt_dir: Path,
    eval_out: Path,
    step: int,
    episodes: int,
    action_horizon_exec: int,
    sim_backend: str,
) -> Dict[str, Any]:
    """Run eval in a fresh subprocess so RTX 3050 8 GB VRAM is cleanly separated."""
    cmd = [
        sys.executable,
        "-m",
        "traj.cli",
        "eval",
        "--task",
        "StackCube-v1",
        "--split",
        "eval",
        "--episodes",
        str(episodes),
        "--policy-backend",
        "smolvla",
        "--checkpoint-dir",
        str(ckpt_dir),
        "--action-horizon-exec",
        str(action_horizon_exec),
        "--value-token",
        "1.0",
        "--seed-start",
        "5000",
        "--sim-backend",
        sim_backend,
        "--output-root",
        str(eval_out),
        "--no-video",
        "--no-trajectories",
        "--run-tag",
        f"step_{step:06d}",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        return {"step": step, "error": proc.stderr[-500:], "success_rate": -1.0}
    try:
        summary = json.loads(proc.stdout.strip().splitlines()[-1] if proc.stdout.strip().startswith("{") else proc.stdout)
    except Exception:
        summary_file = eval_out / "StackCube-v1" / "smolvla_local" / "nominal" / f"step_{step:06d}" / "eval_summary.json"
        summary = json.loads(summary_file.read_text(encoding="utf-8")) if summary_file.exists() else {"success_rate": -1.0}
    summary["step"] = step
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train SmolVLA on TRAJ StackCube-v1 (RTX 3050 8GB).")
    p.add_argument("--dataset-dir", required=True, help="Exported LeRobot smolvla dataset directory")
    p.add_argument("--output-dir", required=True, help="Checkpoint & logs output directory")
    p.add_argument("--pretrained", default="lerobot/smolvla_base", help="Base HuggingFace/local model ID")
    p.add_argument("--init-from", default=None, help="Optional Stage I checkpoint for Stage II VCR warm-start")
    p.add_argument("--steps", type=int, default=4000, help="Total optimizer update steps (default 4000)")
    p.add_argument("--batch-size", type=int, default=8, help="Micro-batch size (default 8 for 8GB VRAM)")
    p.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps (default 4 -> eff batch 32)")
    p.add_argument("--lr", type=float, default=1e-4, help="Peak learning rate (default 1e-4 for RAI, 5e-5 for VCR)")
    p.add_argument("--warmup-steps", type=int, default=300)
    p.add_argument("--ema-decay", type=float, default=0.99, help="EMA decay (0 disables EMA)")
    p.add_argument("--chunk-size", type=int, default=50)
    p.add_argument("--action-horizon-exec", type=int, default=8)
    p.add_argument("--num-workers", type=int, default=2)
    p.add_argument("--use-vlm-lora", action="store_true", help="Optional: attach LoRA to SmolVLM2 + grad checkpointing")
    p.add_argument("--lora-r", type=int, default=8)
    p.add_argument("--lora-alpha", type=int, default=16)
    p.add_argument("--save-interval", type=int, default=1000)
    p.add_argument("--eval-interval", type=int, default=1000, help="Fast-fail nominal eval interval (0 disables)")
    p.add_argument("--eval-episodes", type=int, default=10)
    p.add_argument("--early-stop-zero-step", type=int, default=2000, help="Stop if 0%% success at this step (0 disables)")
    p.add_argument("--sim-backend", default="auto", choices=["auto", "maniskill", "mock"])
    p.add_argument("--benchmark-only", action="store_true", help="Run 20 steps to report VRAM & sec/step then exit")
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    import torch
    from torch.utils.data import DataLoader

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    use_bf16 = device == "cuda" and torch.cuda.is_bf16_supported()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ds = SmolVLAShardDataset(args.dataset_dir, chunk_size=args.chunk_size)
    loader = DataLoader(
        ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=(device == "cuda"),
        drop_last=True,
    )

    SmolVLAConfig, SmolVLAPolicy = _import_smolvla()
    from lerobot.configs.policies import PreTrainedConfig

    load_path = args.init_from or args.pretrained
    config = PreTrainedConfig.from_pretrained(load_path)
    if not isinstance(config, SmolVLAConfig):
        raise TypeError(f"Expected a SmolVLAConfig at {load_path}, got {type(config)}")
    import os

    vlm_dir = os.environ.get("SMOLVLM2_MODEL_DIR")
    if vlm_dir and os.path.isdir(vlm_dir) and hasattr(config, "vlm_model_name"):
        config.vlm_model_name = vlm_dir
    from lerobot.datasets.utils import dataset_to_policy_features

    policy_features = dataset_to_policy_features(ds.info["features"])
    config.input_features = {k: v for k, v in policy_features.items() if k != "action"}
    config.output_features = {k: v for k, v in policy_features.items() if k == "action"}
    config.freeze_vision_encoder = True
    # Keep the VLM frozen; optional PEFT LoRA adds trainable adapters on top.
    config.train_expert_only = True
    if hasattr(config, "device"):
        config.device = device
    policy = SmolVLAPolicy.from_pretrained(load_path, config=config)
    tokenizer = None
    try:
        tokenizer = policy.model.vlm_with_expert.processor.tokenizer
    except Exception:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(config.vlm_model_name)
    max_lang_len = int(getattr(config, "tokenizer_max_length", 48) or 48)
    lang_padding = str(getattr(config, "pad_language_to", "max_length") or "max_length")

    def _normalize_training_batch(batch: Dict[str, Any]) -> Dict[str, Any]:
        state_stats = ds.stats["observation.state"]
        action_stats = ds.stats["action"]
        mean_s = torch.tensor(state_stats["mean"], dtype=torch.float32, device=device)
        std_s = torch.tensor(state_stats["std"], dtype=torch.float32, device=device).clamp_min(1e-6)
        mean_a = torch.tensor(action_stats["mean"], dtype=torch.float32, device=device)
        std_a = torch.tensor(action_stats["std"], dtype=torch.float32, device=device).clamp_min(1e-6)
        batch["observation.state"] = (batch["observation.state"] - mean_s) / std_s
        batch["action"] = (batch["action"] - mean_a) / std_a
        tasks = batch.get("task", [])
        if isinstance(tasks, str):
            tasks = [tasks]
        tasks = [t if str(t).endswith("\n") else f"{t}\n" for t in tasks]
        tok = tokenizer(
            tasks,
            max_length=max_lang_len,
            truncation=True,
            padding=lang_padding,
            padding_side="right",
            return_tensors="pt",
        )
        batch["observation.language.tokens"] = tok["input_ids"].to(device)
        batch["observation.language.attention_mask"] = tok["attention_mask"].to(device).to(torch.bool)
        if "action_is_pad" in batch:
            batch["actions_id_pad"] = batch["action_is_pad"].to(device)
            batch["pad.time.action"] = batch["action_is_pad"].to(device)
        return batch

    if args.use_vlm_lora:
        lora_params = _apply_optional_vlm_lora(policy, args.lora_r, args.lora_alpha)
        print(f"[train_smolvla] Attached VLM LoRA: {lora_params:,} trainable LoRA params")

    policy.to(device)
    policy.train()

    trainable = [p for p in policy.parameters() if p.requires_grad]
    total_params = sum(p.numel() for p in policy.parameters())
    train_params = sum(p.numel() for p in trainable)
    print(f"[train_smolvla] device={device} bf16={use_bf16} total={total_params:,} trainable={train_params:,}")

    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-2)
    ema = EMAModel(policy, decay=args.ema_decay) if args.ema_decay > 0 else None

    def _lr_lambda(step: int) -> float:
        if step < args.warmup_steps:
            return float(step + 1) / float(max(1, args.warmup_steps))
        prog = float(step - args.warmup_steps) / float(max(1, args.steps - args.warmup_steps))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, prog)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    max_steps = 20 if args.benchmark_only else args.steps
    data_iter = iter(loader)
    t_start = time.time()
    eval_history: List[Dict[str, Any]] = []

    for step in range(1, max_steps + 1):
        optimizer.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(args.grad_accum):
            try:
                batch = next(data_iter)
            except StopIteration:
                data_iter = iter(loader)
                batch = next(data_iter)
            for k, v in list(batch.items()):
                if torch.is_tensor(v):
                    batch[k] = v.to(device, non_blocking=True)
            batch = _normalize_training_batch(batch)
            ctx = torch.autocast(device_type="cuda", dtype=torch.bfloat16) if use_bf16 else torch.enable_grad()
            with ctx:
                out = policy.forward(batch)
                loss = out[0] if isinstance(out, tuple) else (out["loss"] if isinstance(out, dict) else out)
                loss = loss / float(args.grad_accum)
            loss.backward()
            step_loss += float(loss.detach().item())

        torch.nn.utils.clip_grad_norm_(trainable, 1.0)
        optimizer.step()
        scheduler.step()
        if ema is not None:
            ema.update(policy)

        if step % 50 == 0 or step == 1 or step == max_steps:
            elapsed = time.time() - t_start
            vram_gb = (torch.cuda.max_memory_allocated() / (1024**3)) if device == "cuda" else 0.0
            print(
                f"Step {step:5d}/{max_steps} | loss={step_loss:.5f} | lr={scheduler.get_last_lr()[0]:.2e} "
                f"| sec/step={elapsed / step:.2f} | peak_vram={vram_gb:.2f} GiB",
                flush=True,
            )

        if args.benchmark_only:
            continue

        if step % args.save_interval == 0 or step == max_steps:
            ckpt_dir = out_dir / f"step_{step:06d}"
            ckpt_dir.mkdir(parents=True, exist_ok=True)
            backup = ema.apply_to(policy) if ema is not None else None
            policy.save_pretrained(ckpt_dir)
            (ckpt_dir / "smolvla_norm_stats.json").write_text(
                json.dumps(ds.stats, indent=2), encoding="utf-8"
            )
            if ema is not None and backup is not None:
                ema.restore(policy, backup)
            print(f"[train_smolvla] Saved EMA checkpoint -> {ckpt_dir}", flush=True)

            if args.eval_interval > 0 and step % args.eval_interval == 0:
                if device == "cuda":
                    torch.cuda.empty_cache()
                ev = _run_subprocess_eval(
                    ckpt_dir=ckpt_dir,
                    eval_out=out_dir / "evals",
                    step=step,
                    episodes=args.eval_episodes,
                    action_horizon_exec=args.action_horizon_exec,
                    sim_backend=args.sim_backend,
                )
                eval_history.append(ev)
                (out_dir / "eval_history.json").write_text(json.dumps(eval_history, indent=2), encoding="utf-8")
                print(f"[train_smolvla] Eval @step {step}: success_rate={ev.get('success_rate')}", flush=True)
                if (
                    args.early_stop_zero_step > 0
                    and step >= args.early_stop_zero_step
                    and float(ev.get("success_rate", 0.0)) == 0.0
                ):
                    print(
                        f"[train_smolvla] Early-stop triggered at step {step}: 0% nominal success. "
                        "Inspect gripper predictions / normalization before spending more compute.",
                        flush=True,
                    )
                    break

    if args.benchmark_only:
        vram_gb = (torch.cuda.max_memory_allocated() / (1024**3)) if device == "cuda" else 0.0
        bench = {
            "steps": max_steps,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "effective_batch": args.batch_size * args.grad_accum,
            "use_vlm_lora": args.use_vlm_lora,
            "ema_decay": args.ema_decay,
            "sec_per_step": round((time.time() - t_start) / max_steps, 3),
            "peak_vram_gib": round(vram_gb, 3),
        }
        (out_dir / "benchmark.json").write_text(json.dumps(bench, indent=2), encoding="utf-8")
        print(json.dumps(bench, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
