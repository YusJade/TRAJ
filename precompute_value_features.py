#!/usr/bin/env python3
"""Precompute frozen V-JEPA2 + CLIP prefix features for the PAS-VF pipeline.

Run several shards concurrently; each shard loads the frozen encoders once and fills the
shared on-disk cache used by `traj train-value`, `traj infer-value`, and `traj vis-value`.
"""
import argparse
import sys
import time
from pathlib import Path

from traj.dataset.hdf5_io import load_episode_hdf5
from traj.dataset.slicer import discover_hdf5_files
from traj.value.encoders import create_frozen_encoder, extract_or_load_episode_features
from traj.value.trainer import load_pas_vf_config


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roots", nargs="+", required=True)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--backbone", default=None)
    args = ap.parse_args()

    shard, nshard = [int(x) for x in args.shard.split("/")]
    files = []
    for root in args.roots:
        files.extend(discover_hdf5_files(root))
    files = sorted(set(files), key=lambda p: str(p))[shard::nshard]
    if args.limit:
        files = files[: args.limit]
    print(f"[precompute] shard {shard}/{nshard} files={len(files)}", flush=True)

    cfg = load_pas_vf_config()
    if args.backbone:
        cfg.setdefault("backbone", {})["type"] = args.backbone
    cache_dir = cfg["backbone"].get("cache_dir", "./data/value_feature_cache")
    t0 = time.time()
    enc = create_frozen_encoder(cfg)
    print(f"[precompute] encoder ready {enc.signature} in {time.time()-t0:.1f}s", flush=True)
    for i, f in enumerate(files, 1):
        t1 = time.time()
        ep = load_episode_hdf5(f)
        extract_or_load_episode_features(enc, ep, source_path=f, cache_dir=cache_dir)
        print(f"[precompute] {i}/{len(files)} {f} {time.time()-t1:.1f}s", flush=True)
    print(f"[precompute] DONE shard {shard}/{nshard} in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
