"""Tests for default relaxed seed handling and optional strict (`TRAJ_STRICT_SEEDS=1`) bounds."""

import pytest

from traj.core.seed_manager import (
    EVAL_SEED_RANGE,
    TRAIN_SEED_RANGE,
    SeedManager,
    SeedOutOfRangeError,
    validate_seed,
)
from traj.envs import create_env


def test_default_relaxed_seeds(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("TRAJ_STRICT_SEEDS", raising=False)
    assert TRAIN_SEED_RANGE == (3000, 4000)
    assert EVAL_SEED_RANGE == (5000, 6000)

    # Any non-negative integer seed is allowed by default
    for s in (0, 42, 2999, 3000, 4001, 5000, 10000):
        assert validate_seed(s, "train") == s
        assert validate_seed(s, "eval") == s

    # Negative seeds are still rejected
    with pytest.raises(SeedOutOfRangeError):
        validate_seed(-1, "train")

    # Default ranges still apply when seed_start/seed_end are omitted
    assert SeedManager(split="train").seed_start == 3000
    assert SeedManager(split="train").seed_end == 4000
    assert SeedManager(split="eval").seed_start == 5000
    assert SeedManager(split="eval").seed_end == 6000

    # Custom ranges outside [3000,4000] / [5000,6000] work cleanly
    mgr = SeedManager(split="eval", seed_start=0, seed_end=10)
    assert mgr.candidate_seeds == list(range(0, 11))
    mgr_high = SeedManager(split="train", seed_start=10000)
    assert mgr_high.seed_start == 10000 and mgr_high.seed_end == 11000

    env = create_env("StackCube-v1", split="train", backend="mock")
    env.reset(0)
    env.reset(5000)
    env.close()


def test_strict_seed_bounds_opt_in(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("TRAJ_STRICT_SEEDS", "1")
    assert validate_seed(3000, "train") == 3000
    assert validate_seed(5432, "eval") == 5432

    for bad_seed in (0, 2999, 4001, 5000):
        with pytest.raises(SeedOutOfRangeError):
            validate_seed(bad_seed, "train")
    for bad_seed in (0, 3000, 4999, 6001):
        with pytest.raises(SeedOutOfRangeError):
            validate_seed(bad_seed, "eval")

    with pytest.raises(SeedOutOfRangeError):
        SeedManager(split="train", seed_start=2990, seed_end=3010)

    env = create_env("StackCube-v1", split="train", backend="mock")
    env.reset(3000)
    with pytest.raises(SeedOutOfRangeError):
        env.reset(5000)
    env.close()
