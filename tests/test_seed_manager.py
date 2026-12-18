"""Tests for strict train [3000, 4000] and eval [5000, 6000] seed partition enforcement."""

import pytest

from traj.core.seed_manager import (
    EVAL_SEED_RANGE,
    TRAIN_SEED_RANGE,
    SeedManager,
    SeedOutOfRangeError,
    validate_seed,
)
from traj.envs import create_env


def test_train_seed_bounds():
    assert TRAIN_SEED_RANGE == (3000, 4000)
    assert validate_seed(3000, "train") == 3000
    assert validate_seed(3500, "train") == 3500
    assert validate_seed(4000, "train") == 4000

    for bad_seed in (0, 2999, 4001, 5000, 5500):
        with pytest.raises(SeedOutOfRangeError):
            validate_seed(bad_seed, "train")


def test_eval_seed_bounds():
    assert EVAL_SEED_RANGE == (5000, 6000)
    assert validate_seed(5000, "eval") == 5000
    assert validate_seed(5432, "eval") == 5432
    assert validate_seed(6000, "eval") == 6000

    for bad_seed in (3000, 4000, 4999, 6001):
        with pytest.raises(SeedOutOfRangeError):
            validate_seed(bad_seed, "eval")


def test_seed_manager_and_env_guard():
    with pytest.raises(SeedOutOfRangeError):
        SeedManager(split="train", seed_start=2990, seed_end=3010)
    with pytest.raises(SeedOutOfRangeError):
        SeedManager(split="eval", seed_start=4500, seed_end=5100)

    mgr = SeedManager(split="train", seed_start=3000, seed_end=3005)
    pairs = list(mgr.iter_seed_variants(["premature_close", "grasp_slip"], max_cycles=2))
    assert len(pairs) == 6 * 2 * 2
    assert all(3000 <= s <= 3005 for s, _, _ in pairs)

    env = create_env("StackCube-v1", split="train", backend="mock")
    env.reset(3000)
    with pytest.raises(SeedOutOfRangeError):
        env.reset(5000)
    env.close()
