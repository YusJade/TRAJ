"""Hard seed partition enforcement for train [3000, 4000] and eval [5000, 6000]."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, List, Optional, Sequence, Tuple
import numpy as np

TRAIN_SEED_RANGE: Tuple[int, int] = (3000, 4000)
EVAL_SEED_RANGE: Tuple[int, int] = (5000, 6000)

SPLIT_RANGES = {
    "train": TRAIN_SEED_RANGE,
    "eval": EVAL_SEED_RANGE,
}


class SeedOutOfRangeError(ValueError):
    """Raised when a requested seed violates the hard split range."""


class SeedExhaustedError(RuntimeError):
    """Raised when all candidate seeds in the allowed partition have been exhausted."""


def get_split_bounds(split: str) -> Tuple[int, int]:
    key = str(split).strip().lower()
    if key not in SPLIT_RANGES:
        raise ValueError(f"Unsupported split '{split}'. Expected one of {list(SPLIT_RANGES.keys())}.")
    return SPLIT_RANGES[key]


def validate_seed(seed: int, split: str) -> int:
    """Validate that `seed` strictly lies inside the inclusive range for `split`."""
    lo, hi = get_split_bounds(split)
    seed_int = int(seed)
    if not (lo <= seed_int <= hi):
        raise SeedOutOfRangeError(
            f"Seed {seed_int} violates '{split}' partition bounds [{lo}, {hi}]. "
            "Train seeds must be in [3000, 4000] and eval seeds in [5000, 6000]."
        )
    return seed_int


@dataclass
class SeedManager:
    """Deterministic seed scheduler strictly bounded by train/eval split limits."""

    split: str
    seed_start: Optional[int] = None
    seed_end: Optional[int] = None
    shuffle: bool = False
    rng_seed: int = 0

    def __post_init__(self) -> None:
        self.split = str(self.split).strip().lower()
        lo, hi = get_split_bounds(self.split)
        self.seed_start = lo if self.seed_start is None else validate_seed(self.seed_start, self.split)
        self.seed_end = hi if self.seed_end is None else validate_seed(self.seed_end, self.split)
        if self.seed_start > self.seed_end:
            raise SeedOutOfRangeError(
                f"seed_start ({self.seed_start}) cannot exceed seed_end ({self.seed_end}) for split '{self.split}'."
            )

    @property
    def candidate_seeds(self) -> List[int]:
        assert self.seed_start is not None and self.seed_end is not None
        seeds = list(range(self.seed_start, self.seed_end + 1))
        if self.shuffle:
            rng = np.random.default_rng(self.rng_seed)
            rng.shuffle(seeds)
        return seeds

    def iter_seeds(self, allow_wrap: bool = False, max_cycles: int = 1) -> Iterator[int]:
        """Yield validated seeds within the partition."""
        base = self.candidate_seeds
        cycles = max(1, int(max_cycles)) if allow_wrap else 1
        for _ in range(cycles):
            for s in base:
                yield validate_seed(s, self.split)

    def iter_seed_variants(
        self,
        variants: Sequence[str],
        max_cycles: int = 4,
    ) -> Iterator[Tuple[int, str, int]]:
        """Yield `(seed, variant_name, cycle_idx)` pairs within `[seed_start, seed_end]`.

        Allows pairing each valid training seed in `[3000, 4000]` with different E1-E4
        perturbation types or stochastic sub-seeds while strictly keeping `seed` inside
        the allowed split interval.
        """
        if not variants:
            raise ValueError("variants must be non-empty.")
        base = self.candidate_seeds
        for cycle_idx in range(max(1, int(max_cycles))):
            for v_idx, variant in enumerate(variants):
                offset = (cycle_idx + v_idx) % len(base)
                rotated = base[offset:] + base[:offset]
                for s in rotated:
                    yield validate_seed(s, self.split), str(variant), cycle_idx
