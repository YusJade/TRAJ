"""RePO-VLA Two-Stage Pi0 Training Pipeline (Stage I: RAI -> Stage II: VCR)."""

from .dataset import TrajPi0Dataset, WeightedIndexDataset
from .openpi_bridge import build_openpi_train_config, ensure_openpi_importable, install_openpi_repo_vla_bridge
from .runner import (
    inspect_two_stage_datasets,
    load_two_stage_config,
    prepare_two_stage_norm_stats,
    run_openpi_stage_training,
    serve_trained_pi0_policy,
)
from .transforms import (
    AbsoluteJointActions,
    DeltaJointActions,
    TrajDroidOutputs,
    TrajDroidValueInputs,
    compute_openpi_norm_stats_from_arrays,
    save_openpi_norm_stats,
)

__all__ = [
    "TrajPi0Dataset",
    "WeightedIndexDataset",
    "TrajDroidValueInputs",
    "TrajDroidOutputs",
    "DeltaJointActions",
    "AbsoluteJointActions",
    "compute_openpi_norm_stats_from_arrays",
    "save_openpi_norm_stats",
    "ensure_openpi_importable",
    "install_openpi_repo_vla_bridge",
    "build_openpi_train_config",
    "load_two_stage_config",
    "inspect_two_stage_datasets",
    "prepare_two_stage_norm_stats",
    "run_openpi_stage_training",
    "serve_trained_pi0_policy",
]
