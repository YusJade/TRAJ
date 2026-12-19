"""Runtime Bridge extending OpenPi (`Physical-Intelligence/openpi`) for RePO-VLA Two-Stage Training.

Injects into `openpi` in-memory (no manual fork required):
  1. `Observation.value` field (`float32 [*b, 1]` in `[0, 1]`) preserved through `from_dict` / `preprocess_observation`
  2. `ValueConditionedPi0Config` & `ValueConditionedPi0`: projects `v_t` via `posemb_sincos + 2-layer MLP_val`
     into a Prefix Value Token `e_val` (`[B, 1, 2048]`, `ar_mask=False`) attending jointly with visual & language tokens
  3. `FlexibleCheckpointWeightLoader`: merges pretrained `pi0_base` or Stage I RAI weights while allowing
     newly added `lora` and `value_mlp_*` parameters (`missing_regex=".*lora.*|.*value_.*"`)
  4. `TrajOpenPiDataConfig`: wires `TrajPi0Dataset` (Stage I TSER + lambda weighting / Stage II raw + PAS-VF labels),
     `TrajDroidValueInputs` (with 32D action padding fix), and `(7, -1)` `DeltaActions` into OpenPi's trainer & policy server
  5. Registers `pi0_traj_rai_lora`, `pi0_traj_vcr_lora`, `pi0_traj_rai_full`, and `pi0_traj_vcr_full` in OpenPi!
"""

from __future__ import annotations

import dataclasses
import logging
from pathlib import Path
import sys
from typing import Any, Dict, Optional, Sequence, Tuple
import numpy as np

from .dataset import TrajPi0Dataset, WeightedIndexDataset
from .transforms import AbsoluteJointActions, DeltaJointActions, TrajDroidOutputs, TrajDroidValueInputs

logger = logging.getLogger(__name__)

_BRIDGE_INSTALLED = False


def ensure_openpi_importable(openpi_root: Optional[Path | str] = None) -> Path:
    """Locate `openpi` package or add `openpi_root/src` + `openpi-client/src` to `sys.path`."""
    candidates = []
    if openpi_root is not None:
        candidates.append(Path(openpi_root))
    candidates.extend(
        [
            Path("/root/rl/openpi"),
            Path(__file__).resolve().parents[3] / "openpi",
            Path(__file__).resolve().parents[3] / "FR_Bench" / "policy" / "pi0",
        ]
    )

    for root in candidates:
        src_dir = root / "src"
        client_src = root / "packages" / "openpi-client" / "src"
        if (src_dir / "openpi").is_dir():
            if client_src.is_dir() and str(client_src) not in sys.path:
                sys.path.insert(0, str(client_src))
            if str(src_dir) not in sys.path:
                sys.path.insert(0, str(src_dir))
            return root

    # Check if already installed in active environment
    import openpi  # type: ignore

    return Path(openpi.__file__).resolve().parents[2]


def install_openpi_repo_vla_bridge(
    openpi_root: Optional[Path | str] = None,
) -> Dict[str, Any]:
    """Patch `openpi` in-memory to support `Observation.value`, `ValueConditionedPi0`, and `TrajPi0Dataset`."""
    global _BRIDGE_INSTALLED
    resolved_root = ensure_openpi_importable(openpi_root)

    import flax.nnx as nnx  # type: ignore
    from flax import struct  # type: ignore
    import jax  # type: ignore
    import jax.numpy as jnp  # type: ignore
    from typing_extensions import override

    import openpi.models.gemma as _gemma  # type: ignore
    import openpi.models.model as _model  # type: ignore
    import openpi.models.pi0 as _pi0  # type: ignore
    import openpi.shared.array_typing as at  # type: ignore
    import openpi.shared.download as _download  # type: ignore
    import openpi.training.config as _config  # type: ignore
    import openpi.training.data_loader as _data_loader  # type: ignore
    import openpi.training.optimizer as _optimizer  # type: ignore
    import openpi.training.weight_loaders as _weight_loaders  # type: ignore
    import openpi.transforms as _transforms  # type: ignore

    if not _BRIDGE_INSTALLED:
        # 1. Extend Observation dataclass with optional `value: float32 [*b, 1]`
        if "value" not in getattr(_model.Observation, "__dataclass_fields__", {}):

            @struct.dataclass
            class ValueObservation(_model.Observation):  # type: ignore[misc]
                value: Any = None

                @classmethod
                def from_dict(cls, data: Any) -> "ValueObservation":
                    if ("tokenized_prompt" in data) != ("tokenized_prompt_mask" in data):
                        raise ValueError("tokenized_prompt and tokenized_prompt_mask must be provided together.")
                    for key in data["image"]:
                        if data["image"][key].dtype == np.uint8:
                            data["image"][key] = data["image"][key].astype(np.float32) / 255.0 * 2.0 - 1.0
                    raw_val = data.get("value", data.get("value_token", None))
                    return cls(
                        images=data["image"],
                        image_masks=data["image_mask"],
                        state=data["state"],
                        tokenized_prompt=data.get("tokenized_prompt"),
                        tokenized_prompt_mask=data.get("tokenized_prompt_mask"),
                        token_ar_mask=data.get("token_ar_mask"),
                        token_loss_mask=data.get("token_loss_mask"),
                        value=raw_val,
                    )

                def to_dict(self) -> Any:
                    result = dataclasses.asdict(self)
                    result["image"] = result.pop("images")
                    result["image_mask"] = result.pop("image_masks")
                    if result.get("value") is None:
                        result.pop("value", None)
                    return result

            orig_preprocess = _model.preprocess_observation

            def _patched_preprocess_observation(
                rng: Any,
                observation: Any,
                *,
                train: bool = False,
                image_keys: Sequence[str] = _model.IMAGE_KEYS,
                image_resolution: Tuple[int, int] = _model.IMAGE_RESOLUTION,
            ) -> Any:
                base_obs = orig_preprocess(
                    rng,
                    observation,
                    train=train,
                    image_keys=image_keys,
                    image_resolution=image_resolution,
                )
                return ValueObservation(
                    images=base_obs.images,
                    image_masks=base_obs.image_masks,
                    state=base_obs.state,
                    tokenized_prompt=base_obs.tokenized_prompt,
                    tokenized_prompt_mask=base_obs.tokenized_prompt_mask,
                    token_ar_mask=base_obs.token_ar_mask,
                    token_loss_mask=base_obs.token_loss_mask,
                    value=getattr(observation, "value", None),
                )

            _model.Observation = ValueObservation
            _model.preprocess_observation = _patched_preprocess_observation

        # 2. Patch `create_dataset` in `openpi.training.data_loader` to recognize `traj_hdf5://` DataConfigs
        orig_create_dataset = _data_loader.create_dataset

        def _patched_create_dataset(data_config: Any, model_config: Any) -> Any:
            traj_dataset_fn = getattr(data_config, "_traj_dataset_factory", None)
            if callable(traj_dataset_fn):
                return traj_dataset_fn(model_config)
            return orig_create_dataset(data_config, model_config)

        _data_loader.create_dataset = _patched_create_dataset
        _BRIDGE_INSTALLED = True

    # 3. Define ValueConditionedPi0Config & ValueConditionedPi0 (RePO-VLA Sec. 3.3.2 Eq. 5)
    @dataclasses.dataclass(frozen=True)
    class ValueConditionedPi0Config(_pi0.Pi0Config):
        use_value_conditioning: bool = True

        @override
        def create(self, rng: Any) -> "ValueConditionedPi0":
            return ValueConditionedPi0(self, rngs=nnx.Rngs(rng))

        @override
        def inputs_spec(self, *, batch_size: int = 1) -> Tuple[Any, Any]:
            obs_spec, act_spec = super().inputs_spec(batch_size=batch_size)
            if self.use_value_conditioning:
                with at.disable_typechecking():
                    obs_spec = _model.Observation(
                        images=obs_spec.images,
                        image_masks=obs_spec.image_masks,
                        state=obs_spec.state,
                        tokenized_prompt=obs_spec.tokenized_prompt,
                        tokenized_prompt_mask=obs_spec.tokenized_prompt_mask,
                        value=jax.ShapeDtypeStruct([batch_size, 1], jnp.float32),
                    )
            return obs_spec, act_spec

    class ValueConditionedPi0(_pi0.Pi0):
        """Pi0 augmented with `e_val = MLP_val(posemb_sincos(v_t))` in the Prefix semantic attention block."""

        def __init__(self, config: ValueConditionedPi0Config, rngs: nnx.Rngs) -> None:
            super().__init__(config, rngs=rngs)
            self.use_value_conditioning = bool(config.use_value_conditioning)
            if self.use_value_conditioning:
                paligemma_cfg = _gemma.get_config(config.paligemma_variant)
                w = paligemma_cfg.width
                self.value_mlp_in = nnx.Linear(w, w, rngs=rngs)
                self.value_mlp_out = nnx.Linear(w, w, rngs=rngs)

        def embed_prefix(self, obs: Any) -> Tuple[Any, Any, Any]:
            tokens, input_mask, ar_mask = super().embed_prefix(obs)
            if not self.use_value_conditioning:
                return tokens, input_mask, ar_mask

            bsz = obs.state.shape[0]
            raw_v = getattr(obs, "value", None)
            if raw_v is None:
                v_scalar = jnp.ones((bsz,), dtype=jnp.float32)
            else:
                v_arr = jnp.asarray(raw_v, dtype=jnp.float32)
                v_scalar = jnp.reshape(v_arr, (bsz,))

            width = self.value_mlp_in.in_features
            v_sincos = _pi0.posemb_sincos(v_scalar, width, min_period=4e-3, max_period=4.0)
            v_tok = self.value_mlp_out(nnx.swish(self.value_mlp_in(v_sincos)))
            v_tok = v_tok[:, None, :].astype(tokens.dtype)

            tokens = jnp.concatenate([tokens, v_tok], axis=1)
            v_mask = jnp.ones((bsz, 1), dtype=jnp.bool_)
            input_mask = jnp.concatenate([input_mask, v_mask], axis=1)
            ar_mask = jnp.concatenate([ar_mask, jnp.array([False])], axis=0)
            return tokens, input_mask, ar_mask

    # 4. Weight loader allowing newly added `value_mlp_*` and `lora` weights when loading pi0_base or Stage I
    @dataclasses.dataclass(frozen=True)
    class FlexibleCheckpointWeightLoader(_weight_loaders.WeightLoader):
        params_path: str
        missing_regex: str = ".*lora.*|.*value_.*"

        def load(self, params: Any) -> Any:
            loaded = _model.restore_params(_download.maybe_download(self.params_path), restore_type=np.ndarray)
            return _weight_loaders._merge_params(loaded, params, missing_regex=self.missing_regex)

    # 5. DataConfigFactory directly wrapping `TrajPi0Dataset` + single-arm `(7, -1)` delta transforms
    @dataclasses.dataclass(frozen=False)
    class TrajSingleArmDataConfig(_config.DataConfigFactory):
        repo_id: str = "traj_pi0_single_arm"
        data_dirs: Tuple[str, ...] = ("./data",)
        stage: str = "rai"  # "rai" | "vcr"
        rai_lambda: float = 1.0
        use_delta_joint_actions: bool = True
        default_value_token: float = 1.0
        require_pas_vf_labels: bool = False
        enforce_train_split: bool = True
        seed: int = 42

        @override
        def create(self, assets_dirs: Path, model_config: Any) -> Any:
            data_transforms = _transforms.Group(
                inputs=[
                    TrajDroidValueInputs(
                        action_dim=model_config.action_dim,
                        model_type="pi0_fast" if model_config.model_type == _model.ModelType.PI0_FAST else "pi0",
                        default_value_token=self.default_value_token,
                    )
                ],
                outputs=[TrajDroidOutputs(effective_action_dim=8)],
            )
            if self.use_delta_joint_actions:
                # 7 arm joints in delta space, 1 gripper in absolute space: mask=(7, -1)
                data_transforms = data_transforms.push(
                    inputs=[DeltaJointActions(enabled=True, arm_dof=7)],
                    outputs=[AbsoluteJointActions(enabled=True, arm_dof=7)],
                )

            model_transforms = _config.ModelTransformFactory()(model_config)
            cfg = dataclasses.replace(
                self.create_base_config(assets_dirs),
                data_transforms=data_transforms,
                model_transforms=model_transforms,
                prompt_from_task=False,
                local_files_only=True,
            )

            def _factory(m_cfg: Any) -> Any:
                ds = TrajPi0Dataset(
                    data_dirs=self.data_dirs,
                    stage=self.stage,
                    action_horizon=m_cfg.action_horizon,
                    rai_lambda=self.rai_lambda,
                    fixed_rai_value=self.default_value_token,
                    require_pas_vf_labels=self.require_pas_vf_labels,
                    enforce_train_split=self.enforce_train_split,
                )
                return WeightedIndexDataset(ds, seed=self.seed) if self.stage == "rai" else ds

            object.__setattr__(cfg, "_traj_dataset_factory", _factory)
            return cfg

    return {
        "openpi_root": resolved_root,
        "ValueConditionedPi0Config": ValueConditionedPi0Config,
        "ValueConditionedPi0": ValueConditionedPi0,
        "FlexibleCheckpointWeightLoader": FlexibleCheckpointWeightLoader,
        "TrajSingleArmDataConfig": TrajSingleArmDataConfig,
        "_config": _config,
        "_optimizer": _optimizer,
    }


def build_openpi_train_config(
    stage: str,
    two_stage_cfg: Dict[str, Any],
    openpi_root: Optional[Path | str] = None,
    finetune_mode_override: Optional[str] = None,
    data_dirs_override: Optional[Sequence[str]] = None,
    init_params_override: Optional[str] = None,
    batch_size_override: Optional[int] = None,
    num_steps_override: Optional[int] = None,
    rai_lambda_override: Optional[float] = None,
    wandb_enabled: bool = False,
) -> Tuple[Any, Dict[str, Any]]:
    """Construct and register a complete `openpi.training.config.TrainConfig` for Stage I (RAI) or Stage II (VCR)."""
    st = str(stage).strip().lower()
    if st not in ("rai", "vcr"):
        raise ValueError(f"stage must be 'rai' or 'vcr', got '{stage}'.")

    bridge = install_openpi_repo_vla_bridge(openpi_root=openpi_root)
    _config = bridge["_config"]
    _optimizer = bridge["_optimizer"]
    ValueConditionedPi0Config = bridge["ValueConditionedPi0Config"]
    FlexibleCheckpointWeightLoader = bridge["FlexibleCheckpointWeightLoader"]
    TrajSingleArmDataConfig = bridge["TrajSingleArmDataConfig"]

    m_cfg = two_stage_cfg.get("model", {})
    d_cfg = two_stage_cfg.get("data", {})
    s_cfg = two_stage_cfg["stage1_rai" if st == "rai" else "stage2_vcr"]

    mode = str(finetune_mode_override or m_cfg.get("finetune_mode", "lora")).strip().lower()
    if mode not in ("lora", "full"):
        raise ValueError(f"finetune_mode must be 'lora' or 'full', got '{mode}'.")

    use_val_cond = bool(s_cfg.get("value_conditioning_enabled", st == "vcr"))
    paligemma_var = "gemma_2b_lora" if mode == "lora" else "gemma_2b"
    expert_var = "gemma_300m_lora" if mode == "lora" else "gemma_300m"

    pi0_model_cfg = ValueConditionedPi0Config(
        paligemma_variant=paligemma_var,
        action_expert_variant=expert_var,
        action_dim=int(m_cfg.get("action_dim", 32)),
        action_horizon=int(m_cfg.get("action_horizon", 50)),
        max_token_len=int(m_cfg.get("max_token_len", 48)),
        use_value_conditioning=use_val_cond,
    )

    config_name = f"pi0_traj_{st}_{mode}"
    exp_name = str(s_cfg.get("exp_name", f"stage1_rai" if st == "rai" else "stage2_vcr"))
    ckpt_base = str(s_cfg.get("checkpoint_base_dir", "./checkpoints/pi0_two_stage"))

    # Resolve initialization weights: Stage I loads pi0_base; Stage II loads latest Stage I checkpoint!
    if init_params_override:
        init_params_path = str(init_params_override)
    elif st == "vcr" and bool(s_cfg.get("init_from_stage1", True)):
        s1_cfg_name = f"pi0_traj_rai_{mode}"
        s1_exp = str(two_stage_cfg.get("stage1_rai", {}).get("exp_name", "stage1_rai"))
        s1_steps = int(two_stage_cfg.get("stage1_rai", {}).get("num_train_steps", 15000))
        s1_root = Path(two_stage_cfg.get("stage1_rai", {}).get("checkpoint_base_dir", ckpt_base)) / s1_cfg_name / s1_exp
        latest_step_dir = s1_root / str(s1_steps) / "params"
        if s1_root.is_dir():
            step_dirs = sorted([p for p in s1_root.iterdir() if p.is_dir() and p.name.isdigit()], key=lambda p: int(p.name))
            if step_dirs:
                latest_step_dir = step_dirs[-1] / "params"
        init_params_path = str(latest_step_dir.resolve())
    else:
        init_params_path = str(m_cfg.get("base_checkpoint_params", "/root/rl/openpi_assets/pi0_base/params"))

    roots = tuple(str(x) for x in (data_dirs_override if data_dirs_override else d_cfg.get("roots", ["./data"])))
    rai_lam = float(rai_lambda_override if rai_lambda_override is not None else two_stage_cfg.get("stage1_rai", {}).get("rai_lambda", 1.0))
    batch_size = int(batch_size_override if batch_size_override is not None else s_cfg.get("batch_size", 16))
    num_steps = int(num_steps_override if num_steps_override is not None else s_cfg.get("num_train_steps", 15000))
    peak_lr = float(s_cfg.get("learning_rate", 2.5e-5 if st == "rai" else 1.5e-5))
    warmup_steps = int(s_cfg.get("warmup_steps", 500))

    train_cfg = _config.TrainConfig(
        name=config_name,
        exp_name=exp_name,
        model=pi0_model_cfg,
        weight_loader=FlexibleCheckpointWeightLoader(params_path=init_params_path),
        freeze_filter=pi0_model_cfg.get_freeze_filter(),
        lr_schedule=_optimizer.CosineDecaySchedule(
            warmup_steps=warmup_steps,
            peak_lr=peak_lr,
            decay_steps=num_steps,
            decay_lr=peak_lr * 0.1,
        ),
        data=TrajSingleArmDataConfig(
            repo_id=str(d_cfg.get("repo_id", "traj_pi0_single_arm")),
            data_dirs=roots,
            stage=st,
            rai_lambda=rai_lam,
            use_delta_joint_actions=bool(m_cfg.get("use_delta_joint_actions", True)),
            default_value_token=float(s_cfg.get("deployment_value_token", s_cfg.get("fixed_value_token", 1.0))),
            require_pas_vf_labels=bool(s_cfg.get("require_pas_vf_labels", st == "vcr")),
            enforce_train_split=bool(d_cfg.get("enforce_train_split", True)),
            seed=int(s_cfg.get("seed", 42)),
        ),
        assets_base_dir=str(d_cfg.get("assets_base_dir", "./assets/pi0_traj")),
        checkpoint_base_dir=ckpt_base,
        seed=int(s_cfg.get("seed", 42)),
        batch_size=batch_size,
        num_workers=int(d_cfg.get("num_workers", 4)),
        num_train_steps=num_steps,
        log_interval=int(s_cfg.get("log_interval", 50)),
        save_interval=int(s_cfg.get("save_interval", 2500)),
        fsdp_devices=int(s_cfg.get("fsdp_devices", 1 if mode == "lora" else 2)),
        wandb_enabled=bool(wandb_enabled),
    )

    _config._CONFIGS_DICT[config_name] = train_cfg
    return train_cfg, bridge
