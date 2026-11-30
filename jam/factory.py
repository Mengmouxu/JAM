"""Construct the JAM model and its configured action head."""

from omegaconf import OmegaConf
import torch

from .config import validate_config
from .data.source import sources_from_config
from .action_heads import LiberoActionHead, RoboTwinPoseActionHead
from .layers import MLPAggregator
from .predictor import SharedCausalPredictor
from .models import (
    DINOv3VisionBackbone,
    MotionAlignmentMLP,
    RGBReadoutProbe,
    JAM,
    InstructionConditioner,
)
from .regularizers import VISReg


def build_distribution_regularizer(cfg, embed_dim):
    common = {
        name: cfg[name]
        for name in (
            "num_proj",
            "num_subspaces",
            "subspace_dim",
            "init_mode",
            "subspace_chunk_size",
        )
    }
    if cfg.type != "visreg":
        raise ValueError("distribution_regularizer.type must be visreg")
    return VISReg(
        embed_dim=embed_dim,
        **common,
        **{
            name: cfg[name]
            for name in (
                "center_weight",
                "scale_weight",
                "shape_weight",
                "eps",
            )
        },
    )


def build_model(cfg, action_stats, *, init_from_config_only=False):
    """Checkpoint reloads build backbone structures, then load strict weights."""
    validate_config(cfg)
    norm = cfg.action_head.normalization
    mode = norm.get("mode", "minmax")
    transform = {}
    metadata = {
        key: action_stats[key]
        for key in ("count", "action_space", "gripper_encoding", "statistics_id")
        if key in action_stats
    }
    if mode in {"mean_std", "quantile"}:
        from .action_normalization import (
            action_transform_parameters,
            validate_action_statistics_metadata,
        )

        transform = action_transform_parameters(
            action_stats,
            mode=mode,
            std_floor=float(norm.std_floor),
            adapter=cfg.data.adapter,
            entity_dim=int(cfg.model.get("action_entity_dim", 7)),
        )
        metadata["normalized_gripper_encoding"] = action_stats.get(
            "normalized_gripper_encoding", "signed_close"
        )
        validate_action_statistics_metadata(metadata, adapter=cfg.data.adapter,
            expected_action_space=cfg.data.get("action_space"))
    dim = int(cfg.model.embed_dim)
    vision_backbone = DINOv3VisionBackbone(
        cfg.vision_backbone.name_or_path,
        local_files_only=cfg.vision_backbone.local_files_only,
        init_from_config_only=init_from_config_only,
        attn_implementation=cfg.vision_backbone.attn_implementation,
    )
    aggregator = MLPAggregator(
        vision_backbone.config.hidden_size,
        dim,
        hidden_dim=cfg.aggregator.hidden_dim,
        max_num_views=cfg.aggregator.max_num_views,
        image_types=("raw", "diff"),
    )
    instruction_conditioner = InstructionConditioner(
        cfg.instruction_conditioner.name_or_path,
        dim,
        max_length=cfg.instruction_conditioner.max_length,
        local_files_only=cfg.instruction_conditioner.local_files_only,
        init_from_config_only=init_from_config_only,
    )
    sources = sources_from_config(cfg.data, action_horizon=cfg.action_head.action_chunk_size)
    prediction_steps = {source.prediction_frame_horizon for source in sources}
    if len(prediction_steps) != 1:
        raise ValueError("all sources must share the policy transition horizon")
    horizon_seconds = {source.prediction_frame_horizon / source.native_fps for source in sources}
    if cfg.predictor.get("physical_time", False) and len(horizon_seconds) != 1:
        raise ValueError("the Policy branch requires one physical plan horizon per batch")
    predictor = SharedCausalPredictor(
        dim=dim,
        reference_dt=1 / float(cfg.reference_fps),
        context_length=cfg.train.context_length,
        action_dim=cfg.model.action_dim,
        action_entity_dim=int(cfg.model.get("action_entity_dim", 7)),
        action_chunk_size=cfg.action_head.action_chunk_size,
        policy_prediction_steps=next(iter(prediction_steps)),
        policy_horizon_seconds=next(iter(horizon_seconds)),
        **OmegaConf.to_container(cfg.predictor, resolve=True),
    )
    model = JAM(vision_backbone, aggregator, predictor, instruction_conditioner)
    options = OmegaConf.to_container(cfg.action_head, resolve=True)
    options.pop("type")
    options.pop("normalization")
    options["hidden"] = options.pop("hidden_dim")
    action_head_class = LiberoActionHead if cfg.data.adapter == "libero" else RoboTwinPoseActionHead
    future_transform = {}
    if cfg.data.adapter == 'robotwin':
        # validate_config checks the fixed recipe fields recorded in the checkpoint.
        for field in ('target_representation', 'last_action', 'future_condition',
                      'loss_type', 'attention_mode'):
            options.pop(field)
        from .command_delta import validate_statistics
        future_stats = validate_statistics(action_stats.get('command_delta'),
            horizon=int(cfg.action_head.action_chunk_size), action_fps=sources[0].control_fps)
        future_affine = action_transform_parameters(future_stats, mode='quantile',
            std_floor=float(norm.std_floor), adapter='robotwin', entity_dim=8)
        future_transform = {f'future_{k}': v for k, v in future_affine.items()}
        metadata['command_delta'] = {key: value for key, value in future_stats.items()
                                     if key not in {'min', 'max', 'mean', 'std', 'q01', 'q99', 'center', 'scale'}}
    model.action_head = action_head_class(
        dim, reference_dt=1 / float(cfg.reference_fps),
        action_min=action_stats["min"], action_max=action_stats["max"],
        action_norm_clip=norm["clip"], action_norm_eps=norm["eps"],
        normalization_mode=mode,
        **({"action_center": transform["center"], "action_scale": transform["scale"]}
           if mode in {"mean_std", "quantile"} else {}), **future_transform, **options)
    model.action_stats_metadata = metadata
    motion = cfg.motion_alignment
    model.motion_alignment_mlp = MotionAlignmentMLP(
        dim, motion.hidden_dim
    )
    probe = cfg.motion_alignment.get("rgb_readout")
    if probe is not None:
        model.rgb_readout = RGBReadoutProbe(
            dim,
            num_views=cfg.aggregator.max_num_views,
            hidden=probe.hidden_dim,
        )
    model.difference_distribution_regularizer = build_distribution_regularizer(cfg.distribution_regularizer, dim)
    return model
