"""One canonical configuration; obsolete interfaces fail rather than remap."""

from pathlib import Path
import math

from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf


def load_config(name="libero", overrides=()):
    directory = Path(__file__).resolve().parents[1] / "configs"
    with initialize_config_dir(version_base=None, config_dir=str(directory)):
        config = compose(config_name=name, overrides=list(overrides))
    validate_config(config)
    return config


def validate_transition_loss(config):
    """Require the only supported training objective and return its time unit."""
    if config is None:
        raise ValueError("transition_loss must explicitly select velocity; endpoint configurations are unsupported")
    if not OmegaConf.is_dict(config) and not isinstance(config, dict):
        raise ValueError("transition_loss must be a velocity mapping")
    unknown = set(config) - {"type", "reference_dt"}
    if unknown:
        raise ValueError(f"unsupported transition_loss fields: {sorted(unknown)}")
    if config.get("type") != "velocity":
        raise ValueError("transition_loss.type must be velocity")
    reference_dt = config.get("reference_dt", 0.1)
    try:
        valid_reference = (not isinstance(reference_dt, bool)
                           and math.isfinite(float(reference_dt))
                           and float(reference_dt) > 0)
    except (TypeError, ValueError):
        valid_reference = False
    if not valid_reference:
        raise ValueError("transition_loss.reference_dt must be finite and positive")
    return float(reference_dt)


def validate_config(cfg):
    """Validate the LIBERO and RoboTwin training recipes."""
    from .data.source import sources_from_config

    validate_transition_loss(cfg.get("transition_loss"))

    schemas = {
        'train': {'cpu_threads','cudnn_benchmark','compile_encoder','context_length','freeze_encoder_steps',
                  'steps_per_epoch','epochs','batch_size','devices','precision','workers',
                  'validation_workers','prefetch_factor','validation_windows','checkpoint_every',
                  'compile_predictor_action_head','find_unused_parameters','broadcast_buffers'},
        'action_head': {'type','attention_mode','loss_type','action_chunk_size','hidden_dim',
                           'depth','heads','mlp_ratio','dropout','time_dim','adaln_gate_bias',
                           'output_init_std','qk_rms_norm','qk_rms_norm_eps','normalization',
                           'rotation_loss_weight','last_action','future_condition','target_representation'},
        'data': {'root','adapter','action_space','suites','tasks','subsets','instruction_key',
                 'instruction_variant','sources','validation_episodes_per_task','validation_seed',
                 'validation_enabled','frame_cache','controls_root','quality_report'},
        'predictor': {'physical_time','depth','heads','dim_head','mlp_dim','dropout',
                      'qk_rms_norm_self','qk_rms_norm_cross','qk_rms_norm_eps','condition_dropout'},
    }
    for section, allowed in schemas.items():
        unknown = set(cfg[section]) - allowed
        if unknown:
            raise ValueError(f"unsupported {section} fields: {sorted(unknown)}")
    if not isinstance(cfg.train.get("cudnn_benchmark", True), bool):
        raise ValueError("train.cudnn_benchmark must be boolean")
    if cfg.action_head.type != 'deterministic':
        raise ValueError('action_head.type must be deterministic')
    if (
        cfg.distribution_regularizer.type != "visreg"
    ):
        raise ValueError("use random-pool VISReg and native transition sampling")
    if set(cfg.aggregator) != {"hidden_dim", "max_num_views"}:
        raise ValueError("Aggregator accepts only hidden_dim and max_num_views")
    if not {"hidden_dim", "rgb_readout"} <= set(cfg.motion_alignment) or set(cfg.motion_alignment) - {"hidden_dim", "rgb_readout", "stride"}:
        raise ValueError("motion alignment uses the shared vision backbone, Difference Aggregator, and Motion Alignment MLP")
    if int(cfg.motion_alignment.hidden_dim) < 1:
        raise ValueError("motion hidden_dim must be positive")
    if not isinstance(cfg.data.get("validation_enabled", True), bool):
        raise ValueError("data.validation_enabled must be boolean")
    if cfg.data.get("validation_enabled", True) and int(cfg.data.validation_episodes_per_task) < 1:
        raise ValueError("enabled validation needs at least one heldout episode per task")
    expected = {
        "world_transition",
        "policy_transition",
        "action",
        "motion_alignment",
        "state_visreg",
        "difference_visreg",
        "gripper_weight",
    }
    optional = {"current_pose"}
    if not expected <= set(cfg.loss) or set(cfg.loss) - expected - optional:
        raise ValueError(f"loss requires {sorted(expected)}; optional current_pose")
    if any(not math.isfinite(float(v)) or float(v) < 0 for v in cfg.loss.values()):
        raise ValueError("loss weights must be finite and nonnegative")
    if cfg.loss.difference_visreg <= 0 or cfg.loss.state_visreg <= 0:
        raise ValueError(
            "live JEPA targets require positive state and Diff regularization"
        )
    if cfg.data.adapter not in {"libero", "robotwin"}:
        raise ValueError("data.adapter must be libero or robotwin")
    robot = cfg.data.adapter == "robotwin"
    if robot:
        head = cfg.action_head
        if (head.get('target_representation') != 'command_delta' or head.get('last_action') is not True
                or head.get('future_condition') != 'state_hidden_text'
                or head.loss_type != 'mse' or head.attention_mode != 'bidirectional'):
            raise ValueError('RoboTwin requires command_delta, last_action=true, state_hidden_text, MSE, and bidirectional action queries')
        history = cfg.get('action_history')
        fields = {'replan_steps', 'dropout', 'position_noise_std', 'rotation_noise_std'}
        if history is None or set(history) != fields:
            raise ValueError(f'action_history requires {sorted(fields)}')
        replan = history.replan_steps
        if type(replan) is not int or replan != head.action_chunk_size:
            raise ValueError('RoboTwin replans after the complete action chunk')
        if float(history.dropout) != 0:
            raise ValueError('command_delta reference coordinates cannot be dropped')
        for name in ('position_noise_std', 'rotation_noise_std'):
            if not math.isfinite(float(history[name])) or float(history[name]) < 0:
                raise ValueError(f'action_history.{name} must be nonnegative')
    elif ('action_history' in cfg
          or {'target_representation', 'last_action', 'future_condition'} & set(cfg.action_head)):
        raise ValueError('command reference settings are exclusive to RoboTwin')
    expected_space, dims = (("world_ee_pose_quat", (16, 8)) if robot
                            else ("osc_command", (7, 7)))
    if cfg.data.action_space != expected_space or (cfg.model.action_dim, cfg.model.action_entity_dim) != dims:
        raise ValueError(f"{cfg.data.adapter} requires {expected_space} labels with dimensions {dims}")
    if robot and (cfg.loss.get("current_pose", 0) <= 0 or cfg.action_head.normalization.mode != "quantile"):
        raise ValueError("RoboTwin requires quantile coordinates and a separate current_pose loss")
    if not robot and cfg.loss.get("current_pose", 0):
        raise ValueError("current_pose supervision is exclusive to RoboTwin")
    if cfg.action_head.loss_type not in {"mse", "l1"}:
        raise ValueError("action_head.loss_type must be mse or l1")
    if cfg.action_head.attention_mode not in {"causal", "bidirectional"}:
        raise ValueError("attention_mode must be causal or bidirectional")
    for key in ("dropout", "condition_dropout"):
        if not 0 <= float(cfg.predictor.get(key, 0)) < 1:
            raise ValueError("invalid dropout")
    if not cfg.predictor.physical_time:
        raise ValueError("Predictor requires physical time")
    norm = cfg.action_head.normalization
    if norm.get("mode", "minmax") not in {"minmax", "mean_std", "quantile"}:
        raise ValueError("unknown action normalization")
    if float(norm.eps) <= 0 or float(norm.clip) < 0:
        raise ValueError("invalid normalization floor or clip")
    if norm.get("mode") in {"mean_std", "quantile"} and (
        float(norm.clip) != 0 or float(norm.get("std_floor", 0)) <= 0
    ):
        raise ValueError(
            "normalized action statistics need positive floor and no clipping"
        )
    if (
        cfg.model.get("action_entity_dim", 7) not in (7, 8)
        or cfg.model.action_dim % cfg.model.get("action_entity_dim", 7)
        or cfg.action_head.hidden_dim % cfg.action_head.heads
    ):
        raise ValueError("invalid action entity or attention dimensions")
    if int(cfg.distribution_regularizer.max_pool_size) < 2:
        raise ValueError("regularization pools need at least2 samples")
    for source in sources_from_config(
        cfg.data, action_horizon=cfg.action_head.action_chunk_size
    ):
        if (
            source.action_dim != cfg.model.action_dim
            or source.action_entity_dim != cfg.model.get("action_entity_dim", 7)
            or source.effective_action_stride != 1
        ):
            raise ValueError(
                "retain native action labels and matching entity dimensions"
            )
        motion_stride = cfg.motion_alignment.get("stride", source.prediction_frame_horizon)
        if isinstance(motion_stride, bool) or not isinstance(motion_stride, int) or motion_stride < 1:
            raise ValueError("motion_alignment.stride must be a positive native-step integer")
        if motion_stride % source.sample_stride or not 1 <= motion_stride // source.sample_stride < source.sequence_length:
            raise ValueError("motion stride must align with an encoded frame inside the sequence")
        if motion_stride * source.controls_per_frame > source.action_horizon:
            raise ValueError("motion stride cannot exceed available native action supervision")
        if source.sample_stride * source.controls_per_frame > source.action_horizon:
            raise ValueError("World interval needs more controls than the supervised action chunk")
        if source.action_horizon != source.prediction_frame_horizon * source.controls_per_frame:
            raise ValueError("the Policy transition and action chunk must end at the same physical time")
        if source.prediction_frame_horizon % source.sample_stride:
            raise ValueError("motion endpoint must be an encoded frame")
        n = source.sequence_length - source.prediction_frame_horizon // source.sample_stride
        if n < 1 or int(cfg.train.context_length) != n:
            raise ValueError(
                "shared causal Policy branch requires context=length-H/stride"
            )
        if source.action_horizon != cfg.action_head.action_chunk_size:
            raise ValueError("source and action head horizons must match")
        if robot and cfg.action_history.replan_steps % (source.sample_stride * source.controls_per_frame):
            raise ValueError('action_history.replan_steps must align with encoded RGB endpoints')
        if tuple(sorted(source.camera_role_ids)) != tuple(
            range(cfg.aggregator.max_num_views)
        ):
            raise ValueError("each sample must contain all configured camera roles")
    probe = cfg.motion_alignment.rgb_readout
    if min(probe.max_pairs, probe.hidden_dim, probe.lr) <= 0:
        raise ValueError("invalid pixel readout config")
    if (
        cfg.train.epochs * cfg.train.steps_per_epoch
        <= cfg.train.freeze_encoder_steps + cfg.optimizer.warmup_steps
    ):
        raise ValueError("training duration must exceed encoder delay plus warmup")
    if not 0 <= cfg.optimizer.eta_min <= cfg.optimizer.lr:
        raise ValueError("invalid LR floor")
    if cfg.ema.decay is not None and not 0 < float(cfg.ema.decay) < 1:
        raise ValueError("invalid EMA decay")
    return cfg


def resolved_config(cfg):
    return OmegaConf.to_container(cfg, resolve=True)


def validate_resume_config(cfg, saved):
    """Resume velocity optimization unchanged; runtime paths/logging may differ."""
    validate_transition_loss(cfg.get("transition_loss"))
    validate_transition_loss(saved.get("transition_loss"))

    def contract(config):
        values = resolved_config(OmegaConf.create(config))
        values["action_head"]["normalization"].setdefault("mode", "minmax")
        for name in ("output_dir", "resume", "logging"):
            values.pop(name)
        for name in (
            "workers",
            "validation_workers",
            "prefetch_factor",
            "validation_windows",
            "checkpoint_every",
            "cpu_threads",
            "cudnn_benchmark",
            "compile_encoder",
            "compile_predictor_action_head",
            "find_unused_parameters",
            "broadcast_buffers",
        ):
            values["train"].pop(name, None)
        for section in ("vision_backbone", "instruction_conditioner"):
            values[section].pop("name_or_path")
            values[section].pop("local_files_only")
        values['vision_backbone'].pop('microbatch_size', None)
        values["data"].pop("root")
        values["data"].pop("frame_cache", None)
        return values

    current, previous = contract(cfg), contract(saved)
    changed = sorted(
        key
        for key in current.keys() | previous.keys()
        if current.get(key) != previous.get(key)
    )
    if changed:
        raise ValueError(
            f"resume changes training contract in {changed}; start a new run instead"
        )
