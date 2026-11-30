"""Strict release checkpoint contract; no legacy architecture remapping."""
from pathlib import Path

import torch
from omegaconf import OmegaConf

from .action_normalization import validate_action_statistics_metadata
from .config import validate_config


FORMAT_VERSION = 2
ACTION_PREFIX_VERSION = 2


def validate_prefix_contract(payload, cfg):
    if (cfg.data.adapter == 'robotwin'
            and payload.get('jam_action_prefix_version') != ACTION_PREFIX_VERSION):
        raise ValueError(f'issued-command prefix requires jam_action_prefix_version={ACTION_PREFIX_VERSION}')


def _release_action_metadata(payload, cfg):
    metadata = payload.get("jam_action_stats_metadata")
    if cfg.action_head.normalization.get("mode", "minmax") not in {"mean_std", "quantile"}:
        return metadata or {}
    return validate_action_statistics_metadata(metadata, adapter=cfg.data.adapter,
        expected_action_space=cfg.data.get("action_space"))


def load_model(path, *, device="cpu", use_ema=False):
    from .factory import build_model

    payload = torch.load(Path(path), map_location="cpu", weights_only=False)
    if payload.get("jam_format_version") != FORMAT_VERSION:
        raise ValueError(f"release JAM requires jam_format_version={FORMAT_VERSION}")
    cfg = OmegaConf.create(payload["jam_config"])
    for section in ("vision_backbone", "instruction_conditioner"):
        raw = Path(cfg[section].name_or_path)
        if not raw.is_absolute() and (Path(path).resolve().parent / raw).exists():
            cfg[section].name_or_path = str((Path(path).resolve().parent / raw).resolve())
    validate_config(cfg)
    validate_prefix_contract(payload, cfg)
    metadata = _release_action_metadata(payload, cfg)
    if use_ema:
        state = payload.get("jam_ema_state")
        if state is None:
            raise ValueError("EMA weights requested but this checkpoint contains no EMA")
    else:
        state = {key.removeprefix("model."): value for key, value in payload["state_dict"].items() if key.startswith("model.")}
    stats = {"min": state["action_head.action_min"], "max": state["action_head.action_max"]}
    stats.update(metadata)
    if cfg.action_head.normalization.get("mode", "minmax") in {"mean_std", "quantile"}:
        for key in ("center", "scale"):
            state_key = f"action_head.action_{key}"
            if state_key not in state:
                raise ValueError(f"mean_std checkpoint is missing {state_key}")
            stats[key] = state[state_key]
    if cfg.data.adapter == 'robotwin':
        future = metadata.get('command_delta')
        if not isinstance(future, dict):
            raise ValueError('command_delta checkpoint is missing future statistics identity')
        stats['command_delta'] = dict(future,
            center=state['action_head.future_center'], scale=state['action_head.future_scale'])
    model = build_model(cfg, stats, init_from_config_only=True)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval(), cfg, payload
