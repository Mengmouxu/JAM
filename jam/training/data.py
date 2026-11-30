"""One loader/sampler pipeline; dataset-specific I/O stays inside adapters."""

from functools import partial
import math
import os

import torch
from torch.utils.data import DataLoader

from ..data import (
    EpisodeSubsetAdapter,
    LIBEROFastWAMDataset,
    RoboTwinDataset,
    UnifiedSequenceDataset,
    collate_seq,
    sources_from_config,
    split_episode_indices_by_task,
)
from ..data.sampling import UniformAnchorBatchSampler
from .runtime import initialize_data_worker


def build_adapter(cfg, sources):
    data = cfg.data
    cameras = tuple(
        dict.fromkeys(key for source in sources for key in source.camera_keys)
    )
    if {source.adapter for source in sources} != {data.adapter}:
        raise ValueError(
            "all logical sources in this config must share the configured physical adapter"
        )
    if data.adapter == "libero":
        cache = data.frame_cache
        return LIBEROFastWAMDataset(
            data.root,
            suites=list(data.suites),
            img_size=cfg.image_size,
            camera_keys=cameras,
            action_gripper_mode="env",
            frame_cache_mode=cache.mode,
            frame_cache_dir=cache.path,
            frame_cache_timeout_sec=cache.timeout_seconds,
        )
    if data.adapter == "robotwin":
        fps = {float(source.native_fps) for source in sources}
        if len(fps) != 1:
            raise ValueError("RoboTwin sources must preserve their recorded native FPS")
        return RoboTwinDataset(
            data.root,
            tasks=data.tasks,
            subsets=list(data.subsets),
            img_size=cfg.image_size,
            camera_keys=cameras,
            instruction_key=data.instruction_key,
            instruction_variant=data.instruction_variant,
            reference_fps=next(iter(fps)),
            controls_root=data.get("controls_root"),
            action_fps=sources[0].control_fps,
            quality_report=data.get("quality_report"),
            action_space=data.action_space,
        )
    raise ValueError("data.adapter must be libero or robotwin")


def distributed_process_info(devices):
    """Resolve ranks before Lightning initializes its process group."""
    local_world = int(devices) if isinstance(devices, int) else len(devices)
    world = int(os.environ.get("WORLD_SIZE", local_world))
    node = int(os.environ.get("NODE_RANK", os.environ.get("GROUP_RANK", 0)))
    local = int(os.environ.get("LOCAL_RANK", 0))
    rank = int(os.environ.get("RANK", node * local_world + local))
    if world < 1 or not 0 <= rank < world:
        raise ValueError(f"invalid distributed rank {rank} for world size {world}")
    return rank, world


def build_loaders(cfg, *, rank=None, world_size=None):
    sources = sources_from_config(
        cfg.data, action_horizon=cfg.action_head.action_chunk_size
    )
    adapter = build_adapter(cfg, sources)
    validation_enabled = cfg.data.get("validation_enabled", True)
    if validation_enabled:
        train_indices, val_indices = split_episode_indices_by_task(
            adapter.episodes,
            validation_episodes_per_task=cfg.data.validation_episodes_per_task,
            seed=cfg.data.validation_seed,
            stratify_subsets=cfg.data.adapter == "robotwin" and any(source.subsets is not None for source in sources),
        )
        if not val_indices:
            raise ValueError(
                "validation needs held-out episodes; train/validation overlap is forbidden"
            )
    else:
        train_indices, val_indices = tuple(range(len(adapter.episodes))), ()
    default_rank, default_world = distributed_process_info(cfg.train.devices)
    world_size = default_world if world_size is None else world_size
    rank = default_rank if rank is None else rank
    global_batch = int(cfg.train.batch_size) * world_size
    datasets, loaders = [], []
    specifications = [
        (True, EpisodeSubsetAdapter(adapter, train_indices), cfg.train.steps_per_epoch),
    ]
    if validation_enabled:
        validation_steps = max(1, math.ceil(cfg.train.validation_windows / global_batch))
        specifications.append(
            (False, EpisodeSubsetAdapter(adapter, val_indices), validation_steps)
        )
    for is_train, subset, steps in specifications:
        dataset = UnifiedSequenceDataset(
            adapters={cfg.data.adapter: subset},
            sources=sources,
            nominal_length=steps * global_batch,
        )
        dataset.uniform_anchor_sampling = True
        sampler = UniformAnchorBatchSampler(
            dataset,
            batch_size=cfg.train.batch_size,
            steps_per_epoch=steps,
            seed=cfg.seed if is_train else cfg.data.validation_seed,
            rank=rank,
            world_size=world_size,
        )
        workers = cfg.train.workers if is_train else cfg.train.validation_workers
        options = dict(
            num_workers=workers,
            pin_memory=torch.cuda.is_available(),
            persistent_workers=workers > 0,
            worker_init_fn=partial(initialize_data_worker, rank=rank),
        )
        if workers:
            options["prefetch_factor"] = cfg.train.prefetch_factor
        loaders.append(
            DataLoader(
                dataset,
                batch_sampler=sampler,
                collate_fn=partial(collate_seq, compact_images=True),
                **options,
            )
        )
        datasets.append(dataset)
    validation_loader = loaders[1] if validation_enabled else None
    statistics = datasets[0].get_action_stats()
    if cfg.data.adapter == 'robotwin':
        statistics['command_delta'] = adapter.get_command_delta_stats(sources, episode_indices=train_indices)
    return loaders[0], validation_loader, statistics
