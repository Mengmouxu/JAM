"""Source-keyed sequence dispatch, episode subsets and canonical collation."""

import hashlib
from dataclasses import replace

import numpy as np
import torch
from torch.utils.data import Dataset

from .statistics import (
    ActionMoments,
    minmax_projection,
    selected_episode_indices,
    statistics_id,
)

from .sampling import (
    _stable_u32,
    coverage_weights,
    source_horizon_lag,
    uniform_anchor_text_factor,
)


def _sample_frame_indices(source, episode_length, start_idx):
    start_idx, episode_length = int(start_idx), int(episode_length)
    if not 0 <= start_idx < episode_length:
        raise IndexError(
            f"start_idx={start_idx} is outside episode length {episode_length}"
        )
    available = min(
        int(source.sequence_length),
        1 + (episode_length - 1 - start_idx) // int(source.sample_stride),
    )
    return (
        start_idx + np.arange(available, dtype=np.int64) * int(source.sample_stride)
    ).tolist()


def _build_sample(
    source,
    episode,
    start_idx,
    views,
    frame_time,
    rates,
    *,
    rate_start=0,
    complete_action_anchors=False,
    augment=False,
    action_time=None,
    action_anchor_indices=None,
    extra=None,
):
    """Pack one clip from images, physical times and native command/pose labels.

    Action tails may extend beyond this clip, but never beyond the episode's
    observed endpoints. Padded states own no actions or transitions.
    """
    length, horizon = int(source.sequence_length), int(source.action_horizon)
    stride, action_stride = int(source.sample_stride), int(
        source.effective_action_stride
    )
    seq_real = torch.stack(views, dim=1)
    real_count = len(seq_real)
    seq = seq_real.new_zeros(length, *seq_real.shape[1:])
    seq[:real_count] = seq_real
    transition_count = length - 1
    transition_valid = torch.arange(transition_count) < max(real_count - 1, 0)
    expected_dt = stride / float(source.native_fps)
    transition_dt = torch.full((transition_count,), expected_dt, dtype=torch.float32)
    if real_count > 1:
        transition_dt[: real_count - 1] = (
            frame_time[1:real_count] - frame_time[: real_count - 1]
        )
    out = {
        "seq": seq,
        "seq_valid_mask": torch.arange(length) < real_count,
        "pad_mask": transition_valid,
        "seq_len": torch.tensor(real_count, dtype=torch.long),
        "text": str(episode["text"]),
        "suite": str(episode.get("suite", episode["task"])),
        "task": str(episode["task"]),
        "episode_index": torch.tensor(int(episode["episode_index"]), dtype=torch.long),
        "start_idx": torch.tensor(start_idx, dtype=torch.long),
        "frame_time": frame_time,
        "transition_dt": transition_dt,
        "camera_role_ids": torch.tensor(source.camera_role_ids, dtype=torch.long),
    }
    if extra:
        out.update(extra)
    if augment:
        out["image_aug_brightness"] = torch.tensor(
            (torch.rand(1).item() - 0.5) * 0.3, dtype=torch.float32
        )
        out["image_aug_contrast"] = torch.tensor(
            1 + (torch.rand(1).item() - 0.5) * 0.4, dtype=torch.float32
        )
    anchors = (int(start_idx) + np.arange(transition_count, dtype=np.int64) * stride
               if action_anchor_indices is None else np.asarray(action_anchor_indices, dtype=np.int64))
    if anchors.shape != (transition_count,):
        raise ValueError("action_anchor_indices must name each visual transition")
    rate_indices = (
        anchors[:, None]
        + np.arange(horizon, dtype=np.int64)[None, :] * action_stride
    )
    local_indices = rate_indices - int(rate_start)
    valid = (
        transition_valid.numpy()[:, None]
        & (local_indices >= 0)
        & (local_indices < len(rates))
    )
    if complete_action_anchors:
        valid = np.broadcast_to(valid.all(axis=1, keepdims=True), valid.shape).copy()
    action_target = torch.zeros(
        transition_count, horizon, int(source.action_dim), dtype=torch.float32
    )
    if bool(valid.any()):
        action_target[torch.from_numpy(valid)] = torch.from_numpy(
            rates[local_indices[valid]]
        )
    if action_time is None:
        action_time = (
            torch.arange(1, horizon + 1, dtype=torch.float32)
            * action_stride
            / source.control_fps
        )
    out.update(
        action_target=action_target,
        action_valid=torch.from_numpy(valid),
        action_time=action_time.repeat(transition_count, 1),
    )
    return out


def split_episode_indices_by_task(
    episodes,
    *,
    validation_episodes_per_task,
    seed,
    stratify_subsets=False,
):
    """Deterministic task holdout, optionally stratified by (task, subset)."""
    validation_episodes_per_task = int(validation_episodes_per_task)
    if validation_episodes_per_task < 0:
        raise ValueError("validation_episodes_per_task must be non-negative")
    if validation_episodes_per_task == 0:
        return tuple(range(len(episodes))), ()

    groups = {}
    for index, episode in enumerate(episodes):
        task = str(episode.get("task", "")).strip()
        if not task:
            task = "%s:%s" % (
                episode.get("suite", episode.get("subset", "")),
                str(episode.get("text", "")).strip().lower(),
            )
        if stratify_subsets:
            subset = str(episode.get("subset", "")).strip()
            if not subset:
                raise ValueError("subset-stratified validation requires episode subset metadata")
            task = (task, subset)
        groups.setdefault(task, []).append(index)

    validation = []
    for task, indices in sorted(groups.items()):
        if len(indices) <= validation_episodes_per_task:
            raise ValueError(
                f"Task {task!r} has {len(indices)} episodes, but holding out "
                f"{validation_episodes_per_task} would leave no training episode"
            )
        rng = np.random.default_rng(
            _stable_u32(f"{int(seed)}:{task}:validation_episode_split")
        )
        validation.extend(
            rng.choice(
                np.asarray(indices, dtype=np.int64),
                size=validation_episodes_per_task,
                replace=False,
            ).tolist()
        )

    validation = tuple(sorted(int(index) for index in validation))
    validation_set = set(validation)
    train = tuple(
        index for index in range(len(episodes)) if index not in validation_set
    )
    return train, validation


class EpisodeSubsetAdapter:
    """Expose selected episodes while sharing the underlying data and caches."""

    def __init__(self, adapter, episode_indices):
        self.adapter = adapter
        self.episode_indices = tuple(int(index) for index in episode_indices)
        if not self.episode_indices:
            raise ValueError("EpisodeSubsetAdapter requires at least one episode")
        episode_count = len(adapter.episode_lengths)
        if min(self.episode_indices) < 0 or max(self.episode_indices) >= episode_count:
            raise IndexError("Episode subset index is outside the underlying adapter")
        self.episodes = tuple(adapter.episodes[index] for index in self.episode_indices)
        self.episode_lengths = tuple(
            int(adapter.episode_lengths[index]) for index in self.episode_indices
        )
        self.episode_task_ids = tuple(
            adapter.episode_task_ids[index] for index in self.episode_indices
        )

    def set_epoch(self, epoch):
        setter = getattr(self.adapter, "set_epoch", None)
        if setter is not None:
            setter(epoch)

    def get_sample(self, source, episode_id, start_idx):
        return self.adapter.get_sample(
            source,
            self.episode_indices[int(episode_id)],
            start_idx,
        )

    def valid_sequence_starts(self, source, episode_id):
        provider = getattr(self.adapter, "valid_sequence_starts", None)
        return None if provider is None else provider(source, self.episode_indices[int(episode_id)])

    def get_action_stats(self, sources=None, *, episode_indices=None):
        indices = self.episode_indices
        if episode_indices is not None:
            local = selected_episode_indices(len(indices), episode_indices)
            indices = tuple(indices[index] for index in local)
        return self.adapter.get_action_stats(sources, episode_indices=indices)

    def get_action_minmax_stats(self, sources=None, *, episode_indices=None):
        return minmax_projection(
            self.get_action_stats(sources, episode_indices=episode_indices)
        )


class UnifiedSequenceDataset(Dataset):
    """Dispatch source-aware sample keys to dataset-specific adapters.

    A sample key is ``(source_id, episode_id, native_start_index)``. Logical
    sources can share one physical adapter, so alternate FPS and camera subsets
    reuse the same metadata, parquet handles, videos, and frame memmaps.

    """

    def __init__(self, *, adapters, sources, nominal_length):
        self.adapters = dict(adapters)
        self.sources = tuple(sources)
        self.nominal_length = int(nominal_length)
        self._epoch = 0
        if self.nominal_length <= 0:
            raise ValueError("UnifiedSequenceDataset nominal_length must be positive")
        if not self.sources:
            raise ValueError("UnifiedSequenceDataset requires at least one source")
        names = [source.name for source in self.sources]
        if len(set(names)) != len(names):
            raise ValueError(f"Dataset source names must be unique, got {names}")
        missing = sorted(
            {source.adapter for source in self.sources} - set(self.adapters)
        )
        if missing:
            raise ValueError(f"Missing dataset adapters: {missing}")
        self._source_indices = tuple(self._select_source_episodes(source) for source in self.sources)

    def _select_source_episodes(self, source):
        """Indices are local to the shared adapter (or its training/val view)."""
        adapter = self.adapters[source.adapter]
        lengths = getattr(adapter, "episode_lengths", getattr(adapter, "lengths", None))
        if lengths is None:
            raise TypeError(f"Adapter {source.adapter!r} does not expose episode_lengths")
        subsets = getattr(source, "subsets", None)
        if subsets is None:
            return tuple(range(len(lengths)))
        episodes = getattr(adapter, "episodes", None)
        if episodes is None or len(episodes) != len(lengths):
            raise ValueError(f"Source {source.name!r} subset selection requires episode metadata")
        present = {episode.get("subset") for episode in episodes}
        missing = set(subsets) - present
        if missing:
            raise ValueError(f"Source {source.name!r} has missing subset populations: {sorted(missing)}")
        return tuple(i for i, episode in enumerate(episodes) if episode.get("subset") in subsets)

    def source_episode_indices(self, source_id):
        """Map source-local sample keys to this dataset's shared adapter."""
        if not 0 <= int(source_id) < len(self.sources):
            raise IndexError("Source index is outside the dataset")
        return self._source_indices[int(source_id)]

    def __len__(self):
        return self.nominal_length

    def set_epoch(self, epoch):
        self._epoch = int(epoch)
        for adapter in self.adapters.values():
            setter = getattr(adapter, "set_epoch", None)
            if setter is not None:
                setter(epoch)

    def source_episode_lengths(self, source_id):
        source = self.sources[int(source_id)]
        adapter = self.adapters[source.adapter]
        lengths = getattr(adapter, "episode_lengths", getattr(adapter, "lengths", None))
        if lengths is None:
            raise TypeError(
                f"Adapter {source.adapter!r} does not expose episode_lengths"
            )
        return tuple(lengths[index] for index in self.source_episode_indices(source_id))

    def source_episode_starts(self, source_id):
        source = self.sources[int(source_id)]
        adapter = self.adapters[source.adapter]
        provider = getattr(adapter, "valid_sequence_starts", None)
        if provider is None:
            return None
        values = [provider(source, i) for i in self.source_episode_indices(source_id)]
        if all(item is None for item in values):
            return None
        return [np.arange(max(0, int(n) - int(source.sample_stride)), dtype=np.int64)
                if item is None else item for n, item in zip(self.source_episode_lengths(source_id), values)]


    def __getitem__(self, key):
        if not isinstance(key, (tuple, list)) or len(key) != 3:
            raise TypeError(
                "UnifiedSequenceDataset expects "
                "(source_id, episode_id, start_idx) sample keys"
            )
        source_id, episode_id, start_idx = (int(value) for value in key[:3])
        indices = self.source_episode_indices(source_id)
        if not 0 <= episode_id < len(indices):
            raise IndexError("Source-local episode index is outside the selected population")
        adapter_episode_id = indices[episode_id]
        source = self.sources[source_id]
        sample = dict(
            self.adapters[source.adapter].get_sample(source, adapter_episode_id, start_idx)
        )
        sample.update(
            {
                "source_id": torch.tensor(source_id, dtype=torch.long),
                "source_name": source.name,
                "effective_fps": torch.tensor(
                    source.effective_fps, dtype=torch.float32
                ),
                "sample_stride": torch.tensor(source.sample_stride, dtype=torch.long),
                "entity_valid": sample.get(
                    "entity_valid", torch.ones(source.action_dim // source.action_entity_dim, dtype=torch.bool)
                ),
            }
        )
        if getattr(self, "uniform_anchor_sampling", False):
            stride, length = int(source.sample_stride), int(source.sequence_length)
            lag = source_horizon_lag(source)
            factor = getattr(self, "policy_sampling_factor", None)
            if factor is None:
                factor = uniform_anchor_text_factor(
                    self.source_episode_lengths(source_id), source
                )
            sample["world_sampling_weight"] = coverage_weights(
                start_idx, stride, length, 1
            )
            sample["policy_sampling_weight"] = (
                coverage_weights(start_idx, stride, length, lag) * factor
            )
        # Diagnostics use the original shared sequence, with no extra image reads.
        episode_length = int(self.source_episode_lengths(source_id)[episode_id])
        task = sample.get("task")
        if task is None:
            task_ids = getattr(self.adapters[source.adapter], "episode_task_ids", None)
            task = "" if task_ids is None else task_ids[adapter_episode_id]
        task = str(task)
        sample["task_key"] = torch.tensor(
            int.from_bytes(hashlib.sha256(task.encode()).digest()[:7], "little"),
            dtype=torch.long,
        )
        sample["episode_key"] = torch.tensor(adapter_episode_id, dtype=torch.long)
        sample["progress"] = (
            int(start_idx)
            + torch.arange(source.sequence_length - 1) * source.sample_stride
        ).float() / max(1, episode_length - 1)
        return sample

    def get_action_stats(self, sources=None, *, episode_indices=None):
        sources = self.sources if sources is None else tuple(sources)
        populations = []
        for adapter_name, adapter in self.adapters.items():
            adapter_sources = tuple(
                source for source in sources if source.adapter == adapter_name
            )
            if not adapter_sources:
                continue
            # Normalization uses each selected training episode once. Source
            # probabilities control sampling, not duplication of these labels.
            selected = episode_indices
            if any(getattr(source, "subsets", None) is not None for source in adapter_sources):
                population = set().union(*(self._select_source_episodes(source) for source in adapter_sources))
                if selected is not None:
                    population.intersection_update(selected_episode_indices(len(adapter.episode_lengths), selected))
                selected = tuple(sorted(population))
                if not selected:
                    raise ValueError("Action statistics require a non-empty selected source population")
            stats = adapter.get_action_stats(
                adapter_sources, episode_indices=selected
            )
            if stats is not None:
                populations.append(stats)
        if not populations:
            raise RuntimeError("No adapter provided action normalization statistics")
        action_spaces = {stats["action_space"] for stats in populations}
        if len(action_spaces) > 1:
            raise ValueError(
                f"Cannot share one action normalizer across action spaces: {sorted(action_spaces)}"
            )
        encodings = {stats["gripper_encoding"] for stats in populations}
        if len(encodings) > 1:
            raise ValueError(
                f"Cannot share one action normalizer across gripper encodings: {sorted(encodings)}"
            )
        moments = ActionMoments()
        unique = {stats["statistics_id"]: stats for stats in populations}
        if len(unique) == 1:
            # Quantiles cannot be reconstructed by merging population moments.
            return dict(next(iter(unique.values())))
        for identity in sorted(unique):
            moments.merge_statistics(unique[identity])
        result = moments.result()
        result.update(
            action_space=next(iter(action_spaces)),
            gripper_encoding=next(iter(encodings)),
            statistics_id=(
                next(iter(unique))
                if len(unique) == 1
                else statistics_id(dict(populations=sorted(unique)))
            ),
        )
        return result

    def get_action_minmax_stats(self, sources=None, *, episode_indices=None):
        return minmax_projection(
            self.get_action_stats(sources, episode_indices=episode_indices)
        )


def collate_seq(batch, *, compact_images=False):
    """Collate fixed-length text-conditioned clips."""
    if not batch:
        raise ValueError("collate_seq requires a non-empty batch")
    if "actions" in batch[0] or "action_mask" in batch[0]:
        raise ValueError(
            "collate_seq accepts only canonical action_target/action_valid/action_time"
        )
    source_names = [item.get("source_name") for item in batch if "source_name" in item]
    sequence_valid = torch.stack(
        [item["seq_valid_mask"] for item in batch],
        dim=0,
    )
    out = {
        "seq_valid_mask": sequence_valid,
        "pad_mask": torch.stack([item["pad_mask"] for item in batch], dim=0),
        "seq_len": torch.stack([item["seq_len"] for item in batch]),
        "text": [item.get("text", "") for item in batch],
        "suite": [item.get("suite", "") for item in batch],
        "episode_index": torch.stack([item["episode_index"] for item in batch]),
        "start_idx": torch.stack([item["start_idx"] for item in batch]),
    }
    out["seq"] = torch.stack([item["seq"] for item in batch], dim=0)
    if source_names:
        out["source_name"] = source_names
    for key in ("task", "subset"):
        if key in batch[0]:
            out[key] = [item[key] for item in batch]
    for key in (
        "source_id",
        "effective_fps",
        "sample_stride",
        "frame_time",
        "transition_dt",
        "world_sampling_weight",
        "policy_sampling_weight",
        "action_target",
        "action_valid",
        "action_time",
        "task_key",
        "episode_key",
        "progress",
        "entity_valid",
        "world_action_steps",
        "prediction_horizon",
        "controls_per_frame",
        "observed_pose",
        "observed_pose_valid",
        "last_action",
        "last_action_valid",
    ):
        if key in batch[0]:
            out[key] = torch.stack([item[key] for item in batch], dim=0)
    if "camera_role_ids" in batch[0]:
        out["camera_role_ids"] = torch.stack(
            [
                torch.as_tensor(item["camera_role_ids"], dtype=torch.long)
                for item in batch
            ],
            dim=0,
        )
    for key in ("image_aug_brightness", "image_aug_contrast"):
        if key in batch[0]:
            out[key] = torch.stack([item[key] for item in batch], dim=0)
    return out
