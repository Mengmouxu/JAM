"""Shuffled native-transition streams and retained causal supervision math."""

import hashlib
import os

import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import Sampler


def _stable_u32(value):
    digest = hashlib.sha256(str(value).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], byteorder="little", signed=False)


def _distributed_rank_world(rank, world_size):
    if rank is None:
        if dist.is_available() and dist.is_initialized():
            rank = dist.get_rank()
        else:
            rank = int(os.environ.get("RANK", 0))
    if world_size is None:
        if dist.is_available() and dist.is_initialized():
            world_size = dist.get_world_size()
        else:
            world_size = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(rank)
    world_size = int(world_size)
    if world_size <= 0 or not 0 <= rank < world_size:
        raise ValueError(
            f"Invalid distributed rank/world_size: rank={rank}, world_size={world_size}"
        )
    return rank, world_size


class UniformAnchorBatchSampler(Sampler):
    """Continuous shuffled native anchors with deterministic global sharding.

    A single source uses the original LIBERO stream exactly. Multiple logical
    sources must have the same tensor signature. Their weights specify source
    probabilities, independent of episode length; each source has its own
    continuous all-anchor permutation cycle.
    """

    manages_distributed_sharding = True

    def __init__(
        self,
        dataset,
        *,
        batch_size,
        steps_per_epoch,
        seed=0,
        rank=None,
        world_size=None,
        epoch=0,
    ):
        sources = tuple(dataset.sources)
        if not sources:
            raise ValueError("uniform anchors require at least one source")
        if len(sources) > 1:
            signature = sources[0].batch_signature
            if any(source.batch_signature != signature for source in sources[1:]):
                raise ValueError(
                    "Uniform anchors require the same tensor signature for every source; "
                    "run different view/image/horizon/action shapes in separate loaders"
                )
            if len({source_horizon_lag(source) for source in sources}) != 1:
                raise ValueError(
                    "Uniform anchors require the same physical horizon lag and text weight shape"
                )
            if len({int(source.sample_stride) for source in sources}) != 1:
                raise ValueError(
                    "Uniform anchors require the same observation stride within a loader"
                )
        self.batch_size = int(batch_size)
        self.steps_per_epoch = int(steps_per_epoch)
        self.seed, self.epoch = int(seed), int(epoch)
        self.rank, self.world_size = _distributed_rank_world(rank, world_size)
        if self.batch_size < 1 or self.steps_per_epoch < 1 or self.epoch < 0:
            raise ValueError(
                "batch_size/steps_per_epoch must be positive and epoch non-negative"
            )
        self._ends, self._totals, self._starts = [], [], []
        for source_id, source in enumerate(sources):
            stride = int(source.sample_stride)
            counts = np.maximum(
                np.asarray(dataset.source_episode_lengths(source_id)) - stride, 0
            )
            if counts.ndim != 1 or not len(counts):
                raise ValueError("source episode lengths must be a non-empty vector")
            provider = getattr(dataset, "source_episode_starts", None)
            starts = provider(source_id) if provider is not None else None
            if starts is not None:
                if len(starts) != len(counts):
                    raise ValueError("eligible starts must match source episodes")
                starts = [np.asarray(values, dtype=np.int64) for values in starts]
                for values, count in zip(starts, counts):
                    if values.ndim != 1 or np.any(values < 0) or np.any(values >= count) or np.any(np.diff(values) <= 0):
                        raise ValueError("eligible starts must be sorted unique native indices")
                counts = np.asarray([len(values) for values in starts], dtype=np.int64)
            self._starts.append(starts)
            ends = counts.cumsum()
            total = int(ends[-1])
            if total < 1:
                raise ValueError(f"Source {source_id} has no valid transitions")
            self._ends.append(ends)
            self._totals.append(total)
        # These retain the single-source sampler's diagnostic attributes.
        self.counts = np.diff(np.r_[0, self._ends[0]])
        self.ends, self.total = self._ends[0], self._totals[0]
        weights = np.asarray(
            [getattr(source, "weight", 1.0) for source in sources], dtype=np.float64
        )
        if not np.isfinite(weights).all() or np.any(weights <= 0):
            raise ValueError("Source weights must be finite and positive")
        self._source_cdf = np.cumsum(weights / weights.sum())
        self._source_cdf[-1] = 1.0

    def _native_start(self, source, episode, offset):
        starts = self._starts[source]
        return int(offset if starts is None else starts[episode][offset])

    def __len__(self):
        return self.steps_per_epoch

    def set_epoch(self, epoch):
        if int(epoch) < 0:
            raise ValueError("epoch must be non-negative")
        self.epoch = int(epoch)

    def __iter__(self):
        if len(self._totals) == 1:
            yield from self._iter_one_source()
        else:
            yield from self._iter_sources()


    def _iter_one_source(self):
        size = self.batch_size * self.world_size
        cycle, offset = divmod(self.epoch * self.steps_per_epoch * size, self.total)
        keys = np.random.default_rng(self.seed + cycle * 100003).permutation(self.total)
        for _ in range(self.steps_per_epoch):
            chosen = []
            while len(chosen) < size:
                take = min(size - len(chosen), self.total - offset)
                chosen.extend(keys[offset : offset + take])
                offset += take
                if offset == self.total:
                    cycle += 1
                    offset = 0
                    keys = np.random.default_rng(
                        self.seed + cycle * 100003
                    ).permutation(self.total)
            ids = np.asarray(
                chosen[self.rank * self.batch_size : (self.rank + 1) * self.batch_size]
            )
            episodes = np.searchsorted(self.ends, ids, side="right")
            begin = np.r_[0, self.ends[:-1]][episodes]
            yield [
                (0, int(episode), self._native_start(0, int(episode), int(start)))
                for episode, start in zip(episodes, ids - begin)
            ]

    def _iter_sources(self):
        size = self.batch_size * self.world_size
        source_count = len(self._totals)
        rng = np.random.default_rng(_stable_u32(f"{self.seed}:uniform_source_mixture"))
        consumed = np.zeros(source_count, dtype=np.int64)
        remaining = self.epoch * self.steps_per_epoch * size
        # Replay only source draws, in bounded chunks, to resume each source's
        # independent cycle without materializing previous epochs' sample keys.
        while remaining:
            count = min(remaining, 65536)
            selected = np.searchsorted(
                self._source_cdf, rng.random(count), side="right"
            )
            consumed += np.bincount(selected, minlength=source_count)
            remaining -= count
        cycles, offsets, pools = [], [], []
        for source_id, total in enumerate(self._totals):
            cycle, offset = divmod(int(consumed[source_id]), total)
            cycles.append(cycle)
            offsets.append(offset)
            pools.append(
                np.random.default_rng(
                    self.seed + source_id * 1000003 + cycle * 100003
                ).permutation(total)
            )
        for _ in range(self.steps_per_epoch):
            selected = np.searchsorted(self._source_cdf, rng.random(size), side="right")
            batch = [None] * size
            for source_id in np.unique(selected):
                source_id = int(source_id)
                positions = np.flatnonzero(selected == source_id)
                chosen = []
                total = self._totals[source_id]
                while len(chosen) < len(positions):
                    take = min(len(positions) - len(chosen), total - offsets[source_id])
                    chosen.extend(
                        pools[source_id][offsets[source_id] : offsets[source_id] + take]
                    )
                    offsets[source_id] += take
                    if offsets[source_id] == total:
                        cycles[source_id] += 1
                        offsets[source_id] = 0
                        pools[source_id] = np.random.default_rng(
                            self.seed + source_id * 1000003 + cycles[source_id] * 100003
                        ).permutation(total)
                ids = np.asarray(chosen)
                ends = self._ends[source_id]
                episodes = np.searchsorted(ends, ids, side="right")
                begin = np.r_[0, ends[:-1]][episodes]
                for position, episode, start in zip(positions, episodes, ids - begin):
                    batch[int(position)] = (source_id, int(episode), self._native_start(source_id, int(episode), int(start)))
            first = self.rank * self.batch_size
            yield batch[first : first + self.batch_size]


def coverage_weights(start, stride, length, lag):
    """Inverse number of all-start windows containing each horizon-h anchor."""
    if int(stride) < 1 or not 1 <= int(lag) < int(length):
        raise ValueError("coverage lag must fit within the source sequence")
    slots = length - lag
    anchors = int(start) + torch.arange(slots) * int(stride)
    return (
        1.0
        / (anchors.div(int(stride), rounding_mode="floor") + 1).clamp_max(slots).float()
    )


def source_horizon_lag(source):
    """Observation steps to the endpoint of H physical action intervals."""
    span = int(getattr(source, "prediction_frame_horizon", source.action_horizon)) * int(source.effective_action_stride)
    stride = int(source.sample_stride)
    lag, remainder = divmod(span, stride)
    if remainder or lag < 1:
        raise ValueError(
            "Uniform anchor action horizon must align with observation stride"
        )
    if lag >= int(source.sequence_length):
        raise ValueError(
            "Uniform anchor action horizon must fit within the source sequence"
        )
    return lag


def uniform_anchor_text_factor(lengths, source):
    """World/Policy anchor mass ratio, measured in native frames, not tokens."""
    source_horizon_lag(source)
    lengths = np.asarray(lengths, dtype=np.int64)
    world_mass = np.maximum(lengths - int(source.sample_stride), 0).sum()
    span = int(getattr(source, "prediction_frame_horizon", source.action_horizon)) * int(source.effective_action_stride)
    text_mass = np.maximum(lengths - span, 0).sum()
    if text_mass == 0:
        raise ValueError("No episode contains a complete action horizon")
    return float(world_mass / text_mass)


def balanced_context_weights(batch, valid, max_context, factor=1.0):
    """Uniform (physical anchor, available context), including capped duplicates.

    At physical anchor t there are c=min(floor(t/s)+1,n) possible window
    starts. Context h<K occurs once; h=K occurs c-K+1 times. Weight each
    occurrence by 1/(min(c,K)*multiplicity), then apply horizon mass factor.
    """
    n = valid.shape[1]
    device = valid.device
    starts = batch["start_idx"].to(device)[:, None]
    stride = batch["sample_stride"].to(device).reshape(-1, 1)
    j = torch.arange(n, device=device)[None, :]
    c = (starts.div(stride, rounding_mode="floor") + j + 1).clamp_max(n)
    C = c.clamp_max(max_context)
    multiplicity = torch.where(
        j + 1 >= max_context, (c - max_context + 1).clamp_min(1), 1
    )
    return torch.as_tensor(factor, device=device) * 1.0 / (C * multiplicity).float()


def latent_horizon_targets(z, batch, lag):
    """Live cumulative displacement; exclude invalid/cross-episode intervals.

    Far-horizon targets require future observations, not longer action labels.
    Check intermediate frames too, so equal endpoint IDs cannot hide a boundary.
    """
    if not 1 <= lag < z.shape[1]:
        raise ValueError("latent horizon must fit within the sequence")
    frames = batch["seq_valid_mask"].bool()
    valid = frames.unfold(1, lag + 1, 1).all(-1)
    if batch.get("episode_ids") is not None:
        ids = batch["episode_ids"].unfold(1, lag + 1, 1)
        valid &= (ids == ids[..., :1]).all(-1)
    if batch.get("pad_mask") is not None:
        valid &= batch["pad_mask"].bool().unfold(1, lag, 1).all(-1)
    valid &= batch.get(
        "entity_valid", torch.ones(z.shape[0], 1, device=z.device, dtype=torch.bool)
    ).all(-1, keepdim=True)
    delta = z[:, lag:].float() - z[:, :-lag].float()
    return delta.masked_fill(~valid[..., None], 0), valid


def horizon_targets(z, batch, lag, action_steps):
    """Live interval displacement with complete native-action supervision."""
    delta, valid = latent_horizon_targets(z, batch, lag)
    valid &= batch["action_valid"][:, : valid.shape[1], :action_steps].all(-1)
    return delta.masked_fill(~valid[..., None], 0), valid


def causal_world_hidden(predictor, z, batch, valid, *, actions, action_mask):
    """One teacher-forced causal sequence; every valid position predicts next z.

    Actions stay local to each state's outgoing native interval. Causal state
    attention can relay past conditions, never future observations or actions.
    """
    n = valid.shape[1]
    frames = batch["seq_valid_mask"][:, :n].bool()
    times = batch["frame_time"][:, :n].float()
    metadata = dict(state_time=(times - times[:, :1]).masked_fill(~frames, 0),
                    state_valid=frames)
    if batch.get("episode_ids") is not None:
        metadata["episode_ids"] = batch["episode_ids"][:, :n]
    if getattr(predictor, "physical_time", False):
        metadata["action_time"] = batch["action_time"][:, :n, :actions.shape[-2]]
    mask = action_mask[:, :n].bool() & frames[..., None]
    hidden = predictor.encode_world_history(
        z[:, :n], actions=actions[:, :n].masked_fill(~mask[..., None], 0),
        action_mask=mask, **metadata)
    return hidden.masked_fill(~valid[..., None], 0) + hidden.sum() * 0


def weighted_anchor_mean(values, valid, weights):
    """Unbiased all-start objective: sum weights / B, never self-normalize."""
    if values.shape[:2] != valid.shape:
        raise ValueError("loss and validity shapes disagree")
    token = values.float().flatten(2).mean(-1) if values.ndim > 2 else values.float()
    return (token.masked_fill(~valid, 0) * weights.to(token)).sum() / valid.shape[0]


def causal_policy_hidden(
    predictor,
    z,
    batch,
    valid,
    *,
    max_context,
    training,
    text_tokens,
    text_mask,
    shared=False,
):
    n = valid.shape[1]
    if max_context != n:
        raise ValueError("Shared-prefix optimization is restricted to K=n")
    frames = batch["seq_valid_mask"][:, :n].bool()
    times = batch["frame_time"][:, :n].float()
    times = (times - times[:, :1]).masked_fill(~frames, 0)
    kwargs = dict(state_time=times, state_valid=frames, context_window=n)
    if batch.get("episode_ids") is not None:
        kwargs["episode_ids"] = batch["episode_ids"][:, :n]
    h = predictor._encode_history(z[:, :n], text_tokens, text_mask, **kwargs)
    output = h.masked_fill(~valid[..., None], 0) + h.sum() * 0
    lengths = (torch.arange(n, device=z.device)[None, :] + 1).expand_as(valid)[valid]
    return output, lengths
