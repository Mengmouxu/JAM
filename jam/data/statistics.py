"""Streaming population statistics for native action labels.

Accumulators use FP64 Chan merges; public moments are frozen FP32 values.
Statistics never sample clips, so padding and repeated horizon tokens have no
weight in the population. A count denotes arm-transitions for pooled robots.
"""
import hashlib
import json

import numpy as np


STATISTICS_VERSION = 3
MOMENT_KEYS = ('min', 'max', 'mean', 'std')


def statistics_id(spec):
    """Fingerprint selected files, split, units and label representation."""
    return hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(',', ':')).encode()).hexdigest()


def selected_episode_indices(episode_count, episode_indices):
    indices = tuple(range(episode_count)) if episode_indices is None else tuple(sorted(set(int(i) for i in episode_indices)))
    if not indices:
        raise ValueError('Action statistics require at least one episode')
    if min(indices) < 0 or max(indices) >= episode_count:
        raise IndexError('Action-statistics episode index is out of range')
    return indices


def minmax_projection(stats):
    """Keep the historic four-key public contract."""
    return {key: stats[key] for key in ('min', 'max', 'count', 'action_space')}


def decode_statistics(payload):
    result = dict(payload)
    for key in MOMENT_KEYS:
        result[key] = np.asarray(payload[key], dtype=np.float32)
    for key in ('q01', 'q99'):
        if key in payload:
            result[key] = np.asarray(payload[key], dtype=np.float32)
    result['count'] = int(payload['count'])
    return result


class ActionMoments:
    """Merge finite [N,A] batches without retaining the training population."""

    def __init__(self, *, quantiles=False):
        self.count = 0
        self.mean = self.m2 = self.minimum = self.maximum = None
        self._quantile_values = [] if quantiles else None

    def _merge(self, count, mean, m2, minimum, maximum):
        if not count:
            return
        if not self.count:
            self.count = int(count)
            self.mean, self.m2 = mean.copy(), m2.copy()
            self.minimum, self.maximum = minimum.copy(), maximum.copy()
            return
        if self.mean.shape != mean.shape:
            raise ValueError('Inconsistent action dimensions in statistics')
        total = self.count + count
        delta = mean - self.mean
        self.m2 += m2 + delta * delta * (self.count * count / total)
        self.mean += delta * (count / total)
        self.minimum = np.minimum(self.minimum, minimum)
        self.maximum = np.maximum(self.maximum, maximum)
        self.count = int(total)

    def update(self, actions):
        values = np.asarray(actions, dtype=np.float64)
        if values.ndim != 2:
            raise ValueError(f'Expected episode actions [T,A], got {values.shape}')
        if not np.isfinite(values).all():
            raise ValueError('Action statistics require finite valid labels')
        if not len(values):
            return
        if self._quantile_values is not None:
            self._quantile_values.append(values.astype(np.float32))
        mean = values.mean(axis=0)
        centered = values - mean
        self._merge(len(values), mean, np.sum(centered * centered, axis=0),
                    values.min(axis=0), values.max(axis=0))

    def merge_statistics(self, stats):
        """Count-weighted population merge of already materialized moments."""
        count = int(stats['count'])
        mean = np.asarray(stats['mean'], dtype=np.float64)
        std = np.asarray(stats['std'], dtype=np.float64)
        self._merge(count, mean, std * std * count,
                    np.asarray(stats['min'], dtype=np.float64),
                    np.asarray(stats['max'], dtype=np.float64))

    def result(self):
        if not self.count:
            raise RuntimeError('No valid action intervals found for normalization')
        return dict(min=self.minimum.astype(np.float32), max=self.maximum.astype(np.float32),
                    mean=self.mean.astype(np.float32),
                    std=np.sqrt(np.maximum(self.m2 / self.count, 0)).astype(np.float32),
                    count=self.count)

    def payload(self, *, action_space, gripper_encoding, identity, tiles=1):
        result = self.result()
        if self._quantile_values is not None:
            q01, q99 = np.quantile(np.concatenate(self._quantile_values), [.01, .99], axis=0)
            result.update(q01=np.tile(q01.astype(np.float32), int(tiles)).tolist(),
                          q99=np.tile(q99.astype(np.float32), int(tiles)).tolist())
        for key in MOMENT_KEYS:
            result[key] = np.tile(result[key], int(tiles)).tolist()
        result.update(action_space=action_space, gripper_encoding=gripper_encoding,
                      statistics_id=identity)
        return result
