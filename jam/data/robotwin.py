"""RoboTwin RGB/dense-control I/O with absolute quaternion-pose labels.

Velocity codec functions remain for read-only preparation/replay diagnostics;
they are not training label alternatives.
"""

import json
import hashlib
import os
import threading
from pathlib import Path

import h5py
import numpy as np
import torch
from scipy.spatial.transform import Rotation

from .core import _build_sample, _sample_frame_indices
from .cache import cached_json, file_identity
from .statistics import (ActionMoments, STATISTICS_VERSION, decode_statistics,
                         minmax_projection, selected_episode_indices, statistics_id)
from .preprocessing import _pack_uint8_images
from .sampling import _stable_u32

ROBOTWIN_CAMERA_KEYS = ("head_camera", "left_camera", "right_camera")
ROBOTWIN_CAMERA_ROLE_IDS = (0, 1, 2)
ROBOTWIN_SIMULATION_FPS = 250.0
ROBOTWIN_SAVE_STRIDE = 15
ROBOTWIN_REFERENCE_DT = ROBOTWIN_SAVE_STRIDE / ROBOTWIN_SIMULATION_FPS
ROBOTWIN_REFERENCE_FPS = 1.0 / ROBOTWIN_REFERENCE_DT

def decode_robotwin_rgb_bytes(encoded, *, color_space="legacy"):
    """Decode RoboTwin JPEG bytes back to the original SAPIEN RGB channel order."""
    import cv2

    if isinstance(encoded, np.ndarray):
        encoded = encoded.tobytes()
    buffer = np.frombuffer(bytes(encoded), dtype=np.uint8)
    image = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError("Failed to decode RoboTwin JPEG frame")
    if color_space == "standard_rgb":
        return np.ascontiguousarray(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    if color_space != "legacy":
        raise ValueError(f"Unknown RoboTwin JPEG color encoding: {color_space}")
    # RoboTwin writes SAPIEN RGB arrays directly through OpenCV's BGR API.
    # Keeping imdecode's raw channel order therefore reconstructs the source RGB.
    return np.ascontiguousarray(image, dtype=np.uint8)


def _as_endpose_array(endpose, *, name):
    value = np.asarray(endpose)
    if value.ndim < 1 or value.shape[-1] != 7:
        raise ValueError(f"{name} must end in seven values [xyz, qwxyz], got {value.shape}")
    if not np.isfinite(value).all():
        raise ValueError(f"{name} contains non-finite values")
    quaternion_norm = np.linalg.norm(value[..., 3:], axis=-1)
    if bool(np.any(quaternion_norm <= 1.0e-12)):
        raise ValueError(f"{name} contains a zero quaternion")
    return value


def _quat_wxyz_to_matrix(quaternion):
    quaternion = np.asarray(quaternion, dtype=np.float64)
    quaternion = quaternion / np.linalg.norm(quaternion, axis=-1, keepdims=True)
    quaternion_xyzw = np.concatenate(
        [quaternion[..., 1:], quaternion[..., :1]],
        axis=-1,
    )
    return Rotation.from_quat(quaternion_xyzw).as_matrix()


def endpose_to_world_ee_velocity(
    endpose,
    gripper,
    *,
    reference_fps=ROBOTWIN_REFERENCE_FPS,
):
    """Convert one arm's absolute endpose trajectory to canonical 7D rates."""
    poses = _as_endpose_array(endpose, name="endpose")
    if poses.ndim != 2:
        raise ValueError(f"endpose must have shape [T,7], got {poses.shape}")
    gripper = np.asarray(gripper)
    if gripper.shape not in {(poses.shape[0],), (poses.shape[0], 1)}:
        raise ValueError(
            f"gripper must have shape [{poses.shape[0]}] or [{poses.shape[0]},1], "
            f"got {gripper.shape}"
        )
    fps = float(reference_fps)
    if fps <= 0.0:
        raise ValueError(f"reference_fps must be positive, got {reference_fps}")
    if poses.shape[0] < 2:
        return np.empty((0, 7), dtype=np.result_type(poses.dtype, gripper.dtype, np.float32))

    rotations = _quat_wxyz_to_matrix(poses[:, 3:])
    relative = rotations[1:] @ np.swapaxes(rotations[:-1], -1, -2)
    angular_velocity = Rotation.from_matrix(relative).as_rotvec() * fps
    linear_velocity = (poses[1:, :3] - poses[:-1, :3]) * fps
    next_gripper = gripper.reshape(-1)[1:, None]
    velocity = np.concatenate(
        [linear_velocity, angular_velocity, next_gripper],
        axis=-1,
    )
    dtype = np.result_type(poses.dtype, gripper.dtype, np.float32)
    return velocity.astype(dtype, copy=False)


def bimanual_endpose_to_velocity(
    left_endpose,
    left_gripper,
    right_endpose,
    right_gripper,
    *,
    reference_fps=ROBOTWIN_REFERENCE_FPS,
):
    """Return canonical ``[left 7D, right 7D]`` action rates."""
    left = endpose_to_world_ee_velocity(
        left_endpose,
        left_gripper,
        reference_fps=reference_fps,
    )
    right = endpose_to_world_ee_velocity(
        right_endpose,
        right_gripper,
        reference_fps=reference_fps,
    )
    if left.shape[0] != right.shape[0]:
        raise ValueError(
            f"Left/right trajectories have different transition counts: "
            f"{left.shape[0]} and {right.shape[0]}"
        )
    return np.concatenate([left, right], axis=-1)


class _H5HandleCache:
    """Bounded thread/worker-local LRU cache for HDF5 file handles.

    Each DataLoader worker gets its own set of file handles, avoiding the
    overhead of opening/closing recently used files without retaining every
    randomly sampled episode for the worker lifetime.
    """

    def __init__(self, max_handles=8):
        self.max_handles = max(1, int(max_handles))
        self._local = threading.local()

    def get(self, filepath):
        pid = os.getpid()
        if getattr(self._local, "pid", None) != pid:
            # A parent may have sampled data before DataLoader workers fork.
            # Close only this process's inherited descriptor copies and open
            # independent HDF5 handles; never return a fork-inherited handle.
            self.close_all()
            self._local.pid = pid
            self._local.handles = {}
        handles = self._local.handles
        key = os.fspath(filepath)
        if key in handles:
            handle = handles.pop(key)
            if handle.id.valid:
                handles[key] = handle
                return handle
            handle.close()
        while len(handles) >= self.max_handles:
            oldest = handles.pop(next(iter(handles)))
            oldest.close()
        handle = h5py.File(key, "r", swmr=True)
        handles[key] = handle
        return handle

    def close_all(self):
        if hasattr(self._local, "handles"):
            for f in self._local.handles.values():
                try:
                    f.close()
                except Exception:
                    pass
            self._local.handles.clear()


_h5_cache = _H5HandleCache(max_handles=8)


class RoboTwinDataset:
    """Native-control HDF5 adapter; observation sampling is source-defined."""

    _SUPPORTED_SUBSETS = frozenset({
        "aloha-agilex_clean_50",
        "aloha-agilex_randomized_500",
    })


    _EE_KEYS = (
        "endpose/left_endpose",
        "endpose/right_endpose",
        "endpose/left_gripper",
        "endpose/right_gripper",
    )

    def __init__(self, data_dir, tasks=None, subsets=("aloha-agilex_clean_50",),
                 img_size=224, augment=False, augment_hflip=False,
                 camera_keys=ROBOTWIN_CAMERA_KEYS, instruction_key="seen",
                 instruction_variant="random", reference_fps=ROBOTWIN_REFERENCE_FPS,
                 controls_root=None, action_fps=None, quality_report=None,
                 action_space="world_ee_pose_quat"):
        if action_space != 'world_ee_pose_quat':
            raise ValueError('RoboTwin training requires action_space=world_ee_pose_quat')
        self.action_space = action_space
        self.action_entity_dim = 8
        self.data_dir = Path(data_dir)
        preparation = self.data_dir / "_preparation"
        if (preparation / "expected.json").exists():
            expected_episodes = len(json.loads((preparation / "expected.json").read_text()))
            for marker in ("validated.json", "replay_validated.json"):
                if not (preparation / marker).exists():
                    raise ValueError("RoboTwin preparation is incomplete; run check and replay-check before training")
                if json.loads((preparation / marker).read_text())["episodes"] != expected_episodes:
                    raise ValueError("RoboTwin validated population does not match the preparation")
        self.tasks = (str(tasks),) if isinstance(tasks, str) else tuple(str(t) for t in (tasks or ()))
        self.subsets = (subsets,) if isinstance(subsets, str) else tuple(str(s) for s in subsets)
        unknown = sorted(set(self.subsets) - self._SUPPORTED_SUBSETS)
        if not self.subsets or unknown:
            raise ValueError(f"Unsupported RoboTwin subset(s): {unknown or self.subsets}")
        if len(set(self.subsets)) != len(self.subsets):
            raise ValueError(f"Duplicate RoboTwin subsets: {list(self.subsets)}")
        self.img_size = int(img_size)
        self.augment = bool(augment)
        if augment_hflip:
            raise ValueError("augment_hflip=True is unsafe with RoboTwin action labels")
        self.camera_keys = tuple(str(camera) for camera in camera_keys)
        if self.camera_keys != ROBOTWIN_CAMERA_KEYS:
            raise ValueError(f"RoboTwin camera_keys must be {ROBOTWIN_CAMERA_KEYS}")
        self.instruction_key = str(instruction_key or "seen")
        self.instruction_variant = str(instruction_variant or "random").lower()
        self.reference_fps = float(reference_fps)
        if self.reference_fps <= 0:
            raise ValueError("RoboTwin reference_fps must be positive")
        self.controls_root = Path(controls_root).resolve() if controls_root else None
        self._action_fps = None if action_fps is None else float(action_fps)
        ratio = self.action_fps / self.reference_fps
        if not np.isfinite(ratio) or ratio < 1 or not np.isclose(ratio, round(ratio)):
            raise ValueError("action_fps must be an integer multiple of the video rate")
        if ratio != 1 and self.controls_root is None:
            raise ValueError("higher-rate actions require real dense control sidecars")
        self.quality_report = Path(quality_report) if quality_report else None
        self._bad_transitions, self._quality_episodes = {}, {}
        self._start_cache = {}
        if self.quality_report:
            from .robotwin_quality import load_bad_transition_map
            payload = json.loads(self.quality_report.read_text())
            expected_root = self.controls_root or self.data_dir.resolve()
            if (self.quality_report.parent / payload["data_root"]).resolve() != expected_root:
                raise ValueError("action quality report belongs to a different control dataset")
            if not np.isclose(float(payload["expected_dt_s"]), 1/self.action_fps):
                raise ValueError("action quality report uses a different physical clock")
            if any(e.get("exclude") for e in payload["episodes"]):
                raise ValueError("corrupt control episodes must be repaired before training")
            self._bad_transitions = load_bad_transition_map(self.quality_report)
            self._quality_episodes = {(e["task"], e["subset"], int(e["episode"])):e for e in payload["episodes"]}
        self.episodes, self.lengths = [], []
        self._load_index()
        population = preparation / "training_population.json"
        if population.exists():
            self._validate_training_population(population)
        if not self.episodes:
            raise RuntimeError(f"No RoboTwin episodes found under {self.data_dir}")

    def _validate_training_population(self, path):
        """Bind a prepared mixed view to its accepted episodes and quality report."""
        manifest = json.loads(path.read_text())
        if manifest.get("schema") != "jam.robotwin.training_population.v1" or manifest.get("complete") is not True:
            raise ValueError("RoboTwin training population is incomplete or unsupported")
        if (self.controls_root != (path.parent / manifest["controls_root"]).resolve()
                or self.quality_report is None
                or self.quality_report.resolve() != (path.parent / manifest["quality_report"]).resolve()):
            raise ValueError("RoboTwin training population requires its bound controls and action quality report")
        rows = manifest["episodes"]
        expected = {(row["task"], row["subset"], row["episode"]) for row in rows}
        if not expected or len(expected) != len(rows) or set(self._quality_episodes) != expected:
            raise ValueError("RoboTwin training population does not match the action quality report")
        selected = {key for key in expected
                    if key[1] in self.subsets and (not self.tasks or key[0] in self.tasks)}
        actual = {(row["task"], row["subset"], row["episode_index"]) for row in self.episodes}
        if actual != selected or len(actual) != len(self.episodes):
            raise ValueError("RoboTwin training population does not match the loaded episode IDs")

    @property
    def action_fps(self):
        return self.reference_fps if self._action_fps is None else self._action_fps

    @property
    def episode_lengths(self):
        return self.lengths

    @property
    def episode_task_ids(self):
        return tuple(episode["task"] for episode in self.episodes)

    def _validate_source(self, source):
        if int(source.effective_action_stride) != 1:
            raise ValueError("RoboTwin native per-control action labels require action_stride=1")
        if abs(float(source.native_fps) - self.reference_fps) > 1e-6:
            raise ValueError(f"RoboTwin source native_fps must equal {self.reference_fps}")
        if not np.isclose(source.control_fps, self.action_fps):
            raise ValueError("source control FPS does not match dense sidecars")
        if int(source.action_dim) != 2 * self.action_entity_dim:
            raise ValueError("RoboTwin action dimension disagrees with its quaternion-pose labels")
        if int(source.action_entity_dim) != self.action_entity_dim:
            raise ValueError("RoboTwin source action_entity_dim disagrees with labels")
        if tuple(source.camera_keys) != self.camera_keys:
            raise ValueError(f"RoboTwin source cameras must be {self.camera_keys}")
        if int(source.image_size) != self.img_size:
            raise ValueError("RoboTwin source image_size must match the backend img_size")

    def get_sample(self, source, episode_pos, start_idx):
        return self.get_episode_window(source, episode_pos, start_idx)

    def get_episode_window(self, source, episode_pos, step_idx):
        """Sample observations from a raw native index and label native controls."""
        self._validate_source(source)
        episode_pos, start_idx = int(episode_pos), int(step_idx)
        episode = self.episodes[episode_pos]
        allowed = self.valid_sequence_starts(source, episode_pos)
        if allowed is not None and start_idx not in allowed:
            raise ValueError("sequence was filtered because it crosses a high-speed action")
        frame_indices = _sample_frame_indices(source, episode["length"], start_idx)
        h5 = _h5_cache.get(episode["hdf5"])
        views = [_pack_uint8_images(self._read_camera_frames(h5, camera, frame_indices),
                                   self.img_size, preserve_aspect_ratio=True)
                 for camera in source.camera_keys]
        horizon = int(source.action_horizon)
        control = _h5_cache.get(episode.get("controls", episode["hdf5"]))
        ratio = source.controls_per_frame
        mapping = episode.get("control_index")
        first_control = int(mapping[start_idx]) if mapping is not None else start_idx
        anchors = first_control + np.arange(source.sequence_length-1, dtype=np.int64) * source.sample_stride * ratio
        rate_start = first_control
        rates = np.empty((0, 2 * self.action_entity_dim), dtype=np.float32)
        if len(frame_indices) > 1:
            last_anchor = int(mapping[frame_indices[-2]]) if mapping is not None else frame_indices[-2]
            stop = min(len(control["endpose/left_endpose"])-1, last_anchor + horizon)
            rates = np.zeros((stop - first_control, 2 * self.action_entity_dim), dtype=np.float32)
        observation_dt = int(source.sample_stride) / self.reference_fps
        sample = _build_sample(
            source, dict(episode, text=self._select_instruction(episode, (episode_pos, start_idx))),
            start_idx, views, torch.arange(source.sequence_length, dtype=torch.float32) * observation_dt,
            rates, rate_start=rate_start, action_anchor_indices=anchors, augment=self.augment,
            action_time=torch.arange(1, horizon + 1, dtype=torch.float32) * (1.0 / self.action_fps),
            extra={"subset": str(episode["subset"]), "entity_valid": torch.ones(2, dtype=torch.bool),
                   "world_action_steps": torch.tensor(int(source.sample_stride)*ratio),
                   "prediction_horizon": torch.tensor(source.prediction_frame_horizon),
                   "controls_per_frame": torch.tensor(ratio),
                   "transition_dt": torch.full((source.sequence_length - 1,), observation_dt, dtype=torch.float32)},
        )
        valid = sample["pad_mask"].numpy() & (anchors < len(control["endpose/left_endpose"]))
        observed = np.zeros((len(anchors), 16), dtype=np.float32)
        if valid.any():
            observed[valid] = self._world_quaternion_targets(control, anchors[valid])
        sample["observed_pose"] = torch.from_numpy(observed)
        sample["observed_pose_valid"] = torch.from_numpy(valid)
        # An ideally tracked preceding command shares the current RGB endpoint.
        sample["last_action"] = torch.from_numpy(observed.copy())
        sample["last_action_valid"] = torch.from_numpy(valid & (anchors > 0))
        rows, cols = np.nonzero(sample["action_valid"].numpy())
        if len(rows):
            keep = self._valid_current_goals(episode, anchors[rows], anchors[rows] + cols + 1)
            sample["action_valid"][rows[~keep], cols[~keep]] = False
            rows, cols = rows[keep], cols[keep]
            if len(rows):
                sample["action_target"][rows, cols] = torch.from_numpy(
                    self._world_quaternion_targets(control, anchors[rows] + cols + 1))
        return sample


    def valid_sequence_starts(self, source, episode_pos):
        """Reject whole windows crossing selected native controls; keep other windows."""
        if self.quality_report is None:
            return None
        key = (int(episode_pos), int(source.sequence_length), int(source.sample_stride), int(source.action_horizon))
        if key in self._start_cache:
            return self._start_cache[key]
        episode = self.episodes[int(episode_pos)]
        length = int(episode["length"])
        starts = np.arange(max(0, length-int(source.sample_stride)), dtype=np.int64)
        mapping = episode.get("control_index", np.arange(length, dtype=np.int64))
        control_count = int(episode.get("control_length", length)) - 1
        bad = np.zeros(control_count, dtype=np.int64)
        indices = sorted(self._bad_transitions.get((episode["task"], episode["subset"], episode["episode_index"]), ()))
        if indices:
            bad[indices] = 1
        prefix = np.r_[0, bad.cumsum()]
        steps = np.minimum(int(source.sequence_length)-1, (length-1-starts)//int(source.sample_stride))
        ends = starts + steps * int(source.sample_stride)
        # Include controls between RGB samples; a bad control need not own an RGB frame.
        allowed = starts[(prefix[mapping[ends]]-prefix[mapping[starts]]) == 0]
        self._start_cache[key] = allowed
        return allowed

    def _valid_current_goals(self, episode, anchors, goals):
        bad = np.asarray(sorted(self._bad_transitions.get(
            (episode['task'], episode['subset'], episode['episode_index']), ())), dtype=np.int64)
        if not len(bad):
            return np.ones(len(anchors), dtype=bool)
        next_bad = np.searchsorted(bad, anchors)
        return (next_bad == len(bad)) | (bad[np.minimum(next_bad, len(bad) - 1)] >= goals)

    @staticmethod
    def _world_quaternion_targets(h5, indices):
        indices = np.asarray(indices, dtype=np.int64)
        start, stop = int(indices.min()), int(indices.max()) + 1
        local = indices - start
        arms = []
        for arm in ("left", "right"):
            poses = _as_endpose_array(np.asarray(h5[f"endpose/{arm}_endpose"][start:stop]), name="endpose")[local].astype(np.float64)
            q = poses[:, 3:7]
            q /= np.linalg.norm(q, axis=-1, keepdims=True)
            first = np.argmax(q != 0, axis=-1)
            q *= np.where(q[np.arange(len(q)), first] < 0, -1., 1.)[:, None]
            grip = np.asarray(h5[f"endpose/{arm}_gripper"][start:stop]).reshape(-1)[local]
            arms.append(np.concatenate((poses[:, :3], q, grip[:, None]), axis=-1))
        return np.concatenate(arms, axis=-1).astype(np.float32)


    def get_action_stats(self, sources=None, *, episode_indices=None):
        """Selected native world-pose endpoints retain each arm's workspace."""
        for source in sources or ():
            self._validate_source(source)
        indices = selected_episode_indices(len(self.episodes), episode_indices)
        spec = dict(version=STATISTICS_VERSION, dataset='robotwin', quantiles=[.01, .99],
                    action_space=self.action_space, gripper_encoding='open_fraction',
                    representation='world_observed_pose_quaternion_canonical_v1', reference_fps=self.action_fps,
                    quality=file_identity(self.quality_report) if self.quality_report else None,
                    indices=indices,
                    files=[dict(identity=file_identity(self.episodes[i].get('controls', self.episodes[i]['hdf5'])),
                                length=int(self.episodes[i]['length'])) for i in indices])
        identity = statistics_id(spec)

        def build():
            moments = ActionMoments(quantiles=True)
            for index in indices:
                episode = self.episodes[index]
                with h5py.File(episode.get('controls', episode['hdf5']), 'r', swmr=True) as h5:
                    actions = self._world_quaternion_targets(h5, np.arange(1, len(h5['endpose/left_endpose'])))
                bad = self._bad_transitions.get((episode['task'], episode['subset'], episode['episode_index']), ())
                if bad:
                    keep = np.ones(len(actions), dtype=bool); keep[list(bad)] = False
                    actions = actions[keep]
                moments.update(actions)
            return moments.payload(action_space=self.action_space,
                                   gripper_encoding='open_fraction', identity=identity,
                                   tiles=1)

        payload = cached_json(self.data_dir / '_jam_cache' / f'action_population_{identity[:20]}.json', build)
        return decode_statistics(payload)

    def get_command_delta_stats(self, sources, *, episode_indices=None):
        """Pool valid native-anchor future endpoints with a fixed goal reference.

        Moments are exact; p01/p99 use a deterministic uniform reservoir capped
        at 200,000 rows. Arms remain separate and no native frame is removed.
        """
        sources = tuple(sources or ())
        if not sources:
            raise ValueError("command_delta statistics require explicit sources")
        for source in sources:
            self._validate_source(source)
        horizons = {int(source.action_horizon) for source in sources}
        if len(horizons) != 1 or min(horizons) < 1:
            raise ValueError("command_delta statistics require one positive shared horizon")
        horizon = horizons.pop()
        indices = selected_episode_indices(len(self.episodes), episode_indices)
        capacity = 200000
        spec = dict(version=1, statistics_version=STATISTICS_VERSION, mode='command_delta',
                    action_space='command_delta_pose_quat', action_entity_dim=8,
                    coordinate_convention='world_xyz_future_minus_reference; q_future_times_inverse_q_reference_wxyz; absolute_gripper',
                    reference='native_rgb_anchor_absolute_gt_fixed_for_full_horizon',
                    horizon=horizon, action_fps=self.action_fps, quantiles=[.01, .99],
                    quantile_method='uniform_priority_reservoir', reservoir_capacity=capacity, seed=0,
                    sources=sorted({(int(s.sequence_length), int(s.sample_stride), int(s.action_horizon)) for s in sources}),
                    indices=indices,
                    quality=file_identity(self.quality_report) if self.quality_report else None,
                    bad_transitions=[dict(index=i, bad=sorted(self._bad_transitions.get(
                        (self.episodes[i]['task'], self.episodes[i]['subset'], self.episodes[i]['episode_index']), ()))) for i in indices],
                    files=[dict(video=file_identity(self.episodes[i]['hdf5']),
                                controls=file_identity(self.episodes[i].get('controls', self.episodes[i]['hdf5'])),
                                mapping=np.asarray(self.episodes[i].get('control_index', ())).tolist(),
                                length=int(self.episodes[i]['length'])) for i in indices])
        identity = statistics_id(spec)

        def build():
            moments = ActionMoments()
            rng = np.random.default_rng(0)
            reservoir = np.empty((0, 16), dtype=np.float32)
            priorities = np.empty(0)
            candidate_count = eligible_anchor_count = 0
            for index in indices:
                episode = self.episodes[index]
                length = int(episode['length'])
                reachable = np.zeros(max(0, length - 1), dtype=bool)
                for source in sources:
                    starts = self.valid_sequence_starts(source, index)
                    if starts is None:
                        reachable[:max(0, length - int(source.sample_stride))] = True
                        continue
                    for offset in range(int(source.sequence_length) - 1):
                        positions = starts + offset * int(source.sample_stride)
                        positions = positions[positions < length - int(source.sample_stride)]
                        reachable[positions] = True
                rgb_anchors = np.flatnonzero(reachable)
                mapping = episode.get('control_index', np.arange(length, dtype=np.int64))
                anchors = np.asarray(mapping)[rgb_anchors]
                eligible_anchor_count += len(anchors)
                with h5py.File(episode.get('controls', episode['hdf5']), 'r', swmr=True) as h5:
                    count = len(h5['endpose/left_endpose'])
                    absolute = self._world_quaternion_targets(h5, np.arange(count))
                for start in range(0, len(anchors), 512):
                    anchor = anchors[start:start + 512]
                    batches = []
                    for offset in range(1, horizon + 1):
                        current = anchor[anchor + offset < count]
                        candidate_count += len(current)
                        current = current[self._valid_current_goals(episode, current, current + offset)]
                        if not len(current):
                            continue
                        reference, future = absolute[current], absolute[current + offset]
                        values = future.copy()
                        for arm in (0, 8):
                            values[:, arm:arm + 3] -= reference[:, arm:arm + 3]
                            fq = future[:, arm + 3:arm + 7][:, [1, 2, 3, 0]]
                            rq = reference[:, arm + 3:arm + 7][:, [1, 2, 3, 0]]
                            q = (Rotation.from_quat(fq) * Rotation.from_quat(rq).inv()).as_quat()[:, [3, 0, 1, 2]]
                            first = np.argmax(q != 0, axis=-1)
                            q *= np.where(q[np.arange(len(q)), first] < 0, -1., 1.)[:, None]
                            values[:, arm + 3:arm + 7] = q
                        batches.append(values)
                    if not batches:
                        continue
                    values = np.concatenate(batches)
                    moments.update(values)
                    reservoir = np.concatenate((reservoir, values))
                    priorities = np.concatenate((priorities, rng.random(len(values))))
                    if len(priorities) > capacity:
                        selected = np.argpartition(priorities, capacity - 1)[:capacity]
                        reservoir, priorities = reservoir[selected], priorities[selected]
            payload = moments.payload(action_space='command_delta_pose_quat',
                                      gripper_encoding='open_fraction', identity=identity)
            q01, q99 = np.quantile(reservoir, [.01, .99], axis=0)
            payload.update(q01=q01.tolist(), q99=q99.tolist(), mode='command_delta', horizon=horizon,
                           action_entity_dim=8, metadata=spec, eligible_anchors=eligible_anchor_count,
                           candidate_endpoints=candidate_count, retained_endpoints=moments.count,
                           excluded_endpoints=candidate_count - moments.count,
                           quantile_sample_count=len(reservoir))
            return payload

        payload = cached_json(self.data_dir / '_jam_cache' / f'command_delta_{identity[:20]}.json', build)
        return decode_statistics(payload)

    def get_action_minmax_stats(self, sources=None, *, episode_indices=None):
        return minmax_projection(self.get_action_stats(sources, episode_indices=episode_indices))


    def _task_dirs(self):
        if not self.data_dir.exists():
            raise FileNotFoundError(f"RoboTwin data_dir not found: {self.data_dir}")
        if self.tasks:
            return [self.data_dir / task for task in self.tasks]
        return sorted(path for path in self.data_dir.iterdir() if path.is_dir())


    @staticmethod
    def _episode_id(path):
        try:
            return int(Path(path).stem.replace("episode", ""))
        except Exception:
            return 0


    def _episode_length(self, h5_path):
        with h5py.File(h5_path, "r", swmr=True) as h5:
            if h5.attrs.get("schema") == "jam.robotwin.uniform.v1":
                from .robotwin_preparation import validate_ticks
                validate_ticks(h5["physics_tick"][:], h5.attrs["physics_dt_s"],
                               interval_ticks=h5.attrs["interval_ticks"], reference_fps=self.reference_fps)
            stream_keys = [
                f"observation/{camera_key}/rgb"
                for camera_key in self.camera_keys
            ] + list(self._EE_KEYS)
            missing = [key for key in stream_keys if key not in h5]
            if missing:
                raise KeyError(f"Missing RoboTwin fields {missing} in {h5_path}")
            lengths = [int(h5[key].shape[0]) for key in stream_keys]
            if len(set(lengths)) != 1:
                raise ValueError(
                    f"RoboTwin episode streams have inconsistent lengths "
                    f"{lengths}: {h5_path}"
                )
            return lengths[0]


    def _load_instruction(self, instruction_path, task_name):
        if not instruction_path.exists():
            return str(task_name).replace("_", " ")
        try:
            payload = json.load(open(instruction_path, "r", encoding="utf-8"))
        except Exception:
            return str(task_name).replace("_", " ")
        values = payload.get(self.instruction_key)
        if not values:
            for candidate in ("seen", "unseen", "instructions"):
                values = payload.get(candidate)
                if values:
                    break
        if isinstance(values, str):
            return values
        if isinstance(values, list) and values:
            return str(values[0])
        return str(task_name).replace("_", " ")


    def _load_index(self):
        files = []
        for task_dir in self._task_dirs():
            if not task_dir.exists():
                raise FileNotFoundError(f"RoboTwin task directory not found: {task_dir}")
            for subset in self.subsets:
                subset_dir = task_dir / subset
                data_dir = subset_dir / "data"
                instr_dir = subset_dir / "instructions"
                if not data_dir.exists():
                    continue
                for h5_path in sorted(
                    data_dir.glob("episode*.hdf5"),
                    key=self._episode_id,
                ):
                    files.append((task_dir.name, subset, h5_path, instr_dir))
        # HDF5 schema/length validation is expensive on a remote filesystem.
        # Cache only lengths; instructions continue to be read from source.
        spec = dict(version=2, cameras=self.camera_keys, reference_fps=self.reference_fps,
                    files=[file_identity(item[2]) for item in files])
        digest = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:20]
        lengths = cached_json(self.data_dir / "_jam_cache" / f"lengths_{digest}.json",
                              lambda: [self._episode_length(item[2]) for item in files])
        for (task, subset, h5_path, instr_dir), length in zip(files, lengths):
            episode_id = self._episode_id(h5_path)
            if length <= 1:
                continue
            instruction_path = instr_dir / f"episode{episode_id}.json"
            self.episodes.append({
                "task": task,
                "subset": subset,
                "episode_index": episode_id,
                "length": int(length),
                "hdf5": h5_path,
                "instruction_path": instruction_path,
                "text": self._load_instruction(instruction_path, task),
            })
            episode = self.episodes[-1]
            if self.controls_root is not None:
                control_path = self.controls_root / h5_path.relative_to(self.data_dir)
                with h5py.File(control_path, "r") as dense:
                    if dense.attrs.get("schema") != "jam.robotwin.controls.v1":
                        raise ValueError("unknown dense control sidecar schema")
                    times = np.asarray(dense["physics_time"], dtype=np.float64)
                    if not np.allclose(np.diff(times), 1/self.action_fps, rtol=0, atol=1e-8):
                        raise ValueError("dense control sidecar has an inconsistent clock")
                    mapping = np.asarray(dense["visual_frame_control_index"], dtype=np.int64)
                    if mapping.shape != (length,) or mapping[0] < 0 or mapping[-1] >= len(times) or not np.all(np.diff(mapping) == round(self.action_fps/self.reference_fps)):
                        raise ValueError("visual-to-control index does not match the recorded clocks")
                    episode.update(controls=control_path, control_index=mapping, control_length=len(times))
            if self.quality_report is not None:
                record = self._quality_episodes.get((task, subset, episode_id))
                if record is None or record["frames"] != episode.get("control_length", length):
                    raise ValueError("quality report is incomplete or uses different episode lengths")
                if any(i < 0 or i >= episode.get("control_length", length)-1 for i in record["bad_transition_indices"]):
                    raise ValueError("quality report contains out-of-range control indices")
            self.lengths.append(int(length))


    def get_text(self, ep_idx):
        return self.episodes[int(ep_idx)]["text"]


    @staticmethod
    def _episode_velocity(h5, *, reference_fps):
        return bimanual_endpose_to_velocity(
            np.asarray(h5["endpose/left_endpose"], dtype=np.float64),
            np.asarray(h5["endpose/left_gripper"], dtype=np.float64),
            np.asarray(h5["endpose/right_endpose"], dtype=np.float64),
            np.asarray(h5["endpose/right_gripper"], dtype=np.float64),
            reference_fps=reference_fps,
        ).astype(np.float32, copy=False)


    def _select_instruction(self, episode, idx):
        if self.instruction_variant not in {"random", "sample"}:
            return str(episode["text"])
        path = episode["instruction_path"]
        if not path.exists():
            return str(episode["text"])
        try:
            payload = json.load(open(path, "r", encoding="utf-8"))
            choices = payload.get(self.instruction_key) or payload.get("seen") or []
            if not choices:
                return str(episode["text"])
            if isinstance(choices, str):
                return choices
            return str(choices[_stable_u32(f"{path}:{idx}") % len(choices)])
        except Exception:
            return str(episode["text"])


    @staticmethod
    def _decode_rgb_bytes(encoded, *, color_space="legacy"):
        return decode_robotwin_rgb_bytes(encoded, color_space=color_space)


    def _read_camera_frames(self, h5, camera_key, frame_indices):
        dataset = h5[f"observation/{camera_key}/rgb"]
        # One HDF5 selection per camera, with exact requested order restored.
        indices, restore = np.unique(np.asarray(frame_indices, dtype=np.int64), return_inverse=True)
        encoded = dataset[indices]
        color_space = getattr(h5, "attrs", {}).get("rgb_encoding", "legacy")
        if color_space == "legacy":
            frames = np.stack([self._decode_rgb_bytes(value) for value in encoded], axis=0)
        else:
            frames = np.stack([self._decode_rgb_bytes(value, color_space=color_space) for value in encoded], axis=0)
        return frames[restore]
