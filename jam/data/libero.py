"""FastWAM LIBERO I/O; labels are native normalized OSC goal commands."""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import torch

from .core import _build_sample, _sample_frame_indices
from .cache import WorkerLRU, cached_json, file_identity
from .statistics import (ActionMoments, STATISTICS_VERSION, decode_statistics,
                         minmax_projection, selected_episode_indices, statistics_id)
from .preprocessing import _pack_uint8_images, _resize_uint8_frames


def _read_jsonl(path):
    with open(path, "r", encoding="utf-8") as file_obj:
        return [json.loads(line) for line in file_obj if line.strip()]


def _as_list(value):
    if value is None:
        return []
    if isinstance(value, (str, Path)):
        return [value]
    try:
        return list(value)
    except TypeError:
        return [value]


def _fastwam_relpath(template, episode_index, chunks_size, video_key=None):
    return template.format(
        episode_chunk=int(episode_index) // int(chunks_size),
        episode_index=int(episode_index),
        video_key=video_key,
    )


class _FastWAMParquetCache:
    """Worker-local cache for small per-episode numeric parquet columns."""

    def __init__(self):
        self._cache = WorkerLRU(2048)

    def get_episode(self, parquet_path, *, identity=None):
        key = tuple(file_identity(parquet_path)) if identity is None else identity

        def build():
            import pyarrow.parquet as pq

            table = pq.read_table(
                key[0],
                columns=["action", "timestamp", "observation.states.ee_state"],
            )
            return {
                "action": np.asarray(table.column("action").to_pylist(), dtype=np.float32),
                "timestamp": np.asarray(table.column("timestamp").to_numpy(), dtype=np.float64),
                "ee_state": np.asarray(
                    table.column("observation.states.ee_state").to_pylist(), dtype=np.float32,
                ),
            }
        return self._cache.get(key, build)

    def get_actions(self, parquet_path):
        return self.get_episode(parquet_path)["action"]


class _FastWAMActionCache:
    """Worker-local native OSC commands; no division by control period."""

    def __init__(self):
        self._cache = WorkerLRU(2048)

    def get(self, dataset, episode, source, *, identity=None):
        identity = tuple(file_identity(episode["parquet"])) if identity is None else identity
        key = (
            identity,
            int(episode["length"]),
            str(dataset.action_gripper_mode),
            float(source.native_fps),
            int(source.effective_action_stride),
        )
        def build():
            actions = dataset._convert_actions(
                dataset._episode_arrays(episode, identity=identity)["action"]
            )
            if int(source.effective_action_stride) != 1:
                raise ValueError("native OSC commands require action_stride=1")
            # A transition starting at i requires an observed endpoint at
            # i + stride, so the terminal action without a following state is
            # not a valid supervised command interval.
            valid_count = max(
                0, int(episode["length"]) - int(source.effective_action_stride)
            )
            return np.ascontiguousarray(
                actions[:valid_count], dtype=np.float32,
            )
        return self._cache.get(key, build)


class _FastWAMVideoCache:
    """Worker-local imageio readers for FastWAM mp4 camera streams."""

    def __init__(self):
        self._cache = WorkerLRU(8, close=lambda reader: reader.close())

    def _reader(self, video_path):
        key = str(video_path)

        def build():
            import imageio.v2 as imageio
            return imageio.get_reader(key)
        return self._cache.get(key, build)

    def get_frames(self, video_path, frame_indices):
        reader = self._reader(video_path)
        frames = [np.asarray(reader.get_data(int(frame_index)), dtype=np.uint8) for frame_index in frame_indices]
        return np.stack(frames, axis=0)


_fastwam_parquet_cache = _FastWAMParquetCache()
_fastwam_action_cache = _FastWAMActionCache()
_fastwam_video_cache = _FastWAMVideoCache()

class LIBEROFastWAMDataset:
    """FastWAM LIBERO LeRobot adapter for ``UnifiedSequenceDataset``.

    The FastWAM release stores one parquet file per episode for actions/states
    and one mp4 per camera stream. Sampling belongs to the unified dataset and
    its batch sampler; this adapter only exposes episode metadata and samples.
    """

    DEFAULT_SUITES = (
        "libero_spatial_no_noops_lerobot",
        "libero_object_no_noops_lerobot",
        "libero_goal_no_noops_lerobot",
        "libero_10_no_noops_lerobot",
    )

    def __init__(
        self,
        data_dir,
        suites=None,
        img_size=224,
        augment=False,
        augment_hflip=False,
        camera_keys=("image", "wrist_image"),
        action_gripper_mode="env",
        frame_cache_mode="off",
        frame_cache_dir=None,
        frame_cache_timeout_sec=86400,
    ):
        self.data_dir = Path(data_dir)
        self.suites = tuple(str(item) for item in (_as_list(suites) or self.DEFAULT_SUITES))
        self.img_size = int(img_size)
        self.augment = bool(augment)
        self.augment_hflip = bool(augment_hflip)
        if self.augment_hflip:
            raise ValueError("FastWAM GPU image preprocessing does not support horizontal flips")
        self.camera_keys = tuple(str(item) for item in _as_list(camera_keys))
        self.action_gripper_mode = str(action_gripper_mode or "env").lower()
        self.frame_cache_mode = str(frame_cache_mode or "off").lower()
        self.frame_cache_dir = Path(frame_cache_dir) if frame_cache_dir else None
        self.frame_cache_timeout_sec = int(frame_cache_timeout_sec)
        self._frame_cache = None
        self._frame_cache_offsets = None
        self._frame_cache_shape = None
        if not self.camera_keys:
            raise ValueError("LIBEROFastWAMDataset requires at least one camera key")
        if self.action_gripper_mode not in {"env", "fastwam_env", "raw"}:
            raise ValueError("action_gripper_mode must be one of: env, fastwam_env, raw")
        self.episodes = []
        self.lengths = []
        for suite_name in self.suites:
            self._load_suite(suite_name)
        if not self.episodes:
            raise RuntimeError(f"No FastWAM episodes found under {self.data_dir}")

        if self.frame_cache_mode != "off":
            self.prepare_frame_cache(self.frame_cache_mode)

        total_frames = sum(self.lengths)
        cache_state = "off" if self._frame_cache is None else "memmap"
        print(
            "LIBEROFastWAMDataset: %d episodes, %d frames "
            "(img=%d, suites=%s, cameras=%s, frame_cache=%s)" % (
                len(self.episodes), total_frames, self.img_size, ",".join(self.suites),
                ",".join(self.camera_keys), cache_state,
            )
        )

    def _load_suite(self, suite_name):
        suite_root = Path(suite_name)
        if not suite_root.is_absolute():
            suite_root = self.data_dir / suite_name
        if not suite_root.exists():
            raise FileNotFoundError(f"FastWAM suite directory not found: {suite_root}")

        info = json.load(open(suite_root / "meta" / "info.json", "r", encoding="utf-8"))
        suite_fps = float(info.get("fps", 20.0))
        tasks = {
            int(row["task_index"]): str(row["task"])
            for row in _read_jsonl(suite_root / "meta" / "tasks.jsonl")
        }
        episodes = _read_jsonl(suite_root / "meta" / "episodes.jsonl")
        chunks_size = int(info.get("chunks_size", 1000))
        data_template = str(info.get("data_path", "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"))
        video_template = str(info.get("video_path", "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"))

        # The release stores many episode files in the same few directories.
        # One directory scan avoids thousands of per-file remote stat calls.
        directory_files = {}
        def file_exists(path):
            parent = path.parent
            if parent not in directory_files:
                try:
                    with os.scandir(parent) as entries:
                        directory_files[parent] = {entry.name for entry in entries if entry.is_file()}
                except FileNotFoundError:
                    directory_files[parent] = set()
            return path.name in directory_files[parent]

        for episode_row in episodes:
            episode_index = int(episode_row["episode_index"])
            length = int(episode_row["length"])
            if length <= 0:
                continue
            task_text = ""
            task_index = episode_row.get("task_index")
            row_tasks = episode_row.get("tasks") or []
            if row_tasks:
                task_text = str(row_tasks[0])
            elif "task_index" in episode_row:
                task_text = tasks.get(int(episode_row["task_index"]), "")
            task_key = (
                f"{suite_root.name}:{int(task_index)}"
                if task_index is not None
                else f"{suite_root.name}:{task_text.strip().lower()}"
            )
            parquet_path = suite_root / _fastwam_relpath(data_template, episode_index, chunks_size)
            video_paths = {}
            for camera_key in self.camera_keys:
                video_key = camera_key if camera_key.startswith("observation.images.") else f"observation.images.{camera_key}"
                video_paths[camera_key] = suite_root / _fastwam_relpath(
                    video_template, episode_index, chunks_size, video_key=video_key,
                )
            if not file_exists(parquet_path):
                raise FileNotFoundError(f"Missing FastWAM parquet: {parquet_path}")
            missing_videos = [str(path) for path in video_paths.values() if not file_exists(path)]
            if missing_videos:
                raise FileNotFoundError(f"Missing FastWAM video files: {missing_videos}")

            episode_pos = len(self.episodes)
            self.episodes.append({
                "suite": suite_root.name,
                "episode_index": episode_index,
                "length": length,
                "fps": suite_fps,
                "text": task_text,
                "task": task_key,
                "parquet": parquet_path,
                "videos": video_paths,
            })
            self.lengths.append(length)

    @property
    def episode_lengths(self):
        return self.lengths

    @property
    def episode_task_ids(self):
        return tuple(episode["task"] for episode in self.episodes)

    def get_text(self, ep_idx):
        return self.episodes[int(ep_idx)]["text"]

    def get_action_stats(self, sources=None, *, episode_indices=None):
        """Population moments of each unique selected action representation.

        Each native OSC command counts once, regardless of observation
        stride or future-query horizon.
        """
        from types import SimpleNamespace

        indices = selected_episode_indices(len(self.episodes), episode_indices)
        if sources is None:
            sources = tuple(SimpleNamespace(native_fps=fps, effective_action_stride=1)
                            for fps in sorted({float(self.episodes[i]['fps']) for i in indices}))
        unique = {}
        for source in sources:
            unique.setdefault((float(source.native_fps), int(source.effective_action_stride)), source)
        if not unique:
            raise ValueError('LIBERO action statistics require at least one source')
        encoding = 'signed_close' if self.action_gripper_mode in {'env', 'fastwam_env'} else 'open_fraction'
        spec = dict(version=STATISTICS_VERSION, label_contract=2, dataset='libero',
                    action_space='osc_command', gripper_encoding=encoding,
                    action_gripper_mode=self.action_gripper_mode,
                    representations=sorted(unique), indices=indices,
                    episodes=[dict(parquet=file_identity(self.episodes[i]['parquet']),
                                   length=int(self.episodes[i]['length'])) for i in indices])
        identity = statistics_id(spec)

        def build():
            moments = ActionMoments(quantiles=True)
            for index in indices:
                episode = self.episodes[index]
                for key in sorted(unique):
                    moments.update(_fastwam_action_cache.get(self, episode, unique[key]))
            return moments.payload(action_space='osc_command',
                                   gripper_encoding=encoding, identity=identity)

        payload = cached_json(self.data_dir / '_fastwam_action_stats' / f'population_{identity[:20]}.json',
                              build, timeout_seconds=self.frame_cache_timeout_sec)
        result = decode_statistics(payload)
        return result


    def get_action_minmax_stats(self, sources=None, *, episode_indices=None):
        return minmax_projection(self.get_action_stats(sources, episode_indices=episode_indices))

    def _convert_actions(self, actions):
        actions = np.asarray(actions, dtype=np.float32).copy()
        if actions.size == 0:
            return actions
        if self.action_gripper_mode in {"env", "fastwam_env"}:
            actions[:, -1] = 1.0 - 2.0 * actions[:, -1]
        return actions

    def _frame_cache_spec(self):
        episodes = [
            {
                "suite": str(ep["suite"]),
                "episode_index": int(ep["episode_index"]),
                "length": int(ep["length"]),
            }
            for ep in self.episodes
        ]
        return {
            "version": 1,
            "img_size": int(self.img_size),
            "camera_keys": list(self.camera_keys),
            "episodes": episodes,
            "total_frames": int(sum(self.lengths)),
        }

    def _frame_cache_root(self):
        spec = self._frame_cache_spec()
        digest = hashlib.md5(json.dumps(spec, sort_keys=True).encode("utf-8")).hexdigest()[:12]
        base_dir = self.frame_cache_dir or (self.data_dir / "_fastwam_frame_cache")
        return Path(base_dir) / f"img{self.img_size}_{digest}"

    @staticmethod
    def _cache_camera_name(camera_key):
        return str(camera_key).replace("/", "_").replace(".", "_")

    def _frame_cache_paths(self, cache_dir):
        return {
            camera_key: Path(cache_dir) / f"{self._cache_camera_name(camera_key)}.uint8"
            for camera_key in self.camera_keys
        }

    def _frame_cache_metadata_matches(self, cache_dir):
        meta_path = Path(cache_dir) / "metadata.json"
        ready_path = Path(cache_dir) / "READY"
        if not meta_path.exists() or not ready_path.exists():
            return False
        try:
            with open(meta_path, "r", encoding="utf-8") as file_obj:
                meta = json.load(file_obj)
        except Exception:
            return False
        spec = self._frame_cache_spec()
        return meta.get("spec") == spec

    def _frame_cache_files_ready(self, cache_dir):
        if not self._frame_cache_metadata_matches(cache_dir):
            return False
        total = int(sum(self.lengths))
        expected_bytes = total * self.img_size * self.img_size * 3
        for path in self._frame_cache_paths(cache_dir).values():
            if not path.exists() or path.stat().st_size != expected_bytes:
                return False
        return True

    def _open_frame_cache(self, cache_dir):
        total = int(sum(self.lengths))
        shape = (total, self.img_size, self.img_size, 3)
        self._frame_cache = {
            camera_key: np.memmap(str(path), dtype=np.uint8, mode="r", shape=shape)
            for camera_key, path in self._frame_cache_paths(cache_dir).items()
        }
        offsets = []
        pos = 0
        for length in self.lengths:
            offsets.append(pos)
            pos += int(length)
        self._frame_cache_offsets = offsets
        self._frame_cache_shape = shape
        print(f"FastWAM frame memmap loaded: {cache_dir} shape={shape}")

    def _build_frame_cache(self, cache_dir):
        import time
        import imageio.v2 as imageio

        cache_dir = Path(cache_dir)
        cache_dir.mkdir(parents=True, exist_ok=True)
        total = int(sum(self.lengths))
        shape = (total, self.img_size, self.img_size, 3)
        paths = self._frame_cache_paths(cache_dir)
        for stale in list(paths.values()) + [cache_dir / "metadata.json", cache_dir / "READY"]:
            if stale.exists():
                stale.unlink()

        arrays = {
            camera_key: np.memmap(str(path), dtype=np.uint8, mode="w+", shape=shape)
            for camera_key, path in paths.items()
        }
        print(f"Creating FastWAM frame memmap cache at {cache_dir} shape={shape}")
        start_time = time.time()
        pos = 0
        for ep_idx, episode in enumerate(self.episodes):
            length = int(episode["length"])
            for camera_key in self.camera_keys:
                reader = imageio.get_reader(str(episode["videos"][camera_key]))
                try:
                    frames = [np.asarray(reader.get_data(frame_idx), dtype=np.uint8) for frame_idx in range(length)]
                finally:
                    reader.close()
                frames = _resize_uint8_frames(np.stack(frames, axis=0), self.img_size)
                arrays[camera_key][pos:pos + length] = frames
            pos += length
            if (ep_idx + 1) % 25 == 0 or ep_idx + 1 == len(self.episodes):
                for arr in arrays.values():
                    arr.flush()
                elapsed = time.time() - start_time
                print(
                    f"  cached {ep_idx + 1}/{len(self.episodes)} episodes "
                    f"({pos}/{total} frames, {elapsed:.0f}s)"
                )
        for arr in arrays.values():
            arr.flush()
        del arrays
        meta = {"spec": self._frame_cache_spec(), "shape": list(shape)}
        with open(cache_dir / "metadata.json", "w", encoding="utf-8") as file_obj:
            json.dump(meta, file_obj, indent=2)
        (cache_dir / "READY").write_text("ok\n", encoding="utf-8")
        size_gb = sum(path.stat().st_size for path in paths.values()) / 1e9
        print(f"FastWAM frame memmap created: {size_gb:.1f} GB, {time.time() - start_time:.1f}s")

    def prepare_frame_cache(self, mode="auto"):
        import time

        mode = str(mode or "off").lower()
        if mode == "off":
            return
        if mode not in {"auto", "read", "build", "rebuild"}:
            raise ValueError("frame_cache mode must be one of: off, read, auto, build, rebuild")
        cache_dir = self._frame_cache_root()
        if mode != "rebuild" and self._frame_cache_files_ready(cache_dir):
            self._open_frame_cache(cache_dir)
            return
        if mode == "read":
            raise FileNotFoundError(f"FastWAM frame cache is not ready: {cache_dir}")

        cache_dir.mkdir(parents=True, exist_ok=True)
        lock_path = cache_dir / "BUILDING.lock"
        start_wait = time.time()
        fd = None
        while fd is None:
            try:
                fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                os.write(fd, f"pid={os.getpid()}\n".encode("utf-8"))
            except FileExistsError:
                if self._frame_cache_files_ready(cache_dir):
                    self._open_frame_cache(cache_dir)
                    return
                waited = time.time() - start_wait
                if waited > self.frame_cache_timeout_sec:
                    raise TimeoutError(f"Timed out waiting for FastWAM frame cache: {cache_dir}")
                if int(waited) % 60 < 2:
                    print(f"Waiting for FastWAM frame cache build at {cache_dir} ({waited:.0f}s)")
                time.sleep(2.0)

        try:
            if mode != "rebuild" and self._frame_cache_files_ready(cache_dir):
                self._open_frame_cache(cache_dir)
            else:
                self._build_frame_cache(cache_dir)
                self._open_frame_cache(cache_dir)
        finally:
            if fd is not None:
                os.close(fd)
            try:
                lock_path.unlink()
            except FileNotFoundError:
                pass

    def _get_cached_frames(self, episode_pos, camera_key, frame_indices):
        if self._frame_cache is None:
            return None
        offset = int(self._frame_cache_offsets[int(episode_pos)])
        indices = np.asarray(frame_indices, dtype=np.int64) + offset
        return np.asarray(self._frame_cache[camera_key][indices], dtype=np.uint8)

    @staticmethod
    def _episode_arrays(episode, *, identity=None):
        return _fastwam_parquet_cache.get_episode(episode["parquet"], identity=identity)

    def _source_frame_times(self, source, episode, frame_indices, *, identity=None):
        expected_dt = int(source.sample_stride) / float(source.native_fps)
        frame_time = torch.arange(
            int(source.sequence_length), dtype=torch.float32,
        ) * expected_dt
        if not frame_indices:
            return frame_time
        timestamps = self._episode_arrays(episode, identity=identity)["timestamp"]
        selected = np.asarray(timestamps[np.asarray(frame_indices, dtype=np.int64)], dtype=np.float64)
        selected = selected - selected[0]
        if len(selected) > 1 and bool(np.any(np.diff(selected) <= 0)):
            raise ValueError(f"Non-monotonic timestamps in {episode['parquet']}")
        frame_time[:len(selected)] = torch.from_numpy(selected.astype(np.float32))
        return frame_time

    def get_sample(self, source, episode_pos, start_idx):
        """Load one source-keyed clip from the shared LIBERO backend."""
        episode_pos, start_idx = int(episode_pos), int(start_idx)
        episode = self.episodes[episode_pos]
        if abs(float(episode.get("fps", source.native_fps)) - float(source.native_fps)) > 1e-6:
            raise ValueError(
                f"Source {source.name!r} expects native_fps={source.native_fps}, "
                f"but {episode['suite']} is {episode.get('fps')} Hz"
            )
        missing_cameras = sorted(set(source.camera_keys) - set(self.camera_keys))
        if missing_cameras:
            raise ValueError(
                f"Source {source.name!r} requests cameras not initialized by backend: {missing_cameras}"
            )
        if int(source.action_dim) != 7:
            raise ValueError("LIBERO requires one 7D action entity")
        if int(source.image_size) != self.img_size:
            raise ValueError("LIBERO source image_size must match the backend img_size")
        frame_indices = _sample_frame_indices(source, episode["length"], start_idx)
        identity = tuple(file_identity(episode["parquet"]))
        views = []
        for camera in source.camera_keys:
            frames = self._get_cached_frames(episode_pos, camera, frame_indices)
            if frames is None:
                frames = _fastwam_video_cache.get_frames(episode["videos"][camera], frame_indices)
            views.append(_pack_uint8_images(frames, self.img_size))
        return _build_sample(
            source, episode, start_idx, views,
            self._source_frame_times(source, episode, frame_indices, identity=identity),
            _fastwam_action_cache.get(self, episode, source, identity=identity),
            complete_action_anchors=(source.action_stride is not None
                                     and source.sample_stride >= source.action_horizon),
            augment=self.augment,
        )
