"""Logical source geometry shared by every dataset adapter."""

from dataclasses import dataclass
from numbers import Integral
import math


@dataclass(frozen=True)
class Source:
    """One logical training source backed by a dataset-specific adapter."""

    name: str
    adapter: str
    weight: float
    camera_keys: tuple[str, ...]
    camera_role_ids: tuple[int, ...]
    native_fps: float
    sample_stride: int
    sequence_length: int
    action_horizon: int
    image_size: int = 224
    action_dim: int = 7
    action_stride: int | None = None
    action_fps: float | None = None
    prediction_horizon: int | None = None
    action_entity_dim: int = 7
    subsets: tuple[str, ...] | None = None

    def __post_init__(self):
        object.__setattr__(self, "name", str(self.name))
        object.__setattr__(self, "adapter", str(self.adapter))
        object.__setattr__(self, "camera_keys", tuple(str(key) for key in self.camera_keys))
        object.__setattr__(self, "camera_role_ids", tuple(int(role) for role in self.camera_role_ids))
        if self.subsets is not None:
            if self.adapter != "robotwin":
                raise ValueError("source subsets are supported only for RoboTwin")
            if isinstance(self.subsets, str):
                raise ValueError("source subsets must be a non-empty sequence, not a string")
            values = tuple(str(value) for value in self.subsets)
            if not values or any(not value.strip() for value in values) or len(set(values)) != len(values):
                raise ValueError("source subsets must be non-empty, unique names")
            object.__setattr__(self, "subsets", values)
        if not self.name:
            raise ValueError("Dataset source name must be non-empty")
        if not self.adapter:
            raise ValueError(f"Dataset source {self.name!r} requires an adapter")
        if float(self.weight) <= 0:
            raise ValueError(f"Dataset source {self.name!r} weight must be positive")
        if float(self.native_fps) <= 0:
            raise ValueError(f"Dataset source {self.name!r} native_fps must be positive")
        ratio = self.control_fps / float(self.native_fps)
        if not math.isfinite(ratio) or ratio < 1 or not math.isclose(ratio, round(ratio), abs_tol=1e-7):
            raise ValueError("action_fps must be an integer multiple of visual native_fps")
        if self.prediction_horizon is not None and (not isinstance(self.prediction_horizon, Integral) or isinstance(self.prediction_horizon, bool) or self.prediction_horizon < 1):
            raise ValueError("prediction_horizon must be a positive number of visual frame intervals")
        if int(self.sample_stride) <= 0:
            raise ValueError(f"Dataset source {self.name!r} sample_stride must be positive")
        if int(self.sequence_length) < 2:
            raise ValueError(f"Dataset source {self.name!r} sequence_length must be at least two")
        if int(self.action_horizon) <= 0:
            raise ValueError(f"Dataset source {self.name!r} action_horizon must be positive")
        if self.action_stride is not None:
            if isinstance(self.action_stride, bool) or not isinstance(
                self.action_stride, Integral
            ):
                raise ValueError(
                    f"Dataset source {self.name!r} action_stride must be a positive integer"
                )
            if int(self.action_stride) <= 0:
                raise ValueError(
                    f"Dataset source {self.name!r} action_stride must be positive"
                )
        if int(self.image_size) <= 0:
            raise ValueError(f"Dataset source {self.name!r} image_size must be positive")
        if int(self.action_dim) <= 0:
            raise ValueError(f"Dataset source {self.name!r} action_dim must be positive")
        if self.action_entity_dim not in (7, 8) or int(self.action_dim) % self.action_entity_dim:
            raise ValueError(
                f"Dataset source {self.name!r} action_dim must contain complete action entities"
            )
        if not self.camera_keys:
            raise ValueError(f"Dataset source {self.name!r} requires at least one camera")
        if len(self.camera_keys) != len(self.camera_role_ids):
            raise ValueError(
                f"Dataset source {self.name!r} has {len(self.camera_keys)} cameras but "
                f"{len(self.camera_role_ids)} camera role ids"
            )

    @property
    def control_fps(self):
        return float(self.native_fps if self.action_fps is None else self.action_fps)

    @property
    def controls_per_frame(self):
        return int(round(self.control_fps / float(self.native_fps)))

    @property
    def prediction_frame_horizon(self):
        return int(self.action_horizon if self.prediction_horizon is None else self.prediction_horizon)

    @property
    def effective_fps(self):
        return float(self.native_fps) / int(self.sample_stride)

    @property
    def effective_action_stride(self):
        return (
            int(self.sample_stride)
            if self.action_stride is None
            else int(self.action_stride)
        )

    @property
    def raw_frame_span(self):
        return 1 + (int(self.sequence_length) - 1) * int(self.sample_stride)

    @property
    def context_seconds(self):
        return (self.raw_frame_span - 1) / float(self.native_fps)

    @property
    def batch_signature(self):
        """Tensor-shape contract that must be identical on every DDP rank."""
        size = int(self.image_size)
        return (
            int(self.sequence_length),
            len(self.camera_keys),
            size,
            size,
            int(self.action_horizon),
            int(self.action_dim),
        )


def sources_from_config(data_cfg, *, action_horizon):
    """Parse the narrow, explicit logical-source configuration."""
    source_cfgs = data_cfg.get("sources", None)
    if not source_cfgs:
        raise ValueError("data.sources must define at least one logical training source")
    sources = []
    for source_cfg in source_cfgs:
        sources.append(Source(
            name=source_cfg["name"],
            adapter=source_cfg.get("adapter", "libero"),
            weight=source_cfg.get("weight", 1.0),
            camera_keys=tuple(source_cfg["camera_keys"]),
            camera_role_ids=tuple(source_cfg["camera_role_ids"]),
            native_fps=source_cfg.get("native_fps", 20.0),
            sample_stride=source_cfg.get("sample_stride", 1),
            sequence_length=source_cfg["sequence_length"],
            action_horizon=source_cfg.get("action_horizon", action_horizon),
            action_stride=source_cfg.get("action_stride", None),
            action_fps=source_cfg.get("action_fps", None),
            prediction_horizon=source_cfg.get("prediction_horizon", None),
            image_size=source_cfg.get("image_size", data_cfg.get("image_size", 224)),
            action_dim=source_cfg.get("action_dim", data_cfg.get("action_dim", 7)),
            action_entity_dim=source_cfg.get("action_entity_dim", 7),
            subsets=source_cfg.get("subsets", None),
        ))
    return tuple(sources)
