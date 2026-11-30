"""Native action decoding and bounded real-observation history for deployment."""

from dataclasses import dataclass
import math

import torch


@dataclass(frozen=True)
class InferenceSettings:
    context_frames: int
    native_fps: float
    observation_stride: int
    image_size: int
    action_horizon: int
    action_dim: int
    reference_fps: float
    camera_role_ids: tuple
    action_fps: float | None = None
    prediction_horizon: int | None = None

    @property
    def native_dt(self):
        return 1.0 / self.native_fps

    @property
    def control_fps(self):
        return self.native_fps if self.action_fps is None else self.action_fps

    @property
    def action_dt(self):
        return 1.0 / self.control_fps

    @property
    def policy_horizon(self):
        return self.action_horizon if self.prediction_horizon is None else self.prediction_horizon

    @property
    def future_dt(self):
        return self.observation_stride * self.native_dt

    @classmethod
    def from_config(cls, cfg, adapter, *, source_name=None, context_frames=None):
        if adapter not in {"libero", "robotwin"}:
            raise ValueError(f"unsupported evaluation adapter {adapter!r}")
        sources = [source for source in cfg["data"]["sources"]
                   if source["adapter"] == adapter
                   and (source_name is None or source["name"] == source_name)]
        if not sources:
            raise ValueError(f"checkpoint has no {adapter!r} evaluation source {source_name!r}")
        runtime_cameras = (("image", "wrist_image") if adapter == "libero"
                           else ("head_camera", "left_camera", "right_camera"))

        def runtime_roles(source):
            cameras, roles = source["camera_keys"], source["camera_role_ids"]
            if len(cameras) != len(runtime_cameras) or len(roles) != len(cameras) or set(cameras) != set(runtime_cameras):
                raise ValueError(f"{adapter} evaluation requires cameras {runtime_cameras}")
            by_camera = dict(zip(cameras, roles))
            return tuple(by_camera[camera] for camera in runtime_cameras)

        signatures = {(float(s["native_fps"]),
                       float(s["native_fps"] if s.get("action_fps") is None else s["action_fps"]),
                       int(s["sample_stride"]),
                       int(cfg["action_head"]["action_chunk_size"] if s.get("prediction_horizon") is None else s["prediction_horizon"]),
                       runtime_roles(s)) for s in sources}
        if len(signatures) != 1:
            raise ValueError("ambiguous evaluation sources; select source_name explicitly")
        if any(int(s.get("action_stride", 1)) != 1 for s in sources):
            raise ValueError("native evaluation requires action_stride=1")
        source = sources[0]
        action_head = cfg["action_head"]
        settings = cls(
            context_frames=int(cfg["train"]["context_length"] if context_frames is None
                               else context_frames),
            native_fps=float(source["native_fps"]),
            observation_stride=int(source["sample_stride"]),
            image_size=int(cfg["image_size"]),
            action_horizon=int(action_head["action_chunk_size"]),
            action_dim=int(cfg["model"]["action_dim"]),
            reference_fps=float(cfg["reference_fps"]),
            camera_role_ids=runtime_roles(source),
            action_fps=None if source.get("action_fps") is None else float(source["action_fps"]),
            prediction_horizon=int(action_head["action_chunk_size"] if source.get("prediction_horizon") is None
                                   else source["prediction_horizon"]),
        )
        expected_dim = 16 if adapter == "robotwin" else 7
        if settings.action_dim != expected_dim:
            raise ValueError(f"{adapter} evaluation requires action_dim={expected_dim}")
        if len(settings.camera_role_ids) != (3 if adapter == "robotwin" else 2):
            raise ValueError(f"{adapter} evaluation camera roles do not match runtime views")
        if min(settings.context_frames, settings.observation_stride,
               settings.image_size, settings.action_horizon, settings.policy_horizon) <= 0:
            raise ValueError("evaluation context, stride, dimensions  must be positive")
        if any(not math.isfinite(x) or x <= 0 for x in
               (settings.native_fps, settings.control_fps, settings.reference_fps)):
            raise ValueError("evaluation FPS values must be finite and positive")
        if action_head['type'] != 'deterministic':
            raise ValueError('evaluation requires a deterministic action head')
        if adapter == 'robotwin' and (action_head.get('target_representation') != 'command_delta'
                                      or action_head.get('last_action') is not True):
            raise ValueError('RoboTwin evaluation requires a command_delta checkpoint with last_action enabled')
        return settings

    def make_history(self, *, cache_mode="rebuild"):
        return _JointObservationHistory(self.context_frames, self.native_dt,
                                       self.future_dt, self.observation_stride,
                                       cache_mode=cache_mode)


def load_policy_model(path, device, *, use_ema=False):
    """Use the release-only loader; requested EMA must never fall back online."""
    from jam.checkpoint import load_model

    model, cfg, payload = load_model(path, device=device, use_ema=use_ema)
    model.eval().requires_grad_(False)
    model._checkpoint_config = cfg
    return model, cfg, payload


class _JointObservationHistory:
    """Real native-step embeddings with phase-aligned independent causal context.

    Rebuild mode recomputes independent bounded windows. Sliding mode reuses
    retained layer KV, which can carry earlier causal context after eviction.
    Invalidate either cache when the instruction or predictor weights change.
    """

    def __init__(self, context_frames=15, native_dt=.05, future_dt=.4,
                 observation_stride=8, *, cache_mode="rebuild"):
        if cache_mode not in {"rebuild", "sliding"}:
            raise ValueError("cache_mode must be 'rebuild' or 'sliding'")
        self.cache_mode = cache_mode
        self.context_frames = int(context_frames)
        self.native_dt, self.future_dt = float(native_dt), float(future_dt)
        self.observation_stride = int(observation_stride)
        if (self.context_frames <= 0 or self.observation_stride <= 0
                or any(not math.isfinite(x) or x <= 0
                       for x in (self.native_dt, self.future_dt))):
            raise ValueError("joint history context and timing must be finite and positive")
        self.capacity = (self.context_frames - 1) * self.observation_stride + 1
        self.embeddings = []
        self.steps = []
        self.current_step = -1
        self.invalidate_cache()

    def invalidate_cache(self):
        self.cached_indices = []
        self.cache_origin = 0
        self.cache = None
        self.last_prediction = None

    def append(self, embedding, *, step=None):
        step = self.current_step + 1 if step is None else int(step)
        if step <= self.current_step:
            raise ValueError("real observation steps must be strictly increasing")
        if embedding.ndim not in (3, 4) or embedding.size(1) != 1:
            raise ValueError("observation embedding must have shape [B,1,D] or [B,1,V,D]")
        self.current_step = step
        self.embeddings.append(embedding.detach())
        self.steps.append(step)
        oldest = step - self.capacity + 1
        discard = next((i for i, value in enumerate(self.steps) if value >= oldest),
                       len(self.steps))
        del self.embeddings[:discard]
        del self.steps[:discard]

    @torch.no_grad()
    def predict(self, predictor, *, text_tokens, text_mask):
        if not self.embeddings:
            raise RuntimeError("no real observations available")
        if (getattr(predictor, "physical_time", False) and self.cache is not None
                and self.cache.get("plan_horizon_s") != predictor.policy_horizon_seconds):
            self.invalidate_cache()
        stride = self.observation_stride
        positions = [i for i, step in enumerate(self.steps)
                     if step % stride == self.current_step % stride][-self.context_frames:]
        indices = [self.steps[i] for i in positions]
        embeddings = [self.embeddings[i] for i in positions]
        append_only = (self.cache is not None and self.cached_indices
                       and indices[:len(self.cached_indices)] == self.cached_indices)
        if self.cache_mode == "sliding" and self.cache is not None and self.cached_indices:
            last = self.cached_indices[-1]
            new_indices = [step for step in indices if step > last]
            expected = [last + stride * (i+1) for i in range(len(new_indices))]
            append_only = (last % stride == self.current_step % stride
                           and indices[-1] >= last and new_indices == expected)
        if not append_only:
            sequence = torch.cat(embeddings, dim=1)
            self.cache_origin = indices[0]
            state_time = torch.tensor(indices, device=sequence.device, dtype=torch.float32)[None]
            state_time = (state_time - self.cache_origin) * self.native_dt
            output, self.cache = predictor.prefill_cache(
                sequence, text_tokens=text_tokens, text_mask=text_mask,
                state_time=state_time, transition_dt=self.future_dt,
                max_cache_tokens=self.context_frames + int(self.cache_mode == "rebuild"),
                sliding_window=self.cache_mode == "sliding",
                context_window=(self.context_frames if self.cache_mode == "sliding" else None),
            )
            self.last_prediction = {k: v[:, -1:] for k, v in output.items()}
        else:
            new = [i for i, step in enumerate(indices) if step > self.cached_indices[-1]]
            if new:
                sequence = torch.cat([embeddings[i] for i in new], dim=1)
                times = [[(indices[i] - self.cache_origin) * self.native_dt for i in new]]
                output, self.cache = predictor.cached_step(
                    sequence, self.cache,
                    state_time=torch.tensor(times, device=sequence.device, dtype=torch.float32),
                    transition_dt=self.future_dt,
                )
                self.last_prediction = {k: v[:, -1:] for k, v in output.items()}
        self.cached_indices = indices
        return self.last_prediction


@torch.no_grad()
def predict_native_actions(model, hidden, z_now, settings, *, text_tokens,
                           text_mask, plan_horizon=None, return_current_pose=False,
                           last_action=None, last_action_valid=None):
    """Decode physical-time queries into native commands or world-pose goals."""
    horizon = settings.action_horizon
    prefix = horizon if plan_horizon is None else int(plan_horizon)
    if not 1 <= prefix <= horizon:
        raise ValueError(f"plan_horizon must be between 1 and checkpoint H={horizon}")
    if (int(model.action_head.action_chunk_size) != horizon
            or int(model.action_head.action_dim) != settings.action_dim):
        raise ValueError("checkpoint config and action head dimensions disagree")
    times = torch.arange(1, horizon + 1, device=hidden.device,
                         dtype=torch.float32)[None] * settings.action_dt
    times = times.expand(hidden.size(0), -1)
    if return_current_pose and not model.action_head.joint_pose:
        raise ValueError('current pose output requires a RoboTwin action head')
    actions = model.predict_actions(hidden, z_now=z_now,
        action_time=times, future_time=times[:, -1], text_tokens=text_tokens,
        text_mask=text_mask, return_current_pose=return_current_pose,
        **({'last_action': last_action, 'last_action_valid': last_action_valid}
           if last_action is not None or last_action_valid is not None else {}))
    expected = (hidden.size(0), horizon + int(return_current_pose), settings.action_dim)
    if actions.shape != expected or not bool(torch.isfinite(actions).all()):
        raise RuntimeError(f"invalid native action chunk; expected finite {expected}, got {tuple(actions.shape)}")
    return actions[:, :prefix + int(return_current_pose)]
