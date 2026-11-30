"""Opt-in RoboScope Policy for the exact selected JAM LIBERO runtime."""
from __future__ import annotations

import argparse
import hashlib
import math
from pathlib import Path
import sys

import numpy as np
from roboscope_kit import (
    ActionChunk, ActionSpec, BenchmarkSpec, FeatureKind, FeatureSpec,
    Policy, PolicyCapabilities,
)

if __package__:
    from .roboscope_common import FEATURES, SUITE, REPRESENTATION, benchmark_spec, array_hash, configure_numerics, write_json
else:
    from roboscope_common import FEATURES, SUITE, REPRESENTATION, benchmark_spec, array_hash, configure_numerics, write_json


def load_runtime(root):
    root = Path(root).resolve()
    for name in ['jam', 'eval']:
        module = sys.modules.get(name)
        if module is not None and not Path(module.__file__).resolve().is_relative_to(root):
            raise RuntimeError(f'Refusing mixed runtime: {name} is already loaded from {module.__file__}')
    sys.path.insert(0, str(root))
    from eval.libero import close_loop
    from jam.inference import InferenceSettings, predict_native_actions
    return close_loop, InferenceSettings, predict_native_actions


class Session:
    """One episode's real observation history and pending full model plan."""
    def __init__(self, owner, instruction):
        self.owner = owner
        self.history = owner.settings.make_history()
        self.profiler = owner.native._LatencyProfiler(owner.options.get('profile', False), owner.device)
        with owner.torch.no_grad(), owner.native._autocast_context(owner.args, owner.device), self.profiler.gpu('encode_text_goal'):
            self.text, self.mask = owner.model.encode_instruction([instruction], device=owner.device)
        self.expected_step = 0
        self.pending = None
        self.plans = 0
        self.trace = []
        self.diagnostics = None

    def act(self, observation):
        owner = self.owner
        step = int(observation.step)
        if step != self.expected_step:
            raise ValueError(f'Observation step {step} != expected native step {self.expected_step}')
        frames = np.stack([observation.features[name] for name in FEATURES[:2]])
        if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[-1] != 3:
            raise ValueError('Expected two uint8 HWC RGB observations')
        with owner.torch.no_grad(), owner.native._autocast_context(owner.args, owner.device):
            image_size = getattr(owner.args, 'img_size', None) or owner.settings.image_size
            x = owner.native._preprocess_images(frames, image_size).unsqueeze(0).unsqueeze(0).to(owner.device)
            with self.profiler.gpu('encode_frame'):
                embedding = owner.model.encode_frames(x, camera_role_ids=owner.settings.camera_role_ids)
            self.history.append(embedding, step=step)
            event = {'step': step}
            if owner.trace:
                event.update(image_hashes=[array_hash(frame) for frame in frames], embedding=array_hash(embedding),
                    input_hash=array_hash(x), input_shape=list(x.shape), input_stride=list(x.stride()),
                    inference_mode=owner.torch.is_inference_mode_enabled())
            if step % owner.replan == 0:
                if self.diagnostics:
                    self.diagnostics.begin_plan()
                try:
                    with self.profiler.gpu('predict_real_history'):
                        prediction = self.history.predict(owner.model.predictor, text_tokens=self.text, text_mask=self.mask)
                finally:
                    if self.diagnostics:
                        self.diagnostics.end_plan(self.text.size(1))
                with self.profiler.gpu('action_head'):
                    actions = owner.predict_native_actions(
                        owner.model, prediction['state_h'].squeeze(1), self.history.embeddings[-1][:, -1],
                        owner.settings, text_tokens=self.text, text_mask=self.mask,
                        plan_horizon=owner.plan_horizon,
                    )
                raw = actions[0].float().cpu().numpy().astype('float32')
                codec = getattr(owner.native, '_libero_osc_to_env_action', None)
                if codec is None:
                    codec = owner.native._libero_command_rate_to_env_action
                self.pending = np.stack([codec(action, reference_dt=1. / owner.settings.reference_fps)
                                         for action in raw[:owner.replan]])
                if owner.args.binarize_gripper:
                    self.pending[:, -1] = np.sign(self.pending[:, -1])
                self.pending = np.ascontiguousarray(self.pending, dtype=np.float32)
                self.plans += 1
                if owner.trace:
                    event.update(raw_actions=raw.tolist(), native_actions=self.pending.tolist(),
                                 selected_steps=list(self.history.cached_indices),
                                 hidden=array_hash(prediction['state_h']))
            if self.diagnostics:
                self.diagnostics.append(frames, x)
        offset = step % owner.replan
        result = self.pending[offset:offset + owner.capture].copy()
        if result.shape != (owner.capture, 7):
            raise RuntimeError('Capture interval crosses a model replanning boundary')
        self.expected_step += owner.capture
        if owner.trace:
            self.trace.append(event)
        return ActionChunk(result)


class JAMPolicyService(Policy):
    def __init__(self):
        self.sessions = {}

    def load(self, context):
        import torch
        self.torch = torch
        options = context.metadata
        self.native, Settings, self.predict_native_actions = load_runtime(options['source_root'])
        configure_numerics()
        self.device = torch.device(options.get('device', 'cuda:0'))
        self.native.set_eval_global_seed(int(options.get('seed', 0)))
        self.model = self.native._load_jam(context.checkpoint_path, self.device,
                                         use_ema=bool(options.get('use_ema', True)))
        self.settings = Settings.from_config(self.model._checkpoint_config, 'libero',
            source_name=options.get('source_name'), context_frames=options.get('context_frames') or None)
        if not math.isclose(self.settings.native_fps, 20.) or not math.isclose(self.settings.control_fps, 20.):
            raise ValueError('This native-protocol adapter fixes LIBERO controls and observations to 20Hz')
        if self.model._checkpoint_config['action_head']['type'] != 'deterministic':
            raise ValueError('This strict adapter has not validated stochastic LIBERO decoders')
        if getattr(self.model.action_head, 'requires_proprio', False):
            raise ValueError('This adapter requires the visual-only LIBERO action head')
        if getattr(self.model.action_head, 'requires_last_action', False):
            raise ValueError('Issued-command-conditioned LIBERO Actors require a separate parity audit')
        self.args = self.native.build_parser().parse_args(['--jam_ckpt', context.checkpoint_path])
        for name in ('amp', 'binarize_gripper', 'img_size', 'control_fps', 'context_frames',
                     'source_name', 'plan_horizon', 'chunk_size'):
            if name in options:
                setattr(self.args, name, options[name])
        self.settings = self.native.configure_runtime(self.args, self.model)
        self.options = options
        self.plan_horizon = int(options.get('plan_horizon') or self.settings.action_horizon)
        self.replan = int(options.get('chunk_size') or min(8, self.plan_horizon))
        if not 1 <= self.replan <= self.plan_horizon <= self.settings.action_horizon:
            raise ValueError('Invalid independent plan/replan horizons')
        if getattr(self.settings, 'block_size', 0) and (
                self.plan_horizon != self.settings.action_horizon or self.replan != self.plan_horizon):
            raise ValueError('Block policies must execute their full native action horizon')
        safe = math.gcd(self.replan, self.settings.observation_stride)
        self.capture = int(options.get('capture_stride') or safe)
        if self.capture < 1 or safe % self.capture:
            raise ValueError('Capture would discard native history phases required by a future plan')
        self.native._validate_joint_control_dt(self.model, 1. / self.settings.control_fps,
                                              source_name=self.args.source_name)
        self.trace = bool(options.get('trace', False))
        self.trace_dir = Path(options['trace_dir']) if options.get('trace_dir') else None
        if self.trace_dir:
            self.trace_dir.mkdir(parents=True, exist_ok=True)
        return PolicyCapabilities(
            supported_benchmarks=('libero',), supported_suites={'libero': (SUITE,)},
            required_features=FEATURES, max_batch_size=1,
            supported_action_chunk_sizes=(self.capture,), action_representations={'libero': REPRESENTATION},
            observation_strides={'libero': self.capture},
        )

    def reset(self, context):
        if context.episode_id in self.sessions:
            raise ValueError('Duplicate active episode ID')
        self.sessions[context.episode_id] = Session(self, context.metadata['instruction'])
        if any(self.options.get(name) for name in ['save_video', 'save_attn_video',
                'save_spatial_feature_video', 'save_text_attn_video']):
            if __package__:
                from .roboscope_diagnostics import VideoDiagnostics
            else:
                from roboscope_diagnostics import VideoDiagnostics
            self.sessions[context.episode_id].diagnostics = VideoDiagnostics(self, context)

    def act(self, observation):
        return self.sessions[observation.episode_id].act(observation)

    def end_episode(self, episode_id):
        session = self.sessions.pop(episode_id, None)
        if session is not None:
            try:
                if session.diagnostics:
                    session.diagnostics.close()
            finally:
                if self.trace_dir:
                    write_json(self.trace_dir / (episode_id + '.json'), session.trace)
                if session.profiler.enabled:
                    write_json(Path(self.options['output']) / 'profiles' / (episode_id + '.json'), session.profiler.data)

    def unload(self):
        for episode in list(self.sessions):
            self.end_episode(episode)


if __name__ == '__main__':
    from roboscope_kit import run
    run(JAMPolicyService())
