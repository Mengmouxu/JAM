"""Native LIBERO observation cadence, deterministic math and audit records."""
from __future__ import annotations
from functools import wraps
import hashlib
import json
import math
import random
import time
from pathlib import Path
import numpy as np
import torch
from roboscope_kit import ActionSpec, BenchmarkSpec, FeatureKind, FeatureSpec
ROOT = Path(__file__).resolve().parents[2]
CAMERAS = ('agentview_image', 'robot0_eye_in_hand_image')
SUITE = 'jam_native'
REPRESENTATION = 'jam.libero.native-osc7-v1'
FEATURES = ('images.primary', 'images.wrist', 'language.instruction')

class CameraGate:
    """Skip only camera sensor work; retain all Observable sampling clocks."""
    def __init__(self, env):
        self.capture = True
        self.calls = 0
        self.real_calls = 0
        self.render_seconds = 0.0
        self.originals = []
        for name in CAMERAS:
            observable = env.env._observables[name]
            original = observable._sensor
            cached = [np.array(observable.obs, copy=True)]

            @wraps(original)
            def sensor(cache, original=original, cached=cached):
                self.calls += 1
                if self.capture:
                    start = time.perf_counter()
                    cached[0] = original(cache)
                    self.render_seconds += time.perf_counter() - start
                    self.real_calls += 1
                return cached[0]

            self.originals.append((observable, original))
            observable._sensor = sensor

    def close(self):
        for observable, original in self.originals:
            observable._sensor = original

def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def load_initials(suite, task_id):
    original = torch.load

    def load(*args, **kwargs):
        kwargs.setdefault('weights_only', False)
        return original(*args, **kwargs)

    torch.load = load
    try:
        return suite.get_task_init_states(task_id)
    finally:
        torch.load = original

def benchmark_spec():
    return BenchmarkSpec(
        name='libero', suite=SUITE, protocol_version='jam-libero-native-history-v1',
        features=(
            FeatureSpec('images.primary', FeatureKind.IMAGE, dtype='uint8'),
            FeatureSpec('images.wrist', FeatureKind.IMAGE, dtype='uint8'),
            FeatureSpec('language.instruction', FeatureKind.LANGUAGE, dtype='string'),
            FeatureSpec('state.proprioception', FeatureKind.STATE, required=False, dtype='float32'),
        ),
        action=ActionSpec('action.robot', 'Native relative OSC pose and gripper', 7),
        supported_action_representations=(REPRESENTATION,), default_action_representation=REPRESENTATION,
    )

def array_hash(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    value = np.ascontiguousarray(value)
    return hashlib.sha256(value.tobytes()).hexdigest()

def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def identity(item):
    return f"{item['suite']}-{item['task_id']:02d}-{item['trial_id']:02d}"


def capture_stride(replan, stride):
    if min(replan, stride) <= 0:
        raise ValueError('Native replan and observation stride must be positive')
    return math.gcd(replan, stride)


def configure_numerics():
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('medium')
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True)


def video_paths(options, item):
    return {name.removeprefix('save_'): str(Path(options['output']) / 'videos' / (identity(item) + suffix))
            if options.get(name, False) else None for name, suffix in [
                ('save_video', '.mp4'), ('save_attn_video', '_attn.mp4'),
                ('save_spatial_feature_video', '_spatial_feature.mp4'),
                ('save_text_attn_video', '_text_attn.mp4')]}
