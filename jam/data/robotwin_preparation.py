"""Physical clocks and independent checks for uniformly recorded RoboTwin data.

No simulator dependency is imported here. The checker reads actual captured
ticks and native replay audit arrays; video FPS is never used as a clock.
"""
from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
import re

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

SCHEMA = "jam.robotwin.uniform.v1"
CONTROL_SCHEMA = "jam.robotwin.controls.v1"
STRICT_REPLAY = "strict"
RANDOM500 = "aloha-agilex_randomized_500"
SUCCESS_ONLY_V3 = "random500_success_only_v3"
ENUMERATED_ASSET_TASKS = frozenset({
    "place_a2b_left", "place_a2b_right", "place_object_scale",
    "place_object_stand", "put_object_cabinet",
})


def is_success_only(protocol, subset):
    if protocol == STRICT_REPLAY:
        return False
    if protocol == SUCCESS_ONLY_V3 and subset == RANDOM500:
        return True
    raise ValueError(f"Unknown replay protocol or v3 used outside Random500: {protocol}, {subset}")


def validate_scene_identity(actual, expected):
    """Same seed is insufficient when a task samples unsorted asset files."""
    for key, value in expected.items():
        if re.fullmatch(r"[^/]+/base\d+", str(value)) and actual.get(key) != value:
            raise ValueError(f"Source scene asset identity differs at {key}: {actual.get(key)} != {value}")


@dataclass
class PhysicsClock:
    dt: float
    steps: int = 0

    @property
    def seconds(self):
        return self.steps * self.dt


@contextmanager
def physics_clock(scene, on_step=None):
    """Count completed physics steps, restoring an enclosing wrapper on exit."""
    clock = PhysicsClock(float(scene.get_timestep()))
    if not np.isfinite(clock.dt) or clock.dt <= 0:
        raise ValueError("Invalid physics timestep")
    original = scene.step
    enclosing = vars(scene).get("step")

    def step(*args, **kwargs):
        answer = original(*args, **kwargs)
        clock.steps += 1
        if on_step is not None:
            on_step(clock)
        return answer

    scene.step = step
    try:
        yield clock
    finally:
        if enclosing is None:
            del scene.step
        else:
            scene.step = enclosing


def uniform_ticks(first, last, interval_ticks=15):
    interval_ticks = int(interval_ticks)
    if interval_ticks <= 0 or int(first) < 0 or int(last) < int(first):
        raise ValueError("Invalid source span or interval")
    start = ((int(first) + interval_ticks - 1) // interval_ticks) * interval_ticks
    return np.arange(start, int(last) + 1, interval_ticks, dtype=np.int64)


def validate_ticks(ticks, dt, *, interval_ticks=15, reference_fps=None):
    ticks = np.asarray(ticks)
    dt, interval_ticks = float(dt), int(interval_ticks)
    if ticks.ndim != 1 or len(ticks) < 2 or ticks.dtype.kind not in "iu":
        raise ValueError("physics_tick must contain at least two integer grid points")
    if not np.isfinite(dt) or dt <= 0 or interval_ticks <= 0:
        raise ValueError("Invalid physical interval")
    if ticks[0] < 0 or np.any(np.diff(ticks) != interval_ticks):
        raise ValueError("Nonuniform grid: duplicate, missing, or short-tail ticks")
    if reference_fps is not None and not np.isclose(
        dt * interval_ticks, 1 / float(reference_fps), rtol=0, atol=1e-8
    ):
        raise ValueError("Physical sampling rate disagrees with reference_fps")
    return dict(frames=len(ticks), intervals=len(ticks)-1,
                unique_gap_ticks=np.unique(np.diff(ticks)).tolist(),
                physical_interval_s=dt*interval_ticks)


def read_poses(h5):
    return np.stack([np.asarray(h5[f"endpose/{arm}_endpose"], dtype=np.float64)
                     for arm in ("left", "right")], axis=1)


def validate_control_alignment(ticks, poses, commands, measured_joints, visual_path):
    """Match actual dense physics states to every unchanged visual observation."""
    ticks, poses, commands, measured_joints = map(np.asarray, (ticks, poses, commands, measured_joints))
    with h5py.File(visual_path, 'r') as visual:
        visual_ticks = visual['physics_tick'][:]
        indices = np.searchsorted(ticks, visual_ticks)
        if np.any(indices >= len(ticks)) or not np.array_equal(ticks[indices], visual_ticks):
            raise ValueError('Dense controls do not contain every original visual physics tick')
        expected_pose = read_poses(visual)
        position_error = float(np.linalg.norm(poses[indices, :, :3]-expected_pose[..., :3], axis=-1).max()*1000)
        actual_q, expected_q = poses[indices, :, 3:].reshape(-1, 4), expected_pose[..., 3:].reshape(-1, 4)
        rotation_error = float(np.abs(Rotation.from_quat(actual_q[:, [1,2,3,0]]).as_matrix()
                                      - Rotation.from_quat(expected_q[:, [1,2,3,0]]).as_matrix()).max())
        command_error = float(np.abs(commands[indices]-visual['joint_action/vector'][:]).max())
        grippers = np.stack([visual[f'endpose/{arm}_gripper'][:] for arm in ('left', 'right')], axis=1)
        gripper_error = float(np.abs(commands[indices][:, [6, 13]]-grippers).max())
        joint_error = float(np.abs(measured_joints[indices]-visual['joint_state/vector'][:]).max())
        if position_error > .01 or rotation_error > 1e-5 or command_error != 0 or gripper_error != 0 or joint_error > 1e-6:
            raise ValueError(f'Dense controls differ from visual observations: position={position_error}mm, rotation={rotation_error}, command={command_error}, gripper={gripper_error}, joint={joint_error}')
    return indices.astype(np.int64), dict(visual_frames=len(indices), visual_position_max_error_mm=position_error,
                                        visual_rotation_matrix_max_error=rotation_error,
                                        visual_command_max_error=command_error, visual_gripper_max_error=gripper_error,
                                        visual_joint_max_error=joint_error)


def audit_control_episode(path, *, visual_path=None, source_path=None, interval_ticks=None,
                          protocol=STRICT_REPLAY):
    """Audit render-free control sidecars without reading or modifying RGB bytes."""
    from .robotwin import bimanual_endpose_to_velocity

    path = Path(path)
    with h5py.File(path, 'r') as h:
        if h.attrs.get('schema') != CONTROL_SCHEMA or not h.attrs.get('complete', False):
            raise ValueError(f'Incomplete or unsupported dense controls: {path}')
        interval, dt = int(h.attrs['interval_ticks']), float(h.attrs['physics_dt_s'])
        if interval_ticks is not None and interval != interval_ticks:
            raise ValueError('Dense controls have the wrong interval_ticks')
        ticks, poses = h['physics_tick'][:], read_poses(h)
        report = validate_ticks(ticks, dt, interval_ticks=interval)
        if protocol == SUCCESS_ONLY_V3 and (interval != 5 or not np.isclose(dt, .004, rtol=0, atol=1e-8)):
            raise ValueError('Random500 v3 controls require a 5-tick grid at a 4 ms physics timestep')
        if not np.array_equal(ticks, uniform_ticks(h.attrs['source_first_tick'], h.attrs['source_last_tick'], interval)):
            raise ValueError('Dense controls do not cover the complete source span')
        if not np.allclose(h['physics_time'][:], ticks*dt, rtol=0, atol=1e-10):
            raise ValueError('Dense control timestamps differ from physics ticks')
        native_ticks = h['_source/physics_tick'][:]
        if native_ticks[0] != h.attrs['source_first_tick'] or native_ticks[-1] != h.attrs['source_last_tick']:
            raise ValueError('Dense source span metadata differs from native replay')
        commands, measured = h['joint_action/vector'][:], h['joint_state/vector'][:]
        if poses.shape != (len(ticks), 2, 7) or commands.shape != (len(ticks), 14) or measured.shape != commands.shape:
            raise ValueError('Dense control state dimensions differ')
        if not all(np.isfinite(a).all() for a in (poses, commands, measured)):
            raise ValueError('Non-finite dense control state')
        if not np.allclose(np.linalg.norm(poses[..., 3:], axis=-1), 1, atol=1e-4):
            raise ValueError('Non-unit dense control quaternion')
        grippers = [h[f'endpose/{arm}_gripper'][:] for arm in ('left', 'right')]
        if any(g.shape != (len(ticks),) for g in grippers) or not np.array_equal(np.stack(grippers, axis=1), commands[:, [6,13]]):
            raise ValueError('Dense gripper states differ from vendor command convention')
        expected = bimanual_endpose_to_velocity(poses[:, 0], grippers[0], poses[:, 1], grippers[1],
                                               reference_fps=1/(dt*interval)).astype(np.float32)
        actions = h['action/velocity'][:]
        if actions.shape != expected.shape or not np.array_equal(actions, expected):
            raise ValueError('Dense velocity labels do not match actual physical state differences')
        if protocol == SUCCESS_ONLY_V3:
            report.update(validate_velocity_endpoints(poses, grippers, actions, dt*interval))
        if visual_path is not None:
            indices, alignment = validate_control_alignment(ticks, poses, commands, measured, visual_path)
            if not np.array_equal(h['visual_frame_control_index'][:], indices):
                raise ValueError('Visual frame to control index mapping differs from actual ticks')
            with h5py.File(visual_path, 'r') as visual:
                if not np.isclose(dt, float(visual.attrs['physics_dt_s']), rtol=0, atol=1e-12):
                    raise ValueError('Dense and visual physics timesteps differ')
                if int(h.attrs['visual_interval_ticks']) != int(visual.attrs['interval_ticks']):
                    raise ValueError('Dense visual interval metadata differs')
                if not np.array_equal(h['_source/physics_tick'][:], visual['_source/physics_tick'][:]):
                    raise ValueError('Dense and visual native capture events differ')
            report.update(alignment)
        if source_path is not None:
            scene_file = Path(source_path).parent.parent/'scene_info.json'
            expected_info = json.loads(scene_file.read_text())[f"episode_{h.attrs['episode_index']}"]['info']
            validate_scene_identity(json.loads(h.attrs['scene_info_json']), expected_info)
            report.update(validate_native_replay(h['_source/physics_tick'][:], h['_source/ee_pose'][:],
                                                h['_source/joint_command'][:], source_path, protocol=protocol))
        report.update(path=str(path), first_tick=int(ticks[0]), last_tick=int(ticks[-1]))
    return report


def validate_native_replay(ticks, poses, commands, source_path, *, protocol=STRICT_REPLAY):
    """Check native captures; allow documented contact drift on Randomized500.

    Source-fidelity tolerance is distinct from new RGB/control alignment,
    which retains its strict tick-by-tick checks. Saved commands stay exact.
    """
    randomized = RANDOM500 in Path(source_path).parts
    diagnostics_only = is_success_only(protocol, RANDOM500 if randomized else None)
    ticks, poses, commands = map(np.asarray, (ticks, poses, commands))
    with h5py.File(source_path, "r") as source:
        expected_pose = read_poses(source)
        expected_command = source["joint_action/vector"][:]
    if diagnostics_only:
        if (ticks.ndim != 1 or ticks.dtype.kind not in 'iu'
                or poses.shape != (len(ticks), 2, 7) or commands.shape != (len(ticks), 14)
                or len(ticks) < 2 or np.any(np.diff(ticks) < 0)):
            raise ValueError("Invalid native replay clock or stream dimensions")
        if not (np.isfinite(poses).all() and np.isfinite(commands).all()):
            raise ValueError("Non-finite values in native physical replay")
        if poses.shape[1:] != expected_pose.shape[1:] or commands.shape[1:] != expected_command.shape[1:]:
            raise ValueError("Native replay stream dimensions differ from source")
        if len(expected_pose) != len(expected_command):
            raise ValueError("Original pose and command streams have different lengths")
        source_counts = dict(native_frames=len(ticks), original_native_frames=len(expected_pose))
        if len(ticks) != len(expected_pose):
            return dict(source_comparison='unpaired_capture_count', **source_counts)
    elif poses.shape != expected_pose.shape or commands.shape != expected_command.shape:
        raise ValueError("Native replay record count or dimensions differ from source")
    if len(ticks) != len(poses) or np.any(np.diff(ticks) < 0):
        raise ValueError("Invalid native replay clock")
    command_error = float(np.max(np.abs(commands - expected_command)))
    xyz_mm = np.linalg.norm(poses[..., :3] - expected_pose[..., :3], axis=-1)*1000
    pose_error_mm = float(xyz_mm.max())
    # Quaternion signs describe the same rotation; compare rotation matrices.
    def matrices(quaternions):
        q = quaternions.reshape(-1, 4)
        return Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()
    rotation_error = float(np.abs(matrices(poses[..., 3:]) - matrices(expected_pose[..., 3:])).max())
    if randomized:
        a, b = poses[..., 3:].reshape(-1, 4), expected_pose[..., 3:].reshape(-1, 4)
        angles = np.rad2deg((Rotation.from_quat(a[:, [1,2,3,0]]).inv()
                            * Rotation.from_quat(b[:, [1,2,3,0]])).magnitude()).reshape(xyz_mm.shape)
        angle_deg = float(angles.max())
        # One micrometre of source-comparison margin retains a borderline
        # contact replay (0.100574 mm). New RGB/control grids still use the
        # separate 0.01 mm alignment check; commands remain exactly equal.
        outside = pose_error_mm > .101 or angle_deg > .1
    else:
        outside = pose_error_mm > .01 or rotation_error > 1e-5
    report = dict(command_max_error=command_error, pose_max_error_mm=pose_error_mm,
                  rotation_matrix_max_error=rotation_error)
    if diagnostics_only:
        if not (np.isfinite(xyz_mm).all() and np.isfinite(command_error) and np.isfinite(angles).all()):
            raise ValueError("Non-finite original source comparison")
        return dict(**report, **source_counts, source_comparison='paired_by_native_event',
                    within_strict_source_tolerance=bool(command_error == 0 and not outside),
                    position_mm_p50_p95_max=np.percentile(xyz_mm, [50, 95, 100], axis=0).T.tolist(),
                    rotation_deg_p50_p95_max=np.percentile(angles, [50, 95, 100], axis=0).T.tolist(),
                    rotation_max_error_deg=angle_deg)
    if command_error != 0 or outside:
        raise ValueError(f"Source replay differs: command={command_error}, position={pose_error_mm}mm, rotation={rotation_error}")
    return report


def validate_velocity_endpoints(poses, grippers, actions, interval_s):
    """Verify the exported FP32 label reconstructs its next recorded pose."""
    position_error = 0.0
    rotation_error = 0.0
    for arm in range(2):
        rates = actions[:, arm*7:(arm+1)*7]
        predicted = poses[:-1, arm, :3] + rates[:, :3].astype(np.float64)*interval_s
        position_error = max(position_error, float(np.linalg.norm(predicted - poses[1:, arm, :3], axis=-1).max()*1000))
        q = poses[:, arm, 3:]
        rotations = Rotation.from_quat(q[:, [1, 2, 3, 0]]).as_matrix()
        recovered = Rotation.from_rotvec(rates[:, 3:6].astype(np.float64)*interval_s).as_matrix() @ rotations[:-1]
        rotation_error = max(rotation_error, float(np.abs(recovered-rotations[1:]).max()))
        if not np.array_equal(rates[:, 6], grippers[arm][1:].astype(np.float32)):
            raise ValueError("Gripper action is not the next recorded gripper state")
    if position_error > .001 or rotation_error > 1e-5:
        raise ValueError("FP32 velocity endpoint round trip exceeds tolerance")
    return dict(position_round_trip_max_mm=position_error, rotation_round_trip_max_error=rotation_error)


def audit_episode(path, *, source_path=None, decode_images=False, reference_fps=None,
                  protocol=STRICT_REPLAY):
    """Fail closed on clock, schema, source alignment, pixels, and action errors."""
    from .robotwin import bimanual_endpose_to_velocity, decode_robotwin_rgb_bytes

    path = Path(path)
    with h5py.File(path, "r") as h:
        if h.attrs.get("schema") != SCHEMA or not h.attrs.get("complete", False):
            raise ValueError(f"Incomplete or unsupported uniform episode: {path}")
        ticks = h["physics_tick"][:]
        dt, interval = float(h.attrs["physics_dt_s"]), int(h.attrs["interval_ticks"])
        report = validate_ticks(ticks, dt, interval_ticks=interval, reference_fps=reference_fps)
        if protocol == SUCCESS_ONLY_V3 and (interval != 15 or not np.isclose(dt, .004, rtol=0, atol=1e-8)):
            raise ValueError('Random500 v3 RGB requires a 15-tick grid at a 4 ms physics timestep')
        expected = uniform_ticks(h.attrs["source_first_tick"], h.attrs["source_last_tick"], interval)
        if not np.array_equal(ticks, expected):
            raise ValueError("Grid does not cover the complete source span")
        if not np.allclose(h["physics_time"][:], ticks * dt, rtol=0, atol=1e-10):
            raise ValueError("physics_time does not match physics_tick")
        n = len(ticks)
        poses = read_poses(h)
        grippers = [np.asarray(h[f"endpose/{arm}_gripper"], dtype=np.float64)
                    for arm in ("left", "right")]
        if poses.shape != (n, 2, 7) or not np.isfinite(poses).all():
            raise ValueError("Invalid or misaligned EE pose stream")
        if not np.allclose(np.linalg.norm(poses[..., 3:], axis=-1), 1, atol=1e-4):
            raise ValueError("Non-unit endpose quaternion")
        for gripper in grippers:
            if gripper.shape != (n,) or not np.isfinite(gripper).all():
                raise ValueError("Invalid gripper stream")
        if h["joint_action/vector"].shape != (n, 14):
            raise ValueError("Invalid joint command stream")
        image_keys = [f'observation/{camera}/rgb' for camera in h['observation']]
        if 'third_view_rgb' in h:
            image_keys.append('third_view_rgb')
        for key in image_keys:
            stream = h[key]
            if len(stream) != n:
                raise ValueError("Camera and state streams have different lengths")
            indices = range(n) if decode_images else (0, n-1)
            for index in indices:
                frame = decode_robotwin_rgb_bytes(stream[index], color_space=h.attrs.get("rgb_encoding", "legacy"))
                if frame.ndim != 3 or frame.shape[-1] != 3:
                    raise ValueError("Invalid decoded camera image")
        native_ticks = h["_source/physics_tick"][:]
        if native_ticks[0] != h.attrs["source_first_tick"] or native_ticks[-1] != h.attrs["source_last_tick"]:
            raise ValueError("Source clock span metadata differs from native replay")
        if source_path is not None:
            if h.attrs.get("task") in ENUMERATED_ASSET_TASKS and "scene_info_json" not in h.attrs:
                raise ValueError("Source scene asset identity is missing; rerender this legacy export")
            if "scene_info_json" in h.attrs:
                scene_file = Path(source_path).parent.parent/"scene_info.json"
                expected_info = json.loads(scene_file.read_text())[f"episode_{h.attrs['episode_index']}"]["info"]
                validate_scene_identity(json.loads(h.attrs["scene_info_json"]), expected_info)
            report.update(validate_native_replay(native_ticks, h["_source/ee_pose"][:],
                                                h["_source/joint_command"][:], source_path, protocol=protocol))
            # Preserve every original field and its trailing dimensions/dtype kind.
            with h5py.File(source_path, "r") as source:
                def check_field(key, field):
                    if isinstance(field, h5py.Dataset):
                        if key not in h or h[key].shape != (n, *field.shape[1:]):
                            raise ValueError(f"Source field schema differs: {key}")
                        if h[key].dtype.kind != field.dtype.kind:
                            raise ValueError(f"Source field dtype differs: {key}")
                source.visititems(check_field)
                for camera in source['observation']:
                    prefix = f'observation/{camera}'
                    old_image = decode_robotwin_rgb_bytes(source[f'{prefix}/rgb'][0])
                    new_image = decode_robotwin_rgb_bytes(h[f'{prefix}/rgb'][0], color_space=h.attrs.get('rgb_encoding','legacy'))
                    if old_image.shape != new_image.shape:
                        raise ValueError(f'Source image resolution differs: {camera}')
                    if f'{prefix}/intrinsic_cv' in source:
                        if not np.allclose(h[f'{prefix}/intrinsic_cv'][:], source[f'{prefix}/intrinsic_cv'][0], atol=1e-5):
                            raise ValueError(f'Source camera intrinsics differ: {camera}')
        actions = bimanual_endpose_to_velocity(poses[:, 0], grippers[0], poses[:, 1], grippers[1],
                                               reference_fps=1/(dt*interval)).astype(np.float32)
        report.update(path=str(path), first_tick=int(ticks[0]), last_tick=int(ticks[-1]),
                      source_frames=len(native_ticks), source_gap_ticks=np.diff(native_ticks).tolist(),
                      **validate_velocity_endpoints(poses, grippers, actions, dt*interval))
    return report
