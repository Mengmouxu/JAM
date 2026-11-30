"""Read-only, episode-level action quality checks on recorded physical clocks.

These diagnostics do not prove that fast motion is invalid. Speed cutoffs mark
native transitions so samplers can reject affected sequences while preserving
the rest of the episode. Only malformed data/clocks exclude complete episodes.
No labels or image/action pairs are changed.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path
import re

import h5py
import numpy as np
from scipy.spatial.transform import Rotation

EXCLUSION_SCHEMA = "jam.robotwin.episode_exclusions.v1"
CAMERAS = ("head_camera", "left_camera", "right_camera")
ARM_JOINTS = np.array([0, 1, 2, 3, 4, 5, 7, 8, 9, 10, 11, 12])


@dataclass(frozen=True)
class QualityThresholds:
    """Physical-unit review cutoffs, not published LingBot or validity limits.

    The default angular cutoff is the previous 15deg/60ms audit's *rate*.
    Acceleration, jerk, and tracking have no default rejection threshold:
    contacts and tracking lag can legitimately produce large values.
    """
    linear_speed_m_s: float = 1.0
    angular_speed_rad_s: float = float(np.deg2rad(15) / .06)
    linear_acceleration_m_s2: float | None = None
    angular_acceleration_rad_s2: float | None = None
    linear_jerk_m_s3: float | None = None
    angular_jerk_rad_s3: float | None = None
    joint_position_error_rad: float | None = None
    joint_velocity_mismatch_rad_s: float | None = None

    def __post_init__(self):
        for name, value in asdict(self).items():
            if value is not None and (not np.isfinite(value) or value <= 0):
                raise ValueError(f"{name} must be finite and positive")


def trajectory_derivatives(poses, times):
    """Return world-frame EE velocity/acceleration/jerk at actual midpoint times.

    Poses are [T,2,7] in xyz,qwxyz order. Angular velocity uses the shortest
    SO(3) rotation between successive poses and is invariant to quaternion sign.
    Finite differences are recording-grid diagnostics, not 250Hz instantaneous
    dynamics; rotations greater than pi between captures cannot be resolved.
    """
    poses, times = np.asarray(poses, dtype=np.float64), np.asarray(times, dtype=np.float64)
    if poses.shape != (len(times), 2, 7) or times.ndim != 1 or len(times) < 2:
        raise ValueError("Expected [T,2,7] poses and at least two timestamps")
    norms = np.linalg.norm(poses[..., 3:], axis=-1)
    if (not np.isfinite(poses).all() or not np.isfinite(times).all()
            or not np.isfinite(norms).all() or np.any(norms <= 1e-12)
            or np.any(np.diff(times) <= 0)):
        raise ValueError("Nonfinite pose/time, zero quaternion, or nonincreasing time")
    q = poses[..., 3:] / norms[..., None]
    rotations = Rotation.from_quat(q[..., [1, 2, 3, 0]].reshape(-1, 4)).as_matrix()
    rotations = rotations.reshape(len(times), 2, 3, 3)
    relative = rotations[1:] @ np.swapaxes(rotations[:-1], -1, -2)
    angular = Rotation.from_matrix(relative.reshape(-1, 3, 3)).as_rotvec().reshape(-1, 2, 3)
    velocity = np.concatenate((np.diff(poses[..., :3], axis=0), angular), axis=-1)
    velocity /= np.diff(times)[:, None, None]
    result = {"velocity": velocity, "velocity_time": (times[:-1] + times[1:]) / 2}
    for name, previous in (("acceleration", "velocity"), ("jerk", "acceleration")):
        previous_time = result[f"{previous}_time"]
        result[name] = np.diff(result[previous], axis=0) / np.diff(previous_time)[:, None, None]
        result[f"{name}_time"] = (previous_time[:-1] + previous_time[1:]) / 2
    return result


def _summary(values):
    values = np.asarray(values, dtype=np.float64)
    if not values.size:
        return {"count": 0, "max": None, "p50": None, "p95": None, "p99": None}
    return dict(count=values.size, max=float(values.max()),
                **{f"p{p}": float(np.percentile(values, p)) for p in (50, 95, 99)})


def _joint_tracking(command, measured, times):
    # Do not wrap: RoboTwin targets and measured joints are unwrapped positions.
    error = command[:, ARM_JOINTS] - measured[:, ARM_JOINTS]
    measured_v = np.diff(measured[:, ARM_JOINTS], axis=0) / np.diff(times)[:, None]
    command_v = np.diff(command[:, ARM_JOINTS], axis=0) / np.diff(times)[:, None]
    mismatch = measured_v - command_v
    frame, joint = np.unravel_index(np.abs(mismatch).argmax(), mismatch.shape)
    return dict(
        joint_indices=ARM_JOINTS.tolist(),
        joint_position_error_rad=_summary(np.abs(error)),
        measured_joint_velocity_rad_s=_summary(np.abs(measured_v)),
        command_joint_velocity_rad_s=_summary(np.abs(command_v)),
        joint_velocity_mismatch_rad_s=_summary(np.abs(mismatch)),
        peak_velocity_mismatch=dict(frame=int(frame), joint_index=int(ARM_JOINTS[joint]),
            time_s=float(times[frame]), dt_s=float(times[frame+1]-times[frame]),
            measured_velocity_rad_s=float(measured_v[frame, joint]),
            command_velocity_rad_s=float(command_v[frame, joint]),
            tracking_error_rad_at_start=float(error[frame, joint])),
    )


def _rgb_control_alignment(control_path, rgb_path, *, time_tolerance):
    """Check every captured visual state against its dense physical-tick state."""
    result = dict(path=str(Path(rgb_path).resolve()), shared_frames=0, failures=[])
    failures = result["failures"]
    try:
        with h5py.File(control_path, "r") as control, h5py.File(rgb_path, "r") as visual:
            dense_ticks = np.asarray(control["physics_tick"])
            visual_ticks = np.asarray(visual["physics_tick"])
            if (dense_ticks.ndim != 1 or visual_ticks.ndim != 1 or len(visual_ticks) < 2
                    or np.any(np.diff(visual_ticks) <= 0)):
                failures.append("rgb_control_tick_mismatch")
                return result
            indices = np.searchsorted(dense_ticks, visual_ticks)
            if np.any(indices >= len(dense_ticks)) or not np.array_equal(dense_ticks[indices], visual_ticks):
                failures.append("rgb_control_tick_mismatch")
                return result
            result["shared_frames"] = len(indices)
            if "visual_frame_control_index" in control:
                if not np.array_equal(np.asarray(control["visual_frame_control_index"]), indices):
                    failures.append("rgb_control_index_mismatch")
            dense_times = np.asarray(control["physics_time"])[indices]
            visual_times = np.asarray(visual["physics_time"])
            if (visual_times.shape != dense_times.shape or not np.isfinite(visual_times).all()
                    or not np.allclose(dense_times, visual_times, rtol=0, atol=time_tolerance)):
                failures.append("rgb_control_time_mismatch")
            position_error, rotation_error = [], []
            for arm in ("left", "right"):
                a = np.asarray(control[f"endpose/{arm}_endpose"])[indices]
                b = np.asarray(visual[f"endpose/{arm}_endpose"])
                if a.shape != b.shape or not np.isfinite(b).all():
                    failures.append("rgb_control_pose_mismatch")
                    continue
                position_error.append(float(np.linalg.norm(a[:, :3]-b[:, :3], axis=-1).max())*1000)
                ra = Rotation.from_quat(a[:, [4, 5, 6, 3]])
                rb = Rotation.from_quat(b[:, [4, 5, 6, 3]])
                rotation_error.append(float((ra*rb.inv()).magnitude().max()))
                if not np.array_equal(np.asarray(control[f"endpose/{arm}_gripper"])[indices],
                                      np.asarray(visual[f"endpose/{arm}_gripper"])):
                    failures.append("rgb_control_gripper_mismatch")
            result["position_max_error_mm"] = max(position_error, default=0.)
            result["rotation_max_error_rad"] = max(rotation_error, default=0.)
            if result["position_max_error_mm"] > .01 or result["rotation_max_error_rad"] > 1e-5:
                failures.append("rgb_control_pose_mismatch")
            for name, tolerance in (("joint_action", 0.), ("joint_state", 1e-6)):
                key = f"{name}/vector"
                if key in control and key in visual:
                    a, b = np.asarray(control[key])[indices], np.asarray(visual[key])
                    if a.shape != b.shape or not np.allclose(a, b, rtol=0, atol=tolerance):
                        failures.append(f"rgb_control_{name}_mismatch")
            for camera in CAMERAS:
                key = f"observation/{camera}/rgb"
                if key not in visual or visual[key].shape[0] != len(indices):
                    failures.append("rgb_camera_length_mismatch")
            if ("plan_sha256" in control.attrs and "plan_sha256" in visual.attrs
                    and control.attrs["plan_sha256"] != visual.attrs["plan_sha256"]):
                failures.append("rgb_control_plan_mismatch")
    except (OSError, ValueError, TypeError, KeyError, IndexError) as error:
        failures.append("unreadable_rgb_alignment")
        result["read_error"] = str(error)
    failures[:] = sorted(set(failures))
    return result


def audit_episode(path, *, expected_dt=None, thresholds=None, include_series=False,
                  camera_keys=CAMERAS, time_tolerance=1e-7, rgb_path=None):
    """Audit one recording without modifying it; malformed episodes return reasons.

    ``expected_dt=.02`` checks the true 50Hz contract. Time is never inferred
    from filename, video FPS, or frame number. Camera checks cover alignment;
    pixel decoding and native replay identity remain preparation checks.
    ``camera_keys=()`` accepts control-only files. An optional ``rgb_path``
    verifies dense control states at every original captured RGB tick.
    """
    thresholds = thresholds or QualityThresholds()
    if expected_dt is not None and (not np.isfinite(expected_dt) or expected_dt <= 0):
        raise ValueError("expected_dt must be finite and positive")
    if not np.isfinite(time_tolerance) or time_tolerance <= 0:
        raise ValueError("time_tolerance must be finite and positive")
    path = Path(path)
    match = re.fullmatch(r"episode(\d+)", path.stem)
    report = dict(path=str(path.resolve()), task=path.parents[2].name,
                  subset=path.parents[1].name, episode=int(match[1]) if match else -1,
                  frames=0, exclude=False, hard_failures=[], review_flags=[],
                  timing=None, kinematics=None, tracking=None,
                  bad_transition_indices=[], bad_transition_peaks=[], transition_coverage=None)
    hard = report["hard_failures"]
    flags = report["review_flags"]
    arrays = {}
    try:
        with h5py.File(path, "r") as h:
            if "complete" in h.attrs and not h.attrs["complete"]:
                hard.append("incomplete_recording")
            for key, fallback in (("task", report["task"]), ("episode_index", report["episode"])):
                if key in h.attrs and str(h.attrs[key]) != str(fallback):
                    hard.append("episode_identity_mismatch")
            for name in ("physics_time", "endpose/left_endpose", "endpose/right_endpose",
                         "endpose/left_gripper", "endpose/right_gripper"):
                if name not in h:
                    hard.append(f"missing_{name.replace('/', '_')}")
                else:
                    arrays[name] = np.asarray(h[name], dtype=np.float64)
            times = arrays.get("physics_time")
            n = len(times) if times is not None and times.ndim == 1 else 0
            report["frames"] = n
            if n < 2:
                hard.append("invalid_time_shape_or_length")
            elif not np.isfinite(times).all():
                hard.append("nonfinite_time")
            else:
                dt = np.diff(times)
                report["timing"] = dict(dt_min_s=float(dt.min()), dt_max_s=float(dt.max()),
                    dt_median_s=float(np.median(dt)), duration_s=float(times[-1]-times[0]),
                    expected_dt_s=expected_dt)
                if np.any(dt <= 0):
                    hard.append("nonincreasing_time")
                if not np.allclose(dt, np.median(dt), rtol=0, atol=time_tolerance):
                    hard.append("nonuniform_time")
                if expected_dt is not None and not np.allclose(dt, expected_dt, rtol=0, atol=time_tolerance):
                    hard.append("unexpected_interval")
            if "physics_tick" in h:
                ticks = np.asarray(h["physics_tick"])
                if ticks.shape != (n,) or ticks.dtype.kind not in "iu":
                    hard.append("invalid_physics_tick")
                elif n >= 2 and (ticks[0] < 0 or np.any(np.diff(ticks) <= 0)):
                    hard.append("nonincreasing_physics_tick")
                elif times is not None and "physics_dt_s" in h.attrs:
                    physics_dt = float(h.attrs["physics_dt_s"])
                    if (not np.isfinite(physics_dt) or physics_dt <= 0
                            or not np.allclose(times, ticks*physics_dt, rtol=0, atol=time_tolerance)):
                        hard.append("physics_time_tick_mismatch")
                if ticks.shape == (n,) and n >= 2 and "interval_ticks" in h.attrs:
                    if np.any(np.diff(ticks) != int(h.attrs["interval_ticks"])):
                        hard.append("unexpected_tick_interval")
            else:
                flags.append("physics_tick_unavailable")
            for arm in ("left", "right"):
                pose = arrays.get(f"endpose/{arm}_endpose")
                grip = arrays.get(f"endpose/{arm}_gripper")
                if pose is not None:
                    if pose.shape != (n, 7):
                        hard.append("endpose_shape_mismatch")
                    elif not np.isfinite(pose).all():
                        hard.append("nonfinite_endpose")
                    else:
                        norms = np.linalg.norm(pose[:, 3:], axis=-1)
                        if not np.isfinite(norms).all() or np.any(norms <= 1e-12):
                            hard.append("zero_quaternion")
                        elif not np.allclose(norms, 1, rtol=0, atol=1e-4):
                            flags.append("nonunit_quaternion")
                if grip is not None:
                    if grip.shape not in ((n,), (n, 1)):
                        hard.append("gripper_shape_mismatch")
                    elif not np.isfinite(grip).all():
                        hard.append("nonfinite_gripper")
            for camera in camera_keys:
                key = f"observation/{camera}/rgb"
                if key not in h:
                    hard.append("missing_camera")
                elif not h[key].shape or h[key].shape[0] != n:
                    hard.append("camera_length_mismatch")
            for name in ("joint_action", "joint_state"):
                key = f"{name}/vector"
                if key in h:
                    arrays[name] = np.asarray(h[key], dtype=np.float64)
                    if arrays[name].shape != (n, 14):
                        hard.append(f"{name}_shape_mismatch")
                    elif not np.isfinite(arrays[name]).all():
                        hard.append(f"nonfinite_{name}")
    except (OSError, ValueError, TypeError, KeyError) as error:
        hard.append("unreadable_recording")
        report["read_error"] = str(error)
    hard[:] = sorted(set(hard))
    if not hard and rgb_path is not None:
        report["rgb_alignment"] = _rgb_control_alignment(path, rgb_path, time_tolerance=time_tolerance)
        hard.extend(report["rgb_alignment"]["failures"])
    report["exclude"] = bool(hard)
    if hard:
        return report

    poses = np.stack([arrays[f"endpose/{arm}_endpose"] for arm in ("left", "right")], axis=1)
    series = trajectory_derivatives(poses, times)
    if not all(np.isfinite(value).all() for value in series.values()):
        hard.append("nonfinite_derivatives")
        report["exclude"] = True
        return report
    metrics = {}
    events = {}
    for derivative, unit_linear, unit_angular in (("velocity", "m_s", "rad_s"),
              ("acceleration", "m_s2", "rad_s2"), ("jerk", "m_s3", "rad_s3")):
        value = series[derivative]
        display = "speed" if derivative == "velocity" else derivative
        for component, indices, units in (("linear", slice(0, 3), unit_linear),
                                           ("angular", slice(3, 6), unit_angular)):
            key = f"{component}_{display}_{units}"
            norm = np.linalg.norm(value[..., indices], axis=-1)
            metrics[key] = _summary(norm)
            if norm.size:
                frame, arm = np.unravel_index(norm.argmax(), norm.shape)
                events[key] = dict(frame=int(frame), arm=("left", "right")[arm],
                    time_s=float(series[f"{derivative}_time"][frame]), value=float(norm[frame, arm]))
            limit = getattr(thresholds, key)
            if limit is not None and norm.size and np.any(norm > limit):
                flags.append(f"high_{component}_{display}")
    angular_step = np.linalg.norm(series["velocity"][..., 3:], axis=-1) * np.diff(times)[:, None]
    metrics["rotation_step_deg"] = _summary(np.rad2deg(angular_step))
    report["kinematics"], report["peak_events"] = metrics, events
    linear_speed = np.linalg.norm(series["velocity"][..., :3], axis=-1)
    angular_speed = np.linalg.norm(series["velocity"][..., 3:], axis=-1)
    bad_linear = (linear_speed > thresholds.linear_speed_m_s).any(axis=1)
    bad_angular = (angular_speed > thresholds.angular_speed_rad_s).any(axis=1)
    bad_indices = np.flatnonzero(bad_linear | bad_angular)
    report["bad_transition_indices"] = bad_indices.tolist()
    report["transition_coverage"] = dict(total=len(times)-1, bad=len(bad_indices),
        retained=len(times)-1-len(bad_indices), bad_fraction=float(len(bad_indices)/(len(times)-1)))
    report["bad_transition_peaks"] = [dict(
        transition_index=int(index), start_time_s=float(times[index]),
        dt_s=float(times[index+1]-times[index]),
        linear_speed_m_s=float(linear_speed[index].max()),
        angular_speed_rad_s=float(angular_speed[index].max()),
        reasons=(["high_linear_speed"] if bad_linear[index] else []) +
                (["high_angular_speed"] if bad_angular[index] else [])) for index in bad_indices]
    if all(name in arrays for name in ("joint_action", "joint_state")):
        report["tracking"] = _joint_tracking(arrays["joint_action"], arrays["joint_state"], times)
        for key in ("joint_position_error_rad", "joint_velocity_mismatch_rad_s"):
            limit = getattr(thresholds, key)
            if limit is not None and report["tracking"][key]["max"] > limit:
                flags.append(f"high_{key}")
    else:
        flags.append("joint_tracking_unavailable")
    report["review_flags"] = sorted(set(flags))
    if include_series:
        report["series"] = {key: value.tolist() for key, value in series.items()}
        report["series"]["physics_time"] = times.tolist()
    return report


def _exclusion_entries(value):
    if not isinstance(value, dict) or not isinstance(value.get("episodes"), list):
        raise ValueError("Exclusions must contain an episodes list")
    entries = {}
    for entry in value["episodes"]:
        if (not isinstance(entry, dict) or not isinstance(entry.get("task"), str)
                or not entry["task"] or not isinstance(entry.get("subset"), str)
                or not entry["subset"] or type(entry.get("episode")) is not int
                or entry["episode"] < 0):
            raise ValueError("Exclusion needs task, subset, and nonnegative integer episode")
        reasons = entry.get("reasons")
        if not isinstance(reasons, list) or not reasons or not all(isinstance(r, str) and r.strip() for r in reasons):
            raise ValueError("Each exclusion requires nonempty reasons")
        key = entry["task"], entry["subset"], entry["episode"]
        if key in entries:
            raise ValueError(f"Duplicate exclusion: {key}")
        entries[key] = dict(task=key[0], subset=key[1], episode=key[2], reasons=list(reasons))
    return entries


def load_episode_exclusions(path):
    """Load exact (task,subset,episode) identities; never match on episode alone."""
    value = json.loads(Path(path).read_text())
    if value.get("schema") != EXCLUSION_SCHEMA:
        raise ValueError(f"Expected exclusion schema {EXCLUSION_SCHEMA}")
    return set(_exclusion_entries(value))


def load_bad_transition_map(path):
    """Read native transition indices for sequence rejection, keyed by episode.

    Index i denotes the physical transition from recorded frame i to i+1.
    Callers also need to honor per-episode ``exclude`` for corrupt recordings;
    an empty bad-index set does not certify a corrupt episode as usable.
    """
    value = json.loads(Path(path).read_text())
    if value.get("schema") != "jam.robotwin.action_quality.v1" or not isinstance(value.get("episodes"), list):
        raise ValueError("Expected jam.robotwin.action_quality.v1 episodes")
    result = {}
    for entry in value["episodes"]:
        key = entry["task"], entry["subset"], entry["episode"]
        indices = entry["bad_transition_indices"]
        if (key in result or type(key[2]) is not int or key[2] < 0
                or not isinstance(indices, list)
                or any(type(i) is not int or i < 0 or i >= entry["frames"]-1 for i in indices)
                or len(set(indices)) != len(indices)):
            raise ValueError(f"Invalid or duplicate bad-transition entry: {key}")
        result[key] = frozenset(indices)
    return result


def build_exclusion_manifest(reports, *, data_root):
    """Exclude complete episodes only when hard validation failed."""
    audited = {}
    entries = {}
    for report in reports:
        key = report["task"], report["subset"], report["episode"]
        if key in audited:
            raise ValueError(f"Duplicate audited episode: {key}")
        audited[key] = report
        if report["exclude"]:
            entries[key] = dict(task=key[0], subset=key[1], episode=key[2],
                                reasons=report["hard_failures"], source="hard_validation")
    return dict(schema=EXCLUSION_SCHEMA, data_root=str(Path(data_root).resolve()),
                created_at=datetime.now(timezone.utc).isoformat(),
                policy="Only hard validation failures exclude complete episodes. Speed cutoffs filter affected sequences.",
                episodes=[entries[key] for key in sorted(entries)])
