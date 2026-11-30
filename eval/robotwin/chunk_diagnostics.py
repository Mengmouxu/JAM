"""Read-only EE chunk diagnostics, with no controller or model dependencies.

Create one recorder per episode. At each replan capture measured EE poses before
execution, at completed/held control callbacks if desired, and after execution.
Pass the unchanged proposed [H,16] xyz(m)/wxyz/gripper waypoints and the number
of completed targets. Actual simulation elapsed time is optional; the nominal
control duration is never substituted for it. Pose samples are [2,7] or [16].

Only bounded aggregate rows are written. Flags describe kinematic patterns, not
task progress, failure causes, contact, or encoder quality. Sampled path length
is a lower bound on physical path length; endpoint-only data can hide twitching.
"""
from collections import deque
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


_THRESHOLDS = dict(low_ee_progress_mm=2., low_ee_progress_deg=2.,
    repeated_prediction_mm=1., repeated_prediction_deg=1., repeated_gripper=.01,
    direction_min_mm=.5, direction_min_deg=.5, reversal_cosine=-.5,
    active_path_mm=10., active_path_deg=5., tracking_error_mm=5., tracking_error_deg=3.,
    boundary_jump_mm=10., boundary_jump_deg=10., boundary_ratio=3.)


def _poses(value, name):
    value = np.asarray(value, dtype=np.float64)
    if value.shape == (16,):
        value = value.reshape(2, 8)
    if value.shape == (2, 7):
        value = np.column_stack([value, [0., 0.]])
    if value.shape != (2, 8) or not np.isfinite(value).all():
        raise ValueError(f"{name} must be finite [2,7], [2,8] or [16]")
    if np.any(np.linalg.norm(value[:, 3:7], axis=-1) < 1e-12):
        raise ValueError(f"{name} contains a zero quaternion")
    return value.copy()


def _delta(start, end):
    """World-frame translation in mm and shortest rotation vector in degrees."""
    start, end = np.asarray(start), np.asarray(end)
    displacement = (end[..., :3] - start[..., :3]) * 1000.
    if not start.size:
        return displacement, np.empty_like(displacement)
    a = Rotation.from_quat(start[..., [4, 5, 6, 3]].reshape(-1, 4))
    b = Rotation.from_quat(end[..., [4, 5, 6, 3]].reshape(-1, 4))
    rotation = (b * a.inv()).as_rotvec(degrees=True).reshape(displacement.shape)
    return displacement, rotation


def _norm(vector):
    return np.linalg.norm(vector, axis=-1)


def _reversals(vectors, minimum):
    vectors = np.asarray(vectors).reshape(-1, 3)
    lengths = _norm(vectors)
    nonzero = vectors[lengths >= minimum] / lengths[lengths >= minimum, None]
    return int(np.count_nonzero(np.sum(nonzero[1:] * nonzero[:-1], axis=-1)
                                <= _THRESHOLDS["reversal_cosine"]))


def _ratio(numerator, denominator):
    return float(numerator / denominator) if denominator > 1e-12 else None


class ChunkExecutionDiagnostics:
    """One JSONL row per chunk; bounded history; never changes input actions.

    ``previous_accepted_goal`` overrides the stored goal at chunk start.
    ``last_accepted_goal`` optionally describes the final issued goal when an
    early terminal interrupts a control interval. Otherwise the completed
    prefix determines the final goal; a hold preserves the previous goal.
    Commanded path metrics always refer only to completed prefix waypoints.
    Similarities are optional caller-computed scalar values, logged unchanged.
    No image processing, network requests, torch transfers, or control decisions
    happen here. I/O errors remain visible to the caller.
    """

    def __init__(self, path=None, *, reference_fps, window_chunks=6):
        if not np.isfinite(reference_fps) or reference_fps <= 0:
            raise ValueError("reference_fps must be finite and positive")
        if int(window_chunks) != window_chunks or window_chunks < 3:
            raise ValueError("window_chunks must be an integer >= 3")
        self.reference_fps = float(reference_fps)
        self.window_chunks = int(window_chunks)
        self.path = None if path is None else Path(path)
        self._trace = None
        if self.path is not None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._trace = self.path.open("w", encoding="utf-8")
        self._history = deque(maxlen=self.window_chunks)
        self._previous_prediction = None
        self._previous_horizon = None
        self._accepted_goal = None
        self._chunk_index = 0

    def record_chunk(self, waypoints, *, measured_start, measured_end, executed_steps,
                     held_steps=0, elapsed_seconds=None, measured_samples=None,
                     previous_accepted_goal=None, last_accepted_goal=None,
                     observation_similarity=None, latent_similarity=None):
        """Record one replan and return its JSON-compatible diagnostic row."""
        proposed = np.asarray(waypoints, dtype=np.float64)
        if (proposed.ndim != 2 or proposed.shape[1:] != (16,)
                or not len(proposed) or not np.isfinite(proposed).all()):
            raise ValueError("waypoints must have finite nonempty shape [H,16]")
        proposed = proposed.reshape(-1, 2, 8)
        if np.any(np.linalg.norm(proposed[..., 3:7], axis=-1) < 1e-12):
            raise ValueError("waypoints contain a zero quaternion")
        for name, count in (("executed_steps", executed_steps), ("held_steps", held_steps)):
            if int(count) != count or count < 0:
                raise ValueError(f"{name} must be a nonnegative integer")
        executed_steps, held_steps = int(executed_steps), int(held_steps)
        if executed_steps > len(proposed):
            raise ValueError("executed_steps exceeds proposed horizon")
        if elapsed_seconds is not None:
            elapsed_seconds = float(elapsed_seconds)
            if not np.isfinite(elapsed_seconds) or elapsed_seconds < 0:
                raise ValueError("elapsed_seconds must be finite and nonnegative")
        similarities = dict(observation=observation_similarity, latent=latent_similarity)
        for name, value in similarities.items():
            if value is not None:
                value = float(value)
                if not np.isfinite(value):
                    raise ValueError(f"{name}_similarity must be finite or None")
                similarities[name] = value
        start, end = _poses(measured_start, "measured_start"), _poses(measured_end, "measured_end")
        samples = [] if measured_samples is None else [
            _poses(pose, "measured_sample") for pose in measured_samples]
        measured = np.stack([start, *samples, end])
        previous = (self._accepted_goal if previous_accepted_goal is None
                    else _poses(previous_accepted_goal, "previous_accepted_goal"))
        terminal = proposed[executed_steps - 1] if executed_steps else previous
        terminal_source = ("completed_prefix" if executed_steps else
                           "previous_accepted_goal" if previous is not None else "unavailable")
        if last_accepted_goal is not None:
            terminal = _poses(last_accepted_goal, "last_accepted_goal")
            terminal_source = "explicit_last_accepted_goal"
        # Fixed-size comparison fingerprint prevents horizon-sized history/logs.
        comparison = proposed[np.linspace(0, len(proposed) - 1,
                                          min(32, len(proposed))).astype(int)].copy()
        comparable = self._previous_horizon == len(proposed)
        origin = start if previous is None else previous
        commanded = np.concatenate([origin[None], proposed[:executed_steps]], axis=0)
        dp, dr = _delta(proposed[:-1], proposed[1:])
        cp, cr = _delta(commanded[:-1], commanded[1:])
        mp, mr = _delta(measured[:-1], measured[1:])
        measured_net, measured_rotation = _delta(start, end)
        command_net, command_rotation = _delta(origin, commanded[-1])
        boundary = None if previous is None else _delta(previous, proposed[0])
        first_distance = _delta(start, proposed[0])
        tracking = None if terminal is None else _delta(end, terminal)
        prediction_delta = (_delta(self._previous_prediction, comparison) if comparable else None)
        goal_delta = (_delta(previous, terminal)
                      if previous is not None and terminal is not None else None)
        entry = dict(start=start, end=end, held=held_steps, arms={})
        row = dict(schema_version=1, chunk_index=self._chunk_index,
            interpretation="heuristic_signals_not_causal_diagnosis",
            counts=dict(proposed=len(proposed), executed=executed_steps, held=held_steps,
                        measured_samples=len(samples)),
            partial_execution=executed_steps < len(proposed),
            elapsed_seconds=elapsed_seconds,
            nominal_control_seconds=(executed_steps + held_steps) / self.reference_fps,
            measured_path_source="control_samples_with_endpoints" if samples else "endpoints_only",
            terminal_goal_source=terminal_source,
            prediction_comparison_points=len(comparison), similarity=similarities,
            thresholds=dict(_THRESHOLDS), arms={})
        for index, arm in enumerate(("left", "right")):
            internal_mm, internal_deg = _norm(dp[:, index]), _norm(dr[:, index])
            boundary_mm = None if boundary is None else float(_norm(boundary[0][index]))
            boundary_deg = None if boundary is None else float(_norm(boundary[1][index]))
            mean_mm = float(internal_mm.mean()) if internal_mm.size else 0.
            mean_deg = float(internal_deg.mean()) if internal_deg.size else 0.
            prediction = dict(previous_mean_mm=None, previous_max_mm=None,
                              previous_mean_deg=None, previous_max_deg=None,
                              previous_max_gripper=None, repeated_prediction=None)
            if comparable:
                pm, pr = _norm(prediction_delta[0][:, index]), _norm(prediction_delta[1][:, index])
                pg = float(np.abs(comparison[:, index, 7] - self._previous_prediction[:, index, 7]).max())
                prediction.update(previous_mean_mm=float(pm.mean()), previous_max_mm=float(pm.max()),
                    previous_mean_deg=float(pr.mean()), previous_max_deg=float(pr.max()),
                    previous_max_gripper=pg,
                    repeated_prediction=bool(pm.max() <= _THRESHOLDS["repeated_prediction_mm"]
                        and pr.max() <= _THRESHOLDS["repeated_prediction_deg"]
                        and pg <= _THRESHOLDS["repeated_gripper"]))
            command_path, command_rotation_path = float(_norm(cp[:, index]).sum()), float(_norm(cr[:, index]).sum())
            actual_path, actual_rotation_path = float(_norm(mp[:, index]).sum()), float(_norm(mr[:, index]).sum())
            actual_net = float(_norm(measured_net[index]))
            repeated_goal = (None if goal_delta is None else bool(
                _norm(goal_delta[0][index]) <= _THRESHOLDS["repeated_prediction_mm"]
                and _norm(goal_delta[1][index]) <= _THRESHOLDS["repeated_prediction_deg"]
                and abs(previous[index, 7] - terminal[index, 7]) <= _THRESHOLDS["repeated_gripper"]))
            arm_row = dict(proposed=dict(boundary_mm=boundary_mm, boundary_deg=boundary_deg,
                first_from_measured_start_mm=float(_norm(first_distance[0][index])),
                first_from_measured_start_deg=float(_norm(first_distance[1][index])),
                internal_mean_mm=mean_mm, internal_max_mm=float(internal_mm.max(initial=0.)),
                internal_mean_deg=mean_deg, internal_max_deg=float(internal_deg.max(initial=0.)),
                boundary_to_internal_mm_ratio=None if boundary is None else _ratio(boundary_mm, mean_mm),
                boundary_to_internal_deg_ratio=None if boundary is None else _ratio(boundary_deg, mean_deg),
                **prediction),
                commanded=dict(origin="measured_start_fallback" if previous is None else "previous_accepted_goal",
                    path_mm=command_path, rotation_path_deg=command_rotation_path,
                    displacement_mm=float(_norm(command_net[index])),
                    displacement_vector_mm=command_net[index].tolist(),
                    rotation_vector_deg=command_rotation[index].tolist(),
                    translation_reversals=_reversals(cp[:, index], _THRESHOLDS["direction_min_mm"]),
                    rotation_reversals=_reversals(cr[:, index], _THRESHOLDS["direction_min_deg"]),
                    repeated_goal=repeated_goal),
                measured=dict(displacement_mm=actual_net, rotation_deg=float(_norm(measured_rotation[index])),
                    displacement_vector_mm=measured_net[index].tolist(),
                    rotation_vector_deg=measured_rotation[index].tolist(),
                    path_mm=actual_path, rotation_path_deg=actual_rotation_path,
                    translation_reversals=_reversals(mp[:, index], _THRESHOLDS["direction_min_mm"]),
                    rotation_reversals=_reversals(mr[:, index], _THRESHOLDS["direction_min_deg"]),
                    mean_speed_mm_s=_ratio(actual_path, elapsed_seconds or 0.),
                    mean_angular_speed_deg_s=_ratio(actual_rotation_path, elapsed_seconds or 0.),
                    displacement_to_command_path_ratio=_ratio(actual_net, command_path)),
                tracking_error=None if tracking is None else dict(
                    position_mm=float(_norm(tracking[0][index])), rotation_deg=float(_norm(tracking[1][index]))))
            row["arms"][arm] = arm_row
            entry["arms"][arm] = dict(row=arm_row, command_net=command_net[index],
                command_rotation=command_rotation[index], measured_net=measured_net[index],
                measured_rotation=measured_rotation[index])
        window = [*self._history, entry][-self.window_chunks:]
        for index, arm in enumerate(("left", "right")):
            row["arms"][arm]["rolling"], row["arms"][arm]["heuristic_flags"] = self._rolling(window, index, arm)
        # Serialize before mutating history so invalid values cannot poison it.
        encoded = json.dumps(row, allow_nan=False, separators=(",", ":"))
        if self._trace is not None:
            self._trace.write(encoded + "\n")
            self._trace.flush()
        self._history.append(entry)
        self._accepted_goal = None if terminal is None else terminal.copy()
        self._previous_prediction, self._previous_horizon = comparison, len(proposed)
        self._chunk_index += 1
        return row

    def _rolling(self, window, index, arm):
        arms = [entry["arms"][arm] for entry in window]
        rows = [entry["row"] for entry in arms]
        net, rotation = _delta(window[0]["start"][index], window[-1]["end"][index])
        result = dict(chunks=len(window), ready=len(window) == self.window_chunks,
            measured_displacement_mm=float(_norm(net)), measured_rotation_deg=float(_norm(rotation)),
            held_steps=sum(entry["held"] for entry in window),
            repeated_predictions=sum(row["proposed"]["repeated_prediction"] is True for row in rows),
            repeated_goals=sum(row["commanded"]["repeated_goal"] is True for row in rows))
        for kind in ("commanded", "measured"):
            result[kind + "_path_mm"] = sum(row[kind]["path_mm"] for row in rows)
            result[kind + "_rotation_path_deg"] = sum(row[kind]["rotation_path_deg"] for row in rows)
        for component in ("translation", "rotation"):
            result["command_within_chunk_" + component + "_reversals"] = sum(
                row["commanded"][component + "_reversals"] for row in rows)
        for label, field, minimum in (("command_translation", "command_net", "direction_min_mm"),
                ("command_rotation", "command_rotation", "direction_min_deg"),
                ("measured_translation", "measured_net", "direction_min_mm"),
                ("measured_rotation", "measured_rotation", "direction_min_deg")):
            result[label + "_reversals"] = _reversals([entry[field] for entry in arms], _THRESHOLDS[minimum])
        flags = []
        p = rows[-1]["proposed"]
        if any(p[f"boundary_{unit}"] is not None
               and p[f"boundary_{unit}"] >= _THRESHOLDS[f"boundary_jump_{unit}"]
               and p[f"boundary_{unit}"] >= _THRESHOLDS["boundary_ratio"] * p[f"internal_mean_{unit}"]
               for unit in ("mm", "deg")):
            flags.append("large_target_boundary_relative_to_internal_steps")
        low_motion = (result["measured_displacement_mm"] <= _THRESHOLDS["low_ee_progress_mm"]
                      and result["measured_rotation_deg"] <= _THRESHOLDS["low_ee_progress_deg"])
        if result["ready"] and low_motion:
            if max(result[key] for key in ("command_translation_reversals", "command_rotation_reversals",
                    "command_within_chunk_translation_reversals", "command_within_chunk_rotation_reversals")) >= 2:
                flags.append("command_reversal_low_ee_progress")
            twitch = any(result["measured_" + path] >= _THRESHOLDS[threshold]
                and (result["measured_" + reversal] >= 2
                     or sum(row["measured"][reversal] for row in rows) >= 2)
                for path, reversal, threshold in (("path_mm", "translation_reversals", "active_path_mm"),
                    ("rotation_path_deg", "rotation_reversals", "active_path_deg")))
            if twitch:
                flags.append("measured_oscillation_low_ee_progress")
            error = rows[-1]["tracking_error"]
            if result["repeated_predictions"] >= 2 and error is not None and (
                    error["position_mm"] >= _THRESHOLDS["tracking_error_mm"]
                    or error["rotation_deg"] >= _THRESHOLDS["tracking_error_deg"]):
                flags.append("repeated_prediction_low_ee_progress")
            if result["held_steps"] >= 3:
                flags.append("repeated_hold_low_ee_progress")
        return result, flags

    def close(self):
        if self._trace is not None:
            self._trace.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
