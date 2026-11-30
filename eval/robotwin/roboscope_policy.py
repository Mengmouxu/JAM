"""RoboScope policy service and native MotionGen client for JAM world poses.

An RPC delivers the next observation interval, not a new model plan. Each
episode owns its visual history and its pending chunk; only weights are shared.
"""
from __future__ import annotations

from copy import copy

from eval.processes import interrupt_signals
import math
import time
import uuid

import numpy as np
from roboscope_kit import (
    ActionChunk, ActionSpec, BenchmarkSpec, EpisodeContext, FeatureKind,
    FeatureSpec, Observation, Policy, PolicyCapabilities,
)

REPRESENTATION = "jam.world-ee-wxyz-gripper-16-v1"
CAMERAS = ("head_camera", "left_camera", "right_camera")
COMMAND_FEATURE = "execution.command_reference16"

FEATURES = ("images.head", "images.left_wrist", "images.right_wrist")


def validate_reference(value):
    from eval.robotwin.policy.JAM.deploy_policy import _world_quaternion_waypoints
    reference = np.asarray(value, dtype=np.float32)
    if reference.shape != (16,) or not np.isfinite(reference).all():
        raise ValueError("command reference must be finite ABS16")
    arms = reference.reshape(2, 8)
    if (not np.allclose(np.linalg.norm(arms[:, 3:7], axis=-1), 1., atol=1e-5)
            or np.any((arms[:, 7] < 0) | (arms[:, 7] > 1))):
        raise ValueError("command reference must contain unit wxyz and normalized grippers")
    return _world_quaternion_waypoints(reference[None])[0]


def benchmark_spec(*, suite='demo_clean'):
    if suite not in ('demo_clean', 'demo_randomized'):
        raise ValueError(f'Unsupported RoboTwin suite: {suite}')
    # The upstream compact-EE adapter is 14D; JAM uses explicit wxyz (16D).
    return BenchmarkSpec(
        name="robotwin", suite=suite, protocol_version="jam-motiongen-command-reference-v2",
        features=tuple(FeatureSpec(key, FeatureKind.IMAGE, dtype="uint8") for key in FEATURES)
        + (
            FeatureSpec("language.instruction", FeatureKind.LANGUAGE, dtype="string"),
            FeatureSpec(COMMAND_FEATURE, FeatureKind.STATE, dtype="float32", shape=(16,)),
        ),
        action=ActionSpec("action.robot", "World XYZ,wxyz,gripper for each arm", 16),
        supported_action_representations=(REPRESENTATION,),
        default_action_representation=REPRESENTATION,
    )


def capture_stride(settings, replan_steps):
    """Skip only image phases that no future replan can ever consume."""
    ratio = settings.control_fps / settings.native_fps
    image_stride = round(ratio)
    if image_stride < 1 or not np.isclose(ratio, image_stride):
        raise ValueError("Control targets must form an integer RGB progress grid")
    if replan_steps < 1 or replan_steps % image_stride:
        raise ValueError("Replanning must end on the RGB progress grid")
    return image_stride * math.gcd(replan_steps // image_stride, settings.observation_stride)


class JAMPolicyService(Policy):
    def __init__(self):
        self.sessions = {}
        self.pending = {}

    def load(self, context):
        # SessionContext owns a BenchmarkSpec; there is no context.suite.
        suite = context.benchmark.suite
        benchmark_spec(suite=suite)
        import torch
        from eval.robotwin.policy.JAM.deploy_policy import get_model

        torch.set_num_threads(4)
        self.template = get_model({**context.metadata["policy_args"],
            "jam_ckpt": context.checkpoint_path, "device": "cuda:0"})
        self.capture_stride = capture_stride(self.template.settings, self.template.replan_steps)
        if self.capture_stride != 6:
            raise ValueError("command_delta requires RGB every 6 targets")
        return PolicyCapabilities(
            supported_benchmarks=("robotwin",), supported_suites={"robotwin": (suite,)},
            required_features=(*FEATURES, "language.instruction", COMMAND_FEATURE),
            supported_action_chunk_sizes=(self.capture_stride,),
            action_representations={"robotwin": REPRESENTATION},
            observation_strides={"robotwin": self.capture_stride},
        )

    def reset(self, context):
        if context.episode_id in self.sessions:
            raise ValueError(f"Duplicate active episode: {context.episode_id}")
        state = copy(self.template)
        state.reset()
        state._command_reference = validate_reference(context.metadata.get("command_reference16"))
        state.set_instruction(context.metadata["instruction"])
        self.sessions[context.episode_id] = state
        self.pending[context.episode_id] = (0, None)

    def act(self, observation):
        state = self.sessions[observation.episode_id]
        expected, pending = self.pending[observation.episode_id]
        if observation.step != expected:
            raise ValueError(f"Episode progress {observation.step} != expected {expected}")
        feedback = observation.features.get(COMMAND_FEATURE)
        if feedback is None:
            raise ValueError("Missing command reference for acknowledged progress")
        reference = validate_reference(feedback)
        if observation.step == 0 and not np.allclose(reference, state._command_reference):
            raise ValueError("Initial command reference differs from reset metadata")
        state._command_reference = reference
        state._control_steps = observation.step
        raw = {"observation": {camera: {"rgb": observation.features[feature]}
                              for camera, feature in zip(CAMERAS, FEATURES)}}
        # Preserve original RGB indices: 0,2,4,..., not a new 0,1,2,... clock.
        image_step = observation.step // state.observation_control_stride
        state.update_observation(raw, image_step=image_step)
        if observation.step % state.replan_steps == 0:
            pending = state.get_action_chunk()
        offset = observation.step % state.replan_steps
        result = np.ascontiguousarray(pending[offset:offset+self.capture_stride], dtype=np.float32)
        if result.shape != (self.capture_stride, 16):
            raise ValueError("Incomplete cached action interval")
        self.pending[observation.episode_id] = (observation.step+self.capture_stride, pending)
        return ActionChunk(result)

    def end_episode(self, episode_id):
        self.sessions.pop(episode_id, None)
        self.pending.pop(episode_id, None)


class RemotePolicy:
    """Feed real RGB to a Kit replica and execute its cached native EE targets."""
    action_space = "ee_pose"
    observation_clock = "target_progress"

    def __init__(self, client, settings, *, plan_horizon, replan_steps):
        self.client, self.settings = client, settings
        self.plan_horizon, self.replan_steps = plan_horizon, replan_steps
        self.observation_control_stride = round(settings.control_fps/settings.native_fps)
        self.observation_capture_stride = capture_stride(settings, replan_steps)
        if plan_horizon != 24 or replan_steps != 24 or self.observation_capture_stride != 6:
            raise ValueError("command_delta requires H=24, execute=24, RGB stride=6")
        self.video_fps = settings.control_fps/self.observation_capture_stride
        self.reset()

    def reset(self):
        if getattr(self, "instruction", None) is not None and not self.ended:
            self.client.end_episode(self.episode_id)
        self.episode_id = uuid.uuid4().hex
        self._control_steps = 0
        self.instruction = self.latest = self.visualizer = self.chunk_diagnostics = None
        self.ended = False
        self.rpc_requests, self.rpc_seconds, self.model_replans = 0, 0., 0
        self.chunk_monitor_errors = 0
        self._command_reference = None

    def initialize_command_reference(self, task_env):
        if self._command_reference is None:
            from eval.robotwin.policy.JAM.deploy_policy import initial_command_reference
            self._command_reference = initial_command_reference(task_env)

    def set_instruction(self, instruction):
        metadata = {"instruction": instruction,
                    "command_reference16": validate_reference(self._command_reference).tolist()}
        self.client.reset(EpisodeContext(self.episode_id, "robotwin", metadata))
        self.instruction = instruction

    def update_observation(self, observation):
        self.latest = observation

    def execution_stats(self):
        result = {"chunk_monitor_errors": self.chunk_monitor_errors,
                  "inference_rpc_requests": self.rpc_requests,
                  "inference_rpc_seconds": self.rpc_seconds,
                  "model_replans": self.model_replans}
        if self.instruction is not None and not self.ended:
            self.ended = True
            try:
                self.client.end_episode(self.episode_id)
            except Exception as error:
                result["policy_session_error"] = repr(error)
                print(f"[policy-session] cleanup failed: {error}", flush=True)
        return result

    def execute_chunk(self, task_env, *, on_step=None):
        from eval.robotwin.runtime import execute_planned_ee_waypoint_chunk
        from eval.robotwin.policy.JAM.deploy_policy import _world_quaternion_waypoints

        diagnostics = self.chunk_diagnostics
        measured = lambda: np.stack([task_env.get_arm_pose(arm) for arm in ("left", "right")])
        start = measured() if diagnostics is not None else None
        samples, targets = [], []
        executed = 0
        stride = self.observation_capture_stride

        def observed(observation):
            self._control_steps += 1
            if diagnostics is not None:
                samples.append(measured())
            if self._control_steps % stride == 0:
                self.update_observation(observation)
                if on_step is not None:
                    on_step(observation)

        for _ in range(self.replan_steps // stride):
            source = self.latest.get("observation", self.latest)
            features = {feature: np.ascontiguousarray(source[camera]["rgb"][..., :3])
                        for camera, feature in zip(CAMERAS, FEATURES)}
            features["language.instruction"] = self.instruction
            features[COMMAND_FEATURE] = np.ascontiguousarray(
                validate_reference(self._command_reference), dtype=np.float32)
            started = time.perf_counter()
            action = self.client.act(Observation(self.episode_id, self._control_steps, features)).actions
            self.rpc_seconds += time.perf_counter()-started
            self.rpc_requests += 1
            self.model_replans += int(self._control_steps % self.replan_steps == 0)
            waypoints = _world_quaternion_waypoints(action)
            targets.append(waypoints)
            def accepted(goal, statuses):
                from eval.robotwin.policy.JAM.deploy_policy import accepted_command_reference
                self._command_reference = accepted_command_reference(self._command_reference, goal, statuses)
            count = execute_planned_ee_waypoint_chunk(task_env, waypoints, on_step=observed,
                on_target=accepted,
                observation_due=lambda: (self._control_steps+1) % stride == 0)
            executed += count
            if count < stride or task_env.eval_success or task_env.take_action_cnt >= task_env.step_lim:
                break
        if diagnostics is not None:
            try:
                diagnostics.record_chunk(np.concatenate(targets), measured_start=start,
                    measured_end=measured(), executed_steps=executed, held_steps=0,
                    measured_samples=samples, elapsed_seconds=None, latent_similarity=None)
            except Exception as error:
                self.chunk_monitor_errors += 1
                print(f"[chunk-monitor] logging failed: {error}", flush=True)
        return executed


if __name__ == "__main__":
    from roboscope_kit import run
    with interrupt_signals():
        run(JAMPolicyService())
