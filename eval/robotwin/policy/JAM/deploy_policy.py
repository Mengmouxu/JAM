"""Vision-only world EE pose policy using native MotionGen and progress feedback."""
from __future__ import annotations

from contextlib import nullcontext

import numpy as np
import torch

from jam.data.preprocessing import preprocess_images
from jam.inference import InferenceSettings, load_policy_model, predict_native_actions
from jam.data.robotwin import ROBOTWIN_CAMERA_KEYS
from eval.robotwin.runtime import execute_planned_ee_waypoint_chunk


def _as_bool(value):
    return value if isinstance(value, bool) else str(value).lower() in {"1", "true", "yes", "on"}


def _autocast(device, amp):
    from eval.provenance import resolve_amp
    amp = resolve_amp(amp, device)
    if amp == "off":
        return nullcontext()
    return torch.autocast("cuda", dtype=torch.bfloat16 if amp == "bf16" else torch.float16)


def _preprocess_observation(observation, img_size, device):
    source = observation.get("observation", observation)
    frames = []
    for key in ROBOTWIN_CAMERA_KEYS:
        if key not in source:
            raise KeyError(f"RoboTwin observation lacks {key!r}; available={sorted(source)}")
        value = source[key]
        rgb = value["rgb"] if isinstance(value, dict) else value
        frames.append(np.ascontiguousarray(np.asarray(rgb)[..., :3], dtype=np.uint8))
    images = preprocess_images(np.stack(frames), int(img_size), preserve_aspect_ratio=True)
    return images.unsqueeze(0).unsqueeze(0).to(device, non_blocking=True)


def _validate_robotwin_action_head(action_head):
    if (int(action_head.action_dim) != 16 or not getattr(action_head, 'quaternion_pose', False)
            or not getattr(action_head, 'joint_pose', False)):
        raise ValueError("RoboTwin evaluation requires current/future world XYZ + wxyz + gripper poses")
    if getattr(action_head, 'requires_action_history', False):
        raise ValueError("RoboTwin supports only the latest issued-command prefix")
    if int(action_head.action_chunk_size) <= 0:
        raise ValueError("RoboTwin evaluation requires a positive action_chunk_size")


def _world_quaternion_waypoints(chunk):
    """Keep world XYZ unchanged; normalize quaternion and bound native gripper."""
    value = np.asarray(chunk, dtype=np.float32)
    if value.ndim != 2 or value.shape[1] != 16 or not len(value) or not np.isfinite(value).all():
        raise ValueError("world pose chunk must be finite [H,16]")
    arms = value.reshape(-1, 2, 8).copy()
    norm = np.linalg.norm(arms[..., 3:7], axis=-1, keepdims=True)
    if (norm < 1e-8).any():
        raise ValueError("invalid quaternion")
    arms[..., 3:7] /= norm
    arms[..., 7] = np.clip(arms[..., 7], 0., 1.)
    return arms.reshape(-1, 16)


def initial_command_reference(task_env):
    """Read corrected world EE pose and normalized gripper once after reset."""
    arms = []
    for arm in ("left", "right"):
        pose = np.asarray(task_env.get_arm_pose(arm), dtype=np.float32)
        if pose.shape != (7,):
            raise ValueError("Initial world EE pose must be XYZ,wxyz (7D)")
        grip = getattr(task_env.robot, f"get_{arm}_gripper_val")()
        arms.append(np.r_[pose, float(grip)])
    return _world_quaternion_waypoints(np.concatenate(arms)[None])[0]


def accepted_command_reference(reference, goal, statuses):
    result = np.asarray(reference, dtype=np.float32).reshape(2, 8).copy()
    target = np.asarray(goal, dtype=np.float32).reshape(2, 8)
    for index, arm in enumerate(("left", "right")):
        if statuses[arm]:
            result[index, :7] = target[index, :7]
        result[index, 7] = target[index, 7]
    return result.reshape(16)


class JAMRobotwinPolicy:
    """Decode command-relative chunks into world targets on the RGB progress grid."""

    action_space = "ee_pose"
    action_reference = "world_ee_pose_quat"
    observation_clock = "target_progress"

    def __init__(self, args):
        obsolete = {'ee_controller', 'planner_backend', 'reanchor_xyz', 'reanchor_pose',
                    'max_ee_linear_speed', 'max_ee_angular_speed', 'max_consecutive_ik_holds'} & args.keys()
        if obsolete:
            raise ValueError(f"Remove obsolete execution options: {sorted(obsolete)}; evaluation uses native MotionGen")
        requested = str(args.get("device", "cuda"))
        self.device = torch.device(requested if torch.cuda.is_available() else "cpu")
        self.model, self.config, _ = load_policy_model(
            args["jam_ckpt"], self.device, use_ema=_as_bool(args.get("use_ema", False)))
        self.settings = InferenceSettings.from_config(
            self.config, "robotwin", source_name=args.get("source_name"),
            context_frames=args.get("context_frames", 0) or None)
        _validate_robotwin_action_head(self.model.action_head)
        if self.config['data'].get('action_space') != self.action_reference:
            raise ValueError("RoboTwin MotionGen evaluation requires world_ee_pose_quat labels")
        self.img_size = int(args.get("img_size") or self.settings.image_size)
        requested_horizon = args.get("plan_horizon")
        self.plan_horizon = self.settings.action_horizon if requested_horizon is None else int(requested_horizon)
        requested_execute = args.get("replan_steps")
        self.replan_steps = (int(self.config["action_history"]["replan_steps"])
                             if requested_execute is None else int(requested_execute))
        if self.settings.action_horizon != 24 or self.plan_horizon != 24 or self.replan_steps != 24:
            raise ValueError("command_delta evaluation requires H=24 and execute=24")
        self.amp = str(args.get("amp", "off"))
        # These are demonstration label times. MotionGen owns physical retiming.
        self.reference_fps = self.settings.control_fps
        ratio = self.settings.control_fps / self.settings.native_fps
        self.observation_control_stride = int(round(ratio))
        if self.observation_control_stride < 1 or not np.isclose(ratio, self.observation_control_stride):
            raise ValueError("RoboTwin control FPS must be an integer multiple of image FPS")
        if self.replan_steps % self.observation_control_stride:
            raise ValueError("replan_steps must end on the RGB target-progress grid: "
                             f"use a multiple of {self.observation_control_stride}")
        self.camera_role_ids = torch.tensor(self.settings.camera_role_ids, device=self.device, dtype=torch.long)
        self.visualizer = None
        self.reset()

    def reset(self):
        diagnostics = getattr(self, "chunk_diagnostics", None)
        if diagnostics is not None:
            try:
                diagnostics.close()
            except Exception as error:
                print(f"[chunk-monitor] close failed: {error}", flush=True)
        self.chunk_diagnostics = None
        self.chunk_monitor_errors = 0
        self._last_diagnostic_latent = None
        self.history = self.settings.make_history()
        self.text_tokens = self.text_mask = self.instruction = None
        self._control_steps = 0
        self._command_reference = None

    def initialize_command_reference(self, task_env):
        if self._command_reference is None:
            self._command_reference = initial_command_reference(task_env)

    def _action_history_inputs(self):
        if self._command_reference is None:
            raise RuntimeError("command_delta requires an initialized command reference")
        return dict(
            last_action=torch.as_tensor(self._command_reference, device=self.device, dtype=torch.float32)[None],
            last_action_valid=torch.ones(1, device=self.device, dtype=torch.bool),
        )

    def _disable_chunk_diagnostics(self, error):
        self.chunk_monitor_errors += 1
        diagnostics, self.chunk_diagnostics = self.chunk_diagnostics, None
        try:
            if diagnostics is not None:
                diagnostics.close()
        except Exception:
            pass
        print(f"[chunk-monitor] disabled after logging error: {error}", flush=True)

    def execution_stats(self):
        return {"chunk_monitor_errors": int(self.chunk_monitor_errors)}

    def set_instruction(self, instruction):
        instruction = str(instruction or "")
        if instruction == self.instruction and self.text_tokens is not None:
            return
        self.instruction = instruction
        with torch.inference_mode(), _autocast(self.device, self.amp):
            self.text_tokens, self.text_mask = self.model.encode_instruction([instruction], device=self.device)
        self.history.invalidate_cache()

    def update_observation(self, observation, *, image_step=None):
        images = _preprocess_observation(observation, self.img_size, self.device)
        from jam.diagnostics import CLSAttentionCapture
        capture = (CLSAttentionCapture(self.model.vision_backbone)
                   if self.visualizer is not None and self.visualizer.attention else nullcontext())
        with torch.inference_mode(), _autocast(self.device, self.amp), capture as attention:
            embedding = self.model.encode_frames(images, camera_role_ids=self.camera_role_ids)
        self.history.append(embedding, step=image_step)
        if self.visualizer is not None:
            with torch.inference_mode(), _autocast(self.device, self.amp):
                self.visualizer.observe(self, images, None if attention is None else attention.maps)

    def get_action_chunk(self):
        if self.text_tokens is None or not self.history.embeddings:
            raise RuntimeError("Set an instruction and observation before requesting an action")
        with torch.inference_mode(), _autocast(self.device, self.amp):
            prediction = self.history.predict(self.model.predictor,
                text_tokens=self.text_tokens, text_mask=self.text_mask)
            full_forecast = self.visualizer is not None and self.visualizer.prediction
            # The current pose estimate stays inside the action head.
            # The executor consumes only future absolute world-pose targets.
            action = predict_native_actions(self.model, prediction["state_h"].squeeze(1),
                self.history.embeddings[-1][:, -1], self.settings,
                text_tokens=self.text_tokens, text_mask=self.text_mask,
                **self._action_history_inputs(),
                plan_horizon=None if full_forecast else self.plan_horizon)
            if self.visualizer is not None:
                self.visualizer.forecast(self, prediction, action)
        chunk = action[0, :self.plan_horizon].float().cpu().numpy()
        if chunk.shape != (self.plan_horizon, 16) or not np.isfinite(chunk).all():
            raise ValueError("invalid absolute pose prediction")
        return chunk

    def get_ee_waypoint_chunk(self, task_env):
        """Targets already use world coordinates and require no state conversion."""
        self.initialize_command_reference(task_env)
        return _world_quaternion_waypoints(self.get_action_chunk())

    def _observe_control_step(self, observation, on_step):
        self._control_steps += 1
        if self._control_steps % self.observation_control_stride:
            return
        self.update_observation(observation)
        if on_step is not None:
            on_step(observation)

    def execute_chunk(self, task_env, *, on_step=None):
        waypoints = self.get_ee_waypoint_chunk(task_env)[:self.replan_steps]
        completed = 0
        diagnostics = self.chunk_diagnostics
        samples, latent_similarity = [], None

        def measured():
            return np.stack([task_env.get_arm_pose(arm) for arm in ("left", "right")])

        if diagnostics is not None:
            try:
                start = measured()
                embedding = self.history.embeddings[-1].detach().float().flatten().cpu()
                if self._last_diagnostic_latent is not None:
                    latent_similarity = float(torch.nn.functional.cosine_similarity(
                        embedding[None], self._last_diagnostic_latent[None]))
                self._last_diagnostic_latent = embedding
            except Exception as error:
                self._disable_chunk_diagnostics(error)
                diagnostics = None

        def observed(observation):
            nonlocal completed, diagnostics
            completed += 1
            if diagnostics is not None:
                try:
                    samples.append(measured())
                except Exception as error:
                    self._disable_chunk_diagnostics(error)
                    diagnostics = None
            self._observe_control_step(observation, on_step)

        def accepted(goal, statuses):
            self._command_reference = accepted_command_reference(self._command_reference, goal, statuses)

        executed = execute_planned_ee_waypoint_chunk(task_env, waypoints, on_step=observed,
            on_target=accepted,
            observation_due=lambda: (self._control_steps + 1) % self.observation_control_stride == 0)
        if executed != completed:
            raise RuntimeError("Attempted target count and observation count differ")
        if diagnostics is not None:
            try:
                row = diagnostics.record_chunk(waypoints, measured_start=start, measured_end=measured(),
                    executed_steps=executed, held_steps=0, measured_samples=samples,
                    elapsed_seconds=None, latent_similarity=latent_similarity)
                flags = {arm: values["heuristic_flags"] for arm, values in row["arms"].items()
                         if values["heuristic_flags"]}
                if flags:
                    print(f"[chunk-monitor] control_step={self._control_steps} flags={flags}", flush=True)
            except Exception as error:
                self._disable_chunk_diagnostics(error)
        return executed


def get_model(args):
    return JAMRobotwinPolicy(args)


def eval(task_env, model, observation):
    model.set_instruction(task_env.get_instruction())
    if not model.history.embeddings:
        model.update_observation(observation)
    model.execute_chunk(task_env)


def reset_model(model):
    model.reset()
