"""Shared RoboTwin evaluation utilities for JAM.

The module keeps simulator imports lazy so conversion, video, and dataset
contracts can be tested on machines without SAPIEN.
"""

from __future__ import annotations

import os
import subprocess
import sys
from contextlib import (
    contextmanager,
)
from copy import deepcopy
from pathlib import Path

import numpy as np
import yaml

from jam.data.robotwin import ROBOTWIN_CAMERA_KEYS, ROBOTWIN_REFERENCE_FPS


PROJECT_ROOT = Path(__file__).resolve().parents[2]
ROBOTWIN_ROOT = PROJECT_ROOT / "third_party" / "robotwin"
ROBOTWIN_CLEAN50 = "aloha-agilex_clean_50"
ROBOTWIN_PLANNER_BACKENDS = ("curobo",)
ROBOTWIN_WRIST_CAMERA_NEAR = 0.01
_ACTIVE_PLANNER_BACKEND = None


def validate_runtime_assets(robotwin_root=ROBOTWIN_ROOT):
    """Fail before training/eval when a frozen snapshot lacks simulator assets."""
    root = Path(robotwin_root).expanduser().resolve()
    directories = ('envs', 'assets')
    files = ('task_config/demo_clean.yml', 'task_config/_embodiment_config.yml',
             'task_config/_camera_config.yml')
    missing = [name for name in directories if not (root/name).is_dir()]
    missing += [name for name in files if not (root/name).is_file()]
    if missing:
        raise FileNotFoundError(
            f"RoboTwin simulator is missing or incomplete at {root}: {', '.join(missing)}. "
            "Link the installed simulator at this runtime's third_party/robotwin before starting.")
    return root


def curobo_worker_environment(device, *, environment=None):
    """Give each CuRobo worker one GPU, exposed locally as cuda:0.

    The published RoboTwin planner has CUDA-0 default tensor arguments. Merely
    calling set_device(N) leaves some tensors on GPU 0, so isolate visibility
    before process startup instead of changing planner math or library globals.
    """
    environment = dict(os.environ if environment is None else environment)
    if not str(device).startswith("cuda:"):
        raise ValueError("CuRobo execution requires a CUDA device")
    index = int(str(device).split(":", 1)[1])
    visible = environment.get("CUDA_VISIBLE_DEVICES")
    if visible is None:
        physical = str(index)
    else:
        devices = [item.strip() for item in visible.split(",") if item.strip()]
        if not 0 <= index < len(devices) or devices[index] == "-1":
            raise ValueError(f"CuRobo device {device} is not visible in {visible!r}")
        physical = devices[index]
    environment["CUDA_VISIBLE_DEVICES"] = physical
    return environment


def _camera_rgb(observation, camera_key):
    source = observation.get("observation", observation)
    if camera_key not in source:
        raise KeyError(
            f"RoboTwin observation lacks {camera_key!r}; "
            f"available={sorted(source)}"
        )
    value = source[camera_key]
    rgb = value["rgb"] if isinstance(value, dict) else value
    rgb = np.asarray(rgb)
    if rgb.ndim != 3 or rgb.shape[-1] < 3:
        raise ValueError(
            f"{camera_key} RGB must have shape [H,W,3+], got {rgb.shape}"
        )
    return np.ascontiguousarray(rgb[..., :3], dtype=np.uint8)


def compose_three_view_frame(observation):
    """Return ``head | left wrist | right wrist`` as one RGB frame."""
    views = [_camera_rgb(observation, key) for key in ROBOTWIN_CAMERA_KEYS]
    height = views[0].shape[0]
    if any(view.shape[0] != height for view in views):
        raise ValueError(
            "RoboTwin evaluation cameras must have equal heights, got "
            f"{[view.shape for view in views]}"
        )
    return np.ascontiguousarray(np.concatenate(views, axis=1))


def align_wrist_camera_rendering(
    task_env,
    *,
    near=ROBOTWIN_WRIST_CAMERA_NEAR,
):
    """Match wrist-camera clipping to the released Clean50 RGB data."""
    near = float(near)
    if near <= 0.0:
        raise ValueError(f"Wrist camera near plane must be positive, got {near}")
    task_env.cameras.left_camera.set_near(near)
    task_env.cameras.right_camera.set_near(near)


def configure_sapien_render_device(device):
    """Bind RoboTwin's deprecated Engine path to one explicit render GPU."""
    device = str(device)
    if not device.startswith("cuda:"):
        return

    import sapien
    from sapien.wrapper.engine import Engine

    configured = getattr(Engine, "_jam_render_device", None)
    if configured not in {None, device}:
        raise RuntimeError(
            "SAPIEN render device cannot change within one process: "
            f"{configured!r} -> {device!r}"
        )

    render_device = sapien.Device(device)
    if not render_device.can_render():
        raise RuntimeError(f"SAPIEN cannot render on {device}")

    def create_renderer(**_kwargs):
        return sapien.pysapien.render.SapienRenderer(render_device)

    def create_scene(_engine, config=None):
        config = config or sapien.SceneConfig()
        sapien.physx.set_scene_config(config)
        return sapien.Scene([
            sapien.physx.PhysxCpuSystem(),
            sapien.render.RenderSystem(render_device),
        ])

    sapien.SapienRenderer = create_renderer
    core_module = sys.modules.get("sapien.core")
    if core_module is not None:
        core_module.SapienRenderer = create_renderer
    Engine.create_scene = create_scene
    Engine._jam_render_device = device


@contextmanager
def _render_on_observation(task_env):
    """Defer headless, fixed-light rendering until an actual image is requested.

    Physics, planning and success checks retain every native substep. Random
    lighting updates, collection and interactive viewers retain native rendering.
    """
    if (not hasattr(task_env, "_update_render")
            or getattr(task_env, "crazy_random_light", False)
            or getattr(task_env, "render_freq", 0)
            or getattr(task_env, "collect_data", False)
            or getattr(task_env, "eval_video_path", None) is not None):
        yield
        return
    render, observe = task_env._update_render, task_env.get_obs
    observing = False

    def update_render():
        if observing:
            render()

    def get_obs():
        nonlocal observing
        observing = True
        try:
            return observe()
        finally:
            observing = False

    task_env._update_render, task_env.get_obs = update_render, get_obs
    try:
        yield
    finally:
        task_env._update_render, task_env.get_obs = render, observe


def execute_planned_ee_waypoint_chunk(task_env, waypoints, *, on_step=None,
                                     observation_due=None, on_target=None):
    """Execute absolute EE goals through RoboTwin's native planner, as in VA.

    Geometry is fixed before execution. Targets are already absolute world poses;
    there is no velocity decoding or integration. The planner owns physical timing.
    Preserve native failed-arm holds and gripper progression. IKFailureCounter
    records those failures; an attempted target is not a guaranteed arrival.
    Call on_step once per attempted target. When observation_due returns False,
    pass None instead of acquiring unused RGB; the caller owns the global clock.
    """
    waypoints = np.asarray(waypoints, dtype=np.float64)
    if (waypoints.ndim != 2 or waypoints.shape[1:] != (16,)
            or not len(waypoints) or not np.isfinite(waypoints).all()):
        raise ValueError("EE waypoints must have finite non-empty shape [H,16]")
    for offset in (3, 11):
        norms = np.linalg.norm(waypoints[:, offset:offset + 4], axis=-1)
        if not np.allclose(norms, 1., atol=1.e-5, rtol=0.):
            raise ValueError("EE waypoints must contain unit wxyz quaternions")
    if np.any((waypoints[:, [7, 15]] < 0.) | (waypoints[:, [7, 15]] > 1.)):
        raise ValueError("EE gripper state must be in [0,1]")

    executed = 0
    with _render_on_observation(task_env):
        for goal in waypoints:
            if task_env.take_action_cnt >= task_env.step_lim or task_env.eval_success:
                break
            before = task_env.take_action_cnt
            if on_target is not None:
                robot = task_env.robot
                statuses, originals = {}, {}
                try:
                    for arm in ("left", "right"):
                        name = f"{arm}_plan_path"
                        original = getattr(robot, name)
                        originals[name] = original
                        def observe_plan(*args, _arm=arm, _original=original, **kwargs):
                            result = _original(*args, **kwargs)
                            statuses[_arm] = result.get("status") == "Success"
                            return result
                        setattr(robot, name, observe_plan)
                    task_env.take_action(goal.copy(), action_type="ee")
                finally:
                    for name, original in originals.items():
                        setattr(robot, name, original)
                if set(statuses) != {"left", "right"}:
                    raise RuntimeError("Native executor omitted per-arm planner acceptance")
                on_target(goal.copy(), statuses)
            else:
                task_env.take_action(goal.copy(), action_type="ee")
            if task_env.take_action_cnt != before + 1:
                raise RuntimeError("Native EE executor did not advance exactly one target")
            executed += 1
            if on_step is not None:
                due = observation_due is None or observation_due()
                on_step(task_env.get_obs() if due else None)
            if task_env.eval_success or task_env.check_success():
                task_env.eval_success = True
                break
    return executed


class ThreeViewVideoWriter:
    """Small streaming MP4 writer backed by imageio-ffmpeg's bundled binary."""

    def __init__(self, path, *, fps=ROBOTWIN_REFERENCE_FPS):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = float(fps)
        self._writer = None
        self.frame_count = 0

    def append(self, observation_or_frame):
        frame = (
            compose_three_view_frame(observation_or_frame)
            if isinstance(observation_or_frame, dict)
            else np.ascontiguousarray(observation_or_frame, dtype=np.uint8)
        )
        if frame.ndim != 3 or frame.shape[-1] != 3:
            raise ValueError(f"Video frame must be HWC RGB, got {frame.shape}")
        if self._writer is None:
            import imageio_ffmpeg

            height, width = frame.shape[:2]
            self._writer = imageio_ffmpeg.write_frames(
                str(self.path),
                (width, height),
                fps=self.fps,
                codec="libx264",
                pix_fmt_in="rgb24",
                pix_fmt_out="yuv420p",
                output_params=["-crf", "23", "-threads", "1", "-movflags", "+faststart"],
            )
            self._writer.send(None)
        self._writer.send(frame)
        self.frame_count += 1

    def close(self):
        if self._writer is not None:
            self._writer.close()
            self._writer = None

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, traceback):
        self.close()


@contextmanager
def robotwin_runtime_context(robotwin_root=ROBOTWIN_ROOT):
    """Temporarily expose RoboTwin imports and asset-relative paths."""
    robotwin_root = validate_runtime_assets(robotwin_root)
    previous_cwd = Path.cwd()
    added = []
    for path in (robotwin_root, robotwin_root / "description" / "utils"):
        value = str(path)
        if value not in sys.path:
            sys.path.insert(0, value)
            added.append(value)
    os.chdir(robotwin_root)
    try:
        yield
    finally:
        os.chdir(previous_cwd)
        for value in added:
            if value in sys.path:
                sys.path.remove(value)


def load_task_args(
    task_name,
    *,
    robotwin_root=ROBOTWIN_ROOT,
    planner_backend="curobo",
    task_config="demo_clean",
):
    """Build one official suite's setup arguments without legacy policy fields."""
    robotwin_root = Path(robotwin_root).resolve()
    if task_config not in {"demo_clean", "demo_randomized"}:
        raise ValueError("task_config must be demo_clean or demo_randomized")
    planner_backend = str(planner_backend)
    if planner_backend not in ROBOTWIN_PLANNER_BACKENDS:
        raise ValueError(
            f"planner_backend must be one of {ROBOTWIN_PLANNER_BACKENDS}, "
            f"got {planner_backend!r}"
        )
    config_dir = robotwin_root / "task_config"
    args = yaml.safe_load(
        (config_dir / f"{task_config}.yml").read_text(encoding="utf-8")
    )
    embodiment_types = yaml.safe_load(
        (config_dir / "_embodiment_config.yml").read_text(encoding="utf-8")
    )
    camera_types = yaml.safe_load(
        (config_dir / "_camera_config.yml").read_text(encoding="utf-8")
    )

    embodiment = args["embodiment"]
    if len(embodiment) != 1:
        raise ValueError(
            "JAM RoboTwin evaluation currently requires one shared dual-arm "
            f"embodiment, got {embodiment}"
        )
    robot_file = Path(embodiment_types[embodiment[0]]["file_path"])
    if not robot_file.is_absolute():
        robot_file = robotwin_root / robot_file
    robot_config = yaml.safe_load(
        (robot_file / "config.yml").read_text(encoding="utf-8")
    )
    robot_config["planner"] = planner_backend

    head_type = args["camera"]["head_camera_type"]
    args.update({
        "task_name": str(task_name),
        "task_config": task_config,
        "left_robot_file": str(robot_file),
        "right_robot_file": str(robot_file),
        "left_embodiment_config": deepcopy(robot_config),
        "right_embodiment_config": deepcopy(robot_config),
        "dual_arm_embodied": True,
        "head_camera_h": int(camera_types[head_type]["h"]),
        "head_camera_w": int(camera_types[head_type]["w"]),
        "eval_mode": True,
        "render_freq": 0,
        "collect_data": False,
        "save_data": False,
        "eval_video_log": False,
        "eval_video_save_dir": None,
    })
    return args


def _portable_curobo_config(config_path, *, robotwin_root=ROBOTWIN_ROOT):
    """Resolve shipped absolute asset paths against this simulator checkout."""
    config_path = Path(config_path)
    config = yaml.safe_load(config_path.read_text())
    kinematics = config["robot_cfg"]["kinematics"]
    for key in ("urdf_path", "collision_spheres", "asset_root_path"):
        raw = kinematics.get(key)
        if raw is None or not isinstance(raw, str):
            continue
        if "/assets/" in raw:
            path = Path(robotwin_root) / "assets" / raw.split("/assets/", 1)[1]
        elif Path(raw).is_absolute():
            path = Path(raw)
        else:
            path = config_path.parent / raw
        if not path.exists():
            raise FileNotFoundError(f"CuRobo {key} is missing: {path}")
        kinematics[key] = str(path.resolve())
    return config


def _configure_planner_backend(planner_backend):
    """Select a RoboTwin planner without modifying third-party source files."""
    global _ACTIVE_PLANNER_BACKEND

    import importlib
    import types

    planner_backend = str(planner_backend)
    if planner_backend not in ROBOTWIN_PLANNER_BACKENDS:
        raise ValueError(
            f"planner_backend must be one of {ROBOTWIN_PLANNER_BACKENDS}, "
            f"got {planner_backend!r}"
        )
    if _ACTIVE_PLANNER_BACKEND not in {None, planner_backend}:
        raise RuntimeError(
            "RoboTwin planner backend cannot change within one process: "
            f"{_ACTIVE_PLANNER_BACKEND!r} -> {planner_backend!r}"
        )

    envs_package = importlib.import_module("envs")
    robot_package = sys.modules.get("envs.robot")
    if robot_package is None:
        robot_package = types.ModuleType("envs.robot")
        robot_package.__path__ = [
            str(ROBOTWIN_ROOT / "envs" / "robot"),
        ]
        robot_package.__package__ = "envs.robot"
        sys.modules["envs.robot"] = robot_package
        setattr(envs_package, "robot", robot_package)

    planner_module = importlib.import_module("envs.robot.planner")
    has_curobo = hasattr(planner_module, "CuroboPlanner")
    if not has_curobo:
        raise RuntimeError(
            "RoboTwin requested the CuRobo planner, but curobo is not "
            "installed. Use the simulator environment with the tested CuRobo build "
            "or install the tested CuRobo build described in docs/evaluation.md. "
            "No MPlib fallback is performed."
        )
    if not getattr(planner_module.CuroboPlanner, "_jam_portable_assets", False):
        import tempfile
        original_class = planner_module.CuroboPlanner

        class PortableCuroboPlanner(original_class):
            _jam_portable_assets = True

            def __init__(self, *args, yml_path=None, **kwargs):
                source = Path(yml_path)
                config = _portable_curobo_config(source)
                # Preserve embodiment in the path: RoboTwin uses it to
                # select its published AgileX frame correction.
                with tempfile.TemporaryDirectory(prefix=f"jam-{source.parent.name}-") as tmp:
                    path = Path(tmp) / source.name
                    path.write_text(yaml.safe_dump(config))
                    super().__init__(*args, yml_path=str(path), **kwargs)
                self.yml_path = str(source)

        planner_module.CuroboPlanner = PortableCuroboPlanner
    robot_module = importlib.import_module("envs.robot.robot")
    robot_package.Robot = robot_module.Robot
    robot_package.MplibPlanner = planner_module.MplibPlanner
    robot_package.CuroboPlanner = planner_module.CuroboPlanner
    _ACTIVE_PLANNER_BACKEND = planner_backend


def create_task_environment(
    task_name,
    *,
    robotwin_root=ROBOTWIN_ROOT,
    planner_backend="curobo",
    task_config="demo_clean",
):
    """Instantiate one official RoboTwin task class; setup remains explicit."""
    import importlib

    if task_config not in {"demo_clean", "demo_randomized"}:
        raise ValueError("task_config must be demo_clean or demo_randomized")
    _configure_planner_backend(planner_backend)
    module = importlib.import_module(f"envs.{task_name}")
    task_class = getattr(module, str(task_name))
    return task_class(), load_task_args(
        task_name,
        robotwin_root=robotwin_root,
        planner_backend=planner_backend,
        task_config=task_config,
    )


class IKFailureCounter:
    """Count native left/right MotionGen planning rejections."""

    failure_types = ("clik", "joint_limit", "ik_residual", "plan_path", "curobo_ik")

    def __init__(self, robot):
        self.robot = robot
        self.left = 0
        self.right = 0
        self._original = {}
        self.last_failure = {}
        self._counts = {
            arm: dict.fromkeys(self.failure_types, 0)
            for arm in ("left", "right")
        }

    def record_failure(self, arm, reason, *, detail=""):
        self._counts[arm][reason] += 1
        setattr(self, arm, getattr(self, arm) + 1)
        self.last_failure[arm] = f"{reason}: {detail}" if detail else reason

    def as_dict(self):
        return {
            "ik_failures": self.total,
            "left_ik_failures": int(self.left),
            "right_ik_failures": int(self.right),
            **{f"{arm}_{reason}_failures": count
               for arm, reasons in self._counts.items()
               for reason, count in reasons.items()},
        }

    def __enter__(self):
        self._had_observer = hasattr(self.robot, "_jam_ik_failure_counter")
        self._previous_observer = getattr(self.robot, "_jam_ik_failure_counter", None)
        self.robot._jam_ik_failure_counter = self
        for arm in ("left", "right"):
            name = f"{arm}_plan_path"
            original = getattr(self.robot, name)
            self._original[name] = original

            def wrapped(*args, _arm=arm, _original=original, **kwargs):
                result = _original(*args, **kwargs)
                if result.get("status") != "Success":
                    self.record_failure(_arm, "plan_path")
                return result

            setattr(self.robot, name, wrapped)
        return self

    def __exit__(self, exc_type, exc, traceback):
        for name, original in self._original.items():
            setattr(self.robot, name, original)
        self._original.clear()
        if self._had_observer:
            self.robot._jam_ik_failure_counter = self._previous_observer
        else:
            del self.robot._jam_ik_failure_counter

    @property
    def total(self):
        return int(self.left + self.right)
