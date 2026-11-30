"""Replay saved expert plans and record the original HDF5 schema on a global clock.

Run through ``python -m data_processing.robotwin_data prepare``. Simulator imports remain worker-local.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import pickle
import re
import shutil
import sys
import tempfile
import time
import traceback

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from jam.data.robotwin_preparation import (
    SCHEMA, CONTROL_SCHEMA, audit_episode, audit_control_episode, physics_clock,
    uniform_ticks, validate_native_replay, validate_scene_identity, validate_control_alignment,
    RANDOM500, STRICT_REPLAY, is_success_only,
)


@contextmanager
def saved_plan_planner():
    """Use saved controls, retaining gripper interpolation and unused geometry."""
    from eval.robotwin.runtime import _configure_planner_backend
    _configure_planner_backend("curobo")
    import envs.robot.robot as module
    from envs._base_task import Base_Task
    original = module.Robot.set_planner
    original_choose = Base_Task.choose_best_pose

    class SavedPlanOnly(module.CuroboPlanner):
        def __init__(self):
            pass

        def plan_path(self, *args, **kwargs):
            raise RuntimeError("Saved-plan replay unexpectedly requested a new path")

        def plan_batch(self, *args, **kwargs):
            raise RuntimeError("Saved-plan replay unexpectedly requested a new batch path")

    def install(robot, scene=None):
        robot.communication_flag = False
        robot.left_planner = SavedPlanOnly()
        robot.right_planner = SavedPlanOnly()

    def choose_geometry(task, res_pose, center_pose, arm_tag=None):
        # A few tasks construct an Action target outside a need_plan guard.
        # Saved-path execution ignores that Cartesian target. Returning the
        # analytic pose avoids an irrelevant IK/planning query; actual new
        # plan_path/plan_batch calls remain errors, never fabricated successes.
        if not task.need_plan:
            return res_pose
        return original_choose(task, res_pose, center_pose, arm_tag)

    module.Robot.set_planner = install
    Base_Task.choose_best_pose = choose_geometry
    try:
        yield
    finally:
        module.Robot.set_planner = original
        Base_Task.choose_best_pose = original_choose


@contextmanager
def source_scene_assets(info):
    """Recover source model IDs independently of filesystem glob ordering.

    The vendor chooses from unsorted model_data*.json files in five tasks.
    Consume the original random draw, then restore the explicit source ID only
    for that draw. Other random choices and the subsequent RNG stream persist.
    This context is worker-local and always restores the global functions.
    """
    import glob
    import numpy as np

    expected = {}
    for value in info.values():
        match = re.fullmatch(r"([^/]+)/base(\d+)", str(value))
        if match:
            name, index = match.group(1), int(match.group(2))
            expected.setdefault(name, set()).add(index)
    original_glob, original_choice = glob.glob, np.random.choice
    pending = None
    selections = {}

    def recorded_glob(pattern, *args, **kwargs):
        nonlocal pending
        paths = original_glob(pattern, *args, **kwargs)
        if Path(pattern).name == "model_data*.json":
            options = [int(Path(path).stem[len("model_data"):]) for path in paths
                       if Path(path).stem[len("model_data"):].isdigit()]
            pending = (Path(pattern).parent.name, options)
        return paths

    def source_choice(values, *args, **kwargs):
        nonlocal pending
        result = original_choice(values, *args, **kwargs)
        if pending is not None and np.array_equal(np.asarray(values), pending[1]):
            name, options = pending
            pending = None
            ids = expected.get(name, set())
            if len(ids) != 1 or not ids.issubset(options):
                raise ValueError(f"Source scene asset {name}/{expected.get(name)} is unavailable")
            index = next(iter(ids))
            selections[name] = index
            return np.full_like(result, index) if np.ndim(result) else type(result)(index)
        return result

    glob.glob, np.random.choice = recorded_glob, source_choice
    try:
        yield selections
    finally:
        glob.glob, np.random.choice = original_glob, original_choice


class ReplayTaskFailed(ValueError):
    """The saved plan ran but failed the task's success predicate."""


class ReplayUnstable(ValueError):
    """The simulator rejected the initial physical scene as unstable."""


def randomized_replay_settings(task, settings, *, protocol=STRICT_REPLAY):
    config = dict(settings)
    if is_success_only(protocol, RANDOM500):
        config['clean_background_rate'] = .02 if task in {'put_object_cabinet', 'scan_object'} else .01
    return config


@contextmanager
def source_clutter_assets(scene, *, exclude_pencil=False, placeholders=None):
    """Restore the source sampler's pencil slot without changing eval assets.

    The published Randomized500 was collected before the official asset pack
    removed pencil. Dropping that category changes subsequent random draws,
    including episodes that never place a pencil. Restore its metadata only
    inside setup. Strict replay rejects pencil scenes. The v3 sampler keeps
    their historical slots and poses but never loads the pencil asset.
    """
    import importlib

    if not exclude_pencil and any(row['object_type'] == 'pencil' for row in scene.get('cluttered_table_info', [])):
        raise ValueError('Source contains pencil, an asset removed by RoboTwin for simulator hangs')
    module = importlib.import_module('envs.utils.rand_create_cluttered_actor')
    names, info = module.cluttered_objects_list, module.cluttered_objects_info
    if exclude_pencil or 'pencil' not in names:
        path = Path(os.environ.get('JAM_ROBOTWIN_SOURCE_ASSETS',
                                   PROJECT_ROOT/'datasets/robotwin_random_source_assets'))/'list.json'
        if not path.is_file():
            raise FileNotFoundError(f'Missing historical source sampler metadata: {path}; see docs/data.md')
        metadata = json.loads(path.read_text())
        ids = metadata['list_of_items']['pencil']
        pencil = dict(ids=ids, type='urdf', root='objects/objaverse/pencil', params={
            index: {name: metadata[name][f'pencil_{index}'] for name in ('z_max', 'radius', 'z_offset')}
            for index in ids})
        module.cluttered_objects_list = sorted(set(names) | {'pencil'})
        module.cluttered_objects_info = {**info, 'pencil': pencil}
    if exclude_pencil:
        create_urdf = module.create_cluttered_urdf_obj

        def create_without_pencil(scene, pose, modelname, scale=1., fix_root_link=True):
            if modelname.startswith('objects/objaverse/pencil/'):
                actor = scene.create_actor_builder().build_static(name='excluded_pencil')
                actor.set_pose(pose)
                if placeholders is not None:
                    placeholders.append(dict(model=modelname, position=pose.p.tolist(), quaternion=pose.q.tolist()))
                return module.Actor(actor, None)
            return create_urdf(scene, pose, modelname, scale, fix_root_link)

        module.create_cluttered_urdf_obj = create_without_pencil
    try:
        yield
    finally:
        module.cluttered_objects_list, module.cluttered_objects_info = names, info
        if exclude_pencil:
            module.create_cluttered_urdf_obj = create_urdf


@contextmanager
def trace_clutter_placement(placements):
    import envs._base_task as module
    original = module.rand_create_cluttered_actor

    def traced(*args, **kwargs):
        ok, actor = original(*args, **kwargs)
        if ok and actor is not None:
            pose = actor.get_pose()
            placements.append(dict(model=kwargs['modelname'], model_id=kwargs['modelid'],
                                   position=pose.p.tolist(), quaternion=pose.q.tolist()))
        return ok, actor

    module.rand_create_cluttered_actor = traced
    try:
        yield
    finally:
        module.rand_create_cluttered_actor = original


@contextmanager
def isolated_clutter_sampler(env, *, empty=False, x_offset=0.):
    """Give each setup fresh bounds; the vendor mutates list defaults in place."""
    from copy import deepcopy
    from inspect import signature

    method = env.get_cluttered_table
    previous = vars(env).get('get_cluttered_table')
    parameters = signature(method)

    def sample(*args, **kwargs):
        bound = parameters.bind(*args, **kwargs)
        bound.apply_defaults()
        if x_offset:
            bound.arguments['xlim'] = [v+x_offset for v in bound.arguments['xlim']]
        rate = env.clean_background_rate
        try:
            # Some source tasks explicitly have no distractors. Preserve this
            # recorded choice inside the clutter call only, after texture setup.
            if empty:
                env.clean_background_rate = 1.
            return method(*deepcopy(bound.args), **deepcopy(bound.kwargs))
        finally:
            env.clean_background_rate = rate

    env.get_cluttered_table = sample
    try:
        yield
    finally:
        if previous is None:
            del env.get_cluttered_table
        else:
            env.get_cluttered_table = previous


def _flatten(mapping, prefix=""):
    for key, value in mapping.items():
        name = f"{prefix}/{key}" if prefix else key
        if isinstance(value, dict):
            yield from _flatten(value, name)
        else:
            yield name, value


def encode_capture_value(key, value, dtype, *, jpeg_quality=95):
    """Keep the vendor JPEG convention, including its optional observer image."""
    import cv2
    import numpy as np

    if key.endswith('/rgb') or key == 'third_view_rgb':
        ok, encoded = cv2.imencode('.jpg', np.asarray(value, dtype=np.uint8),
                                   [cv2.IMWRITE_JPEG_QUALITY, jpeg_quality])
        if not ok:
            raise ValueError(f'JPEG encoding failed: {key}')
        return encoded.tobytes()
    return np.asarray(value, dtype=dtype).copy()


def _replay(source_root, task, episode, plans, *, fields=None, capture_span=None,
            interval_ticks=15, jpeg_quality=95, subset='aloha-agilex_clean_50', protocol=STRICT_REPLAY):
    import cv2
    import numpy as np
    from eval.robotwin import runtime

    from contextlib import nullcontext
    success_only = is_success_only(protocol, subset)
    env, config = runtime.create_task_environment(task, planner_backend="curobo")
    if subset == RANDOM500:
        import yaml
        settings = yaml.safe_load((runtime.ROBOTWIN_ROOT/'task_config/demo_randomized.yml').read_text())
        config['domain_randomization'] = randomized_replay_settings(task, settings['domain_randomization'],
                                                                  protocol=protocol)
        config['task_config'] = 'demo_randomized'
    elif subset != runtime.ROBOTWIN_CLEAN50:
        raise ValueError(f'Unsupported source subset: {subset}')
    previous_capture = vars(env).get("_take_picture")
    config.update(eval_mode=False, save_data=True, render_freq=0)
    if fields and 'third_view_rgb' in fields:
        config['data_type'] = dict(config['data_type'], third_view=True)
    directory = Path(source_root)/task/subset
    seed = int((directory/'seed.txt').read_text().split()[episode])
    native_ticks, native_poses, native_commands = [], [], []
    ticks, measured_joints = [], []
    grid_poses, grid_commands = [], []
    streams = {key: [] for key in fields or {}}
    started = time.monotonic()
    try:
        source_scene = json.loads((directory/'scene_info.json').read_text())[f"episode_{episode}"]
        source_info = source_scene['info']
        placeholders, placements = [], []
        clutter = (source_clutter_assets(source_scene, exclude_pencil=success_only, placeholders=placeholders)
                   if subset == RANDOM500 else nullcontext())
        empty_clutter = subset == RANDOM500 and not source_scene.get('cluttered_table_info')
        trace = trace_clutter_placement(placements) if success_only else nullcontext()
        # The vendor's original collector used this mutable default repeatedly.
        # Only this task biases the clutter x limits by 0.3 m. Its two subsequent
        # nonempty source records were collected after one/two such mutations.
        x_offset = .3*episode if (success_only and task == 'put_bottles_dustbin'
                                  and episode in (1, 2) and not empty_clutter) else 0.
        with isolated_clutter_sampler(env, empty=empty_clutter, x_offset=x_offset), clutter, trace, source_scene_assets(source_info) as asset_selections:
            from envs.utils.create_actor import UnStableError
            try:
                env.setup_demo(now_ep_num=episode, seed=seed, is_test=True, **config)
            except UnStableError as error:
                raise ReplayUnstable(str(error)) from error
        runtime.align_wrist_camera_rendering(env)
        was_crazy_light = bool(env.crazy_random_light)
        if success_only:
            # Setup has already consumed the source RNG draws. Use stable
            # lighting for play_once so camera frequency cannot perturb RNG.
            env.crazy_random_light = False
        elif was_crazy_light:
            raise ValueError("Saved-plan export requires static episode lighting; per-render RNG lighting is not replay-safe")
        if subset == RANDOM500:
            for key in ('texture_info', 'cluttered_table_info'):
                if env.info.get(key) != source_scene.get(key):
                    raise ValueError(f'Randomized source scene differs at {key}: {env.info.get(key)} != {source_scene.get(key)}')
        scene_replay = (dict(seed=seed, clean_background_rate=env.clean_background_rate,
                             source_clutter_x_offset_m=x_offset,
                             texture_info=env.info['texture_info'],
                             cluttered_table_info=env.info['cluttered_table_info'],
                             placements=placements, pencil_placeholders=placeholders,
                             suppressed_per_frame_lighting=was_crazy_light) if success_only else None)
        setup_seconds = time.monotonic()-started
        render_seconds = 0.0

        def record_native():
            native_ticks.append(clock.steps)
            native_poses.append([env.get_arm_pose(arm) for arm in ("left", "right")])
            native_commands.append(env.robot.get_left_arm_jointState()+env.robot.get_right_arm_jointState())
            env.FRAME_IDX += 1

        def capture():
            nonlocal render_seconds
            before = time.monotonic()
            values = dict(_flatten(env.get_obs())) if fields else {}
            render_seconds += time.monotonic()-before if fields else 0
            for key, dtype in (fields or {}).items():
                streams[key].append(encode_capture_value(
                    key, values[key], dtype, jpeg_quality=jpeg_quality))
            ticks.append(clock.steps)
            grid_poses.append([env.get_arm_pose(arm) for arm in ("left", "right")])
            grid_commands.append(env.robot.get_left_arm_jointState()+env.robot.get_right_arm_jointState())
            measured_joints.append(env.robot.get_left_arm_real_jointState()+env.robot.get_right_arm_real_jointState())

        def on_step(clock):
            if capture_span is not None and clock.steps % interval_ticks == 0:
                if capture_span[0] <= clock.steps <= capture_span[1]:
                    capture()

        with physics_clock(env.scene, on_step) as clock:
            env._take_picture = record_native
            env.set_path_lst(dict(need_plan=False, **plans))
            env.save_freq = 15  # Original native capture events are retained for audit.
            if capture_span is not None and capture_span[0] == 0:
                capture()
            env.play_once()
            success = bool(env.check_success())
            dt, physics_steps = clock.dt, clock.steps
        actual_info = env.info.get("info", {})
        validate_scene_identity(actual_info, source_info)
        if not success:
            raise ReplayTaskFailed(f"Saved expert replay failed: {task}, episode {episode}")
        return dict(native_ticks=np.asarray(native_ticks, dtype=np.int64),
                    native_poses=np.asarray(native_poses), native_commands=np.asarray(native_commands),
                    ticks=np.asarray(ticks, dtype=np.int64), measured_joints=np.asarray(measured_joints),
                    grid_poses=np.asarray(grid_poses), grid_commands=np.asarray(grid_commands),
                    streams=streams, dt=dt, physics_steps=physics_steps,
                    setup_seconds=setup_seconds, render_seconds=render_seconds,
                    scene_info=actual_info, asset_selections=asset_selections, scene_replay=scene_replay,
                    seconds=time.monotonic()-started)
    finally:
        if "_take_picture" in vars(env):
            if previous_capture is None:
                del env._take_picture
            else:
                env._take_picture = previous_capture
        env.close_env(clear_cache=True)


def _save_video(hdf5, destination, *, fps):
    """Write the original head-view video layout at its true grid frequency."""
    import cv2
    import h5py
    import imageio_ffmpeg
    import subprocess
    from fractions import Fraction
    from jam.data.robotwin import decode_robotwin_rgb_bytes

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".part.mp4")
    rate = str(Fraction(fps).limit_denominator(10000))
    with h5py.File(hdf5, "r") as h:
        stream = h["observation/head_camera/rgb"]
        first = decode_robotwin_rgb_bytes(stream[0])
        height, width = first.shape[:2]
        command = [imageio_ffmpeg.get_ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y",
                   "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
                   "-framerate", rate, "-i", "pipe:0", "-an", "-c:v", "libx264",
                   "-threads", "2", "-preset", "fast", "-crf", "20", "-pix_fmt", "yuv420p",
                   "-movflags", "+faststart", str(temporary)]
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        try:
            for image in stream:
                process.stdin.write(decode_robotwin_rgb_bytes(image).tobytes())
            process.stdin.close()
            error = process.stderr.read().decode(errors="replace")
            if process.wait(timeout=120):
                raise RuntimeError(error)
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            process.stderr.close()
    temporary.replace(destination)


def _copy_metadata(source, destination):
    # Two workers can copy the same task metadata; never expose partial
    # bytes or write through an old read-only source link.
    fd, name = tempfile.mkstemp(prefix=f'.{destination.name}.', dir=destination.parent)
    os.close(fd)
    scratch = Path(name)
    try:
        shutil.copy2(source, scratch)
        scratch.replace(destination)
    finally:
        scratch.unlink(missing_ok=True)


def render_episode(source_root, output_root, task, episode, *, interval_ticks=15, save_video=True,
                   subset='aloha-agilex_clean_50', protocol=STRICT_REPLAY):
    import h5py
    import numpy as np
    from eval.robotwin import runtime

    success_only = is_success_only(protocol, subset)
    source_root, output_root = Path(source_root).resolve(), Path(output_root).resolve()
    if source_root == output_root or source_root in output_root.parents:
        raise ValueError("Render output must be outside the original source dataset")
    relative = Path(task) / subset
    source_dir, output_dir = source_root/relative, output_root/relative
    source_file = source_dir / f"data/episode{episode}.hdf5"
    output_file = output_dir / f"data/episode{episode}.hdf5"
    plan_file = source_dir / f"_traj_data/episode{episode}.pkl"
    started = time.monotonic()
    with plan_file.open("rb") as stream:
        plans = pickle.load(stream)
    fields = {}
    with h5py.File(source_file, "r") as source:
        def remember(key, value):
            if isinstance(value, h5py.Dataset):
                fields[key] = value.dtype
        source.visititems(remember)
    with runtime.robotwin_runtime_context(), saved_plan_planner():
        clock_pass = _replay(source_root, task, episode, plans, subset=subset, protocol=protocol)
        validate_native_replay(clock_pass["native_ticks"], clock_pass["native_poses"],
                               clock_pass["native_commands"], source_file, protocol=protocol)
        span = (int(clock_pass["native_ticks"][0]), int(clock_pass["native_ticks"][-1]))
        rendered = _replay(source_root, task, episode, plans, fields=fields,
                           capture_span=span, interval_ticks=interval_ticks, subset=subset, protocol=protocol)
    errors = validate_native_replay(rendered["native_ticks"], rendered["native_poses"],
                                    rendered["native_commands"], source_file, protocol=protocol)
    if success_only and clock_pass['scene_replay'] != rendered['scene_replay']:
        raise ValueError('RGB changed the clock-only random scene')
    if not np.array_equal(clock_pass["native_ticks"], rendered["native_ticks"]):
        raise ValueError("Clock-only and rendered replay have different capture times")
    if not np.array_equal(rendered["ticks"], uniform_ticks(*span, interval_ticks)):
        raise ValueError("Render callbacks missed a global grid point")
    output_file.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_file.with_suffix(".hdf5.part")
    with h5py.File(temporary, "w") as h:
        h.attrs.update(schema=SCHEMA, complete=True, physics_dt_s=rendered["dt"],
                       interval_ticks=interval_ticks, source_first_tick=span[0], source_last_tick=span[1],
                       rgb_encoding="legacy", jpeg_quality=95, task=task, episode_index=episode,
                       seed=int((source_dir/'seed.txt').read_text().split()[episode]),
                       scene_info_json=json.dumps(rendered["scene_info"], sort_keys=True),
                       plan_sha256=hashlib.sha256(plan_file.read_bytes()).hexdigest())
        if success_only:
            h.attrs.update(replay_protocol=protocol,
                           scene_replay_json=json.dumps(rendered['scene_replay'], sort_keys=True))
        for key, values in rendered["streams"].items():
            if key.endswith("/rgb") or key == 'third_view_rgb':
                h[key] = np.asarray(values, dtype=f"S{max(map(len, values))}")
            else:
                h.create_dataset(key, data=np.asarray(values), dtype=fields[key])
        h["physics_tick"] = rendered["ticks"]
        h["physics_time"] = rendered["ticks"] * rendered["dt"]
        h["joint_state/vector"] = rendered["measured_joints"]
        h["_source/physics_tick"] = rendered["native_ticks"]
        h["_source/ee_pose"] = rendered["native_poses"]
        h["_source/joint_command"] = rendered["native_commands"]
    report = audit_episode(temporary, source_path=source_file, decode_images=True, protocol=protocol)
    temporary.replace(output_file)
    report['path'] = str(output_file)
    for name in ("seed.txt", "scene_info.json"):
        _copy_metadata(source_dir/name, output_dir/name)
    for folder, suffix in (("instructions", "json"), ("_traj_data", "pkl")):
        target = output_dir / folder
        target.mkdir(exist_ok=True)
        _copy_metadata(source_dir/folder/f"episode{episode}.{suffix}", target/f"episode{episode}.{suffix}")
    if save_video:
        _save_video(output_file, output_dir/f"video/episode{episode}.mp4",
                    fps=1/(rendered["dt"]*interval_ticks))
    report.pop("source_gap_ticks")
    report.update(task=task, episode=episode, seconds=time.monotonic()-started,
                  clock_pass_seconds=clock_pass["seconds"], render_pass_seconds=rendered["seconds"],
                  render_seconds=rendered["render_seconds"], **errors)
    if success_only:
        report.update(scene_replay=rendered['scene_replay'], protocol=protocol)
    return report


def qualify_episode(source_root, task, episode, *, subset='aloha-agilex_clean_50', protocol=STRICT_REPLAY):
    """Check scene identity, expert success and native controls before tracing RGB."""
    from eval.robotwin import runtime

    success_only = is_success_only(protocol, subset)
    directory = Path(source_root).resolve()/task/subset
    with (directory/f'_traj_data/episode{episode}.pkl').open('rb') as stream:
        plans = pickle.load(stream)
    with runtime.robotwin_runtime_context(), saved_plan_planner():
        replay = _replay(Path(source_root).resolve(), task, episode, plans, subset=subset, protocol=protocol)
    errors = validate_native_replay(replay['native_ticks'], replay['native_poses'],
                                    replay['native_commands'], directory/f'data/episode{episode}.hdf5',
                                    protocol=protocol)
    span = (int(replay['native_ticks'][0]), int(replay['native_ticks'][-1]))
    result = dict(task=task, episode=episode, subset=subset, seconds=replay['seconds'],
                  frames=len(uniform_ticks(*span, 15)), physics_steps=replay['physics_steps'], **errors)
    if success_only:
        if len(uniform_ticks(*span, 15)) < 2:
            raise ValueError('Successful replay has fewer than two visual grid points')
        result.update(scene_replay=replay['scene_replay'], protocol=protocol)
    return result


def verify_episode(source_root, output_root, task, episode, *, interval_ticks=None,
                   subset='aloha-agilex_clean_50', protocol=STRICT_REPLAY):
    """Reconstruct every exported grid state in a separate render-free replay."""
    import h5py
    import numpy as np
    from eval.robotwin import runtime
    from jam.data.robotwin_preparation import read_poses

    success_only = is_success_only(protocol, subset)
    source_dir = Path(source_root).resolve()/task/subset
    output = Path(output_root).resolve()/task/subset/f'data/episode{episode}.hdf5'
    with h5py.File(output, 'r') as h:
        ticks, poses = h['physics_tick'][:], read_poses(h)
        commands = h['joint_action/vector'][:]
        native_ticks = h['_source/physics_tick'][:]
        span = (int(h.attrs['source_first_tick']), int(h.attrs['source_last_tick']))
        interval = int(h.attrs['interval_ticks'])
        if success_only:
            measured = h['joint_state/vector'][:]
            dt = float(h.attrs['physics_dt_s'])
            stored_scene = json.loads(h.attrs['scene_replay_json']) if 'scene_replay_json' in h.attrs else None
        if interval_ticks is not None and interval != interval_ticks:
            raise ValueError(f'Exported interval {interval} differs from requested {interval_ticks} ticks')
    with (source_dir/f'_traj_data/episode{episode}.pkl').open('rb') as stream:
        plans = pickle.load(stream)
    with runtime.robotwin_runtime_context(), saved_plan_planner():
        replay = _replay(Path(source_root).resolve(), task, episode, plans,
                         capture_span=span, interval_ticks=interval, subset=subset, protocol=protocol)
    errors = validate_native_replay(replay['native_ticks'], replay['native_poses'],
                                    replay['native_commands'], source_dir/f'data/episode{episode}.hdf5',
                                    protocol=protocol)
    if not np.array_equal(ticks, replay['ticks']) or not np.array_equal(native_ticks, replay['native_ticks']):
        raise ValueError('Independent physical replay changed the recorded ticks')
    command_error = float(np.abs(commands-replay['grid_commands']).max())
    position_error = float(np.linalg.norm(poses[...,:3]-replay['grid_poses'][...,:3],axis=-1).max()*1000)
    # Reuse the same sign-invariant rotation check on the full exported grid.
    from scipy.spatial.transform import Rotation
    a,b = poses[...,3:].reshape(-1,4),replay['grid_poses'][...,3:].reshape(-1,4)
    rotation_error = float(np.abs(Rotation.from_quat(a[:,[1,2,3,0]]).as_matrix()-Rotation.from_quat(b[:,[1,2,3,0]]).as_matrix()).max())
    if command_error != 0 or position_error > .01 or rotation_error > 1e-5:
        raise ValueError(f'Exported state is not aligned to its physical tick: {command_error}, {position_error}mm, {rotation_error}')
    if success_only:
        if stored_scene is not None and stored_scene != replay['scene_replay']:
            raise ValueError('Independent replay changed the recorded random scene')
        joint_error = float(np.abs(measured-replay['measured_joints']).max())
        if joint_error > 1e-6 or not np.isclose(dt, replay['dt'], rtol=0, atol=1e-12):
            raise ValueError(f'Independent replay changed measured joint state or physics dt: {joint_error}')
        errors.update(grid_joint_max_error=joint_error, scene_replay=replay['scene_replay'])
    return dict(task=task,episode=episode,frames=len(ticks),seconds=replay['seconds'],
                grid_command_max_error=command_error,grid_position_max_error_mm=position_error,
                grid_rotation_matrix_max_error=rotation_error,**errors)


def export_controls_episode(source_root, visual_root, output_root, task, episode, *, interval_ticks=5,
                            subset='aloha-agilex_clean_50', protocol=STRICT_REPLAY):
    """Replay actual physics at the action clock while leaving RGB files untouched."""
    import h5py
    import numpy as np
    from eval.robotwin import runtime
    from jam.data.robotwin import bimanual_endpose_to_velocity

    success_only = is_success_only(protocol, subset)
    source_root, visual_root, output_root = map(lambda p: Path(p).resolve(),
                                               (source_root, visual_root, output_root))
    if any(output_root == root or root in output_root.parents for root in (source_root, visual_root)):
        raise ValueError('Dense control output must be separate from source and visual data')
    relative = Path(task)/subset/f'data/episode{episode}.hdf5'
    source_path, visual_path, output_path = source_root/relative, visual_root/relative, output_root/relative
    plan_path = source_path.parent.parent/f'_traj_data/episode{episode}.pkl'
    plan_hash = hashlib.sha256(plan_path.read_bytes()).hexdigest()
    with h5py.File(visual_path, 'r') as visual:
        if visual.attrs.get('schema') != SCHEMA or not visual.attrs.get('complete', False):
            raise ValueError('Dense controls require an existing validated uniform visual episode')
        span = (int(visual.attrs['source_first_tick']), int(visual.attrs['source_last_tick']))
        visual_interval = int(visual.attrs['interval_ticks'])
        visual_dt = float(visual.attrs['physics_dt_s'])
        native_ticks = visual['_source/physics_tick'][:]
        stored_scene = json.loads(visual.attrs['scene_replay_json']) if 'scene_replay_json' in visual.attrs else None
        if visual.attrs.get('plan_sha256', plan_hash) != plan_hash:
            raise ValueError('Dense controls and visual episode use different saved plans')
    if interval_ticks <= 0 or visual_interval % interval_ticks:
        raise ValueError('Control interval must divide the existing visual interval')
    with plan_path.open('rb') as stream:
        plans = pickle.load(stream)
    with runtime.robotwin_runtime_context(), saved_plan_planner():
        replay = _replay(source_root, task, episode, plans, capture_span=span, interval_ticks=interval_ticks,
                         subset=subset, protocol=protocol)
    validate_native_replay(replay['native_ticks'], replay['native_poses'], replay['native_commands'], source_path,
                           protocol=protocol)
    if success_only and stored_scene is not None and stored_scene != replay['scene_replay']:
        raise ValueError('Dense replay changed the recorded random scene')
    if not np.array_equal(native_ticks, replay['native_ticks']):
        raise ValueError('Dense replay changed native source capture ticks')
    if not np.isclose(replay['dt'], visual_dt, rtol=0, atol=1e-12):
        raise ValueError('Dense replay changed the original physics timestep')
    indices, alignment = validate_control_alignment(replay['ticks'], replay['grid_poses'], replay['grid_commands'],
                                                    replay['measured_joints'], visual_path)
    poses, commands = replay['grid_poses'], replay['grid_commands']
    actions = bimanual_endpose_to_velocity(poses[:,0], commands[:,6], poses[:,1], commands[:,13],
                                           reference_fps=1/(replay['dt']*interval_ticks)).astype(np.float32)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix('.hdf5.part')
    with h5py.File(temporary, 'w') as h:
        h.attrs.update(schema=CONTROL_SCHEMA, complete=True, physics_dt_s=replay['dt'],
                       interval_ticks=interval_ticks, source_first_tick=span[0], source_last_tick=span[1],
                       task=task, episode_index=episode, plan_sha256=plan_hash,
                       visual_root=str(visual_root), visual_episode_path=str(visual_path),
                       visual_interval_ticks=visual_interval, source_root=str(source_root),
                       scene_info_json=json.dumps(replay['scene_info'], sort_keys=True))
        if success_only:
            h.attrs.update(replay_protocol=protocol, scene_replay_json=json.dumps(replay['scene_replay'], sort_keys=True))
        h['physics_tick'] = replay['ticks']
        h['physics_time'] = replay['ticks']*replay['dt']
        for index, arm in enumerate(('left', 'right')):
            h[f'endpose/{arm}_endpose'] = poses[:,index]
            h[f'endpose/{arm}_gripper'] = commands[:,6+index*7]
        h['joint_action/vector'] = commands
        h['joint_state/vector'] = replay['measured_joints']
        h['action/velocity'] = actions
        h['visual_frame_control_index'] = indices
        h['_source/physics_tick'] = replay['native_ticks']
        h['_source/ee_pose'] = replay['native_poses']
        h['_source/joint_command'] = replay['native_commands']
    report = audit_control_episode(temporary, visual_path=visual_path, source_path=source_path,
                                   interval_ticks=interval_ticks, protocol=protocol)
    temporary.replace(output_path)
    report.update(path=str(output_path), task=task, episode=episode, seconds=replay['seconds'],
                  render_seconds=replay['render_seconds'], **alignment)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--queue", type=Path, required=True)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument('--qualify-only', action='store_true')
    parser.add_argument("--interval-ticks", type=int)
    parser.add_argument("--controls-from", type=Path)
    parser.add_argument('--shared-engine', action='store_true')
    args = parser.parse_args()
    from eval.robotwin.render_preflight import ensure_render_process_environment
    ensure_render_process_environment()
    import torch
    import cv2
    torch.set_num_threads(2)
    torch.cuda.set_device(0)
    cv2.setNumThreads(1)
    from eval.robotwin.runtime import configure_sapien_render_device
    configure_sapien_render_device("cuda:0")
    from eval.robotwin.prepare import claim_job, _report_path
    if args.shared_engine:
        # Reuse upstream engine/renderer only. Its fast joint-control loop
        # would change the saved-plan/physics contract and is not installed.
        from eval.robotwin.roboscope import install_shared_render_engine
        from eval.robotwin.runtime import robotwin_runtime_context
        with robotwin_runtime_context():
            install_shared_render_engine()
    jobs = json.loads(args.queue.read_text())
    while (index := claim_job(args.queue.with_suffix(".next"), len(jobs))) is not None:
        job = jobs[index]
        report_root = args.output / "_preparation"
        if args.verify_only:
            report_root = report_root / 'replay_checks'
        if args.qualify_only:
            report_root = report_root / 'qualification'
        report_path = _report_path(report_root, job)
        report_path.parent.mkdir(parents=True, exist_ok=True)
        try:
            if args.qualify_only:
                report = qualify_episode(args.source, job['task'], job['episode'],
                                         subset=job.get('subset', 'aloha-agilex_clean_50'))
            elif args.controls_from is not None:
                report = export_controls_episode(args.source, args.controls_from, args.output,
                                                  job['task'], job['episode'], interval_ticks=args.interval_ticks or 5,
                                                  subset=job.get('subset', 'aloha-agilex_clean_50'))
            else:
                operation = verify_episode if args.verify_only else render_episode
                interval = args.interval_ticks if args.verify_only else (args.interval_ticks or 15)
                options = dict(interval_ticks=interval, subset=job.get('subset', 'aloha-agilex_clean_50'))
                report = operation(args.source, args.output, job["task"], job["episode"], **options)
            report.update(ok=True)
        except Exception:
            report = dict(**job, ok=False, error=traceback.format_exc())
        report_path.write_text(json.dumps(report, indent=2)+"\n")
        print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
