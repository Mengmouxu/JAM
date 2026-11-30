"""Multi-GPU JAM evaluation on expert-qualified RoboTwin cases."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval.robotwin.render_preflight import (
    ensure_render_process_environment,
    run_render_preflight,
)
from eval.robotwin.runtime import (
    IKFailureCounter,
    ThreeViewVideoWriter,
    align_wrist_camera_rendering,
    configure_sapien_render_device,
    curobo_worker_environment,
    create_task_environment,
    robotwin_runtime_context,
    validate_runtime_assets,
)
from jam.data.robotwin import ROBOTWIN_REFERENCE_FPS
from eval.processes import ProcessGroups, interrupt_signals
from eval.provenance import checkpoint_identity
from eval.robotwin.cases import atomic_write_bytes, json_bytes
from eval.robotwin.planner_state import install_model_planner, reset_robot_planners


def _parse_csv(value):
    return [item.strip() for item in str(value or "").split(",") if item.strip()]


def _case_manifest(args):
    path = getattr(args, 'cases', None)
    if not path:
        raise ValueError('RoboTwin evaluation requires --cases')
    from eval.robotwin.cases import load_manifest
    # A worker loads the sealed files itself. The manager never passes an
    # unchecked record cache through serialized command-line options.
    if not hasattr(args, '_validated_cases'):
        args._validated_cases = load_manifest(path, verify_artifacts=False)
    return args._validated_cases


def _case_record(args, task, episode):
    value = _case_manifest(args)
    if episode not in _resolve_selection(args)[1]:
        raise ValueError(f'Case is outside selected episodes: {task}/{episode}')
    for record in value['records']:
        if (record['task'], record['episode_id']) == (task, int(episode)):
            return record
    raise ValueError(f'Missing frozen case: {task}/{episode}')


def _resolve_selection(args):
    value = _case_manifest(args)
    count = getattr(args, 'case_trials', None)
    if getattr(args, 'step_budget', 'reference') != 'reference':
        raise ValueError('RoboTwin model evaluation uses the reference3 budget')
    if count is not None and (type(count) is not int or not 1 <= count <= value['episodes_per_task']):
        raise ValueError('case_trials must be within the accepted case population')
    requested = _parse_csv(args.tasks)
    if requested and requested != value['tasks']:
        raise ValueError('Task selection differs from the frozen case manifest')
    args.tasks = ','.join(value['tasks'])
    episodes = list(range(value['episodes_per_task'] if count is None else count))
    args.episode_ids = ','.join(map(str, episodes))
    return list(value['tasks']), episodes


def _parse_episode_ids(value):
    output = []
    for item in _parse_csv(value):
        if "-" in item:
            lower, upper = item.split("-", 1)
            output.extend(range(int(lower), int(upper) + 1))
        else:
            output.append(int(item))
    if not output or len(output) != len(set(output)):
        raise ValueError(f"Invalid or duplicate episode IDs: {value!r}")
    return output


def _parse_devices(value):
    visible = _parse_csv(os.environ.get("CUDA_VISIBLE_DEVICES"))
    requested = _parse_csv(value)
    if requested == ["cpu"]:
        return ["cpu"]
    if "cpu" in requested:
        raise ValueError("CPU cannot be mixed with CUDA evaluation devices")

    requested_ids = [
        item.split(":", 1)[1] if item.startswith("cuda:") else item
        for item in requested
    ]
    if visible:
        device_count = len(visible)
        if not requested_ids:
            logical_ids = list(range(device_count))
        else:
            try:
                numeric_ids = [int(item) for item in requested_ids]
            except ValueError:
                numeric_ids = []
            if numeric_ids and all(0 <= item < device_count for item in numeric_ids):
                logical_ids = numeric_ids
            elif all(item in visible for item in requested_ids):
                physical_to_local = {
                    physical: index for index, physical in enumerate(visible)
                }
                logical_ids = [physical_to_local[item] for item in requested_ids]
            else:
                raise ValueError(
                    f"Requested CUDA devices {requested_ids} are neither logical "
                    f"ordinals 0..{device_count - 1} nor members of the visible "
                    f"CUDA devices {visible}"
                )
    else:
        try:
            import torch

            device_count = torch.cuda.device_count() if torch.cuda.is_available() else 0
        except Exception:
            device_count = 0
        if device_count <= 0:
            if requested_ids:
                raise ValueError("CUDA devices were requested but CUDA is unavailable")
            return ["cpu"]
        logical_ids = (
            [int(item) for item in requested_ids]
            if requested_ids
            else list(range(device_count))
        )
        if any(item < 0 or item >= device_count for item in logical_ids):
            raise ValueError(
                f"Requested CUDA devices {logical_ids} exceed the available "
                f"logical ordinals 0..{device_count - 1}"
            )

    if len(logical_ids) != len(set(logical_ids)):
        raise ValueError(f"Duplicate logical CUDA devices after mapping: {logical_ids}")
    return [f"cuda:{index}" for index in logical_ids]


def _episode_model_seed(base_seed, task_name, episode_id):
    payload = f"{task_name}:{int(episode_id)}".encode("utf-8")
    task_seed = int.from_bytes(
        hashlib.sha256(payload).digest()[:4],
        byteorder="little",
    )
    return (int(base_seed) + task_seed) % (2**31)


def _seed_episode(base_seed, task_name, episode_id):
    seed = _episode_model_seed(base_seed, task_name, episode_id)
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    return seed


def _episode_video_path(output_dir, task_name, episode_id):
    return (
        Path(output_dir).resolve()
        / str(task_name)
        / f"episode{int(episode_id):02d}_three_view.mp4"
    )


def _write_results(rows, output_dir):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = sorted(
        rows,
        key=lambda row: (str(row["task"]), int(row["episode_id"])),
    )
    atomic_write_bytes(output_dir / "results.json", json_bytes(rows))
    fields = [
        "task",
        "episode_id",
        "seed",
        "case_sha256",
        "instruction",
        "instruction_sha256",
        "suite",
        "model_seed",
        "device",
        "action_space",
        "success",
        "steps",
        "ik_failures",
        "left_ik_failures",
        "right_ik_failures",
        *[f"{arm}_{reason}_failures" for arm in ("left", "right")
          for reason in IKFailureCounter.failure_types],
        "partial_chunks",
        "wall_seconds",
        "native_fps",
        "control_fps",
        "video_fps",
        "observation_target_stride",
        "step_limit",
        "termination_reason",
        "video",
        "attention_video",
        "prediction_video",
        "error",
    ]
    with (output_dir / "results.csv").open(
        "w",
        newline="",
        encoding="utf-8",
    ) as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fields})

    finished = [row for row in rows if not _runtime_error(row)]
    successes = sum(bool(row.get("success")) for row in finished)
    lines = [
        "===== JAM RoboTwin Evaluation Summary =====",
        f"Success: {successes}/{len(finished)} = "
        f"{successes / max(len(finished), 1):.1%}",
        f"Infrastructure errors: {len(rows) - len(finished)}",
    ]
    for task in sorted({row["task"] for row in finished}):
        task_rows = [row for row in finished if row["task"] == task]
        count = sum(bool(row.get("success")) for row in task_rows)
        lines.append(
            f"  {task}: {count}/{len(task_rows)} = "
            f"{count / max(len(task_rows), 1):.1%}"
        )
    (output_dir / "summary.txt").write_text(
        "\n".join(lines) + "\n",
        encoding="utf-8",
    )
    return rows


def _run_episode(policy, args, task_name, episode_id):
    case = _case_record(args, task_name, episode_id)
    environment_seed = case['seed']
    model_seed = _seed_episode(
        args.seed,
        task_name,
        episode_id,
    )
    instruction = case['instruction']
    video_path = _episode_video_path(
        args.output_dir,
        task_name,
        episode_id,
    )
    video_fps = (getattr(policy, "video_fps", policy.settings.native_fps)
                 if args.video_fps is None else args.video_fps)
    recorder = None
    task_env = None
    ik_counter = None
    started = time.perf_counter()
    budget = getattr(args, 'step_budget', 'reference')
    row = {
        "task": task_name,
        "episode_id": int(episode_id),
        "seed": int(environment_seed),
        "model_seed": int(model_seed),
        "step_budget": budget,
        "device": str(args.device),
        "action_space": str(policy.action_space),
        "native_fps": float(policy.settings.native_fps),
        "control_fps": float(policy.settings.control_fps),
        "observation_clock": "target_progress",
        "model_time_semantics": "demonstration_progress",
        "video_clock": "target_progress",
        "video_fps": float(video_fps),
        "observation_target_stride": int(getattr(policy, "observation_capture_stride",
            round(policy.settings.control_fps/policy.settings.native_fps))),
        "success": False,
        "termination_reason": "execution_error",
        "steps": 0,
        "ik_failures": 0,
        "left_ik_failures": 0,
        "right_ik_failures": 0,
        **{f"{arm}_{reason}_failures": 0 for arm in ("left", "right")
           for reason in IKFailureCounter.failure_types},
        "partial_chunks": 0,
        "video": "" if args.no_video else str(video_path),
        "error": "",
    }
    row.update(case_sha256=case['case_sha256'], instruction=instruction,
               instruction_sha256=case['instruction_sha256'], suite=_case_manifest(args)['suite'],
               case_set_sha256=_case_manifest(args)['case_set_sha256'])
    policy.chunk_diagnostics = None
    try:
        policy.reset()
    except Exception as error:
        row.update(error=repr(error), wall_seconds=float(time.perf_counter()-started))
        return row
    from eval.robotwin.chunk_diagnostics import ChunkExecutionDiagnostics
    chunk_log = video_path.with_name(f"episode{int(episode_id):02d}_chunks.jsonl")
    try:
        policy.chunk_diagnostics = ChunkExecutionDiagnostics(chunk_log, reference_fps=policy.settings.control_fps)
        row["chunk_diagnostics"] = str(chunk_log)
    except Exception as error:
        policy.chunk_diagnostics = None
        row["chunk_diagnostics_error"] = repr(error)
        print(f"[chunk-monitor] could not open {chunk_log}: {error}", flush=True)
    diagnostics = None
    if getattr(args, "save_attn_video", False) or getattr(args, "save_prediction_video", False):
        from eval.robotwin.visualization import RoboTwinDiagnosticVideo
        diagnostics = RoboTwinDiagnosticVideo(
            video_path.with_name(f"episode{int(episode_id):02d}"),
            fps=policy.settings.native_fps, attention=args.save_attn_video,
            prediction=args.save_prediction_video)
        policy.visualizer = diagnostics
        row.update(diagnostics.paths)
    try:
        if not args.no_video:
            recorder = ThreeViewVideoWriter(video_path, fps=video_fps)
        install_model_planner()
        task_env, task_args = create_task_environment(
            task_name,
            planner_backend="curobo",
            task_config=_case_manifest(args)['suite'],
        )
        from eval.robotwin.site_runtime import install_candidate_order, verify_scene_objects

        order = _case_manifest(args)['runtime_identity']['native_model_id_order']
        install_candidate_order(task_name, order)
        task_env.setup_demo(
            now_ep_num=int(episode_id),
            seed=int(environment_seed),
            is_test=True,
            **task_args,
        )
        row['scene_identity'] = verify_scene_objects(task_env, case)
        row['planner_reset'] = reset_robot_planners(task_env.robot)
        ratio = policy.settings.control_fps / ROBOTWIN_REFERENCE_FPS
        task_env.step_lim = int(np.ceil(int(task_env.step_lim) * ratio))
        row["step_limit_reference_seconds"] = task_env.step_lim / policy.settings.control_fps
        row["step_limit"] = int(task_env.step_lim)
        try:
            task_env.check_success()
        except Exception as exc:
            raise RuntimeError(
                f"{task_name} check_success() is invalid immediately after "
                "setup_demo()"
            ) from exc
        align_wrist_camera_rendering(task_env)
        task_env.set_instruction(instruction)
        if hasattr(policy, "initialize_command_reference"):
            policy.initialize_command_reference(task_env)
        policy.set_instruction(instruction)

        observation = task_env.get_obs()
        if recorder is not None:
            recorder.append(observation)
        policy.update_observation(observation)

        def record_step(step_observation):
            if recorder is not None:
                recorder.append(step_observation)

        if policy.action_space != "ee_pose":
            raise ValueError("MotionGen evaluation requires absolute EE pose targets")
        termination = "step_limit"
        with IKFailureCounter(task_env.robot) as ik_counter:
            while task_env.take_action_cnt < task_env.step_lim:
                before = task_env.take_action_cnt
                executed = policy.execute_chunk(task_env, on_step=record_step)
                if executed < policy.replan_steps:
                    row["partial_chunks"] += 1
                if task_env.eval_success or task_env.check_success():
                    task_env.eval_success = True
                    break
                if task_env.take_action_cnt == before:
                    raise RuntimeError("Native MotionGen did not attempt any target")

        row.update({
            "success": bool(
                task_env.eval_success or task_env.check_success()
            ),
            "steps": int(task_env.take_action_cnt),
            "termination_reason": ("success" if task_env.eval_success else termination),
        })
    except Exception as exc:
        row["error"] = repr(exc)
        if args.fail_fast:
            raise
    finally:
        def finalize(action):
            try:
                action()
            except Exception as error:
                row['error'] = '; '.join(filter(None, (row['error'], repr(error))))
                row.update(success=False, termination_reason='execution_error')
        if ik_counter is not None:
            finalize(lambda: row.update(ik_counter.as_dict()))
        finalize(lambda: row.update(policy.execution_stats()))
        if case is not None and row.get('policy_session_error'):
            detail = f"policy_session_error: {row['policy_session_error']}"
            row['error'] = '; '.join(filter(None, (row['error'], detail)))
            row.update(success=False, termination_reason='execution_error')
        if task_env is not None:
            # Native setup_scene runs before take_action_cnt is initialized.
            # Preserve known progress and still attempt every cleanup if setup
            # fails, or if reading a partially initialized counter itself fails.
            finalize(lambda: row.update(steps=int(getattr(task_env, 'take_action_cnt', row['steps']))))
        if recorder is not None:
            finalize(recorder.close)
        if diagnostics is not None:
            finalize(diagnostics.close)
            policy.visualizer = None
        if policy.chunk_diagnostics is not None:
            try:
                policy.chunk_diagnostics.close()
            except Exception as error:
                row["chunk_diagnostics_error"] = repr(error)
                print(f"[chunk-monitor] close failed: {error}", flush=True)
            policy.chunk_diagnostics = None
        if task_env is not None:
            finalize(lambda: task_env.close_env(clear_cache=True))
        row["wall_seconds"] = float(time.perf_counter() - started)
    return row


def _runtime_error(row):
    return bool(row.get('error') or row.get('policy_session_error')
                or row.get('termination_reason') == 'execution_error')


def _resume_rows(args, task_name):
    """Recover completed episodes, including genuine policy failures."""
    if not getattr(args, 'resume', False):
        return []
    from eval.robotwin.case_eval import validate_results

    task_dir = Path(args.output_dir) / task_name
    path = task_dir / 'results.json'
    value = _case_manifest(args)
    subset = dict(value, tasks=[task_name], records=[r for r in value['records'] if r['task'] == task_name])
    options = dict(episode_ids=_resolve_selection(args)[1], require_complete=False,
                   allow_runtime_errors=True, step_budget=args.step_budget)
    rows = validate_results(json.loads(path.read_text()) if path.is_file() else [], subset, **options)
    recovered = {row['episode_id']: row for row in rows if not _runtime_error(row)}
    # RoboScope can finish writing a terminal before the manager consumes its
    # queue result. The on-disk terminal is also a resume boundary.
    for path in (task_dir / 'terminals').glob('episode*.json'):
        if not path.stem.removeprefix('episode').isdigit():
            continue
        row, = validate_results([json.loads(path.read_text())], subset, **options)
        episode = row['episode_id']
        if not _runtime_error(row):
            if episode in recovered and row != recovered[episode]:
                raise ValueError(f'Conflicting completed episode records for {task_name}/{episode}')
            recovered[episode] = row
    return [row for _, row in sorted(recovered.items())]


def run_worker(args):
    _resolve_selection(args)
    task_name = str(args.worker_task)
    rows = _resume_rows(args, task_name)
    completed = {int(row['episode_id']) for row in rows}
    remaining = [episode for episode in _parse_episode_ids(args.episode_ids)
                 if episode not in completed]
    if getattr(args, 'resume', False):
        print(f'[resume] {task_name}: retain {len(rows)}, run {len(remaining)}', flush=True)
    if not remaining:
        _write_results(rows, Path(args.output_dir) / task_name)
        return rows
    ensure_render_process_environment()
    args.output_dir = str(Path(args.output_dir).resolve())
    task_dir = Path(args.output_dir) / task_name
    task_dir.mkdir(parents=True, exist_ok=True)
    if getattr(args, "manager_preflight", False):
        shared_path = Path(args.output_dir) / "render_preflight.json"
        shared = json.loads(shared_path.read_text(encoding="utf-8"))
        try:
            preflight_device = getattr(args, 'manager_device', None) or args.device
            preflight = shared["devices"][str(preflight_device)]
        except KeyError as exc:
            raise RuntimeError(
                f"Manager preflight does not cover {preflight_device}: {shared_path}"
            ) from exc
    else:
        preflight = run_render_preflight(
            python_executable=sys.executable,
            render_device=args.device,
        )
    (task_dir / "render_preflight.json").write_text(
        json.dumps(preflight, indent=2) + "\n",
        encoding="utf-8",
    )

    if str(args.device).startswith("cuda:"):
        import torch

        torch.cuda.set_device(int(str(args.device).split(":", 1)[1]))
        configure_sapien_render_device(args.device)

    from eval.robotwin.policy.JAM.deploy_policy import get_model

    policy = get_model(vars(args))
    with robotwin_runtime_context():
        for episode_id in remaining:
            rows.append(
                _run_episode(
                    policy,
                    args,
                    task_name,
                    episode_id,
                )
            )
            _write_results(rows, task_dir)
            successes = sum(bool(row["success"]) for row in rows)
            print(f"[result] {task_name} ep={episode_id} success={rows[-1]['success']} "
                  f"SR={successes}/{len(rows)} ({successes/len(rows):.1%}) "
                  f"error={rows[-1]['error'] or '-'}", flush=True)
    return rows


def _worker_command(args, task_name, device):
    curobo_device = curobo_worker_environment(device)["CUDA_VISIBLE_DEVICES"]
    command = [
        sys.executable,
        "-u",
        str(Path(__file__).resolve()),
        "--worker_task",
        str(task_name),
        "--jam_ckpt",
        str(Path(args.jam_ckpt).expanduser().resolve()),
        "--episode_ids",
        str(args.episode_ids),
        "--output_dir",
        str(Path(args.output_dir).expanduser().resolve()),
        "--device",
        "cuda:0" if curobo_device is not None else str(device),
        "--manager_device",
        str(device),
        "--amp",
        str(args.amp),
        "--seed",
        str(args.seed),
        "--manager_preflight",
    ]
    if args.replan_steps is not None:
        command.extend(["--replan_steps", str(args.replan_steps)])
    if args.video_fps is not None:
        command.extend(["--video_fps", str(args.video_fps)])
    if getattr(args, "plan_horizon", None) is not None:
        command.extend(["--plan_horizon", str(args.plan_horizon)])
    command += ["--context_frames", str(args.context_frames)]
    command += ['--step_budget', getattr(args, 'step_budget', 'reference')]
    command += ['--cases', str(Path(args.cases).resolve())]
    if getattr(args, 'case_trials', None) is not None:
        command += ['--case_trials', str(args.case_trials)]
    for name in ("img_size", "source_name"):
        value = getattr(args, name, None)
        if value is not None:
            command += [f"--{name}", str(value)]
    if args.no_video:
        command.append("--no_video")
    for flag in ("save_attn_video", "save_prediction_video"):
        if getattr(args, flag, False):
            command.append(f"--{flag}")
    command.append("--use_ema" if args.use_ema else "--no_ema")
    if args.fail_fast:
        command.append("--fail_fast")
    if getattr(args, 'resume', False):
        command.append('--resume')
    if curobo_device is not None:
        command = ["env", f"CUDA_VISIBLE_DEVICES={curobo_device}", *command]
    return command


def _prepare_output(args, tasks):
    output_dir = Path(args.output_dir).resolve()
    if getattr(args, 'resume', False):
        if args.overwrite_output:
            raise ValueError('Resume cannot overwrite existing evaluation outputs')
        for task in tasks:
            _resume_rows(args, task)
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir
    targets = [
        output_dir / "results.json",
        output_dir / "results.csv",
        output_dir / "summary.txt",
        output_dir / "eval_manifest.json",
        output_dir / "render_preflight.json",
        output_dir / "logs",
        output_dir / "roboscope",
        *(output_dir / task for task in tasks),
    ]
    stale = [path for path in targets if path.exists()]
    if stale and not args.overwrite_output:
        raise FileExistsError(
            f"{output_dir} contains previous outputs; pass --overwrite_output "
            "to replace only this evaluation's task/result files"
        )
    for path in stale:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink()
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir


def _run_manager_preflight(devices, output_dir):
    payload = {"devices": {}}
    for index, device in enumerate(devices):
        print(f"[preflight] validating {device}")
        payload["devices"][device] = run_render_preflight(
            python_executable=sys.executable,
            render_device=device,
            check_vulkan=index == 0,
        )
    path = Path(output_dir) / "render_preflight.json"
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def _write_manifest(args, tasks, episode_ids, devices, output_dir):
    from importlib.metadata import PackageNotFoundError, version
    import torch
    from jam.inference import InferenceSettings

    # Read checkpoint configuration without constructing encoders or touching CUDA.
    payload = torch.load(args.jam_ckpt, map_location="cpu", mmap=True, weights_only=False)
    settings = InferenceSettings.from_config(
        payload["jam_config"], "robotwin", source_name=args.source_name,
        context_frames=args.context_frames or None)
    plan_horizon = settings.action_horizon if args.plan_horizon is None else args.plan_horizon
    if args.replan_steps is None:
        args.replan_steps = int(payload['jam_config']['action_history']['replan_steps'])
    replan_steps = plan_horizon if args.replan_steps is None else args.replan_steps
    capture = round(settings.control_fps/settings.native_fps)
    if getattr(args, "eval_backend", "native") == "roboscope":
        from math import gcd
        capture *= gcd(replan_steps//capture, settings.observation_stride)
    video_fps = settings.control_fps/capture if args.video_fps is None else args.video_fps

    packages = {}
    for name in ("sapien", "scipy", "numpy", "mplib", "gymnasium", "torch", "warp-lang", "roboscope-kit"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None  # MPlib-only evaluation does not require Warp.

    jobs = []
    for task_name in tasks:
        for episode_id in episode_ids:
            jobs.append({
                "task": task_name,
                "episode_id": int(episode_id),
                "environment_seed": int(
                    _case_record(args, task_name, episode_id)['seed']
                ),
                "model_seed": int(
                    _episode_model_seed(
                        args.seed,
                        task_name,
                        episode_id,
                    )
                ),
            })
    manifest = {
        "python_executable": sys.executable,
        "runtime_packages": packages,
        "jam_ckpt": str(Path(args.jam_ckpt).resolve()),
        "checkpoint_identity": (getattr(args, "_checkpoint_identity", None)
                                or checkpoint_identity(args.jam_ckpt)),
        "amp": str(args.amp),
        "img_size": args.img_size,
        "instruction_source": "qualified_cases",
        "tasks": list(tasks),
        "episode_ids": list(episode_ids),
        "devices": list(devices),
        "tasks_per_gpu": int(args.tasks_per_gpu),
        "base_model_seed": int(args.seed),
        "planner_backend": "curobo",
        "ee_controller": "motiongen",
        "observation_clock": "target_progress",
        "model_time_semantics": "demonstration_progress",
        "video_clock": "target_progress",
        "replan_steps": int(replan_steps),
        "command_reference": "world_pose",
        "plan_horizon": int(plan_horizon),
        "action_horizon": int(settings.action_horizon),
        "prediction_horizon": int(settings.policy_horizon),
        "chunk_seconds": None,
        "chunk_reference_seconds": float(replan_steps / settings.control_fps),
        "action_horizon_seconds": float(settings.action_horizon / settings.control_fps),
        "policy_horizon_seconds": float(settings.policy_horizon / settings.native_fps),
        "context_frames": int(settings.context_frames),
        "history_span_seconds": float((settings.context_frames - 1) * settings.future_dt),
        "source_name": args.source_name,
        "reference_fps": float(settings.reference_fps),
        "native_fps": float(settings.native_fps),
        "control_fps": float(settings.control_fps),
        "observation_stride": int(settings.observation_stride),
        "observation_dt": float(settings.future_dt),
        "video_fps": float(video_fps),
        "observation_target_stride": int(capture),
        "task_step_limit_reference_fps": float(ROBOTWIN_REFERENCE_FPS),
        "use_ema": bool(args.use_ema),
        'step_budget': getattr(args, 'step_budget', 'reference'),
        'case_set_sha256': _case_manifest(args)['case_set_sha256'],
        "jobs": jobs,
    }
    (output_dir / "eval_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


def _merge_outputs(output_dir, tasks):
    rows = []
    missing = []
    for task_name in tasks:
        path = Path(output_dir) / task_name / "results.json"
        if not path.exists():
            missing.append(str(path))
            continue
        rows.extend(json.loads(path.read_text(encoding="utf-8")))
    if missing:
        raise RuntimeError(
            "Missing RoboTwin worker outputs:\n" + "\n".join(missing)
        )
    return _write_results(rows, output_dir)


def run_manager(args):
    with interrupt_signals():
        return _run_manager(args)


def _run_manager(args):
    tasks, episode_ids = _resolve_selection(args)
    validate_runtime_assets()
    if len(tasks) != len(set(tasks)):
        raise ValueError(f"Duplicate RoboTwin tasks: {tasks}")
    devices = _parse_devices(args.eval_devices)
    tasks_per_gpu = max(1, int(args.tasks_per_gpu))
    max_active = len(devices) * tasks_per_gpu
    print(
        f"[plan] tasks={tasks} episodes={episode_ids} devices={devices} "
        f"max_active={max_active}"
    )
    if args.dry_run:
        for index, task_name in enumerate(tasks):
            device = devices[index % len(devices)]
            print(" ".join(_worker_command(args, task_name, device)))
        return []

    output_dir = _prepare_output(args, tasks)
    if getattr(args, "write_manifest", False):
        _write_manifest(args, tasks, episode_ids, devices, output_dir)
    _run_manager_preflight(devices, output_dir)
    log_dir = output_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    pending = [task for task in tasks if len(_resume_rows(args, task)) < len(episode_ids)]
    active = {}
    groups = ProcessGroups()
    failed = []
    completed = len(tasks) - len(pending)
    last_progress, reported_rows = 0., -1
    try:
        while pending or active:
            while pending and len(active) < max_active:
                loads = {device: 0 for device in devices}
                for item in active.values():
                    loads[item["device"]] += 1
                available = [
                    device
                    for device in devices
                    if loads[device] < tasks_per_gpu
                ]
                if not available:
                    break
                device = min(available, key=lambda item: loads[item])
                task_name = pending.pop(0)
                log_path = log_dir / f"{task_name}.log"
                log_file = log_path.open("a" if args.resume else "w", encoding="utf-8")
                try:
                    process = groups.start(
                        _worker_command(args, task_name, device),
                        cwd=str(PROJECT_ROOT),
                        stdout=log_file,
                        stderr=subprocess.STDOUT,
                    )
                except BaseException:
                    log_file.close()
                    raise
                active[process.pid] = {
                    "process": process,
                    "task": task_name,
                    "device": device,
                    "log_file": log_file,
                    "log_path": log_path,
                }
                print(f"[start] {task_name} on {device} pid={process.pid}")

            time.sleep(1.0)
            if time.monotonic()-last_progress >= 15.:
                progress = []
                for task_name in tasks:
                    path = output_dir/task_name/"results.json"
                    try:
                        progress.extend(json.loads(path.read_text(encoding="utf-8")))
                    except (FileNotFoundError, json.JSONDecodeError):
                        continue
                if len(progress) != reported_rows:
                    finished = [row for row in progress if not _runtime_error(row)]
                    good = sum(bool(row["success"]) for row in finished)
                    errors = len(progress) - len(finished)
                    print(f"[progress] {len(finished)}/{len(tasks)*len(episode_ids)} episodes "
                          f"SR={good}/{len(finished)} ({good/max(1,len(finished)):.1%}) "
                          f"errors={errors}", flush=True)
                    reported_rows = len(progress)
                last_progress = time.monotonic()
            for process_id, item in list(active.items()):
                return_code = item["process"].poll()
                if return_code is None:
                    continue
                groups.stop([item["process"]])
                item["log_file"].close()
                active.pop(process_id)
                completed += 1
                if return_code != 0:
                    failed.append(
                        (
                            item["task"],
                            return_code,
                            str(item["log_path"]),
                        )
                    )
                    print(
                        f"[failed] {item['task']} rc={return_code} "
                        f"log={item['log_path']}"
                    )
                else:
                    print(
                        f"[done] {item['task']} on {item['device']} "
                        f"({completed}/{len(tasks)})"
                    )
        if failed:
            details = "\n".join(
                f"{task}: rc={code}, log={path}"
                for task, code, path in failed
            )
            raise RuntimeError(
                f"{len(failed)} RoboTwin worker(s) failed:\n{details}"
            )
    finally:
        try:
            groups.stop()
        finally:
            for item in active.values():
                item["log_file"].close()

    rows = _merge_outputs(output_dir, tasks)
    from eval.robotwin.case_eval import validate_results
    validate_results(rows, _case_manifest(args), episode_ids=episode_ids)
    print((output_dir / "summary.txt").read_text(encoding="utf-8"))
    return rows


def build_parser():
    parser = argparse.ArgumentParser()
    parser.add_argument("--jam_ckpt", required=True)
    parser.add_argument(
        "--tasks",
        default=None,
        help="Tasks declared by the case manifest; defaults to its full population.",
    )
    parser.add_argument("--episode_ids", default="0")
    parser.add_argument('--cases', required=True, help='Expert-qualified RoboTwin case manifest')
    parser.add_argument('--case_trials', type=int, default=None,
                        help='Evaluate the first N accepted episodes per task; requires --cases')
    parser.add_argument('--step_budget', choices=('reference',), default='reference',
                        help='Reference-time budget: 3x native target count at 50 Hz.')
    parser.add_argument("--output_dir", required=True)
    parser.add_argument(
        "--eval_devices",
        default=None,
        help=(
            "Comma-separated logical CUDA ordinals (for eight visible GPUs: "
            "0,1,2,3,4,5,6,7). Physical IDs from CUDA_VISIBLE_DEVICES are also "
            "accepted and mapped to worker-local ordinals."
        ),
    )
    parser.add_argument("--tasks_per_gpu", type=int, choices=range(1, 11), default=2)
    parser.add_argument("--eval_backend", choices=("roboscope", "native"), default="roboscope",
                        help="RoboScope shares one model per GPU and queues individual episodes.")
    parser.add_argument("--roboscope_root", default=os.environ.get("JAM_ROBOSCOPE_ROOT",
                        str(PROJECT_ROOT/"third_party/RoboScope-Kit")),
                        help="Pinned RoboScope-Kit checkout for upstream Engine/planner reuse.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--amp", choices=["off", "bf16", "fp16"], default="off")
    parser.add_argument("--img_size", type=int, default=None)
    parser.add_argument("--context_frames", type=int, default=0)
    parser.add_argument("--plan_horizon", type=int, default=None,
                        help="Actions to plan; defaults to the checkpoint action horizon.")
    parser.add_argument(
        "--replan_steps",
        type=int,
        default=None,
        help=(
            "Execute this many targets before replanning; defaults to the full "
            "planned horizon. Real observations are retained within every chunk."
        ),
    )
    parser.add_argument(
        "--video_fps",
        type=float,
        default=None,
        help="Playback FPS; defaults to target FPS divided by the capture interval.",
    )
    parser.add_argument("--no_video", action="store_true")
    parser.add_argument("--save_attn_video", action="store_true",
                        help="Also save encoder CLS attention on the actual observation forward.")
    parser.add_argument("--save_prediction_video", action="store_true",
                        help="Also decode observed z and three private text-only latent forecasts.")
    ema_group = parser.add_mutually_exclusive_group()
    ema_group.add_argument("--use_ema", action="store_true",
                           help="Opt into EMA weights instead of online validation weights.")
    ema_group.add_argument("--no_ema", action="store_false", dest="use_ema")
    parser.set_defaults(use_ema=False)
    parser.add_argument("--fail_fast", action="store_true")
    output_group = parser.add_mutually_exclusive_group()
    output_group.add_argument("--overwrite_output", action="store_true")
    output_group.add_argument('--resume', action='store_true',
                              help='Continue the same checkpoint/settings; retain completed episodes.')
    parser.add_argument("--write_manifest", action="store_true",
                        help="Optionally save checkpoint and runtime provenance metadata.")
    parser.add_argument("--dry_run", action="store_true")
    parser.add_argument("--worker_task", default=None, help=argparse.SUPPRESS)
    parser.add_argument("--manager_device", default=None, help=argparse.SUPPRESS)
    parser.add_argument(
        "--manager_preflight",
        action="store_true",
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--source_name", default=None)
    return parser


def main():
    args = build_parser().parse_args()
    with interrupt_signals():
        if args.worker_task:
            run_worker(args)
        elif args.eval_backend == "roboscope":
            from eval.robotwin.roboscope import run
            run(args)
        else:
            run_manager(args)


if __name__ == "__main__":
    main()
