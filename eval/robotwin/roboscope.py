"""Episode-queued RoboTwin evaluation using the upstream RoboScope runtime."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import importlib.util
import json
import os
from pathlib import Path
import sys
import time

from roboscope_kit import BenchmarkName, PolicyClient
from roboscope_kit.runtime.benchmark import EvaluationRecord, WorkItem, WorkResult, WorkerLoop
from roboscope_kit.runtime.benchmark.adapters import ProcessSpec
from roboscope_kit.runtime.benchmark.orchestrator import (
    RuntimeConfig, aggregate_standard_results,
)
from roboscope_kit.runtime.benchmark.policy_process import PolicyProcessAdapter

from eval.processes import interrupt_signals
from eval.roboscope_runtime import run_owned_runtime
from eval.robotwin import eval_manager as native
from eval.robotwin.roboscope_policy import (
    REPRESENTATION, RemotePolicy, benchmark_spec, capture_stride,
)
from jam.inference import InferenceSettings

UPSTREAM_COMMIT = "5f79ce2d1d186883039013ce977719db3f6792d5"


def upstream_launcher(root):
    path = Path(root)/"benchmarks/robotwin/roboscope_robotwin_launcher.py"
    if not path.is_file():
        raise FileNotFoundError(f"Missing {path}; clone RoboScope-Kit at {UPSTREAM_COMMIT}. "
                                "See docs/evaluation.md for setup.")
    return path


def install_shared_render_engine(root=None):
    """Reuse the pinned renderer without changing physics or control execution."""
    root = root or Path(__file__).resolve().parents[2]/'third_party/RoboScope-Kit'
    from sapien.render import set_global_config
    set_global_config(max_num_materials=50000, max_num_textures=50000)
    spec = importlib.util.spec_from_file_location("jam_roboscope_runtime", upstream_launcher(root))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.install_shared_engine()
    return module


def install_runtime_reuse(root):
    """Use upstream EE-safe installers, not its joint-only fast-control path."""
    from eval.robotwin import runtime
    runtime._configure_planner_backend("curobo")
    module = install_shared_render_engine(root)
    module.install_ee_eval_planner()
    module.install_shared_curobo_planner()


class JAMBenchmarkAdapter:
    def __init__(self, args, tasks, episodes, completed=()):
        self.args, self.tasks, self.episodes = args, tasks, episodes
        completed = set(completed)
        self.items = []
        # Interleave task identities, with one independently schedulable episode.
        for episode in episodes:
            for task in tasks:
                if (task, episode) not in completed:
                    name = f"{task}-{episode:02d}"
                    self.items.append(WorkItem(len(self.items), name, name,
                        {"task": task, "episode_id": episode}))

    def work_items(self):
        return self.items

    def worker_process(self, context):
        env = dict(CUDA_VISIBLE_DEVICES=context.gpu_device, OMP_NUM_THREADS="4",
                   MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1", PYTHONPATH=str(native.PROJECT_ROOT))
        command = (sys.executable, "-u", "-m", "eval.robotwin.roboscope",
            "--worker_id", str(context.worker_id), "--socket", str(context.replica_socket),
            "--queue", str(context.queue_dir), "--state", str(context.state_dir),
            "--options", str(Path(self.args.output_dir)/"roboscope/options.json"))
        return ProcessSpec(command, cwd=native.PROJECT_ROOT, env=env)

    def aggregate(self, results):
        return aggregate_standard_results(results, len(self.items))

    def metadata(self):
        return {"adapter": type(self).__name__, "full_episodes": True,
                "controller": "native_motiongen", "action_representation": REPRESENTATION,
                "upstream_commit": UPSTREAM_COMMIT}


def _case_terminal(args, task, episode, evaluate):
    """A returned terminal outcome is immutable even if Kit reclaims a queue item.

    Infrastructure exits before a terminal row may use Kit's bounded same-item
    recovery. A policy failure or caught runtime error is recorded once and can
    never be retried to select a successful policy outcome.
    """
    from eval.robotwin.cases import atomic_write_bytes, json_bytes
    from eval.robotwin.case_eval import validate_results
    path = Path(args.output_dir)/task/'terminals'/f'episode{episode}.json'
    value = native._case_manifest(args)
    episodes = native._resolve_selection(args)[1]
    if episode not in episodes:
        raise ValueError(f'Case is outside selected episodes: {task}/{episode}')
    if path.exists():
        row = json.loads(path.read_text())
        validate_results([row], value, episode_ids=episodes, require_complete=False, allow_runtime_errors=True)
        return row
    row = evaluate()
    validate_results([row], value, episode_ids=episodes, require_complete=False, allow_runtime_errors=True)
    atomic_write_bytes(path, json_bytes(row))
    return row


def run_worker(args):
    from eval.robotwin import runtime
    import torch

    options = json.loads(args.options.read_text())
    eval_args = argparse.Namespace(**options["args"])
    native._resolve_selection(eval_args)
    native.ensure_render_process_environment()
    torch.set_num_threads(4)
    runtime.configure_sapien_render_device("cuda:0")
    eval_args.device = f"cuda:{os.environ['CUDA_VISIBLE_DEVICES']}"
    settings = InferenceSettings(**options["settings"])
    with PolicyClient(args.socket, timeout_s=600) as client, runtime.robotwin_runtime_context():
        install_runtime_reuse(eval_args.roboscope_root)
        policy = RemotePolicy(client, settings, plan_horizon=options["plan_horizon"],
                              replan_steps=options["replan_steps"])

        def evaluate(item):
            task, episode = item.payload["task"], item.payload["episode_id"]
            row = _case_terminal(eval_args, task, episode,
                                 lambda: native._run_episode(policy, eval_args, task, episode))
            print(f"[result] {task} ep={episode:02d} success={row['success']} "
                  f"steps={row['steps']} seconds={row['wall_seconds']:.2f} "
                  f"error={row['error'] or '-'}", flush=True)
            record = EvaluationRecord(f"{task}:{episode}", row["success"], row["steps"],
                                      row["wall_seconds"], {"row": row})
            return WorkResult(item.item_id, item.group_id, args.worker_id, (record,))

        WorkerLoop(worker_id=args.worker_id, queue_dir=args.queue, state_dir=args.state).run(evaluate)


def run(args):
    with interrupt_signals():
        return _run(args)


def _run(args):
    import torch

    if args.save_attn_video or args.save_prediction_video:
        raise ValueError("Attention/forecast diagnostics use --eval_backend native; "
                         "RoboScope saves ordinary three-view videos.")
    tasks, episodes = native._resolve_selection(args)
    native.validate_runtime_assets()
    value = native._case_manifest(args)
    suite = value['suite']
    upstream_launcher(args.roboscope_root)
    args.jam_ckpt = str(Path(args.jam_ckpt).expanduser().resolve())
    args.output_dir = str(Path(args.output_dir).expanduser().resolve())
    # mmap reads the embedded contract once without materializing optimizer weights.
    payload = torch.load(args.jam_ckpt, map_location="cpu", weights_only=False, mmap=True)
    settings = InferenceSettings.from_config(payload["jam_config"], "robotwin",
        source_name=args.source_name, context_frames=args.context_frames or None)
    if args.replan_steps is None:
        args.replan_steps = int(payload['jam_config']['action_history']['replan_steps'])
    del payload
    horizon = settings.action_horizon if args.plan_horizon is None else args.plan_horizon
    replan = horizon if args.replan_steps is None else args.replan_steps
    if not 1 <= replan <= horizon <= settings.action_horizon:
        raise ValueError("Require 1 <= replan_steps <= plan_horizon <= checkpoint horizon")
    stride = capture_stride(settings, replan)
    if horizon != 24 or replan != 24 or stride != 6:
        raise ValueError("command_delta requires H=24, execute=24, RGB stride=6")
    if len(tasks) != len(set(tasks)):
        raise ValueError("Duplicate tasks")
    devices = native._parse_devices(args.eval_devices)
    if "cpu" in devices:
        raise ValueError("RoboTwin MotionGen requires CUDA")
    physical = tuple(native.curobo_worker_environment(device)["CUDA_VISIBLE_DEVICES"] for device in devices)
    print(f"[plan] RoboScope: {len(tasks)} tasks × {len(episodes)} trials = "
          f"{len(tasks)*len(episodes)} full episodes; {len(devices)} model replicas, "
          f"{len(devices)*args.tasks_per_gpu} simulator workers", flush=True)
    print(f"[contract] EMA={args.use_ema}, amp={args.amp}, MotionGen world XYZ/wxyz, "
          f"plan={horizon}, replan={replan}, capture={stride} targets, "
          f"video={'off' if args.no_video else str(args.video_fps or settings.control_fps/stride)+' FPS'}; "
          f"step budget={args.step_budget}", flush=True)
    if args.dry_run:
        return []

    started = time.perf_counter()
    output = native._prepare_output(args, tasks)
    resumed = [row for task in tasks for row in native._resume_rows(args, task)]
    completed = {(row["task"], row["episode_id"]) for row in resumed}
    adapter = JAMBenchmarkAdapter(args, tasks, episodes, completed)
    if not adapter.items:
        from eval.robotwin.case_eval import validate_results
        validate_results(resumed, value, episode_ids=episodes)
        return native._write_results(resumed, output)
    if args.resume:
        for item in adapter.items:
            task, episode = item.payload["task"], item.payload["episode_id"]
            path = output/task/'terminals'/f'episode{episode}.json'
            if path.is_file():
                # A pending item may have an infrastructure error from the
                # previous attempt. Keep the evidence and try the same case.
                path.replace(path.with_name(f'{path.stem}.error-{time.time_ns()}.json'))
    if args.write_manifest:
        native._write_manifest(args, tasks, episodes, devices, output)
    native._run_manager_preflight(devices, output)
    work_dir = output/"roboscope"
    work_dir.mkdir(exist_ok=True)
    (work_dir/"options.json").write_text(json.dumps({"args": {k: v for k, v in vars(args).items() if not k.startswith('_')},
        "settings": asdict(settings), "plan_horizon": horizon, "replan_steps": replan}, indent=2)+"\n")
    policy_keys = ("amp", "use_ema", "source_name", "img_size", "context_frames",
                   "plan_horizon", "replan_steps")
    inference = PolicyProcessAdapter(
        command=(sys.executable, "-u", "-m", "eval.robotwin.roboscope_policy"),
        checkpoint_path=args.jam_ckpt, benchmark=BenchmarkName.ROBOTWIN, suite=suite,
        benchmark_spec=benchmark_spec(suite=suite), cwd=native.PROJECT_ROOT,
        env={"OMP_NUM_THREADS": "4", "MKL_NUM_THREADS": "4", "OPENBLAS_NUM_THREADS": "1",
             'PYTHONPATH': str(native.PROJECT_ROOT)},
        session_metadata={"policy_args": {key: getattr(args, key) for key in policy_keys}, "suite": suite},
        load_timeout_s=600,
    )
    if value is not None:
        # The SDK clears events/queue files at startup. Keep every previous
        # recovery run and its logs intact across wrapper resume.
        attempt = 0
        while (work_dir/f'attempt-{attempt:03d}').exists():
            attempt += 1
        work_dir = work_dir/f'attempt-{attempt:03d}'
        work_dir.mkdir()
    config = RuntimeConfig(output_dir=work_dir, gpu_devices=physical,
        replicas=len(devices), concurrency=len(devices)*args.tasks_per_gpu)
    previous = set(completed)
    all_rows = list(resumed)

    def progress(summary, results):
        nonlocal all_rows
        all_rows = resumed + [record.metadata["row"] for result in results for record in result.records]
        native._write_results(all_rows, output)
        # The manager alone writes task aggregates: no parallel read/modify/write.
        for task in tasks:
            rows = [row for row in all_rows if row["task"] == task]
            if rows:
                native._write_results(rows, output/task)
        for row in all_rows:
            key = (row["task"], row["episode_id"])
            if key not in previous:
                finished = [r for r in all_rows if r["task"] == row["task"] and not native._runtime_error(r)]
                count = sum(bool(r["success"]) for r in finished)
                total = len(finished)
                print(f"[result] {row['task']} ep={row['episode_id']:02d} "
                      f"success={row['success']} SR={count}/{total} "
                      f"wall={row['wall_seconds']:.1f}s error={row['error'] or '-'}", flush=True)
                previous.add(key)
        elapsed = time.perf_counter()-started
        finished = [row for row in all_rows if not native._runtime_error(row)]
        good = sum(bool(row["success"]) for row in finished)
        print(f"[progress] {len(finished)}/{len(tasks)*len(episodes)} episodes "
              f"SR={good}/{len(finished)} ({good/max(1,len(finished)):.1%}) "
              f"errors={len(all_rows)-len(finished)} elapsed={elapsed/60:.1f}min", flush=True)

    result = run_owned_runtime(config=config, inference=inference, benchmark=adapter,
                               progress_callback=progress, ready_timeout_s=900)
    (output/"timing.json").write_text(json.dumps({"total_wall_seconds": time.perf_counter()-started,
        "phase_timings": result["phase_timings"], "result": result["result"]}, indent=2)+"\n")
    expected = {(task, episode) for task in tasks for episode in episodes}
    found = [(row["task"], row["episode_id"]) for row in all_rows]
    if len(found) != len(expected) or set(found) != expected:
        raise RuntimeError("Incomplete or duplicate terminal episode results")
    from eval.robotwin.case_eval import validate_results
    validate_results(all_rows, value, episode_ids=episodes)
    print((output/"summary.txt").read_text(), flush=True)
    return all_rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Internal RoboScope simulator worker")
    parser.add_argument("--worker_id", type=int, required=True)
    for flag in ("socket", "queue", "state", "options"):
        parser.add_argument("--"+flag, type=Path, required=True)
    with interrupt_signals():
        run_worker(parser.parse_args())
