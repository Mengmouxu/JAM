"""Default LIBERO evaluator: native protocol, shared models and episode queues."""
from __future__ import annotations

import argparse
import csv
from importlib.metadata import version
import json
import os
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from eval.libero.roboscope_common import (
    CameraGate, SUITE, array_hash, benchmark_spec, capture_stride, identity,
    load_initials, seed_all, video_paths, write_json,
)

PROFILE = dict(deterministic=True, cudnn_benchmark=False, cudnn_deterministic=True,
               cublas_workspace_config=':4096:8', float32_matmul_precision='medium',
               allow_tf32=True, batch_size=1, cpu_threads=1)
PROTOCOL = 'jam-libero-native-history-v1'


def physical_devices(devices):
    visible = [x.strip() for x in os.environ.get('CUDA_VISIBLE_DEVICES', '').split(',') if x.strip()]
    if any(not value.startswith('cuda:') for value in devices):
        raise ValueError('Shared LIBERO evaluation requires a CUDA device')
    result = [visible[int(value.split(':')[1])] if visible else value.split(':')[1] for value in devices]
    if len(set(result)) != len(result):
        raise ValueError('Duplicate CUDA devices')
    return tuple(result)


def pending_episodes(jobs, rows):
    completed = {identity(row) for row in rows if not row.get('error')}
    return [item for item in jobs if identity(item) not in completed]


def validate_resume(previous, current):
    keys = set(previous) | set(current)
    # Worker count and device placement do not change independent episode rules.
    ignored = {'devices', 'tasks_per_gpu', 'created_at'}
    changed = [key for key in sorted(keys - ignored) if previous.get(key) != current.get(key)]
    if changed:
        raise ValueError(f'Cannot resume evaluation with changed settings: {changed}')


def source_root(explicit=None):
    selected = Path(explicit).expanduser().resolve() if explicit else ROOT
    for name in ['jam/inference.py', 'eval/libero/close_loop.py']:
        if not (selected / name).is_file():
            raise FileNotFoundError(f'Missing model runtime file: {selected / name}')
    return selected


def read_config(checkpoint):
    import torch
    payload = torch.load(checkpoint, map_location='cpu', weights_only=False, mmap=True)
    if 'jam_config' not in payload:
        raise ValueError('Checkpoint has no embedded jam_config; no configuration remapping is supported')
    return payload['jam_config']


def resolve_options(args):
    cfg = read_config(args.jam_ckpt)
    sources = [s for s in cfg['data']['sources'] if s['adapter'] == 'libero'
               and (args.source_name is None or s['name'] == args.source_name)]
    if not sources:
        raise ValueError('Checkpoint has no matching LIBERO source')
    signatures = {(float(s['native_fps']), float(s.get('action_fps') or s['native_fps']), int(s['sample_stride'])) for s in sources}
    if len(signatures) != 1:
        raise ValueError('Ambiguous LIBERO source; select --source_name')
    native_fps, action_fps, stride = signatures.pop()
    if native_fps != 20. or action_fps != 20. or (args.control_fps is not None and args.control_fps != 20.):
        raise ValueError('This native LIBERO protocol requires 20Hz observations and commands')
    horizon = args.plan_horizon or int(cfg['action_head']['action_chunk_size'])
    replan = args.chunk_size or min(8, horizon)
    if not 1 <= replan <= horizon <= int(cfg['action_head']['action_chunk_size']):
        raise ValueError('Require 1 <= chunk_size <= plan_horizon <= trained action horizon')
    options = dict(vars(args), checkpoint=str(Path(args.jam_ckpt).expanduser().resolve()),
        source_root=str(source_root(args.source_root)), output=str(Path(args.output_dir).resolve()),
        seed=args.seed, warmup=args.warmup_steps, replan_steps=replan,
        capture_stride=capture_stride(replan, stride), cpu_threads=1,
        gate_cameras=True, render_backend='osmesa', deterministic=True)
    if args.warmup_steps < 0 or args.tasks_per_gpu < 1 or args.max_task_retries < 0:
        raise ValueError('warmup/retries must be nonnegative and tasks_per_gpu positive')
    return options


def make_suite(name):
    path = str(ROOT / 'third_party/LIBERO')
    if path not in sys.path:
        sys.path.insert(0, path)
    from libero.libero import benchmark
    return benchmark.get_benchmark_dict()[name]()


def make_env(suite, task_id, options):
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    task = suite.get_task(task_id)
    return OffScreenRenderEnv(
        bddl_file_name=str(Path(get_libero_path('bddl_files')) / task.problem_folder / task.bddl_file),
        camera_heights=options['cam_size'], camera_widths=options['cam_size'],
        control_freq=20, render_gpu_device_id=-1)


class TraceEnv:
    def __init__(self, env, warmup, enabled):
        self.env, self.warmup, self.enabled = env, warmup, enabled
        self.count, self.records = 0, []

    def record(self, observation, step, action=None, reward=0., done=False):
        if not self.enabled:
            return
        self.records.append(dict(step=step,
            images=[array_hash(observation[key][::-1, ::-1]) for key in ['agentview_image', 'robot0_eye_in_hand_image']],
            physics=array_hash(self.env.sim.get_state().flatten()),
            warmstart=array_hash(self.env.sim.data.qacc_warmstart),
            eef_pos=np.asarray(observation['robot0_eef_pos']).tolist(),
            command=None if action is None else np.asarray(action, dtype=np.float32).tolist(),
            reward=float(reward), done=bool(done)))

    def step(self, action):
        result = self.env.step(action)
        self.count += 1
        if self.count >= self.warmup:
            self.record(result[0], self.count - self.warmup,
                        action if self.count > self.warmup else None, result[1], result[2])
        return result


def sdk_episode(options, item, env, suite, client):
    from roboscope_kit import EpisodeContext
    from roboscope_kit.runtime.benchmarks.libero.worker import build_observation
    key, task = identity(item), suite.get_task(item['task_id'])
    episode_seed = options['seed'] + item['trial_id']
    seed_all(episode_seed)
    env.seed(episode_seed)
    started = time.perf_counter()
    env.reset()
    initials = load_initials(suite, item['task_id'])
    if not 0 <= item['trial_id'] < len(initials):
        raise ValueError(f'Official init-state ID out of range: {item["trial_id"]}')
    initial = initials[item['trial_id']]
    obs = env.set_init_state(initial)
    row = dict(**item, id=key, task_name=task.name, init_state_id=item['trial_id'], error=None,
               init_state_sha=array_hash(initial)[:16],
               set_agent_sha=array_hash(obs['agentview_image'][::-1, ::-1])[:16],
               set_eye_sha=array_hash(obs['robot0_eye_in_hand_image'][::-1, ::-1])[:16],
               **video_paths(options, item))
    gate = CameraGate(env)
    tracer = TraceEnv(env, options['warmup'], options['trace'])
    step, inference_s, success = 0, 0., False
    active = False
    try:
        instruction = options.get('goal_text') or task.language
        client.reset(EpisodeContext(key, str(item['task_id']),
                                   metadata={'instruction': instruction, 'suite': item['suite'],
                                             'task_id': item['task_id'], 'trial_id': item['trial_id']}))
        active = True
        for index in range(options['warmup']):
            gate.capture = index == options['warmup'] - 1
            obs, _, _, _ = tracer.step([0., 0., 0., 0., 0., 0., -1.])
        if options['warmup'] == 0:
            tracer.record(obs, 0)
        row.update(warmup_agent_sha=array_hash(obs['agentview_image'][::-1, ::-1])[:16],
                   warmup_eye_sha=array_hash(obs['robot0_eye_in_hand_image'][::-1, ::-1])[:16])
        horizon = options['max_steps']
        if horizon <= 0:
            horizon = 700 if item['suite'] in ['libero_10', 'libero_90'] else 400
        while step < horizon:
            began = time.perf_counter()
            chunk = client.act(build_observation(key, step, obs, instruction)).actions
            inference_s += time.perf_counter() - began
            if chunk.shape != (options['capture_stride'], 7) or chunk.dtype != np.float32 or not np.isfinite(chunk).all():
                raise ValueError(f'Invalid native action response: {chunk.shape}/{chunk.dtype}')
            for action in chunk:
                gate.capture = (step + 1) % options['capture_stride'] == 0
                obs, _, done, _ = tracer.step(action.tolist())
                step += 1
                success = bool(done)
                if success or step >= horizon:
                    break
            if success:
                break
        row.update(success=success, steps=step, plans=(step + options['replan_steps'] - 1) // options['replan_steps'],
                   elapsed_s=time.perf_counter() - started, inference_wait_s=inference_s,
                   real_camera_calls=gate.real_calls, render_s=gate.render_seconds)
        return row, tracer.records
    finally:
        try:
            if active:
                client.end_episode(key)
        finally:
            gate.close()


def run_worker(args):
    from roboscope_kit import PolicyClient
    from roboscope_kit.runtime.benchmark import EvaluationRecord, WorkerLoop, WorkResult
    options = json.loads(args.options.read_text())
    env, suite, current_task = None, None, None
    with PolicyClient(args.socket, timeout_s=600) as client:
        def evaluate(work):
            nonlocal env, suite, current_task
            item, began = work.payload, time.perf_counter()
            key = item['suite'], item['task_id']
            try:
                if current_task != key or options['fresh_env_per_episode']:
                    if env is not None:
                        env.close()
                    suite = make_suite(item['suite'])
                    seed_all(options['seed'])
                    env = make_env(suite, item['task_id'], options)
                    current_task = key
                row, trace = sdk_episode(options, item, env, suite, client)
                if options['trace']:
                    write_json(Path(options['output']) / 'traces' / (identity(item) + '-env.json'), trace)
            except Exception as error:
                import traceback
                traceback.print_exc()
                row = dict(**item, id=identity(item), task_name=suite.get_task(item['task_id']).name if suite else '',
                    init_state_id=item['trial_id'], success=False, steps=0, plans=0,
                    error=f'{type(error).__name__}: {error}', elapsed_s=time.perf_counter() - began)
                if env is not None:
                    env.close()
                env, current_task = None, None
            row['device'] = options.get('model_devices', ['unknown'])[args.worker_id % len(options.get('model_devices', ['unknown']))]
            return WorkResult(work.item_id, work.group_id, args.worker_id,
                (EvaluationRecord(identity(item), row['success'], row['steps'], row['elapsed_s'], metadata={'row': row}),))
        try:
            WorkerLoop(worker_id=args.worker_id, queue_dir=args.queue,
                       state_dir=args.state, poll_interval_s=.05).run(evaluate)
        finally:
            if env is not None:
                env.close()


class JAMBenchmarkAdapter:
    def __init__(self, options, jobs, work_dir):
        self.options, self.jobs, self.work_dir = options, jobs, Path(work_dir)

    def work_items(self):
        from roboscope_kit.runtime.benchmark import WorkItem
        return [WorkItem(i, identity(item), f'{item["suite"]}-{item["task_id"]}', item)
                for i, item in enumerate(self.jobs)]

    def worker_process(self, context):
        from roboscope_kit.runtime.benchmark import ProcessSpec
        return ProcessSpec((sys.executable, '-u', str(Path(__file__).resolve()), 'worker',
            '--worker_id', str(context.worker_id), '--socket', str(context.replica_socket),
            '--queue', str(context.queue_dir), '--state', str(context.state_dir),
            '--options', str(self.work_dir / 'options.json')), cwd=ROOT,
            env={'MUJOCO_GL': 'osmesa', 'PYOPENGL_PLATFORM': 'osmesa', 'CUDA_VISIBLE_DEVICES': '',
                 'LP_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1'})

    def aggregate(self, results):
        from roboscope_kit.runtime.benchmark import aggregate_standard_results
        return aggregate_standard_results(results, len(self.jobs))

    def metadata(self):
        return dict(protocol=PROTOCOL, episodes=len(self.jobs), full_episodes=True)


def write_results(rows, tasks, output):
    from eval.libero import eval_manager
    for task in tasks:
        subset = sorted([row for row in rows if (row['suite'], row['task_id']) ==
                         (task['suite'], task['task_id'])], key=lambda row: row['trial_id'])
        if subset:
            stem = Path(output) / task['suite'] / f'task{task["task_id"]:02d}_results'
            write_json(stem.with_suffix('.json'), subset)
            fields = ['suite', 'task_id', 'task_name', 'trial_id', 'init_state_id', 'device',
                'success', 'steps', 'plans', 'error', 'video', 'attn_video', 'spatial_feature_video',
                'text_attn_video', 'init_state_sha', 'set_agent_sha', 'set_eye_sha',
                'warmup_agent_sha', 'warmup_eye_sha']
            temporary = stem.with_suffix('.csv.tmp')
            with temporary.open('w', newline='') as stream:
                writer = csv.DictWriter(stream, fieldnames=fields, extrasaction='ignore')
                writer.writeheader()
                writer.writerows(subset)
            temporary.replace(stem.with_suffix('.csv'))
    return eval_manager.merge_outputs(output, tasks)


def run(args):
    from eval.libero import eval_manager as manager
    from eval.provenance import checkpoint_identity
    from eval.roboscope_runtime import run_owned_runtime
    from roboscope_kit import BenchmarkName
    from roboscope_kit.runtime.benchmark import RuntimeConfig, PolicyProcessAdapter
    checkpoint = Path(args.jam_ckpt).expanduser().resolve()
    if args.output_dir is None:
        args.output_dir = str(checkpoint.parent / 'eval' / checkpoint.stem /
            f'{args.num_trials}trials_ctx{args.context_frames}_start{args.start_trial}_roboscope')
    tasks = manager.build_tasks(manager._parse_csv(args.suites) or manager.DEFAULT_SUITES, args.task_ids)
    devices = manager._parse_devices(args.eval_devices)
    physical = physical_devices(devices)
    options = resolve_options(args)
    print(f'[plan] backend=roboscope-kit deterministic=True tasks={len(tasks)} devices={physical} '
          f'workers_per_gpu={args.tasks_per_gpu} model_runtime={options["source_root"]}', flush=True)
    if args.dry_run:
        return []
    counts = {}
    for name in {task['suite'] for task in tasks}:
        suite = make_suite(name)
        for task in [t for t in tasks if t['suite'] == name]:
            counts[(name, task['task_id'])] = len(load_initials(suite, task['task_id']))
    jobs = []
    explicit = manager._parse_task_ids(args.trial_ids)
    trials = sorted(explicit) if explicit is not None else range(args.start_trial, max(counts.values()))
    for trial in trials:
        for task in tasks:
            count = counts[(task['suite'], task['task_id'])]
            end = args.start_trial + args.num_trials if args.num_trials > 0 else count
            if trial < 0 or trial >= count or (explicit is None and (args.start_trial < 0 or end > count)):
                raise ValueError(f'Official init-state range exceeds {count}: {task}')
            if explicit is not None or trial < end:
                jobs.append(dict(suite=task['suite'], task_id=task['task_id'], trial_id=trial))
    if not jobs:
        raise ValueError('Empty LIBERO episode list')
    output = Path(args.output_dir).resolve()
    manifest = dict(engine='roboscope-kit', protocol=PROTOCOL, numerical_profile={**PROFILE, 'amp': args.amp},
        checkpoint_identity=checkpoint_identity(checkpoint), source_root=options['source_root'],
        packages={name: version(name) for name in ('mujoco', 'robosuite', 'numpy', 'torch', 'roboscope-kit')},
        devices=list(physical), tasks_per_gpu=args.tasks_per_gpu,
        episodes=jobs, settings={key: options.get(key) for key in ['seed', 'warmup', 'max_steps', 'cam_size',
            'img_size', 'chunk_size', 'replan_steps', 'capture_stride', 'plan_horizon', 'context_frames',
            'control_fps', 'use_ema', 'source_name', 'goal_text', 'binarize_gripper', 'fresh_env_per_episode',
            'save_video', 'save_attn_video', 'save_spatial_feature_video', 'save_text_attn_video', 'fps']})
    existing = output / 'eval_manifest.json'
    rows = []
    if args.resume:
        if not existing.exists():
            raise ValueError('Cannot resume without a RoboScope eval_manifest.json')
        validate_resume(json.loads(existing.read_text()), manifest)
        for task in tasks:
            rows.extend(manager._read_task_rows(output / task['suite'] / f'task{task["task_id"]:02d}_results.json') or [])
    elif output.exists() and any(output.iterdir()):
        if not args.overwrite_output:
            raise FileExistsError(f'Nonempty evaluation output: {output}; use --resume or --overwrite_output')
        manager._clear_previous_outputs(output, tasks)
    output.mkdir(parents=True, exist_ok=True)
    write_json(existing, manifest)
    options['model_devices'] = list(physical)
    all_rows = {identity(row): row for row in rows}
    if not pending_episodes(jobs, all_rows.values()):
        print(f'[resume] {len(jobs)}/{len(jobs)} matching episodes already complete; no model service started', flush=True)
        return write_results(list(all_rows.values()), tasks, output)
    started = time.perf_counter()
    for attempt in range(args.max_task_retries + 1):
        pending = pending_episodes(jobs, all_rows.values())
        if not pending:
            break
        attempt_id = len(list((output / 'roboscope').glob('attempt_*'))) if (output / 'roboscope').exists() else 0
        work_dir = output / 'roboscope' / f'attempt_{attempt_id:03d}'
        work_dir.mkdir(parents=True)
        write_json(work_dir / 'options.json', options)
        policy = PolicyProcessAdapter(command=(sys.executable, '-u', str(Path(__file__).with_name('roboscope_policy.py'))),
            checkpoint_path=str(checkpoint), benchmark=BenchmarkName.LIBERO, suite=SUITE,
            benchmark_spec=benchmark_spec(), cwd=ROOT,
            env={'OMP_NUM_THREADS': '1', 'MKL_NUM_THREADS': '1', 'OPENBLAS_NUM_THREADS': '1',
                 'CUBLAS_WORKSPACE_CONFIG': ':4096:8'},
            session_metadata={**options, 'device': 'cuda:0', 'trace_dir': str(output / 'policy_traces') if args.trace else None},
            load_timeout_s=600)
        config = RuntimeConfig(output_dir=work_dir / 'runtime', gpu_devices=physical,
                               replicas=len(physical), concurrency=len(physical) * args.tasks_per_gpu,
                               ready_timeout_s=600, poll_interval_s=.05)
        seen = set()

        def progress(summary, results):
            for result in results:
                for record in result.records:
                    row = record.metadata['row']
                    key = identity(row)
                    all_rows[key] = row
                    if key not in seen:
                        print(f'[result] {key} success={row["success"]} steps={row["steps"]} error={row.get("error")}', flush=True)
                        seen.add(key)
            write_results(list(all_rows.values()), tasks, output)
            clean = [row for row in all_rows.values() if not row.get('error')]
            print(f'[progress] {len(clean)}/{len(jobs)} episodes success={sum(r["success"] for r in clean)}/{len(clean)}', flush=True)

        try:
            result = run_owned_runtime(config=config, inference=policy,
                benchmark=JAMBenchmarkAdapter(options, pending, work_dir),
                progress_callback=progress)
            write_json(work_dir / 'runtime_summary.json', result)
        except Exception as error:
            write_json(work_dir / 'runtime_error.json', dict(type=type(error).__name__, message=str(error)))
            print(f'[runtime-error] attempt={attempt + 1}: {error}', flush=True)
            if attempt == args.max_task_retries:
                raise
    final = write_results(list(all_rows.values()), tasks, output)
    remaining = pending_episodes(jobs, final)
    write_json(output / 'timing.json', dict(total_wall_s=time.perf_counter() - started,
               requested_episodes=len(jobs), completed_episodes=len(jobs) - len(remaining)))
    if remaining:
        raise RuntimeError(f'LIBERO evaluation incomplete: {len(remaining)}/{len(jobs)} errored or missing episodes')
    return final


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['worker'])
    parser.add_argument('--worker_id', type=int)
    for flag in ['socket', 'queue', 'state', 'options']:
        parser.add_argument('--' + flag, type=Path)
    run_worker(parser.parse_args())


if __name__ == '__main__':
    main()
