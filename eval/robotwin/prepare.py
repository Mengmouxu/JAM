"""Resumable RoboTwin rendering, independent auditing, and timing comparisons."""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import fcntl
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time

import numpy as np

from jam.data.robotwin_preparation import audit_episode, audit_control_episode, CONTROL_SCHEMA

SUBSET = "aloha-agilex_clean_50"


def claim_job(cursor, total):
    """Claim one unique job; a restarted controller rebuilds unfinished jobs."""
    with Path(cursor).open("a+") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0)
        index = int(stream.read() or "0")
        if index >= total:
            return None
        stream.seek(0)
        stream.truncate()
        stream.write(str(index+1))
        stream.flush()
        return index


def episode_ids(value):
    values = set()
    for part in value.split(","):
        if "-" in part:
            first, last = map(int, part.split("-", 1))
            values.update(range(first, last+1))
        else:
            values.add(int(part))
    if not values or min(values) < 0:
        raise ValueError("Episode IDs must be nonnegative")
    return sorted(values)


def source_jobs(source, *, tasks=None, episodes=range(50), subset=SUBSET, selection=None):
    source = Path(source).resolve()
    if subset not in {SUBSET, 'aloha-agilex_randomized_500'}:
        raise ValueError(f'Unsupported source subset: {subset}')
    if selection is not None:
        if selection.get('subset') != subset:
            raise ValueError('Selection and requested subset differ')
        names = tasks or sorted(selection['episodes'])
    else:
        names = tasks or sorted(p.name for p in source.iterdir() if (p/subset/"data").is_dir())
    jobs = []
    for task in names:
        ids = selection['episodes'][task] if selection is not None else episodes
        if len(set(ids)) != len(ids) or any(int(ep) != ep or ep < 0 for ep in ids):
            raise ValueError(f'Invalid or duplicate episode IDs for {task}')
        for episode in ids:
            directory = source/task/subset
            for relative in (f"data/episode{episode}.hdf5", f"_traj_data/episode{episode}.pkl",
                             f"instructions/episode{episode}.json", "seed.txt", "scene_info.json"):
                if not (directory/relative).is_file():
                    raise FileNotFoundError(directory/relative)
            jobs.append(dict(task=task, episode=int(episode), subset=subset))
    return jobs


def _episode_path(root, job):
    return Path(root)/job["task"]/job.get('subset', SUBSET)/f"data/episode{job['episode']}.hdf5"


def _report_path(root, job):
    return Path(root)/job['task']/job.get('subset', SUBSET)/f"episode{job['episode']}.json"


def render_dataset(source, output, *, devices, workers_per_gpu=1, tasks=None,
                   episodes=range(50), python=None, verify_only=False, interval_ticks=15,
                   controls_from=None, subset=SUBSET, selection=None, shared_engine=False,
                   qualify_only=False):
    if qualify_only and (verify_only or controls_from is not None):
        raise ValueError('Qualification cannot be combined with export/replay-check')
    controls_from = Path(controls_from).resolve() if controls_from is not None else None
    if controls_from is not None and verify_only:
        raise ValueError('Dense controls export cannot be combined with visual replay-check')
    if interval_ticks is None and not verify_only:
        raise ValueError("Rendering requires interval_ticks")
    if interval_ticks is not None and (int(interval_ticks) != interval_ticks or interval_ticks <= 0):
        raise ValueError("interval_ticks must be a positive integer")
    interval_ticks = int(interval_ticks) if interval_ticks is not None else None
    source, output = Path(source).resolve(), Path(output).resolve()
    if source == output or source in output.parents:
        raise ValueError("New dataset must be outside the source dataset")
    if controls_from is not None and (output == controls_from or controls_from in output.parents):
        raise ValueError('Dense controls output must be outside the visual dataset')
    preparation = output/"_preparation"
    preparation.mkdir(parents=True, exist_ok=True)
    with (preparation/"controller.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        all_jobs = source_jobs(source, tasks=tasks, episodes=episodes, subset=subset, selection=selection)
        jobs = []
        for index, job in enumerate(all_jobs, 1):
            if verify_only or qualify_only:
                jobs.append(job)
                continue
            path = _episode_path(output, job)
            try:
                if controls_from is not None:
                    checked = audit_control_episode(path, source_path=_episode_path(source, job),
                                                     visual_path=_episode_path(controls_from, job))
                else:
                    checked = audit_episode(path, source_path=_episode_path(source, job))
                    directory = output/job['task']/job.get('subset', SUBSET)
                    required = [directory/f"instructions/episode{job['episode']}.json",
                                directory/f"_traj_data/episode{job['episode']}.pkl",
                                directory/f"video/episode{job['episode']}.mp4", directory/"seed.txt"]
                    if not all(p.is_file() for p in required):
                        jobs.append(job)
            except (OSError, KeyError, ValueError):
                jobs.append(job)
            else:
                if checked['unique_gap_ticks'] != [interval_ticks]:
                    raise ValueError(f"Existing dataset interval differs from requested {interval_ticks} ticks: {path}; use a separate output directory")
            if not verify_only and index % 250 == 0:
                print(f"resume audit {index}/{len(all_jobs)}; pending {len(jobs)}", flush=True)
        if not verify_only:
            (preparation/"expected.json").write_text(json.dumps(all_jobs, indent=2)+"\n")
        if not jobs:
            print(f"All {len(all_jobs)} source episodes already prepared and audited", flush=True)
            if controls_from is not None:
                check_controls_dataset(output, controls_from, source, interval_ticks=interval_ticks,
                                        expected_episodes=len(all_jobs))
            return
        if not verify_only:
            (preparation/"validated.json").unlink(missing_ok=True)
            if controls_from is not None:
                (preparation/'controls_validated.json').unlink(missing_ok=True)
        (preparation/"replay_validated.json").unlink(missing_ok=True)
        queue_snapshot = preparation/("verify_jobs.json" if verify_only else "jobs.json")
        queue_snapshot.write_text(json.dumps(jobs)+"\n")
        # Shared object/FUSE mounts may return EAGAIN even for blocking flock.
        # All workers are on this host: local IPC is sufficient, while durable
        # completed files determine resume state after controller interruption.
        local_queue = tempfile.TemporaryDirectory(prefix='jam-robotwin-', dir='/tmp')
        queue = Path(local_queue.name)/'jobs.json'
        queue.write_text(queue_snapshot.read_text())
        queue.with_suffix(".next").write_text("0")
        python = python or os.environ.get("JAM_ROBOTWIN_PYTHON") or sys.executable
        runtime = Path(__file__).resolve().parents[2]
        workers, logs = [], []
        started = time.monotonic()
        started_wall = time.time()
        try:
            for gpu in devices:
                for slot in range(workers_per_gpu):
                    threads = "1" if controls_from is not None else "2"
                    environment = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu),
                                       PYTHONPATH=str(runtime), OMP_NUM_THREADS=threads,
                                       OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS=threads)
                    prefix = 'qualify_' if qualify_only else ('verify_' if verify_only else '')
                    log = (preparation/f"{prefix}gpu{gpu}_worker{slot}.log").open("a", buffering=1)
                    logs.append(log)
                    command = [python, "-u", "-m", "eval.robotwin.rerender", "--source", str(source),
                               "--output", str(output), "--queue", str(queue)]
                    if interval_ticks is not None:
                        command.extend(['--interval-ticks', str(interval_ticks)])
                    if controls_from is not None:
                        command.extend(['--controls-from', str(controls_from)])
                    if verify_only:
                        command.append('--verify-only')
                    if qualify_only:
                        command.append('--qualify-only')
                    if shared_engine:
                        command.append('--shared-engine')
                    process = subprocess.Popen(command, cwd=runtime, env=environment,
                                               stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    workers.append(process)
                    print(f"{'replay-check' if verify_only else 'render'} GPU {gpu} worker {slot}: pid={process.pid}", flush=True)
            previous = 0.0
            while any(p.poll() is None for p in workers):
                if any(p.poll() not in (None, 0) for p in workers):
                    raise RuntimeError("Render worker crashed; inspect GPU logs; resume is supported")
                if time.monotonic()-previous > 30:
                    if verify_only or qualify_only:
                        report_name = 'qualification' if qualify_only else 'replay_checks'
                        count = sum(p.stat().st_mtime >= started_wall for p in (preparation/report_name).rglob('episode*.json'))
                    else:
                        count = sum(1 for job in all_jobs if _episode_path(output, job).exists())
                    label = 'qualify' if qualify_only else ('replay-check' if verify_only else 'render')
                    current_failures = []
                    report_root = preparation/'qualification' if qualify_only else (preparation/'replay_checks' if verify_only else preparation)
                    for report in report_root.rglob('episode*.json'):
                        try:
                            if report.stat().st_mtime >= started_wall:
                                value = json.loads(report.read_text())
                                if not value.get('ok'):
                                    current_failures.append(value.get('task', report.parent.parent.name))
                        except (OSError, json.JSONDecodeError):
                            # A worker may still be publishing this progress report.
                            continue
                    print(f"{label} {count}/{len(all_jobs)} episodes; failures={dict(Counter(current_failures))}; elapsed {(time.monotonic()-started)/60:.1f} min", flush=True)
                    previous = time.monotonic()
                time.sleep(2)
            failures = []
            reports = []
            for job in jobs:
                report_root = preparation/'qualification' if qualify_only else (preparation/'replay_checks' if verify_only else preparation)
                report = _report_path(report_root, job)
                if not report.exists() or not json.loads(report.read_text()).get("ok"):
                    failures.append(job)
                else:
                    reports.append(json.loads(report.read_text()))
            if failures:
                (preparation/"failures.json").write_text(json.dumps(failures, indent=2)+"\n")
                raise RuntimeError(f"{len(failures)} expert episodes failed; training is blocked")
            (preparation/"failures.json").unlink(missing_ok=True)
            if qualify_only:
                summary = dict(episodes=len(reports), frames=sum(r['frames'] for r in reports),
                               pose_max_error_mm=max(r['pose_max_error_mm'] for r in reports),
                               rotation_matrix_max_error=max(r['rotation_matrix_max_error'] for r in reports))
                (preparation/'qualified.json').write_text(json.dumps(summary, indent=2)+'\n')
                print('Qualified source replays: '+json.dumps(summary), flush=True)
            if verify_only:
                expected = json.loads((preparation/'expected.json').read_text())
                identity = lambda rows: {(row['task'],row.get('subset', SUBSET),row['episode']) for row in rows}
                result = dict(episodes=len(reports),grid_position_max_error_mm=max(r['grid_position_max_error_mm'] for r in reports),
                              grid_command_max_error=max(r['grid_command_max_error'] for r in reports))
                if identity(expected) == identity(jobs):
                    (preparation/'replay_validated.json').write_text(json.dumps(result,indent=2)+'\n')
                print('Independent physical replay: '+json.dumps(result),flush=True)
            if controls_from is not None:
                check_controls_dataset(output, controls_from, source, interval_ticks=interval_ticks,
                                        expected_episodes=len(all_jobs))
            print(f"{'Verified physical replay' if verify_only else 'Rendered'} {len(jobs)} episodes in {time.monotonic()-started:.1f}s", flush=True)
        finally:
            for process in workers:
                if process.poll() is None:
                    os.killpg(process.pid, signal.SIGTERM)
            for process in workers:
                if process.poll() is None:
                    try:
                        process.wait(timeout=10)
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
            for log in logs:
                log.close()
            local_queue.cleanup()


def check_controls_dataset(root, visual_root, source, *, workers=8, interval_ticks=5,
                           expected_episodes=None):
    """Independently audit dense labels and their original sparse visual anchors."""
    root, visual_root, source = map(lambda p: Path(p).resolve(), (root, visual_root, source))
    expected = root/'_preparation/expected.json'
    jobs = json.loads(expected.read_text()) if expected.exists() else source_jobs(source)
    if expected_episodes is not None and len(jobs) != expected_episodes:
        raise ValueError(f'Expected {expected_episodes} dense episodes, got {len(jobs)}')
    if expected_episodes == 2500 and all(job.get('subset', SUBSET) == SUBSET for job in jobs):
        groups = {job['task']: set() for job in jobs}
        for job in jobs:
            groups[job['task']].add(job['episode'])
        if len(groups) != 50 or any(ids != set(range(50)) for ids in groups.values()):
            raise ValueError('Dense controls must preserve all Clean50 episode identities')
    paths = list(root.glob('*/aloha-agilex_*/data/episode*.hdf5'))
    if len(paths) != len(jobs):
        raise ValueError('Dense control episode count differs from the expected population')
    def check(job):
        report = audit_control_episode(_episode_path(root, job), visual_path=_episode_path(visual_root, job),
                                        source_path=_episode_path(source, job), interval_ticks=interval_ticks)
        report.update(**job)
        return report
    with ThreadPoolExecutor(max_workers=workers) as pool:
        reports = list(pool.map(check, jobs))
    interval = reports[0]['physical_interval_s']
    if any(not np.isclose(r['physical_interval_s'], interval, rtol=0, atol=1e-10) for r in reports):
        raise ValueError('Dense controls mix different physical sampling intervals')
    summary = dict(schema=CONTROL_SCHEMA, episodes=len(reports), tasks=len({r['task'] for r in reports}),
                   frames=sum(r['frames'] for r in reports), intervals=sum(r['intervals'] for r in reports),
                   visual_frames=sum(r['visual_frames'] for r in reports), interval_ticks=interval_ticks,
                   physical_interval_s=interval, reference_fps=1/interval, visual_root=str(visual_root),
                   source_root=str(source), visual_position_max_error_mm=max(r['visual_position_max_error_mm'] for r in reports),
                   visual_command_max_error=max(r['visual_command_max_error'] for r in reports),
                   checked_unix=time.time(), episodes_checked=reports)
    destination = root/'_preparation/validated.json'
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(summary, indent=2)+'\n'
    destination.write_text(payload)
    (destination.parent/'controls_validated.json').write_text(payload)
    print('Dense control audit: '+json.dumps({k:v for k,v in summary.items() if k != 'episodes_checked'}), flush=True)
    return summary


def check_dataset(root, source, *, workers=8, decode_images=False, expected_episodes=None,
                  reference_fps=None, interval_ticks=None):
    root, source = Path(root).resolve(), Path(source).resolve()
    expected = root/"_preparation/expected.json"
    jobs = json.loads(expected.read_text()) if expected.exists() else source_jobs(source)
    paths = list(root.glob('*/aloha-agilex_*/data/episode*.hdf5'))
    if expected_episodes is not None and len(jobs) != expected_episodes:
        raise ValueError(f"Expected {expected_episodes} episodes, got {len(jobs)}")
    if expected_episodes == 2500 and all(job.get('subset', SUBSET) == SUBSET for job in jobs):
        groups = {job['task']: set() for job in jobs}
        for job in jobs:
            groups[job['task']].add(job['episode'])
        if len(groups) != 50 or any(ids != set(range(50)) for ids in groups.values()):
            raise ValueError("Clean50 must preserve all 50 tasks and episode IDs 0-49")
    if len(paths) != len(jobs):
        raise ValueError(f"Rendered episode count {len(paths)} differs from expected {len(jobs)}")
    def check(job):
        result = audit_episode(_episode_path(root, job), source_path=_episode_path(source, job),
                               decode_images=decode_images, reference_fps=reference_fps)
        if interval_ticks is not None and result['unique_gap_ticks'] != [interval_ticks]:
            raise ValueError(f"Prepared interval differs from requested {interval_ticks} ticks")
        gaps = result.pop("source_gap_ticks")
        result.update(**job, source_gap_histogram=dict(Counter(gaps)))
        return result
    results = []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(check, jobs):
            results.append(result)
            if len(results) % 50 == 0:
                print(f"checked {len(results)}/{len(jobs)}", flush=True)
    physical_interval = results[0]['physical_interval_s']
    if any(not np.isclose(r['physical_interval_s'], physical_interval, rtol=0, atol=1e-8)
           for r in results):
        raise ValueError("Prepared dataset mixes different physical sampling intervals")
    summary = dict(episodes=len(results), tasks=len({r['task'] for r in results}),
                   frames=sum(r['frames'] for r in results), intervals=sum(r['intervals'] for r in results),
                   unique_gap_ticks=sorted({v for r in results for v in r['unique_gap_ticks']}),
                   physical_interval_s=physical_interval, reference_fps=1/physical_interval,
                   position_round_trip_max_mm=max(r['position_round_trip_max_mm'] for r in results),
                   source_position_max_error_mm=max(r['pose_max_error_mm'] for r in results),
                   checked_unix=time.time(), decoded_all_images=decode_images, episodes_checked=results)
    destination = root/"_preparation/validated.json"
    destination.parent.mkdir(exist_ok=True)
    destination.write_text(json.dumps(summary, indent=2)+"\n")
    print(json.dumps({k:v for k,v in summary.items() if k!='episodes_checked'}), flush=True)
    return summary


def compare_dataset(root, source, *, interval_ticks=None):
    import h5py
    from jam.data.robotwin import RoboTwinDataset
    root, source = Path(root).resolve(), Path(source).resolve()
    validation = json.loads((root/"_preparation/validated.json").read_text())
    if interval_ticks is not None and validation['unique_gap_ticks'] != [interval_ticks]:
        raise ValueError(f"Prepared interval differs from requested {interval_ticks} ticks")
    original, uniform, gap_counts, task_results = [], [], Counter(), []
    for case in validation['episodes_checked']:
        job = dict(task=case['task'], episode=case['episode'], subset=case.get('subset', SUBSET))
        with h5py.File(_episode_path(root, job)) as new, h5py.File(_episode_path(source, job)) as old:
            gaps = np.diff(new['_source/physics_tick'][:])
            gap_counts.update(map(int, gaps))
            before = RoboTwinDataset._episode_velocity(old, reference_fps=50/3)
            after = RoboTwinDataset._episode_velocity(new, reference_fps=1/case['physical_interval_s'])
            original.append(before)
            uniform.append(after)
            task_results.append(dict(**job, old_intervals=len(gaps), old_nonuniform=int((gaps!=15).sum()),
                                     old_zero_time=int((gaps==0).sum()), new_intervals=len(after)))
    original, uniform = np.concatenate(original), np.concatenate(uniform)
    def distribution(values):
        return dict(mean=np.mean(values, axis=0).tolist(), std=np.std(values, axis=0).tolist(),
                    p01=np.quantile(values, .01, axis=0).tolist(), p99=np.quantile(values, .99, axis=0).tolist(),
                    quiet_fraction=np.mean(np.abs(values)<1e-4, axis=0).tolist(),
                    absolute_p99=np.quantile(np.abs(values), .99, axis=0).tolist())
    old_count = sum(gap_counts.values())
    summary = dict(episodes=validation['episodes'], tasks=validation['tasks'],
                   original_intervals=len(original), uniform_intervals=len(uniform),
                   uniform_reference_fps=1/validation['episodes_checked'][0]['physical_interval_s'],
                   original_gap_histogram=dict(sorted(gap_counts.items())),
                   original_nonuniform_fraction=sum(n for gap,n in gap_counts.items() if gap!=15)/old_count,
                   original_zero_time_fraction=gap_counts[0]/old_count,
                   uniform_nonuniform_fraction=0.,
                   original_velocity=distribution(original), uniform_velocity=distribution(uniform),
                   position_round_trip_max_mm=validation['position_round_trip_max_mm'],
                   per_episode=task_results)
    report = root/'_preparation/action_comparison.json'
    report.write_text(json.dumps(summary, indent=2)+'\n')
    labels = [f'{arm}_{dim}' for arm in ['left','right'] for dim in ['vx','vy','vz','wx','wy','wz','gripper']]
    lines = ['# Physical-time data comparison', '',
             f"Episodes: {summary['episodes']}; tasks: {summary['tasks']}. Native transitions {len(original)}; uniform transitions {len(uniform)}.",
             f"Original non-15-tick intervals: {100*summary['original_nonuniform_fraction']:.3f}%; zero-time intervals: {100*summary['original_zero_time_fraction']:.3f}%. New nonuniform intervals: 0%.",
             f"FP32 velocity endpoint round trip maximum: {summary['position_round_trip_max_mm']:.8f} mm.", '',
             'On a native interval with positive duration, old-label / physical-average velocity = gap_ticks / 15. A one-tick interval is scaled by 1/15. Zero-time intervals have no defined physical average velocity. Uniform data removes this timing-scale inconsistency; this does not establish a policy SR improvement.', '',
             '|component|old std|new std|old abs p99|new abs p99|old quiet fraction|new quiet fraction|',
             '|---|---:|---:|---:|---:|---:|---:|']
    for index, label in enumerate(labels):
        a,b = summary['original_velocity'], summary['uniform_velocity']
        lines.append(f"|{label}|{a['std'][index]:.5f}|{b['std'][index]:.5f}|{a['absolute_p99'][index]:.5f}|{b['absolute_p99'][index]:.5f}|{a['quiet_fraction'][index]:.4f}|{b['quiet_fraction'][index]:.4f}|")
    (root/'_preparation/action_comparison.md').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in summary.items() if k not in ('per_episode','original_velocity','uniform_velocity')}), flush=True)
    return summary


def benchmark_concurrency(source, output, *, device='0', tasks=None, episode=3, interval_ticks=15,
                          worker_counts=(1, 2)):
    """Matched completed-episode throughput; require a material concurrency gain."""
    tasks = tasks or ['click_bell', 'turn_switch', 'move_can_pot']
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    results = []
    worker_counts = tuple(sorted(set(worker_counts)))
    if len(worker_counts) != 2 or any(count not in (1, 2, 3, 4) for count in worker_counts):
        raise ValueError("Benchmark requires two distinct worker counts between one and four")
    for workers in worker_counts:
        directory = output/f'workers{workers}'
        if directory.exists():
            raise FileExistsError(f"Benchmark requires a fresh output directory: {directory}")
        started = time.monotonic()
        render_dataset(source, directory, devices=[device], workers_per_gpu=workers,
                       tasks=tasks, episodes=[episode], interval_ticks=interval_ticks)
        elapsed = time.monotonic()-started
        checked = check_dataset(directory, source, decode_images=True, expected_episodes=len(tasks))
        results.append(dict(workers_per_gpu=workers, seconds=elapsed, frames=checked['frames'],
                            frames_per_second=checked['frames']/elapsed))
    if results[0]['frames'] != results[1]['frames']:
        raise ValueError("Concurrency benchmark did not render identical physical grids")
    speedup = results[0]['seconds']/results[1]['seconds']
    record = dict(cases=results, higher_concurrency_speedup=speedup,
                  selected_workers_per_gpu=worker_counts[1] if speedup >= 1.1 else worker_counts[0],
                  selection_rule='Use higher concurrency only with >=10% matched end-to-end speedup and both full checks passing')
    if worker_counts == (1, 2):
        record['two_worker_speedup'] = speedup
    (output/'concurrency.json').write_text(json.dumps(record, indent=2)+'\n')
    print(json.dumps(record), flush=True)
    return record


def main():
    if sys.argv[1:2] in (['prepare'], ['inventory']):
        from data_processing.robotwin_data import main as data_main
        return data_main()

    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    render = commands.add_parser('render', help='Replay saved plans; preserve all original HDF5 fields')
    render.add_argument('--source', type=Path, required=True)
    render.add_argument('--output', type=Path, required=True)
    render.add_argument('--devices', default='0,1,2,3,4,5,6,7')
    render.add_argument('--workers-per-gpu', type=int, choices=(1,2,3,4), default=1)
    render.add_argument('--tasks', nargs='+')
    render.add_argument('--episodes', default='0-49')
    render.add_argument('--python', default=None)
    render.add_argument('--interval-ticks', type=int, default=15,
                        help='Global RGB/state capture interval in physics ticks (5 ticks = 20 ms on Clean50)')
    controls = commands.add_parser('controls', help='Replay dense action states without reading or rewriting RGB')
    controls.add_argument('--source', type=Path, required=True)
    controls.add_argument('--root', type=Path, required=True, help='Existing uniform visual dataset')
    controls.add_argument('--output', type=Path, required=True, help='Separate output for dense control sidecars')
    controls.add_argument('--devices', default='0')
    controls.add_argument('--workers-per-gpu', type=int, choices=(1,2,3,4,8,12,16), default=8)
    controls.add_argument('--tasks', nargs='+')
    controls.add_argument('--episodes', default='0-49')
    controls.add_argument('--interval-ticks', type=int, default=5)
    controls.add_argument('--python')
    control_check = commands.add_parser('controls-check', help='Audit dense action states against unchanged visual data')
    control_check.add_argument('--source', type=Path, required=True)
    control_check.add_argument('--root', type=Path, required=True, help='Dense control sidecar root')
    control_check.add_argument('--visual-root', type=Path, required=True)
    control_check.add_argument('--interval-ticks', type=int, default=5)
    control_check.add_argument('--workers', type=int, default=8)
    control_check.add_argument('--expected-episodes', type=int)
    verify = commands.add_parser('replay-check', help='Independently replay every exported grid state without rendering')
    verify.add_argument('--source', type=Path, required=True)
    verify.add_argument('--root', type=Path, required=True)
    # Replay verification steps physics without rendering.
    verify.add_argument('--devices', default='0')
    verify.add_argument('--workers-per-gpu', type=int, choices=(1,2,3,4,8), default=8)
    verify.add_argument('--tasks', nargs='+')
    verify.add_argument('--episodes', default='0-49')
    verify.add_argument('--interval-ticks', type=int, help='Require this exported capture interval')
    benchmark = commands.add_parser('benchmark', help='Compare two worker counts on the same GPU/tasks')
    benchmark.add_argument('--source', type=Path, required=True)
    benchmark.add_argument('--output', type=Path, required=True)
    benchmark.add_argument('--device', default='0')
    benchmark.add_argument('--tasks', nargs='+')
    benchmark.add_argument('--episode', type=int, default=3)
    benchmark.add_argument('--interval-ticks', type=int, default=15)
    benchmark.add_argument('--worker-counts', type=int, nargs=2, choices=(1,2,3,4), default=(1,2))
    for name in ('check','compare'):
        command = commands.add_parser(name)
        command.add_argument('--root', type=Path, required=True)
        command.add_argument('--source', type=Path, required=True)
        command.add_argument('--interval-ticks', type=int, help='Require this exported capture interval')
        if name == 'check':
            command.add_argument('--workers', type=int, default=8)
            command.add_argument('--decode-images', action='store_true')
            command.add_argument('--expected-episodes', type=int)
            command.add_argument('--reference-fps', type=float,
                                 help='Require this physical RGB/state sampling rate')
    qualify = commands.add_parser('qualify', help='Validate saved randomized plans before expensive RGB rendering')
    qualify.add_argument('--source', type=Path, required=True)
    qualify.add_argument('--output', type=Path, required=True)
    qualify.add_argument('--devices', default='0,1,2,3,4,5,6,7')
    qualify.add_argument('--workers-per-gpu', type=int, choices=(1,2,4,8), default=1)
    qualify.add_argument('--tasks', nargs='+')
    qualify.add_argument('--episodes', default='0-49')
    qualify.add_argument('--python')
    qualify.add_argument('--interval-ticks', type=int, default=15)
    for command in (render, controls, verify, qualify):
        command.add_argument('--subset', choices=(SUBSET, 'aloha-agilex_randomized_500'), default=SUBSET)
        command.add_argument('--selection', type=Path, help='Fixed per-task original episode IDs as JSON')
        command.add_argument('--shared-engine', action='store_true', help='Reuse RoboScope engine; preserve saved-plan physics and RT quality')
    args = parser.parse_args()
    def interrupted(signum, _frame):
        raise KeyboardInterrupt(f'signal {signum}')
    signal.signal(signal.SIGTERM, interrupted)
    selected = json.loads(args.selection.read_text()) if getattr(args, 'selection', None) else None
    dataset_options = dict(subset=getattr(args, 'subset', SUBSET), selection=selected, shared_engine=getattr(args, 'shared_engine', False))
    if args.command == 'controls':
        render_dataset(args.source,args.output,devices=args.devices.split(','),
                       workers_per_gpu=args.workers_per_gpu,tasks=args.tasks,
                       episodes=episode_ids(args.episodes),python=args.python,
                       interval_ticks=args.interval_ticks,controls_from=args.root, **dataset_options)
    elif args.command == 'controls-check':
        check_controls_dataset(args.root,args.visual_root,args.source,workers=args.workers,
                               interval_ticks=args.interval_ticks,expected_episodes=args.expected_episodes)
    elif args.command in ('render', 'qualify'):
        render_dataset(args.source,args.output,devices=args.devices.split(','),
                       workers_per_gpu=args.workers_per_gpu,tasks=args.tasks,
                       episodes=episode_ids(args.episodes),python=args.python,
                       interval_ticks=args.interval_ticks, qualify_only=args.command == 'qualify', **dataset_options)
    elif args.command == 'check':
        check_dataset(args.root,args.source,workers=args.workers,decode_images=args.decode_images,
                      expected_episodes=args.expected_episodes,reference_fps=args.reference_fps,
                      interval_ticks=args.interval_ticks)
    elif args.command == 'compare':
        compare_dataset(args.root,args.source,interval_ticks=args.interval_ticks)
    elif args.command == 'replay-check':
        render_dataset(args.source,args.root,devices=args.devices.split(','),tasks=args.tasks,
                       episodes=episode_ids(args.episodes),workers_per_gpu=args.workers_per_gpu,
                       verify_only=True,interval_ticks=args.interval_ticks, **dataset_options)
    else:
        benchmark_concurrency(args.source,args.output,device=args.device,tasks=args.tasks,
                              episode=args.episode,interval_ticks=args.interval_ticks,
                              worker_counts=args.worker_counts)


if __name__ == '__main__':
    raise SystemExit(main())
