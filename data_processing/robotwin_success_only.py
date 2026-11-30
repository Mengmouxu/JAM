"""Build the training RGB and control streams from original RoboTwin episode IDs."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import fcntl
from functools import lru_cache
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
from uuid import uuid4

from data_processing.robotwin_data import (
    CLEAN, RANDOM, episode_path, inventory, job_key, read_json, source_files, source_options, sha256, write_json,
)
from eval.processes import ProcessGroups, interrupt_signals
from jam.data.robotwin_preparation import CONTROL_SCHEMA, SCHEMA, STRICT_REPLAY, SUCCESS_ONLY_V3
from jam.data.robotwin_quality import QualityThresholds

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = SUCCESS_ONLY_V3
ACCEPTED = frozenset({'accepted_reused', 'accepted_rerendered'})
EXCLUDED = frozenset({'excluded_task_failure', 'excluded_unstable'})
VISUAL_TICKS = 15
CONTROL_TICKS = 5
PHYSICS_DT_S = .004
VISUAL_INTERVAL_S = VISUAL_TICKS * PHYSICS_DT_S
CONTROL_INTERVAL_S = CONTROL_TICKS * PHYSICS_DT_S


def report_path(output, job):
    return output / '_preparation' / 'episodes' / (job_key(job) + '.json')


def status(args, job):
    try:
        return read_json(report_path(args.output, job), default={})
    except ValueError:
        return {}


@lru_cache(maxsize=None)
def replay_environment(source_assets, subset):
    """Bind the replay contract and the small metadata inputs that select the scene."""
    from eval.robotwin.runtime import ROBOTWIN_ROOT

    result = dict(protocol=PROTOCOL if subset == RANDOM else STRICT_REPLAY,
                  visual_schema=SCHEMA, control_schema=CONTROL_SCHEMA,
                  visual_ticks=VISUAL_TICKS, control_ticks=CONTROL_TICKS, physics_dt_s=PHYSICS_DT_S,
                  quality_thresholds=asdict(QualityThresholds()))
    config = 'demo_randomized' if subset == RANDOM else 'demo_clean'
    for name in (f'task_config/{config}.yml', 'task_config/_camera_config.yml',
                 'task_config/_embodiment_config.yml', 'assets/objects/objaverse/list.json',
                 'assets/objects/same.json'):
        path = ROBOTWIN_ROOT / name
        if path.is_file():
            result[name] = sha256(path)
    if subset == RANDOM:
        result['source_sampler'] = sha256(source_assets / 'list.json')
    return result


def source_identity(args, job, files):
    """Bind source metadata and native labels without reading the original RGB streams."""
    import h5py
    import numpy as np
    from jam.data.robotwin_preparation import read_poses

    plan_sha = sha256(files['plan'])
    with files['seed'].open() as stream:
        seed = int(stream.read().split()[job['episode']])
    scene = read_json(files['scene'])[f"episode_{job['episode']}"]
    instruction_bytes = files['instruction'].read_bytes()
    instructions = json.loads(instruction_bytes)
    seen = instructions.get('seen') if isinstance(instructions, dict) else None
    alternatives = [seen] if isinstance(seen, str) else seen
    if not isinstance(alternatives, list) or not alternatives or any(
            not isinstance(label, str) or not label.strip() for label in alternatives):
        raise ValueError(f'Missing or invalid seen instructions in {files["instruction"]}')
    instruction_sha = hashlib.sha256(instruction_bytes).hexdigest()
    with h5py.File(files['hdf5'], 'r') as source:
        digest = hashlib.sha256()
        digest.update(read_poses(source).tobytes())
        digest.update(source['joint_action/vector'][:].tobytes())
        fields = {}
        def describe(name, node):
            if isinstance(node, h5py.Dataset):
                fields[name] = (node.shape, node.dtype.str)
                if name.endswith(('/intrinsic_cv', '/rgb')):
                    digest.update(np.asarray(node[0]).tobytes())
        source.visititems(describe)
        digest.update(json.dumps(fields, sort_keys=True).encode())
    identity = dict(seed=seed, scene=scene, plan=plan_sha, instruction=instruction_sha,
                    native=digest.hexdigest(), replay=replay_environment(args.source_assets, job['subset']))
    binding = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
    return seed, plan_sha, binding


def audit_identity(path, job, plan_sha, interval, *, seed=None):
    import h5py

    with h5py.File(path, 'r') as recording:
        attrs = recording.attrs
        if (attrs.get('task') != job['task'] or attrs.get('episode_index') != job['episode']
                or attrs.get('plan_sha256') != plan_sha
                or (seed is not None and attrs.get('seed') != seed)):
            raise ValueError(f'Recording task, episode, seed or plan differs from source: {path}')
        if (attrs.get('interval_ticks') != interval
                or not math.isclose(attrs.get('physics_dt_s', 0), PHYSICS_DT_S, rel_tol=0, abs_tol=1e-8)):
            raise ValueError(f'Recording uses a different physical clock: {path}')
        if seed is not None and (attrs.get('jpeg_quality') != 95 or attrs.get('rgb_encoding') != 'legacy'):
            raise ValueError(f'Recording RGB settings differ: {path}')
        return attrs.get('replay_protocol', STRICT_REPLAY)


def file_stamp(path):
    info = path.stat()
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def artifact_content(path, previous=None):
    """Use prior content only while the same file is unchanged; moved files rehash."""
    before = file_stamp(path)
    if previous and before == previous.get('stat') and previous.get('sha256'):
        return previous
    digest = sha256(path)
    if before != file_stamp(path):
        raise ValueError(f'Recording changed while it was read: {path}')
    return dict(sha256=digest, stat=before)


def resume_artifact(path, previous):
    if not previous or not path.is_file():
        return None
    current = artifact_content(path, previous)
    return current if current['sha256'] == previous.get('sha256') else None


def build_context():
    packages = {}
    for name in ('jam', 'torch', 'sapien', 'h5py', 'opencv-python'):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            continue
    context = dict(python=sys.version.split()[0], packages=packages)
    if (ROOT / '.git').exists() and shutil.which('git'):
        revision = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True)
        if revision.returncode == 0:
            context['jam_revision'] = revision.stdout.strip()
    return context


def compact(report):
    """Keep clock, spatial errors, source drift and pencil-slot evidence."""
    omit = {'path', 'seconds', 'clock_pass_seconds', 'render_pass_seconds', 'render_seconds', 'source_gap_ticks'}
    return {key: value for key, value in report.items() if key not in omit}


def copy_inputs(files, visual):
    from eval.robotwin.rerender import _copy_metadata

    directory = visual.parent.parent
    for name, target in (
        ('instruction', directory / 'instructions' / files['instruction'].name),
        ('plan', directory / '_traj_data' / files['plan'].name),
        ('seed', directory / 'seed.txt'), ('scene', directory / 'scene_info.json'),
    ):
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.is_file() or not target.samefile(files[name]):
            _copy_metadata(files[name], target)


def save_status(args, dest, row):
    if getattr(args, 'run_id', None):
        row = dict(row, run_id=args.run_id)
    write_json(dest, row)
    return row


def prepare_job(args, job):
    from eval.robotwin.rerender import (
        ReplayTaskFailed, ReplayUnstable, export_controls_episode, qualify_episode, render_episode, verify_episode,
    )
    from jam.data.robotwin_preparation import audit_control_episode, audit_episode
    from jam.data.robotwin_quality import audit_episode as audit_quality

    job = {name: job[name] for name in ('task', 'subset', 'episode')}
    dest = report_path(args.output, job)
    previous = status(args, job)
    files = source_files(args.source, job)
    visual_root, controls_root = args.output / 'rgb', args.output / 'controls'
    visual, control = episode_path(visual_root, job), episode_path(controls_root, job)
    randomized = job['subset'] == RANDOM
    protocol = PROTOCOL if randomized else STRICT_REPLAY
    options = dict(subset=job['subset'], protocol=protocol)
    identity = args.source, job['task'], job['episode']
    result = dict(**job, protocol=protocol)
    stage = 'source'
    try:
        if not all(path.is_file() for path in files.values()):
            missing = [str(path.relative_to(args.source)) for path in files.values() if not path.is_file()]
            raise FileNotFoundError(', '.join(missing))
        seed, plan_sha, binding = source_identity(args, job, files)
        result['binding'] = binding
        if previous.get('binding') != binding:
            previous = {}
        if previous.get('status') in EXCLUDED:
            return save_status(args, dest, previous)
        stage = 'visual'
        visual_content = resume_artifact(visual, previous.get('visual_content'))
        control_content = resume_artifact(control, previous.get('control_content')) if visual_content else None
        visual_ok = visual_content is not None
        if control_content and previous.get('status') in ACCEPTED and (
                not args.verify_replay or previous.get('deep_verified')):
            instruction = visual.parent.parent / 'instructions' / files['instruction'].name
            if not instruction.is_file() or sha256(instruction) != sha256(files['instruction']):
                copy_inputs(files, visual)
            return save_status(args, dest, dict(previous, visual_content=visual_content, control_content=control_content))

        stage = 'qualification'
        qualification = previous.get('qualification') if visual_ok else None
        if randomized and qualification is None:
            try:
                qualification = compact(qualify_episode(*identity, **options))
            except (ReplayTaskFailed, ReplayUnstable) as first:
                try:
                    qualification = compact(qualify_episode(*identity, **options))
                except (ReplayTaskFailed, ReplayUnstable) as second:
                    if type(first) is not type(second):
                        raise ValueError(f'Non-repeatable qualification: {first} / {second}') from second
                    reason = 'excluded_task_failure' if isinstance(second, ReplayTaskFailed) else 'excluded_unstable'
                    for artifact in (visual, control):
                        artifact.unlink(missing_ok=True)
                    result.update(status=reason, error=str(second), attempts=2)
                    return save_status(args, dest, result)
        if qualification is not None:
            result['qualification'] = qualification

        def inspect_visual(file, protocol_to_audit):
            return compact(audit_episode(file, source_path=files['hdf5'],
                                         reference_fps=1/VISUAL_INTERVAL_S, decode_images=True,
                                         protocol=protocol_to_audit))

        def verify(root, interval):
            report = compact(verify_episode(identity[0], root, *identity[1:], interval_ticks=interval, **options))
            if randomized and report['scene_replay'] != qualification['scene_replay']:
                raise ValueError('Independent physical replay changed the qualified scene')
            return report

        stage = 'visual'
        reused = previous.get('visual_reused', False) if visual_ok else False
        result['visual_replay'] = previous.get('visual_replay') if visual_ok else None
        visual_audit = previous.get('visual_audit') if visual_ok else None
        if args.reuse is not None and not visual_ok:
            cached = episode_path(args.reuse, job)
            if cached.is_file():
                try:
                    audit_identity(cached, job, plan_sha, VISUAL_TICKS, seed=seed)
                    visual.parent.mkdir(parents=True, exist_ok=True)
                    temporary = visual.with_suffix('.cache.part')
                    shutil.copyfile(cached, temporary)
                    temporary.replace(visual)
                    cached_protocol = audit_identity(visual, job, plan_sha, VISUAL_TICKS, seed=seed)
                    if cached_protocol not in {STRICT_REPLAY, protocol}:
                        raise ValueError(f'Incompatible cached replay protocol: {cached_protocol}')
                    visual_audit = inspect_visual(visual, cached_protocol)
                    result['visual_replay'] = verify(visual_root, VISUAL_TICKS)
                    reused = visual_ok = True
                except (OSError, ValueError, KeyError, RuntimeError) as error:
                    result['cache_rejected'] = str(error)
        if not visual_ok:
            rendered = render_episode(identity[0], visual_root, *identity[1:], interval_ticks=VISUAL_TICKS,
                                      save_video=args.video, **options)
            visual_audit = compact(rendered) if rendered else None
        visual_protocol = audit_identity(visual, job, plan_sha, VISUAL_TICKS, seed=seed)
        if not reused and visual_protocol != protocol:
            raise ValueError('Rendered RGB protocol does not match the requested source')
        if randomized and not reused:
            import h5py

            with h5py.File(visual, 'r') as artifact:
                if json.loads(artifact.attrs['scene_replay_json']) != qualification['scene_replay']:
                    raise ValueError('Rendered RGB uses a different scene from the qualified replay')
        result['visual_audit'] = visual_audit or inspect_visual(visual, visual_protocol)
        if (not randomized or args.verify_replay) and (not visual_ok or result['visual_replay'] is None):
            result['visual_replay'] = verify(visual_root, VISUAL_TICKS)
        result.update(visual_reused=reused, visual_content=visual_content or artifact_content(visual))

        stage = 'controls'
        if not control_content:
            export_controls_episode(identity[0], visual_root, controls_root, *identity[1:],
                                    interval_ticks=CONTROL_TICKS, **options)
        if audit_identity(control, job, plan_sha, CONTROL_TICKS) != protocol:
            raise ValueError('Dense control protocol differs from the requested source')
        result['controls_audit'] = compact(audit_control_episode(
            control, visual_path=visual, source_path=files['hdf5'], interval_ticks=CONTROL_TICKS, protocol=protocol))
        if args.verify_replay:
            result['controls_replay'] = verify(controls_root, CONTROL_TICKS)
        stage = 'quality'
        quality = audit_quality(control, expected_dt=CONTROL_INTERVAL_S, camera_keys=(), rgb_path=visual)
        if quality['exclude']:
            raise ValueError(f"Action quality failed: {', '.join(quality['hard_failures'])}")
        result['quality'] = {key: quality[key] for key in (
            'task', 'subset', 'episode', 'frames', 'exclude', 'bad_transition_indices',
            'transition_coverage', 'review_flags',
        )}
        result['control_content'] = control_content or artifact_content(control)
        stage = 'metadata'
        copy_inputs(files, visual)
        if source_identity(args, job, files)[2] != binding:
            raise ValueError('Source inputs changed during replay')
        result.update(status='accepted_reused' if reused else 'accepted_rerendered', deep_verified=args.verify_replay)
    except Exception as error:
        result.update(status='unresolved', stage=stage, error=f'{type(error).__name__}: {error}')
    return save_status(args, dest, result)


def publish(args, jobs):
    """Publish the loader manifests only after all original IDs have outcomes."""
    rgb, controls = args.output / 'rgb', args.output / 'controls'
    population_path = rgb / '_preparation' / 'training_population.json'
    quality_path = rgb / '_metadata' / 'action_quality.json'
    rows = []
    run_id = getattr(args, 'run_id', None)
    for job in jobs:
        identity = {key: job[key] for key in ('task', 'subset', 'episode')}
        row = status(args, job)
        if not row or (run_id and row.get('run_id') != run_id):
            row = dict(**identity, status='unresolved', stage='worker', error='Worker did not complete the episode')
        rows.append(row)
    accepted = [row for row in rows if row['status'] in ACCEPTED]
    excluded = [row for row in rows if row['status'] in EXCLUDED]
    unresolved = [row for row in rows if row['status'] == 'unresolved']
    counts = Counter(row['status'] for row in rows)
    complete = not unresolved
    write_json(args.output / 'accepted_manifest.json', dict(
        schema='jam.robotwin.accepted.v1', complete=complete, counts=dict(counts), expected_source_ids=len(jobs),
        episodes=[{key: row[key] for key in ('task', 'subset', 'episode', 'status')} for row in accepted],
        excluded=[{key: row[key] for key in ('task', 'subset', 'episode', 'status', 'error')} for row in excluded],
        unresolved=[{key: row[key] for key in ('task', 'subset', 'episode', 'stage', 'error')} for row in unresolved]))
    if not complete or ({job['subset'] for job in jobs} != {row['subset'] for row in accepted}):
        return False

    selected = {job_key(row) for row in accepted}
    actual = {}
    for root in (rgb, controls):
        actual[root] = {path.relative_to(root).as_posix().replace('/data/', '/').removesuffix('.hdf5')
                        for path in root.glob('*/*/data/episode*.hdf5') if path.is_file()}
    if any(values != selected for values in actual.values()):
        raise ValueError('Recording folders differ from the accepted episode list')
    quality_controls = os.path.relpath(controls, quality_path.parent)
    write_json(quality_path, dict(
        schema='jam.robotwin.action_quality.v1', data_root=quality_controls, controls_root=quality_controls,
        visual_root=os.path.relpath(rgb, quality_path.parent),
        expected_dt_s=CONTROL_INTERVAL_S, thresholds=asdict(QualityThresholds()),
        summary=dict(episodes=len(accepted),
                     bad_transitions=sum(len(row['quality']['bad_transition_indices']) for row in accepted),
                     total_transitions=sum(row['quality']['transition_coverage']['total'] for row in accepted)),
        episodes=[row['quality'] for row in accepted]))
    write_json(population_path, dict(
        schema='jam.robotwin.training_population.v1', complete=True,
        controls_root=os.path.relpath(controls, population_path.parent),
        quality_report=os.path.relpath(quality_path, population_path.parent),
        counts=dict(Counter('clean' if row['subset'] == CLEAN else 'random' for row in accepted)),
        episodes=[{key: row[key] for key in ('task', 'subset', 'episode')} for row in accepted]))
    return True


def worker(args, queue, slot):
    from eval.robotwin.render_preflight import ensure_render_process_environment
    ensure_render_process_environment()

    import cv2
    import torch
    from eval.robotwin.prepare import claim_job
    from eval.robotwin.runtime import configure_sapien_render_device

    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    torch.cuda.set_device(0)
    configure_sapien_render_device('cuda:0')
    print(json.dumps(build_context()), flush=True)
    jobs = read_json(queue / 'jobs.json')
    args.run_id = (queue / 'run-id').read_text()
    beat, cursor = queue / f'{slot}.json', queue / 'next'
    write_json(beat, {})
    while (idx := claim_job(cursor, len(jobs))) is not None:
        job = jobs[idx]
        write_json(beat, dict(job=job, started_at=time.monotonic()))
        row = prepare_job(args, job)
        print(json.dumps({key: row[key] for key in ('task', 'subset', 'episode', 'status', 'stage', 'error')
                          if key in row}), flush=True)
        write_json(beat, {})


def run_workers(args, jobs, argv):
    logs = args.output / '_preparation' / 'logs'
    logs.mkdir(parents=True, exist_ok=True)

    processes = ProcessGroups()
    with tempfile.TemporaryDirectory(prefix='jam-robotwin-') as tmp:
        queue = Path(tmp)
        write_json(queue / 'jobs.json', jobs)
        (queue / 'next').write_text('0')
        (queue / 'run-id').write_text(args.run_id)
        children = {}

        def launch(slot, gpu):
            environment = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=gpu,
                               OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1',
                               JAM_ROBOTWIN_SOURCE_ASSETS=str(args.source_assets))
            environment.pop('JAM_RENDER_ENV_READY', None)
            command = [args.python, '-u', '-m', 'data_processing.robotwin_data', 'prepare', *argv,
                       '--worker', str(queue), str(slot)]
            with (logs / f'gpu{gpu}_{slot}.log').open('a') as log:
                children[slot] = processes.start(command, env=environment, stdout=log, stderr=subprocess.STDOUT)

        slots = [gpu for gpu in args.devices for _ in range(args.workers_per_gpu)]
        print(f'Preparing {len(jobs)} original episodes on {len(slots)} workers. Logs: {logs}', flush=True)
        next_update = time.monotonic() + 30
        try:
            for slot, gpu in enumerate(slots):
                launch(slot, gpu)
            while children:
                for slot, process in list(children.items()):
                    beat = read_json(queue / f'{slot}.json', default={})
                    active = beat.get('job')
                    timed_out = active is not None and time.monotonic() - beat['started_at'] > args.timeout
                    if timed_out and process.poll() is None:
                        processes.stop([process])
                    rc = process.poll()
                    if rc is None:
                        continue
                    if rc == 0 and not timed_out:
                        del children[slot]
                        continue
                    if active is None:
                        raise RuntimeError(f'Worker {slot} exited with status {rc}; see {logs}')
                    row = status(args, active)
                    if row.get('run_id') != args.run_id:
                        error = 'timeout' if timed_out else f'exit {rc}'
                        save_status(args, report_path(args.output, active), dict(
                            **active, status='unresolved', stage='worker', error=error))
                    processes.stop([process])
                    write_json(queue / f'{slot}.json', {})
                    if int((queue / 'next').read_text() or '0') < len(jobs):
                        launch(slot, slots[slot])
                    else:
                        del children[slot]
                if children:
                    if time.monotonic() >= next_update:
                        claimed = (queue / 'next').read_text() or '0'
                        print(f'Claimed {claimed}/{len(jobs)} episodes with {len(children)} workers active', flush=True)
                        next_update = time.monotonic() + 30
                    time.sleep(1)
        finally:
            processes.stop()


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__)
    source_options(parser)
    parser.add_argument('--reuse', type=Path, help='Previously rendered RGB root to verify and reuse')
    parser.add_argument('--devices', default='0', help='Comma-separated physical GPU indices')
    parser.add_argument('--workers-per-gpu', type=int, default=1)
    parser.add_argument('--timeout', type=float, default=3600, help='Episode timeout in seconds')
    parser.add_argument('--python', default=os.environ.get('JAM_ROBOTWIN_PYTHON', sys.executable))
    parser.add_argument('--verify-replay', action='store_true', help='Independently replay every exported RGB and control state')
    parser.add_argument('--video', action='store_true', help='Also write MP4 previews for newly rendered RGB')
    parser.add_argument('--worker', nargs=2, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    args.devices = args.devices.split(',')
    if (not all(gpu.isdecimal() for gpu in args.devices) or len(set(args.devices)) != len(args.devices)
            or args.workers_per_gpu < 1 or not math.isfinite(args.timeout) or args.timeout <= 0):
        parser.error('Use distinct GPU indices, a positive worker count, and a finite positive timeout')
    for name in ('source', 'output', 'source_assets', 'reuse'):
        value = getattr(args, name)
        if value is not None:
            setattr(args, name, value.expanduser().resolve())
    for path in (args.source, args.source_assets, args.reuse):
        if path and (args.output == path or path in args.output.parents or args.output in path.parents):
            parser.error('Output must be separate from the original recordings, asset metadata and cache')
    return args


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    args = parse_args(argv)
    if args.worker:
        worker(args, Path(args.worker[0]), args.worker[1])
        return 0
    result = inventory(args.source, tasks=args.tasks, subsets=args.subsets, episodes=args.episodes,
                       source_assets=args.source_assets)
    jobs = result['episodes']
    result['build'] = build_context()
    args.output.mkdir(parents=True, exist_ok=True)
    preparation = args.output / '_preparation'
    preparation.mkdir(exist_ok=True)
    with interrupt_signals(), (preparation / 'run.lock').open('a+') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        inventory_file = preparation / 'inventory.json'
        old = read_json(inventory_file, default={})
        if old:
            if [job_key(j) for j in old['episodes']] != [job_key(j) for j in jobs]:
                raise ValueError('Use a different output for a different episode selection')
        elif any((args.output/root).exists() for root in ('rgb', 'controls')):
            raise ValueError('Use a new output directory and point --reuse at the previous RGB root')
        write_json(inventory_file, result)
        # The training adapter rejects this incomplete population until publication.
        write_json(args.output/'rgb/_preparation/expected.json', [
            {key: job[key] for key in ('task', 'subset', 'episode')} for job in jobs])
        (args.output/'rgb/_preparation/training_population.json').unlink(missing_ok=True)
        (args.output/'rgb/_metadata/action_quality.json').unlink(missing_ok=True)
        args.run_id = uuid4().hex
        pending = []
        for job in jobs:
            if job['missing']:
                save_status(args, report_path(args.output, job), dict(
                    task=job['task'], subset=job['subset'], episode=job['episode'],
                    status='unresolved', stage='source', error=', '.join(job['missing'])))
            else:
                pending.append({key: job[key] for key in ('task', 'subset', 'episode')})
        try:
            if pending:
                run_workers(args, pending, argv)
        finally:
            complete = publish(args, jobs)
            if complete:
                (args.output/'rgb/_preparation/expected.json').unlink(missing_ok=True)
        print(json.dumps(read_json(args.output/'accepted_manifest.json')['counts']), flush=True)
        return 0 if complete else 1


if __name__ == '__main__':
    raise SystemExit(main())
