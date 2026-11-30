"""Run JAM on an ordered prefix of expert-qualified RoboTwin cases."""
from __future__ import annotations

import argparse
import fcntl
import json
from math import gcd, isclose
from pathlib import Path

from eval.robotwin import cases
from eval.robotwin.planner_state import PLANNER_RESET_VERSION, UPDATE_BEST_VERSION, COST_RESET_VERSION
from eval.robotwin.planner_kernels import LBFGS_KERNEL_VERSION, validate_kernel_report
from eval.processes import interrupt_signals


def _profile(suite, *, smoke=False):
    return dict(schema_version=1, profile='smoke' if smoke else 'reference',
        protocol_id=f'jam-official-{suite}-seed0-reference3-v1' + ('-smoke' if smoke else '') + '-planner-safe-v5',
        suite=suite, selection_id=f'robotwin-official-{suite}-seed0-native-v1',
        evaluation_seed=0, candidate_start=100000, weights='EMA', amp='off',
        context_frames=12, plan_horizon=24, replan_steps=24, model_seed=42,
        instruction='frozen_seen', step_budget='reference', planner_reset_version=PLANNER_RESET_VERSION, update_best_version=UPDATE_BEST_VERSION,
        cost_reset_version=COST_RESET_VERSION, lbfgs_kernel_version=LBFGS_KERNEL_VERSION,
        tasks='official_subset' if smoke else 50, episodes_per_task=1 if smoke else 100)


def smoke_protocol(suite):
    """Explicit small-population API; its summary can never be formal SR."""
    if suite not in cases.SUITES:
        raise ValueError('Unsupported smoke suite')
    return _profile(suite, smoke=True)


def _selected_episodes(manifest, trials=None, *, limit=100):
    available = min(manifest['episodes_per_task'], limit)
    count = available if trials is None else trials
    if type(count) is not int or not 1 <= count <= available:
        raise ValueError('trials must be an integer within the qualified case population')
    return list(range(count))


def validate_protocol(protocol, manifest):
    suite = manifest['suite']
    smoke = protocol.get('profile') == 'smoke'
    expected = _profile(suite, smoke=smoke)
    if protocol != expected:
        raise ValueError('Protocol differs from the fixed official inference/selection contract')
    cases.validate_manifest(manifest, require_full=False)
    if (manifest['protocol_id'] != protocol['selection_id'] or manifest['evaluation_seed'] != 0
            or manifest['suite'] != protocol['suite']):
        raise ValueError('Case selection/population differs from protocol')
    return protocol


def validate_checkpoint(path, *, completed_batches=None):
    """Validate the EMA export and its current-pose and command-delta statistics.

    No model/backbone constructors, device queries or statistics fitting occur.
    The export's batch count is authoritative; Lightning global_step is unused.
    """
    import torch
    from omegaconf import OmegaConf
    from jam.checkpoint import FORMAT_VERSION, _release_action_metadata, validate_prefix_contract
    from jam.config import validate_config
    from jam.action_normalization import action_transform_parameters
    from jam.command_delta import validate_statistics
    from jam.inference import InferenceSettings

    path = Path(path).expanduser().resolve()
    payload = torch.load(path, map_location='cpu', mmap=True, weights_only=False)
    if payload.get('jam_format_version') != FORMAT_VERSION:
        raise ValueError('Unsupported release checkpoint format')
    marker_path = path.parent/'checkpoint_manifest.json'
    marker = json.loads(marker_path.read_text()) if marker_path.is_file() else {}
    count = payload.get('jam_completed_batches')
    if count is None and marker.get('checkpoint') == path.name:
        count = marker.get('completed_batches')
    if completed_batches is not None and (type(count) is not int or count != completed_batches):
        raise ValueError('Checkpoint completed_batches differs from requested batches')
    cfg = OmegaConf.create(payload['jam_config'])
    validate_config(cfg)
    validate_prefix_contract(payload, cfg)
    if cfg.data.adapter != 'robotwin':
        raise ValueError('Expected a RoboTwin checkpoint')
    metadata = _release_action_metadata(payload, cfg)
    state = payload.get('jam_ema_state')
    if not isinstance(state, dict) or not state:
        raise ValueError('Checkpoint has no EMA state')
    settings = InferenceSettings.from_config(cfg, 'robotwin', context_frames=12)
    if (not isclose(settings.control_fps / settings.native_fps, 3.)
            or 3 * gcd(8, settings.observation_stride) != 6):
        raise ValueError('Checkpoint requires RGB on the native three-target grid and a six-target capture stride')
    if (settings.action_horizon != 24 or int(cfg.action_history.replan_steps) != 24
            or int(cfg.train.context_length) != 12):
        raise ValueError('Checkpoint requires context12 and H24/replan24')
    stats = {name: state.get(f'action_head.action_{name}') for name in ('min', 'max', 'center', 'scale')}
    for name, tensor in stats.items():
        if not torch.is_tensor(tensor) or tensor.shape != (16,) or not torch.isfinite(tensor).all():
            raise ValueError(f'Invalid checkpoint current statistics: {name}')
    if (stats['max'] < stats['min']).any():
        raise ValueError('Unordered checkpoint action min/max')
    action_transform_parameters(stats, mode=cfg.action_head.normalization.mode,
        std_floor=cfg.action_head.normalization.std_floor, adapter='robotwin', entity_dim=8)
    if (not (stats['center'].reshape(2, 8)[:, 3:7] == 0).all()
            or not (stats['scale'].reshape(2, 8)[:, 3:7] == 1).all()):
        raise ValueError('Invalid absolute current-pose quaternion statistics coordinates')
    future = validate_statistics(metadata.get('command_delta'), horizon=24, action_fps=settings.control_fps)
    future_keys = {name for name in state if name.startswith('action_head.future_')
                   and '.' not in name.removeprefix('action_head.')}
    if future_keys != {'action_head.future_center', 'action_head.future_scale'}:
        raise ValueError('Invalid command_delta future statistics buffers')
    future_affine = {name: state.get(f'action_head.future_{name}') for name in ('center', 'scale')}
    if (any(not torch.is_tensor(tensor) or tensor.shape != (16,) for tensor in future_affine.values())
            or not (future_affine['center'].reshape(2, 8)[:, 3:7] == 0).all()
            or not (future_affine['scale'].reshape(2, 8)[:, 3:7] == 1).all()):
        raise ValueError('Invalid command_delta future affine shape/rotation coordinates')
    action_transform_parameters(future_affine,
        mode=cfg.action_head.normalization.mode, std_floor=cfg.action_head.normalization.std_floor,
        adapter='robotwin', entity_dim=8)
    backbone_files = {}
    for section in ('vision_backbone', 'instruction_conditioner'):
        raw = Path(str(cfg[section].name_or_path)).expanduser()
        root = raw if raw.is_absolute() else path.parent/raw
        if not root.is_dir():
            continue  # A Hub identifier is resolved by the model loader.
        if not (root/'config.json').is_file():
            raise ValueError(f'Missing {section} config.json')
        for child in sorted(root.iterdir()):
            if child.is_file() and child.suffix in ('.json', '.txt', '.model'):
                backbone_files[f'{section}/{child.name}'] = cases.file_sha256(child)
    checkpoint_sha256 = cases.file_sha256(path)
    if marker.get('checkpoint') == path.name and marker.get('exported_sha256') not in (None, checkpoint_sha256):
        raise ValueError('Checkpoint bytes differ from the export ID')
    return dict(sha256=checkpoint_sha256, weights='EMA', completed_batches=count,
                config_sha256=cases.digest_json(payload['jam_config']),
                backbone_metadata_sha256=cases.digest_json(backbone_files),
                target_representation='command_delta', last_action=True,
                action_statistics_id=metadata['statistics_id'],
                future_statistics_id=future['statistics_id'])


def selection_identity(manifest, episode_ids=None):
    """Bind an ordered episode subset to its complete, unmodified parent seal."""
    selected = list(range(manifest['episodes_per_task'])) if episode_ids is None else list(episode_ids)
    if (not selected or any(type(i) is not int or not 0 <= i < manifest['episodes_per_task'] for i in selected)
            or selected != sorted(set(selected))):
        raise ValueError('Invalid selected episode IDs')
    records = {(r['task'], r['episode_id']): r for r in manifest['records']}
    selection = dict(case_set_sha256=manifest['case_set_sha256'], selected_episode_ids=selected,
        selected_case_sha256=[records[task, episode]['case_sha256']
            for task in manifest['tasks'] for episode in selected])
    selection['selected_subset_sha256'] = cases.digest_json(selection)
    return selection


def validate_results(rows, manifest, *, episode_ids=None, require_complete=True, allow_runtime_errors=False, step_budget=None):
    """Normalize order only after rejecting every duplicate and wrong identity."""
    selected = selection_identity(manifest, episode_ids)['selected_episode_ids']
    expected = {(r['task'], r['episode_id']): r for r in manifest['records'] if r['episode_id'] in selected}
    found = {}
    errors = []
    for row in rows:
        key = (row.get('task'), row.get('episode_id'))
        if type(key[1]) is not int or key not in expected or key in found:
            raise ValueError(f'Unexpected or duplicate terminal case: {key}')
        record = expected[key]
        for name in ('seed', 'case_sha256', 'instruction', 'instruction_sha256'):
            if row.get(name) != record[name] or (name == 'seed' and type(row.get(name)) is not int):
                raise ValueError(f'Terminal case {name} differs: {key}')
        termination = row.get('termination_reason')
        if (termination not in ('success', 'step_limit', 'execution_error')
                or type(row.get('success')) is not bool or not isinstance(row.get('error'), str)
                or type(row.get('steps')) is not int or row['steps'] < 0):
            raise ValueError(f'Missing or invalid terminal record: {key}')
        if (termination == 'success') != row['success']:
            raise ValueError(f'Inconsistent terminal success: {key}')
        if step_budget is not None and row.get('step_budget') != step_budget:
            raise ValueError(f'Terminal step budget differs: {key}')
        if row['error'] or termination == 'execution_error' or row.get('policy_session_error'):
            errors.append(key)
        else:
            reset = row.get('planner_reset')
            if (not isinstance(reset, dict) or reset.get('version') != PLANNER_RESET_VERSION
                    or reset.get('update_best_version') != UPDATE_BEST_VERSION
                    or reset.get('reset_seed') is not True or reset.get('arms') != ['left', 'right']
                    or type(reset.get('unique_motion_gens')) is not int
                    or reset['unique_motion_gens'] not in (1, 2)):
                raise ValueError(f'Missing or invalid terminal planner reset report: {key}')
            if reset.get('lbfgs_kernel_version') != LBFGS_KERNEL_VERSION:
                raise ValueError(f'Missing or invalid terminal LBFGS kernel version: {key}')
            if (reset.get('cost_reset_version') != COST_RESET_VERSION
                    or type(reset.get('unique_bound_costs')) is not int
                    or reset['unique_bound_costs'] <= 0):
                raise ValueError(f'Missing or invalid terminal cost reset report: {key}')
            validate_kernel_report(reset.get('lbfgs_kernel'))
        found[key] = row
    if require_complete and set(found) != set(expected):
        raise ValueError(f'Missing terminal case records: {len(found)}/{len(expected)}')
    if errors and not allow_runtime_errors:
        raise RuntimeError(f'Terminal infrastructure/runtime errors: {errors}')
    return [found[key] for key in sorted(found)]


def freeze_inputs(output, *, cases_path, protocol_path, identity, resume=False):
    output = Path(output).resolve()
    manifest = cases.load_manifest(cases_path, verify_artifacts=False)
    protocol = json.loads(Path(protocol_path).read_text())
    if resume:
        previous = json.loads((output/'identity.json').read_text())
        changed = [key for key, value in identity.items() if previous.get(key) != value]
        if changed:
            raise ValueError(f'Cannot resume with changed evaluation identity: {changed}')
        if (cases.load_manifest(output/'cases.json', verify_artifacts=False) != manifest
                or json.loads((output/'protocol.json').read_text()) != protocol):
            raise ValueError('Cannot resume with changed frozen cases or protocol')
        return output
    if output.exists() and any(path.name != 'run.lock' for path in output.iterdir()):
        raise FileExistsError(f'Evaluation output is not empty: {output}')
    cases.atomic_write_bytes(output/'cases.json', cases.json_bytes(manifest))
    cases.atomic_write_bytes(output/'protocol.json', cases.json_bytes(protocol))
    # The identity is written last to mark a complete frozen input set.
    cases.atomic_write_bytes(output/'identity.json', cases.json_bytes(identity))
    return output


def check_inputs(args):
    manifest = cases.load_manifest(args.cases, verify_artifacts=getattr(args, 'verify_archive', False))
    if args.protocol is None:
        name = 'official_clean100.json' if manifest['suite'] == 'demo_clean' else 'official_randomized100.json'
        args.protocol = Path(__file__).resolve().parents[2]/'configs/eval'/name
    protocol = json.loads(Path(args.protocol).read_text())
    validate_protocol(protocol, manifest)
    selected = _selected_episodes(manifest, getattr(args, 'trials', None),
        limit=protocol['episodes_per_task'])
    checkpoint = validate_checkpoint(args.checkpoint, completed_batches=args.completed_batches)
    identity = dict(schema_version=2, case_set_sha256=manifest['case_set_sha256'],
        selection=selection_identity(manifest, selected), protocol_sha256=cases.digest_json(protocol),
        checkpoint=checkpoint, backend=args.backend, planner_reset_version=PLANNER_RESET_VERSION,
        update_best_version=UPDATE_BEST_VERSION, cost_reset_version=COST_RESET_VERSION,
        lbfgs_kernel_version=LBFGS_KERNEL_VERSION)
    return manifest, protocol, identity


def run(args):
    manifest, protocol, identity = check_inputs(args)
    if args.check:
        return dict(check=True, runtime_checked=False, formal_results=False, cases=len(manifest['records']),
            task_count=len(manifest['tasks']),
            qualified_population=len(manifest['records']),
            selected_population=len(manifest['tasks'])*len(identity['selection']['selected_episode_ids']),
            qualification_episodes_per_task=manifest['episodes_per_task'],
            episodes_per_task=len(identity['selection']['selected_episode_ids']), step_budget=protocol['step_budget'],
            planner_reset_version=PLANNER_RESET_VERSION, update_best_version=UPDATE_BEST_VERSION,
            cost_reset_version=COST_RESET_VERSION, lbfgs_kernel_version=LBFGS_KERNEL_VERSION, identity=identity)
    from eval.robotwin import eval_manager as manager
    from eval.robotwin.site_runtime import validate_scene_inputs
    manager.ensure_render_process_environment()
    identity['scene_inputs'] = validate_scene_inputs(manifest['runtime_identity'])
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    with (output/'run.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError(f'An evaluation is already running in {output}') from error
        return _run_cases(args, manifest, protocol, identity)


def _run_cases(args, manifest, protocol, identity):
    from eval.robotwin import eval_manager as manager

    output = freeze_inputs(args.output, cases_path=args.cases, protocol_path=args.protocol,
                           identity=identity, resume=args.resume)
    options = manager.build_parser().parse_args(['--jam_ckpt', str(Path(args.checkpoint).resolve()),
        '--cases', str(output/'cases.json'), '--output_dir', str(output/'eval'),
        '--eval_backend', args.backend, '--eval_devices', args.devices,
        '--tasks_per_gpu', str(args.workers_per_gpu), '--context_frames', '12',
        '--plan_horizon', '24', '--replan_steps', '24', '--seed', '42', '--amp', 'off',
        '--step_budget', protocol['step_budget'], '--use_ema', '--write_manifest',
        *(['--no_video'] if getattr(args, 'no_video', False) else []),
        *(['--resume'] if args.resume else [])])
    from eval.provenance import checkpoint_identity
    options._checkpoint_identity = dict(checkpoint_identity(args.checkpoint, include_sha256=False),
                                        sha256=identity['checkpoint']['sha256'])
    options.case_trials = len(identity['selection']['selected_episode_ids'])
    try:
        tasks, episodes = manager._resolve_selection(options)
        completed = [row for task in tasks for row in manager._resume_rows(options, task)]
        if len(completed) == len(tasks)*len(episodes):
            rows = manager._write_results(completed, output/'eval')
        elif args.backend == 'native':
            rows = manager.run_manager(options)
        else:
            from eval.robotwin.roboscope import run as run_roboscope
            rows = run_roboscope(options)
        rows = validate_results(rows, manifest, episode_ids=identity['selection']['selected_episode_ids'],
            step_budget=protocol['step_budget'])
        successes = sum(row['success'] for row in rows)
        summary = dict(complete=True, formal_results=protocol['profile'] == 'official',
            planner_reset_version=PLANNER_RESET_VERSION, update_best_version=UPDATE_BEST_VERSION,
            cost_reset_version=COST_RESET_VERSION, lbfgs_kernel_version=LBFGS_KERNEL_VERSION,
            lbfgs_kernel=rows[0]['planner_reset']['lbfgs_kernel'],
            lbfgs_builds=[json.loads(item) for item in sorted({
                json.dumps(row['planner_reset']['lbfgs_kernel'], sort_keys=True) for row in rows})],
            profile=protocol['profile'], protocol_id=protocol['protocol_id'], step_budget=protocol['step_budget'],
            case_set_sha256=manifest['case_set_sha256'], identity_sha256=cases.digest_json(identity),
            selected_subset_sha256=identity['selection']['selected_subset_sha256'],
            qualified_population=len(manifest['records']),
            qualification_episodes_per_task=manifest['episodes_per_task'],
            episodes_per_task=len(identity['selection']['selected_episode_ids']),
            task_count=len(manifest['tasks']),
            selected_episode_ids=identity['selection']['selected_episode_ids'],
            successes=successes, denominator=len(rows),
            recovery_files=[str(p.relative_to(output)) for p in (output/'eval/roboscope').rglob('events.jsonl')])
        summary['success_rate'] = successes/len(rows)
        summary['reference_success_rate'] = successes/len(rows)
        summary['full_case_population'] = len(identity['selection']['selected_episode_ids']) == manifest['episodes_per_task']
        summary['full_benchmark_population'] = len(manifest['tasks']) == 50 and len(identity['selection']['selected_episode_ids']) == 100
        cases.atomic_write_bytes(output/'summary.json', cases.json_bytes(summary))
        (output/'failure.json').unlink(missing_ok=True)
        return summary
    except BaseException as error:
        cases.atomic_write_bytes(output/'failure.json', cases.json_bytes(dict(complete=False, error=repr(error))))
        raise


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--completed-batches', type=int, default=None,
                        help='Optional check against the bundle batch count')
    parser.add_argument('--cases', type=Path, required=True)
    parser.add_argument('--protocol', type=Path, default=None,
                        help='Defaults to the Clean or Randomized reference3 profile')
    parser.add_argument('--trials', type=int, default=None,
                        help='First N expert-qualified cases per task; defaults to all cases')
    parser.add_argument('--devices', default='0')
    parser.add_argument('--workers-per-gpu', type=int, choices=range(1, 11), default=1)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--backend', choices=('native', 'roboscope'), default='roboscope',
                        help=argparse.SUPPRESS)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--verify-archive', action='store_true',
                        help='Also verify the original qualification ledgers and instruction files')
    parser.add_argument('--no-video', action='store_true', help='Disable RGB video recording')
    parser.add_argument('--portable-runtime', action='store_true', help=argparse.SUPPRESS)
    return parser


def main():
    with interrupt_signals():
        result = run(build_parser().parse_args())
    print(json.dumps({k: v for k, v in result.items() if k != 'identity'}, indent=2))


if __name__ == '__main__':
    main()
