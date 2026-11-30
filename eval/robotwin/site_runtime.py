"""Reconstruct saved RoboTwin scenes using the producer's candidate ordering."""
from __future__ import annotations

from copy import deepcopy
from importlib import import_module
import json
from pathlib import Path

from eval.robotwin import cases, qualify as q

ORDERED_TASKS = ('place_a2b_left', 'place_a2b_right', 'place_object_scale', 'place_object_stand', 'put_object_cabinet')


def _equal(actual, expected, what):
    if actual != expected:
        raise ValueError(f'{what} differs from the saved cases')


def validate_scene_inputs(qualified, *, robotwin_root=None):
    """Check scene inputs and record the configuration that determines the budget."""
    from eval.robotwin.runtime import validate_runtime_assets

    root = validate_runtime_assets(robotwin_root or q.PROJECT_ROOT/'third_party/robotwin')
    suite = qualified['task_config']
    suite_file = f'task_config/{suite}.yml'
    config_files = (suite_file, 'task_config/_eval_step_limit.yml',
                    'task_config/_embodiment_config.yml', 'task_config/_camera_config.yml')
    config = {name: cases.file_sha256(root/name) for name in config_files}
    _equal(config[suite_file], qualified['task_config_sha256'], f'{suite} configuration')
    archived_configs = qualified.get('robotwin_files_sha256', {})
    for name in config:
        if name in archived_configs:
            _equal(config[name], archived_configs[name], name)
    order = qualified.get('native_model_id_order')
    if not isinstance(order, dict):
        raise ValueError('Saved cases lack object candidate order')
    if 'native_model_id_order_sha256' in qualified:
        _equal(cases.digest_json(order), qualified['native_model_id_order_sha256'], 'saved candidate order')
    local = q._native_model_id_order(root)
    for family, wanted in order.items():
        actual = local.get(family, [])
        if (not isinstance(wanted, list) or not wanted or any(type(v) is not int for v in wanted)
                or len(set(wanted)) != len(wanted) or len(set(actual)) != len(actual)
                or set(actual) != set(wanted)):
            raise ValueError(f'Object candidate IDs differ for {family}')
    return dict(task_config=suite, config_sha256=config,
                effective_native_model_id_order=deepcopy(order))


class _CandidateGlob:
    def __init__(self, native, order, root):
        self.native, self.order, self.root = native, deepcopy(order), Path(root).resolve()

    def __getattr__(self, name):
        return getattr(self.native, name)

    def glob(self, pattern, *args, **kwargs):
        files = self.native.glob(pattern, *args, **kwargs)
        path = Path(pattern)
        if path.name != 'model_data*.json':
            return files
        family = path.parent.name
        if family not in self.order or path.parent.resolve() != self.root/'assets/objects'/family:
            return files
        ids, ignored = {}, []
        for file in files:
            try:
                value = int(Path(file).name.replace('model_data', '').replace('.json', ''))
            except ValueError:
                ignored.append(file)
                continue
            if value in ids:
                raise ValueError(f'Duplicate native model candidate: {family}/{value}')
            ids[value] = file
        if set(ids) != set(self.order[family]):
            raise ValueError(f'Model candidate population changed after site preflight: {family}')
        return [ids[value] for value in self.order[family]]+ignored


def install_candidate_order(task, order, *, robotwin_root=None):
    """Replace only the affected task module's glob binding, with no RNG draws."""
    if task not in ORDERED_TASKS:
        return
    root = Path(robotwin_root or q.PROJECT_ROOT/'third_party/robotwin').resolve()
    module = import_module(f'envs.{task}')
    native = module.glob.native if isinstance(module.glob, _CandidateGlob) else module.glob
    module.glob = _CandidateGlob(native, order, root)


def verify_scene_objects(env, record):
    """Check frozen object identities without running expert plans or sampling."""
    task, info = record['task'], record['episode_info']
    objects = {}
    if task in ('place_a2b_left', 'place_a2b_right'):
        for letter in ('A', 'B'):
            objects['{'+letter+'}'] = f'{getattr(env, "selected_modelname_"+letter)}/base{getattr(env, "selected_model_id_"+letter)}'
    elif task in ORDERED_TASKS:
        key = '{B}' if task == 'place_object_scale' else '{A}'
        objects[key] = f'{env.selected_modelname}/base{env.selected_model_id}'
    for key, actual in objects.items():
        _equal(actual, info['info'].get(key), f'scene object {task}/{key}')
    for key in ('texture_info', 'cluttered_table_info'):
        actual = json.loads(json.dumps(env.info[key], default=q._numpy_json, allow_nan=False))
        _equal(cases.digest_json(actual), cases.digest_json(info[key]), f'scene context {task}/{key}')
    return dict(objects=objects, frozen_context_verified=True)
