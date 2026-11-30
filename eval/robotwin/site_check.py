"""Audit a receiving site against immutable qualified cases, without experts."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys

from eval.robotwin import cases
from eval.robotwin.site_runtime import (
    ORDERED_TASKS, install_candidate_order, validate_scene_inputs, verify_scene_objects,
)


def _toolchain_context():
    def version(command):
        if not command or not command[0]:
            return None
        try:
            return subprocess.run(command, check=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  text=True, timeout=10).stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
    cuda_home = os.environ.get('CUDA_HOME')
    nvcc = str(Path(cuda_home)/'bin/nvcc') if cuda_home else shutil.which('nvcc')
    return dict(cuda_home=cuda_home, torch_cuda_arch_list=os.environ.get('TORCH_CUDA_ARCH_LIST'),
                compiler=version([*shlex.split(os.environ.get('CXX', 'c++')), '--version']),
                nvcc=version([nvcc, '--version']), scope='currently-available-tools;not-a-record-of-how-installed-binaries-were-built')


def _scene_snapshot(env):
    import numpy as np

    def array(value):
        data = np.ascontiguousarray(value)
        from hashlib import sha256
        if not np.isfinite(data).all():
            raise ValueError('Nonfinite initial scene state')
        return dict(dtype=data.dtype.str, shape=list(data.shape), values=data.tolist(), sha256=sha256(data.tobytes()).hexdigest())
    actors = []
    for actor in env.scene.get_all_actors():
        pose, velocities = actor.get_pose(), []
        for body in actor.get_components():
            if callable(getattr(body, 'get_linear_velocity', None)) and callable(getattr(body, 'get_angular_velocity', None)):
                velocities.append(dict(linear_velocity=array(body.get_linear_velocity()),
                                       angular_velocity=array(body.get_angular_velocity())))
        actors.append(dict(name=actor.get_name(), p=array(pose.p), q=array(pose.q), rigid_velocities=velocities))
    articulations = []
    for actor in env.scene.get_all_articulations():
        pose = actor.get_root_pose()
        articulations.append(dict(name=actor.get_name(), p=array(pose.p), q=array(pose.q),
            linear_velocity=array(actor.get_root_linear_velocity()), angular_velocity=array(actor.get_root_angular_velocity()),
            qpos=array(actor.get_qpos()), qvel=array(actor.get_qvel())))
    return dict(actors=sorted(actors, key=lambda value: value['name']),
                articulations=sorted(articulations, key=lambda value: value['name']))


def _gpu_scenes(manifest, site, *, tasks, episodes, report):
    """Reconstruct selected saved seeds twice; never execute expert plans."""
    import torch
    from eval.robotwin.planner_kernels import active_kernel_report
    from eval.robotwin.planner_state import install_model_planner, reset_robot_planners
    from eval.robotwin.runtime import create_task_environment, robotwin_runtime_context, configure_sapien_render_device

    torch.cuda.set_device(0)
    configure_sapien_render_device('cuda:0')
    install_model_planner()
    device = torch.cuda.get_device_properties(0)
    report['gpu'] = dict(name=device.name, architecture=f'sm_{device.major}{device.minor}',
                         torch=torch.__version__, cuda=torch.version.cuda)
    report['lbfgs_kernel'] = active_kernel_report()
    report['scene_checks'] = []
    for task in tasks:
        for record in [r for r in manifest['records'] if r['task'] == task and r['episode_id'] < episodes]:
            item = dict(task=task, episode_id=record['episode_id'], seed=record['seed'],
                        case_sha256=record['case_sha256'], repeats=[])
            report['scene_checks'].append(item)
            for repeat in range(2):
                env = None
                with robotwin_runtime_context():
                    try:
                        env, arguments = create_task_environment(task, task_config=manifest['suite'])
                        install_candidate_order(task, site['effective_native_model_id_order'])
                        env.setup_demo(now_ep_num=record['episode_id'], seed=record['seed'], is_test=True, **arguments)
                        reset = reset_robot_planners(env.robot)
                        identity = verify_scene_objects(env, record)
                        snapshot = _scene_snapshot(env)
                        item['repeats'].append(dict(scene_identity=identity, planner_reset=reset,
                            initial_state=snapshot, initial_state_sha256=cases.digest_json(snapshot)))
                    finally:
                        if env is not None:
                            env.close_env()
            item['same_site_initial_state_bitwise'] = item['repeats'][0]['initial_state_sha256'] == item['repeats'][1]['initial_state_sha256']
            if not item['same_site_initial_state_bitwise']:
                raise RuntimeError(f'Initial state changed on repeated setup: {task}/{record["episode_id"]}')
            print(f'[site-check] {task}/{record["episode_id"]}: frozen objects/context and repeated initial state passed', flush=True)


def check_site(path, *, output, gpu=False, tasks=None, episodes=1):
    path = Path(path).expanduser().resolve()
    output = Path(output).expanduser().resolve()
    if output.is_relative_to(path.parent):
        raise ValueError('Site reports must be outside the frozen case directory')
    report = dict(schema_version=1, complete=False, cpu_runtime_verified=False,
                  gpu_checked=False, cross_hardware_bitwise_verified=False,
                  scope='case-records-and-scene-inputs;GPU-repeats-poses-joints-velocities-on-this-site')
    try:
        manifest = cases.load_manifest(path, verify_artifacts=False)
        report.update(case_set_sha256=manifest['case_set_sha256'], qualified_population=len(manifest['records']),
                      python_executable=sys.executable)
        report['toolchain_context'] = _toolchain_context()
        site = validate_scene_inputs(manifest['runtime_identity'])
        report.update(cpu_runtime_verified=True, site_runtime=site, site_runtime_sha256=cases.digest_json(site))
        if gpu:
            if tasks is None:
                tasks = [task for task in ORDERED_TASKS if task in manifest['tasks']] or manifest['tasks'][:1]
            if not tasks or len(set(tasks)) != len(tasks) or not set(tasks).issubset(manifest['tasks']):
                raise ValueError('GPU check tasks must be a unique subset of the saved cases')
            if type(episodes) is not int or not 1 <= episodes <= manifest['episodes_per_task']:
                raise ValueError('GPU check episode count is outside the saved population')
            _gpu_scenes(manifest, site, tasks=tasks, episodes=episodes, report=report)
            if len(report.get('scene_checks', [])) != len(tasks)*episodes:
                raise ValueError('GPU scene checks did not cover the selected saved cases')
            report['gpu_checked'] = True
        report['complete'] = True
        cases.atomic_write_bytes(output, cases.json_bytes(report))
        return report
    except BaseException as error:
        report['error'] = repr(error)
        cases.atomic_write_bytes(output, cases.json_bytes(report))
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cases', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--gpu-check', action='store_true', help='Use visible CUDA device 0 to reconstruct saved scenes twice')
    parser.add_argument('--tasks', nargs='+', choices=cases.OFFICIAL_TASKS, default=None,
                        help='Defaults to available ordering-sensitive tasks, or one available task')
    parser.add_argument('--episodes-per-task', type=int, default=1)
    args = parser.parse_args()
    if args.gpu_check:
        from eval.robotwin.eval_manager import ensure_render_process_environment
        ensure_render_process_environment()
    result = check_site(args.cases, output=args.output, gpu=args.gpu_check,
                        tasks=args.tasks, episodes=args.episodes_per_task)
    print(json.dumps({key: value for key, value in result.items()
                      if key not in ('site_runtime', 'scene_checks')}, indent=2))


if __name__ == '__main__':
    main()
