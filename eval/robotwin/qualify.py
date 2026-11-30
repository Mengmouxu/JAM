"""Freeze native official expert-valid cases, independently of any policy model.

``--check`` only reads saved JSON/files. Generation uses one subprocess per
task, the original instruction generator, and the native task/planner object.
"""

from __future__ import annotations

import argparse
from copy import deepcopy
import glob
import hashlib
import importlib.metadata as metadata
from importlib.util import find_spec
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import tempfile
import time
import traceback
import uuid

from eval.processes import ProcessGroups, interrupt_signals

from . import cases


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_MAX_CANDIDATES = 10000
# Literal object_list union in the five pinned tasks with unsorted metadata
# globs: scale, stand, a2b left/right, and cabinet. Keep unrelated order out.
NATIVE_MODEL_ID_FAMILIES = (
    "047_mouse", "048_stapler", "050_bell", "057_toycar", "073_rubikscube",
    "075_bread", "077_phone", "079_remotecontrol", "081_playingcards",
    "086_woodenblock", "107_soap", "112_tea-box", "113_coffee-box",
)


def _write_json(path, value):
    cases.atomic_write_bytes(path, cases.json_bytes(value))


def _write_ledger(path, entries):
    data = "".join(json.dumps(entry, ensure_ascii=False, sort_keys=True, allow_nan=False) + "\n" for entry in entries)
    cases.atomic_write_bytes(path, data.encode("utf-8"))


def _exception(error):
    return dict(exception_type=type(error).__name__, exception_repr=repr(error),
                traceback="".join(traceback.format_exception(type(error), error, error.__traceback__)))


def _numpy_json(value):
    # Preserve complete vendor metadata while making NumPy scalar/array values
    # portable JSON. Unsupported objects fail instead of silently becoming text.
    import numpy as np
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(f"episode metadata is not JSON serializable: {type(value).__name__}")


def _manifest(tasks, records, *, suite, evaluation_seed, episodes, runtime_identity):
    return cases.seal_manifest(dict(
        schema_version=1, protocol_id=f"robotwin-official-{suite}-seed{evaluation_seed}-native-v1",
        suite=suite, evaluation_seed=evaluation_seed, episodes_per_task=episodes,
        tasks=list(tasks), runtime_identity=deepcopy(runtime_identity), records=records,
    ))


def _validate_request(tasks, suite, evaluation_seed, episodes, runtime_identity):
    if suite not in cases.SUITES:
        raise ValueError("suite must be demo_clean or demo_randomized")
    if not tasks or len(set(tasks)) != len(tasks) or not set(tasks).issubset(cases.OFFICIAL_TASKS):
        raise ValueError("tasks must be a unique subset of the exact official task set")
    for name, value, lower in (("evaluation_seed", evaluation_seed, 0), ("episodes", episodes, 1)):
        if type(value) is not int or value < lower:
            raise ValueError(f"{name} must be an integer >= {lower}")
    if not isinstance(runtime_identity, dict) or runtime_identity.get("task_config") != suite:
        raise ValueError("runtime identity task_config differs from the suite")


def qualify_task(task_env, task_args, *, task, suite, evaluation_seed, episodes, output,
                 instruction_generator, unstable_error, runtime_identity, max_candidates=DEFAULT_MAX_CANDIDATES) -> dict:
    """Run the official candidate-selection boundary on one persistent task.

    Only the first setup/play/close catches ``Exception``. The outer ``finally``
    records fatal errors without catching them, including ``BaseException``.
    A nonempty attempt is never overwritten or stitched into a fresh attempt.
    """
    import numpy as np

    _validate_request([task], suite, evaluation_seed, episodes, runtime_identity)
    if type(max_candidates) is not int or max_candidates < 1:
        raise ValueError("max_candidates must be a positive integer")
    if task_args.get("task_config", suite) != suite or task_args.get("task_name", task) != task:
        raise ValueError("task arguments differ from requested task/suite")
    output = Path(output)
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"qualification attempt is not empty; evidence retained: {output}")
    output.mkdir(parents=True, exist_ok=True)
    args = deepcopy(task_args)
    args["eval_mode"] = True
    records, ledger = [], []
    start = 100000 * (1 + evaluation_seed)
    for seed in range(start, start + max_candidates):
        trial = len(records)
        render_freq = args.get("render_freq", 0)
        args["render_freq"] = 0
        entry = dict(seed=seed, trial=trial, stage="first_setup", accepted=False,
                     initialization_unstable=False, exception_type=None, exception_repr=None, traceback=None)
        ledger.append(entry)
        caught_error = None
        try:
            try:
                task_env.setup_demo(now_ep_num=trial, seed=seed, is_test=True, **args)
                entry["stage"] = "play_once"
                episode_info = task_env.play_once()
                entry["stage"] = "first_close"
                task_env.close_env()
            except unstable_error as error:
                caught_error = error
                entry.update(_exception(error))
                entry["initialization_unstable"] = entry["stage"] == "first_setup"
                # Save the original traceback before native cleanup can fail.
                _write_ledger(output / "qualification.jsonl", ledger)
                task_env.close_env()
                continue
            except Exception as error:
                caught_error = error
                entry.update(_exception(error))
                _write_ledger(output / "qualification.jsonl", ledger)
                task_env.close_env()
                continue

            entry["stage"] = "plan_success"
            if not task_env.plan_success:
                continue
            entry["stage"] = "check_success"
            if not task_env.check_success():
                continue

            # These operations intentionally remain outside the official try.
            entry["stage"] = "snapshot_episode_info"
            episode_info = deepcopy(episode_info)
            args["render_freq"] = render_freq
            entry["stage"] = "second_setup"
            task_env.setup_demo(now_ep_num=trial, seed=seed, is_test=True, **args)
            entry["stage"] = "instruction_generator"
            generated = instruction_generator(task, [episode_info["info"]], 100)
            entry["stage"] = "instruction_choice"
            instruction = str(np.random.choice(generated[0]["seen"]))
            entry["stage"] = "set_instruction"
            task_env.set_instruction(instruction=instruction)
            entry["stage"] = "second_close"
            clear_cache_freq = int(args.get("clear_cache_freq", 5))
            task_env.close_env(clear_cache=((trial + 2) % clear_cache_freq == 0))

            entry["stage"] = "serialize_episode_info"
            portable_info = json.loads(json.dumps(episode_info, default=_numpy_json, allow_nan=False))
            record = dict(task=task, episode_id=trial, seed=seed, instruction=instruction,
                          instruction_sha256=hashlib.sha256(instruction.encode("utf-8")).hexdigest(),
                          episode_info=portable_info)
            record["case_sha256"] = cases.digest_json(record)
            payload = {"seen": generated[0]["seen"], "unseen": generated[0].get("unseen", []),
                       "instruction": instruction, "instruction_sha256": record["instruction_sha256"]}
            name = f"instructions/episode{trial}.json"
            entry["stage"] = "write_instruction"
            _write_json(output / name, payload)
            entry["stage"] = "write_seed"
            seeds = [r["seed"] for r in records] + [seed]
            cases.atomic_write_bytes(output / "seed.txt", ("\n".join(map(str, seeds)) + "\n").encode())
            entry.update(stage="complete", accepted=True, case_sha256=record["case_sha256"],
                         instruction_file_sha256=cases.file_sha256(output / name))
            _write_ledger(output / "qualification.jsonl", ledger)
            # An accepted trial exists only after its files and ledger exist.
            records.append(record)
        finally:
            error = sys.exc_info()[1]
            if error is not None:
                entry["accepted"] = False
                if entry["exception_type"] is None:
                    entry.update(_exception(error))
                elif error is not caught_error:
                    entry["terminal_exception"] = _exception(error)
            args["render_freq"] = render_freq
            _write_ledger(output / "qualification.jsonl", ledger)
        if len(records) == episodes:
            break
    if len(records) != episodes:
        error = RuntimeError(f"candidate budget exhausted for {task}: {len(records)}/{episodes} accepted in {max_candidates} candidates")
        _write_json(output / "error.json", dict(stage="candidate_budget_exhausted", **_exception(error)))
        raise error

    manifest = _manifest([task], records, suite=suite, evaluation_seed=evaluation_seed,
                         episodes=episodes, runtime_identity=runtime_identity)
    names = ["seed.txt", "qualification.jsonl"] + [f"instructions/episode{i}.json" for i in range(episodes)]
    index = dict(schema_version=1, task=task, case_set_sha256=manifest["case_set_sha256"],
                 files={name: cases.file_sha256(output / name) for name in names})
    index["artifacts_sha256"] = cases.digest_json(index)
    _write_json(output / "artifacts.json", index)
    # This is the final write; incomplete attempts never publish cases.json.
    cases.write_manifest(output / "cases.json", manifest)
    return manifest


def _task_marker(root, task):
    root = Path(root)
    if root.name == "cases.json" and root.is_file():
        root = root.parent
    direct = root / "cases.json"
    if (root / "artifacts.json").is_file() and direct.is_file():
        return direct
    return root / task / "cases.json"


def _install_task(staged, destination):
    """Keep incomplete historical evidence before publishing a complete task."""
    staged, destination = Path(staged), Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if (destination / "cases.json").exists():
            raise FileExistsError(f"complete task already exists: {destination}")
        history = destination.parent / "_attempts" / f"{destination.name}-previous-{uuid.uuid4().hex}"
        history.parent.mkdir(exist_ok=True)
        os.replace(destination, history)
    os.replace(staged, destination)


def reuse_tasks(*, output, resume_inputs, tasks, suite, evaluation_seed, episodes, runtime_identity) -> dict:
    """Validate every source before copying any complete task, byte for byte."""
    _validate_request(tasks, suite, evaluation_seed, episodes, runtime_identity)
    output = Path(output)
    roots = list(dict.fromkeys(Path(p).resolve() for p in [output, *resume_inputs]))
    choices = {}
    for task in tasks:
        candidates = []
        for root in roots:
            marker = _task_marker(root, task)
            if not marker.is_file():
                continue  # Partial attempts remain untouched and are not combined.
            value = cases.load_manifest(marker)
            if value["tasks"] != [task]:
                # A direct task source for another requested task is irrelevant.
                if marker.parent == root and task not in value["tasks"]:
                    continue
                raise ValueError(f"incompatible task marker: {marker}")
            expected = dict(suite=suite, evaluation_seed=evaluation_seed,
                            episodes_per_task=episodes, runtime_identity=runtime_identity)
            if any(value[name] != wanted for name, wanted in expected.items()):
                raise ValueError(f"incompatible suite/episode/runtime identity for {task}: {marker}")
            candidates.append((marker, value))
        if not candidates:
            continue
        if len({value["case_set_sha256"] for _, value in candidates}) != 1:
            raise ValueError(f"conflicting complete case sets for {task}")
        choices[task] = candidates

    reused = {}
    for task, candidates in choices.items():
        marker, value = candidates[0]
        destination = output / task
        if marker.parent.resolve() != destination.resolve():
            attempt_root = output / "_attempts"
            attempt_root.mkdir(parents=True, exist_ok=True)
            staged = attempt_root / f"{task}-reuse-{uuid.uuid4().hex}"
            staged.mkdir()
            # Validate/copy the listed bytes only; never copy a partial staging
            # directory, regenerate text, or publish cases.json before its files.
            index = json.loads((marker.parent / "artifacts.json").read_text())
            for name in [*index["files"], "artifacts.json"]:
                cases.atomic_write_bytes(staged / name, (marker.parent / name).read_bytes())
            cases.atomic_write_bytes(staged / "cases.json", marker.read_bytes())
            cases.load_manifest(staged / "cases.json")
            _install_task(staged, destination)
        provenance = dict(task=task, sources=[dict(
            path=str(source.parent), case_set_sha256=payload["case_set_sha256"],
            artifacts_sha256=json.loads((source.parent / "artifacts.json").read_text())["artifacts_sha256"],
        ) for source, payload in candidates])
        _write_json(destination / "reuse.json", provenance)
        reused[task] = value
    return reused


def _native_model_id_order(root):
    """Observe the native glob/int parser without sorting or drawing RNG."""
    ordered = {}
    for family in NATIVE_MODEL_ID_FAMILIES:
        pattern = os.path.join(root, "assets/objects", family, "model_data*.json")
        available_ids = []
        for file in glob.glob(pattern):
            base = os.path.basename(file)
            try:
                available_ids.append(int(base.replace("model_data", "").replace(".json", "")))
            except ValueError:
                continue
        ordered[family] = available_ids
    return ordered


def build_runtime_identity(*, suite, robotwin_root=None) -> dict:
    """Record native expert selection inputs without binding the installation to an archive."""
    if suite not in cases.SUITES:
        raise ValueError("unsupported runtime suite")
    root = Path(robotwin_root or PROJECT_ROOT / "third_party/robotwin").expanduser().resolve()
    commit = subprocess.check_output(["git", "-C", str(root), "rev-parse", "HEAD"], text=True).strip()
    if commit != cases.OFFICIAL_ROBOTWIN_COMMIT:
        raise ValueError(f"Expected official RoboTwin commit {cases.OFFICIAL_ROBOTWIN_COMMIT}, found {commit}")
    script_sha = cases.file_sha256(root / "script/eval_policy.py")
    if script_sha != cases.OFFICIAL_EVAL_SHA256:
        raise ValueError("Official evaluation script has been modified")
    config_files = (f"task_config/{suite}.yml", "task_config/_eval_step_limit.yml",
                    "task_config/_embodiment_config.yml", "task_config/_camera_config.yml")
    config = {name: cases.file_sha256(root / name) for name in config_files}
    order = _native_model_id_order(root)
    if any(not ids or len(ids) != len(set(ids)) for ids in order.values()):
        raise ValueError("Simulator object candidate metadata is missing or has duplicate IDs")
    packages = {name: metadata.version(name) for name in ("numpy", "sapien", "torch", "mplib")}
    return dict(robotwin_commit=commit, official_eval_sha256=script_sha, task_config=suite,
        task_config_sha256=config[config_files[0]], robotwin_files_sha256=config,
        asset_manifest_sha256=cases.file_sha256(PROJECT_ROOT / "manifests/robotwin-assets.json"),
        native_model_id_order=order, native_model_id_order_sha256=cases.digest_json(order),
        environment=dict(python=platform.python_version(), packages=packages),
        qualification=dict(algorithm="official-native-v1", candidate_start="100000*(1+evaluation_seed)",
                           instruction_count=100, instruction_type="seen", python_random="unseeded-native"))


def _append_error(output, value):
    path = Path(output) / "errors.jsonl"
    entries = [json.loads(line) for line in path.read_text().splitlines()] if path.is_file() else []
    entries.append(value)
    _write_ledger(path, entries)


def _finish_log(running):
    if running.get("log_finished"):
        return
    running["log_handle"].close()
    os.replace(running["temporary_log"], running["log"])
    running["log_finished"] = True


def _record_cancelled(active, *, output, cause):
    for running in active.values():
        _finish_log(running)
        value = dict(task=running["task"], stage="worker_cancelled", returncode=running["process"].returncode,
                     attempt=str(running["attempt"]), worker_log=running["log"].read_text(errors="replace"),
                     **_exception(cause))
        if not (running["attempt"] / "error.json").exists():
            _write_json(running["attempt"] / "error.json", value)
        _append_error(output, value)


def _dispatch_tasks(args, *, pending, runtime_identity, output):
    """Bounded per-GPU subprocess dispatch, with fail-fast group cancellation."""
    from .runtime import curobo_worker_environment

    devices = [value.strip() for value in args.devices.split(",") if value.strip()]
    if not devices or any(not value.isdigit() for value in devices) or len(set(devices)) != len(devices):
        raise ValueError("devices must be unique comma-separated CUDA indices")
    if not 1 <= args.workers_per_gpu <= 10:
        raise ValueError("workers_per_gpu must be in 1..10")
    attempts = output / "_attempts"
    attempts.mkdir(parents=True, exist_ok=True)
    identity_path = attempts / f"runtime-{uuid.uuid4().hex}.json"
    _write_json(identity_path, dict(runtime_identity=runtime_identity,
                                    runtime_identity_sha256=cases.digest_json(runtime_identity)))
    slots = [device for device in devices for _ in range(args.workers_per_gpu)]
    waiting, active, completed = list(pending), {}, {}
    groups = ProcessGroups()
    try:
        while waiting or active:
            while waiting and slots:
                task, device = waiting.pop(0), slots.pop(0)
                attempt = attempts / f"{task}-{uuid.uuid4().hex}"
                attempt.mkdir()
                final_log = attempts / f"{attempt.name}.worker.log"
                log_handle = tempfile.NamedTemporaryFile(dir=attempts, prefix=f".{attempt.name}.", suffix=".tmp", delete=False)
                temporary_log = Path(log_handle.name)
                command = [sys.executable, "-m", "eval.robotwin.qualify", "--_worker-task", task,
                           "--_attempt", str(attempt), "--_identity-file", str(identity_path),
                           "--suite", args.suite, "--evaluation-seed", str(args.evaluation_seed),
                           "--episodes", str(args.episodes), "--max-candidates", str(args.max_candidates)]
                try:
                    environment = curobo_worker_environment(f"cuda:{device}")
                    environment.setdefault("PYTHONUNBUFFERED", "1")
                    process = groups.start(command, cwd=PROJECT_ROOT, env=environment,
                                           stdout=log_handle, stderr=subprocess.STDOUT)
                except BaseException:
                    log_handle.close()
                    os.replace(temporary_log, final_log)
                    raise
                active[process.pid] = dict(task=task, device=device, attempt=attempt, process=process,
                                          temporary_log=temporary_log, log=final_log, log_handle=log_handle)
            for pid, running in list(active.items()):
                code = running["process"].poll()
                if code is None:
                    continue
                groups.stop([running["process"]])
                _finish_log(running)
                if code != 0:
                    _append_error(output, dict(task=running["task"], stage="worker_exit", returncode=code,
                                              attempt=str(running["attempt"]),
                                              worker_log=running["log"].read_text(errors="replace")))
                    raise RuntimeError(f"qualification worker failed for {running['task']} (exit {code}); {running['log']}")
                value = cases.load_manifest(running["attempt"] / "cases.json")
                wanted = dict(tasks=[running["task"]], suite=args.suite, evaluation_seed=args.evaluation_seed,
                              episodes_per_task=args.episodes, runtime_identity=runtime_identity)
                if any(value[name] != expected for name, expected in wanted.items()):
                    raise ValueError(f"qualification worker identity differs for {running['task']}")
                _install_task(running["attempt"], output / running["task"])
                completed[running["task"]] = value
                active.pop(pid)
                slots.append(running["device"])
            if active:
                time.sleep(0.1)
    finally:
        error = sys.exc_info()[1]
        try:
            groups.stop()
        finally:
            if active:
                _record_cancelled(active, output=output, cause=error or RuntimeError("qualification dispatch stopped"))
    return completed


def _worker(args):
    attempt = args._attempt.resolve()
    try:
        frozen = json.loads(args._identity_file.read_text())
        identity = frozen["runtime_identity"]
        if frozen.get("runtime_identity_sha256") != cases.digest_json(identity):
            raise ValueError("frozen runtime identity SHA256 differs")
        from .runtime import (configure_sapien_render_device, create_task_environment,
                              robotwin_runtime_context)
        from .site_runtime import install_candidate_order
        from .render_preflight import ensure_render_process_environment

        ensure_render_process_environment()
        import torch

        device = torch.cuda.get_device_properties(0)
        curobo = find_spec("curobo")
        expert_kernel = (Path(curobo.origin).parent / "curobolib/cpp/lbfgs_step_kernel.cu"
                         if curobo is not None and curobo.origin is not None else None)
        _write_json(attempt.with_name(attempt.name + ".runtime.json"), dict(
            name=device.name, architecture=f"sm_{device.major}{device.minor}",
            torch=torch.__version__, cuda=torch.version.cuda,
            torch_cuda_arch_list=os.environ.get("TORCH_CUDA_ARCH_LIST"),
            expert_lbfgs_source_sha256=(cases.file_sha256(expert_kernel)
                if expert_kernel is not None and expert_kernel.is_file() else None),
        ))
        with robotwin_runtime_context():
            from envs.utils.create_actor import UnStableError
            from generate_episode_instructions import generate_episode_descriptions
            configure_sapien_render_device("cuda:0")
            env, task_args = create_task_environment(args._worker_task, task_config=args.suite)
            install_candidate_order(args._worker_task, identity["native_model_id_order"])
            return qualify_task(env, task_args, task=args._worker_task, suite=args.suite,
                                evaluation_seed=args.evaluation_seed, episodes=args.episodes,
                                output=attempt, instruction_generator=generate_episode_descriptions,
                                unstable_error=UnStableError, runtime_identity=identity,
                                max_candidates=args.max_candidates)
    finally:
        error = sys.exc_info()[1]
        if error is not None:
            value = dict(task=args._worker_task, seed=None, trial=0, stage="worker_infrastructure",
                         accepted=False, **_exception(error))
            # The core already writes its exact candidate-stage ledger. Only a
            # pre-core failure needs an infrastructure entry with no scene seed.
            if not (attempt / "qualification.jsonl").exists():
                _write_ledger(attempt / "qualification.jsonl", [value])
            if not (attempt / "error.json").exists():
                _write_json(attempt / "error.json", value)


def _generate(args):
    output = args.output.expanduser().resolve()
    tasks = [item for group in args.tasks for item in group.split(",") if item]
    if tasks == ["all"]:
        tasks = list(cases.OFFICIAL_TASKS)
    _validate_request(tasks, args.suite, args.evaluation_seed, args.episodes, {"task_config": args.suite})
    if type(args.max_candidates) is not int or args.max_candidates < 1:
        raise ValueError("max_candidates must be positive")
    identity = build_runtime_identity(suite=args.suite)
    marker = output / "cases.json"
    if marker.exists():
        old = cases.load_manifest(marker)
        wanted = dict(suite=args.suite, evaluation_seed=args.evaluation_seed,
                      episodes_per_task=args.episodes, runtime_identity=identity)
        if set(old["tasks"]) != set(tasks) or any(old[name] != value for name, value in wanted.items()):
            raise ValueError("current output has an incompatible complete root case set")
    reused = reuse_tasks(output=output, resume_inputs=args.resume_inputs, tasks=tasks,
                         suite=args.suite, evaluation_seed=args.evaluation_seed, episodes=args.episodes,
                         runtime_identity=identity)
    pending = [task for task in tasks if task not in reused]
    completed = _dispatch_tasks(args, pending=pending, runtime_identity=identity, output=output) if pending else {}
    all_tasks = {**reused, **completed}
    records = [record for task in tasks for record in all_tasks[task]["records"]]
    manifest = _manifest(tasks, records, suite=args.suite, evaluation_seed=args.evaluation_seed,
                         episodes=args.episodes, runtime_identity=identity)
    cases.validate_manifest(manifest, require_full=set(tasks) == set(cases.OFFICIAL_TASKS) and args.episodes == 100)
    # Recheck task artifacts before the only root completion marker is published.
    for task in tasks:
        cases.load_manifest(output / task / "cases.json")
    cases.write_manifest(marker, manifest)
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", type=Path, help="validate saved cases/files without importing simulator/CUDA")
    parser.add_argument("--require-full", action="store_true", help="require the exact formal 50×100 population when checking")
    parser.add_argument("--tasks", nargs="+", default=["all"])
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--suite", choices=cases.SUITES, default="demo_clean")
    parser.add_argument("--evaluation-seed", type=int, default=0)
    parser.add_argument("--devices", default="0")
    parser.add_argument("--workers-per-gpu", type=int, default=1)
    parser.add_argument("--max-candidates", type=int, default=DEFAULT_MAX_CANDIDATES)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--resume-inputs", type=Path, action="append", default=[])
    parser.add_argument("--_worker-task", choices=cases.OFFICIAL_TASKS, help=argparse.SUPPRESS)
    parser.add_argument("--_attempt", type=Path, help=argparse.SUPPRESS)
    parser.add_argument("--_identity-file", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.check is not None:
        result = cases.load_manifest(args.check, require_full=args.require_full)
    else:
        if args._worker_task is None and args.output is None:
            parser.error("--output is required for qualification")
        if args._worker_task is not None and (args._attempt is None or args._identity_file is None):
            parser.error("internal worker requires attempt and identity paths")
        try:
            with interrupt_signals():
                result = _worker(args) if args._worker_task is not None else _generate(args)
        finally:
            error = sys.exc_info()[1]
            if error is not None and args._worker_task is None:
                _append_error(args.output.expanduser().resolve(), dict(stage="parent", **_exception(error)))
    full = set(result["tasks"]) == set(cases.OFFICIAL_TASKS) and result["episodes_per_task"] == 100
    print(json.dumps(dict(case_set_sha256=result["case_set_sha256"], suite=result["suite"],
                          tasks=len(result["tasks"]), episodes_per_task=result["episodes_per_task"],
                          complete_full_population=full), sort_keys=True))
    return result


if __name__ == "__main__":
    main()
