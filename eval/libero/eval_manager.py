"""LIBERO CLI and result formats; evaluation always uses shared RoboScope inference."""

from __future__ import annotations

import argparse
import csv
import json
import os
import shutil
import sys
import time
from pathlib import Path


os.environ.setdefault("MUJOCO_GL", "osmesa")
os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


# Resolve the bundled LIBERO runtime relative to this checkout so evaluation
# remains portable when the project directory is copied to another machine.
_LIBERO_PATH = ROOT / "third_party" / "LIBERO"
if str(_LIBERO_PATH) not in sys.path:
    sys.path.insert(0, str(_LIBERO_PATH))

def _load_benchmark():
    from libero.libero import benchmark
    return benchmark


DEFAULT_SUITES = ("libero_10", "libero_goal", "libero_spatial", "libero_object")


def _parse_csv(value):
    if value is None:
        return []
    return [part.strip() for part in str(value).split(",") if part.strip()]


def _parse_task_ids(value):
    if value is None or str(value).strip() == "":
        return None
    out = []
    for part in str(value).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return list(dict.fromkeys(out))


def _parse_devices(value):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    visible_raw = _parse_csv(visible) if visible else []
    if value:
        raw = _parse_csv(value)
        # If CUDA_VISIBLE_DEVICES is set, child processes see local ordinals
        # cuda:0..N-1, not the physical ids listed in CUDA_VISIBLE_DEVICES.
        # Accept either form:
        #   CUDA_VISIBLE_DEVICES=5,6,7              -> cuda:0,cuda:1,cuda:2
        #   CUDA_VISIBLE_DEVICES=5,6,7 --eval_devices 5,7 -> cuda:0,cuda:2
        #   CUDA_VISIBLE_DEVICES=5,6,7 --eval_devices 0,2 -> cuda:0,cuda:2
        if visible_raw and all(not item.startswith("cuda:") and item != "cpu" for item in raw):
            visible_index = {item: idx for idx, item in enumerate(visible_raw)}
            # Interpret the list consistently. Mixing physical/local mappings
            # per item aliases CUDA_VISIBLE_DEVICES=1,2 with --eval_devices=0,1.
            if all(item in visible_index for item in raw):
                raw = [str(visible_index[item]) for item in raw]
    else:
        raw = [str(i) for i in range(len(visible_raw))] if visible_raw else []
    if not raw:
        try:
            import torch
            if torch.cuda.is_available():
                raw = [str(i) for i in range(torch.cuda.device_count())]
        except Exception:
            raw = []
    if not raw:
        return ["cpu"]
    return [item if item == "cpu" or item.startswith("cuda:") else f"cuda:{int(item)}" for item in raw]


def _all_task_ids(task_suite):
    for attr in ("n_tasks", "num_tasks"):
        if hasattr(task_suite, attr):
            return list(range(int(getattr(task_suite, attr))))
    if hasattr(task_suite, "tasks"):
        return list(range(len(task_suite.tasks)))
    raise RuntimeError("Could not infer task ids from LIBERO suite")


def build_tasks(suites, task_ids):
    bd = _load_benchmark().get_benchmark_dict()
    tasks = []
    requested = _parse_task_ids(task_ids)
    for suite in suites:
        task_suite = bd[suite]()
        ids = requested if requested is not None else _all_task_ids(task_suite)
        for task_id in ids:
            task = task_suite.get_task(int(task_id))
            tasks.append({
                "suite": suite,
                "task_id": int(task_id),
                "task_name": str(task.name),
            })
    return tasks






def _read_task_rows(path):
    if not path.exists():
        return []
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        # The task subprocess rewrites this file after each episode.  The
        # manager can poll during a write; keep the last stable count instead
        # of treating a transient partial JSON as a task failure.
        return None


def _sort_rows(rows):
    return sorted(rows, key=lambda r: (str(r["suite"]), int(r["task_id"]), int(r["trial_id"])))


def _task_rows_complete(rows, args):
    count = int(args.num_trials) if int(args.num_trials) > 0 else 50 - int(args.start_trial)
    expected = set(range(int(args.start_trial), int(args.start_trial) + count))
    return (len(rows) == len(expected)
            and {int(row["trial_id"]) for row in rows} == expected
            and not any(row.get("error") for row in rows))


def merge_outputs(output_dir, tasks):
    output = Path(output_dir)
    rows = []
    missing = []
    for task in tasks:
        path = output / task["suite"] / f"task{task['task_id']:02d}_results.json"
        task_rows = _read_task_rows(path) or []
        if not task_rows:
            missing.append(str(path))
        rows.extend(task_rows)
    rows = _sort_rows(rows)

    merged_json = output / "results.json"
    merged_csv = output / "results.csv"
    merged_json.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    fieldnames = [
        "suite", "task_id", "task_name", "trial_id", "init_state_id", "device",
        "success", "steps", "plans", "error", "video", "attn_video", "spatial_feature_video", "text_attn_video",
        "init_state_sha", "set_agent_sha", "set_eye_sha", "warmup_agent_sha", "warmup_eye_sha",
    ]
    with merged_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})

    summary = _summary_text(rows, missing)
    (output / "summary.txt").write_text(summary + "\n", encoding="utf-8")
    print("\n" + summary)
    return rows


def _summary_text(rows, missing=None):
    missing = missing or []
    total = len(rows)
    succ = sum(bool(row.get("success")) for row in rows)
    lines = [
        "===== Official LIBERO Summary =====",
        f"Success: {succ}/{total} = {succ / max(total, 1):.1%}",
    ]
    if missing:
        lines.append(f"WARNING: missing per-task result files: {len(missing)}")
        lines.extend(f"  missing: {path}" for path in missing[:20])
    by_suite = {}
    by_task = {}
    for row in rows:
        by_suite.setdefault(row["suite"], []).append(row)
        by_task.setdefault((row["suite"], int(row["task_id"]), row["task_name"]), []).append(row)
    for suite, suite_rows in sorted(by_suite.items()):
        s = sum(bool(row.get("success")) for row in suite_rows)
        lines.append(f"  suite {suite}: {s}/{len(suite_rows)} = {s / max(len(suite_rows), 1):.1%}")
    for (suite, task_id, task_name), task_rows in sorted(by_task.items()):
        s = sum(bool(row.get("success")) for row in task_rows)
        lines.append(f"    {suite} task {task_id:02d} {task_name}: {s}/{len(task_rows)} = {s / max(len(task_rows), 1):.1%}")
    return "\n".join(lines)


def _expected_episode_count(args, tasks):
    if int(args.num_trials) > 0:
        return len(tasks) * int(args.num_trials)
    # LIBERO official suites currently expose 50 init states per task.  This
    # fallback keeps progress usable for num_trials<=0 without forcing another
    # init-state load in the manager.
    return len(tasks) * 50


def _poll_episode_progress(output_dir, tasks, cache):
    rows = []
    for task in tasks:
        key = (task["suite"], int(task["task_id"]))
        path = Path(output_dir) / task["suite"] / f"task{task['task_id']:02d}_results.json"
        current = _read_task_rows(path)
        if current is None:
            current = cache.get(key, [])
        else:
            cache[key] = current
        rows.extend(current)
    completed = sum(not row.get("error") for row in rows)
    successes = sum(bool(row.get("success")) and not row.get("error") for row in rows)
    return completed, successes




def _clear_previous_outputs(output_dir, tasks):
    """Remove stale outputs for the tasks that will be evaluated now.

    Eval writes per-task JSON incrementally.  If old files are left in place,
    the manager can poll stale rows before subprocesses start and the final
    merged result may include outdated data.  Clear only this eval's task
    outputs instead of deleting the whole directory.
    """
    output = Path(output_dir)
    for name in ("results.json", "results.csv", "summary.txt", "eval_manifest.json"):
        path = output / name
        if path.exists():
            path.unlink()
    log_dir = output / "logs"
    if log_dir.exists():
        shutil.rmtree(log_dir)
    for task in tasks:
        suite_dir = output / task["suite"]
        task_id = int(task["task_id"])
        for name in (
            f"task{task_id:02d}_results.json",
            f"task{task_id:02d}_results.csv",
            f"task{task_id:02d}_summary.json",
        ):
            path = suite_dir / name
            if path.exists():
                path.unlink()
        episode_dir = output / task["suite"] / f"task_{task_id:02d}"
        if episode_dir.exists():
            shutil.rmtree(episode_dir)


def run_manager(args):
    """Use the shared RoboScope backend for every public evaluation."""
    from eval.libero.roboscope import run
    return run(args)


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--jam_ckpt", required=True)
    p.add_argument("--suites", default=",".join(DEFAULT_SUITES))
    p.add_argument("--task_ids", default=None)
    p.add_argument("--output_dir", default=None,
                   help="Defaults to eval/<checkpoint>/<trials-context-start> inside the training run directory.")
    p.add_argument("--eval_devices", default=None)
    p.add_argument(
        "--tasks_per_gpu", "--workers_per_gpu",
        type=int, default=4,
        help="Simulator workers sharing one RoboScope model service per GPU.",
    )
    p.add_argument("--dry_run", action="store_true")
    p.add_argument("--resume", action="store_true",
                   help="Keep clean per-task trials from an identical earlier evaluation.")
    p.add_argument("--max_task_retries", type=int, default=2,
                   help="Retry missing or errored episodes after a task exits; 2 means at most 3 attempts.")
    p.add_argument("--start_trial", type=int, default=0)
    p.add_argument("--trial_ids", default=None, help="Explicit official init IDs, e.g. 0,3,7 or 0-9.")
    p.add_argument("--num_trials", type=int, default=50)
    p.add_argument("--goal_text", default=None)
    p.add_argument("--max_steps", type=int, default=0)
    p.add_argument(
        "--chunk_size",
        type=int,
        default=None,
        help="Actions to execute per plan; must be between 1 and plan_horizon.",
    )
    p.add_argument("--context_frames", type=int, default=0)
    p.add_argument("--plan_horizon", type=int, default=None,
                   help="Actions to plan; defaults to the checkpoint action horizon.")
    p.add_argument("--binarize_gripper", action="store_true")
    p.add_argument("--amp", choices=["off", "bf16", "fp16"], default="off")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--save_video", action="store_true")
    p.add_argument("--save_attn_video", action="store_true")
    p.add_argument("--save_spatial_feature_video", action="store_true")
    p.add_argument("--spatial_feature_clusters", type=int, default=8)
    p.add_argument("--save_text_attn_video", action="store_true")
    p.add_argument("--fresh_env_per_episode", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--warmup_steps", type=int, default=30)
    p.add_argument("--cam_size", type=int, default=256)
    p.add_argument("--img_size", type=int, default=None)
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--control_fps", type=float, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--overwrite_output", action="store_true")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--use_ema", action="store_true")
    p.add_argument("--source_name", default=None)
    p.add_argument("--source_root", default=None, help="Explicit model source checkout for comparisons.")
    p.add_argument("--trace", action="store_true", help="Record exact policy and simulator boundaries for parity checks.")
    p.add_argument("--deterministic", action="store_true", default=True, help="Deterministic CUDA math is always enabled.")
    return p


def main():
    run_manager(build_parser().parse_args())


if __name__ == "__main__":
    main()
