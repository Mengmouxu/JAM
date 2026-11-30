#!/usr/bin/env python3
"""Audit RoboTwin physical-time action trajectories; emit episode sidecars."""
from dataclasses import asdict, fields
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from jam.data.robotwin_quality import (CAMERAS, QualityThresholds, audit_episode,
                                      build_exclusion_manifest)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, nargs="?", help="Recording/control root (legacy positional form)")
    parser.add_argument("--controls-root", type=Path, help="Dense control-only HDF5 root")
    parser.add_argument("--data-root", type=Path, help="Original RGB root when paired with a control root")
    parser.add_argument("--controls-only", action="store_true", help="Do not require RGB inside control HDF5 files")
    parser.add_argument("--expected-dt", type=float, required=True,
                        help="Required physical interval in seconds, e.g. .02 for 50Hz")
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--exclusions", type=Path,
                        help="Write complete-episode exclusions for hard validation failures only")
    parser.add_argument("--tasks", nargs="+", help="Only audit these task names")
    parser.add_argument("--subsets", nargs="+", default=["aloha-agilex_clean_50"])
    parser.add_argument("--include-series", action="store_true", help="Include timestamped derivative arrays; can be large")
    parser.add_argument("--fail-on-hard-errors", action="store_true", help="Exit 1 after writing outputs when hard failures exist")
    defaults = QualityThresholds()
    for field in fields(defaults):
        names = [f"--{field.name.replace('_', '-')}" ]
        if field.name == "linear_speed_m_s": names.append("--max-linear-speed")
        if field.name == "angular_speed_rad_s": names.append("--max-angular-speed")
        parser.add_argument(*names, dest=field.name, type=float,
                            default=getattr(defaults, field.name),
                            help="Physical-unit cutoff; speed marks sequence-filter transitions, others flag review")
    args = parser.parse_args(argv)
    if args.controls_root is not None and args.root is not None:
        parser.error("Use either the positional root or --controls-root")
    recording_root = args.controls_root or args.root or args.data_root
    if recording_root is None:
        parser.error("Provide a recording root or --controls-root")
    controls_only = args.controls_only or args.controls_root is not None
    visual_root = args.data_root if (args.controls_root or (args.root and controls_only)) else None
    thresholds = QualityThresholds(**{field.name: getattr(args, field.name) for field in fields(defaults)})
    paths = sorted(path for subset in args.subsets
                   for path in recording_root.glob(f"*/{subset}/data/episode*.hdf5")
                   if not args.tasks or path.parents[2].name in args.tasks)
    if not paths:
        parser.error(f"No matching episode recordings in {recording_root}")
    reports = []
    for path in paths:
        reports.append(audit_episode(path, expected_dt=args.expected_dt, thresholds=thresholds,
                                     include_series=args.include_series,
                                     camera_keys=() if controls_only else CAMERAS,
                                     rgb_path=visual_root/path.relative_to(recording_root) if visual_root else None))
    exclusions = build_exclusion_manifest(reports, data_root=recording_root)
    hard_counts = Counter(reason for report in reports for reason in report["hard_failures"])
    flag_counts = Counter(flag for report in reports for flag in report["review_flags"])
    per_task = {}
    excluded_keys = {(e["task"], e["subset"], e["episode"]) for e in exclusions["episodes"]}
    for report in reports:
        counts = per_task.setdefault(report["task"], dict(episodes=0, excluded=0, reviewed=0,
                                                        total_transitions=0, bad_transitions=0))
        counts["episodes"] += 1
        counts["excluded"] += int((report["task"], report["subset"], report["episode"]) in excluded_keys)
        counts["reviewed"] += int(bool(report["review_flags"]))
        if report["transition_coverage"]:
            counts["total_transitions"] += report["transition_coverage"]["total"]
            counts["bad_transitions"] += report["transition_coverage"]["bad"]
    total_transitions = sum(r["transition_coverage"]["total"] for r in reports if r["transition_coverage"])
    bad_transitions = sum(len(r["bad_transition_indices"]) for r in reports)
    summary = dict(episodes=len(reports), hard_failure_episodes=sum(r["exclude"] for r in reports),
                   excluded_episodes=len(exclusions["episodes"]),
                   review_episodes=sum(bool(r["review_flags"]) for r in reports),
                   hard_failure_counts=dict(hard_counts), review_flag_counts=dict(flag_counts),
                   total_transitions=total_transitions, bad_transitions=bad_transitions,
                   retained_transitions=total_transitions-bad_transitions,
                   bad_transition_fraction=bad_transitions/max(total_transitions, 1),
                   episodes_with_bad_transitions=sum(bool(r["bad_transition_indices"]) for r in reports),
                   per_task=per_task)
    result = dict(schema="jam.robotwin.action_quality.v1", data_root=str(recording_root.resolve()),
                  controls_root=str(recording_root.resolve()) if controls_only else None,
                  visual_root=str(visual_root.resolve()) if visual_root else None,
                  expected_dt_s=args.expected_dt, thresholds=asdict(thresholds), summary=summary,
                  note="Speed cutoffs mark exact native transitions for rejecting affected sequences, not complete valid episodes. Other derivative tails are diagnostic. No label clipping, smoothing, frame deletion, or time stitching. Derivatives use recording-grid midpoint finite differences.",
                  episodes=reports)
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    if args.exclusions:
        args.exclusions.parent.mkdir(parents=True, exist_ok=True)
        args.exclusions.write_text(json.dumps(exclusions, indent=2, allow_nan=False) + "\n")
    print(json.dumps(summary, sort_keys=True))
    return int(args.fail_on_hard_errors and bool(hard_counts))


if __name__ == "__main__":
    raise SystemExit(main())
