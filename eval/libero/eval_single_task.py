"""Single-task compatibility CLI routed through shared RoboScope evaluation."""
import argparse
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from eval.libero import eval_manager


def run_single_task(args):
    options = eval_manager.build_parser().parse_args(['--jam_ckpt', args.jam_ckpt])
    for key, value in vars(args).items():
        if hasattr(options, key):
            setattr(options, key, value)
    options.suites = args.suite
    options.task_ids = str(args.task_id)
    device = args.device
    options.eval_devices = 'cuda:0' if device == 'cuda' else device
    return eval_manager.run_manager(options)


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--jam_ckpt", required=True)
    p.add_argument("--suite", required=True)
    p.add_argument("--task_id", type=int, required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--start_trial", type=int, default=0)
    p.add_argument("--num_trials", type=int, default=50)
    p.add_argument("--trial_ids", default=None,
                   help="Comma-separated official init-state IDs; overrides start/num trials.")
    p.add_argument("--resume", action="store_true",
                   help="Keep clean requested init states and retry missing or errored episodes.")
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
    p.add_argument("--device", default="cuda")
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--use_ema", action="store_true")
    p.add_argument("--source_name", default=None)
    p.add_argument("--source_root", default=None)
    p.add_argument("--tasks_per_gpu", "--workers_per_gpu", type=int, default=4)
    p.add_argument("--trace", action="store_true")
    p.add_argument("--overwrite_output", action="store_true")
    return p


def main():
    run_single_task(build_parser().parse_args())


if __name__ == '__main__':
    main()
