#!/usr/bin/env bash
# Run one closed-loop episode from the JAM repository root.
set -euo pipefail

case "$*" in
    libero|robotwin) benchmark=$1 ;;
    *) echo "Usage: bash examples/rollout.sh {libero|robotwin}" >&2; exit 2 ;;
esac

mkdir -p outputs/rollouts
run=$(mktemp -d "outputs/rollouts/$benchmark-XXXXXX")

if [[ "$benchmark" == libero ]]; then
    source "${LIBERO_CONFIG_PATH:-.env/libero}/env.sh"
    python -m eval.libero.eval_manager \
        --jam_ckpt checkpoints/libero/model.ckpt --use_ema \
        --suites libero_spatial --task_ids 0 --num_trials 1 --eval_devices 0 \
        --save_video --output_dir "$run"
    video="$run/videos/libero_spatial-00-00.mp4"
else
    cases=datasets/robotwin_cases/first_clean
    mkdir -p "$cases"
    flock "$cases" python -m eval.robotwin.qualify \
        --suite demo_clean --tasks adjust_bottle --episodes 1 --output "$cases"
    python -m eval.robotwin.case_eval \
        --cases "$cases/cases.json" --checkpoint checkpoints/robotwin/model.ckpt \
        --output "$run"
    video="$run/eval/adjust_bottle/episode00_three_view.mp4"
fi

if [[ ! -s "$video" ]]; then
    echo "No rollout video was written. See the trial results in $run." >&2
    exit 1
fi
printf '\nRollout video: %s/%s\n' "$PWD" "$video"
