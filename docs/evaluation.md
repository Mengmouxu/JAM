# Evaluation

Activate the JAM environment in the repository root and [install the simulator](setup.md) for your benchmark. Use the [released weights](../README.md#2-pretrained-models) or [export the EMA from your training run](training.md#export-an-ema-checkpoint). LIBERO includes its evaluation initial states. RoboTwin builds evaluation scenes with its scripted expert.

## LIBERO

The [one-trial example](../README.md#libero) runs the first Spatial task and saves a video. For the full evaluation, use the four suites and 50 official initial states per task, for a total of 2,000 episodes.

```bash
conda activate jam
source .env/libero/env.sh
python -m eval.libero.eval_manager \
  --jam_ckpt checkpoints/libero/model.ckpt --use_ema \
  --suites libero_spatial,libero_object,libero_goal,libero_10 \
  --num_trials 50 --eval_devices 0 --output_dir outputs/libero
```

Each episode starts in a fresh environment with 30 warm-up controls. The policy uses eight-control chunks and up to 12 scene tokens, with one observation every two controls. Inference runs in FP32. The action limit is 400 for Spatial, Object, and Goal, and 700 for Long.

Read `outputs/libero/summary.txt` for the aggregate and `results.json` for each task, trial, success flag, and step count. Add `--save_video` to record rollouts. Use `--task_ids` and `--start_trial` to select tasks and initial states, or `--eval_devices 0,1,2,3` to distribute tasks. To finish an interrupted run, repeat its command with the same output directory and `--resume`.

## RoboTwin

### Run one scene

With RoboTwin installed and its checkpoint under `checkpoints/robotwin/`, run the example from the JAM repository root.

```bash
bash examples/rollout.sh robotwin
```

The expert qualifies one Clean scene for `adjust_bottle` and saves the seed and instruction under `datasets/robotwin_cases/first_clean/`. JAM runs a fresh episode on that scene each time. The command prints the three-view MP4 path. The same trial directory contains `results.json` with the success flag and step count. [Example commands](../examples/rollout.sh)

### Prepare or reuse cases

Already have a qualified set? Keep the whole case directory, including its per-task records and instructions, and [run the model](#run-the-model) on its `cases.json`.

For a new set, choose `demo_clean` or `demo_randomized`. The expert starts at seed 100000 for each task, skips unsuccessful candidates, and saves each accepted seed with its instruction. By default it collects 100 cases for each of the 50 tasks. The following commands prepare Clean on one GPU.

```bash
suite=demo_clean
cases="datasets/robotwin_cases/$suite"
python -m eval.robotwin.qualify --suite "$suite" --output "$cases"
```

For Randomized, run the same block with `suite=demo_randomized`. To distribute qualification, add `--devices 0,1,2,3`. To reuse completed tasks from a previous qualification, add `--resume-inputs /path/to/previous/cases`.

### Run the model

Set `cases` to the directory you prepared or copied. This example evaluates the full Clean set.

```bash
cases=datasets/robotwin_cases/demo_clean
python -m eval.robotwin.case_eval \
  --cases "$cases/cases.json" --checkpoint checkpoints/robotwin/model.ckpt \
  --output "outputs/robotwin/$(basename "$cases")"
```

The manifest fixes the suite, trial order, seeds, and instructions. Keeping the sampled instruction also gives each checkpoint the same wording. The policy updates its visual history every six target attempts and replans after 24 attempts. MotionGen executes the decoded poses. The environment's original task predicate determines success. Both suites use `ceil(native_limit × control_fps / (50/3))` target attempts, giving the reference×3 budget at 50 Hz.

Read `summary.json` in the output directory for the number of successes and evaluated trials. Under `eval/<task>/` you will find the trial records and three-view videos. To skip videos, add `--no-video`.

For a shorter comparison, `--trials N` selects the first N saved cases per task. Use separate output directories for different models or selections. To finish an interrupted evaluation, repeat the original command with `--resume`. Trials that exhaust the budget count as failures. Simulator errors are recorded separately for retry.

### Troubleshooting

For a copied archive, add `--check --verify-archive` to the model command to check the saved inputs before launching rollouts.

If a copied scene looks different on another machine, run the reconstruction check on one task present in the archive. This example uses `place_object_stand`.

```bash
CUDA_VISIBLE_DEVICES=0 python -m eval.robotwin.site_check \
  --cases "$cases/cases.json" --gpu-check \
  --tasks place_object_stand --episodes-per-task 1 \
  --output outputs/robotwin_scene_check.json
```

This compares two reconstructions and records the compiled planner architecture. To compare policy behavior across machines, use the same checkpoint and saved trial, then compare the success flag and executed target count. For camera or planner installation errors, see [setup troubleshooting](setup.md#troubleshooting).
