# Training

Run the commands from the JAM repository root with the [JAM environment](setup.md#jam-environment) active. Both models start from DINOv3 and SigLIP. Request access to the DINOv3 backbone for your benchmark and sign in with `hf auth login` before the first download. [Backbone links](THIRD_PARTY.md)

## Start a run

### LIBERO Small

[Extract the four Fast-WAM demonstration suites](data.md#libero) under `datasets/LIBERO-fastwam/`. The [Small recipe](../configs/libero.yaml) uses four GPUs and trains for 16,000 batches.

```bash
export JAM_LIBERO_DATA="$PWD/datasets/LIBERO-fastwam"
python environment/download_backbones.py --model small --output pretrained
source pretrained/small.env.sh
python -m train --config-name=libero output_dir=outputs/train_libero
```

### RoboTwin Base

[Replay the Clean50 and Randomized500 demonstrations](data.md#robotwin) under `datasets/robotwin-training/`. After preparation, `rgb/_preparation/training_population.json` lists the recordings available for training. The [Base recipe](../configs/robotwin.yaml) uses eight GPUs and trains for 200,000 batches. Each sample is drawn from Clean or Randomized with equal probability.

```bash
export JAM_ROBOTWIN_DATA="$PWD/datasets/robotwin-training/rgb"
export JAM_ROBOTWIN_CONTROLS="$PWD/datasets/robotwin-training/controls"
python environment/download_backbones.py --model base --output pretrained
source pretrained/base.env.sh
python -m train --config-name=robotwin output_dir=outputs/train_robotwin
```

In either run directory, `config.yaml` records the resolved settings, `metrics/` holds the training logs, and `last.ckpt` is the most recent saved training checkpoint. To inspect settings before starting, use `python -m train --config-name=robotwin --cfg job --resolve`.

## Resume training

Restore the run's data and backbone environment variables, then pass its checkpoint and original output directory. For LIBERO, use the following command.

```bash
python -m train --config-name=libero output_dir=outputs/train_libero \
  resume="$PWD/outputs/train_libero/last.ckpt"
```

For RoboTwin, use `--config-name=robotwin` and `outputs/train_robotwin` for both paths.

## Export an EMA checkpoint

Choose your run below to export its exponential moving average (EMA) and evaluate it in the simulator. The export writes `model.ckpt` and the `backbones/` metadata and tokenizer into the output directory. Copy that directory as a unit when moving the model. If the original backbone directories have moved, pass their current locations to the exporter with `--vision-backbone` and `--text-backbone`.

**LIBERO Small.** With [LIBERO installed](setup.md#libero), run the first Spatial trial and record a video.

```bash
run=outputs/train_libero
python environment/export_checkpoint.py --source "$run/last.ckpt" --output "$run/export"
source .env/libero/env.sh
python -m eval.libero.eval_manager \
  --jam_ckpt "$run/export/model.ckpt" --use_ema \
  --suites libero_spatial --task_ids 0 --num_trials 1 --eval_devices 0 \
  --save_video --output_dir "$run/eval_spatial"
```

**RoboTwin Base.** Use the saved case directory from [Run one scene](evaluation.md#run-one-scene), or set `cases` to a full qualified set. Using the same cases lets you compare your model to the released policy on identical seeds and instructions.

```bash
run=outputs/train_robotwin
cases=datasets/robotwin_cases/first_clean
python environment/export_checkpoint.py --source "$run/last.ckpt" --output "$run/export"
python -m eval.robotwin.case_eval \
  --cases "$cases/cases.json" --checkpoint "$run/export/model.ckpt" \
  --output "$run/eval_$(basename "$cases")"
```

Open `eval_spatial/results.json` or `eval_first_clean/summary.json` under the corresponding training run. For benchmark-wide runs and results by task, see [Evaluation](evaluation.md).

## What the recipes learn

A training window contains 16 observations sampled every second native RGB frame. The predictor attends to up to 12 observed scene states. A complete window supplies 15 next-observation targets and 12 policy anchors with a full action chunk.

| Timing | LIBERO | RoboTwin |
| --- | --- | --- |
| Sampled observation interval | 0.10 s | 0.12 s |
| Control interval | 0.05 s | 0.02 s |
| Controls per world transition | 2 | 6 |
| Policy chunk | 8 controls over 0.40 s | 24 targets over 0.48 s |

The world branch predicts the next transition from demonstrated controls. The policy branch predicts the transition across a chunk and the actions that produce it. Both transition terms use velocity MSE in units of latent change per 0.1 s and enter the loss with equal weight. [Latent-rate calculation](model/README.md#physical-time-and-the-latent-rate-head)

LIBERO regresses min–max-normalized control commands. RoboTwin takes the previous command as input. Translation and rotation targets share one reference for the whole chunk, while each gripper target specifies an absolute opening. Translation and gripper use MSE and rotation uses a sign-invariant quaternion loss with weight 0.5. The [sampler](../jam/data/sampling.py) selects Clean or Randomized with probability 0.5 per sample, then draws an eligible training window from that source.

| Loss coefficient | LIBERO | RoboTwin |
| --- | --- | --- |
| World / policy transition | 1 / 1 | 1 / 1 |
| Future action imitation | 1 | 64 |
| Current pose | — | 6 |
| Motion alignment | 1 | 1 |
| Scene / difference VISReg | 2 / 4 | 2 / 4 |
| Gripper factor within action and pose losses | 0.1 | 0.1 |

Both recipes use AdamW, BF16, global batch 64, and EMA decay 0.999. The peak learning rates are 0.0001 for the predictor and action head and 0.00005 for the visual backbone. The backbone starts updating after 1,000 batches. Optimizer groups use a 500-update warm-up and cosine decay, with weight decay 0.01 and gradient clipping at 1.0. LIBERO runs 40 epochs of 400 batches. RoboTwin runs 200 epochs of 1,000 batches.
