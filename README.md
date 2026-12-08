# JAM: A Joint-Embedding Predictive Action Model for Visual Robot Control

This repository contains the official PyTorch implementation of JAM.

[Paper (PDF)](https://arxiv.org/pdf/2612.10944) · [Project page](https://mengmouxu.github.io/Jam/) · [Pretrained models](#2-pretrained-models) · [Inference](#3-inference) · [Training](#4-training) · [Evaluation](#5-benchmark-evaluation) · [Citation](#citation)

<p align="center">
  <img src="assets/teaser.webp" width="100%" alt="JAM uses multi-view observations to learn visual dynamics and predict robot actions.">
</p>

Robot demonstrations show both how to perform a task and how the scene changes as the robot acts. JAM learns a visual representation for both dynamics and language-guided control. Its encoder turns each synchronized set of camera views into a single scene token and learns end to end from transition and action losses.

A shared causal predictor reads the history of scene tokens. Given a segment of demonstrated actions, it forecasts the next scene transition. Given a language instruction, it predicts an action chunk and the change in scene state over that chunk. During closed-loop control, JAM generates each chunk in a single forward pass and replans as new observations arrive.

## 1. Installation

On Linux, clone JAM and create the shared environment.

```bash
git clone https://github.com/Mengmouxu/JAM.git
cd JAM
conda env create -f environment/train.yaml
conda activate jam
python -m pip install -e .
```

For closed-loop evaluation, add the simulator for your benchmark. RoboTwin also uses its simulator to replay training demonstrations.

- **LIBERO** — `bash environment/setup_libero.sh` installs MuJoCo 3.3.2, task assets, and official initial states.
- **RoboTwin 2.0** — `bash environment/setup_robotwin.sh` installs the simulator, MotionGen planner, and official assets. It requires the CUDA 12.4 toolkit.

[System packages and render check](docs/setup.md)

## 2. Pretrained models

Each EMA bundle includes the action statistics and tokenizer used at inference. Run the download command for your benchmark from the repository root.

| Model | Policy interface | Download |
| --- | --- | --- |
| [LIBERO Small](https://huggingface.co/Mengmouxu/JAM-LIBERO-Small) | Two RGB views and language → `8 × 7` native controls | `hf download Mengmouxu/JAM-LIBERO-Small --local-dir checkpoints/libero` |
| [RoboTwin Base](https://huggingface.co/Mengmouxu/JAM-RoboTwin-Base) | Three RGB views, language, and the previous command reference → `24 × 16` bimanual pose and gripper targets | `hf download Mengmouxu/JAM-RoboTwin-Base --local-dir checkpoints/robotwin` |

## 3. Inference

Run either command from the repository root after installing the corresponding simulator and downloading its weights. Each example runs the policy in closed loop, saves a new video under `outputs/rollouts/`, and prints the MP4 path. Open it in your editor or video player.

### LIBERO

Watch JAM pick up the black bowl and place it on the plate in the first Spatial task. The rollout starts from the first official initial state.

```bash
bash examples/rollout.sh libero
```

### RoboTwin

Watch JAM lift a bottle in the `adjust_bottle` task. On the first run, the scripted expert qualifies one Clean scene. JAM then resets to that seed and follows the saved instruction. Later runs reuse that scene.

```bash
bash examples/rollout.sh robotwin
```

![JAM lifts a bottle in a RoboTwin Clean scene, viewed from the head and both wrist cameras](assets/robotwin-rollout.webp)

*“Lift the plastic drink bottle upright carefully using the right arm”*

To predict actions from your own camera frames, see the [model and inference guide](docs/model/README.md#predict-a-robotwin-chunk).

## 4. Training

Training starts from DINOv3 and SigLIP. Request access to the DINOv3 backbone for your model size and sign in with `hf auth login` before downloading it. [Backbone links](docs/THIRD_PARTY.md)

**LIBERO Small.** Extract the four [Fast-WAM demonstration suites](docs/data.md#libero) under `datasets/LIBERO-fastwam`, then run the Small recipe.

```bash
export JAM_LIBERO_DATA="$PWD/datasets/LIBERO-fastwam"
python environment/download_backbones.py --model small --output pretrained
source pretrained/small.env.sh
python -m train --config-name=libero output_dir=outputs/train_libero
```

**RoboTwin Base.** [Download, replay, and check](docs/data.md#robotwin) the Clean50 and Randomized500 demonstrations. Train on the resulting RGB and dense-control directories.

```bash
export JAM_ROBOTWIN_DATA="$PWD/datasets/robotwin-training/rgb"
export JAM_ROBOTWIN_CONTROLS="$PWD/datasets/robotwin-training/controls"
python environment/download_backbones.py --model base --output pretrained
source pretrained/base.env.sh
python -m train --config-name=robotwin output_dir=outputs/train_robotwin
```

Both recipes use BF16 and a global batch size of 64. LIBERO Small takes about 2 hours for 16,000 batches on four A100s. RoboTwin Base takes about 48 hours for 200,000 batches on eight A100s. Each RoboTwin training sample has an equal chance of coming from Clean or Randomized.

To try the policy you just trained, [export its EMA and run a rollout](docs/training.md#export-an-ema-checkpoint). The same guide covers resuming a run and explains the training objectives.

## 5. Benchmark evaluation

### LIBERO suites

Run Spatial, Object, Goal, and Long with 50 official initial states per task, for 2,000 trials in total.

```bash
source .env/libero/env.sh
python -m eval.libero.eval_manager \
  --jam_ckpt checkpoints/libero/model.ckpt --use_ema \
  --suites libero_spatial,libero_object,libero_goal,libero_10 \
  --num_trials 50 --eval_devices 0 --output_dir outputs/libero
```

See `outputs/libero/summary.txt` for the suite scores and `results.json` in the same directory for individual trials. [Video recording and multi-GPU evaluation](docs/evaluation.md#libero)

### RoboTwin Clean and Randomized

Each suite has 50 tasks with 100 expert-qualified scenes per task. Start with Clean below. For Randomized, run the same commands with `suite=demo_randomized`.

```bash
suite=demo_clean
cases="datasets/robotwin_cases/$suite"
python -m eval.robotwin.qualify --suite "$suite" --output "$cases"
```

Run the policy on the saved seeds and instructions. If you already have qualified cases, set `cases` to their directory and start here.

```bash
python -m eval.robotwin.case_eval \
  --cases "$cases/cases.json" --checkpoint checkpoints/robotwin/model.ckpt \
  --output "outputs/robotwin/$(basename "$cases")"
```

Each run writes `summary.json` in its output directory and saves per-trial records and three-view videos under `eval/<task>/`. [Case reuse, parallel runs, and resuming evaluation](docs/evaluation.md#robotwin)

## TODO

- [x] Model architecture
- [x] Data processing
- [x] Training code and configs
- [x] Inference examples
- [x] Benchmark evaluation code
- [x] LIBERO Small weights on Hugging Face
- [x] RoboTwin Base weights on Hugging Face

## Citation

```bibtex
@misc{meng2026jamjointembeddingpredictiveaction,
      title={JAM: A Joint-Embedding Predictive Action Model for Visual Robot Control}, 
      author={Yanxu Meng and Yibin Yan and Ya Zhang and Weidi Xie},
      year={2026},
      eprint={2612.10944},
      archivePrefix={arXiv},
      primaryClass={cs.RO},
      url={https://arxiv.org/abs/2612.10944}, 
}
```

## Acknowledgments

JAM builds on DINOv3 and SigLIP. We thank the LIBERO and RoboTwin teams for their benchmarks, the Fast-WAM authors for the processed LIBERO demonstrations, and the RoboScope-Kit contributors for their evaluation tools. [Third-party components](docs/THIRD_PARTY.md) · [MIT license for JAM](LICENSE)

## Contact

For questions about JAM or reproducing the experiments, contact [Yanxu Meng](mailto:meng-mou-xu@sjtu.edu.cn).
