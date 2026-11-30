# Data preparation

For LIBERO, JAM reads the Fast-WAM demonstration archives directly after extraction. For RoboTwin, JAM replays the expert plans to align three camera streams with dense controls. Run the commands for the benchmark you plan to train, from the repository root.

## LIBERO

### Download the demonstrations

Download and extract the four LeRobot v2.1 archives from the [Fast-WAM LIBERO dataset](https://huggingface.co/datasets/yuanty/LIBERO-fastwam).

```bash
hf download yuanty/LIBERO-fastwam --repo-type dataset \
  --revision ee018b997c430bb12b5bf3c892d744798c5a2f91 \
  --include '*_no_noops_lerobot.tar.gz' \
  --local-dir datasets/LIBERO-fastwam

for archive in datasets/LIBERO-fastwam/*_no_noops_lerobot.tar.gz; do
  tar -xzf "$archive" -C datasets/LIBERO-fastwam
done

export JAM_LIBERO_DATA="$PWD/datasets/LIBERO-fastwam"
```

### Check the extracted layout

```text
LIBERO-fastwam/
├── libero_spatial_no_noops_lerobot/
├── libero_object_no_noops_lerobot/
├── libero_goal_no_noops_lerobot/
└── libero_10_no_noops_lerobot/
```

Each suite has a `meta/` directory with `info.json`, `tasks.jsonl`, and `episodes.jsonl`. Actions and timestamps are stored in `data/chunk-000/episode_*.parquet`. The two camera streams are under `videos/chunk-000/observation.images.image/` and `videos/chunk-000/observation.images.wrist_image/`.

Training reads every second RGB frame and keeps the intervening 20 Hz controls. The policy predicts eight commands per chunk. By default JAM prepares an RGB cache as needed. Set `data.frame_cache.mode=read` to use an existing cache or `data.frame_cache.mode=off` to read the videos directly.

## RoboTwin

### Download the original demonstrations

Install [RoboTwin](setup.md#robotwin), then download the Aloha AgileX Clean50 and Randomized500 archives from the [official dataset](https://huggingface.co/datasets/TianxingChen/RoboTwin2.0). Unpack each one under its task to keep the expert plans, seeds, and instructions with the original recording.

```bash
hf download TianxingChen/RoboTwin2.0 --repo-type dataset \
  --revision 3dc3b798668feb99ac61cc9086d84cbcc3d79186 \
  --include 'dataset/*/aloha-agilex_clean_50.zip' 'dataset/*/aloha-agilex_randomized_500.zip' \
  --local-dir datasets/robotwin-archives

for archive in datasets/robotwin-archives/dataset/*/*.zip; do
  task=$(basename "$(dirname "$archive")")
  mkdir -p "datasets/robotwin-original/$task"
  unzip -q -n "$archive" -d "datasets/robotwin-original/$task"
done
```

An extracted task has this layout.

```text
<task>/<subset>/
├── data/episode0.hdf5
├── _traj_data/episode0.pkl
├── instructions/episode0.json
├── seed.txt
└── scene_info.json
```

Some Randomized500 recordings used pencil assets that are absent from the current simulator. Download the historical object list. Replay uses it to reproduce object selection and keeps missing pencil slots occupied with static placeholders.

```bash
mkdir -p datasets/robotwin-source-assets
curl -fL --retry 3 \
  https://huggingface.co/datasets/TianxingChen/RoboTwin2.0/resolve/d6b48602971373cef63cd5686d11023dde35083d/objects/objaverse/list.json \
  -o datasets/robotwin-source-assets/list.json
```

### Replay and render

Run preparation with the directory you just extracted. By default it covers 50 Clean and 500 Randomized recordings for each of the 50 tasks.

```bash
python -m data_processing.robotwin_data prepare \
  --source datasets/robotwin-original \
  --source-assets datasets/robotwin-source-assets \
  --output datasets/robotwin-training --devices 0
```

For a short first run, add `--tasks adjust_bottle --episodes 0` and choose a separate output directory. To parallelize the full run, pass a comma-separated GPU list to `--devices` and set `--workers-per-gpu`.

### Read the replay report

In the output directory, `accepted_manifest.json` lists the accepted, excluded, and unresolved episodes. For a specific replay, open its report under `_preparation/episodes/`. Both subsets check that RGB frames and control states line up.

- **Clean** compares replayed commands and poses with the original demonstration.
- **Randomized** accepts a replay that completes the task and records its deviation from the original trajectory. It excludes an episode after confirming the same task failure or instability twice.
- **Unresolved episodes** include missing inputs, timeouts, simulator errors, and failed alignment checks. Inspect the affected task, subset, and episode in its report, correct the cause, and rerun the same selection in the same output directory.

For a closer look at an episode, add `--video` or independently replay it with `--verify-replay`. The `inventory` command checks source availability before rendering. To reuse existing compatible RGB recordings, pass `--reuse` with their root directory. To compare two renders, use `python -m data_processing.robotwin_data compare-files old.hdf5 new.hdf5 --output comparison.json` for both array and decoded-image comparisons.

### Point training at the prepared data

When preparation finishes, open `rgb/_preparation/training_population.json`. Its `counts` field gives the accepted Clean and Randomized totals, and `episodes` lists the task, subset, and episode IDs available to the training loader. Point training at both the RGB and dense control directories.

```bash
export JAM_ROBOTWIN_DATA="$PWD/datasets/robotwin-training/rgb"
export JAM_ROBOTWIN_CONTROLS="$PWD/datasets/robotwin-training/controls"
```

```text
robotwin-training/
├── rgb/
│   ├── <task>/
│   │   ├── aloha-agilex_clean_50/
│   │   │   ├── data/episode0.hdf5
│   │   │   └── instructions/episode0.json
│   │   └── aloha-agilex_randomized_500/
│   │       ├── data/episode0.hdf5
│   │       └── instructions/episode0.json
│   ├── _metadata/action_quality.json
│   └── _preparation/training_population.json
└── controls/
    └── <task>/<subset>/data/episode0.hdf5
```

The action-quality report identifies dense transitions above 1 m/s or 4.3633 rad/s so training can filter affected windows. You can move the prepared directory and update both paths. With random instruction variants, the training loader uses the instruction file path and sample index to select a paraphrase. Moving the data can change that choice. See the [training guide](training.md) to start a run.

### How the frames and controls line up

Replay uses RoboTwin's 4 ms physics timestep. It saves camera images every 15 ticks (60 ms) and control states every five ticks (20 ms). Each RGB frame records the index of the matching dense control state. The views are ordered head, left wrist, right wrist.

Each dense control state stores 16 values. The left arm comes first and each arm stores `x, y, z, qw, qx, qy, qz, gripper`. Quaternions are normalized and the gripper value is an opening fraction. If the current dense index is $i$, future target $j$ comes from index $i+j+1$.

The training loader normalizes current positions and future position offsets separately using the 1st and 99th percentiles and a 1 cm minimum scale. See the [model guide](model/README.md#predict-a-robotwin-chunk) for the command reference used at inference.
