# Installation

JAM uses one Python 3.11 environment for both benchmarks, with PyTorch 2.6.0 and CUDA 12.4. Start on Linux with glibc 2.28 or newer. Run the commands from the JAM repository root.

## JAM environment

On Ubuntu, install the system tools used by the simulators and data preparation.

```bash
sudo apt-get install git curl build-essential libvulkan1 vulkan-tools libgl1 \
  libegl1 libglib2.0-0 libx11-6 libxext6 libxrender1 libsm6 unzip
```

```bash
conda env create -f environment/train.yaml
conda activate jam
python -m pip install -e .
```

You can now [load a pretrained model](../README.md#2-pretrained-models). To run it in a simulator, continue with the benchmark below.

## LIBERO

```bash
bash environment/setup_libero.sh
source .env/libero/env.sh
```

The installer sets up the task definitions, official initial states, and assets. It pins MuJoCo 3.3.2 because the simulator version can affect how objects settle at reset. In a new shell, activate `jam` and source the same environment file before starting an evaluation. Set `LIBERO_CONFIG_PATH` before installation to choose a different configuration directory. [LIBERO evaluation](evaluation.md#libero) · [Fast-WAM setup](https://github.com/yuantianyuan01/FastWAM/blob/main/README.md#inference-with-released-checkpoints)

## RoboTwin

Install the CUDA 12.4 toolkit with `nvcc` and make the host driver's Vulkan and EGL libraries available. If CUDA is installed in a custom location, export `CUDA_HOME` in each shell used for setup, replay, or evaluation. For example, with the toolkit under `/opt/cuda-12.4`, run `export CUDA_HOME=/opt/cuda-12.4`. The rollout worker uses `$CUDA_HOME/bin/nvcc` when loading the planner extension. Setup downloads about 15 GB of simulator assets and needs additional space for extraction.

```bash
bash environment/setup_robotwin.sh
python -m eval.robotwin.render_preflight --render_device cuda:0
```

The render check captures an image from each of three test cameras in a minimal SAPIEN scene and reports which GPU rendered them. To see the head and wrist views in a real task, [run one RoboTwin scene](evaluation.md#run-one-scene). On its first use, the model planner builds and caches the repaired L-BFGS extension. For training data, continue with [demonstration replay](data.md#robotwin).

## Troubleshooting

**The render check cannot open a camera.** In a container, expose the host's NVIDIA graphics, compute, and utility capabilities. If EGL or Vulkan libraries are missing, stage them from the matching driver installer and repeat the render check.

```bash
python -m environment.stage_render_libraries --runfile /path/to/NVIDIA-driver.run
```

Use `--download` to fetch the matching installer. JAM puts the graphics libraries in `~/.cache/jam/nvidia_userlibs/<driver-version>/`. To use another directory, point `JAM_NVIDIA_USERLIBS` at the graphics libraries there.

**MotionGen reports a CuRobo source mismatch.** An existing patched checkout can differ from the source used by the model planner. Install CuRobo v0.7.8 in a fresh directory in the active JAM environment.

```bash
bash environment/install_curobo.sh "$PWD/third_party/curobo-release"
```

The extension cache is keyed by GPU architecture and PyTorch/CUDA version. If you set `TORCH_EXTENSIONS_DIR`, choose a writable directory. To compare scene reconstruction after moving installations, see the [saved-case check](evaluation.md#troubleshooting).
