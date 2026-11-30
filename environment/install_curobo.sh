#!/usr/bin/env bash
set -euo pipefail

JAM_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
CUROBO_ROOT="${1:?Pass the CuRobo checkout directory}"
if [[ -z "${CUDA_HOME:-}" ]]; then
    CUDA_HOME="$(python -c 'from torch.utils.cpp_extension import CUDA_HOME; print(CUDA_HOME or "")')"
fi
if [[ ! -x "$CUDA_HOME/bin/nvcc" ]] || ! "$CUDA_HOME/bin/nvcc" --version | grep -q 'release 12\.4,'; then
    printf 'Set CUDA_HOME to a CUDA 12.4 toolkit with nvcc.\n' >&2
    exit 1
fi
python - <<'PY'
import torch

if torch.__version__ != "2.6.0+cu124":
    raise SystemExit("Activate the JAM environment with PyTorch 2.6.0+cu124 before building CuRobo.")
PY

source "$JAM_ROOT/environment/checkout_source.sh"
checkout_source "$CUROBO_ROOT" "${JAM_CUROBO_REPOSITORY:-https://github.com/NVlabs/curobo.git}" d64c4b005459db10c5dd867d8b30a87d5bda9bdb

requirements="$JAM_ROOT/eval/robotwin/requirements.txt"
# TOPP-RA builds from source against the same NumPy ABI used at runtime.
python -m pip install --build-constraint "$JAM_ROOT/requirements.txt" \
    --build-constraint "$requirements" -c "$JAM_ROOT/requirements.txt" -r "$requirements"

export CUDA_HOME
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
MAX_JOBS="${MAX_JOBS:-4}" python -m pip install --no-build-isolation --no-deps -e "$CUROBO_ROOT"
