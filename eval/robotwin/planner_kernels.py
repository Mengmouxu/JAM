"""Build the model-side LBFGS kernel from the installed CuRobo v0.7.8 sources.

The reduction repair follows https://github.com/NVlabs/curobo/pull/708.
"""
from hashlib import sha256
from importlib import import_module
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile

import torch

LBFGS_KERNEL_VERSION = 'curobo-v078-lbfgs-warp-reduction-pr708-v2'
SOURCE_SHA256 = {
    'check_cuda.h': '46848842a45fdc535c9a6784912a3bbe2ac9dcf858c3192f393170022b4f7c39',
    'cuda_precisions.h': '7942db90395149138c2f0a13bfe8e60016d3fdf9dfe697b4bfe74b38c379387a',
    'helper_math.h': '6520a4fb82705d44abdfc23e3155f986dfbef06f517545d910ca3366f21be214',
    'lbfgs_step_cuda.cpp': '1b5863f904884cedc053d707a6a326259de754a446f5852c468bfd1ce6667e15',
    'lbfgs_step_kernel.cu': '0decd2ad0cafa31d15cd43454bddfc3f9e7c43ea1ee3b298c067743af83e4656',
}
REPAIRED_SHA256 = '512ac03f4b3f065fbb44811e351220fcac962e44331dc52cde01cb40f2cdac2c'
CUDA_FLAGS = ['--threads=2', '-O3', '--ftz=true', '--fmad=true',
              '--prec-div=false', '--prec-sqrt=false']
_installed = None

# Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
#
# NVIDIA CORPORATION, its affiliates and licensors retain all intellectual
# property and proprietary rights in and to this material, related
# documentation and any modifications thereto. Any use, reproduction,
# disclosure or distribution of this material and related documentation
# without an express license agreement from NVIDIA CORPORATION or
# its affiliates is strictly prohibited.
_REDUCE_V1 = r"""    __forceinline__ __device__ void reduce_v1(scalar_t v, int m, psum_t *data,
                                              scalar_t *result)
    {
      const int lane = threadIdx.x & 31;
      const int warp_id = threadIdx.x >> 5;
      const int warp_base = warp_id * 32;
      const int remaining = m - warp_base;
      const int warp_elems = remaining < 32 ? remaining : 32;
      const unsigned warp_mask = __activemask();
      psum_t val = v;

      #pragma unroll
      for (int offset = 1; offset < 32; offset <<= 1)
      {
        const psum_t other = __shfl_down_sync(warp_mask, val, offset);
        if (lane + offset < warp_elems)
        {
          val += other;
        }
      }

      if (lane == 0)
      {
        if (m < 32)
        {
          result[0] = (scalar_t)val;
        }
        else
        {
          data[warp_id] = val;
        }
      }

      if (m >= 32)
      {
        __syncthreads();

        if (warp_id == 0)
        {
          const int warp_count = (m + 31) / 32;
          const unsigned first_warp_mask = __activemask();
          psum_t block_val = lane < warp_count ? data[lane] : psum_t(0);

          #pragma unroll
          for (int offset = 1; offset < warp_count; offset <<= 1)
          {
            const psum_t other =
              __shfl_down_sync(first_warp_mask, block_val, offset);
            if (lane + offset < warp_count)
            {
              block_val += other;
            }
          }

          if (lane == 0)
          {
            result[0] = (scalar_t)block_val;
          }
        }
      }

      __syncthreads();
    }
""".encode() + b'    \n\n'


def repair_source(original):
    if sha256(original).hexdigest() != SOURCE_SHA256['lbfgs_step_kernel.cu']:
        raise RuntimeError('Unsupported pinned CuRobo source: lbfgs_step_kernel.cu SHA256')
    start = original.index(b'    __forceinline__ __device__ void reduce_v1(')
    end = original.index(b'    template<typename scalar_t, typename psum_t, bool rolled_ys>', start)
    repaired = original[:start] + _REDUCE_V1 + original[end:]
    # The shared kernels use data[0:32] plus data[32] for the scalar result.
    allocation = b'(((3 * v_dim)  + 1)  * history_m + 32) * sizeof(float)'
    if repaired.count(allocation) != 1:
        raise RuntimeError('Pinned CuRobo shared LBFGS allocation changed')
    repaired = repaired.replace(allocation, allocation.replace(b'+ 32', b'+ 33'))
    if sha256(repaired).hexdigest() != REPAIRED_SHA256:
        raise RuntimeError('Pinned CuRobo source repair produced unexpected bytes')
    return repaired


def _validated_sources(source):
    source = Path(source).expanduser().resolve()
    files = {}
    for name, expected in SOURCE_SHA256.items():
        try:
            data = (source/name).read_bytes()
        except OSError as error:
            raise RuntimeError(f'Missing pinned CuRobo source: {name}') from error
        if sha256(data).hexdigest() != expected:
            raise RuntimeError(f'Unsupported pinned CuRobo source SHA256: {name}')
        files[name] = data
    files['lbfgs_step_kernel.cu'] = repair_source(files['lbfgs_step_kernel.cu'])
    provenance = dict(source_directory=str(source),
        observed_input_sha256=SOURCE_SHA256['lbfgs_step_kernel.cu'],
        pristine_source_sha256=SOURCE_SHA256['lbfgs_step_kernel.cu'],
        acquisition='installed-original', git_commit=None)
    return files, provenance


def _stage_validated_sources(files, cache):
    cache = Path(cache).expanduser().resolve()
    cache.mkdir(parents=True, exist_ok=True)
    destination = cache/REPAIRED_SHA256
    if not destination.exists():
        staging = Path(tempfile.mkdtemp(prefix='.lbfgs-', dir=cache))
        try:
            for name, data in files.items():
                (staging/name).write_bytes(data)
            try:
                staging.rename(destination)
            except OSError:
                if not destination.is_dir():
                    raise
        finally:
            if staging.exists():
                shutil.rmtree(staging)
    if (not destination.is_dir() or {p.name for p in destination.iterdir()} != set(files)
            or any((destination/name).read_bytes() != data for name, data in files.items())):
        raise RuntimeError(f'Corrupt private LBFGS source cache; remove and rebuild: {destination}')
    return destination


def stage_sources(source, cache):
    """Validate the installed CuRobo sources and stage the model-only repair."""
    files, _ = _validated_sources(source)
    return _stage_validated_sources(files, cache)


def _architecture():
    major, minor = torch.cuda.get_device_capability()
    return f'sm_{major}{minor}'


def _binary_sha256(extension):
    return sha256(Path(extension.__file__).read_bytes()).hexdigest()


def _build_kernel(source, architecture):
    from torch.utils.cpp_extension import get_default_build_root, load

    identity = dict(version=LBFGS_KERNEL_VERSION, sources=SOURCE_SHA256, repaired=REPAIRED_SHA256,
        flags=CUDA_FLAGS, architecture=architecture, torch=torch.__version__,
        cuda=torch.version.cuda, abi=torch._C._GLIBCXX_USE_CXX11_ABI,
        python=sys.implementation.cache_tag)
    content = sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()[:16]
    name = f'jam_lbfgs_pr708_{content}_{architecture.replace("_", "")}'
    cache = Path(os.environ.get('TORCH_EXTENSIONS_DIR', get_default_build_root())).expanduser().resolve()/name
    if cache.is_relative_to(Path(__file__).resolve().parents[2]):
        raise RuntimeError('Private LBFGS cache must be outside the evaluation checkout')
    files, provenance = _validated_sources(source)
    staged = _stage_validated_sources(files, cache)
    build = cache/'build'
    build.mkdir(exist_ok=True)
    capability = architecture.removeprefix('sm_')
    extension = load(name=name, sources=[str(staged/name) for name in
        ('lbfgs_step_cuda.cpp', 'lbfgs_step_kernel.cu')], build_directory=str(build),
        extra_cuda_cflags=[*CUDA_FLAGS, f'-gencode=arch=compute_{capability},code=sm_{capability}'],
        with_cuda=True)
    if not callable(getattr(extension, 'forward', None)):
        raise RuntimeError('Private LBFGS extension lacks forward')
    report = dict(version=LBFGS_KERNEL_VERSION,
        original_source_sha256=SOURCE_SHA256['lbfgs_step_kernel.cu'],
        repaired_source_sha256=REPAIRED_SHA256, binary_sha256=_binary_sha256(extension),
        architecture=architecture, source_provenance=provenance)
    validate_kernel_report(report)
    return extension, report


def validate_kernel_report(report):
    if (not isinstance(report, dict) or set(report) != {'version', 'original_source_sha256',
            'repaired_source_sha256', 'binary_sha256', 'architecture', 'source_provenance'}
            or report.get('version') != LBFGS_KERNEL_VERSION
            or report.get('original_source_sha256') != SOURCE_SHA256['lbfgs_step_kernel.cu']
            or report.get('repaired_source_sha256') != REPAIRED_SHA256
            or not isinstance(report.get('binary_sha256'), str)
            or re.fullmatch('[0-9a-f]{64}', report['binary_sha256']) is None
            or not isinstance(report.get('architecture'), str)
            or re.fullmatch('sm_[1-9][0-9]+', report['architecture']) is None):
        raise ValueError('Missing or invalid isolated LBFGS kernel report')
    provenance = report['source_provenance']
    if (not isinstance(provenance, dict) or set(provenance) != {'source_directory',
            'observed_input_sha256', 'pristine_source_sha256', 'acquisition', 'git_commit'}
            or not isinstance(provenance.get('source_directory'), str)
            or '\x00' in provenance['source_directory']
            or not Path(provenance['source_directory']).is_absolute()
            or os.path.normpath(provenance['source_directory']) != provenance['source_directory']
            or provenance.get('pristine_source_sha256') != SOURCE_SHA256['lbfgs_step_kernel.cu']
            or provenance.get('acquisition') != 'installed-original'
            or provenance.get('observed_input_sha256') != SOURCE_SHA256['lbfgs_step_kernel.cu']
            or provenance.get('git_commit') is not None):
        raise ValueError('Missing or invalid isolated LBFGS source provenance')
    return report


def install_lbfgs_kernel():
    """Build once, then replace only opt's imported model alias before capture."""
    global _installed
    try:
        opt = import_module('curobo.curobolib.opt')
        if _installed is None:
            extension, report = _build_kernel(Path(opt.__file__).resolve().parent/'cpp', _architecture())
            validate_kernel_report(report)
            identity = json.dumps(report, sort_keys=True, separators=(',', ':'))
            opt.lbfgs_step_cu = extension
            _installed = (extension, json.loads(identity), identity)
        return active_kernel_report()
    except Exception as error:
        raise RuntimeError('Model CuRobo LBFGS installation/alias verification failed. '
            'Use pinned CuRobo v0.7.8 sources, matching Torch/CUDA ABI, CUDA_HOME '
            'pointing to the CUDA toolkit, a working C++ compiler and ninja; '
            'TORCH_EXTENSIONS_DIR must be a writable external cache. '
            f'Cause: {error}') from error


def active_kernel_report():
    """Report the installed private alias and the build active on this device."""
    if (_installed is None or import_module('curobo.curobolib.opt').lbfgs_step_cu is not _installed[0]):
        raise RuntimeError('Model CuRobo LBFGS private alias is not installed')
    _, report, identity = _installed
    try:
        current_identity = json.dumps(report, sort_keys=True, separators=(',', ':'))
    except (TypeError, ValueError) as error:
        raise RuntimeError('Model CuRobo LBFGS installed report/provenance changed') from error
    if current_identity != identity:
        raise RuntimeError('Model CuRobo LBFGS installed report/provenance changed')
    if report['architecture'] != _architecture():
        raise RuntimeError('Installed model CuRobo LBFGS architecture differs from the current device')
    validate_kernel_report(report)
    return json.loads(identity)
