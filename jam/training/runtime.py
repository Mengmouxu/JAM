"""Rank/worker resource limits; model equations and sample order stay unchanged."""
import os

import torch


_HOST_METADATA = frozenset({'start_idx', 'episode_index', 'sample_stride',
    'world_action_steps', 'prediction_horizon', 'controls_per_frame', 'seq_len',
    'source_id', 'effective_fps', 'task_key', 'episode_key', 'progress'})


def transfer_training_batch(batch, device):
    """Keep Python control metadata on the host, avoiding scalar CUDA waits."""
    from lightning.fabric.utilities.apply_func import move_data_to_device
    return {key: value if key in _HOST_METADATA else move_data_to_device(value, device)
            for key, value in batch.items()}


def configure_training_runtime(cfg):
    threads = int(cfg.train.get('cpu_threads', 4))
    if threads < 1:
        raise ValueError('train.cpu_threads must be positive')
    torch.set_num_threads(threads)
    os.environ.setdefault('OMP_NUM_THREADS', str(threads))
    os.environ.setdefault('MKL_NUM_THREADS', str(threads))
    torch.set_float32_matmul_precision('high')
    # Variable numbers of valid frames create new DINO patch-convolution shapes.
    torch.backends.cudnn.benchmark = cfg.train.get("cudnn_benchmark", True)


def initialize_data_worker(worker_id, *, rank):
    """Bound decoder thread pools while retaining Lightning's exact RNG setup."""
    if os.environ.get('PL_SEED_WORKERS') == '1':
        from lightning.fabric.utilities.seed import pl_worker_init_function
        pl_worker_init_function(worker_id, rank=rank)
    torch.set_num_threads(1)
    try:
        import cv2
        cv2.setNumThreads(1)
    except ImportError:
        pass


def compile_encoder_blocks(encoder):
    """Compile tensor-only ViT blocks, retaining original module/state names.

    Compiling HF's outer output-capture decorators is incompatible with the
    installed Torch/Transformers pair. Blocks avoid that wrapper and support
    dynamic valid-frame counts and the freeze/unfreeze transition.
    """
    import torch._inductor.config as inductor_config
    inductor_config.compile_threads = int(os.environ.get('TORCHINDUCTOR_COMPILE_THREADS', '2'))
    # Request eager-style BF16 casts; compiled kernels are not bitwise identical.
    inductor_config.emulate_precision_casts = True
    inductor_config.force_same_precision = True
    for layer in encoder.spatial_layers:
        layer.compile(dynamic=True)


def compile_trainable_blocks(model):
    """Fuse tensor work inside blocks, retaining module/parameter identities."""
    import torch._inductor.config as config
    import torch._functorch.config as autograd_config
    config.compile_threads = int(os.environ.get('TORCHINDUCTOR_COMPILE_THREADS', '2'))
    config.emulate_precision_casts = True
    config.force_same_precision = True
    # Gradient diagnostics retain the same graph for several objective VJPs.
    # Donating saved buffers to the first compiled backward would destroy it.
    autograd_config.donated_buffer = False
    for block in model.predictor.layers:
        block.compile(dynamic=True)
    for block in model.action_head.blocks:
        block.compile(dynamic=True)
    for attention in model.action_head.cross_attention:
        attention.compile(dynamic=True)
