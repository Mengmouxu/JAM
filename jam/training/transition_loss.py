"""Reference-time velocity errors with live latent targets."""

import torch

from ..config import validate_transition_loss


def transition_velocity_error(prediction, target, duration, valid, config):
    """Return elementwise squared error and target energy in matching units.

    Both live deltas are scaled by reference_dt / actual duration. Explicit
    velocity configuration is required; padding is sanitized before division.
    """
    reference_dt = validate_transition_loss(config)
    # Physical timestamps and loss arithmetic stay FP32 under BF16 autocast.
    duration = duration.to(device=target.device, dtype=torch.float32)
    valid = valid.bool()
    if duration.shape != valid.shape or target.shape[:2] != valid.shape:
        raise ValueError("prediction durations and validity shapes disagree")
    if bool((~torch.isfinite(duration[valid]) | (duration[valid] <= 0)).any()):
        raise ValueError("valid prediction durations must be finite and positive")
    scale = (reference_dt / duration.masked_fill(~valid, reference_dt)).masked_fill(~valid, 0)
    scale = scale[..., None]
    error = (prediction.float() - target.float()).masked_fill(~valid[..., None], 0) * scale
    target_velocity = target.float().masked_fill(~valid[..., None], 0) * scale
    return error.square(), target_velocity.square()
