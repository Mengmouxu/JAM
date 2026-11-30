"""Fused live motion targets, with explicit gradient ownership."""

import torch
import torch.nn.functional as F
from ..data.sampling import weighted_anchor_mean


def motion_alignment_loss(prediction, target, valid, weights):
    """Both raw endpoints and Diff descriptors learn from this prediction."""
    if prediction.shape != target.shape or target.ndim != 3:
        raise ValueError("motion tensors must be matching [B,T,D]")
    return weighted_anchor_mean(
        (prediction.float() - target.float()).square(), valid, weights
    )


def rgb_readout_losses(probe, z, d, raw, valid, max_pairs, *, lag, training):
    """Diagnostic RGB and signed H-step decoding; both latent inputs stop gradients."""
    if (
        d.ndim != 3
        or z.ndim != 3
        or d.shape[:2] != valid.shape
        or d.shape[1] != z.shape[1] - lag
    ):
        raise ValueError("expected fused z/d, and matching H-step validity")
    pairs = valid.nonzero()
    devices = [d.device.index] if d.is_cuda else []
    if training:
        with torch.random.fork_rng(devices=devices):
            pairs = pairs[torch.randperm(len(pairs), device=d.device)[:max_pairs]]
    else:
        pairs = pairs[:max_pairs]
    count = len(pairs)
    if not count:
        pairs = torch.zeros(1, 2, device=d.device, dtype=torch.long)
    owners, times = pairs.unbind(-1)
    views = raw.shape[2]
    now = raw[owners, times].float() / 255
    future = raw[owners, times + lag].float() / 255
    targets = {
        kind: F.interpolate(
            value.flatten(0, 1), size=(64, 64), mode="bilinear", align_corners=False
        ).reshape(len(pairs), views, 3, 64, 64)
        for kind, value in [("z", now), ("d", future - now)]
    }
    latents = {
        "z": z[owners, times].detach()[:, None].expand(-1, views, -1),
        "d": d[owners, times].detach()[:, None].expand(-1, views, -1),
    }
    predictions = probe(latents["z"], latents["d"])
    losses = {}
    metrics = {}
    for kind, key in [("z", "rgb_probe"), ("d", "diff_pixel")]:
        error = (predictions[kind].float() - targets[kind]).square()
        losses[key] = error.mean() * bool(count)
        for v in range(views):
            mse = error[:, v].mean().detach() * bool(count)
            metrics[f"reconstruction/{kind}/view{v}_mse"] = mse
            if kind == "d":
                metrics[f"reconstruction/d/view{v}_zero_relative_rmse"] = (
                    mse / targets[kind][:, v].square().mean().clamp_min(1e-12)
                ).sqrt()
    panels = {
        k: {
            "prediction": v[: min(count, 2)].detach(),
            "target": targets[k][: min(count, 2)].detach(),
        }
        for k, v in predictions.items()
    }
    return losses, metrics, panels
