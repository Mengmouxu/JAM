"""Disjoint AdamW groups and batch-counted delayed cosine schedules."""

import math

import torch


class DelayedWarmupCosine(torch.optim.lr_scheduler.LRScheduler):
    """Exact baseline schedule: delay, linear warmup, then cosine decay."""

    def __init__(
        self,
        optimizer,
        *,
        delay_steps,
        warmup_steps,
        max_steps,
        warmup_start_lr=0.0,
        eta_min=0.0,
        last_epoch=-1
    ):
        self.delay_steps = max(0, int(delay_steps))
        self.warmup_steps = max(1, int(warmup_steps))
        self.max_steps = int(max_steps)
        self.warmup_start_lr = float(warmup_start_lr)
        self.eta_min = float(eta_min)
        if self.max_steps <= self.delay_steps + self.warmup_steps:
            raise ValueError("max_steps must exceed delay plus warmup")
        super().__init__(optimizer, last_epoch=last_epoch)

    def get_lr(self):
        if self.last_epoch <= self.delay_steps:
            return [self.warmup_start_lr for _ in self.base_lrs]
        active = self.last_epoch - self.delay_steps
        if active <= self.warmup_steps:
            progress = active / float(self.warmup_steps)
            return [
                self.warmup_start_lr + (lr - self.warmup_start_lr) * progress
                for lr in self.base_lrs
            ]
        duration = self.max_steps - self.delay_steps - self.warmup_steps
        progress = min((active - self.warmup_steps) / float(duration), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return [self.eta_min + (lr - self.eta_min) * cosine for lr in self.base_lrs]


def set_encoder_trainability(encoder, last_layers):
    """Use -1 for the whole encoder, 0 for frozen, or N for the last N blocks."""
    encoder.requires_grad_(False)
    count = int(last_layers)
    if not -1 <= count <= len(encoder.spatial_layers):
        raise ValueError("finetune_last_layers must be -1 (all) or within backbone depth")
    if count == -1:
        encoder.requires_grad_(True)
    elif count:
        for layer in encoder.spatial_layers[-count:]:
            layer.requires_grad_(True)
        encoder.vision_model.norm.requires_grad_(True)
    encoder.force_eval = count == 0


def set_encoder_mode(encoder, last_layers, training):
    if int(last_layers) == -1:
        encoder.train(training)
        return
    encoder.eval()
    if last_layers:
        for layer in encoder.spatial_layers[-last_layers:]:
            layer.train(training)
        encoder.vision_model.norm.train(training)


def build_optimizers(model, cfg):
    """Five baseline groups; frozen parameters own no Adam state or updates."""
    groups = {
        "vision_backbone": list(model.vision_backbone.parameters()),
        "aggregator": list(model.aggregator.parameters()),
        "predictor": [
            *model.predictor.parameters(),
            *model.motion_alignment_mlp.parameters(),
        ],
        "instruction_conditioner": list(model.instruction_conditioner.parameters()),
        "action": list(model.action_head.parameters()),
    }
    if hasattr(model, "rgb_readout"):
        groups["rgb_readout"] = list(model.rgb_readout.parameters())
    names, optimizers, schedulers, owned = [], [], [], set()
    duration = cfg.train.steps_per_epoch * cfg.train.epochs
    for name, parameters in groups.items():
        parameters = [p for p in parameters if p.requires_grad]
        if not parameters:
            continue
        ids = {id(p) for p in parameters}
        if owned & ids:
            raise RuntimeError("optimizer groups overlap")
        owned |= ids
        lr = cfg.optimizer.encoder_lr if name == "vision_backbone" else cfg.optimizer.lr
        if name == "rgb_readout":
            lr = cfg.motion_alignment.rgb_readout.lr
        optimizer = torch.optim.AdamW(
            parameters,
            lr=lr,
            weight_decay=cfg.optimizer.weight_decay,
            betas=tuple(cfg.optimizer.betas),
            eps=cfg.optimizer.eps,
            fused=all(parameter.is_cuda for parameter in parameters),
        )
        scheduler = DelayedWarmupCosine(
            optimizer,
            delay_steps=cfg.train.freeze_encoder_steps if name == "vision_backbone" else 0,
            warmup_steps=cfg.optimizer.warmup_steps,
            max_steps=duration,
            eta_min=cfg.optimizer.eta_min * lr / cfg.optimizer.lr,
        )
        names.append(name)
        optimizers.append(optimizer)
        schedulers.append(scheduler)
    expected = {id(p) for p in model.parameters() if p.requires_grad}
    if expected != owned:
        raise RuntimeError("some trainable model parameters have no optimizer")
    return names, optimizers, schedulers


def clip_gradients(model, cfg):
    """Clip once after joint backward, separating the action head from representation."""
    action_ids = {id(p) for p in model.action_head.parameters()}
    probe = (
        list(model.rgb_readout.parameters()) if hasattr(model, "rgb_readout") else []
    )
    probe_ids = {id(p) for p in probe}
    groups = {
        "model": [
            p
            for p in model.parameters()
            if id(p) not in action_ids | probe_ids and p.grad is not None
        ],
        "action": [p for p in model.action_head.parameters() if p.grad is not None],
        "rgb_probe": [
            p
            for p in model.rgb_readout.readouts["z"].parameters()
            if p.grad is not None
        ],
        "diff_pixel": [
            p
            for p in model.rgb_readout.readouts["d"].parameters()
            if p.grad is not None
        ],
    }
    norms = {}
    for name, parameters in groups.items():
        limit = (
            cfg.optimizer.action_max_norm
            if name in {"action", "rgb_probe", "diff_pixel"}
            else cfg.optimizer.model_max_norm
        )
        if parameters and limit > 0:
            norms[name] = torch.nn.utils.clip_grad_norm_(parameters, limit)
    return norms
