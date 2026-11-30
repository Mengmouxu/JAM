"""Accumulate monitoring vectors without per-metric host synchronization."""

import torch


@torch.no_grad()
def command_delta_metrics(prediction, target, valid, scale):
    """Per-anchor future errors before reduction by the training anchor weights.

    Inputs are normalized [...,H,16] command-delta outputs and targets, with
    [...,H] endpoint validity. A shared reference makes XYZ delta error equal
    to decoded position error. Quaternion error is reported separately in
    degrees; rotation/gripper never enter the position MAE.
    """
    from ..quaternion import quaternion_angle

    p = prediction.detach().float().masked_fill(~valid[..., None], 0).unflatten(-1, (2, 8))
    t = target.detach().float().masked_fill(~valid[..., None], 0).unflatten(-1, (2, 8))
    residual = (p[..., :3] - t[..., :3]).abs()
    physical = residual * scale.detach().float().reshape(2, 8)[:, :3] * 1000

    def average(values, mask=valid):
        weights = mask.to(values.dtype)
        return (values * weights).sum(-1) / weights.sum(-1).clamp_min(1)

    position = physical.mean((-1, -2))
    index = torch.arange(valid.shape[-1], device=valid.device)
    regions = index * 3 // valid.shape[-1]
    result = dict(position_mae_normalized=average(residual.mean((-1, -2))),
                  position_mae_mm=average(position),
                  terminal_position_mae_mm=average(position, valid & (index == index[-1])),
                  rotation_deg=average(quaternion_angle(p[..., 3:7], t[..., 3:7]).mean(-1)) * (180 / torch.pi))
    for axis, name in enumerate(('x', 'y', 'z')):
        result[f'position_{name}_mae_mm'] = average(physical[..., axis].mean(-1))
    for arm, name in enumerate(('left', 'right')):
        result[f'{name}_position_mae_mm'] = average(physical[..., arm, :].mean(-1))
    for region, name in enumerate(('near', 'middle', 'far')):
        result[f'{name}_position_mae_mm'] = average(position, valid & (regions == region))
    return result


class TrainingMetricAccumulator:
    def __init__(self):
        self.reset()

    def reset(self):
        self.keys = None
        self.window_sum = self.epoch_sum = None
        self.window_weight = self.epoch_weight = 0

    @torch.no_grad()
    def update(self, metrics, *, batch_size):
        keys = tuple(metrics)
        if self.keys is None:
            self.keys = keys
        elif self.keys != keys:
            raise ValueError("training metric names changed within an epoch")
        values = torch.stack([metrics[key].detach().float() for key in keys])
        weighted = values * batch_size
        if self.window_sum is None:
            self.window_sum = weighted.clone()
        else:
            self.window_sum.add_(weighted)
        if self.epoch_sum is None:
            self.epoch_sum = weighted.clone()
        else:
            self.epoch_sum.add_(weighted)
        self.window_weight += batch_size
        self.epoch_weight += batch_size

    def pop_window(self):
        if not self.window_weight:
            return {}
        means = dict(zip(self.keys, self.window_sum / self.window_weight))
        self.window_sum = None
        self.window_weight = 0
        return means

    def epoch_mean(self):
        if not self.epoch_weight:
            return {}, 0
        return (dict(zip(self.keys, self.epoch_sum / self.epoch_weight)),
                self.epoch_weight)
