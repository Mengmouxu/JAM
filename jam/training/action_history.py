"""Teacher commands with tracking augmentation, without self-prediction."""
import math

import torch

from ..quaternion import normalize_quaternion, quaternion_multiply


def action_history_inputs(action_head, valid, batch, *, training, options, anchor_indices=None):
    """Pack detached expert command references as native [N,16] tensors."""
    if not getattr(action_head, 'requires_last_action', False):
        return {}, {}
    n = valid.size(1)
    values = batch['last_action'][:, :n].detach().float().clone()
    available = batch['last_action_valid'][:, :n].to(
        device=values.device, dtype=torch.bool) & valid
    if float(options.get('dropout', 0)):
        raise ValueError('command_delta reference coordinates cannot be dropped')
    # Use the initial pose when no command precedes the reset observation.
    initial = ~available & valid
    observed_valid = batch['observed_pose_valid'][:, :n].bool() & valid
    values = torch.where(initial[..., None], batch['observed_pose'][:, :n].detach().float(), values)
    available = (available | observed_valid) & valid
    if values.shape != (*valid.shape, 16):
        raise ValueError('last_action must match the encoded anchor batch')
    if training:
        arms = values.reshape(*valid.shape, 2, 8)
        position_std = float(options['position_noise_std'])
        angle_std = float(options['rotation_noise_std'])
        if position_std:
            arms[..., :3] += torch.randn_like(arms[..., :3]) * position_std
        if angle_std:
            vector = torch.randn_like(arms[..., :3]) * angle_std
            angle = vector.norm(dim=-1, keepdim=True)
            delta = torch.cat(((angle * .5).cos(),
                vector * .5 * torch.sinc(angle / (2 * math.pi))), -1)
            arms[..., 3:7] = normalize_quaternion(
                quaternion_multiply(arms[..., 3:7], delta))
    values = values.masked_fill(~available[..., None], 0)
    if anchor_indices is None:
        anchor_indices = valid.nonzero(as_tuple=True)
    if anchor_indices[0].numel():
        commands, command_valid = values[anchor_indices], available[anchor_indices]
    else:
        commands = values.new_zeros(1, 16)
        commands.reshape(1, 2, 8)[..., 3] = 1
        command_valid = torch.ones(1, device=valid.device, dtype=torch.bool)  # zero-weight dummy
    metrics = {
        'history/available_fraction': available.sum().float() / valid.sum().clamp_min(1),
    }
    return dict(last_action=commands, last_action_valid=command_valid), metrics
