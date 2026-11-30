"""Current absolute pose and future command-relative pose objectives."""
import torch

from ..quaternion import quaternion_squared_distance


def quaternion_pose_components(prediction, target, valid, *, rotation_weight=.5):
    """Per-anchor MSE for normalized [N,1+H,16] current and future targets.

    Current absolute XYZ and future relative XYZ use separate affine statistics.
    Quaternion coordinates are unscaled and use squared sign-invariant distance.
    Current pose has its own denominator. Invalid labels may contain NaNs.
    """
    if (prediction.shape != target.shape or prediction.ndim != 3
            or prediction.shape[-1] != 16 or prediction.shape[1] < 2
            or valid.shape != prediction.shape[:2]):
        raise ValueError('quaternion pose objective requires [N,1+H,16] and valid [N,1+H]')
    with torch.autocast(device_type=prediction.device.type, enabled=False):
        p = prediction.float().masked_fill(~valid[..., None], 0).reshape(*valid.shape, 2, 8)
        t = target.float().masked_fill(~valid[..., None], 0).reshape(*valid.shape, 2, 8)
        current_valid, future_valid = valid[:, 0], valid[:, 1:]

        def average(value, mask):
            weights = mask.to(value.dtype)
            while weights.ndim < value.ndim:
                weights = weights.unsqueeze(-1)
            weights = weights.expand_as(value)
            return (value * weights).flatten(1).sum(-1) / weights.flatten(1).sum(-1).clamp_min(1)

        position_error = p[..., :3] - t[..., :3]
        position = position_error.square().mean(-1)
        rotation = quaternion_squared_distance(p[..., 3:7], t[..., 3:7])
        gripper_error = p[..., 7] - t[..., 7]
        gripper = gripper_error.square()
        result = dict(
            current_position=average(position[:, 0], current_valid),
            current_rotation=average(rotation[:, 0], current_valid),
            future_position=average(position[:, 1:], future_valid),
            future_rotation=average(rotation[:, 1:], future_valid),
            current_gripper=average(gripper[:, 0], current_valid),
            gripper=average(gripper[:, 1:], future_valid),
        )
        for name in ('current', 'future'):
            result[name] = result[name+'_position'] + float(rotation_weight) * result[name+'_rotation']
    return result
