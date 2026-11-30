"""EE endpoints relative to one fixed issued command, in world axes.

Translation is a displacement, rotation is q_future * inverse(q_reference),
and gripper remains an absolute state. There is no sum over chunk endpoints.
"""
import torch

from .quaternion import normalize_quaternion, quaternion_inverse, quaternion_multiply

COORDINATE_CONVENTION = ('world_xyz_future_minus_reference; '
                         'q_future_times_inverse_q_reference_wxyz; absolute_gripper')


def validate_statistics(stats, *, horizon, action_fps):
    """Reject a future affine fitted in another geometry, population or clock."""
    if (not isinstance(stats, dict) or stats.get('action_space') != 'command_delta_pose_quat'
            or stats.get('mode') != 'command_delta' or stats.get('action_entity_dim') != 8
            or type(stats.get('count')) is not int or stats['count'] <= 0
            or not isinstance(stats.get('statistics_id'), str) or not stats['statistics_id']
            or stats.get('gripper_encoding') != 'open_fraction'):
        raise ValueError('command_delta requires valid future statistics provenance')
    metadata = stats.get('metadata', {})
    if (stats.get('horizon') != horizon or metadata.get('horizon') != horizon
            or metadata.get('coordinate_convention') != COORDINATE_CONVENTION
            or metadata.get('action_fps') != action_fps):
        raise ValueError('command_delta future statistics geometry/horizon/clock mismatch')
    return stats


def _arms(value, reference):
    if value.shape[-1] != 16 or reference.shape[-1] != 16:
        raise ValueError('command-relative poses require two xyz/wxyz/gripper arms (16D)')
    if reference.ndim == value.ndim - 1:
        reference = reference.unsqueeze(-2)
    return (tensor.float().reshape(*tensor.shape[:-1], 2, 8)
            for tensor in (value, reference))


def encode_command_delta(future, reference):
    future, reference = _arms(future, reference)
    rotation = normalize_quaternion(quaternion_multiply(
        normalize_quaternion(future[..., 3:7]), quaternion_inverse(reference[..., 3:7])))
    # A deterministic representative for statistics/conditioning. Supervision
    # itself uses the sign-invariant quaternion metric.
    rotation = torch.where(rotation[..., :1] < 0, -rotation, rotation)
    return torch.cat((future[..., :3] - reference[..., :3], rotation,
                      future[..., 7:8]), -1).flatten(-2)


def decode_command_delta(delta, reference):
    delta, reference = _arms(delta, reference)
    rotation = normalize_quaternion(quaternion_multiply(
        normalize_quaternion(delta[..., 3:7]), normalize_quaternion(reference[..., 3:7])))
    return torch.cat((reference[..., :3] + delta[..., :3], rotation,
                      delta[..., 7:8]), -1).flatten(-2)
