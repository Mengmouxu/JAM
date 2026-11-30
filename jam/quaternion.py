"""Unit wxyz quaternion geometry shared by pose supervision and execution.

Pose tensors end in xyz3 + wxyz4 + gripper1, in world translation axes.
Inputs broadcast in their leading dimensions; gripper is always a state.
"""
import torch


def normalize_quaternion(q, eps=1e-8):
    q = q.float()
    norm = torch.linalg.vector_norm(q, dim=-1, keepdim=True)
    identity = torch.zeros_like(q)
    identity[..., 0] = 1
    return torch.where(norm > eps, q / norm.clamp_min(eps), identity)


def quaternion_multiply(a, b):
    """Hamilton product; b acts first in the active-rotation convention."""
    a, b = a.float(), b.float()
    aw, ax, ay, az = a.unbind(-1)
    bw, bx, by, bz = b.unbind(-1)
    return torch.stack((aw*bw-ax*bx-ay*by-az*bz,
        aw*bx+ax*bw+ay*bz-az*by, aw*by-ax*bz+ay*bw+az*bx,
        aw*bz+ax*by-ay*bx+az*bw), dim=-1)


def quaternion_inverse(q):
    q = normalize_quaternion(q)
    return torch.cat((q[..., :1], -q[..., 1:]), dim=-1)


def quaternion_distance(a, b):
    """Sign-invariant angular L1 surrogate: 4 sin(geodesic_angle / 4)."""
    a, b = normalize_quaternion(a), normalize_quaternion(b)
    return 2 * torch.minimum(torch.linalg.vector_norm(a-b, dim=-1),
                             torch.linalg.vector_norm(a+b, dim=-1))


def quaternion_squared_distance(a, b):
    """Squared sign-invariant distance: 16 sin(angle/4)^2, locally angle^2."""
    a, b = normalize_quaternion(a), normalize_quaternion(b)
    return 4 * torch.minimum((a-b).square().sum(-1), (a+b).square().sum(-1))


def quaternion_angle(a, b):
    """Geodesic rotation error in radians, stable near zero and pi."""
    relative = quaternion_multiply(quaternion_inverse(a), normalize_quaternion(b))
    return 2 * torch.atan2(torch.linalg.vector_norm(relative[..., 1:], dim=-1),
                           relative[..., 0].abs())


def relative_pose(future, current):
    future, current = future.float(), current.float()
    return torch.cat((future[..., :3] - current[..., :3],
        normalize_quaternion(quaternion_multiply(quaternion_inverse(current[..., 3:7]),
                                                 normalize_quaternion(future[..., 3:7]))),
        future[..., 7:8]), dim=-1)


def reanchor_pose(future, current, actual):
    relative = relative_pose(future, current)
    return torch.cat((actual[..., :3].float() + relative[..., :3],
        normalize_quaternion(quaternion_multiply(normalize_quaternion(actual[..., 3:7]),
                                                 relative[..., 3:7])),
        relative[..., 7:8]), dim=-1)
