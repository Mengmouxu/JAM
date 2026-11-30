"""Fixed action coordinates; controller limits are separate from this affine."""
import math

import torch


def validate_action_statistics_metadata(metadata, *, adapter, expected_action_space=None):
    """Require the same train-statistics provenance at construction and reload."""
    expected = {
        "libero": ({"osc_command"}, "signed_close"),
        "robotwin": ({"world_ee_pose_quat"}, "open_fraction"),
    }
    if not isinstance(metadata, dict):
        raise ValueError("mean_std action statistics provenance metadata is missing")
    required = {"count", "action_space", "gripper_encoding", "statistics_id",
                "normalized_gripper_encoding"}
    if required - metadata.keys():
        raise ValueError("mean_std action statistics provenance metadata is incomplete")
    count = metadata["count"]
    if isinstance(count, bool) or not isinstance(count, int) or count <= 0:
        raise ValueError("mean_std action statistics provenance count is invalid")
    if not isinstance(metadata["statistics_id"], str) or not metadata["statistics_id"].strip():
        raise ValueError("mean_std action statistics provenance identity is invalid")
    action_space, raw_gripper = expected[adapter]
    if (metadata["action_space"] not in action_space
            or (expected_action_space is not None and metadata["action_space"] != expected_action_space)
            or metadata["gripper_encoding"] != raw_gripper
            or metadata["normalized_gripper_encoding"] != "signed_close"):
        raise ValueError("mean_std action statistics provenance disagrees with adapter semantics")
    return metadata


def action_transform_parameters(stats, *, mode, std_floor, adapter, entity_dim=7):
    """Build or restore FP32 affine parameters without refitting checkpoints.

    ``physical = center + scale * normalized``. Continuous scales are positive;
    RoboTwin's negative gripper scale makes +1 close and -1 open.
    """
    if mode not in {"minmax", "mean_std", "quantile"}:
        raise ValueError("action normalization mode must be minmax, mean_std or quantile")
    floor = float(std_floor)
    if not math.isfinite(floor) or floor <= 0:
        raise ValueError("action std_floor must be finite and positive")
    if mode == "minmax":
        lo, hi = (torch.as_tensor(stats[key], dtype=torch.float32).flatten()
                  for key in ("min", "max"))
        return dict(center=.5 * (lo + hi), scale=.5 * (hi - lo))
    if adapter not in {"libero", "robotwin"}:
        raise ValueError("mean_std action normalization requires libero or robotwin")
    expected_encoding = "open_fraction" if adapter == "robotwin" else "signed_close"
    if stats.get("gripper_encoding", expected_encoding) != expected_encoding:
        raise ValueError("raw gripper encoding disagrees with the action adapter")
    if ("center" in stats) != ("scale" in stats):
        raise ValueError("persisted action center and scale must be provided together")
    if "center" in stats:
        center, scale = (torch.as_tensor(stats[key], dtype=torch.float32).flatten().clone()
                         for key in ("center", "scale"))
    else:
        if mode == "quantile":
            if "q01" not in stats or "q99" not in stats:
                raise ValueError("quantile action normalization requires training q01 and q99")
            lo, hi = (torch.as_tensor(stats[key], dtype=torch.float32).flatten()
                      for key in ("q01", "q99"))
            if lo.shape != hi.shape or not torch.isfinite(lo).all() or not torch.isfinite(hi).all() or (hi < lo).any():
                raise ValueError("action quantiles must have matching shape and finite ordered bounds")
            center, scale = .5 * (lo + hi), (.5 * (hi - lo)).clamp_min(floor)
        else:
            if "mean" not in stats or "std" not in stats:
                raise ValueError("mean_std action normalization requires training mean and std")
            center = torch.as_tensor(stats["mean"], dtype=torch.float32).flatten().clone()
            std = torch.as_tensor(stats["std"], dtype=torch.float32).flatten()
            if center.shape != std.shape or not torch.isfinite(std).all() or (std < 0).any():
                raise ValueError("action mean/std must have matching shape and finite nonnegative std")
            scale = std.clamp_min(floor).clone()
        if entity_dim == 8:
            center.reshape(-1, entity_dim)[:, 3:entity_dim-1] = 0.
            scale.reshape(-1, entity_dim)[:, 3:entity_dim-1] = 1.
        center[entity_dim-1::entity_dim] = .5 if adapter == "robotwin" else 0.
        scale[entity_dim-1::entity_dim] = -.5 if adapter == "robotwin" else 1.
    if center.shape != scale.shape or not center.numel() or center.numel() % entity_dim:
        raise ValueError("action center and scale must have matching action entity shapes")
    if not torch.isfinite(center).all() or not torch.isfinite(scale).all():
        raise ValueError("action center and scale must be finite")
    continuous = scale.reshape(-1, entity_dim)[:, :-1]
    if (continuous <= 0).any():
        raise ValueError("continuous action scale must be positive")
    expected_center, expected_scale = (.5, -.5) if adapter == "robotwin" else (0., 1.)
    if ((center[entity_dim-1::entity_dim] != expected_center).any()
            or (scale[entity_dim-1::entity_dim] != expected_scale).any()):
        raise ValueError("checkpoint gripper affine disagrees with close-positive action semantics")
    return dict(center=center, scale=scale)
