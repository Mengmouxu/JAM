"""Joint transition, action, distributional, and motion alignment objectives."""

from contextlib import nullcontext
import torch
import torch.distributed as dist
from ..data.sampling import (
    horizon_targets,
    coverage_weights,
    balanced_context_weights,
    causal_world_hidden,
    causal_policy_hidden,
    weighted_anchor_mean,
)
from .motion_objective import motion_alignment_loss, rgb_readout_losses
from .transition_loss import transition_velocity_error
from ..config import validate_transition_loss
from .pose_objective import quaternion_pose_components
from .metrics import command_delta_metrics
from .action_history import action_history_inputs
from ..quaternion import quaternion_angle


def prepare_images(batch):
    """Normalize raw uint8 once while retaining it for signed differences."""
    raw = batch["seq"]
    if raw.dtype != torch.uint8:
        raise TypeError("training sequences must retain raw uint8 images")
    images = raw.float() / 255.0
    mean = images.new_tensor([0.485, 0.456, 0.406]).reshape(1, 1, 1, 3, 1, 1)
    std = images.new_tensor([0.229, 0.224, 0.225]).reshape(1, 1, 1, 3, 1, 1)
    images = (images - mean) / std
    return (
        images * batch["seq_valid_mask"].to(images.dtype)[..., None, None, None, None]
    )


def encode_image_differences(model, batch, valid, *, lag, encoder_frozen, chunk_size):
    raw = batch["seq"]
    differences = raw.new_zeros(
        raw.shape[0], raw.shape[1] - lag, *raw.shape[2:], dtype=torch.float32
    )
    indices = valid.nonzero(as_tuple=True)
    selected = (raw[:, lag:][indices].float() - raw[:, :-lag][indices].float()) / 255.0
    differences[indices] = selected / selected.new_tensor([0.229, 0.224, 0.225]).reshape(
        1, 1, 3, 1, 1
    )
    with torch.no_grad() if encoder_frozen else nullcontext():
        tokens = model.encode_spatial_only(
            differences, chunk_size, valid, encoder=model.vision_backbone
        )
    roles = batch.get("camera_role_ids")
    if roles is not None and roles.ndim == 3:
        roles = roles[:, :-lag]
    return model.aggregate_tokens(tokens, valid, roles, image_type="diff")


def _action_geometry(batch, horizon):
    strides = batch["sample_stride"]
    if not bool((strides == strides[0]).all()):
        raise ValueError("a batch must use one observation stride")
    stride = int(strides[0])
    if horizon % stride:
        raise ValueError("action horizon must land on an encoded observation")
    lag = horizon // stride
    times = batch["frame_time"].float()
    action_times = batch["action_time"].float()
    dt = batch["transition_dt"].float()
    if not torch.allclose(
        times.diff(dim=1)[batch["pad_mask"].bool()],
        dt[batch["pad_mask"].bool()],
        atol=1e-5,
        rtol=1e-4,
    ):
        raise ValueError(
            "observation endpoints disagree with physical transition times"
        )
    return stride, lag, times, action_times


def action_command_continuous(actions, adapter, entity_dim=7):
    """Benchmark-space continuous values; metrics never mix incompatible units."""
    entities = actions.float().reshape(*actions.shape[:-1], -1, entity_dim)
    return entities[..., :-1]


def embedding_gradient_metrics(objectives, embedding):
    """Gradient diagnostics at raw z, excluding the separate live diff target."""
    gradients = {}
    for name, objective in objectives.items():
        grad = (
            torch.autograd.grad(
                objective, embedding, retain_graph=True, allow_unused=True
            )[0]
            if objective.requires_grad and embedding.requires_grad
            else None
        )
        gradients[name] = (
            torch.zeros_like(embedding, dtype=torch.float32)
            if grad is None
            else grad.detach().float()
        )
    names = list(gradients)
    gram = torch.stack(
        [
            torch.stack([(gradients[a] * gradients[b]).sum() for b in names])
            for a in names
        ]
    )
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(gram)
    norms = gram.diag().clamp_min(0).sqrt()
    result = {
        f"grad_z/{name}_ratio": norms[i] / norms.sum().clamp_min(1e-12)
        for i, name in enumerate(names)
    }
    result.update({f"grad_z/{name}_norm": norms[i] for i, name in enumerate(names)})
    # A zero gradient has no direction; omit its cosine rather than log orthogonality.
    result.update(
        {
            f"grad_z/{a}_vs_{b}": (gram[i, j] / (norms[i] * norms[j])).clamp(-1, 1)
            for i, a in enumerate(names)
            for j, b in enumerate(names)
            if i < j and bool((norms[i] > 0) & (norms[j] > 0))
        }
    )
    return result


def compute_losses(
    model, z, batch, regularizer, cfg, *, training, encoder_frozen=False
):
    """Supervise both transition branches and align motion over its own time interval."""
    validate_transition_loss(cfg.get("transition_loss"))
    if z.ndim != 3:
        raise ValueError("canonical training requires one fused raw state")
    predictor, action_head = model.predictor, model.action_head
    horizon = action_head.action_chunk_size
    prediction_horizon = int(batch["prediction_horizon"][0]) if "prediction_horizon" in batch else horizon
    ratio = int(batch["controls_per_frame"][0]) if "controls_per_frame" in batch else 1
    world_steps = int(batch["world_action_steps"][0]) if "world_action_steps" in batch else int(batch["sample_stride"][0])
    stride, lag, times, action_times = _action_geometry(batch, prediction_horizon)
    world_target, world_valid = horizon_targets(z, batch, 1, world_steps)
    policy_target, valid = horizon_targets(z, batch, lag, horizon)
    n = policy_target.shape[1]
    policy_duration = times[:, lag:] - times[:, :-lag]
    if not torch.allclose(
        policy_duration[valid], action_times[:, :n, -1][valid], atol=1e-5, rtol=1e-4
    ):
        raise ValueError("Policy transition endpoints must match the video clock and action labels the control clock")
    world_weights = batch["world_sampling_weight"].to(z.device)
    policy_weights = batch["policy_sampling_weight"].to(z.device)
    if training:
        first = (batch["start_idx"].to(z.device) // stride + 1).clamp_max(n)
        factor = policy_weights[:, :1] * first[:, None]
        world_weights = balanced_context_weights(batch, world_valid, world_valid.shape[1])
        policy_weights = balanced_context_weights(batch, valid, cfg.train.context_length, factor)
    mean = weighted_anchor_mean
    actions = batch["action_target"].float()
    mask = batch["action_valid"].bool()
    normalized = (
        action_head._normalize_action(actions).masked_fill(~mask[..., None], 0).detach()
    )
    world_context = causal_world_hidden(
        predictor,
        z,
        batch,
        world_valid,
        actions=normalized[:, :, :world_steps],
        action_mask=mask[:, :, :world_steps],
    )
    world_duration = batch["frame_time"][:, 1:] - batch["frame_time"][:, :-1]
    predicted_world_displacement = predictor.predict_latent_displacement(world_context, horizon_s=world_duration[:, :world_context.size(1)], valid=world_valid)
    instruction_tokens, instruction_mask = model.encode_instruction(
        batch["text"], device=z.device, dtype=z.dtype
    )
    policy_context, _ = causal_policy_hidden(
        predictor,
        z,
        batch,
        valid,
        max_context=cfg.train.context_length,
        training=training,
        text_tokens=instruction_tokens,
        text_mask=instruction_mask,
        shared=True,
    )
    predicted_policy_displacement = predictor.predict_policy_displacement(policy_context, horizon=prediction_horizon, valid=valid, horizon_s=policy_duration)
    condition = model.action_condition(z[:, :n], policy_context)
    anchor_indices = valid.nonzero(as_tuple=True)
    has_anchors = anchor_indices[0].numel() > 0
    if has_anchors:
        owners = anchor_indices[0]
        cond = condition[anchor_indices]
        at = action_times[:, :n][anchor_indices]
    else:
        owners = torch.zeros(1, device=z.device, dtype=torch.long)
        cond = condition.new_zeros(1, *condition.shape[2:]) + condition.sum() * 0
        at = action_times[0, :1]
    history, history_metrics = action_history_inputs(
        action_head, valid, batch, training=training, options=cfg.get('action_history', {}),
        anchor_indices=anchor_indices)
    future_target = normalized[:, :n]
    if action_head.quaternion_pose:
        # The World branch keeps absolute coordinates. Only the future action head uses delta,
        # relabelled from the exact augmented reference passed as its prefix.
        future_target = torch.zeros_like(future_target)
        if has_anchors:
            selected_mask = mask[:, :n][anchor_indices].unsqueeze(-1)
            future_target[anchor_indices] = action_head._normalize_future_action(
                actions[:, :n][anchor_indices].masked_fill(~selected_mask, 0),
                history['last_action']).masked_fill(~selected_mask, 0).detach()
    action_head_kwargs = dict(action_time=at, future_time=at[:, -1],
        text_tokens=instruction_tokens[owners], text_mask=instruction_mask[owners], **history)
    prediction = action_head(cond, **action_head_kwargs,
        **({'return_current_pose': True} if action_head.joint_pose else {}))
    current_prediction = prediction[:, 0] if action_head.joint_pose else None
    if action_head.joint_pose:
        prediction = prediction[:, 1:]
    output = prediction.new_zeros(normalized[:, :n].shape) + prediction.sum() * 0
    if has_anchors:
        output[anchor_indices] = prediction
    # LIBERO regresses its native commands. RoboTwin uses separate pose targets.
    if not action_head.quaternion_pose:
        error = action_head.regression_error(output, normalized[:, :n]).reshape(
            *valid.shape, horizon, -1, action_head.action_entity_dim)
        continuous = mean(error[..., :-1], valid, policy_weights)
        grip = mean(error[..., -1:], valid, policy_weights)
    else:
        continuous = grip = output.new_zeros(())
    observed_loss = continuous.new_zeros(())
    observed_metrics = {}
    current_pose_loss = None
    if action_head.quaternion_pose:
        observed_output = output.new_zeros(*valid.shape, action_head.action_dim) + current_prediction.sum()*0
        if has_anchors:
            observed_output[anchor_indices] = current_prediction
        observed_valid = valid & batch['observed_pose_valid'][:, :n].bool()
        observed_target = batch['observed_pose'][:, :n].float().masked_fill(~observed_valid[..., None], 0)
        trajectory = torch.cat((observed_output.unsqueeze(2), output), dim=2).flatten(0, 1)
        target = torch.cat((action_head._normalize_action(observed_target).unsqueeze(2), future_target), dim=2).flatten(0, 1)
        pose_valid = torch.cat((observed_valid[..., None], mask[:, :n] & valid[..., None]), dim=2).flatten(0, 1)
        components = quaternion_pose_components(trajectory, target, pose_valid,
                                               rotation_weight=action_head.rotation_loss_weight)
        components = {key: value.reshape(valid.shape) for key, value in components.items()}
        continuous = mean(components['future'], valid, policy_weights)
        grip = mean(components['gripper'], valid, policy_weights)
        current_pose_loss = mean(components['current'] + cfg.loss.gripper_weight * components['current_gripper'],
                                 observed_valid, policy_weights)
        observed_metrics.update({f'pose/{key}_loss': mean(value, observed_valid if key.startswith('current') else valid, policy_weights).detach()
                                 for key, value in components.items()})
        observed_metrics['observer/loss'] = current_pose_loss.detach()
        delta_metrics = command_delta_metrics(output, future_target,
            mask[:, :n] & valid[..., None], action_head.future_scale)
        observed_metrics.update({f'future_delta/{key}': mean(value, valid, policy_weights)
                                 for key, value in delta_metrics.items()})
        current_native = action_head._denormalize_action(observed_output).reshape(*valid.shape, 2, 8)
        current_gt = observed_target.reshape(*valid.shape, 2, 8)
        observed_metrics['observer/position_mae_mm'] = 1000 * mean(
            (current_native[..., :3]-current_gt[..., :3]).abs(), observed_valid, policy_weights).detach()
        observed_metrics['observer/rotation_deg'] = mean(quaternion_angle(current_native[..., 3:7],
            current_gt[..., 3:7]), observed_valid, policy_weights).detach() * (180 / torch.pi)
        observed_metrics['pose/quaternion_raw_norm_min'] = action_head.quaternion_raw_norm.min()
        observed_metrics['pose/quaternion_raw_norm_mean'] = action_head.quaternion_raw_norm.mean()
    motion_horizon = int(cfg.motion_alignment.get("stride", prediction_horizon))
    motion_lag = motion_horizon // stride
    if motion_horizon == prediction_horizon:
        motion_displacement, motion_valid, motion_weights = policy_target, valid, policy_weights
    else:
        motion_displacement, motion_valid = horizon_targets(z, batch, motion_lag, motion_horizon * ratio)
        motion_weights = torch.stack([
            coverage_weights(int(start), stride, z.shape[1], motion_lag)
            for start in batch["start_idx"]
        ]).to(z.device)
    difference_feature = encode_image_differences(
        model,
        batch,
        motion_valid,
        lag=motion_lag,
        encoder_frozen=encoder_frozen,
        chunk_size=cfg.vision_backbone.microbatch_size,
    )
    predicted_difference_feature = model.motion_alignment_mlp(
        motion_displacement.float(), motion_valid
    )
    state_visreg = regularizer.random_pool_components(
        z.float(),
        batch["seq_valid_mask"],
        ddp_gather=cfg.distribution_regularizer.ddp_gather,
        max_pool_size=cfg.distribution_regularizer.max_pool_size,
    )
    difference_visreg = model.difference_distribution_regularizer.random_pool_components(
        difference_feature.float(), motion_valid, ddp_gather=cfg.distribution_regularizer.ddp_gather,
        max_pool_size=cfg.distribution_regularizer.max_pool_size,
    )
    pixels, pixel_metrics, panels = rgb_readout_losses(
        model.rgb_readout,
        z,
        difference_feature,
        batch["seq"],
        motion_valid,
        cfg.motion_alignment.rgb_readout.max_pairs,
        lag=motion_lag,
        training=training,
    )
    world_error, world_energy = transition_velocity_error(
        predicted_world_displacement, world_target, world_duration, world_valid, cfg.get("transition_loss")
    )
    policy_error, policy_energy = transition_velocity_error(
        predicted_policy_displacement, policy_target, policy_duration, valid, cfg.get("transition_loss")
    )
    raw = dict(
        world_transition=mean(world_error, world_valid, world_weights),
        policy_transition=mean(policy_error, valid, policy_weights),
        action=continuous + cfg.loss.gripper_weight * grip + observed_loss,
        motion_alignment=motion_alignment_loss(predicted_difference_feature, difference_feature, motion_valid, motion_weights),
        state_visreg=state_visreg["loss"],
        difference_visreg=difference_visreg["loss"],
    )
    if current_pose_loss is not None:
        raw['current_pose'] = current_pose_loss
    weighted = {key: cfg.loss[key] * value for key, value in raw.items()}
    total = sum(weighted.values())
    probe_loss = sum(pixels.values())
    metrics = {f"loss_raw/{k}": v.detach() for k, v in raw.items()}
    metrics.update({f"loss_weighted/{k}": v.detach() for k, v in weighted.items()})
    metrics.update(pixel_metrics)
    metrics.update(observed_metrics)
    metrics.update(history_metrics)
    metrics["reconstruction/probe_loss"] = probe_loss.detach()
    metrics["loss/optimization_total"] = (total + probe_loss).detach()
    metrics.update(
        {
            "loss/total": total.detach(),
            "action/continuous_loss": continuous.detach(),
            "action/gripper_loss": grip.detach(),
            "anchors/world": world_valid.sum().float(),
            "anchors/policy": valid.sum().float(),
            "anchors/action": valid.sum().float(),
            "anchors/motion": motion_valid.sum().float(),
            "transition/world_target_energy": mean(world_energy, world_valid, world_weights).detach(),
            "transition/policy_target_energy": mean(policy_energy, valid, policy_weights).detach(),
        }
    )
    for name, parts in [("z", state_visreg), ("d", difference_visreg)]:
        metrics.update(
            {
                f"regularizer/{name}/{k}": v.detach()
                for k, v in parts.items()
                if k != "loss"
            }
        )
    if not training:
        with torch.no_grad():
            if action_head.quaternion_pose:
                decoded = output.new_zeros(output.shape)
                if has_anchors:
                    decoded[anchor_indices] = action_head._denormalize_future_action(
                        output[anchor_indices], history['last_action'])
            else:
                decoded = action_head._denormalize_action(output)
            mae = (
                action_command_continuous(decoded, cfg.data.adapter, action_head.action_entity_dim)
                - action_command_continuous(actions[:, :n], cfg.data.adapter, action_head.action_entity_dim)
            ).abs()
            if action_head.quaternion_pose:
                metrics['action_head/position_mae_mm'] = 1000 * mean(mae[..., :3], valid, policy_weights)
                pred_pose, true_pose = decoded.reshape(*decoded.shape[:-1], 2, 8), actions[:, :n].reshape(*decoded.shape[:-1], 2, 8)
                metrics['action_head/rotation_deg'] = mean(quaternion_angle(pred_pose[..., 3:7], true_pose[..., 3:7]), valid, policy_weights) * (180 / torch.pi)
            else:
                metrics["action_head/mae6"] = mean(mae, valid, policy_weights)
            metrics["action_head/gripper_error"] = mean(
                (
                    action_head.gripper_target(decoded)
                    != action_head.gripper_target(actions[:, :n])
                ).float(),
                valid,
                policy_weights,
            )
            for key, label in [("world_transition", "world"), ("policy_transition", "policy")]:
                metrics[f"transition/{label}_relative_mse"] = raw[key].detach() / metrics[
                    f"transition/{label}_target_energy"
                ].clamp_min(1e-12)
    return dict(
        loss=total + probe_loss,
        probe_loss=probe_loss,
        raw=raw,
        weighted=weighted,
        metrics=metrics,
        embedding=z,
        diff_embedding=difference_feature,
        reconstruction=panels,
    )
