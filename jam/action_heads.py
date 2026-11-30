"""Deterministic physical-time Actors for native commands and world poses.

Both Actors read concatenated [z_t, h_t] and direct text tokens. Forward emits
normalized values; sample emits native controller commands or world poses.
Module names and construction order preserve the frozen reference checkpoints.
"""
from copy import deepcopy
import math

import torch
from torch import nn
import torch.nn.functional as F

from .layers import DiTActionBlock, ConditionCrossAttention


class _ActionHeadBase(nn.Module):
    """Shared physical-time queries, affine coordinates, and transformer layers."""

    direct_text_condition = True
    head_type = 'deterministic'
    physical_time = True
    condition_tokens = 2
    joint_pose = False
    quaternion_pose = False
    action_dim = 7
    action_entity_dim = 7

    def __init__(
        self, model_dim, *, hidden=None, dropout=0.0, mlp_ratio=2.0,
        depth=4, heads=4, time_dim=64, adaln_gate_bias=0.1,
        action_chunk_size=8, action_min=None, action_max=None,
        action_norm_clip=5.0, action_norm_eps=1.0e-6,
        normalization_mode='minmax', action_center=None, action_scale=None,
        output_init_std=1.0e-3, reference_dt=0.05,
        qk_rms_norm=True, qk_rms_norm_eps=1e-6,
        attention_mode='causal', loss_type='mse', rotation_loss_weight=.5,
    ):
        super().__init__()
        self.model_dim = self._positive_int(model_dim, 'model_dim')
        self.num_action_entities = self.action_dim // self.action_entity_dim
        self.action_chunk_size = self._positive_int(action_chunk_size, 'action_chunk_size')
        if attention_mode not in {'causal', 'bidirectional'}:
            raise ValueError('attention_mode must be causal or bidirectional')
        self.attention_mode = attention_mode
        self.loss_type = str(loss_type)
        if self.loss_type not in {'mse', 'l1'}:
            raise ValueError('loss_type must be mse or l1')
        self.rotation_loss_weight = float(rotation_loss_weight)
        if not math.isfinite(self.rotation_loss_weight) or self.rotation_loss_weight <= 0:
            raise ValueError('rotation_loss_weight must be positive and finite')
        if self.quaternion_pose and normalization_mode != 'quantile':
            raise ValueError('RoboTwin world poses require quantile normalization')
        self.hidden = self._positive_int(model_dim if hidden is None else hidden, 'hidden')
        heads = self._positive_int(heads, 'heads')
        depth = self._positive_int(depth, 'depth')
        self.time_dim = max(4, int(time_dim))
        self.reference_dt = float(reference_dt)
        if not math.isfinite(self.reference_dt) or self.reference_dt <= 0:
            raise ValueError(f"reference_dt must be positive, got {reference_dt}")
        self.action_norm_clip = float(action_norm_clip)
        self.action_norm_eps = max(float(action_norm_eps), 1.0e-12)
        self.normalization_mode = str(normalization_mode)
        if self.normalization_mode not in {"minmax", "mean_std", "quantile"}:
            raise ValueError("action normalization mode must be minmax, mean_std or quantile")
        if not math.isfinite(self.action_norm_clip):
            raise ValueError("action normalization clip must be finite")
        if self.normalization_mode in {"mean_std", "quantile"} and self.action_norm_clip != 0:
            raise ValueError("affine action normalization must not clip training targets")
        if self.hidden % int(heads) != 0:
            raise ValueError(f"hidden={self.hidden} must be divisible by heads={heads}")

        minimum = torch.full((self.action_dim,), -1.0) if action_min is None else torch.as_tensor(action_min)
        maximum = torch.full((self.action_dim,), 1.0) if action_max is None else torch.as_tensor(action_max)
        minimum = minimum.to(dtype=torch.float32).flatten()
        maximum = maximum.to(dtype=torch.float32).flatten()
        if minimum.numel() != self.action_dim or maximum.numel() != self.action_dim:
            raise ValueError("action_min and action_max must contain action_dim values")
        if not bool(torch.isfinite(minimum).all() & torch.isfinite(maximum).all()):
            raise ValueError("Action extrema must be finite")
        if (bool((maximum < minimum).any()) or (self.normalization_mode == "minmax"
                and bool(((maximum - minimum) <= self.action_norm_eps).any()))):
            raise ValueError("Every action normalization range must be positive")
        self.register_buffer("action_min", minimum, persistent=True)
        self.register_buffer("action_max", maximum, persistent=True)
        if self.normalization_mode in {"mean_std", "quantile"}:
            if action_center is None or action_scale is None:
                raise ValueError("affine normalization requires fixed action_center and action_scale")
            center, scale = (torch.as_tensor(value, dtype=torch.float32).flatten().clone()
                             for value in (action_center, action_scale))
            if center.numel() != self.action_dim or scale.numel() != self.action_dim:
                raise ValueError("action center and scale must contain action_dim values")
            if not bool(torch.isfinite(center).all() & torch.isfinite(scale).all()):
                raise ValueError("action center and scale must be finite")
            if bool((scale == 0).any()) or bool((scale.reshape(-1, self.action_entity_dim)[:, :-1] <= 0).any()):
                raise ValueError("action scale must be nonzero with positive continuous scales")
            for value in (center, scale) if self.action_entity_dim == 7 else ():
                if not torch.equal(value.reshape(-1, 7), value[:7].expand(self.num_action_entities, -1)):
                    raise ValueError("per-arm action heads must share normalization coordinates")
            self.register_buffer("action_center", center, persistent=True)
            self.register_buffer("action_scale", scale, persistent=True)

        self.action_queries = nn.Parameter(
            torch.randn(1, 1, self.hidden) * 0.02
        )
        if self.num_action_entities > 1:
            self.entity_position = nn.Parameter(
                torch.randn(1, self.num_action_entities, self.hidden) * 0.02
            )
        self.action_time_proj = nn.Sequential(
            nn.Linear(self.time_dim * 2, self.hidden),
            nn.SiLU(),
            nn.Linear(self.hidden, self.hidden),
        )
        self.blocks = nn.ModuleList([
            DiTActionBlock(
                self.hidden,
                heads=int(heads),
                mlp_ratio=float(mlp_ratio),
                dropout=float(dropout),
                gate_bias=float(adaln_gate_bias),
                qk_rms_norm=bool(qk_rms_norm),
                qk_rms_norm_eps=float(qk_rms_norm_eps),
            )
            for _ in range(int(depth))
        ])
        self.final_norm = nn.LayerNorm(self.hidden, elementwise_affine=False, eps=1e-6)
        self.final_mod = nn.Sequential(nn.SiLU(), nn.Linear(self.hidden, 2 * self.hidden))
        head_dim = self.action_entity_dim
        self.action_head = nn.Linear(self.hidden, head_dim)
        nn.init.zeros_(self.final_mod[-1].weight)
        nn.init.zeros_(self.final_mod[-1].bias)
        nn.init.normal_(self.action_head.weight, std=max(float(output_init_std), 0.0))
        nn.init.zeros_(self.action_head.bias)
        if self.quaternion_pose:
            # A nonzero quaternion has a well-defined normalization derivative.
            with torch.no_grad():
                self.action_head.bias[3] = 1.
            affine = self.action_center.reshape(-1, 8), self.action_scale.reshape(-1, 8)
            if not torch.equal(affine[0][:, 3:7], torch.zeros_like(affine[0][:, 3:7])) or not torch.equal(
                    affine[1][:, 3:7], torch.ones_like(affine[1][:, 3:7])):
                raise ValueError('quaternion coordinates must not use statistical scaling')
        if self.action_entity_dim == 7 and self.normalization_mode in {"mean_std", "quantile"}:
            # Physical rest and an open gripper, rather than the dataset mean.
            initial = torch.zeros(head_dim)
            initial[6::7] = torch.where(self.action_scale[:head_dim][6::7] > 0, -1., 1.)
            with torch.no_grad():
                self.action_head.bias.copy_((initial - self.action_center[:head_dim]) / self.action_scale[:head_dim])

        # Preserve the direct-text baseline's construction and RNG order.
        self.cond_proj = nn.Sequential(nn.Linear(self.model_dim, self.hidden),
                                      nn.GELU(), nn.Linear(self.hidden, self.hidden))
        self.condition_roles = nn.Parameter(torch.randn(1, self.condition_tokens, self.hidden) * .02)
        self.text_proj = nn.Linear(self.model_dim, self.hidden)
        self.text_role = nn.Parameter(torch.randn(1, 1, self.hidden) * .02)
        self.cross_attention = nn.ModuleList([
            ConditionCrossAttention(self.hidden, heads=heads, dim_head=self.hidden // heads,
                dropout=dropout, qk_rms_norm=qk_rms_norm, qk_rms_norm_eps=qk_rms_norm_eps)
            for _ in self.blocks])
        self.future_time_proj = nn.Sequential(nn.Linear(self.time_dim, self.hidden),
                                              nn.SiLU(), nn.Linear(self.hidden, self.hidden))
        for block in self.blocks:
            nn.init.normal_(block.adaLN[-1].weight, std=1e-3)
        nn.init.normal_(self.final_mod[-1].weight, std=1e-3)

    @staticmethod
    def _positive_int(value, name):
        try:
            resolved = int(value)
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError(f'{name} must be a positive integer') from exc
        if resolved <= 0 or resolved != value:
            raise ValueError(f'{name} must be a positive integer')
        return resolved

    def _time_embedding(self, t):
        half = self.time_dim // 2
        freq = torch.arange(half, device=t.device, dtype=torch.float32)
        freq = 1.0 / (10000.0 ** (freq / max(half - 1, 1)))
        angles = t.float() * freq.view(*([1] * (t.dim() - 1)), half)
        emb = torch.cat([angles.sin(), angles.cos()], dim=-1)
        if emb.size(-1) < self.time_dim:
            emb = F.pad(emb, (0, self.time_dim - emb.size(-1)))
        return emb.to(dtype=t.dtype)

    def _normalize_action(self, action):
        # Small physical commands can disappear when subtracted from large
        # extrema in BF16. Keep the complete affine action transform in FP32.
        action = action.float()
        if self.normalization_mode in {"mean_std", "quantile"}:
            center = self.action_center[:action.shape[-1]].to(device=action.device, dtype=torch.float32)
            scale = self.action_scale[:action.shape[-1]].to(device=action.device, dtype=torch.float32)
            return (action - center) / scale
        minimum = self.action_min[:action.shape[-1]].to(device=action.device, dtype=torch.float32)
        maximum = self.action_max[:action.shape[-1]].to(device=action.device, dtype=torch.float32)
        normalized = 2.0 * (action - minimum) / (
            maximum - minimum
        ).clamp_min(self.action_norm_eps) - 1.0
        if self.action_norm_clip > 0:
            normalized = normalized.clamp(
                -self.action_norm_clip, self.action_norm_clip,
            )
        return normalized

    def _denormalize_action(self, action):
        action = action.float()
        if self.normalization_mode in {"mean_std", "quantile"}:
            center = self.action_center[:action.shape[-1]].to(device=action.device, dtype=torch.float32)
            scale = self.action_scale[:action.shape[-1]].to(device=action.device, dtype=torch.float32)
            return center + scale * action
        minimum = self.action_min[:action.shape[-1]].to(device=action.device, dtype=torch.float32)
        maximum = self.action_max[:action.shape[-1]].to(device=action.device, dtype=torch.float32)
        return minimum + 0.5 * (action + 1.0) * (maximum - minimum)

    def regression_error(self, prediction, target):
        """Unreduced normalized error; subtraction stays FP32 under AMP."""
        residual = prediction.float() - target.float()
        return residual.abs() if self.loss_type == 'l1' else residual.square()

    def _condition_memory(self, condition, text_tokens, text_mask):
        width = self.condition_tokens * self.model_dim
        if condition.ndim != 2 or condition.shape[1] != width:
            raise ValueError(f'condition must have shape (N, {width})')
        condition = condition.reshape(-1, self.condition_tokens, self.model_dim)
        condition = self.cond_proj(condition) + self.condition_roles
        n = condition.shape[0]
        if text_tokens is None or text_mask is None:
            raise ValueError('direct text conditioning requires text_tokens and text_mask')
        if (text_tokens.ndim != 3 or text_tokens.shape[0] != n
                or text_tokens.shape[-1] != self.model_dim
                or text_mask.shape != text_tokens.shape[:2]):
            raise ValueError('text tokens/mask must match the action anchor batch')
        text_mask = text_mask.to(device=condition.device, dtype=torch.bool)
        text_tokens = text_tokens.to(device=condition.device, dtype=condition.dtype)
        text_tokens = text_tokens.masked_fill(~text_mask[..., None], 0)
        condition = torch.cat((condition, self.text_proj(text_tokens) + self.text_role), dim=1)
        memory_mask = torch.cat((torch.ones(n, self.condition_tokens, device=condition.device, dtype=torch.bool),
                                 text_mask), dim=1)
        return condition, memory_mask

    def _action_mask(self, action_mask, condition):
        shape = (condition.size(0), self.action_chunk_size)
        if action_mask is None:
            return torch.ones(shape, device=condition.device, dtype=torch.bool)
        mask = torch.as_tensor(action_mask, device=condition.device, dtype=torch.bool)
        if mask.shape != shape:
            raise ValueError('action_mask must have shape (N,H)')
        return mask

    def _queries_and_time(self, condition, action_time, future_time, action_mask):
        n = condition.size(0)
        at = torch.as_tensor(action_time, device=condition.device, dtype=torch.float32)
        ft = torch.as_tensor(future_time, device=condition.device, dtype=torch.float32)
        if at.shape != (n, self.action_chunk_size) or ft.shape not in {(n,), (n, 1)}:
            raise ValueError('action_time must be (N,H) and future_time (N,) or (N,1)')
        checked_at = at if action_mask is None else at.masked_fill(~action_mask, 0)
        if not bool(torch.isfinite(checked_at).all() & torch.isfinite(ft).all()):
            raise ValueError('action_time and future_time must be finite')
        # action_time contains control endpoints. Subtraction must precede
        # autocast: BF16 endpoints can erase short physical intervals.
        with torch.autocast(device_type=condition.device.type, enabled=False):
            start = torch.cat((torch.zeros_like(at[:, :1]), at[:, :-1]), dim=1)
            duration = at - start
            valid_duration = duration if action_mask is None else duration[action_mask]
            if bool((valid_duration <= 0).any()) or bool((ft <= 0).any()):
                raise ValueError('valid action intervals and plan horizons must be positive')
            if action_mask is not None:
                start = start.masked_fill(~action_mask, 0)
                duration = duration.masked_fill(~action_mask, 0)
            if not bool(torch.isfinite(start).all() & torch.isfinite(duration).all()):
                raise ValueError('valid action intervals require finite start and duration')
            time_embedding = torch.cat((
                self._time_embedding(start.unsqueeze(-1) / self.reference_dt),
                self._time_embedding(duration.unsqueeze(-1) / self.reference_dt)), dim=-1)
        tokens = self.action_queries + self.action_time_proj(time_embedding)
        if self.num_action_entities > 1:
            tokens = (tokens.unsqueeze(2) + self.entity_position.unsqueeze(1)).reshape(
                n, self.action_chunk_size * self.num_action_entities, self.hidden)
        cond = self.future_time_proj(
            self._time_embedding(ft.reshape(n, 1) / self.reference_dt)).unsqueeze(1)
        return tokens, cond

    def _prepare(self, condition, action_time, future_time, text_tokens, text_mask, action_mask):
        memory, memory_mask = self._condition_memory(condition, text_tokens, text_mask)
        valid = None if action_mask is None else self._action_mask(action_mask, condition)
        tokens, modulation = self._queries_and_time(memory, action_time, future_time, valid)
        return tokens, modulation, memory, memory_mask, valid

    def _check_actions(self, actions, condition, name):
        expected = (condition.size(0), self.action_chunk_size, self.action_dim)
        if tuple(actions.shape) != expected:
            raise ValueError(f'{name} must have shape {expected}')
        return actions.to(device=condition.device, dtype=torch.float32)

    def action_loss(self, condition, actions, *, action_time, future_time,
                    text_tokens=None, text_mask=None, action_mask=None,
                    gripper_loss_weight=.1, observed_pose=None, observed_pose_valid=None,
                    last_action=None, last_action_valid=None):
        """Native labels -> FP32 normalized, masked per-anchor loss components."""
        valid = self._action_mask(action_mask, condition)
        actions = self._check_actions(actions, condition, 'actions')
        actions = actions.masked_fill(~valid[..., None], 0)
        if not bool(torch.isfinite(actions).all()):
            raise ValueError('valid actions must be finite')
        target = (self._normalize_future_action(actions, last_action)
                  if self.quaternion_pose
                  else self._normalize_action(actions)).masked_fill(~valid[..., None], 0)
        if self.joint_pose:
            if observed_pose is None or observed_pose_valid is None:
                raise ValueError('world-pose loss requires current pose labels and validity')
            if observed_pose.shape != (condition.size(0), self.action_dim) or observed_pose_valid.shape != (condition.size(0),):
                raise ValueError('current pose labels must be (N,A) with (N,) validity')
        prediction = self(condition, action_time=action_time, future_time=future_time,
            text_tokens=text_tokens, text_mask=text_mask, action_mask=action_mask,
            **({'last_action': last_action, 'last_action_valid': last_action_valid}
               if last_action is not None or last_action_valid is not None else {}),
            return_current_pose=self.joint_pose)
        if self.joint_pose:
            current_valid = observed_pose_valid.to(device=condition.device, dtype=torch.bool)
            current = observed_pose.to(device=condition.device, dtype=torch.float32).masked_fill(~current_valid[:, None], 0)
            if not torch.isfinite(current).all():
                raise ValueError('valid current pose labels must be finite')
            target = torch.cat((self._normalize_action(current)[:, None], target), 1)
            valid = torch.cat((current_valid[:, None], valid), 1)
        if self.quaternion_pose:
            from .training.pose_objective import quaternion_pose_components
            parts = quaternion_pose_components(prediction, target, valid,
                                               rotation_weight=self.rotation_loss_weight)
            continuous_per_anchor = parts['future']
            current_per_anchor = parts['current'] + float(gripper_loss_weight) * parts['current_gripper']
            gripper_per_anchor = parts['gripper']
            return dict(loss=(continuous_per_anchor + current_per_anchor
                        + float(gripper_loss_weight) * gripper_per_anchor).mean(),
                        continuous=continuous_per_anchor.mean(), gripper=gripper_per_anchor.mean(),
                        current=current_per_anchor.mean(), prediction=prediction, target=target,
                        continuous_per_anchor=continuous_per_anchor, gripper_per_anchor=gripper_per_anchor,
                        current_per_anchor=current_per_anchor, components=parts)
        if valid.any():
            predicted, expected = prediction.float(), target.float()
            if not bool(valid.all()):
                predicted, expected = predicted[valid], expected[valid]
            if self.num_action_entities > 1:
                predicted = predicted.reshape(*predicted.shape[:-1], self.num_action_entities, self.action_entity_dim)
                expected = expected.reshape(*expected.shape[:-1], self.num_action_entities, self.action_entity_dim)
            if self.loss_type == 'mse':
                # Preserve Oct26's backward kernel and reduction order as well
                # as its scalar value: square().mean() changes FP32 gradients.
                continuous = F.mse_loss(predicted[..., :-1], expected[..., :-1])
                gripper = F.mse_loss(predicted[..., -1], expected[..., -1])
            else:
                continuous = self.regression_error(predicted[..., :-1], expected[..., :-1]).mean()
                gripper = self.regression_error(predicted[..., -1], expected[..., -1]).mean()
        else:
            continuous = gripper = (prediction.sum() + target.sum()) * 0.0
        residual = self.regression_error(prediction, target).masked_fill(~valid[..., None], 0)
        entities = self.action_dim // self.action_entity_dim
        per_entity = residual.float().reshape(condition.size(0), -1, entities, self.action_entity_dim)
        per_continuous = per_entity[..., :-1].flatten(1)
        per_gripper = per_entity[..., -1:].flatten(1)
        if bool(valid.all()):
            continuous_per_anchor = per_continuous.mean(-1)
            gripper_per_anchor = per_gripper.mean(-1)
        else:
            controls = valid.sum(-1).clamp_min(1) * entities
            continuous_per_anchor = per_continuous.sum(-1) / (controls * (self.action_entity_dim-1))
            gripper_per_anchor = per_gripper.sum(-1) / controls
        return dict(loss=continuous + float(gripper_loss_weight) * gripper,
                    continuous=continuous, gripper=gripper, prediction=prediction,
                    target=target, residual=residual, continuous_per_anchor=continuous_per_anchor,
                    gripper_per_anchor=gripper_per_anchor)

    def gripper_target(self, action):
        if self.normalization_mode in {"mean_std", "quantile"}:
            center = self.action_center[self.action_entity_dim-1::self.action_entity_dim].to(device=action.device, dtype=torch.float32)
            scale = self.action_scale[self.action_entity_dim-1::self.action_entity_dim].to(device=action.device, dtype=torch.float32)
            target = ((action[..., self.action_entity_dim-1::self.action_entity_dim].float() - center) / scale > 0).to(dtype=action.dtype)
            return target.squeeze(-1) if self.num_action_entities == 1 else target
        midpoint = .5 * (self.action_min[self.action_entity_dim-1::self.action_entity_dim] + self.action_max[self.action_entity_dim-1::self.action_entity_dim])
        target = (action[..., self.action_entity_dim-1::self.action_entity_dim] > midpoint.to(action)).to(dtype=action.dtype)
        return target.squeeze(-1) if self.num_action_entities == 1 else target

    @torch.no_grad()
    def predict_actions(self, condition, **kwargs):
        return self.sample(condition, **kwargs)


    @torch.no_grad()
    def sample(self, condition, *, action_time, future_time, text_tokens=None,
               text_mask=None, action_mask=None, return_current_pose=False,
               last_action=None, last_action_valid=None):
        """One deterministic pass in native command or world-pose units."""
        prediction = self(condition, action_time=action_time,
            future_time=future_time, text_tokens=text_tokens, text_mask=text_mask,
            action_mask=action_mask, return_current_pose=return_current_pose,
            **({'last_action': last_action, 'last_action_valid': last_action_valid}
               if last_action is not None or last_action_valid is not None else {}))
        if self.quaternion_pose:
            future = prediction[:, 1:] if return_current_pose else prediction
            decoded = self._denormalize_future_action(future, last_action)
            if return_current_pose:
                decoded = torch.cat((self._denormalize_action(prediction[:, :1]), decoded), 1)
            return decoded
        return self._denormalize_action(prediction)


class LiberoActionHead(_ActionHeadBase):
    """Single-arm action head for native OSC commands."""

    def _decode(self, tokens, cond, memory, memory_mask, action_mask):
        attn_mask = None
        if self.attention_mode == 'causal':
            time_index = torch.arange(self.action_chunk_size, device=tokens.device)
            attn_mask = time_index[:, None] >= time_index[None, :]
        for block, cross in zip(self.blocks, self.cross_attention):
            tokens = tokens + cross(tokens, memory, text_mask=memory_mask)
            tokens = block(tokens, cond, token_valid=action_mask, attn_mask=attn_mask)
        shift, scale = self.final_mod(cond).chunk(2, dim=-1)
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            out = self.action_head(self.final_norm(tokens.float()) * (1 + scale.float()) + shift.float())
        return out if action_mask is None else out.masked_fill(~action_mask[..., None], 0)

    def forward(self, condition, *, action_time, future_time, text_tokens=None,
                text_mask=None, action_mask=None, return_current_pose=False):
        if return_current_pose:
            raise ValueError('current pose is only available on RoboTwinPoseActionHead')
        return self._decode(*self._prepare(condition, action_time, future_time,
                                          text_tokens, text_mask, action_mask))


class RoboTwinPoseActionHead(_ActionHeadBase):
    """Predict one command-relative future chunk and a separate current pose."""

    action_dim = 16
    action_entity_dim = 8
    joint_pose = True
    quaternion_pose = True
    requires_last_action = True
    target_representation = 'command_delta'

    def __init__(self, model_dim, *, action_chunk_size=24,
                 normalization_mode='quantile', action_norm_clip=0.,
                 loss_type='mse', last_action=True, attention_mode='bidirectional',
                 future_condition='state_hidden_text', target_representation='command_delta',
                 future_center, future_scale, **kwargs):
        if (last_action is not True or target_representation != 'command_delta'
                or future_condition != 'state_hidden_text' or attention_mode != 'bidirectional'
                or loss_type != 'mse'):
            raise ValueError('RoboTwin action head requires the command_delta MSE recipe')
        super().__init__(model_dim, action_chunk_size=action_chunk_size,
                         normalization_mode=normalization_mode,
                         action_norm_clip=action_norm_clip, loss_type=loss_type,
                         attention_mode=attention_mode, **kwargs)
        center, scale = (torch.as_tensor(v, dtype=torch.float32).flatten().clone()
                         for v in (future_center, future_scale))
        if (center.shape != (16,) or scale.shape != (16,)
                or not torch.isfinite(center).all() or not torch.isfinite(scale).all()
                or (scale.reshape(2, 8)[:, :7] <= 0).any()
                or not (center.reshape(2, 8)[:, 3:7] == 0).all()
                or not (scale.reshape(2, 8)[:, 3:7] == 1).all()
                or not (center.reshape(2, 8)[:, 7] == .5).all()
                or not (scale.reshape(2, 8)[:, 7] == -.5).all()):
            raise ValueError('invalid command_delta future affine')
        self.register_buffer('future_center', center)
        self.register_buffer('future_scale', scale)
        self.current_query = nn.Parameter(self.action_queries.detach().clone())
        self.current_head = deepcopy(self.action_head)
        self.last_action_proj = nn.Sequential(nn.Linear(8, self.hidden),
            nn.GELU(), nn.Linear(self.hidden, self.hidden))
        self.last_action_role = nn.Parameter(torch.randn(1, 1, self.hidden) * .02)
        # Preserve the command-delta state-dict structure and initialization order.
        self.last_action_null = nn.Parameter(torch.randn(1, 1, self.hidden) * .02)

    def _normalize_future_action(self, action, reference=None):
        """Current/World affine is separate from the fixed-reference future affine."""
        from .command_delta import encode_command_delta
        if reference is None:
            raise ValueError('command_delta needs the supplied command reference')
        return (encode_command_delta(action, reference.detach()) - self.future_center) / self.future_scale

    def _denormalize_future_action(self, action, reference=None):
        from .command_delta import decode_command_delta
        if reference is None:
            raise ValueError('command_delta needs the supplied command reference')
        return decode_command_delta(action.float() * self.future_scale + self.future_center,
                                    reference.detach())

    def _history_tokens(self, action, valid, memory):
        from .quaternion import normalize_quaternion

        n = memory.size(0)
        if action is None or valid is None:
            raise ValueError('last_action and last_action_valid are required, including initial BOS')
        action = torch.as_tensor(action, device=memory.device).detach().float()
        valid = torch.as_tensor(valid, device=memory.device, dtype=torch.bool)
        if action.shape != (n, 16) or valid.shape != (n,):
            raise ValueError('last_action must be [N,16] with validity [N]')
        if not bool(valid.all()):
            raise ValueError('command_delta requires a valid reference at every anchor, including reset')
        action = action.masked_fill(~valid[:, None], 0)
        if not bool(torch.isfinite(action).all()):
            raise ValueError('valid last_action must be finite')
        arms = action.reshape(n, 2, 8)
        if bool((arms[..., 3:7].norm(dim=-1)[valid] < 1e-8).any()):
            raise ValueError('valid last_action requires nonzero quaternions')
        q = normalize_quaternion(arms[..., 3:7])
        pivot = q.abs().argmax(dim=-1, keepdim=True)
        q = q * torch.where(q.gather(-1, pivot) < 0, -1., 1.)
        native = torch.cat((arms[..., :3], q, arms[..., 7:8].clamp(0, 1)), -1).flatten(1)
        normalized = self._normalize_action(native).reshape(n, 2, 8)
        encoded = self.last_action_proj(normalized.to(memory.dtype))
        encoded = torch.where(valid[:, None, None], encoded, self.last_action_null)
        return encoded + self.last_action_role + self.entity_position

    def pose_attention_mask(self, time_points, *, device):
        """Isolate the current-pose and command prefixes from the future block."""
        groups = torch.arange(time_points + 1, device=device)
        groups = groups.repeat_interleave(self.num_action_entities)
        mask = groups[:, None] >= groups[None, :]
        start = 2 * self.num_action_entities
        mask[start:, start:] = True
        return mask

    def _quaternion_forward(self, prepared, *, last_action, last_action_valid):
        from .quaternion import normalize_quaternion

        future, future_mod, memory, memory_mask, valid = prepared
        n, arms = future.size(0), self.num_action_entities
        zero = torch.zeros(n, 1, 1, device=future.device)
        current_time = self._time_embedding(zero)
        current = self.current_query + self.action_time_proj(torch.cat((current_time, current_time), -1))
        current = current + self.entity_position
        current_mod = self.future_time_proj(current_time).expand(n, arms, self.hidden)
        history = self._history_tokens(last_action, last_action_valid, memory)
        tokens = torch.cat((current, history, future), dim=1)
        prefix_mod = current_mod.repeat(1, 2, 1)
        future_start = prefix_mod.size(1)
        modulation = torch.cat((prefix_mod, future_mod.expand(n, future.size(1), self.hidden)), dim=1)
        token_valid = None
        if valid is not None:
            token_valid = torch.cat((torch.ones(n, future_start, device=tokens.device, dtype=torch.bool),
                                     valid.repeat_interleave(arms, -1)), dim=1)
        mask = self.pose_attention_mask(self.action_chunk_size + 1, device=tokens.device)
        # Current-pose queries read the scene. Future queries read scene, policy, and text.
        def invoke(module, *args, **kwargs):
            # Small no-grad history batches do not benefit from compiling new
            # shapes. _call_impl retains hooks while bypassing Module.compile.
            call = module._call_impl if not torch.is_grad_enabled() else module
            return call(*args, **kwargs)
        for block, cross in zip(self.blocks, self.cross_attention):
            tokens = torch.cat((
                tokens[:, :arms] + invoke(cross, tokens[:, :arms], memory[:, :1], memory_mask[:, :1]),
                tokens[:, arms:future_start],
                tokens[:, future_start:] + invoke(cross, tokens[:, future_start:], memory, memory_mask),
            ), dim=1)
            tokens = invoke(block, tokens, modulation, token_valid=token_valid, attn_mask=mask)
        tokens = torch.cat((tokens[:, :arms], tokens[:, future_start:]), 1)
        modulation = torch.cat((modulation[:, :arms], modulation[:, future_start:]), 1)
        shift, scale = self.final_mod(modulation).chunk(2, dim=-1)
        with torch.autocast(device_type=tokens.device.type, enabled=False):
            features = self.final_norm(tokens.float()) * (1 + scale.float()) + shift.float()
            raw = torch.cat((self.current_head(features[:, :arms]),
                             self.action_head(features[:, arms:])), dim=1)
            self.quaternion_raw_norm = raw[..., 3:7].detach().norm(dim=-1)
            out = torch.cat((raw[..., :3], normalize_quaternion(raw[..., 3:7]), raw[..., 7:8]), dim=-1)
            out = out.reshape(n, self.action_chunk_size + 1, self.action_dim)
        if valid is not None:
            full_valid = torch.cat((torch.ones_like(valid[:, :1]), valid), dim=1)
            out = out.masked_fill(~full_valid[..., None], 0)
        return out

    def forward(self, condition, *, action_time, future_time, text_tokens=None,
                text_mask=None, action_mask=None, return_current_pose=False,
                last_action=None, last_action_valid=None):
        prepared = self._prepare(condition, action_time, future_time, text_tokens,
                                 text_mask, action_mask)
        trajectory = self._quaternion_forward(prepared,
            last_action=last_action, last_action_valid=last_action_valid)
        return trajectory if return_current_pose else trajectory[:, 1:]
