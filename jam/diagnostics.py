"""Read-only attention capture and World and Policy latent forecasts."""
from copy import copy
import math

import torch

from jam.inference import predict_native_actions


class CLSAttentionCapture:
    """Read the actual last-block CLS attention, without a second encoder pass.

    Captures DINOv3 Q/K and the same RoPE tensors used by its normal forward.
    Hooks are removed even if encoding fails. Maps exclude register tokens.
    These maps describe encoder attention, not causal task importance.
    """

    def __init__(self, encoder):
        self.encoder = encoder
        self.maps = None
        self.handles = []
        self.parts = []

    def __enter__(self):
        layer = self.encoder.spatial_layers[-1]
        self.attention = getattr(layer, 'attention', None)
        if self.attention is None:
            self.attention = layer.attn
        if hasattr(self.attention, 'attention'):
            self.attention = self.attention.attention
        if not all(hasattr(self.attention, key) for key in ('q_proj', 'k_proj')):
            raise ValueError('CLS capture requires a DINOv3 Q/K attention module')

        def start(module, args, kwargs):
            self.parts.append({'rope': kwargs.get('position_embeddings')})

        def capture(key):
            def hook(module, args, output):
                self.parts[-1][key] = output.detach()
            return hook

        self.handles = [
            self.attention.register_forward_pre_hook(start, with_kwargs=True),
            self.attention.q_proj.register_forward_hook(capture('q')),
            self.attention.k_proj.register_forward_hook(capture('k')),
        ]
        return self

    def __exit__(self, exc_type, exc, traceback):
        for handle in self.handles:
            handle.remove()
        if exc_type is not None:
            return False
        maps = []
        heads = self.attention.num_heads
        prefix = 1 + int(self.encoder.config.num_register_tokens)
        for part in self.parts:
            q, k = part['q'], part['k']
            b, length, dim = q.shape
            q = q.reshape(b, length, heads, dim // heads).transpose(1, 2)
            k = k.reshape(b, length, heads, dim // heads).transpose(1, 2)
            if part['rope'] is not None:
                from transformers.models.dinov3_vit.modeling_dinov3_vit import apply_rotary_pos_emb
                q, k = apply_rotary_pos_emb(q, k, *part['rope'])
            scale = getattr(self.attention, 'scaling', (dim // heads) ** -.5)
            scores = (q[:, :, :1].float() @ k.float().transpose(-2, -1)) * scale
            patch = scores.softmax(-1)[:, :, 0, prefix:].mean(1)
            side = math.isqrt(patch.size(-1))
            if side * side != patch.size(-1):
                raise ValueError('attention patch tokens must form a square grid')
            maps.append(patch.reshape(b, side, side).cpu())
        self.maps = torch.cat(maps)
        self.parts.clear()
        return False


@torch.no_grad()
def forecast_policy_latents(predictor, history, *, text_tokens, text_mask,
                          horizon, steps=3, first_prediction=None):
    """Forecast at H native-step intervals on a private, irregular-time history.

    Later predictions condition on imagined states and are diagnostics only:
    training uses real observations, so recursive forecasts are out of training
    distribution. Neither the policy's real embeddings nor KV cache is modified.
    """
    if steps < 1 or horizon < 1 or not history.embeddings:
        raise ValueError('forecast needs observations, positive horizon and steps')
    private = copy(history)
    private.embeddings, private.steps = list(history.embeddings), list(history.steps)
    private.invalidate_cache()
    states, deltas = [], []
    for index in range(steps):
        prediction = first_prediction if index == 0 else None
        if prediction is None:
            prediction = private.predict(predictor, text_tokens=text_tokens, text_mask=text_mask)
        delta = predictor.predict_policy_displacement(prediction['state_h'], horizon=horizon)
        future = private.embeddings[-1] + delta
        states.append(future)
        deltas.append(delta)
        private.append(future, step=private.current_step + horizon)
    return torch.cat(states, dim=1), torch.cat(deltas, dim=1)


@torch.no_grad()
def decode_state_latents(probe, states):
    """Decode each camera with its diagnostic RGB readout."""
    if states.ndim != 3:
        raise ValueError('RGB decoding expects fused states [B,T,D]')
    b, t, _ = states.shape
    predictions = []
    for head in probe.readouts['z']:
        dtype = next(head.parameters()).dtype
        prediction = head(states.detach().flatten(0, 1).to(dtype))
        predictions.append(prediction.reshape(b, t, *prediction.shape[1:]))
    return torch.stack(predictions, dim=2)


@torch.no_grad()
def forecast_world_from_policy_actions(model, history, settings, *, text_tokens, text_mask,
                            steps=3, first_prediction=None, first_action=None,
                            last_action=None, last_action_valid=None):
    """Forecast World transitions conditioned on the Policy branch’s issued actions."""
    horizon, stride = settings.action_horizon, settings.observation_stride
    ratio = int(round(settings.control_fps / settings.native_fps))
    world_controls = stride * ratio
    if horizon % world_controls or steps < 1 or not history.embeddings:
        raise ValueError('cycle diagnostics need observations and H divisible by World controls')
    private = copy(history)
    private.embeddings, private.steps = list(history.embeddings), list(history.steps)
    private.invalidate_cache()
    world_states, world_actions, world_times = [], [], []
    endpoints, chunks = [], []
    command_history = {}
    if getattr(model.action_head, 'requires_last_action', False):
        command_history = dict(last_action=last_action, last_action_valid=last_action_valid)
    for index in range(steps):
        prediction = first_prediction if index == 0 else None
        if prediction is None:
            prediction = private.predict(model.predictor, text_tokens=text_tokens, text_mask=text_mask)
        action = first_action if index == 0 else None
        if action is None:
            action = predict_native_actions(model, prediction['state_h'].squeeze(1),
                private.embeddings[-1][:, -1], settings, text_tokens=text_tokens, text_mask=text_mask,
                **command_history)
        chunks.append(action)
        if command_history:
            command_history = dict(last_action=action[:, -1].detach(),
                last_action_valid=torch.ones(action.size(0), device=action.device, dtype=torch.bool))
        normalized = model.action_head._normalize_action(action)
        for start in range(0, horizon, world_controls):
            world_states.append(private.embeddings[-1])
            world_actions.append(normalized[:, start:start + world_controls])
            world_times.append(private.current_step * settings.native_dt)
            context = settings.context_frames
            sequence = torch.cat(world_states[-context:], dim=1)
            actions = torch.stack(world_actions[-context:], dim=1)
            times = torch.tensor(world_times[-context:], device=sequence.device, dtype=torch.float32)
            times = (times - times[0])[None].expand(sequence.size(0), -1)
            action_time = (torch.arange(1, world_controls + 1, device=sequence.device,
                dtype=torch.float32) * settings.action_dt)[None, None].expand(actions.shape[:-1])
            delta = model.predictor.predict_world_displacement(sequence, actions=actions,
                action_mask=torch.ones(actions.shape[:-1], dtype=torch.bool, device=actions.device),
                action_valid=torch.ones(sequence.shape[:2], dtype=torch.bool, device=sequence.device),
                state_time=times, action_time=action_time)[:, -1:]
            private.append(private.embeddings[-1] + delta, step=private.current_step + stride)
        endpoints.append(private.embeddings[-1])
    return torch.cat(endpoints, dim=1), torch.stack(chunks, dim=1)
