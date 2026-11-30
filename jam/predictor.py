"""Shared causal predictor for the World and Policy branches.

Checkpoint tensor names, layer order, interval codes and causal reachability
match the retained pre-cleanup implementation. Context length is deterministic;
independent-window sampling remains the caller's responsibility.
"""
import math

import torch
from torch import nn

from .layers import (
    ActionChunkConditioner, StateCausalBlock, TimeIntervalEmbedding,
    _LastDimLayerNormMLP,
)


class SharedCausalPredictor(nn.Module):
    """Causal temporal predictor with a shared, interval-conditioned latent-rate head."""

    supports_shared_world_prefix = True

    def __init__(self, dim, depth=8, heads=8, dim_head=64, mlp_dim=2048,
                 dropout=0.0, qk_rms_norm_self=False, qk_rms_norm_cross=False,
                 qk_rms_norm_eps=1e-6, reference_dt=0.05, context_length=12,
                 action_dim=7, action_chunk_size=8, policy_prediction_steps=None,
                 delta_hidden_dim=None, condition_dropout=None,
                 physical_time=True, policy_horizon_seconds=None, action_entity_dim=7):
        super().__init__()
        if physical_time is not True:
            raise ValueError('SharedCausalPredictor requires physical_time=True')
        self.dim = int(dim)
        self.physical_time = True
        self.policy_horizon_seconds = policy_horizon_seconds
        self.reference_dt = float(reference_dt)
        if not math.isfinite(self.reference_dt) or self.reference_dt <= 0:
            raise ValueError(f'reference_dt must be positive, got {reference_dt}')
        self.context_length = int(context_length)
        if isinstance(context_length, bool) or self.context_length != context_length or self.context_length < 1:
            raise ValueError('context_length must be a positive integer')
        self.layers = nn.ModuleList([
            StateCausalBlock(
                dim, heads, dim_head, mlp_dim, dropout,
                qk_rms_norm_self=qk_rms_norm_self,
                qk_rms_norm_cross=qk_rms_norm_cross,
                qk_rms_norm_eps=qk_rms_norm_eps,
                condition_dropout=condition_dropout,
            )
            for _ in range(depth)
        ])
        self.final_norm = nn.LayerNorm(dim)
        delta_hidden_dim = 4 * dim if delta_hidden_dim is None else delta_hidden_dim
        if isinstance(delta_hidden_dim, bool) or not isinstance(delta_hidden_dim, int) or delta_hidden_dim < 1:
            raise ValueError("delta_hidden_dim must be a positive integer")
        if policy_horizon_seconds is None or not math.isfinite(policy_horizon_seconds) or policy_horizon_seconds <= 0:
            raise ValueError('Policy transition prediction requires positive seconds')
        self.time_embedding = TimeIntervalEmbedding(dim, self.reference_dt)
        self.latent_rate_head = _LastDimLayerNormMLP(dim, delta_hidden_dim, dim, output_init_std=1e-3)
        self.action_conditioner = ActionChunkConditioner(dim, action_dim, action_chunk_size,
            physical_time=True, action_entity_dim=action_entity_dim)
        self.condition_type = nn.Embedding(2, dim)  # instruction, outgoing action
        nn.init.normal_(self.condition_type.weight, std=.02)
        self.policy_prediction_steps = action_chunk_size if policy_prediction_steps is None else policy_prediction_steps
        if (isinstance(self.policy_prediction_steps, bool) or not isinstance(self.policy_prediction_steps, int)
                or self.policy_prediction_steps < 1):
            raise ValueError('policy_prediction_steps must be a positive integer')

    def _context_window(self, length):
        # Historical singleton context selection consumed one CPU RNG draw in
        # training before attention dropout. Retain that draw/order exactly.
        if self.training:
            torch.multinomial(torch.ones(1, dtype=torch.float32), 1)
        return min(int(length), self.context_length)

    def _query_duration(self, hidden, horizon_s, valid=None):
        if horizon_s is None:
            raise ValueError("prediction requires a positive physical horizon")
        duration = torch.as_tensor(horizon_s, device=hidden.device, dtype=torch.float32)
        duration = torch.broadcast_to(duration, hidden.shape[:-1])
        mask = torch.ones_like(duration, dtype=torch.bool) if valid is None else valid.bool()
        if bool((~torch.isfinite(duration[mask]) | (duration[mask] <= 0)).any()):
            raise ValueError("valid prediction durations must be finite and positive")
        return duration.masked_fill(~mask, self.reference_dt)

    def predict_latent_velocity(self, hidden, *, horizon_s, valid=None):
        duration = self._query_duration(hidden, horizon_s, valid)
        query = hidden + self.time_embedding(torch.zeros_like(duration), duration).to(hidden.dtype)
        rate = (self.latent_rate_head(query) if valid is None else
                self.latent_rate_head.forward_masked(query, valid))
        return rate.float() / self.reference_dt

    def predict_latent_displacement(self, hidden, *, horizon_s=None, valid=None):
        duration = self._query_duration(hidden, horizon_s, valid)
        return self.predict_latent_velocity(hidden, horizon_s=duration, valid=valid) * duration[..., None]

    def predict_policy_displacement(self, hidden, *, horizon=None, valid=None, horizon_s=None):
        horizon = self.policy_prediction_steps if horizon is None else horizon
        if horizon != self.policy_prediction_steps:
            raise ValueError(f'unsupported policy transition horizon {horizon}; expected {self.policy_prediction_steps}')
        seconds = self.policy_horizon_seconds * horizon / self.policy_prediction_steps if horizon_s is None else horizon_s
        return self.predict_latent_displacement(hidden, horizon_s=seconds, valid=valid)

    def _prepare_condition_tokens(self, text_tokens, text_mask, B, device, dtype):
        action_shape = None
        if text_tokens is not None and text_tokens.ndim == 4:
            action_shape = text_tokens.shape
            if action_shape[0] != B:
                raise ValueError('action condition batch mismatch')
            text_tokens = text_tokens.flatten(0, 1)
            text_mask = None if text_mask is None else text_mask.flatten(0, 1)
            B = text_tokens.size(0)
        if text_tokens is None:
            text_tokens = torch.zeros(B, 1, self.dim, device=device, dtype=dtype)
        else:
            text_tokens = text_tokens.to(device=device, dtype=dtype)
            if text_tokens.dim() == 2:
                text_tokens = text_tokens.unsqueeze(1)
        if text_tokens.dim() != 3 or text_tokens.size(0) != B or text_tokens.size(-1) != self.dim:
            raise ValueError(f"text_tokens must be shaped (B,L,{self.dim}), got {tuple(text_tokens.shape)}")
        if text_tokens.size(1) <= 0:
            raise ValueError("text_tokens must contain at least one token")

        if text_mask is None:
            text_mask = torch.ones(text_tokens.shape[:2], device=device, dtype=torch.bool)
        else:
            text_mask = text_mask.to(device=device, dtype=torch.bool)
            if text_mask.shape != text_tokens.shape[:2]:
                raise ValueError(f"text_mask must be shaped {tuple(text_tokens.shape[:2])}, got {tuple(text_mask.shape)}")
        if action_shape is None:
            text_tokens = text_tokens + self.condition_type.weight[0].to(dtype=dtype)
            duration = torch.full((B, 1), self.policy_horizon_seconds, device=device, dtype=torch.float32)
            plan = self.time_embedding(torch.zeros_like(duration), duration).to(dtype)
            text_tokens = torch.cat((text_tokens, plan), 1)
            text_mask = torch.cat((text_mask, torch.ones(B, 1, device=device, dtype=torch.bool)), 1)
        empty_rows = ~text_mask.any(dim=1)
        if bool(empty_rows.any()):
            text_tokens = text_tokens.clone()
            text_mask = text_mask.clone()
            text_tokens[empty_rows, 0] = 0
            text_mask[empty_rows, 0] = True
        if action_shape is not None:
            text_tokens = text_tokens.reshape(action_shape)
            text_mask = text_mask.reshape(action_shape[:-1])
        return text_tokens, text_mask

    def _conditions(self, seq, *, future_actions, future_action_mask=None, detach_actions=True, action_time=None):
        B, T, _ = seq.shape
        horizon = future_actions.shape[-2]
        action_dim = self.action_conditioner.action_dim
        if future_actions.shape != (B, T, horizon, action_dim):
            raise ValueError(f'outgoing actions must match [B,T,H,{action_dim}]')
        mask = (torch.ones(B, T, horizon, device=seq.device, dtype=torch.bool)
                if future_action_mask is None else future_action_mask.to(device=seq.device, dtype=torch.bool))
        if mask.shape != (B, T, horizon):
            raise ValueError('outgoing action mask must match [B,T,H]')
        values = (future_actions.detach() if detach_actions else future_actions).to(device=seq.device, dtype=torch.float32)
        tokens = self.action_conditioner(values.masked_fill(~mask[..., None], 0))
        if action_time is None or action_time.shape != mask.shape:
            raise ValueError("World requires action interval endpoints [B,T,H] in seconds")
        ends = action_time.to(device=seq.device, dtype=torch.float32)
        starts = torch.cat((torch.zeros_like(ends[..., :1]), ends[..., :-1]), -1)
        durations = ends - starts
        if bool((~torch.isfinite(durations[mask]) | (durations[mask] <= 0)).any()):
            raise ValueError("valid control durations must be positive")
        interval = self.time_embedding(starts.masked_fill(~mask, 0), durations.masked_fill(~mask, self.reference_dt))
        tokens = tokens + interval.repeat_interleave(self.action_conditioner.num_action_entities, dim=-2)
        mask = mask.repeat_interleave(self.action_conditioner.num_action_entities, dim=-1)
        plan_valid = mask.any(-1, keepdim=True)
        plan_duration = ends[..., -1:].masked_fill(~plan_valid, self.reference_dt)
        plan = self.time_embedding(torch.zeros_like(plan_duration), plan_duration)
        tokens = torch.cat((tokens, plan), -2)
        mask = torch.cat((mask, plan_valid), -1)
        role = self.condition_type.weight[1].to(seq.dtype)
        tokens = tokens + role
        # One role-only null token for an unlabeled outgoing chunk.
        empty = ~mask.any(-1)
        tokens = tokens.masked_fill(empty[..., None, None], 0) + empty[..., None, None] * role
        mask = mask.clone(); mask[..., 0] |= empty
        return tokens, mask

    def _state_durations(self, seq_emb, transition_dt):
        durations = torch.as_tensor(
            self.reference_dt if transition_dt is None else transition_dt,
            device=seq_emb.device, dtype=torch.float32,
        )
        try:
            durations = torch.broadcast_to(durations, seq_emb.shape[:2])
        except RuntimeError as exc:
            raise ValueError("transition_dt must broadcast to [B,T]") from exc
        if not bool(torch.isfinite(durations).all()) or bool((durations <= 0).any()):
            raise ValueError("transition_dt must contain finite positive durations")
        return durations

    def _state_positions(self, seq_emb, state_time, transition_dt=None):
        if state_time is None:
            if transition_dt is None:
                return torch.arange(
                    seq_emb.size(1), device=seq_emb.device, dtype=torch.float32,
                ).unsqueeze(0)
            durations = self._state_durations(seq_emb, transition_dt)
            state_time = torch.cat([
                durations.new_zeros(seq_emb.size(0), 1),
                durations[:, :-1].cumsum(dim=1),
            ], dim=1)
        positions = torch.as_tensor(
            state_time,
            device=seq_emb.device,
            dtype=torch.float32,
        )
        if positions.dim() == 1:
            positions = positions.unsqueeze(0)
        expected = seq_emb.shape[:2]
        if positions.dim() != 2 or positions.size(1) != expected[1] or positions.size(0) not in {1, expected[0]}:
            raise ValueError(
                "state_time must have shape [T], [1,T], or [B,T]; "
                f"got {tuple(positions.shape)} for B={expected[0]}, T={expected[1]}"
            )
        return positions / self.reference_dt

    def _state_metadata(self, seq_emb, state_valid=None, episode_ids=None):
        values = []
        for name, value, dtype, default in (
            ("state_valid", state_valid, torch.bool, True),
            ("episode_ids", episode_ids, torch.long, 0),
        ):
            if value is None:
                value = torch.full(seq_emb.shape[:2], default, device=seq_emb.device, dtype=dtype)
            else:
                value = torch.as_tensor(value, device=seq_emb.device, dtype=dtype)
                try:
                    value = torch.broadcast_to(value, seq_emb.shape[:2])
                except RuntimeError as exc:
                    raise ValueError(f"{name} must broadcast to [B,T]") from exc
            values.append(value)
        return values

    def _state_segments(self, state_valid, episode_ids):
        """Number contiguous valid runs, splitting on gaps and episode changes."""
        starts = state_valid.clone()
        starts[:, 1:] &= (
            ~state_valid[:, :-1] | (episode_ids[:, 1:] != episode_ids[:, :-1])
        )
        return starts.long().cumsum(dim=1)

    def _state_attention_mask(self, state_valid, episode_ids, dtype,
                              context_window, query_length=None, segment_ids=None):
        if segment_ids is None:
            segment_ids = self._state_segments(state_valid, episode_ids)
        length = state_valid.size(1)
        query_length = length if query_length is None else query_length
        key = torch.arange(length, device=state_valid.device)
        query = key[-query_length:]
        allowed = key[None, :] <= query[:, None]
        if context_window is not None:
            allowed = allowed & (key[None, :] > query[:, None] - context_window)
        allowed = allowed[None, :, :] & state_valid[:, None, :]
        allowed = allowed & state_valid[:, -query_length:, None]
        allowed = allowed & (segment_ids[:, -query_length:, None] == segment_ids[:, None, :])
        return torch.zeros_like(allowed, dtype=dtype).masked_fill(~allowed, float("-inf"))[:, None]

    def _run_states(self, seq_emb, text_tokens, text_mask, positions=None,
                    state_valid=None, episode_ids=None, context_window=None):
        if context_window is None:
            context_window = self._context_window(seq_emb.size(1))
        state_valid, episode_ids = self._state_metadata(seq_emb, state_valid, episode_ids)
        # Masking attention cannot remove NaNs already projected into K/V.
        x = seq_emb.masked_fill(~state_valid.unsqueeze(-1), 0)
        mask = self._state_attention_mask(
            state_valid, episode_ids, seq_emb.dtype, context_window,
        )
        for layer in self.layers:
            x = layer(
                x, text_tokens,
                attn_mask=mask, text_mask=text_mask,
                positions=positions,
            )
        return self.final_norm(x)

    def _encode_history(self, seq_emb_input, text_tokens=None, text_mask=None,
                state_time=None, transition_dt=None,
                state_valid=None, episode_ids=None, context_window=None):
        B, T, D = seq_emb_input.shape
        if D != self.dim:
            raise ValueError(f"expected dim={self.dim}, got {D}")
        state_valid, episode_ids = self._state_metadata(seq_emb_input, state_valid, episode_ids)
        seq_emb_input = seq_emb_input.masked_fill(~state_valid.unsqueeze(-1), 0)
        device, dtype = seq_emb_input.device, seq_emb_input.dtype
        text_tokens, text_mask = self._prepare_condition_tokens(
            text_tokens, text_mask, B, device, dtype,
        )
        if text_tokens.ndim == 4 and text_tokens.size(1) != T:
            raise ValueError('one action chunk is required per state interval')
        positions = self._state_positions(seq_emb_input, state_time, transition_dt)
        state_h = self._run_states(
            seq_emb_input,
            text_tokens,
            text_mask,
            positions=positions,
            state_valid=state_valid,
            episode_ids=episode_ids,
            context_window=context_window,
        )
        return state_h

    def forward(self, seq_emb_input, text_tokens=None, text_mask=None,
                state_time=None, transition_dt=None, state_valid=None, episode_ids=None):
        state_h = self._encode_history(seq_emb_input, text_tokens, text_mask,
            state_time, transition_dt, state_valid, episode_ids)
        return {"state_h": state_h}

    def predict_world_displacement(self, seq, *, actions, action_mask, action_valid, action_time=None, **metadata):
        """One causal pass per independent block; supervise every valid position."""
        hidden = self.encode_world_history(seq, actions=actions, action_mask=action_mask, action_time=action_time, **metadata)
        return self.predict_latent_displacement(hidden, horizon_s=None if action_time is None else action_time[..., -1], valid=action_valid)

    def encode_world_history(self, seq, *, actions, action_mask, action_time=None, **metadata):
        tokens, mask = self._conditions(seq, future_actions=actions, future_action_mask=action_mask, action_time=action_time)
        return self._encode_history(seq, tokens, mask, context_window=seq.size(1), **metadata)

    def _cross_attention_out(self, layer, h, tk, tv, text_mask, dropout_p=0.0):
        if text_mask is not None and text_mask.ndim == 3:
            B, T, D = h.shape
            out = self._cross_attention_out(layer, h.reshape(B*T, 1, D), tk, tv,
                                            text_mask.flatten(0, 1), dropout_p=dropout_p)
            return out.reshape(B, T, D)
        ca = layer.cross_attn
        q = ca.project_query(h)
        if bool(getattr(self, "_capture_text_attention", False)):
            scale = q.size(-1) ** -0.5
            scores = torch.matmul(q.float(), tk.float().transpose(-2, -1)) * scale
            attn_mask = ca.attention_mask(text_mask, scores.dtype)
            if attn_mask is not None:
                scores = scores + attn_mask
            attn = scores.softmax(dim=-1)
            captured = getattr(self, "_captured_text_attention", None)
            if captured is None:
                captured = []
                self._captured_text_attention = captured
            captured.append(attn.detach().cpu())
        return ca.attend_projected(
            q,
            tk,
            tv,
            text_mask=text_mask,
            dropout_p=dropout_p,
        )

    def _grow_cache(self, cache, min_capacity):
        old_capacity = int(cache["capacity"])
        if min_capacity <= old_capacity:
            return cache
        new_capacity = max(int(min_capacity), old_capacity * 2, 1)
        valid = int(cache.get("tokens", 0))
        for li, (k_old, v_old) in enumerate(cache["self_kv"]):
            k_new = k_old.new_empty(*k_old.shape[:2], new_capacity, k_old.shape[-1])
            v_new = v_old.new_empty(*v_old.shape[:2], new_capacity, v_old.shape[-1])
            if valid > 0:
                k_new[:, :, :valid].copy_(k_old[:, :, :valid])
                v_new[:, :, :valid].copy_(v_old[:, :, :valid])
            cache["self_kv"][li] = [k_new, v_new]
        cache["capacity"] = new_capacity
        return cache

    @torch.no_grad()
    def prefill_cache(self, seq_emb, text_tokens=None, text_mask=None,
                      max_cache_tokens=None,
                      sliding_window=False, state_time=None,
                      transition_dt=None,
                      state_valid=None, episode_ids=None, context_window=None):
        B, T, D = seq_emb.shape
        if T <= 0:
            raise ValueError("prefill_cache requires at least one state token")
        if D != self.dim:
            raise ValueError(f"expected dim={self.dim}, got {D}")
        device, dtype = seq_emb.device, seq_emb.dtype
        text_tokens, text_mask = self._prepare_condition_tokens(text_tokens, text_mask, B, device, dtype)
        positions = self._state_positions(seq_emb, state_time, transition_dt)
        context_window = self.context_length if context_window is None else context_window
        if (isinstance(context_window, bool) or not isinstance(context_window, int)
                or context_window < 1):
            raise ValueError("context_window must be a positive integer")
        state_valid, episode_ids = self._state_metadata(seq_emb, state_valid, episode_ids)
        seq_emb = seq_emb.masked_fill(~state_valid.unsqueeze(-1), 0)
        x = seq_emb
        segment_ids = self._state_segments(state_valid, episode_ids)
        mask = self._state_attention_mask(
            state_valid, episode_ids, dtype, context_window, segment_ids=segment_ids,
        )
        capacity = int(max_cache_tokens) if max_cache_tokens is not None else T
        capacity = max(capacity, T, (context_window or 1))

        self_kv, text_kv = [], []
        for layer in self.layers:
            sa = layer.self_attn
            h = layer.norm_self(x)
            q, k, v = sa.project_qkv(
                h,
                positions=positions,
                pos_offset=0,
            )
            x = x + sa.attend_projected(
                q,
                k,
                v,
                attn_mask=mask,
                dropout_p=0.0,
            )

            k_cache = k.new_empty(B, k.size(1), capacity, k.size(-1))
            v_cache = v.new_empty(B, v.size(1), capacity, v.size(-1))
            k_cache[:, :, :T].copy_(k)
            v_cache[:, :, :T].copy_(v)
            self_kv.append([k_cache, v_cache])

            tk, tv = layer.cross_attn.project_key_value(text_tokens)
            text_kv.append((tk, tv))
            h = layer.norm_cross(x)
            x = x + self._cross_attention_out(layer, h, tk, tv, text_mask)

            x = x + layer.ffn(layer.norm_ff(x))

        state_h = self.final_norm(x)
        out = {"state_h": state_h}
        cache = {
            "text_kv": text_kv,
            "text_mask": text_mask,
            "self_kv": self_kv,
            "tokens": T,
            "pos": T,
            "capacity": capacity,
            "sliding_window": bool(sliding_window),
            "context_window": context_window,
            "state_valid": state_valid.detach().clone(),
            "episode_ids": episode_ids.detach().clone(),
            "segment_ids": segment_ids.detach().clone(),
            "next_position": (
                positions[:, -1:]
                + self._state_durations(seq_emb, transition_dt)[:, -1:] / self.reference_dt
            ).detach().clone(),
            "plan_horizon_s": self.policy_horizon_seconds,
            "uses_physical_time": positions is not None,
            "last_position": (
                positions[:, -1].detach().clone()
                if positions is not None
                else None
            ),
        }
        return out, cache

    @torch.no_grad()
    def cached_step(self, token_emb, cache,
                    state_time=None, transition_dt=None,
                    state_valid=None, episode_ids=None):
        """Append a causal block of new observations while retaining old K/V.

        A sliding cache stores only its latest capacity states. New queries
        attend to their own causal window before eviction, so appending a
        block is equivalent to appending its observations one at a time.
        """
        if cache.get("plan_horizon_s") != self.policy_horizon_seconds:
            raise ValueError("cached Text plan horizon changed; prefill again")
        B, T, D = token_emb.shape
        if T < 1:
            raise ValueError("cached_step requires at least one new observation")
        if D != self.dim:
            raise ValueError(f"expected dim={self.dim}, got {D}")
        text_mask = cache['text_mask']
        valid_tokens = int(cache.get("tokens", 0))
        capacity = int(cache.get("capacity", max(valid_tokens + 1, 1)))
        absolute_pos = int(cache.get("pos", valid_tokens))
        sliding = bool(cache.get("sliding_window", False))
        durations = self._state_durations(token_emb, transition_dt)
        if state_time is not None:
            physical_positions = self._state_positions(token_emb, state_time)
        else:
            offsets = torch.cat((durations.new_zeros(B, 1),
                                 durations[:, :-1].cumsum(1)), dim=1)
            physical_positions = (cache['next_position'].to(device=token_emb.device)
                                  + offsets / self.reference_dt)

        if valid_tokens + T > capacity and not sliding:
            self._grow_cache(cache, valid_tokens + T)
            capacity = int(cache["capacity"])

        if episode_ids is None and cache.get("episode_ids") is not None:
            episode_ids = cache["episode_ids"][:, -1:].expand(-1, T)
        state_valid, episode_ids = self._state_metadata(token_emb, state_valid, episode_ids)
        token_emb = token_emb.masked_fill(~state_valid.unsqueeze(-1), 0)
        x = token_emb
        # Count every segment boundary inside the new block, including gaps.
        previous_valid = torch.cat((cache["state_valid"][:, -1:],
                                    state_valid[:, :-1]), dim=1)
        previous_episode = torch.cat((cache["episode_ids"][:, -1:],
                                      episode_ids[:, :-1]), dim=1)
        starts_segment = state_valid & (
            ~previous_valid | (episode_ids != previous_episode)
        )
        segment_ids = cache["segment_ids"][:, -1:] + starts_segment.long().cumsum(1)
        metadata = {name: torch.cat((cache[name], current), dim=1) for name, current in (
            ("state_valid", state_valid), ("episode_ids", episode_ids),
            ("segment_ids", segment_ids),
        )}
        context_window = cache.get("context_window", self.context_length)
        # Keep every key that the FIRST new query may read. Each later query
        # has its own causal/window mask; eviction happens after computation.
        attend_start = max(0, valid_tokens - context_window + 1) if context_window else 0
        mask = self._state_attention_mask(
            metadata["state_valid"][:, attend_start:],
            metadata["episode_ids"][:, attend_start:],
            token_emb.dtype, context_window, query_length=T,
            segment_ids=metadata["segment_ids"][:, attend_start:],
        )
        stored_tokens = min(capacity, valid_tokens + T) if sliding else valid_tokens + T

        for li, layer in enumerate(self.layers):
            sa = layer.self_attn
            h = layer.norm_self(x)
            q, k, v = sa.project_qkv(
                h,
                positions=physical_positions,
                pos_offset=absolute_pos,
            )

            k_cache, v_cache = cache["self_kv"][li]
            k = torch.cat((k_cache[:, :, :valid_tokens], k), dim=2)
            v = torch.cat((v_cache[:, :, :valid_tokens], v), dim=2)

            x = x + sa.attend_projected(
                q,
                k[:, :, attend_start:],
                v[:, :, attend_start:],
                attn_mask=mask,
                dropout_p=0.0,
            )
            k_cache[:, :, :stored_tokens].copy_(k[:, :, -stored_tokens:])
            v_cache[:, :, :stored_tokens].copy_(v[:, :, -stored_tokens:])

            tk, tv = cache['text_kv'][li]
            h = layer.norm_cross(x)
            x = x + self._cross_attention_out(layer, h, tk, tv, text_mask)

            x = x + layer.ffn(layer.norm_ff(x))

        for name, values in metadata.items():
            cache[name] = values[:, -stored_tokens:]
        cache["tokens"] = stored_tokens
        cache["pos"] = absolute_pos + T
        cache["uses_physical_time"] = True
        cache["last_position"] = physical_positions[:, -1].detach().clone()
        state_h = self.final_norm(x)
        out = {"state_h": state_h}
        # transition_dt describes each token's outgoing edge.
        cache["next_position"] = (physical_positions[:, -1:]
                                  + durations[:, -1:] / self.reference_dt).detach().clone()
        return out, cache
