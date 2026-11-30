"""Shared live primitives with checkpoint-stable parameter names and equations."""
import torch
import torch.distributed as dist
from torch import nn
import torch.nn.functional as F


def _apply_rope(
    x: torch.Tensor,
    pos_offset: int = 0,
    positions: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply RoPE to ``[B,H,T,Dh]`` using index or physical-time positions."""
    batch_size, _, time_steps, head_dim = x.shape
    rot_dim = head_dim - (head_dim % 2)
    if rot_dim <= 0:
        return x
    x_rot = x[..., :rot_dim]
    x_pass = x[..., rot_dim:]
    frequencies = torch.arange(0, rot_dim, 2, device=x.device, dtype=torch.float32)
    frequencies = 1.0 / (10000.0 ** (frequencies / max(rot_dim, 1)))
    if positions is None:
        positions = torch.arange(
            pos_offset,
            pos_offset + time_steps,
            device=x.device,
            dtype=torch.float32,
        )
    else:
        positions = torch.as_tensor(positions, device=x.device, dtype=torch.float32)
    if positions.dim() == 1:
        if positions.shape != (time_steps,):
            raise ValueError(
                f"RoPE positions must have shape ({time_steps},), got {tuple(positions.shape)}"
            )
        positions = positions.unsqueeze(0)
    elif positions.dim() == 2:
        if positions.size(1) != time_steps or positions.size(0) not in {1, batch_size}:
            raise ValueError(
                "RoPE positions must have shape [T], [1,T], or [B,T]; "
                f"got {tuple(positions.shape)} for B={batch_size}, T={time_steps}"
            )
    else:
        raise ValueError(f"RoPE positions must be rank 1 or 2, got rank {positions.dim()}")
    angles = positions[..., None] * frequencies.view(1, 1, -1)
    cosine = angles.cos().to(dtype=x.dtype).unsqueeze(1)
    sine = angles.sin().to(dtype=x.dtype).unsqueeze(1)
    even = x_rot[..., 0::2]
    odd = x_rot[..., 1::2]
    rotated = torch.empty_like(x_rot)
    rotated[..., 0::2] = even * cosine - odd * sine
    rotated[..., 1::2] = even * sine + odd * cosine
    return torch.cat([rotated, x_pass], dim=-1) if x_pass.numel() else rotated


def _split_heads(tensor, heads):
    batch, tokens, channels = tensor.shape
    return tensor.view(
        batch, tokens, heads, channels // heads,
    ).transpose(1, 2)


def _merge_heads(tensor):
    batch, heads, tokens, head_dim = tensor.shape
    return tensor.transpose(1, 2).contiguous().view(
        batch, tokens, heads * head_dim,
    )


def _rms_normalize(tensor, enabled, eps):
    if not enabled:
        return tensor
    inv_rms = tensor.float().square().mean(dim=-1, keepdim=True)
    inv_rms = inv_rms.add(eps).rsqrt().to(dtype=tensor.dtype)
    return tensor * inv_rms


class _FeedForward(nn.Sequential):
    """Standard transformer FFN while preserving numeric state-dict keys."""

    def __init__(self, dim, hidden_dim, output_dim=None, dropout=0.0):
        super().__init__(
            nn.Linear(dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, output_dim or dim),
            nn.Dropout(dropout),
        )


class _LastDimLayerNormMLP(nn.Sequential):
    """Per-token delta projection; future samples never supply statistics."""

    def __init__(self, input_dim, hidden_dim, output_dim, *, input_norm=False, output_init_std=None):
        layers = [nn.LayerNorm(input_dim)] if input_norm else []
        layers.extend([
            nn.Linear(input_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        ])
        super().__init__(*layers)
        if output_init_std is not None:
            nn.init.normal_(self[-1].weight, std=float(output_init_std))
            nn.init.zeros_(self[-1].bias)

    def forward_masked(self, tensor, valid):
        """Project valid anchors and retain a zero-gradient graph on empty ranks."""
        valid = torch.as_tensor(valid, device=tensor.device, dtype=torch.bool)
        if valid.shape != tensor.shape[:-1]:
            raise ValueError("valid mask must match delta-head leading dimensions")
        values = self(tensor[valid])
        output = values.new_zeros((*tensor.shape[:-1], values.size(-1))) + values.sum() * 0
        return output.masked_scatter(valid[..., None], values.reshape(-1))


class PrefixCausalAttention(nn.Module):
    """Multi-head causal attention with RoPE and optional additive mask."""

    def __init__(
        self,
        dim,
        heads=8,
        dim_head=64,
        dropout=0.0,
        qk_rms_norm=False,
        qk_rms_norm_eps=1e-6,
    ):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.dropout = dropout
        self.qk_rms_norm = bool(qk_rms_norm)
        self.qk_rms_norm_eps = float(qk_rms_norm_eps)
        self.norm = nn.LayerNorm(dim)
        self.to_qkv = nn.Linear(dim, inner_dim * 3, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))

    def normalize_qk(self, tensor):
        return _rms_normalize(
            tensor, self.qk_rms_norm, self.qk_rms_norm_eps,
        )

    def project_qkv(self, x, positions=None, pos_offset=0):
        q, k, v = (
            _split_heads(tensor, self.heads)
            for tensor in self.to_qkv(self.norm(x)).chunk(3, dim=-1)
        )
        q = self.normalize_qk(_apply_rope(
            q, pos_offset=pos_offset, positions=positions,
        ))
        k = self.normalize_qk(_apply_rope(
            k, pos_offset=pos_offset, positions=positions,
        ))
        return q, k, v

    def attend_projected(self, q, k, v, attn_mask=None, dropout_p=None):
        sdpa_mask = attn_mask
        if sdpa_mask is not None:
            while sdpa_mask.dim() < q.dim():
                sdpa_mask = sdpa_mask.unsqueeze(0)
            sdpa_mask = sdpa_mask.to(device=q.device, dtype=q.dtype)
        drop = (
            self.dropout if self.training else 0.0
        ) if dropout_p is None else float(dropout_p)
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=sdpa_mask,
            dropout_p=drop,
        )
        return self.to_out(_merge_heads(out))

    def forward(self, x, attn_mask=None, positions=None):
        """x: (B,T,D), attn_mask: float mask broadcastable to attention scores."""
        return self.attend_projected(
            *self.project_qkv(x, positions=positions),
            attn_mask=attn_mask,
        )


class ConditionCrossAttention(nn.Module):
    """Cross-attention from scene states to the active branch conditions."""

    def __init__(
        self,
        dim,
        heads=8,
        dim_head=64,
        dropout=0.0,
        qk_rms_norm=False,
        qk_rms_norm_eps=1e-6,
    ):
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = heads
        self.dropout = dropout
        self.qk_rms_norm = bool(qk_rms_norm)
        self.qk_rms_norm_eps = float(qk_rms_norm_eps)
        self.norm_q = nn.LayerNorm(dim)
        self.norm_kv = nn.LayerNorm(dim)
        self.to_q = nn.Linear(dim, inner_dim, bias=False)
        self.to_kv = nn.Linear(dim, inner_dim * 2, bias=False)
        self.to_out = nn.Sequential(nn.Linear(inner_dim, dim), nn.Dropout(dropout))

    def normalize_qk(self, tensor):
        return _rms_normalize(
            tensor, self.qk_rms_norm, self.qk_rms_norm_eps,
        )

    def attention_mask(self, text_mask, dtype):
        if text_mask is None:
            return None
        keep = text_mask[:, None, None, :].to(dtype=torch.bool)
        return torch.where(
            keep,
            torch.zeros((), device=text_mask.device, dtype=dtype),
            torch.full((), float("-inf"), device=text_mask.device, dtype=dtype),
        )

    def project_query(self, x):
        return self.normalize_qk(
            _split_heads(self.to_q(self.norm_q(x)), self.heads),
        )

    def project_key_value(self, text_tokens):
        k, v = (
            _split_heads(tensor, self.heads)
            for tensor in self.to_kv(self.norm_kv(text_tokens)).chunk(2, dim=-1)
        )
        return self.normalize_qk(k), v

    def attend_projected(
        self,
        q,
        k,
        v,
        text_mask=None,
        dropout_p=None,
    ):
        drop = (
            self.dropout if self.training else 0.0
        ) if dropout_p is None else float(dropout_p)
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=self.attention_mask(text_mask, q.dtype),
            dropout_p=drop,
        )
        return self.to_out(_merge_heads(out))

    def forward(self, x, text_tokens, text_mask=None):
        """x: (B,T,D), text_tokens: (B,L,D), text_mask: (B,L) True = valid."""
        return self.attend_projected(
            self.project_query(x),
            *self.project_key_value(text_tokens),
            text_mask=text_mask,
        )


class FullSelfAttention(nn.Module):
    """Self-attention with optional QK RMS normalization."""

    def __init__(
        self,
        dim,
        heads=8,
        dropout=0.0,
        qk_rms_norm=True,
        qk_rms_norm_eps=1e-6,
    ):
        super().__init__()
        if int(dim) % int(heads) != 0:
            raise ValueError(f"dim={dim} must be divisible by heads={heads}")
        self.heads = int(heads)
        self.dropout = float(dropout)
        self.qk_rms_norm = bool(qk_rms_norm)
        self.qk_rms_norm_eps = float(qk_rms_norm_eps)
        self.to_qkv = nn.Linear(int(dim), 3 * int(dim))
        self.to_out = nn.Sequential(
            nn.Linear(int(dim), int(dim)),
            nn.Dropout(float(dropout)),
        )

    def forward(self, x, token_valid=None, attn_mask=None):
        q, k, v = (
            _split_heads(tensor, self.heads)
            for tensor in self.to_qkv(x).chunk(3, dim=-1)
        )
        q = _rms_normalize(q, self.qk_rms_norm, self.qk_rms_norm_eps)
        k = _rms_normalize(k, self.qk_rms_norm, self.qk_rms_norm_eps)
        resolved_mask = None
        if attn_mask is not None:
            attn_mask = torch.as_tensor(attn_mask, device=x.device)
            if tuple(attn_mask.shape) != (x.size(1), x.size(1)):
                raise ValueError(
                    "attn_mask must have shape "
                    f"({x.size(1)}, {x.size(1)}), got {tuple(attn_mask.shape)}"
                )
            resolved_mask = attn_mask.to(dtype=torch.bool)[None, None]
        if token_valid is not None:
            expected = x.shape[:2]
            if tuple(token_valid.shape) != tuple(expected):
                raise ValueError(
                    f"token_valid must have shape {tuple(expected)}, "
                    f"got {tuple(token_valid.shape)}"
                )
            token_valid = token_valid.to(device=x.device, dtype=torch.bool)
            safe_valid = torch.where(
                token_valid.any(dim=-1, keepdim=True),
                token_valid,
                torch.ones_like(token_valid),
            )
            key_valid = safe_valid[:, None, None, :]
            if resolved_mask is None:
                resolved_mask = key_valid
            else:
                resolved_mask = resolved_mask & key_valid
                row_has_key = resolved_mask.any(dim=-1, keepdim=True)
                identity = torch.eye(
                    x.size(1), device=x.device, dtype=torch.bool,
                )[None, None]
                resolved_mask = torch.where(
                    row_has_key, resolved_mask, identity,
                )
        out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=resolved_mask,
            dropout_p=self.dropout if self.training else 0.0,
        )
        return self.to_out(_merge_heads(out))


class _ValidSyncBatchNorm(nn.SyncBatchNorm):
    """FP32 synchronized statistics; empty/singleton global pools keep buffers."""

    def forward(self, x):
        dtype = x.dtype
        x = x.float()
        if self.training:
            count = torch.tensor(x.size(0), device=x.device, dtype=torch.long)
            if dist.is_available() and dist.is_initialized():
                dist.all_reduce(count, group=self.process_group)
            if count.item() < 2:
                return F.batch_norm(x, self.running_mean, self.running_var,
                    self.weight, self.bias, training=False, eps=self.eps).to(dtype)
        return super().forward(x).to(dtype)


class MLPAggregator(nn.Module):
    """Fuse camera CLS/register tokens with separate RGB and signed-difference MLPs."""

    expects_token_set = True

    def __init__(self, input_dim, output_dim, hidden_dim=None, max_num_views=2,
                 tokens_per_view=5, image_types=("raw", "diff")):
        super().__init__()
        self.input_dim = int(input_dim)
        self.output_dim = int(output_dim)
        self.hidden_dim = 4 * self.output_dim if hidden_dim is None else int(hidden_dim)
        self.max_num_views = int(max_num_views)
        self.tokens_per_view = int(tokens_per_view)
        if min(self.input_dim, self.output_dim, self.hidden_dim) <= 0:
            raise ValueError("input_dim, output_dim and hidden_dim must be positive")
        if self.max_num_views <= 0 or self.max_num_views != max_num_views:
            raise ValueError('max_num_views must be a positive integer role count')
        if self.tokens_per_view not in (1, 5):
            raise ValueError('MLPAggregator requires CLS or CLS + 4 registers per camera')
        width = self.max_num_views * self.tokens_per_view * self.input_dim
        def make_aggregator():
            return nn.Sequential(nn.Linear(width, self.hidden_dim),
                _ValidSyncBatchNorm(self.hidden_dim), nn.GELU(),
                nn.Linear(self.hidden_dim, self.output_dim))
        self.image_types = tuple(image_types)
        if not self.image_types or set(self.image_types) - {"raw", "diff"}:
            raise ValueError("aggregator image types must be raw and/or diff")
        for kind in self.image_types:
            name = "rgb_aggregator" if kind == "raw" else "difference_aggregator"
            setattr(self, name, make_aggregator())

    def _resolve_view_roles(self, view_ids, batch_size, num_views, device):
        if not 1 <= num_views <= self.max_num_views:
            raise ValueError(f'received {num_views} views; expected 1..{self.max_num_views}')
        if view_ids is None:
            roles = torch.arange(num_views, device=device).unsqueeze(0)
        else:
            roles = torch.as_tensor(view_ids, device=device, dtype=torch.long)
            if roles.dim() == 1:
                roles = roles.unsqueeze(0)
            elif roles.dim() != 2:
                raise ValueError("view_ids must have shape [V], [1,V], or [N,V]")
        if roles.size(1) != num_views or roles.size(0) not in {1, batch_size}:
            raise ValueError(
                f"view_ids must have shape [V], [1,V], or [N,V]; got {tuple(roles.shape)} "
                f"for N={batch_size}, V={num_views}"
            )
        if bool(((roles < 0) | (roles >= self.max_num_views)).any()):
            raise ValueError(f'view roles must be in [0, {self.max_num_views})')
        if bool((F.one_hot(roles, num_classes=self.max_num_views).sum(dim=1) > 1).any()):
            raise ValueError("view roles must be unique within each observation")
        return roles.expand(batch_size, -1)

    def forward(self, view_tokens, token_mask=None, view_ids=None, image_type='raw'):
        if image_type not in self.image_types:
            raise ValueError("image_type must be 'raw' or 'diff'")
        if view_tokens.dim() != 3 or view_tokens.size(-1) != self.input_dim:
            raise ValueError(f"view_tokens must have shape [N,V*{self.tokens_per_view},{self.input_dim}]")
        batch_size, token_count, _ = view_tokens.shape
        if token_count % self.tokens_per_view != 0:
            raise ValueError(f"token count {token_count} must be divisible by {self.tokens_per_view}")
        num_views = token_count // self.tokens_per_view
        roles = self._resolve_view_roles(view_ids, batch_size, num_views, view_tokens.device)
        if token_mask is None:
            tokens = view_tokens + 0
        else:
            valid = torch.as_tensor(token_mask, device=view_tokens.device, dtype=torch.bool)
            if tuple(valid.shape) != (batch_size, token_count):
                raise ValueError(f"token_mask must have shape {(batch_size, token_count)}")
            tokens = torch.where(valid[..., None], view_tokens + 0, 0)
        tokens = tokens.reshape(batch_size, num_views, self.tokens_per_view, self.input_dim)
        role_assignment = F.one_hot(roles, num_classes=self.max_num_views).to(tokens.dtype)
        role_tokens = torch.einsum('bvr,bvpd->brpd', role_assignment, tokens)
        aggregator_input = role_tokens.reshape(batch_size, self.max_num_views * self.tokens_per_view * self.input_dim)
        # Always call SyncBN, including empty local ranks, so collectives align.
        aggregator = self.rgb_aggregator if image_type == 'raw' else self.difference_aggregator
        if token_mask is None:
            return aggregator(aggregator_input)
        real = valid.any(dim=1)
        values = aggregator(aggregator_input[real])
        output = values.new_zeros(batch_size, self.output_dim) + values.sum() * 0
        return output.index_copy(0, real.nonzero().flatten(), values)


class ActionChunkConditioner(nn.Module):
    """Encode outgoing controls as time-first [H, entity] action tokens.

    Missing controls may also be padded by the caller and masked by the
    predictor. No implicit padding changes the current attention reduction.
    """

    def __init__(self, dim, action_dim=7, action_chunk_size=8, physical_time=True, action_entity_dim=7):
        super().__init__()
        if physical_time is not True:
            raise ValueError('ActionChunkConditioner requires physical_time=True')
        action_dim = int(action_dim)
        action_chunk_size = int(action_chunk_size)
        if action_dim <= 0 or action_dim % action_entity_dim or action_chunk_size <= 0:
            raise ValueError('action_dim must be a positive multiple of 7 and action_chunk_size positive')
        self.action_dim = action_dim
        self.max_horizon = action_chunk_size
        self.action_entity_dim = int(action_entity_dim)
        self.num_action_entities = action_dim // self.action_entity_dim
        self.proj = nn.Linear(self.action_entity_dim, dim)
        self.position = None
        self.entity_position = (nn.Parameter(torch.randn(self.num_action_entities, dim) * .02)
                                if self.num_action_entities > 1 else None)

    def forward(self, actions):
        horizon = actions.shape[-2]
        if actions.shape[-1] != self.action_dim or not 1 <= horizon <= self.max_horizon:
            raise ValueError(f'action condition must end in [H,{self.action_dim}], '
                             f'1 <= H <= {self.max_horizon}')
        # Mix fine control coordinates before AMP can round them independently.
        with torch.autocast(device_type=actions.device.type, enabled=False):
            actions = actions.float()
            if self.num_action_entities == 1:
                return self.proj(actions) + 0
            entities = actions.reshape(*actions.shape[:-1], self.num_action_entities, self.action_entity_dim)
            tokens = (self.proj(entities) + 0
                      + self.entity_position)
            return tokens.flatten(-3, -2)


class StateCausalBlock(nn.Module):
    """Causal scene-state block with self-attention, condition cross-attention, and an FFN."""

    def __init__(self, dim, heads, dim_head, mlp_dim, dropout=0.0,
                 qk_rms_norm_self=False, qk_rms_norm_cross=False,
                 qk_rms_norm_eps=1e-6, condition_dropout=None):
        super().__init__()
        self.self_attn = PrefixCausalAttention(
            dim, heads, dim_head, dropout,
            qk_rms_norm=qk_rms_norm_self,
            qk_rms_norm_eps=qk_rms_norm_eps,
        )
        self.self_attn.norm = nn.Identity()
        # Missing values preserve the dropout used by saved configurations.
        condition_dropout = dropout if condition_dropout is None else condition_dropout
        self.cross_attn = ConditionCrossAttention(
            dim, heads, dim_head, condition_dropout,
            qk_rms_norm=qk_rms_norm_cross,
            qk_rms_norm_eps=qk_rms_norm_eps,
        )
        self.cross_attn.norm_q = nn.Identity()
        self.norm_self = nn.LayerNorm(dim)
        self.norm_cross = nn.LayerNorm(dim)
        self.norm_ff = nn.LayerNorm(dim)
        self.ffn = _FeedForward(dim, mlp_dim, dropout=dropout)

    def forward(self, x, text_tokens, attn_mask=None, text_mask=None, positions=None):
        h = self.norm_self(x)
        sa_res = self.self_attn(h, attn_mask=attn_mask, positions=positions)
        x = x + sa_res
        if getattr(self, "capture_condition_diagnostics", False):
            with torch.no_grad():
                self._last_sa_res_norm = sa_res.float().norm(dim=-1).mean().detach()
        h = self.norm_cross(x)
        if text_tokens.ndim == 4:
            b, t, d = h.shape
            ca_res = self.cross_attn(h.reshape(b*t, 1, d),
                text_tokens.reshape(b*t, -1, d),
                text_mask=text_mask.reshape(b*t, -1)).reshape(b, t, d)
        else:
            ca_res = self.cross_attn(h, text_tokens, text_mask=text_mask)
        x = x + ca_res
        if getattr(self, "capture_condition_diagnostics", False):
            with torch.no_grad():
                self._last_ca_res_norm = ca_res.float().norm(dim=-1).mean().detach()
        return x + self.ffn(self.norm_ff(x))


class DiTActionBlock(nn.Module):
    """AdaLN-conditioned DiT block for joint action tokens."""

    def __init__(
        self,
        dim,
        heads=4,
        mlp_ratio=2.0,
        dropout=0.0,
        gate_bias=0.0,
        qk_rms_norm=True,
        qk_rms_norm_eps=1e-6,
    ):
        super().__init__()
        self.norm_attn = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        self.attn = FullSelfAttention(
            dim,
            heads=heads,
            dropout=dropout,
            qk_rms_norm=qk_rms_norm,
            qk_rms_norm_eps=qk_rms_norm_eps,
        )
        self.norm_mlp = nn.LayerNorm(dim, elementwise_affine=False, eps=1e-6)
        mlp_dim = int(dim * float(mlp_ratio))
        self.mlp = _FeedForward(dim, mlp_dim, dropout=dropout)
        self.adaLN = nn.Sequential(nn.SiLU(), nn.Linear(dim, 6 * dim))
        nn.init.zeros_(self.adaLN[-1].weight)
        nn.init.zeros_(self.adaLN[-1].bias)
        if float(gate_bias) != 0.0:
            with torch.no_grad():
                bias = self.adaLN[-1].bias.view(6, dim)
                bias[2].fill_(float(gate_bias))
                bias[5].fill_(float(gate_bias))

    @staticmethod
    def _modulate(x, shift, scale):
        return x * (1.0 + scale) + shift

    def forward(
        self,
        x,
        cond,
        token_valid=None,
        attn_mask=None,
    ):
        shift_a, scale_a, gate_a, shift_m, scale_m, gate_m = self.adaLN(cond).chunk(6, dim=-1)
        h = self._modulate(self.norm_attn(x), shift_a, scale_a)
        x = x + gate_a * self.attn(
            h,
            token_valid=token_valid,
            attn_mask=attn_mask,
        )
        h = self._modulate(self.norm_mlp(x), shift_m, scale_m)
        return x + gate_m * self.mlp(h)


class TimeIntervalEmbedding(nn.Module):
    """Relative interval [start, duration] in seconds, using one reference unit."""
    def __init__(self, dim, reference_dt):
        super().__init__()
        self.reference_dt = float(reference_dt)
        self.net = nn.Sequential(nn.Linear(2, 64), nn.SiLU(), nn.Linear(64, dim))

    def forward(self, start, duration):
        with torch.autocast(device_type=duration.device.type, enabled=False):
            pair = torch.stack(torch.broadcast_tensors(start.float(), duration.float()), -1)
            return self.net(pair / self.reference_dt)


