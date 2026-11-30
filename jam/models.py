"""DINOv3 vision backbone, instruction conditioning, and the JAM scene model.

Only the predictor is temporal. Visual padding is excluded before the backbone
and before SyncBN. Raw frames and signed differences share the backbone.
"""
from __future__ import annotations

import torch
from torch import nn


class DINOv3VisionBackbone(nn.Module):
    """DINOv3 CLS plus four register tokens from each independent camera."""

    def __init__(self, model_name_or_path, *, local_files_only=False,
                 init_from_config_only=False, attn_implementation="sdpa"):
        super().__init__()
        from transformers import AutoConfig, AutoModel

        if init_from_config_only:
            config = AutoConfig.from_pretrained(
                model_name_or_path, local_files_only=local_files_only,
            )
            config._attn_implementation = attn_implementation
            self.vision_model = AutoModel.from_config(config)
        else:
            self.vision_model = AutoModel.from_pretrained(
                model_name_or_path, local_files_only=local_files_only,
                attn_implementation=attn_implementation,
            )
        self.config = self.vision_model.config
        self.tokens_per_view = 5
        if int(getattr(self.config, "num_register_tokens", 0)) != 4:
            raise ValueError("JAM requires a DINOv3 encoder with four register tokens")
        self.layernorm = nn.Identity()
        self.force_eval = False
        # Inspection aliases must not create duplicate state-dict paths.
        object.__setattr__(self, "spatial_layers", self.vision_model.model.layer)
        self.vision_model.eval()

    def train(self, mode=True):
        super().train(mode)
        if self.force_eval:
            self.vision_model.eval()
        return self

    def forward_spatial_features(self, x, chunk_size=512):
        if chunk_size < 1 or not len(x):
            raise ValueError("backbone needs nonempty images and a positive microbatch size")
        outputs = [self.vision_model(pixel_values=batch).last_hidden_state[:, :self.tokens_per_view]
                   for batch in x.split(chunk_size)]
        tokens = outputs[0] if len(outputs) == 1 else torch.cat(outputs)
        features = (tokens[:, 0], tokens[:, 1:5])
        return features

    def forward_spatial(self, x, chunk_size=512):
        return self.forward_spatial_features(x, chunk_size)[0]


class InstructionConditioner(nn.Module):
    """Frozen SigLIP features with a live LN/Linear/LN token projection.

    SigLIP sees fixed-length EOS padding, independent of prompt batch members.
    Cache only frozen backbone features, never the trainable projection.
    """

    def __init__(self, encoder_name, output_dim, max_length=64,
                 local_files_only=False, init_from_config_only=False):
        super().__init__()
        from transformers import AutoConfig, AutoTokenizer, SiglipTextModel, Siglip2TextModel

        kwargs = {"local_files_only": local_files_only}
        config = AutoConfig.from_pretrained(encoder_name, **kwargs)
        if config.model_type not in {"siglip", "siglip2", "siglip_text_model", "siglip2_text_model"}:
            raise ValueError("text encoder must be SigLIP or SigLIP2")
        text_model = Siglip2TextModel if "siglip2" in config.model_type else SiglipTextModel
        self.tokenizer = AutoTokenizer.from_pretrained(encoder_name, **kwargs)
        self.encoder = (text_model(getattr(config, "text_config", config)) if init_from_config_only
                        else text_model.from_pretrained(encoder_name, **kwargs))
        self.max_length = int(max_length)
        self.token_proj = nn.Sequential(
            nn.LayerNorm(self.encoder.config.hidden_size),
            nn.Linear(self.encoder.config.hidden_size, output_dim),
            nn.LayerNorm(output_dim),
        )
        self.encoder.requires_grad_(False).eval()
        self._frozen_text_cache = {}
        self._cache_capacity = 65536

    def train(self, mode=True):
        super().train(mode)
        self.encoder.eval()
        return self

    def _encode_cached(self, texts, device):
        protected = set(texts)
        missing = [text for text in dict.fromkeys(texts) if text not in self._frozen_text_cache]
        if missing:
            inputs = self.tokenizer(missing, padding="max_length", truncation=True,
                                    max_length=self.max_length, return_tensors="pt")
            inputs = {name: value.to(device) for name, value in inputs.items()}
            with torch.no_grad():
                hidden = self.encoder(**inputs).last_hidden_state.detach().cpu()
            mask = inputs.get("attention_mask", torch.ones(hidden.shape[:2], device=device)).bool().cpu()
            for i, text in enumerate(missing):
                length = max(1, min(int(mask[i].sum()), hidden.shape[1]))
                if len(self._frozen_text_cache) >= self._cache_capacity:
                    victim = next((key for key in self._frozen_text_cache if key not in protected), None)
                    if victim is not None:
                        self._frozen_text_cache.pop(victim)
                self._frozen_text_cache[text] = (hidden[i, :length].contiguous(), mask[i, :length].contiguous())
        cached = [self._frozen_text_cache[text] for text in texts]
        length = max(len(item[0]) for item in cached)
        hidden = cached[0][0].new_zeros(len(texts), length, cached[0][0].shape[-1])
        mask = torch.zeros(len(texts), length, dtype=torch.bool)
        for i, (features, valid) in enumerate(cached):
            hidden[i, :len(features)] = features
            mask[i, :len(valid)] = valid
        return hidden.to(device), mask.to(device)

    def forward(self, texts, device=None, dtype=None):
        texts = [texts] if isinstance(texts, str) else [str(text) for text in texts]
        device = next(self.parameters()).device if device is None else device
        hidden, mask = self._encode_cached(texts, device)
        tokens = self.token_proj(hidden.to(next(self.token_proj.parameters()).dtype))
        if dtype is not None:
            tokens = tokens.to(dtype)
        return tokens * mask[..., None].to(tokens.dtype), mask


class MotionAlignmentMLP(nn.Sequential):
    """Map a live scene-state displacement to the encoded signed image difference."""

    def __init__(self, state_dim, hidden_dim):
        super().__init__(nn.Linear(state_dim, hidden_dim), nn.GELU(),
                         nn.Linear(hidden_dim, state_dim))

    def forward(self, delta, valid):
        valid = torch.as_tensor(valid, device=delta.device, dtype=torch.bool)
        if valid.shape != delta.shape[:-1] or delta.shape[-1] != self[0].in_features:
            raise ValueError("motion input must be a latent delta with matching validity")
        values = super().forward(delta[valid])
        output = values.new_zeros(*delta.shape[:-1], self[-1].out_features) + values.sum() * 0
        return output.masked_scatter(valid[..., None], values.reshape(-1))


class RGBReadoutProbe(nn.Module):
    """Diagnostic pixel readouts; both z and d inputs stop gradients."""

    def __init__(self, dim, *, num_views=2, hidden=256, difference_dim=None):
        super().__init__()
        self.readouts = nn.ModuleDict()
        # Diagnostic initialization must not change later core initialization.
        with torch.random.fork_rng(devices=[]):
            for kind in ("z", "d"):
                views = []
                for _ in range(num_views):
                    input_dim = dim if kind == "z" or difference_dim is None else difference_dim
                    layers = [nn.Linear(input_dim, hidden), nn.GELU(),
                              nn.Linear(hidden, 64 * 4 * 4), nn.GELU(),
                              nn.Unflatten(-1, (64, 4, 4))]
                    for before, after in ((64, 64), (64, 32), (32, 16), (16, 16)):
                        layers.extend((nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                                       nn.Conv2d(before, after, 3, padding=1), nn.GELU()))
                    views.append(nn.Sequential(*layers, nn.Conv2d(16, 3, 3, padding=1)))
                self.readouts[kind] = nn.ModuleList(views)

    def forward(self, z, d):
        return {kind: torch.stack([head(latent.detach()[:, view])
                                  for view, head in enumerate(self.readouts[kind])], 1)
                for kind, latent in (("z", z), ("d", d))}


class JAM(nn.Module):
    """Visual encoder and shared causal predictor for the World and Policy branches."""

    def __init__(self, vision_backbone, aggregator, predictor, instruction_conditioner=None):
        super().__init__()
        self.vision_backbone = vision_backbone
        self.aggregator = aggregator
        self.predictor = predictor
        self.instruction_conditioner = instruction_conditioner
        if not getattr(aggregator, "expects_token_set", False):
            raise ValueError("Aggregator must consume a visual token set")

    def action_condition(self, z_now, hidden):
        if z_now.shape != hidden.shape:
            raise ValueError("current state and hidden condition shapes must match")
        return torch.cat([z_now, hidden], -1)

    @torch.no_grad()
    def predict_actions(self, hidden, *, z_now, action_time, future_time,
                        text_tokens=None, text_mask=None, return_current_pose=False,
                        last_action=None, last_action_valid=None):
        return self.action_head.predict_actions(
            self.action_condition(z_now, hidden), action_time=action_time,
            future_time=future_time, text_tokens=text_tokens, text_mask=text_mask,
            **({'last_action': last_action, 'last_action_valid': last_action_valid}
               if last_action is not None or last_action_valid is not None else {}),
            **({'return_current_pose': True} if return_current_pose else {}))

    @staticmethod
    def _expand_camera_role_ids(camera_role_ids, *, batch_size, time_steps, num_views, device):
        if camera_role_ids is None:
            return None
        ids = torch.as_tensor(camera_role_ids, device=device, dtype=torch.long)
        if ids.shape == (num_views,) or ids.shape == (1, num_views):
            return ids
        if ids.ndim == 2:
            ids = ids[:, None]
        if ids.ndim != 3 or ids.shape[-1] != num_views:
            raise ValueError("camera roles must be [V], [B,V], or [B,T,V]")
        if ids.shape[0] not in (1, batch_size) or ids.shape[1] not in (1, time_steps):
            raise ValueError("camera roles cannot broadcast to frame batch")
        return ids.expand(batch_size, time_steps, num_views).reshape(batch_size * time_steps, num_views)

    def _encode_view_tokens(self, x, b, t, v, chunk_size, encoder):
        cls, registers = encoder.forward_spatial_features(x, chunk_size=chunk_size)
        cls, registers = encoder.layernorm(cls), encoder.layernorm(registers)
        if registers.shape[1] + 1 != getattr(encoder, "tokens_per_view", 5):
            raise ValueError("encoder token count differs from its declared view readout")
        tokens = torch.cat((cls[:, None], registers), 1)
        return tokens.reshape(b * t, max(v, 1) * tokens.size(1), tokens.shape[-1])

    def encode_spatial_only(self, frames, chunk_size=512, valid_mask=None, *, encoder=None):
        """[B,T,V,C,H,W] -> per-view visual tokens, excluding invalid frames."""
        encoder = self.vision_backbone if encoder is None else encoder
        b, t = frames.shape[:2]
        v = frames.shape[2] if frames.ndim == 6 else 0
        if valid_mask is None:
            x = frames.float().reshape(b * t * max(v, 1), *frames.shape[-3:])
            tokens = self._encode_view_tokens(x, b, t, v, chunk_size, encoder)
        else:
            valid = valid_mask.to(device=frames.device, dtype=torch.bool).reshape(b * t)
            indices = valid.nonzero().flatten()
            selected = indices if len(indices) else indices.new_zeros(1)
            compact = frames.flatten(0, 1)[selected].unsqueeze(0)
            x = compact.float().flatten(0, 2 if v else 1)
            encoded = self._encode_view_tokens(x, 1, len(selected), v, chunk_size, encoder)
            tokens = encoded.new_zeros(b * t, *encoded.shape[1:])
            tokens = tokens.index_copy(0, indices, encoded[:len(indices)])
        return tokens.reshape(b, t, *tokens.shape[1:])

    def aggregate_tokens(self, tokens, valid_mask=None, camera_role_ids=None, image_type="raw"):
        aggregator = self.aggregator
        slots = aggregator.tokens_per_view
        if tokens.ndim != 4 or tokens.shape[2] % slots:
            raise ValueError("visual tokens must contain complete per-view token sets")
        b, t, s, d = tokens.shape
        flat = tokens.reshape(b * t, s, d)
        roles = self._expand_camera_role_ids(camera_role_ids, batch_size=b, time_steps=t,
                                            num_views=s // slots, device=tokens.device)
        if valid_mask is None:
            return aggregator(flat, view_ids=roles, image_type=image_type).reshape(b, t, -1)
        valid = valid_mask.to(device=flat.device, dtype=torch.bool).reshape(-1)
        if valid.numel() != b * t:
            raise ValueError("valid_mask must index every frame")
        indices = valid.nonzero().flatten()
        if roles is not None and roles.ndim == 2 and roles.shape[0] > 1:
            roles = roles.index_select(0, indices)
        values = aggregator(flat.index_select(0, indices), view_ids=roles, image_type=image_type)
        output = values.new_zeros(b * t, values.shape[-1]) + values.sum() * 0
        return output.index_copy(0, indices, values).reshape(b, t, -1)

    def encode_frames(self, frames, chunk_size=512, valid_mask=None,
                      camera_role_ids=None, image_type="raw"):
        tokens = self.encode_spatial_only(frames, chunk_size, valid_mask)
        return self.aggregate_tokens(tokens, valid_mask, camera_role_ids, image_type)

    def encode_instruction(self, texts, device=None, dtype=None):
        return self.instruction_conditioner(texts, device=device, dtype=dtype)
