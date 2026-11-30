"""Subspace VISReg and the current masked random-pool objective."""
import math

import torch
import torch.distributed as dist
from torch import nn
import torch.nn.functional as F


class _SubspaceRegularizerBase(nn.Module):
    """Shared frozen subspace projection machinery for latent regularizers."""

    _pool_component_names = ('center', 'scale', 'shape')

    def __init__(
        self,
        *,
        num_proj,
        num_subspaces,
        subspace_dim,
        init_mode,
        embed_dim,
        subspace_chunk_size,
    ):
        super().__init__()
        self.num_proj = int(num_proj)
        self.num_subspaces = int(num_subspaces)
        self.subspace_dim = None if subspace_dim is None else int(subspace_dim)
        self.init_mode = str(init_mode)
        self.embed_dim = None if embed_dim is None else int(embed_dim)
        self.subspace_chunk_size = max(1, int(subspace_chunk_size))
        if self.num_proj <= 0:
            raise ValueError(f"num_proj must be positive, got {self.num_proj}")
        if self.num_subspaces <= 0:
            raise ValueError(f"num_subspaces must be positive, got {self.num_subspaces}")

    def _resolve_subspace_dim(self, embed_dim):
        if self.subspace_dim is not None:
            if self.subspace_dim <= 0:
                raise ValueError(f"subspace_dim must be positive, got {self.subspace_dim}")
            return self.subspace_dim
        if embed_dim % self.num_subspaces != 0:
            raise ValueError(
                "embed_dim must be divisible by num_subspaces when subspace_dim is null "
                f"(got embed_dim={embed_dim}, num_subspaces={self.num_subspaces})"
            )
        return embed_dim // self.num_subspaces

    def _init_projection_matrices(self, embed_dim, num_subspaces, subspace_dim):
        if self.init_mode not in {"orthogonal_frozen", "random_frozen"}:
            raise ValueError(
                f"Unsupported init_mode={self.init_mode!r}; "
                "use 'orthogonal_frozen' or 'random_frozen'"
            )
        matrices = []
        for _ in range(num_subspaces):
            if self.init_mode == "orthogonal_frozen":
                q, _ = torch.linalg.qr(
                    torch.randn(embed_dim, subspace_dim),
                    mode="reduced",
                )
                matrix = q.transpose(0, 1).contiguous()
            else:
                matrix = F.normalize(
                    torch.randn(subspace_dim, embed_dim),
                    dim=1,
                    eps=1e-12,
                )
            matrices.append(matrix)
        return torch.stack(matrices, dim=0)

    def _register_subspace_projection(self):
        if self.num_subspaces <= 1:
            return
        if self.embed_dim is None:
            raise ValueError("embed_dim is required when num_subspaces > 1")
        matrices = self._init_projection_matrices(
            self.embed_dim,
            self.num_subspaces,
            self._resolve_subspace_dim(self.embed_dim),
        )
        self.register_buffer("projection_matrices", matrices)

    def _project_subspaces(self, samples):
        if samples.size(-1) != self.embed_dim:
            raise ValueError(f"Expected embedding dim {self.embed_dim}, got {samples.size(-1)}")
        matrices = self.projection_matrices.to(device=samples.device, dtype=samples.dtype)
        return torch.einsum("tbd,ked->ktbe", samples, matrices).contiguous()

    def _subspace_directions(self, samples, eps):
        direction_chunks = []
        for chunk in samples.split(self.subspace_chunk_size, dim=0):
            direction_chunks.append(F.normalize(
                torch.randn(
                    chunk.size(0),
                    chunk.size(-1),
                    self.num_proj,
                    device=chunk.device,
                    dtype=chunk.dtype,
                ),
                dim=1,
                eps=eps,
            ))
        return torch.cat(direction_chunks, dim=0)

    def random_pool_components(self, samples, valid, *, ddp_gather=False,
                               max_pool_size=256):
        """Sample-weighted statistics on shuffled, uncentered valid pools."""
        if samples.dim() != 3:
            raise ValueError('random pools expect samples [B,T,D]')
        valid = torch.as_tensor(valid, device=samples.device, dtype=torch.bool)
        if valid.shape != samples.shape[:-1]:
            raise ValueError('valid mask must match samples [B,T]')
        max_pool_size = int(max_pool_size)
        if max_pool_size < 2:
            raise ValueError('max_pool_size must be at least 2')
        pool = samples[valid].float()
        distributed = ddp_gather and dist.is_available() and dist.is_initialized()
        if distributed:
            from torch.distributed.nn.functional import all_gather
            local_count = torch.tensor(len(pool), device=pool.device, dtype=torch.long)
            counts = [torch.empty_like(local_count) for _ in range(dist.get_world_size())]
            dist.all_gather(counts, local_count)
            sizes = [int(count.item()) for count in counts]
            padded = F.pad(pool, (0, 0, 0, max(max(sizes), 1) - len(pool)))
            gathered = all_gather(padded)
            pool = torch.cat([value[:size] for value, size in zip(gathered, sizes)])
        count = len(pool)
        if count < 2:
            zero = pool.sum() * 0.0
            return dict(loss=zero, center=zero, scale=zero, shape=zero,
                        sample_count=pool.new_tensor(count), pool_count=pool.new_zeros(()))
        pool_count = math.ceil(count / max_pool_size)
        if pool_count > count // 2:
            raise ValueError('cannot partition samples into pools >=2 within max_pool_size')

        def compute():
            # FP32 casts alone do not prevent autocast matmul/einsum projections.
            with torch.autocast(device_type=samples.device.type, enabled=False):
                shuffled = pool[torch.randperm(count, device=pool.device)]
                components = {key: pool.new_zeros(()) for key in self._pool_component_names}
                for group in torch.tensor_split(shuffled, pool_count):
                    part = self.loss_components(group.unsqueeze(0))
                    for key in components:
                        components[key] = components[key] + part[key] * (len(group) / count)
                return dict(loss=self._weighted_loss(components),
                            **{key: components[key] for key in ('center', 'scale', 'shape')},
                            sample_count=pool.new_tensor(count), pool_count=pool.new_tensor(pool_count))

        if not distributed:
            return compute()

        # Broadcast one seed so both permutation and slice directions agree.
        # fork_rng restores each rank's independent surrounding random stream.
        seed = torch.randint(0, 2**31 - 1, (), device=pool.device, dtype=torch.long)
        dist.broadcast(seed, src=0)
        if self.num_subspaces > 1:
            dist.broadcast(self.projection_matrices, src=0)
        devices = [pool.device.index] if pool.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(int(seed.item()))
            if pool.is_cuda:
                torch.cuda.manual_seed(int(seed.item()))
            return compute()

    def batch_pool_components(self, samples, valid, *, ddp_gather=False,
                              max_pool_size=128, shuffle_time=False):
        """Mean batch-axis pools, with at most one frame per sequence per pool.

        By default time slots are unchanged. Optional shuffling independently
        permutes valid samples, then compacts them and their masks to the front
        of each sequence with padding after them. Distributed shuffles use a
        private rank-salted RNG before gather; callers can fork_rng for validation.
        """
        if samples.ndim != 3:
            raise ValueError("batch pools expect samples [B,T,D]")
        valid = torch.as_tensor(valid, device=samples.device, dtype=torch.bool)
        if valid.shape != samples.shape[:2]:
            raise ValueError("valid mask must match samples [B,T]")
        max_pool_size = int(max_pool_size)
        if max_pool_size < 2:
            raise ValueError("max_pool_size must be at least 2")
        samples = samples.float().masked_fill(~valid[..., None], 0)
        if shuffle_time:
            shuffle_generator = None
            shuffle_rank = dist.get_rank() if dist.is_available() and dist.is_initialized() else None
            order = torch.arange(samples.size(1), device=samples.device)
            order = order.expand(samples.shape[:2]).clone()
            for sequence, mask in enumerate(valid):
                indices = mask.nonzero(as_tuple=True)[0]
                if indices.numel() > 1:
                    if shuffle_rank is not None and shuffle_generator is None:
                        # Equal training seeds must not repeat shuffles across ranks.
                        shuffle_seed = int(torch.randint(0, 2**31 - 1, (),
                                                         device=samples.device).item())
                        shuffle_generator = torch.Generator(device=samples.device)
                        shuffle_generator.manual_seed(shuffle_seed + shuffle_rank)
                    permutation = torch.randperm(indices.numel(), device=samples.device,
                                                 generator=shuffle_generator)
                    indices = indices[permutation]
                order[sequence] = torch.cat((indices, (~mask).nonzero(as_tuple=True)[0]))
            samples = samples.gather(1, order[..., None].expand_as(samples))
            valid = valid.gather(1, order)
        distributed = ddp_gather and dist.is_available() and dist.is_initialized()
        if distributed:
            from torch.distributed.nn.functional import all_gather
            count = torch.tensor(len(samples), device=samples.device, dtype=torch.long)
            counts = [torch.empty_like(count) for _ in range(dist.get_world_size())]
            dist.all_gather(counts, count)
            sizes = [int(item.item()) for item in counts]
            padding = max(max(sizes), 1) - len(samples)
            padded = F.pad(samples, (0, 0, 0, 0, 0, padding))
            masks = F.pad(valid, (0, 0, 0, padding))
            gathered = all_gather(padded)
            gathered_masks = [torch.empty_like(masks) for _ in sizes]
            dist.all_gather(gathered_masks, masks)
            samples = torch.cat([x[:size] for x, size in zip(gathered, sizes)])
            valid = torch.cat([mask[:size] for mask, size in zip(gathered_masks, sizes)])

        def compute():
            with torch.autocast(device_type=samples.device.type, enabled=False):
                zero = samples.sum() * 0.0
                components = {name: zero for name in self._pool_component_names}
                pool_sizes = []
                for start in range(0, len(samples), max_pool_size):
                    group = samples[start:start + max_pool_size]
                    mask = valid[start:start + max_pool_size]
                    for time in range(samples.size(1)):
                        pool = group[:, time][mask[:, time]]
                        if len(pool) < 2:
                            continue
                        part = self.loss_components(pool.unsqueeze(0))
                        for name in components:
                            components[name] = components[name] + part[name]
                        pool_sizes.append(len(pool))
                components = {name: value / max(len(pool_sizes), 1)
                              for name, value in components.items()}
                return dict(loss=self._weighted_loss(components),
                    **{name: components[name] for name in ("center", "scale", "shape")},
                    sample_count=valid.sum().to(samples),
                    sequence_count=samples.new_tensor(len(samples)),
                    pool_count=samples.new_tensor(len(pool_sizes)),
                    pool_size_min=samples.new_tensor(min(pool_sizes, default=0)),
                    pool_size_max=samples.new_tensor(max(pool_sizes, default=0)))

        if not distributed:
            return compute()
        seed = torch.randint(0, 2**31 - 1, (), device=samples.device, dtype=torch.long)
        dist.broadcast(seed, src=0)
        if self.num_subspaces > 1:
            dist.broadcast(self.projection_matrices, src=0)
        devices = [samples.device.index] if samples.is_cuda else []
        with torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(int(seed.item()))
            if samples.is_cuda:
                torch.cuda.manual_seed(int(seed.item()))
            return compute()


class VISReg(_SubspaceRegularizerBase):
    """Variance/scale/shape regularizer with the same [T,B,D] contract."""

    def __init__(
        self,
        num_proj=256,
        num_subspaces=1,
        subspace_dim=None,
        init_mode="orthogonal_frozen",
        embed_dim=None,
        subspace_chunk_size=1,
        eps=1e-6,
        center_weight=1.0,
        scale_weight=1.0,
        shape_weight=1.0,
    ):
        super().__init__(
            num_proj=num_proj,
            num_subspaces=num_subspaces,
            subspace_dim=subspace_dim,
            init_mode=init_mode,
            embed_dim=embed_dim,
            subspace_chunk_size=subspace_chunk_size,
        )
        self.eps = float(eps)
        self.center_weight = float(center_weight)
        self.scale_weight = float(scale_weight)
        self.shape_weight = float(shape_weight)
        self._cached_B = -1
        self._cached_target = None
        self._register_subspace_projection()

    def _target_quantiles(self, batch_size, device, dtype):
        if self._cached_B != int(batch_size):
            q = torch.arange(
                1,
                int(batch_size) + 1,
                device=device,
                dtype=torch.float32,
            )
            q = q / (int(batch_size) + 1)
            self._cached_target = torch.erfinv(2 * q - 1).mul_(2 ** 0.5)
            self._cached_B = int(batch_size)
        return self._cached_target.to(device=device, dtype=dtype)

    def _loss_components(self, samples, directions):
        batch_size = samples.size(-2)
        if batch_size <= 1:
            zero = samples.sum() * 0.0
            return {"center": zero, "scale": zero, "shape": zero}
        samples = samples.float()
        mean = samples.mean(dim=-2, keepdim=True)
        center_loss = mean.square().mean()
        centered = samples - mean
        std = centered.norm(dim=-2).div(float(batch_size) ** 0.5).add(self.eps)
        scale_loss = self.scale_loss(std)
        normalized = centered / std.detach().unsqueeze(-2)
        shape_loss = self._shape_from_standardized(normalized, directions)
        return {
            "center": center_loss,
            "scale": scale_loss,
            "shape": shape_loss,
        }

    def scale_loss(self, scale):
        """Penalize deviation of a precomputed per-dimension scale from one."""
        return (scale.float() - 1.0).square().mean()

    def _shape_from_standardized(self, samples, directions):
        """Match Gaussian slices without changing the supplied coordinates."""
        batch_size = samples.size(-2)
        if batch_size <= 1:
            return samples.sum() * 0.0
        samples = samples.float()
        if samples.dim() == 3:
            projected = samples @ directions
        elif directions.dim() == 4:
            projected = torch.einsum("ktbd,ktdn->ktbn", samples, directions)
        else:
            projected = torch.einsum("ktbd,kdn->ktbn", samples, directions)
        projected = projected.sort(dim=-2).values
        target_shape = [1] * (projected.dim() - 2) + [batch_size, 1]
        target = self._target_quantiles(
            batch_size,
            samples.device,
            samples.dtype,
        ).view(*target_shape)
        return (projected - target).square().mean()

    def _weighted_loss(self, components):
        return (
            self.center_weight * components["center"]
            + self.scale_weight * components["scale"]
            + self.shape_weight * components["shape"]
        )

    def _statistic(self, samples):
        if samples.dim() != 3:
            raise ValueError(f"VISReg statistic expects [T,B,D], got {tuple(samples.shape)}")
        embed_dim = samples.size(-1)
        directions = F.normalize(
            torch.randn(
                embed_dim,
                self.num_proj,
                device=samples.device,
                dtype=samples.dtype,
            ),
            dim=0,
            eps=self.eps,
        )
        return self._loss_components(samples, directions)

    def _statistic_subspaces(self, samples):
        if samples.dim() != 4:
            raise ValueError(
                f"Expected [K,T,B,D] subspace input, got {tuple(samples.shape)}"
            )
        samples = samples.float()
        directions = self._subspace_directions(samples, eps=self.eps)
        return self._loss_components(samples, directions)

    def loss_components(self, samples):
        """Return center, scale, and Gaussian-shape terms before weighting."""
        if samples.dim() == 4:
            return self._statistic_subspaces(samples)
        if samples.dim() != 3:
            raise ValueError(
                "VISReg expects [T,B,D] or pre-projected [K,T,B,D], "
                f"got {tuple(samples.shape)}"
            )
        if self.num_subspaces <= 1:
            return self._statistic(samples)
        return self._statistic_subspaces(self._project_subspaces(samples))

    def forward(self, samples):
        return self._weighted_loss(self.loss_components(samples))
