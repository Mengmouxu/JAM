"""Closed-loop LIBERO rollout with native JAM actions.

The simulator, controller, render/video and per-episode outputs retain the
original evaluator behavior. Real observations use bounded phase-aligned history.
"""

import os
import sys

def _patch_egl_cleanup():
    """Suppress EGL_NOT_INITIALIZED at interpreter shutdown."""
    try:
        import mujoco.egl as _mj_egl
        _orig_free = _mj_egl.GLContext.free
        def _safe_free(self):
            try:
                _orig_free(self)
            except Exception:
                pass
        _mj_egl.GLContext.free = _safe_free
    except Exception:
        pass

import argparse
import hashlib
import random
import time
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import torch

import imageio.v2 as imageio

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jam.data.preprocessing import preprocess_images as _preprocess_images
from jam.inference import (
    InferenceSettings, _JointObservationHistory, load_policy_model, predict_native_actions,
)


def _load_libero_runtime():
    """Import LIBERO only in simulator workers, never during parser import."""
    os.environ.setdefault("MUJOCO_GL", "osmesa")
    os.environ.setdefault("PYOPENGL_PLATFORM", os.environ["MUJOCO_GL"])
    libero_path = os.path.join(
        str(Path(__file__).resolve().parents[2]), "third_party", "LIBERO",
    )
    if libero_path not in sys.path:
        sys.path.insert(0, libero_path)
    _patch_egl_cleanup()
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    return benchmark, get_libero_path, OffScreenRenderEnv


@contextmanager
def _allow_pickled_torch_load():
    """Temporarily support LIBERO's pickled NumPy init-state files."""
    original = torch.load

    def load(*args, **kwargs):
        kwargs.setdefault("weights_only", False)
        return original(*args, **kwargs)

    torch.load = load
    try:
        yield
    finally:
        torch.load = original


# ─────────────────────────────────────────────────────────────────
# IO helpers
# ─────────────────────────────────────────────────────────────────
def set_eval_global_seed(seed):
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _libero_osc_to_env_action(action, *, reference_dt=0.05):
    """Native OSC goal commands retain their values and gripper direction."""
    value = np.asarray(action, dtype=np.float32)
    if value.shape != (7,) or not np.isfinite(value).all():
        raise ValueError("LIBERO requires a finite seven-dimensional OSC command")
    return np.clip(value, -1., 1.)


def _load_jam(ckpt_path, device, *, use_ema=False):
    model, cfg, _ = load_policy_model(ckpt_path, device, use_ema=use_ema)
    print(f"[checkpoint] evaluation weights: {'ema' if use_ema else 'online'}", flush=True)
    return model


def configure_runtime(args, jam):
    settings = InferenceSettings.from_config(
        jam._checkpoint_config, "libero",
        source_name=getattr(args, "source_name", None),
        context_frames=getattr(args, "context_frames", 0) or None,
    )
    if getattr(args, "img_size", None) is None:
        args.img_size = settings.image_size
    if getattr(args, "control_fps", None) is None:
        args.control_fps = settings.native_fps
    if getattr(args, "chunk_size", None) is None:
        args.chunk_size = min(8, settings.action_horizon)
    horizon = getattr(args, "plan_horizon", None)
    horizon = settings.action_horizon if horizon is None else int(horizon)
    if not 1 <= horizon <= settings.action_horizon:
        raise ValueError(f"plan_horizon must be between 1 and checkpoint H={settings.action_horizon}")
    if not 1 <= args.chunk_size <= horizon:
        raise ValueError("chunk_size must be between 1 and plan_horizon")
    return settings


def _rotate_180(img):
    """FastWAM/LIBERO eval convention: rotate rendered observations by 180 degrees."""
    return np.ascontiguousarray(img[::-1, ::-1])


def _array_sha16(array):
    return hashlib.sha256(np.ascontiguousarray(array).tobytes()).hexdigest()[:16]


def _preprocess_frame(av_uint8, eh_uint8, img_size):
    """Two uint8 frames -> (1, 1, 2, 3, img_size, img_size), matching training preprocessing."""
    frames = np.stack([np.ascontiguousarray(av_uint8), np.ascontiguousarray(eh_uint8)], axis=0)
    x = _preprocess_images(frames, img_size)
    return x.unsqueeze(0).unsqueeze(0)


def _label_frame(img, text, color=(255, 255, 255)):
    """Paste a colored label rectangle in the top-left corner."""
    out = img.copy()
    out[:14, :len(text) * 7] = 0
    try:
        from PIL import Image, ImageDraw
        pil = Image.fromarray(out)
        d = ImageDraw.Draw(pil)
        d.text((2, 0), text, fill=color)
        return np.array(pil)
    except Exception:
        return out


def _default_max_steps_for_suite(suite):
    suite = str(suite).lower()
    if suite in {"libero_10", "libero_90"}:
        return 700
    if suite in {"libero_spatial", "libero_object", "libero_goal"}:
        return 400
    return 500



# ─────────────────────────────────────────────────────────────────
# Optional latency profiling helpers
# ─────────────────────────────────────────────────────────────────

class _ProfileSpan:
    def __init__(self, profiler, name, use_cuda=False):
        self.profiler = profiler
        self.name = name
        self.use_cuda = bool(use_cuda and profiler.use_cuda)
        self.elapsed_ms = 0.0
        self._cpu_t0 = None
        self._start = None
        self._end = None

    def __enter__(self):
        if not self.profiler.enabled:
            return self
        self._cpu_t0 = time.perf_counter()
        if self.use_cuda:
            self._start = torch.cuda.Event(enable_timing=True)
            self._end = torch.cuda.Event(enable_timing=True)
            self._start.record()
        return self

    def __exit__(self, exc_type, exc, tb):
        if not self.profiler.enabled:
            return False
        if self.use_cuda:
            self._end.record()
            torch.cuda.synchronize()
            self.elapsed_ms = float(self._start.elapsed_time(self._end))
        else:
            self.elapsed_ms = (time.perf_counter() - self._cpu_t0) * 1000.0
        self.profiler.add(self.name, self.elapsed_ms)
        return False


class _LatencyProfiler:
    def __init__(self, enabled, device):
        self.enabled = bool(enabled)
        self.device = device
        self.use_cuda = self.enabled and device.type == "cuda" and torch.cuda.is_available()
        self.data = {}

    def add(self, name, value_ms):
        if self.enabled:
            self.data.setdefault(name, []).append(float(value_ms))

    def cpu(self, name):
        return _ProfileSpan(self, name, use_cuda=False)

    def gpu(self, name):
        return _ProfileSpan(self, name, use_cuda=True)

    def report(self, prefix="[profile]"):
        if not self.enabled:
            return
        print(f"\n{prefix} latency summary (milliseconds)")
        order = [
            "encode_text_goal", "encode_frame", "prefill_cache", "cached_step_real",
            "action_head", "policy_only_latency",
            "obs_to_action_wall", "predict_chunk_wall", "env_step",
            "attn_extract_wall", "spatial_feature_extract_wall",
            "video_write", "attn_video_write", "spatial_feature_video_write",
        ]
        keys = [k for k in order if k in self.data] + sorted(k for k in self.data if k not in order)
        for k in keys:
            arr = np.asarray(self.data[k], dtype=np.float64)
            if arr.size == 0:
                continue
            p50, p90, p99 = np.percentile(arr, [50, 90, 99])
            print(
                f"{prefix} {k:24s} n={arr.size:4d} "
                f"mean={arr.mean():8.3f} p50={p50:8.3f} "
                f"p90={p90:8.3f} p99={p99:8.3f} max={arr.max():8.3f}"
            )


def _autocast_context(args, device):
    from eval.provenance import resolve_amp
    amp = resolve_amp(getattr(args, "amp", "off"), device)
    if amp == "off":
        return nullcontext()
    dtype = torch.bfloat16 if amp == "bf16" else torch.float16
    return torch.autocast(device_type="cuda", dtype=dtype)

# ─────────────────────────────────────────────────────────────────
# ViT attention visualization helpers
# ─────────────────────────────────────────────────────────────────

def _resolve_last_attention_modules(encoder):
    """Resolve the last self-attention module across ViT and DINOv3 wrappers."""
    layers = getattr(encoder, "spatial_layers", None)
    vision_model = getattr(encoder, "vision_model", None)

    if layers is None and vision_model is not None:
        model_mod = getattr(vision_model, "model", None)
        encoder_mod = getattr(vision_model, "encoder", None)
        for candidate in (
            getattr(model_mod, "layer", None),
            getattr(model_mod, "layers", None),
            getattr(encoder_mod, "layer", None),
            getattr(encoder_mod, "layers", None),
            getattr(vision_model, "blocks", None),
        ):
            if candidate is not None:
                layers = candidate
                break
        if layers is not None:
            encoder.spatial_layers = layers

    if layers is None:
        return None, None, vision_model

    last_layer = layers[-1]
    attn = getattr(last_layer, "attention", None)
    if attn is not None and hasattr(attn, "attention"):
        attn = attn.attention
    if attn is None:
        attn = getattr(last_layer, "attn", None)
    return last_layer, attn, vision_model


def _extract_attn_heatmaps(encoder, x_flat):
    """Extract CLS-to-patch attention from the last vision block.

    Supports both the original HF ViT path and the current DINOv3ViTModel path.
    For DINOv3, register tokens are excluded from the returned patch heatmap.
    """
    import math

    _, last_attn, vision_model = _resolve_last_attention_modules(encoder)
    if last_attn is None:
        return None

    captured = {}
    handles = []
    hook_mode = None

    def _hq(_m, _inp, out):
        captured["q"] = out.detach().float()

    def _hk(_m, _inp, out):
        captured["k"] = out.detach().float()

    def _hqkv(_m, _inp, out):
        captured["qkv"] = out.detach().float()

    if hasattr(last_attn, "q_proj") and hasattr(last_attn, "k_proj"):
        handles.append(last_attn.q_proj.register_forward_hook(_hq))
        handles.append(last_attn.k_proj.register_forward_hook(_hk))
        hook_mode = "split"
    elif hasattr(last_attn, "query") and hasattr(last_attn, "key"):
        handles.append(last_attn.query.register_forward_hook(_hq))
        handles.append(last_attn.key.register_forward_hook(_hk))
        hook_mode = "split"
    elif hasattr(last_attn, "qkv"):
        handles.append(last_attn.qkv.register_forward_hook(_hqkv))
        hook_mode = "qkv"
    else:
        return None

    try:
        with torch.no_grad():
            encoder.forward_spatial(x_flat)
    finally:
        for handle in handles:
            handle.remove()

    if hook_mode == "qkv":
        qkv = captured.get("qkv")
        if qkv is None or qkv.shape[-1] % 3 != 0:
            return None
        inner = qkv.shape[-1] // 3
        q = qkv[..., :inner]
        k = qkv[..., inner:2 * inner]
    else:
        q = captured.get("q")
        k = captured.get("k")
        if q is None or k is None:
            return None

    V, T, D = q.shape
    heads = (
        getattr(last_attn, "num_attention_heads", None)
        or getattr(last_attn, "num_heads", None)
        or getattr(getattr(encoder, "config", None), "num_attention_heads", None)
    )
    if heads is None or D % heads != 0:
        return None
    dh = D // heads

    q = q.reshape(V, T, heads, dh).permute(0, 2, 1, 3)
    k = k.reshape(V, T, heads, dh).permute(0, 2, 1, 3)

    rope_embeddings = getattr(vision_model, "rope_embeddings", None)
    if rope_embeddings is not None:
        try:
            from transformers.models.dinov3_vit.modeling_dinov3_vit import apply_rotary_pos_emb
            cos, sin = rope_embeddings(x_flat)
            q, k = apply_rotary_pos_emb(q, k, cos, sin)
        except Exception:
            pass

    num_register_tokens = int(getattr(getattr(encoder, "config", None), "num_register_tokens", 0) or 0)
    patch_start = 1 + num_register_tokens
    n_patches = T - patch_start
    if n_patches <= 0:
        return None
    n = int(n_patches ** 0.5)
    if n * n != n_patches:
        return None

    attn = (q @ k.transpose(-2, -1)) / math.sqrt(dh)
    attn = attn.softmax(dim=-1)
    attn_cls = attn[:, :, 0, patch_start:]
    attn_cls = attn_cls.mean(dim=1)
    attn_cls = attn_cls - attn_cls.amin(dim=1, keepdim=True)
    attn_cls = attn_cls / (attn_cls.amax(dim=1, keepdim=True) + 1e-8)
    return attn_cls.reshape(V, n, n).cpu().numpy()

def _jet_colormap(x_01):
    """Vectorised numpy jet colormap.  x_01: (...) float in [0, 1] → (..., 3) uint8."""
    r = np.clip(1.5 - np.abs(4.0 * x_01 - 3.0), 0.0, 1.0)
    g = np.clip(1.5 - np.abs(4.0 * x_01 - 2.0), 0.0, 1.0)
    b = np.clip(1.5 - np.abs(4.0 * x_01 - 1.0), 0.0, 1.0)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def _overlay_attn(img_uint8, attn_grid, alpha=0.55):
    """Blend a jet attention heatmap over img_uint8.

    img_uint8  : (H, W, 3) uint8
    attn_grid  : (h, w) float32 in [0, 1]  (e.g. 8×8 for img=128, patch=16)
    Returns    : (H, W, 3) uint8 blended image.
    """
    H, W = img_uint8.shape[:2]
    try:
        from PIL import Image as _PImage
        attn_up = np.array(
            _PImage.fromarray((attn_grid * 255).astype(np.uint8)).resize(
                (W, H), resample=_PImage.BILINEAR
            )
        ).astype(np.float32) / 255.0
    except Exception:
        # Nearest-neighbour fallback
        scale_h = H // attn_grid.shape[0]
        scale_w = W // attn_grid.shape[1]
        attn_up = np.repeat(np.repeat(attn_grid, max(scale_h, 1), 0),
                            max(scale_w, 1), 1).astype(np.float32)
        attn_up = attn_up[:H, :W]
    heatmap = _jet_colormap(attn_up)   # (H, W, 3) uint8
    blended = img_uint8.astype(np.float32) * (1 - alpha) + heatmap.astype(np.float32) * alpha
    return np.clip(blended, 0, 255).astype(np.uint8)


def _extract_patch_tokens_for_feature_vis(encoder, x_flat, chunk_size=512):
    """Return DINO patch tokens shaped (V, N_patch, D), excluding CLS/registers."""
    config = getattr(encoder, "config", None)
    register_tokens = int(getattr(config, "num_register_tokens", 0) or 0)
    patch_start = 1 + max(0, register_tokens)
    vision_model = getattr(encoder, "vision_model", None)

    def _hidden_from_output(out):
        if hasattr(out, "last_hidden_state") and out.last_hidden_state is not None:
            return out.last_hidden_state
        if isinstance(out, dict):
            for key in ("last_hidden_state", "x_norm_clstoken_and_patchtokens", "tokens"):
                value = out.get(key)
                if isinstance(value, torch.Tensor) and value.ndim == 3:
                    return value
            patch_value = out.get("x_norm_patchtokens")
            if patch_value is None:
                patch_value = out.get("patch_tokens")
            if isinstance(patch_value, torch.Tensor) and patch_value.ndim == 3:
                return patch_value, True
        if isinstance(out, torch.Tensor) and out.ndim == 3:
            return out
        if isinstance(out, (tuple, list)) and out and isinstance(out[0], torch.Tensor) and out[0].ndim == 3:
            return out[0]
        return None

    chunks = []
    for i in range(0, x_flat.size(0), chunk_size):
        batch = x_flat[i:i + chunk_size]
        hidden = None
        patch_only = False
        if vision_model is not None:
            if hasattr(vision_model, "forward_features"):
                out = vision_model.forward_features(batch)
                hidden_out = _hidden_from_output(out)
                if isinstance(hidden_out, tuple):
                    hidden, patch_only = hidden_out
                else:
                    hidden = hidden_out
            if hidden is None:
                try:
                    out = vision_model(pixel_values=batch)
                except TypeError:
                    out = vision_model(batch)
                hidden_out = _hidden_from_output(out)
                if isinstance(hidden_out, tuple):
                    hidden, patch_only = hidden_out
                else:
                    hidden = hidden_out
        else:
            try:
                h = encoder.embeddings(batch, interpolate_pos_encoding=True)
            except TypeError:
                h = encoder.embeddings(batch)
            for layer in encoder.spatial_layers:
                out = layer(h)
                h = out[0] if isinstance(out, (tuple, list)) else out
            hidden = h

        if hidden is None:
            return None
        patches = hidden if patch_only else hidden[:, patch_start:]
        if patches.size(1) <= 0:
            return None
        layernorm = getattr(encoder, "layernorm", None)
        if layernorm is not None:
            try:
                patches = layernorm(patches)
            except Exception:
                pass
        chunks.append(patches)

    patch_tokens = torch.cat(chunks, dim=0)
    n_patches = int(patch_tokens.size(1))
    grid = int(n_patches ** 0.5)
    if grid * grid != n_patches:
        return None
    return patch_tokens, grid


def _init_unsupervised_spatial_feature_prototypes(
    patch_tokens,
    num_clusters=8,
    device=None,
    max_iter=10,
    seed=0,
):
    """Create episode-local DINO patch prototypes without labels.

    The prototypes are initialized deterministically from the first visualized
    frame pair and refined with a tiny cosine K-means.  This is for debugging
    feature regions, not for semantic labeling.
    """
    if patch_tokens is None:
        return None
    device = device or patch_tokens.device
    tokens = patch_tokens.reshape(-1, patch_tokens.size(-1)).float().to(device)
    tokens = torch.nn.functional.normalize(tokens, dim=-1)
    k = max(1, min(int(num_clusters), int(tokens.size(0))))
    gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    perm = torch.randperm(tokens.size(0), generator=gen, device="cpu")[:k].to(device)
    centers = tokens[perm].clone()
    for _ in range(max(0, int(max_iter))):
        sim = tokens @ centers.t()
        assign = sim.argmax(dim=-1)
        new_centers = []
        for idx in range(k):
            mask = assign == idx
            if bool(mask.any()):
                new_centers.append(tokens[mask].mean(dim=0))
            else:
                new_centers.append(centers[idx])
        centers = torch.stack(new_centers, dim=0)
        centers = torch.nn.functional.normalize(centers, dim=-1)
    classifier = torch.nn.Linear(tokens.size(-1), k, bias=False).to(device)
    with torch.no_grad():
        classifier.weight.copy_(centers)
    classifier.eval()
    for param in classifier.parameters():
        param.requires_grad_(False)
    return classifier


def _assign_spatial_feature_classes(patch_tokens, classifier):
    """Assign every DINO patch to its nearest fixed cosine prototype."""
    if patch_tokens.ndim != 3:
        raise ValueError(f"patch_tokens must be [V,N,D], got {tuple(patch_tokens.shape)}")
    if classifier is None:
        raise ValueError("spatial feature classifier is required")
    views, num_patches, dim = patch_tokens.shape
    grid = int(num_patches ** 0.5)
    if grid * grid != num_patches:
        raise ValueError(f"patch count {num_patches} is not a square grid")
    tokens = torch.nn.functional.normalize(
        patch_tokens.reshape(views * num_patches, dim).float(),
        dim=-1,
    )
    with torch.no_grad():
        logits = classifier(tokens)
        if logits.ndim != 2:
            raise RuntimeError(f"spatial feature classifier must return [N,C], got {tuple(logits.shape)}")
        classes = logits.argmax(dim=-1)
    return classes.reshape(views, grid, grid).detach().cpu().numpy().astype(np.int64)


def _spatial_feature_palette(num_classes):
    """Return deterministic, high-contrast RGB colors for patch classes."""
    base = np.asarray(
        [
            [31, 119, 180], [255, 127, 14], [44, 160, 44], [214, 39, 40],
            [148, 103, 189], [140, 86, 75], [227, 119, 194], [188, 189, 34],
            [23, 190, 207], [255, 187, 120], [152, 223, 138], [255, 152, 150],
            [197, 176, 213], [196, 156, 148], [247, 182, 210], [219, 219, 141],
        ],
        dtype=np.uint8,
    )
    count = max(1, int(num_classes))
    if count <= len(base):
        return base[:count].copy()
    repeats = int(np.ceil(count / len(base)))
    return np.tile(base, (repeats, 1))[:count].copy()


def _render_spatial_feature_classes(class_grid, output_hw, palette):
    """Render a categorical patch grid with nearest-neighbor upsampling."""
    class_grid = np.asarray(class_grid)
    palette = np.asarray(palette, dtype=np.uint8)
    if class_grid.ndim != 2:
        raise ValueError(f"class_grid must be [H_patch,W_patch], got {tuple(class_grid.shape)}")
    if class_grid.size == 0 or class_grid.min() < 0 or class_grid.max() >= len(palette):
        raise ValueError("class_grid contains an index outside the spatial feature palette")
    patch_rgb = palette[class_grid.astype(np.int64)]
    height, width = int(output_hw[0]), int(output_hw[1])
    try:
        from PIL import Image as _PImage
        return np.asarray(
            _PImage.fromarray(patch_rgb).resize((width, height), resample=_PImage.NEAREST)
        ).astype(np.uint8)
    except Exception:
        y_idx = np.minimum(
            (np.arange(height, dtype=np.int64) * class_grid.shape[0]) // max(height, 1),
            class_grid.shape[0] - 1,
        )
        x_idx = np.minimum(
            (np.arange(width, dtype=np.int64) * class_grid.shape[1]) // max(width, 1),
            class_grid.shape[1] - 1,
        )
        return patch_rgb[y_idx[:, None], x_idx[None, :]].astype(np.uint8)


def _extract_spatial_feature_class_maps(encoder, x_flat, classifier):
    """Return DINO patch tokens and optional hard categorical class maps."""
    out = _extract_patch_tokens_for_feature_vis(encoder, x_flat)
    if out is None:
        return None, None
    patch_tokens, _ = out
    if classifier is None:
        return patch_tokens, None
    return patch_tokens, _assign_spatial_feature_classes(patch_tokens, classifier)


# ─────────────────────────────────────────────────────────────────
# Goal text selection: FastWAM official eval uses the LIBERO task language.
# ─────────────────────────────────────────────────────────────────
def _resolve_goal_text(args, task):
    if args.goal_text:
        return args.goal_text.strip(), "cli"
    return str(task.language), "task"


def _text_token_labels(jam, text, max_tokens=64):
    conditioner = getattr(jam, "instruction_conditioner", None)
    tokenizer = getattr(conditioner, "tokenizer", None)
    if tokenizer is None:
        return text.split()[:max_tokens]
    toks = tokenizer(
        [text],
        padding=False,
        truncation=True,
        max_length=int(getattr(conditioner, "max_length", max_tokens)),
        return_tensors="pt",
    )
    ids = toks["input_ids"][0].tolist()
    labels = tokenizer.convert_ids_to_tokens(ids)
    return [str(item).replace("▁", "").replace("</w>", "") for item in labels[:max_tokens]]


# ─────────────────────────────────────────────────────────────────
# Closed loop main
# ─────────────────────────────────────────────────────────────────
def _validate_joint_control_dt(jam, control_dt, *, source_name=None):
    native_dt = InferenceSettings.from_config(
        jam._checkpoint_config, "libero", source_name=source_name,
    ).native_dt
    if not np.isfinite(control_dt) or abs(float(control_dt) - native_dt) > 1e-9:
        raise ValueError(
            "checkpoints require their native control rate: "
            f"control_dt={float(control_dt):g}, native_dt={native_dt:g}"
        )


@torch.inference_mode()
def run_episode(args, jam, device):
    settings = configure_runtime(args, jam)
    control_fps = float(getattr(args, "control_fps", 20.0))
    if control_fps <= 0:
        raise ValueError(f"control_fps must be positive, got {control_fps}")
    control_dt = 1.0 / control_fps
    _validate_joint_control_dt(jam, control_dt, source_name=getattr(args, "source_name", None))
    benchmark, get_libero_path, OffScreenRenderEnv = _load_libero_runtime()
    bd = benchmark.get_benchmark_dict()
    profiler = _LatencyProfiler(args.profile, device)
    quiet = bool(getattr(args, "quiet", False))

    task_suite = getattr(args, "_task_suite", None)
    if task_suite is None:
        task_suite = bd[args.suite]()
    task = getattr(args, "_task", None)
    if task is None:
        task = task_suite.get_task(args.task_id)
    task_name = task.name
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    if not quiet:
        print(f"[task] {task_name}  |  {task.language}")
    episode_max_steps = int(args.max_steps)
    if episode_max_steps <= 0:
        episode_max_steps = _default_max_steps_for_suite(args.suite)
        if not quiet:
            print(f"[runtime] max_steps auto-selected for {args.suite}: {episode_max_steps}")

    # ── Build env ──
    env = getattr(args, "_env", None)
    owns_env = env is None
    if env is None:
        set_eval_global_seed(args.seed)
        env = OffScreenRenderEnv(
            bddl_file_name=bddl,
            camera_heights=args.cam_size,
            camera_widths=args.cam_size,
            control_freq=control_fps,
        )
        env.seed(args.seed)
    env.reset()
    predictor_reference_dt = 1.0 / settings.reference_fps
    with _allow_pickled_torch_load():
        init_states = task_suite.get_task_init_states(args.task_id)
    init_id = args.init_state_id % len(init_states)
    init_state = init_states[init_id]
    init_state_sha = _array_sha16(init_state)
    obs = env.set_init_state(init_state)
    set_agent_sha = _array_sha16(_rotate_180(obs["agentview_image"]))
    set_eye_sha = _array_sha16(_rotate_180(obs["robot0_eye_in_hand_image"]))

    # FastWAM official eval uses a short dummy-action warmup after init_state.
    for _ in range(args.warmup_steps):
        obs, _, _, _ = env.step([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0])
    warmup_agent_sha = _array_sha16(_rotate_180(obs["agentview_image"]))
    warmup_eye_sha = _array_sha16(_rotate_180(obs["robot0_eye_in_hand_image"]))

    # ── Text instruction condition ──
    goal_text, text_source = _resolve_goal_text(args, task)
    if not goal_text:
        raise RuntimeError("Resolved empty text instruction. Set --goal_text or check the LIBERO task language.")
    if not quiet:
        print(f"[text-goal] source={text_source} text={goal_text}")
    def _encode_text_goal(text_instruction):
        with profiler.gpu("encode_text_goal"):
            with _autocast_context(args, device):
                return jam.encode_instruction([text_instruction], device=device)

    text_tokens, text_mask = _encode_text_goal(goal_text)
    text_token_labels = _text_token_labels(jam, goal_text, max_tokens=int(text_tokens.size(1)))
    spatial_feature_classifier = None
    spatial_feature_palette = _spatial_feature_palette(
        int(getattr(args, "spatial_feature_clusters", 8))
    )
    # ── Real sparse observation history + phase/window-aware predictor cache ──
    cached_tokens = 0
    joint_history = settings.make_history()
    last_encode_ms = 0.0
    last_attn = None
    last_spatial_feature = None
    last_text_attn = None

    def _push_obs(obs, control_step):
        nonlocal last_encode_ms, last_attn, last_spatial_feature
        nonlocal spatial_feature_classifier, spatial_feature_palette
        with profiler.cpu("preprocess_frame"):
            av = _rotate_180(obs["agentview_image"])
            eh = _rotate_180(obs["robot0_eye_in_hand_image"])
            x = _preprocess_frame(av, eh, args.img_size).to(device)             # (1,1,2,3,h,w)
        with profiler.gpu("encode_frame") as enc_span:
            with _autocast_context(args, device):
                obs_emb = jam.encode_frames(x, camera_role_ids=settings.camera_role_ids)
        last_encode_ms = enc_span.elapsed_ms
        joint_history.append(obs_emb, step=control_step)
        if args.save_attn_video:
            with profiler.cpu("attn_extract_wall"):
                x_flat = x.float().reshape(2, *x.shape[3:])
                last_attn = _extract_attn_heatmaps(jam.vision_backbone, x_flat)
        else:
            last_attn = None
        if bool(getattr(args, "save_spatial_feature_video", False)):
            with profiler.cpu("spatial_feature_extract_wall"):
                x_flat = x.float().reshape(2, *x.shape[3:])
                patch_tokens, feature_maps = _extract_spatial_feature_class_maps(
                    jam.vision_backbone, x_flat, spatial_feature_classifier,
                )
                if spatial_feature_classifier is None and patch_tokens is not None:
                    spatial_feature_classifier = _init_unsupervised_spatial_feature_prototypes(
                        patch_tokens,
                        num_clusters=int(getattr(args, "spatial_feature_clusters", 8)),
                        device=device,
                        seed=int(getattr(args, "seed", 0)),
                    )
                    spatial_feature_palette = _spatial_feature_palette(
                        spatial_feature_classifier.out_features
                    )
                    feature_maps = _assign_spatial_feature_classes(
                        patch_tokens, spatial_feature_classifier,
                    )
                last_spatial_feature = feature_maps
        else:
            last_spatial_feature = None
        return av, eh

    obs_ready_t = time.perf_counter()
    av, eh = _push_obs(obs, 0)

    def _decode_action_from_hidden(hidden_anchor, plan_horizon):
        """Decode full-H native actions, then select the independent plan prefix."""
        with profiler.gpu("action_head") as act_span:
            with _autocast_context(args, device):
                actions = predict_native_actions(
                    jam, hidden_anchor, joint_history.embeddings[-1][:, -1], settings,
                    text_tokens=text_tokens, text_mask=text_mask,
                    plan_horizon=plan_horizon,
                )
        return actions, act_span.elapsed_ms

    def _predict_action_chunk(max_actions):
        """Update the real sparse cache and decode its current text hidden."""
        nonlocal cached_tokens, last_text_attn
        capture_text_attn = bool(getattr(args, "save_text_attn_video", False))
        if capture_text_attn:
            setattr(jam.predictor, "_capture_text_attention", True)
            setattr(jam.predictor, "_captured_text_attention", [])

        try:
            requested_horizon = getattr(args, "plan_horizon", None)
            plan_horizon = settings.action_horizon if requested_horizon is None else int(requested_horizon)
            if not 1 <= plan_horizon <= settings.action_horizon:
                raise ValueError(
                    f"LIBERO eval plan_horizon must be between 1 and {settings.action_horizon}; got {plan_horizon}"
                )
            if not 1 <= int(max_actions) <= plan_horizon:
                raise ValueError(
                    "LIBERO eval chunk_size must be between 1 and "
                    f"plan_horizon ({plan_horizon}); got {max_actions}"
                )
            with profiler.gpu("predict_real_history") as span:
                with _autocast_context(args, device):
                    prediction = joint_history.predict(
                        jam.predictor, text_tokens=text_tokens, text_mask=text_mask,
                    )
            cached_tokens = len(joint_history.cached_indices)
            actions, action_ms = _decode_action_from_hidden(
                prediction['state_h'].squeeze(1), plan_horizon,
            )
            return actions, span.elapsed_ms + action_ms
        finally:
            if capture_text_attn:
                captured = getattr(jam.predictor, "_captured_text_attention", [])
                setattr(jam.predictor, "_capture_text_attention", False)
                if captured:
                    vals = []
                    for attn in captured:
                        if attn.numel() > 0:
                            vals.append(attn[-1, :, -1, :text_tokens.size(1)].float().mean(dim=0))
                    if vals:
                        last_text_attn = torch.stack(vals).mean(dim=0).numpy()

    # ── Optional debug video writers ──
    writer = None
    attn_writer = None
    spatial_feature_writer = None
    text_attn_writer = None
    video_path = None
    attn_video_path = None
    spatial_feature_video_path = None
    text_attn_video_path = None
    if (
        args.save_video
        or args.save_attn_video
        or bool(getattr(args, "save_spatial_feature_video", False))
        or bool(getattr(args, "save_text_attn_video", False))
    ):
        out_dir = Path(args.output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
    suite_tag = str(args.suite).replace("/", "_")
    if args.save_video:
        video_name = f"closed_loop_{suite_tag}_task{args.task_id:02d}_init{init_id}_seed{args.seed}.mp4"
        video_path = out_dir / video_name
        writer = imageio.get_writer(str(video_path), fps=args.fps, codec="libx264", quality=8)
        if not quiet:
            print(f"[video]      -> {video_path}")
    if args.save_attn_video:
        attn_video_name = f"closed_loop_{suite_tag}_task{args.task_id:02d}_init{init_id}_seed{args.seed}_attn.mp4"
        attn_video_path = out_dir / attn_video_name
        attn_writer = imageio.get_writer(str(attn_video_path), fps=args.fps, codec="libx264", quality=8)
        if not quiet:
            print(f"[attn-video] -> {attn_video_path}")
    if bool(getattr(args, "save_spatial_feature_video", False)):
        spatial_feature_video_name = f"closed_loop_{suite_tag}_task{args.task_id:02d}_init{init_id}_seed{args.seed}_spatial_feature.mp4"
        spatial_feature_video_path = out_dir / spatial_feature_video_name
        spatial_feature_writer = imageio.get_writer(str(spatial_feature_video_path), fps=args.fps, codec="libx264", quality=8)
        if not quiet:
            print(f"[spatial-feature-video] -> {spatial_feature_video_path}")
    if bool(getattr(args, "save_text_attn_video", False)):
        text_attn_video_name = f"closed_loop_{suite_tag}_task{args.task_id:02d}_init{init_id}_seed{args.seed}_text_attn.mp4"
        text_attn_video_path = out_dir / text_attn_video_name
        text_attn_writer = imageio.get_writer(str(text_attn_video_path), fps=args.fps, codec="libx264", quality=8)
        if not quiet:
            print(f"[text-attn-video] -> {text_attn_video_path}")
    if (
        not quiet
        and not args.save_video
        and not args.save_attn_video
        and not bool(getattr(args, "save_spatial_feature_video", False))
        and not bool(getattr(args, "save_text_attn_video", False))
    ):
        print("[video] disabled (use --save_video / --save_attn_video / --save_spatial_feature_video for debug output)")

    success = False
    plan_count = 0
    total_steps = 0
    video_errors = []

    def _short_instruction(max_chars=120):
        return goal_text if len(goal_text) <= max_chars else goal_text[:max_chars - 3] + "..."

    def _compose_frame(cur_av, cur_eh, plan_step, action, status):
        """Side-by-side frame for video: cur_agent | cur_eye, with text instruction in the status bar."""
        panels = [cur_av, cur_eh]
        labels = ["agentview", "eye_in_hand"]
        colors = [(80, 200, 255)] * 2
        labelled = [_label_frame(p, lab, col) for p, lab, col in zip(panels, labels, colors)]
        row = np.concatenate(labelled, axis=1)
        bar = np.zeros((42, row.shape[1], 3), dtype=np.uint8)
        try:
            from PIL import Image, ImageDraw
            pil = Image.fromarray(bar)
            d = ImageDraw.Draw(pil)
            d.text((4, 5), f"step={total_steps:03d}  plan={plan_count}/{plan_step}  {status}", fill=(255, 255, 255))
            d.text((4, 23), f"text: {_short_instruction()}", fill=(200, 220, 255))
            bar = np.array(pil)
        except Exception:
            pass
        return np.concatenate([row, bar], axis=0)

    def _compose_attn_frame(cur_av, cur_eh, attn_maps, status):
        """Attention video frame for current observations only; text is shown in the status bar."""
        if attn_maps is not None and len(attn_maps) >= 2:
            ov_av = _overlay_attn(cur_av, attn_maps[0])
            ov_eh = _overlay_attn(cur_eh, attn_maps[1])
        else:
            ov_av, ov_eh = cur_av.copy(), cur_eh.copy()
        top_panels = [
            _label_frame(ov_av, "attn: agent", (255, 200, 80)),
            _label_frame(ov_eh, "attn: eye", (255, 200, 80)),
        ]
        row = np.concatenate(top_panels, axis=1)
        bar = np.zeros((42, row.shape[1], 3), dtype=np.uint8)
        try:
            from PIL import Image as _PI, ImageDraw as _PID
            pil = _PI.fromarray(bar)
            d = _PID.Draw(pil)
            d.text((4, 5), f"step={total_steps:03d}  {status}", fill=(255, 255, 255))
            d.text((4, 23), f"text: {_short_instruction()}", fill=(200, 220, 255))
            bar = np.array(pil)
        except Exception:
            pass
        return np.concatenate([row, bar], axis=0)

    def _compose_spatial_feature_frame(cur_av, cur_eh, feature_maps, status):
        if feature_maps is not None and len(feature_maps) >= 2:
            seg_av = _render_spatial_feature_classes(
                feature_maps[0], cur_av.shape[:2], spatial_feature_palette,
            )
            seg_eh = _render_spatial_feature_classes(
                feature_maps[1], cur_eh.shape[:2], spatial_feature_palette,
            )
        else:
            seg_av = np.zeros_like(cur_av)
            seg_eh = np.zeros_like(cur_eh)
        rgb_row = np.concatenate([
            _label_frame(cur_av, "RGB: agent", (80, 200, 255)),
            _label_frame(cur_eh, "RGB: eye", (80, 200, 255)),
        ], axis=1)
        class_row = np.concatenate([
            _label_frame(seg_av, "DINO patch classes: agent", (120, 255, 120)),
            _label_frame(seg_eh, "DINO patch classes: eye", (120, 255, 120)),
        ], axis=1)
        frame = np.concatenate([rgb_row, class_row], axis=0)
        bar = np.zeros((42, frame.shape[1], 3), dtype=np.uint8)
        try:
            from PIL import Image as _PI, ImageDraw as _PID
            pil = _PI.fromarray(bar)
            d = _PID.Draw(pil)
            d.text((4, 5), f"step={total_steps:03d}  {status}", fill=(255, 255, 255))
            d.text(
                (4, 23),
                f"episode-local cosine K-means: {len(spatial_feature_palette)} fixed patch classes",
                fill=(190, 255, 190),
            )
            bar = np.array(pil)
        except Exception:
            pass
        return np.concatenate([frame, bar], axis=0)

    def _compose_text_attn_frame(cur_av, cur_eh, token_attn, status):
        row = np.concatenate([
            _label_frame(cur_av, "agentview", (80, 200, 255)),
            _label_frame(cur_eh, "eye_in_hand", (80, 200, 255)),
        ], axis=1)
        bar_h = 96
        bar = np.zeros((bar_h, row.shape[1], 3), dtype=np.uint8)
        try:
            from PIL import Image as _PI, ImageDraw as _PID
            pil = _PI.fromarray(bar)
            d = _PID.Draw(pil)
            d.text((4, 4), f"step={total_steps:03d}  {status}", fill=(255, 255, 255))
            labels = text_token_labels
            vals = np.asarray(token_attn if token_attn is not None else np.zeros(len(labels)), dtype=np.float32)
            vals = vals[:len(labels)]
            if vals.size < len(labels):
                vals = np.pad(vals, (0, len(labels) - vals.size))
            vals = vals / max(float(vals.max()), 1e-6)
            x = 4
            y = 26
            for label, val in zip(labels[:24], vals[:24]):
                width = max(16, min(70, 8 + len(label) * 7))
                color = int(40 + 215 * float(val))
                d.rectangle([x, y + 16, x + width, y + 28], fill=(color, 80, 255 - color // 2))
                d.text((x, y), str(label)[:10], fill=(220, 220, 220))
                x += width + 4
                if x > row.shape[1] - 80:
                    x = 4
                    y += 34
                    if y > bar_h - 30:
                        break
            bar = np.array(pil)
        except Exception:
            pass
        return np.concatenate([row, bar], axis=0)

    def _video_frame(frame):
        """Return a contiguous uint8 RGB frame padded to ffmpeg-friendly dimensions."""
        frame = np.asarray(frame)
        if frame.ndim == 2:
            frame = np.repeat(frame[..., None], 3, axis=-1)
        if frame.ndim != 3 or frame.shape[-1] not in (3, 4):
            raise ValueError(f"video frame must be HxWx3/4, got shape {tuple(frame.shape)}")
        if frame.shape[-1] == 4:
            frame = frame[..., :3]
        if frame.dtype != np.uint8:
            frame = np.clip(frame, 0, 255).astype(np.uint8)
        frame = np.ascontiguousarray(frame)
        h, w = frame.shape[:2]
        pad_h = (-h) % 16
        pad_w = (-w) % 16
        if pad_h or pad_w:
            frame = np.pad(frame, ((0, pad_h), (0, pad_w), (0, 0)), mode="constant")
        return frame

    def _safe_append_video(current_writer, frame, label, path):
        if current_writer is None:
            return None
        try:
            current_writer.append_data(_video_frame(frame))
            return current_writer
        except Exception as exc:
            video_errors.append(f"{label}: {exc!r}")
            if not quiet:
                print(f"[{label} warning] disabling writer for {path}: {exc!r}")
            try:
                current_writer.close()
            except Exception as close_exc:
                if not quiet:
                    print(f"[{label} warning] close after failure also failed: {close_exc!r}")
            return None

    def _safe_close_video(current_writer, label, path):
        if current_writer is None:
            return
        try:
            current_writer.close()
        except Exception as exc:
            video_errors.append(f"{label}.close: {exc!r}")
            if not quiet:
                print(f"[{label} warning] close failed for {path}: {exc!r}")

    if writer is not None:
        init_frame = _compose_frame(av, eh, 0, None, "INIT")
        writer = _safe_append_video(writer, init_frame, "video", video_path)
    if attn_writer is not None:
        init_attn_frame = _compose_attn_frame(av, eh, last_attn, "INIT")
        attn_writer = _safe_append_video(attn_writer, init_attn_frame, "attn-video", attn_video_path)
    if spatial_feature_writer is not None:
        init_spatial_feature_frame = _compose_spatial_feature_frame(av, eh, last_spatial_feature, "INIT")
        spatial_feature_writer = _safe_append_video(
            spatial_feature_writer,
            init_spatial_feature_frame,
            "spatial-feature-video",
            spatial_feature_video_path,
        )
    if text_attn_writer is not None:
        init_text_attn_frame = _compose_text_attn_frame(av, eh, last_text_attn, "INIT")
        text_attn_writer = _safe_append_video(text_attn_writer, init_text_attn_frame, "text-attn-video", text_attn_video_path)

    # ── Main closed-loop control loop ──
    while total_steps < episode_max_steps:
        plan_t0 = obs_ready_t
        with profiler.cpu("predict_chunk_wall"):
            rollout_act, policy_model_ms = _predict_action_chunk(args.chunk_size)
        plan_count += 1
        actions = rollout_act[0].float().cpu().numpy().astype("float32")
        action_ready_t = time.perf_counter()
        profiler.add("obs_to_action_wall", (action_ready_t - plan_t0) * 1000.0)
        profiler.add("policy_only_latency", last_encode_ms + policy_model_ms)

        K = min(actions.shape[0], max(1, int(args.chunk_size)))
        if args.verbose:
            print(
                f"[plan #{plan_count}] mode=text-kv-cache  "
                f"ctx_tokens={cached_tokens}  chunk={K}  "
                f"policy_gpu≈{last_encode_ms + policy_model_ms:.3f}ms"
            )

        for step_idx in range(K):
            action = actions[step_idx]
            action_adapter = _libero_osc_to_env_action
            a = action_adapter(
                action,
                reference_dt=predictor_reference_dt,
            )
            if args.binarize_gripper:
                a[-1] = np.sign(a[-1])
            with profiler.cpu("env_step"):
                obs, reward, done, info = env.step(a.tolist())
            obs_ready_t = time.perf_counter()
            total_steps += 1
            # Retain every native observation so any replanning phase is causal.
            av, eh = _push_obs(obs, total_steps)

            status = "RUN"
            if done:
                success = True
                status = f"SUCCESS (reward={reward:.2f})"
            if writer is not None:
                frame = _compose_frame(av, eh, step_idx + 1, a, status)
                with profiler.cpu("video_write"):
                    writer = _safe_append_video(writer, frame, "video", video_path)
            if attn_writer is not None:
                with profiler.cpu("attn_video_write"):
                    attn_frame = _compose_attn_frame(av, eh, last_attn, status)
                    attn_writer = _safe_append_video(attn_writer, attn_frame, "attn-video", attn_video_path)
            if spatial_feature_writer is not None:
                with profiler.cpu("spatial_feature_video_write"):
                    spatial_feature_frame = _compose_spatial_feature_frame(av, eh, last_spatial_feature, status)
                    spatial_feature_writer = _safe_append_video(
                        spatial_feature_writer,
                        spatial_feature_frame,
                        "spatial-feature-video",
                        spatial_feature_video_path,
                    )
            if text_attn_writer is not None:
                with profiler.cpu("text_attn_video_write"):
                    text_attn_frame = _compose_text_attn_frame(av, eh, last_text_attn, status)
                    text_attn_writer = _safe_append_video(text_attn_writer, text_attn_frame, "text-attn-video", text_attn_video_path)

            if total_steps >= episode_max_steps:
                break
            if success:
                break

        if success or total_steps >= episode_max_steps:
            break

    _safe_close_video(writer, "video", video_path)
    _safe_close_video(attn_writer, "attn-video", attn_video_path)
    _safe_close_video(spatial_feature_writer, "spatial-feature-video", spatial_feature_video_path)
    _safe_close_video(text_attn_writer, "text-attn-video", text_attn_video_path)
    if owns_env:
        env.close()
    profiler.report()

    if not quiet:
        print(
            f"[done] success={success}  steps={total_steps}  plans={plan_count}  "
            f"video={video_path}"
        )
    if video_errors and not quiet:
        print(f"[video warnings] {len(video_errors)} non-fatal video writer error(s)")
    if attn_video_path is not None and not quiet:
        print(f"[attn-video saved] {attn_video_path}")
    if spatial_feature_video_path is not None and not quiet:
        print(f"[spatial-feature-video saved] {spatial_feature_video_path}")
    return {
        "success": success,
        "steps": total_steps,
        "plans": plan_count,
        "video": str(video_path) if video_path is not None else None,
        "attn_video": str(attn_video_path) if attn_video_path is not None else None,
        "spatial_feature_video": str(spatial_feature_video_path) if spatial_feature_video_path is not None else None,
        "text_attn_video": str(text_attn_video_path) if text_attn_video_path is not None else None,
        "init_state_sha": init_state_sha,
        "set_agent_sha": set_agent_sha,
        "set_eye_sha": set_eye_sha,
        "warmup_agent_sha": warmup_agent_sha,
        "warmup_eye_sha": warmup_eye_sha,
    }


def build_parser():
    p = argparse.ArgumentParser()
    p.add_argument("--jam_ckpt", required=True)
    p.add_argument("--suite", default="libero_10")
    p.add_argument("--task_id", type=int, default=5)
    p.add_argument("--init_state_id", type=int, default=0)
    p.add_argument("--goal_text", type=str, default=None,
                   help="Literal text instruction. Overrides task/demo lookup.")
    p.add_argument("--max_steps", type=int, default=0,
                   help="<=0 uses FastWAM-style defaults: 400 for spatial/object/goal, 700 for libero_10/90.")
    p.add_argument("--context_frames", type=int, default=0, help="Real observation history length; 0 uses checkpoint default")
    p.add_argument("--chunk_size", type=int, default=None,
                   help="Actions to execute per plan; must be between 1 and plan_horizon.")
    p.add_argument("--plan_horizon", type=int, default=None,
                   help="Actions to plan; defaults to the checkpoint action horizon.")
    p.add_argument("--binarize_gripper", action="store_true",
                   help="FastWAM-style eval: execute sign(gripper) instead of the continuous gripper value.")
    p.add_argument("--amp", choices=["off", "bf16", "fp16"], default="off",
                   help="Mixed-precision inference mode for model forward passes.")
    p.add_argument("--profile", action="store_true",
                   help="Report latency for encoding, KV cache, action head, and environment steps.")
    p.add_argument("--save_video", action="store_true",
                   help="Debug path: save normal rollout video. Disabled by default for clean latency.")
    p.add_argument("--save_attn_video", action="store_true",
                   help="Debug path: extract ViT attention heatmaps and save attention video. Disabled by default.")
    p.add_argument("--save_spatial_feature_video", action="store_true",
                   help="Debug path: save unsupervised DINO categorical patch-map video. Disabled by default.")
    p.add_argument("--spatial_feature_clusters", type=int, default=8,
                   help="Number of episode-local unsupervised DINO patch clusters.")
    p.add_argument("--save_text_attn_video", action="store_true",
                   help="Debug path: save token-level WAM text cross-attention bar video. Disabled by default.")
    p.add_argument("--warmup_steps", type=int, default=30,
                   help="Null-action warmup after env reset; FastWAM official eval uses 30 wait steps.")
    p.add_argument("--cam_size", type=int, default=256)
    p.add_argument("--img_size", type=int, default=None)
    p.add_argument("--fps", type=int, default=20)
    p.add_argument("--control_fps", type=float, default=None,
                   help="LIBERO control frequency. Kept separate from --fps, which only controls saved video playback.")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda")
    p.add_argument("--output_dir", default=None,
                   help="Directory for closed-loop videos. Defaults to <jam_ckpt parent>/closed_loop")
    p.add_argument("--num_episodes", type=int, default=1)
    p.add_argument("--verbose", action="store_true")
    p.add_argument("--use_ema", action="store_true")
    p.add_argument("--source_name", default=None)
    p.add_argument("--source_root", default=None)
    p.add_argument("--tasks_per_gpu", "--workers_per_gpu", type=int, default=4)
    p.add_argument("--trace", action="store_true")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--overwrite_output", action="store_true")
    return p


def main():
    """The historical command line now uses the shared RoboScope evaluator."""
    args = build_parser().parse_args()
    from eval.libero import eval_manager
    options = eval_manager.build_parser().parse_args(['--jam_ckpt', args.jam_ckpt])
    for key, value in vars(args).items():
        if hasattr(options, key):
            setattr(options, key, value)
    options.suites, options.task_ids = args.suite, str(args.task_id)
    options.start_trial, options.num_trials = args.init_state_id, args.num_episodes
    options.eval_devices = 'cuda:0' if args.device == 'cuda' else args.device
    return eval_manager.run_manager(options)


if __name__ == "__main__":
    main()
