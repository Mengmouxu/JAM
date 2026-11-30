"""Shared image packing and evaluator preprocessing."""

import numpy as np
import torch
import torch.nn.functional as F

_IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
_IMAGENET_STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
_IMAGENET_MEAN_UINT8 = np.rint(np.array([0.485, 0.456, 0.406]) * 255.0).astype(np.uint8)


def _resize_uint8_frames(imgs, img_size):
    """Resize uint8 NHWC frames while keeping them uint8 for disk caching."""
    imgs = np.asarray(imgs, dtype=np.uint8)
    if imgs.shape[1] == img_size and imgs.shape[2] == img_size:
        return np.ascontiguousarray(imgs)
    from PIL import Image

    resized = np.empty((imgs.shape[0], img_size, img_size, 3), dtype=np.uint8)
    for idx, frame in enumerate(imgs):
        resized[idx] = np.asarray(
            Image.fromarray(frame).resize((img_size, img_size), resample=Image.BILINEAR),
            dtype=np.uint8,
        )
    return resized


def _letterbox_uint8_frames(imgs, img_size):
    """Aspect-preserving resize with ImageNet-mean padding."""
    imgs = np.asarray(imgs, dtype=np.uint8)
    if imgs.ndim != 4 or imgs.shape[-1] != 3:
        raise ValueError(f"Expected uint8 NHWC frames, got {imgs.shape}")
    source_h, source_w = imgs.shape[1:3]
    if source_h <= 0 or source_w <= 0:
        raise ValueError(f"Frame dimensions must be positive, got {(source_h, source_w)}")
    img_size = int(img_size)
    if img_size <= 0:
        raise ValueError(f"img_size must be positive, got {img_size}")

    scale = min(img_size / source_h, img_size / source_w)
    resized_h = min(img_size, max(1, int(round(source_h * scale))))
    resized_w = min(img_size, max(1, int(round(source_w * scale))))
    from PIL import Image

    output = np.empty(
        (imgs.shape[0], img_size, img_size, 3), dtype=np.uint8,
    )
    output[...] = _IMAGENET_MEAN_UINT8
    top = (img_size - resized_h) // 2
    left = (img_size - resized_w) // 2
    for idx, frame in enumerate(imgs):
        resized = np.asarray(
            Image.fromarray(frame).resize(
                (resized_w, resized_h), resample=Image.BILINEAR,
            ),
            dtype=np.uint8,
        )
        output[idx, top:top + resized_h, left:left + resized_w] = resized
    return np.ascontiguousarray(output)


def preprocess_images(imgs, img_size, *, preserve_aspect_ratio=False):
    """(T, H, W, 3) uint8 numpy -> (T, 3, img_size, img_size) float, ImageNet-normed."""
    # Preserve the original LIBERO evaluation filter and floating-point pixels.
    # RoboTwin's aspect-preserving uint8 letterbox stays unchanged.
    if preserve_aspect_ratio:
        imgs = _letterbox_uint8_frames(imgs, img_size)
    imgs = np.ascontiguousarray(imgs)
    x = torch.from_numpy(imgs).permute(0, 3, 1, 2).to(dtype=torch.float32) / 255.0
    x = (x - _IMAGENET_MEAN) / _IMAGENET_STD
    if x.shape[-1] != img_size or x.shape[-2] != img_size:
        x = F.interpolate(x, size=(img_size, img_size), mode="bilinear", align_corners=False)
    return x


def _pack_uint8_images(imgs, img_size, *, preserve_aspect_ratio=False):
    """Pack uint8 NHWC frames as contiguous NCHW without normalizing on CPU."""
    if preserve_aspect_ratio:
        imgs = _letterbox_uint8_frames(imgs, img_size)
    else:
        imgs = _resize_uint8_frames(imgs, img_size)
    nchw = np.ascontiguousarray(imgs.transpose(0, 3, 1, 2))
    return torch.from_numpy(nchw)
