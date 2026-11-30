"""Optional videos written by the owning episode's inference session."""
from pathlib import Path

import numpy as np

if __package__:
    from .roboscope_common import video_paths
else:
    from roboscope_common import video_paths


class VideoDiagnostics:
    def __init__(self, owner, context):
        import imageio.v2 as imageio
        self.owner, self.writers = owner, {}
        item = dict(suite=context.metadata['suite'], task_id=context.metadata['task_id'],
                    trial_id=context.metadata['trial_id'])
        self.paths = video_paths(owner.options, item)
        self.text_enabled = bool(owner.options.get('save_text_attn_video'))
        self.classifier, self.text_attention = None, None
        self.labels = owner.native._text_token_labels(owner.model, context.metadata['instruction']) if self.text_enabled else []
        self.palette = owner.native._spatial_feature_palette(int(owner.options.get('spatial_feature_clusters', 8)))
        for name, path in self.paths.items():
            if path:
                Path(path).parent.mkdir(parents=True, exist_ok=True)
                self.writers[name] = imageio.get_writer(path, fps=owner.options.get('fps', 20) / owner.capture,
                                                       codec='libx264', quality=8)

    def begin_plan(self):
        if self.text_enabled:
            self.owner.model.predictor._capture_text_attention = True
            self.owner.model.predictor._captured_text_attention = []

    def end_plan(self, token_count):
        if not self.text_enabled:
            return
        predictor = self.owner.model.predictor
        predictor._capture_text_attention = False
        values = [value[-1, :, -1, :token_count].float().mean(0)
                  for value in getattr(predictor, '_captured_text_attention', []) if value.numel()]
        if values:
            self.text_attention = self.owner.torch.stack(values).mean(0).cpu().numpy()

    def append(self, frames, inputs):
        owner, native = self.owner, self.owner.native
        pixels = [np.ascontiguousarray(value) for value in frames]
        rgb = np.concatenate(pixels, axis=1)
        results = {'video': rgb}
        if 'attn_video' in self.writers:
            maps = native._extract_attn_heatmaps(owner.model.vision_backbone, inputs.float().reshape(2, *inputs.shape[-3:]))
            results['attn_video'] = (np.concatenate([native._overlay_attn(frame, grid)
                for frame, grid in zip(pixels, maps)], axis=1) if maps is not None else rgb)
        if 'spatial_feature_video' in self.writers:
            extracted = native._extract_patch_tokens_for_feature_vis(owner.model.vision_backbone,
                                                                inputs.float().reshape(2, *inputs.shape[-3:]))
            patch = extracted[0] if extracted is not None else None
            if patch is not None and self.classifier is None:
                self.classifier = native._init_unsupervised_spatial_feature_prototypes(
                    patch, num_clusters=int(owner.options.get('spatial_feature_clusters', 8)), seed=0)
                self.palette = native._spatial_feature_palette(self.classifier.out_features)
            classes = native._assign_spatial_feature_classes(patch, self.classifier) if patch is not None else None
            maps = ([native._render_spatial_feature_classes(value, frame.shape[:2], self.palette)
                    for frame, value in zip(pixels, classes)] if classes is not None
                    else [np.zeros_like(frame) for frame in pixels])
            results['spatial_feature_video'] = np.concatenate([rgb, np.concatenate(maps, axis=1)], axis=0)
        if 'text_attn_video' in self.writers:
            from PIL import Image, ImageDraw
            panel = Image.new('RGB', (rgb.shape[1], 112), color=(0, 0, 0))
            draw = ImageDraw.Draw(panel)
            scores = np.asarray(self.text_attention if self.text_attention is not None else np.zeros(len(self.labels)))
            scores = scores / max(float(scores.max()) if scores.size else 0., 1e-6)
            x, y = 4, 4
            for label, value in zip(self.labels[:24], scores[:24]):
                width = max(20, min(72, 8 + len(label) * 7))
                if x + width > rgb.shape[1]:
                    x, y = 4, y + 34
                if y > 76:
                    break
                draw.text((x, y), str(label)[:10], fill='white')
                draw.rectangle((x, y + 16, x + width, y + 24), fill=(int(40 + 215 * value), 80, 150))
                x += width + 4
            results['text_attn_video'] = np.concatenate([rgb, np.asarray(panel)], axis=0)
        for name, writer in self.writers.items():
            frame = np.asarray(results[name], dtype=np.uint8)
            height, width = frame.shape[:2]
            frame = np.pad(frame, ((0, -height % 16), (0, -width % 16), (0, 0)))
            writer.append_data(np.ascontiguousarray(frame))

    def close(self):
        for writer in self.writers.values():
            writer.close()
        self.writers.clear()
