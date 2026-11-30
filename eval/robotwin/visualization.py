"""Optional streaming RoboTwin diagnostics; never an input to the controller."""
from pathlib import Path
import json

import numpy as np
from PIL import Image, ImageDraw
import torch

from jam.diagnostics import decode_state_latents, forecast_policy_latents
from jam.diagnostics import forecast_world_from_policy_actions
from .runtime import ThreeViewVideoWriter


VIEW_NAMES = ('Head', 'Left wrist', 'Right wrist')


def _grid(columns, titles, *, caption):
    size, width, row_height = 128, 164, 150
    canvas = Image.new('RGB', (width * len(columns), 52 + row_height * len(VIEW_NAMES)), 'white')
    draw = ImageDraw.Draw(canvas)
    draw.text((6, 5), caption, fill='black')
    for column, (images, title) in enumerate(zip(columns, titles)):
        draw.text((column * width + 6, 29), title, fill='black')
        for view, name in enumerate(VIEW_NAMES):
            value = np.asarray(images[view])
            pixels = np.clip(value.transpose(1, 2, 0) * 255, 0, 255).astype(np.uint8)
            top = 52 + view * row_height
            tile = Image.fromarray(pixels).resize((size, size), Image.Resampling.BILINEAR)
            canvas.paste(tile, (column * width + 6, top))
            draw.text((column * width + 6, top + size + 2), name, fill='black')
    return np.asarray(canvas)


def compose_prediction_frame(current, reconstruction, futures, *, horizon_seconds, step,
                             anchor_step=None, cycle_futures=None):
    anchor_step = step if anchor_step is None else anchor_step
    cycle_futures = [] if cycle_futures is None else list(cycle_futures)
    return _grid([current, reconstruction, *futures, *cycle_futures],
                 ['Observed RGB', 'Observed z decode'] + [
                     f'Policy +{(i+1)*horizon_seconds:.2f}s' for i in range(len(futures))] + [
                     f'Action-World +{(i+1)*horizon_seconds:.2f}s' for i in range(len(cycle_futures))],
                 caption=f'Real step {step} | forecast origin {anchor_step} | recursive after first step')


def compose_attention_frame(current, maps, *, step):
    overlays = []
    for image, heat in zip(current, maps):
        heat = np.asarray(heat)
        heat = (heat - heat.min()) / max(float(np.ptp(heat)), 1e-8)
        resized = Image.fromarray((heat * 255).astype(np.uint8)).resize(
            (image.shape[-1], image.shape[-2]), Image.Resampling.BILINEAR)
        strength = np.asarray(resized).astype(np.float32)[None] / 255 * .65
        # A single warm colour keeps objects visible below the attention map.
        overlays.append(image * (1 - strength) + np.array([1., .25, .05])[:, None, None] * strength)
    return _grid([current, overlays], ['Observed RGB', 'Encoder CLS attention'],
                 caption=f'Real step {step} | per-frame contrast | attention is not causal importance')


class RoboTwinDiagnosticVideo:
    """Capture real observations at native FPS, with forecasts at replan time."""

    def __init__(self, prefix, *, fps, attention=False, prediction=False):
        prefix = Path(prefix)
        self.attention = attention
        self.prediction = prediction
        self.writers = {
            name: ThreeViewVideoWriter(prefix.with_name(prefix.name + f'_{name}.mp4'), fps=fps)
            for name, enabled in [('attention', attention), ('prediction', prediction)] if enabled
        }
        self.trace = (prefix.with_name(prefix.name + '_prediction.jsonl').open('w')
                      if prediction else None)
        self.current = self.reconstruction = self.futures = None
        self.anchor_step = None
        self.pending = {}

    @property
    def paths(self):
        return {name + '_video': str(writer.path) for name, writer in self.writers.items()}

    def observe(self, policy, images, maps=None):
        mean = images.new_tensor([.485, .456, .406]).view(1, 1, 1, 3, 1, 1)
        std = images.new_tensor([.229, .224, .225]).view(1, 1, 1, 3, 1, 1)
        self.current = (images * std + mean)[0, 0].float().cpu().numpy()
        if self.attention:
            self.writers['attention'].append(compose_attention_frame(
                self.current, maps, step=policy.history.current_step))
        if self.prediction:
            current_step = policy.history.current_step
            actual = policy.history.embeddings[-1]
            for future_step in sorted(key for key in self.pending if key <= current_step):
                forecasts = self.pending.pop(future_step)
                if future_step != current_step:
                    continue
                for origin, text, world in forecasts:
                    energy = (actual - origin).float().norm().clamp_min(1e-8)
                    self.trace.write(json.dumps(dict(
                        event="future_match", step=current_step,
                        text_relative_l2=float((text-actual).float().norm()/energy),
                        world_relative_l2=(None if world is None else float((world-actual).float().norm()/energy)),
                        target_delta_l2=float(energy))) + '\n')
                self.trace.flush()
            self.reconstruction = decode_state_latents(
                policy.model.rgb_readout, policy.history.embeddings[-1])[0, 0].float().cpu().numpy()
            if self.futures is not None:
                self._write_prediction(policy)

    def forecast(self, policy, first_prediction, action):
        if not self.prediction:
            return
        states, deltas = forecast_policy_latents(
            policy.model.predictor, policy.history, text_tokens=policy.text_tokens,
            text_mask=policy.text_mask, horizon=policy.settings.policy_horizon,
            steps=3, first_prediction=first_prediction)
        cycle_steps = 3
        cycle_states, cycle_actions = forecast_world_from_policy_actions(
            policy.model, policy.history, policy.settings, text_tokens=policy.text_tokens,
            text_mask=policy.text_mask, steps=cycle_steps, first_prediction=first_prediction,
            first_action=action, **policy._action_history_inputs())
        self.futures = decode_state_latents(policy.model.rgb_readout, states)[0].float().cpu().numpy()
        self.cycle_futures = decode_state_latents(policy.model.rgb_readout, cycle_states)[0].float().cpu().numpy()
        self.anchor_step = policy.history.current_step
        self.horizon_seconds = policy.settings.policy_horizon * policy.settings.native_dt
        origin = policy.history.embeddings[-1].detach()
        for index in range(states.size(1)):
            future_step = self.anchor_step + (index + 1) * policy.settings.policy_horizon
            self.pending.setdefault(future_step, []).append((
                origin, states[:, index:index+1].detach(),
                cycle_states[:, index:index+1].detach() if index < cycle_steps else None))
        self.trace.write(json.dumps(dict(
            event="forecast", step=self.anchor_step, horizon_seconds=self.horizon_seconds,
            forecast_steps=[self.anchor_step + (i + 1) * policy.settings.policy_horizon for i in range(3)],
            latent_delta_l2=deltas.float().norm(dim=-1)[0].cpu().tolist(),
            text_world_latent_l2=(states[:, :cycle_steps]-cycle_states).float().norm(dim=-1)[0].cpu().tolist(),
            raw_native_ee_action=action.detach().float().cpu()[0].tolist(),
            cycle_native_ee_actions=cycle_actions.detach().float().cpu()[0].tolist(),
        )) + '\n')
        self.trace.flush()
        # Observation zero precedes the first policy prediction.
        if self.writers['prediction'].frame_count == 0:
            self._write_prediction(policy)

    def _write_prediction(self, policy):
        self.writers['prediction'].append(compose_prediction_frame(
            self.current, self.reconstruction, self.futures,
            horizon_seconds=self.horizon_seconds, step=policy.history.current_step,
            anchor_step=self.anchor_step, cycle_futures=self.cycle_futures))

    def close(self):
        for writer in self.writers.values():
            writer.close()
        if self.trace is not None:
            self.trace.close()
