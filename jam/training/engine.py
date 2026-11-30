"""One joint backward, one step per disjoint optimizer, one schedule per batch."""

from contextlib import nullcontext
from pathlib import Path

import lightning as pl
import torch

from ..checkpoint import ACTION_PREFIX_VERSION, FORMAT_VERSION, validate_prefix_contract
from ..config import resolved_config, validate_transition_loss, validate_resume_config
from ..factory import build_distribution_regularizer
from .losses import compute_losses, embedding_gradient_metrics, prepare_images
from .metrics import TrainingMetricAccumulator
from .runtime import compile_encoder_blocks, compile_trainable_blocks, transfer_training_batch
from .optim import (
    build_optimizers,
    clip_gradients,
    set_encoder_mode,
    set_encoder_trainability,
)


class TrainableParameterEMA:
    """Keep trainable shadows beside the model; copy full state only on save.

    Frozen weights and running buffers are taken from the current model when
    exporting. They need neither shadow storage nor per-step host transfers.
    """

    def __init__(self, model, initial_state=None):
        self.parameters = {
            name: parameter
            for name, parameter in model.named_parameters(remove_duplicate=False)
            if parameter.requires_grad and parameter.is_floating_point()
        }
        self.state = {}
        groups = {}
        for name, parameter in self.parameters.items():
            value = parameter if initial_state is None else initial_state.get(name)
            if value is None or value.shape != parameter.shape:
                raise ValueError(f"resume EMA is missing or has incompatible parameter {name}")
            shadow = value.detach().to(device=parameter.device, dtype=parameter.dtype).clone()
            self.state[name] = shadow
            pair = groups.setdefault((parameter.device, parameter.dtype), ([], []))
            pair[0].append(shadow)
            pair[1].append(parameter.detach())
        self.groups = list(groups.values())

    @torch.no_grad()
    def update(self, decay):
        for shadows, parameters in self.groups:
            torch._foreach_lerp_(shadows, parameters, 1 - decay)

    def checkpoint_state(self, model):
        return {
            name: self.state.get(name, value).detach().to(device="cpu", copy=True)
            for name, value in model.state_dict().items()
        }


def logged_metrics(metrics, *, detailed=False):
    if detailed:
        return metrics
    names = {
        "loss/total",
        "loss/optimization_total",
        "action/continuous_loss",
        "action/gripper_loss",
        "action_head/mae6",
        "action_head/position_mae_mm",
        "action_head/rotation_deg",
        "action_head/gripper_error",
        "transition/world_relative_rmse",
        "transition/policy_relative_rmse",
    }
    return {
        key: value
        for key, value in metrics.items()
        if key in names
        or key.startswith(("loss_weighted/", "reconstruction/", "observer/", "pose/", "history/", "future_delta/"))
    }


def save_reconstruction_panel(panels, path):
    """Fixed display scales across epochs; no per-frame contrast normalization."""
    from PIL import Image, ImageDraw

    count, views = panels["z"]["target"].shape[:2]
    if not count:
        return
    width, height = 144, 150
    canvas = Image.new("RGB", (4 * width, 28 + count * views * height), "white")
    draw = ImageDraw.Draw(canvas)
    for column, title in enumerate(
        ("Current image", "z reconstruction", "Diff GT (gain=4)", "d reconstruction")
    ):
        draw.text((column * width + 4, 8), title, fill="black")
    for pair in range(count):
        for view in range(views):
            row = pair * views + view
            for column, (kind, source) in enumerate(
                (
                    ("z", "target"),
                    ("z", "prediction"),
                    ("d", "target"),
                    ("d", "prediction"),
                )
            ):
                value = panels[kind][source][pair, view].float()
                value = value if kind == "z" else 0.5 + 4 * value
                pixels = (value.clamp(0, 1).permute(1, 2, 0) * 255).byte().numpy()
                tile = Image.fromarray(pixels).resize((128, 128))
                top = 28 + row * height
                canvas.paste(tile, (column * width + 4, top))
                draw.text(
                    (column * width + 4, top + 130),
                    f"Pair {pair}, view {view}",
                    fill="black",
                )
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(path)


class JAMTrainingModule(pl.LightningModule):
    def __init__(self, model, cfg):
        super().__init__()
        validate_transition_loss(cfg.get("transition_loss"))
        self.model = model
        self.cfg = cfg
        self.distribution_regularizer = build_distribution_regularizer(cfg.distribution_regularizer, cfg.model.embed_dim)
        set_encoder_trainability(model.vision_backbone, cfg.vision_backbone.finetune_last_layers)
        if cfg.get("train", {}).get("compile_encoder", False):
            compile_encoder_blocks(model.vision_backbone)
        if cfg.get('train', {}).get('compile_predictor_action_head', False):
            compile_trainable_blocks(model)
        self.automatic_optimization = False
        self.optimizer_names = []
        self.ema_state = None
        self._ema = None
        self._reconstruction_samples = {}
        self._train_reconstruction = None
        self._training_metrics = TrainingMetricAccumulator()

    def _logged_metrics(self, metrics):
        return logged_metrics(
            metrics, detailed=self.cfg.logging.get("detailed_metrics", False)
        )

    @property
    def train_step(self):
        return self.global_step // max(1, len(self.optimizer_names))

    def transfer_batch_to_device(self, batch, device, dataloader_idx):
        return transfer_training_batch(batch, device)

    def configure_optimizers(self):
        self.optimizer_names, optimizers, schedulers = build_optimizers(
            self.model, self.cfg
        )
        return optimizers, [
            {"scheduler": item, "interval": "step", "name": name}
            for name, item in zip(self.optimizer_names, schedulers)
        ]

    def forward(self, batch):
        cfg = self.cfg
        frozen = (
            self.train_step < cfg.train.freeze_encoder_steps
            or cfg.vision_backbone.finetune_last_layers == 0
        )
        images = prepare_images(batch)
        valid = batch["seq_valid_mask"].bool()
        self.model.aggregator.train(self.training)
        if frozen:
            self.model.vision_backbone.eval()
            dtype = (
                torch.bfloat16 if "bf16" in str(cfg.train.precision) else torch.float16
            )
            amp = (
                torch.autocast("cuda", dtype=dtype)
                if images.is_cuda and "16" in str(cfg.train.precision)
                else nullcontext()
            )
            with torch.no_grad(), amp:
                tokens = self.model.encode_spatial_only(
                    images, cfg.vision_backbone.microbatch_size, valid
                )
        else:
            set_encoder_mode(
                self.model.vision_backbone, cfg.vision_backbone.finetune_last_layers, self.training
            )
            tokens = self.model.encode_spatial_only(
                images, cfg.vision_backbone.microbatch_size, valid
            )
        z = self.model.aggregate_tokens(tokens, valid, batch.get("camera_role_ids"))
        return compute_losses(
            self.model,
            z,
            batch,
            self.distribution_regularizer,
            cfg,
            training=self.training,
            encoder_frozen=frozen,
        )

    def training_step(self, batch, batch_idx):
        optimizers = self.optimizers()
        optimizers = (
            list(optimizers) if isinstance(optimizers, (list, tuple)) else [optimizers]
        )
        for optimizer in optimizers:
            optimizer.zero_grad(set_to_none=True)
        result = self(batch)
        interval = self.cfg.logging.get("gradient_every_n_steps", 0)
        if interval and self.train_step % interval == 0:
            objectives = {
                key: result["weighted"][key]
                for key in (
                    "world_transition",
                    "policy_transition",
                    "action",
                    "motion_alignment",
                    "state_visreg",
                )
            }
            objectives.update({key: result["weighted"][key] for key in
                               ("action_integral", "ee_position", "current_pose") if key in result["weighted"]})
            gradients = embedding_gradient_metrics(objectives, result["embedding"])
            self.log_dict(gradients, on_step=True)
            if "diff_embedding" in result:
                diff_objectives = {
                    key: result["weighted"][key] for key in ("motion_alignment", "difference_visreg")
                }
                diff_gradients = embedding_gradient_metrics(
                    diff_objectives, result["diff_embedding"]
                )
                self.log_dict(
                    {
                        key.replace("grad_z/", "grad_d/"): value
                        for key, value in diff_gradients.items()
                    },
                    on_step=True,
                )
        self.manual_backward(result["loss"])
        clip_gradients(self.model, self.cfg)
        for optimizer in optimizers:
            optimizer.step()
        schedulers = self.lr_schedulers()
        for scheduler in (
            schedulers if isinstance(schedulers, (list, tuple)) else [schedulers]
        ):
            scheduler.step()
        self._update_ema()
        metrics = self._logged_metrics(result["metrics"])
        self._training_metrics.update(metrics, batch_size=len(batch["seq"]))
        log_interval = self.cfg.logging.get("every_n_steps", 50)
        if (self.train_step % log_interval == 0
                or batch_idx + 1 == self.trainer.num_training_batches):
            means = self._training_metrics.pop_window()
            self.log_dict(
                {f"fit/{key}": value for key, value in means.items()},
                on_step=True,
                on_epoch=False,
            )
            for name, optimizer in zip(self.optimizer_names, optimizers):
                self.log(f"lr/{name}", optimizer.param_groups[0]["lr"], on_step=True)
        self._capture_train_reconstruction(result, batch_idx)
        return result["loss"].detach()

    def _reconstruction_due(self):
        interval = self.cfg.logging.get("reconstruction_every_n_epochs", 0)
        return bool(
            interval
            and (self.current_epoch + 1) % interval == 0
            and self.global_rank == 0
        )

    def _capture_train_reconstruction(self, result, batch_idx):
        """Prefer epoch-end outputs; keep the first valid batch as a fallback."""
        if not self._reconstruction_due():
            return
        if (self._train_reconstruction is None
                or batch_idx + 1 == self.trainer.num_training_batches):
            panels = self._capture_reconstruction(result)
            if panels is not None:
                self._train_reconstruction = panels

    @staticmethod
    def _capture_reconstruction(result):
        panels = result.get("reconstruction")
        if not panels or panels["z"]["target"].shape[0] == 0:
            return None
        return {
            kind: {name: value.detach().float().cpu() for name, value in outputs.items()}
            for kind, outputs in panels.items()
        }

    def _write_reconstruction(self, panels, split):
        path = (
            Path(self.cfg.output_dir)
            / "reconstructions"
            / f"epoch_{self.current_epoch + 1:04d}_{split}.png"
        )
        save_reconstruction_panel(panels, path)
        if path.exists():
            for logger in self.trainer.loggers:
                if hasattr(logger, "log_image"):
                    logger.log_image(
                        key=f"reconstruction/{split}",
                        images=[str(path)],
                        step=self.global_step,
                    )

    def on_validation_epoch_start(self):
        self._reconstruction_samples = {}

    def validation_step(self, batch, batch_idx, dataloader_idx=0):
        result = self(batch)
        if (self._reconstruction_due()
                and dataloader_idx not in self._reconstruction_samples):
            panels = self._capture_reconstruction(result)
            if panels is not None:
                self._reconstruction_samples[dataloader_idx] = panels
        if dataloader_idx == 0:
            self.log_dict(
                {
                    f"val/{key}": value
                    for key, value in self._logged_metrics(result["metrics"]).items()
                },
                on_step=False,
                on_epoch=True,
                sync_dist=True,
                batch_size=len(batch["seq"]),
                add_dataloader_idx=False,
            )
        return result["loss"]

    def on_validation_epoch_end(self):
        if self._reconstruction_due():
            for index, panels in self._reconstruction_samples.items():
                split = "validation" if index == 0 else "train"
                self._write_reconstruction(panels, split)

    def on_train_epoch_start(self):
        self._train_reconstruction = None
        self._training_metrics.reset()
        loader = self.trainer.train_dataloader
        loader.batch_sampler.set_epoch(self.current_epoch)
        loader.dataset.set_epoch(self.current_epoch)

    def on_train_epoch_end(self):
        means, weight = self._training_metrics.epoch_mean()
        if weight:
            self.log_dict(
                {f"fit_epoch/{key}": value for key, value in means.items()},
                on_step=False,
                on_epoch=True,
                sync_dist=True,
                batch_size=weight,
            )
        if self._reconstruction_due() and self._train_reconstruction is not None:
            self._write_reconstruction(self._train_reconstruction, "train")
        self._train_reconstruction = None

    @torch.no_grad()
    def _update_ema(self):
        if self.cfg.ema.decay is None or self.global_rank != 0:
            return
        if self._ema is None:
            initial_state = self.ema_state
            self._ema = TrainableParameterEMA(self.model, initial_state)
            self.ema_state = self._ema.state
            if initial_state is None:
                return
        self._ema.update(self.cfg.ema.decay)

    def on_save_checkpoint(self, checkpoint):
        ema = self._ema
        if ema is None and self.ema_state is not None:
            ema = TrainableParameterEMA(self.model, self.ema_state)
        checkpoint.update(
            jam_format_version=FORMAT_VERSION,
            jam_action_prefix_version=(ACTION_PREFIX_VERSION
                if self.cfg.data.adapter == 'robotwin' else None),
            jam_config=resolved_config(self.cfg),
            jam_ema_state=ema.checkpoint_state(self.model) if ema is not None else None,
            jam_action_stats_metadata=dict(
                getattr(self.model, "action_stats_metadata", {})
            ),
        )

    def on_load_checkpoint(self, checkpoint):
        if checkpoint.get("jam_format_version") != FORMAT_VERSION:
            raise ValueError("cannot resume a pre-release checkpoint")
        if "jam_config" not in checkpoint:
            raise ValueError("release checkpoint is missing jam_config")
        validate_resume_config(self.cfg, checkpoint["jam_config"])
        validate_prefix_contract(checkpoint, self.cfg)
        mode = self.cfg.action_head.normalization.get("mode", "minmax")
        current_meta = dict(getattr(self.model, "action_stats_metadata", {}))
        saved_meta = checkpoint.get("jam_action_stats_metadata")
        if mode in {"mean_std", "quantile"} and not saved_meta:
            raise ValueError(
                "mean_std resume checkpoint is missing action statistics metadata"
            )
        if saved_meta is not None and current_meta != saved_meta:
            raise ValueError(
                "resume action statistics or gripper transform differs from checkpoint"
            )
        state = checkpoint.get("state_dict", {})
        current_state = (
            self.model.state_dict() if hasattr(self.model, "state_dict") else {}
        )
        for key in ("action_min", "action_max") + (
            ("action_center", "action_scale")
            if mode in {"mean_std", "quantile"}
            else ()
        ):
            current = current_state.get("action_head." + key)
            saved = state.get("model.action_head." + key)
            if current is None or saved is None:
                if mode in {"mean_std", "quantile"} and hasattr(
                    self.model, "state_dict"
                ):
                    raise ValueError(f"resume action transform is missing {key}")
                continue
            if not torch.equal(current.detach().cpu(), saved.detach().cpu()):
                raise ValueError(
                    f"resume action transform {key} differs from checkpoint"
                )
        self.ema_state = checkpoint.get("jam_ema_state") if self.global_rank == 0 else None
        self._ema = None
