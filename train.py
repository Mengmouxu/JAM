"""Train JAM. Example: python train.py --config-name=libero."""
from pathlib import Path
import hydra
import lightning as pl
from lightning.pytorch.callbacks import ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger, WandbLogger
from lightning.pytorch.strategies import DDPStrategy
from omegaconf import OmegaConf
import torch

from jam.config import resolved_config, validate_config
from jam.factory import build_model
from jam.training.checkpoint_io import LocalCheckpointIO
from jam.training.data import build_loaders, distributed_process_info
from jam.training.engine import JAMTrainingModule
from jam.training.runtime import configure_training_runtime


def remove_stable_pretraining_callbacks(trainer):
    """Keep JAM and Lightning callbacks; ignore unrelated installed defaults."""
    trainer.callbacks = [
        callback for callback in trainer.callbacks
        if not callback.__class__.__module__.startswith("stable_pretraining.")
    ]


@hydra.main(version_base=None, config_path="configs", config_name="libero")
def main(cfg):
    validate_config(cfg)
    configure_training_runtime(cfg)
    pl.seed_everything(cfg.seed, workers=True)
    output = Path(cfg.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    train_loader, val_loader, stats = build_loaders(cfg)
    model = build_model(cfg, stats)
    module = JAMTrainingModule(model, cfg)
    rank, _ = distributed_process_info(cfg.train.devices)
    if rank == 0:
        train_episodes = sum(len(adapter.episodes) for adapter in train_loader.dataset.adapters.values())
        validation_episodes = (
            sum(len(adapter.episodes) for adapter in val_loader.dataset.adapters.values())
            if val_loader is not None else 0
        )
        print(
            f"data: validation_enabled={cfg.data.get('validation_enabled', True)} "
            f"train_episodes={train_episodes} validation_episodes={validation_episodes}"
        )
        OmegaConf.save(OmegaConf.create(resolved_config(cfg)), output / "config.yaml")
        for name in ("vision_backbone", "aggregator", "predictor", "instruction_conditioner", "action_head", "motion_alignment_mlp", "rgb_readout"):
            part = getattr(model, name, None)
            if part is None:
                continue
            total = sum(p.numel() for p in part.parameters())
            trainable = sum(p.numel() for p in part.parameters() if p.requires_grad)
            print(f"{name}: {total:,} total / {trainable:,} trainable")
    checkpoint = ModelCheckpoint(dirpath=output, filename="jam_epoch_{epoch:04d}",
        every_n_epochs=cfg.train.checkpoint_every, save_top_k=-1, save_last=True,
        auto_insert_metric_name=False)
    loggers = [CSVLogger(output, name="metrics")] if rank == 0 else []
    if rank == 0 and cfg.logging.wandb_project:
        loggers.append(WandbLogger(project=cfg.logging.wandb_project, save_dir=output,
            id=cfg.logging.wandb_run_id, resume="allow" if cfg.logging.wandb_run_id else None,
            config=resolved_config(cfg)))
    gpu = torch.cuda.is_available()
    devices = cfg.train.devices
    count = devices if isinstance(devices, int) else len(devices)
    trainer = pl.Trainer(default_root_dir=output, accelerator="gpu" if gpu else "cpu",
        devices=devices, max_epochs=cfg.train.epochs, precision=cfg.train.precision,
        strategy=DDPStrategy(find_unused_parameters=cfg.train.get('find_unused_parameters', True),
            broadcast_buffers=cfg.train.get('broadcast_buffers', True),
            gradient_as_bucket_view=True) if count > 1 else "auto",
        use_distributed_sampler=False, num_sanity_val_steps=0,
        limit_val_batches=1.0 if val_loader is not None else 0,
        log_every_n_steps=cfg.logging.every_n_steps, callbacks=[checkpoint], logger=loggers or False,
        plugins=[LocalCheckpointIO()])
    remove_stable_pretraining_callbacks(trainer)
    trainer.fit(module, train_dataloaders=train_loader, val_dataloaders=val_loader, ckpt_path=cfg.resume)
    # Every rank participates: this also covers final epochs that do not fall
    # on the periodic checkpoint boundary (e.g. 77 epochs, saving every 5).
    trainer.save_checkpoint(output / "last.ckpt")


if __name__ == "__main__":
    main()
