"""Write local Lightning checkpoints without buffering the archive in RAM."""

import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch
from lightning.pytorch.plugins import TorchCheckpointIO


class LocalCheckpointIO(TorchCheckpointIO):
    def save_checkpoint(self, checkpoint, path, storage_options=None):
        if storage_options is not None or "://" in str(path):
            return super().save_checkpoint(checkpoint, path, storage_options)

        destination = Path(path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        temporary = NamedTemporaryFile(
            dir=destination.parent, prefix=f".{destination.name}.", suffix=".tmp", delete=False
        )
        try:
            with temporary:
                torch.save(checkpoint, temporary)
            os.replace(temporary.name, destination)
        finally:
            Path(temporary.name).unlink(missing_ok=True)
