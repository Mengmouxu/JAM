"""Checkpoint identity and precision selection for evaluation."""
import hashlib
from pathlib import Path


def checkpoint_identity(path, *, include_sha256=True):
    path = Path(path).expanduser().resolve()
    result = {"path": str(path)}
    if not path.is_file():
        return dict(result, missing=True)
    stat = path.stat()
    result.update(size_bytes=stat.st_size, mtime_ns=stat.st_mtime_ns)
    if include_sha256:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
        result["sha256"] = digest.hexdigest()
    return result


def resolve_amp(amp, device):
    """Resolve device-supported inference precision."""
    import torch

    if torch.device(device).type != "cuda" or amp == "off":
        return "off"
    return "fp16" if amp == "bf16" and not torch.cuda.is_bf16_supported() else amp
