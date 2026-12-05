"""Saving and loading model checkpoints, with friendly errors instead of raw tracebacks."""
from __future__ import annotations

import os
from pathlib import Path

import torch

from .model import VAE, ModelConfig
from .utils import CheckpointError, retry_with_backoff

FORMAT_VERSION = 1
REQUIRED_KEYS = ("format_version", "model_state", "model_config", "vocab", "meta")


def save_checkpoint(path: Path, payload: dict) -> None:
    """Write to a temp file first, then rename: a crash can never leave a half-written checkpoint."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save({"format_version": FORMAT_VERSION, **payload}, tmp)
    os.replace(tmp, path)


def load_checkpoint(path: str | Path, device="cpu") -> dict:
    path = Path(path)
    if not path.exists():
        raise CheckpointError(
            f"Checkpoint not found: {path}\n"
            "Train one with `python -m molexplorer.cli train`, or copy an existing best.pt to that path."
        )
    try:
        # weights_only=True: the file may only contain tensors and plain Python values (safer to open)
        ckpt = retry_with_backoff(torch.load, path, map_location=device, weights_only=True, attempts=3, base_delay=0.5)
    except Exception as exc:
        raise CheckpointError(f"Could not read checkpoint {path}: {exc}. The file may be corrupted; re-download or retrain.") from exc
    missing = [k for k in REQUIRED_KEYS if k not in ckpt]
    if missing:
        raise CheckpointError(f"Checkpoint {path} is missing {missing}; it was not made by this project.")
    if ckpt["format_version"] != FORMAT_VERSION:
        raise CheckpointError(f"Checkpoint format {ckpt['format_version']} is not supported (expected {FORMAT_VERSION}).")
    return ckpt


def build_model(ckpt: dict, device) -> VAE:
    model = VAE(ModelConfig.from_dict(ckpt["model_config"]))
    try:
        model.load_state_dict(ckpt["model_state"])
    except RuntimeError as exc:
        raise CheckpointError(f"Checkpoint weights do not match the model definition: {exc}") from exc
    return model.to(device).eval()
