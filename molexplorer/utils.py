"""Small helpers: errors, seeding, hardware detection, retries and JSON writing."""
from __future__ import annotations

import json
import logging
import math
import random
import time
import urllib.error
from pathlib import Path
from typing import Any, Callable

import numpy as np


# ---------------------------------------------------------------- errors
class MolExplorerError(Exception):
    """Errors we raise on purpose. Their message is meant to be read by a human."""


class DataError(MolExplorerError):
    """Dataset missing, malformed or not downloadable."""


class CheckpointError(MolExplorerError):
    """Checkpoint missing, corrupted or incompatible."""


class MoleculeError(MolExplorerError):
    """A molecule the model or RDKit cannot work with. `code` is machine readable."""

    def __init__(self, message: str, code: str = "invalid_molecule"):
        super().__init__(message)
        self.code = code


# ---------------------------------------------------------------- logging
def get_logger(name: str = "molexplorer") -> logging.Logger:
    logger = logging.getLogger(name)
    if not logging.getLogger().handlers and not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger


log = get_logger()


# ---------------------------------------------------------------- seeds and hardware
def set_seed(seed: int) -> None:
    """Seed every random number generator we use."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def detect_device(prefer: str | None = "auto"):
    """CUDA if there is one, then Apple MPS, otherwise CPU. Pass 'cpu'/'cuda'/'mps' to force."""
    import torch

    if prefer not in (None, "auto"):
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def sync_device(device) -> None:
    """Wait for the GPU to finish so timings are honest."""
    import torch

    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def library_versions() -> dict[str, str]:
    """Installed versions, read from package metadata (importing UMAP/torch just for this is slow)."""
    from importlib import metadata

    names = {"torch": "torch", "rdkit": "rdkit", "selfies": "selfies", "pydantic": "pydantic",
             "numpy": "numpy", "pandas": "pandas", "scikit-learn": "scikit-learn", "umap-learn": "umap-learn"}
    out = {}
    for label, dist in names.items():
        try:
            out[label] = metadata.version(dist)
        except metadata.PackageNotFoundError:
            out[label] = "not installed"
    return out


# ---------------------------------------------------------------- retries
_JITTER = random.Random()  # separate generator so retries never disturb our seeded streams


def is_transient(exc: BaseException) -> bool:
    """Temporary trouble (network blip, busy server) is worth retrying; permanent trouble is not."""
    if isinstance(exc, urllib.error.HTTPError):
        return exc.code in (408, 429, 500, 502, 503, 504)
    if isinstance(exc, (FileNotFoundError, PermissionError, IsADirectoryError, NotADirectoryError)):
        return False
    return isinstance(exc, (TimeoutError, ConnectionError, urllib.error.URLError, OSError))


def retry_with_backoff(
    fn: Callable[..., Any],
    *args: Any,
    attempts: int = 4,
    base_delay: float = 1.0,
    max_delay: float = 30.0,
    sleep: Callable[[float], None] = time.sleep,
    **kwargs: Any,
) -> Any:
    """Call fn; on a temporary error wait 1s, 2s, 4s... (plus a little jitter) and try again."""
    for attempt in range(1, attempts + 1):
        try:
            return fn(*args, **kwargs)
        except Exception as exc:
            if attempt == attempts or not is_transient(exc):
                raise
            delay = min(max_delay, base_delay * 2 ** (attempt - 1)) + _JITTER.uniform(0, 0.25 * base_delay)
            log.warning("Temporary error (%s). Retry %d/%d in %.1fs", exc, attempt, attempts - 1, delay)
            sleep(delay)
    raise RuntimeError("unreachable")  # pragma: no cover


# ---------------------------------------------------------------- json
def _clean(obj: Any) -> Any:
    """Make numpy/NaN values JSON friendly (NaN becomes null)."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, np.ndarray):
        return _clean(obj.tolist())
    if isinstance(obj, float) and (math.isnan(obj) or math.isinf(obj)):
        return None
    if isinstance(obj, Path):
        return str(obj)
    return obj


def write_json(path: str | Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_clean(obj), indent=2, ensure_ascii=False), encoding="utf-8")


def read_json(path: str | Path) -> Any:
    return json.loads(Path(path).read_text(encoding="utf-8"))
