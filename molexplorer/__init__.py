"""MolExplorer AI: a small VAE for exploring the latent space of QM9 molecules."""
import os

# If Apple's GPU (MPS) lacks an operation, let PyTorch quietly use the CPU for it.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

__version__ = "1.0.0"
