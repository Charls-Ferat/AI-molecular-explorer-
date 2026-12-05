"""Load a trained VAE and explore its latent space.

Three ways to pick points in latent space (each point is then decoded into a molecule):
  1. random sampling   draw z from a Gaussian (the prior N(0, I), or a Gaussian fitted to the data)
  2. neighborhood      take known molecules, encode them, and add noise of size `sigma` around them
  3. interpolation     walk in a straight (or spherical) line between two encoded molecules
All three decode with the same model and the same greedy decoder, so differences between them
come only from WHERE in latent space we look.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import torch

from . import chem
from .checkpoint import build_model, load_checkpoint
from .config import DEFAULT_PROCESSED_NAME, get_paths
from .data import Vocab, encode_dataframe, ids_to_smiles, load_split, require_processed, smiles_to_tokens
from .utils import MoleculeError, detect_device, sync_device


@dataclass
class ExplorationResult:
    method: str
    params: dict
    latents: np.ndarray
    smiles: list  # canonical SMILES, or None where decoding failed
    seconds_total: float = 0.0
    seconds_decode: float = 0.0
    seconds_rdkit: float = 0.0
    meta: dict = field(default_factory=dict)  # e.g. which reference/pair each latent point came from


def decode_latents(model, vocab: Vocab, z, device, batch_size: int = 1000, temperature: float | None = None, seed: int = 0):
    """Latent vectors -> canonical SMILES. Returns (smiles_list, seconds_decoding, seconds_rdkit)."""
    z = torch.as_tensor(np.asarray(z), dtype=torch.float32)
    gen = None
    if temperature is not None:
        gen = torch.Generator(device=device).manual_seed(seed)
    ids_all, t_dec = [], 0.0
    for i in range(0, len(z), batch_size):
        t0 = time.perf_counter()
        ids_all.append(model.generate(z[i:i + batch_size].to(device), temperature=temperature, generator=gen).cpu())
        sync_device(device)
        t_dec += time.perf_counter() - t0
    t0 = time.perf_counter()
    smiles = [ids_to_smiles(row, vocab) for ids in ids_all for row in ids]
    return smiles, t_dec, time.perf_counter() - t0


class MoleculeGenerator:
    def __init__(self, model, vocab: Vocab, device, meta: dict, processed_dir: Path):
        self.model, self.vocab, self.device, self.meta = model, vocab, device, meta
        self.processed_dir = Path(processed_dir)
        self.latent_dim = model.cfg.latent_dim
        self._cache: dict = {}

    @classmethod
    def from_checkpoint(cls, path, device: str = "auto", processed_dir=None, root=None) -> "MoleculeGenerator":
        dev = detect_device(device)
        ckpt = load_checkpoint(path, dev)
        model = build_model(ckpt, dev)
        meta = ckpt["meta"]
        pdir = processed_dir or get_paths(root).processed(meta.get("processed_name", DEFAULT_PROCESSED_NAME))
        return cls(model, Vocab.from_dict(ckpt["vocab"]), dev, meta, Path(pdir))

    # ------------------------------------------------------------ training data (loaded only when needed)
    def _train_df(self):
        if "train_df" not in self._cache:
            require_processed(self.processed_dir)
            self._cache["train_df"] = load_split(self.processed_dir, "train")
        return self._cache["train_df"]

    @property
    def train_smiles(self) -> list[str]:
        return self._train_df()["smiles"].tolist()

    @property
    def train_set(self) -> set[str]:
        if "train_set" not in self._cache:
            self._cache["train_set"] = set(self.train_smiles)
        return self._cache["train_set"]

    @property
    def train_fps(self) -> list:
        """Fingerprints of the whole training set (computed once; takes a while on big data)."""
        if "train_fps" not in self._cache:
            self._cache["train_fps"] = chem.fingerprints(self.train_smiles)
        return self._cache["train_fps"]

    def train_props(self, n: int = 5000, seed: int = 0) -> dict:
        key = ("train_props", n, seed)
        if key not in self._cache:
            smi = self.train_smiles
            idx = np.random.default_rng(seed).choice(len(smi), size=min(n, len(smi)), replace=False)
            self._cache[key] = chem.descriptor_table([smi[i] for i in idx])
        return self._cache[key]

    # ------------------------------------------------------------ encoding
    @torch.no_grad()
    def _encode_tensors(self, X: torch.Tensor, L: torch.Tensor, batch_size: int = 2000):
        mus, logvars = [], []
        for i in range(0, len(X), batch_size):
            mu, logvar = self.model.encode(X[i:i + batch_size].to(self.device), L[i:i + batch_size])
            mus.append(mu.cpu())
            logvars.append(logvar.cpu())
        return torch.cat(mus).numpy(), torch.cat(logvars).numpy()

    def encode_smiles(self, smiles_list: list[str], with_logvar: bool = False):
        """SMILES -> posterior mean vectors. Raises MoleculeError for invalid/unsupported molecules."""
        ids = [self.vocab.encode(smiles_to_tokens(s)) for s in smiles_list]
        X = torch.tensor(ids, dtype=torch.long)
        L = torch.tensor([int(np.count_nonzero(r)) for r in ids], dtype=torch.long)
        mu, logvar = self._encode_tensors(X, L)
        return (mu, logvar) if with_logvar else mu

    def encode_dataframe(self, df, with_logvar: bool = False):
        X, L = encode_dataframe(df, self.vocab)
        mu, logvar = self._encode_tensors(X, L)
        return (mu, logvar) if with_logvar else mu

    def train_sample(self, n: int = 20000, seed: int = 0):
        """(smiles, posterior means) of a seeded sample of training molecules, used for UMAP and fitting."""
        key = ("train_sample", n, seed)
        if key not in self._cache:
            df = self._train_df()
            idx = np.sort(np.random.default_rng(seed).choice(len(df), size=min(n, len(df)), replace=False))
            sub = df.iloc[idx]
            self._cache[key] = (sub["smiles"].tolist(), self.encode_dataframe(sub))
        return self._cache[key]

    def train_mu(self, n: int = 20000, seed: int = 0) -> np.ndarray:
        return self.train_sample(n, seed)[1]

    # ------------------------------------------------------------ decoding
    def decode(self, z, temperature: float | None = None, seed: int = 0):
        return decode_latents(self.model, self.vocab, z, self.device, temperature=temperature, seed=seed)

    def reconstruct(self, smiles_list: list[str]) -> list[str | None]:
        return self.decode(self.encode_smiles(smiles_list))[0]

    def _finish(self, method: str, params: dict, z: np.ndarray, t_start: float, meta: dict | None = None,
                temperature: float | None = None, seed: int = 0) -> ExplorationResult:
        smiles, t_dec, t_rd = self.decode(z, temperature=temperature, seed=seed)
        return ExplorationResult(method, params, z, smiles, time.perf_counter() - t_start, t_dec, t_rd, meta or {})

    # ------------------------------------------------------------ reference picking (seeded)
    def pick_references(self, n: int, seed: int = 0) -> list[str]:
        smi = self.train_smiles
        idx = np.random.default_rng(seed).choice(len(smi), size=min(n, len(smi)), replace=False)
        return [smi[i] for i in idx]

    def pick_pairs(self, n_pairs: int, seed: int = 0) -> list[tuple[str, str]]:
        smi = self.train_smiles
        idx = np.random.default_rng(seed + 10_000).choice(len(smi), size=min(2 * n_pairs, len(smi) // 2 * 2), replace=False)
        return [(smi[idx[2 * i]], smi[idx[2 * i + 1]]) for i in range(len(idx) // 2)]

    # ------------------------------------------------------------ method 1: random sampling
    def _aggregate_gaussian(self):
        """Gaussian fitted to where real molecules actually land in latent space."""
        if "agg" not in self._cache:
            mu = self.train_mu()
            cov = np.cov(mu.T) + 1e-6 * np.eye(mu.shape[1])
            self._cache["agg"] = (mu.mean(axis=0), np.linalg.cholesky(cov))
        return self._cache["agg"]

    def generate_random(self, n: int, seed: int = 0, source: str = "prior", temperature: float | None = None):
        t0 = time.perf_counter()
        rng = np.random.default_rng(seed)
        eps = rng.standard_normal((n, self.latent_dim))
        if source == "prior":
            z = eps
        elif source == "aggregate":
            mean, chol = self._aggregate_gaussian()
            z = mean + eps @ chol.T
        else:
            raise ValueError("source must be 'prior' or 'aggregate'")
        return self._finish(f"random_{source}", {"n": n, "seed": seed, "source": source}, z, t0,
                            temperature=temperature, seed=seed)

    # ------------------------------------------------------------ method 2: neighborhood exploration
    def explore_neighborhood(self, reference_smiles: list[str], n_total: int, sigma: float, seed: int = 0,
                             temperature: float | None = None):
        if not reference_smiles:
            raise MoleculeError("Neighborhood exploration needs at least one reference molecule.", code="missing_reference")
        t0 = time.perf_counter()
        mu_ref = self.encode_smiles(reference_smiles)
        n_refs = len(reference_smiles)
        counts = [n_total // n_refs + (1 if i < n_total % n_refs else 0) for i in range(n_refs)]
        ref_index = np.repeat(np.arange(n_refs), counts)
        noise = np.random.default_rng(seed).standard_normal((n_total, self.latent_dim))
        z = mu_ref[ref_index] + sigma * noise
        return self._finish("neighborhood", {"n": n_total, "n_refs": n_refs, "sigma": sigma, "seed": seed}, z, t0,
                            meta={"ref_index": ref_index}, temperature=temperature, seed=seed)

    # ------------------------------------------------------------ method 3: interpolation
    def interpolate(self, pairs: list[tuple[str, str]], steps: int, mode: str = "linear", seed: int = 0,
                    temperature: float | None = None):
        """`steps` points strictly BETWEEN each pair (the two endpoints are known molecules, so skipped)."""
        if not pairs:
            raise MoleculeError("Interpolation needs two molecules.", code="missing_reference")
        t0 = time.perf_counter()
        a = self.encode_smiles([p[0] for p in pairs])
        b = self.encode_smiles([p[1] for p in pairs])
        alphas = np.arange(1, steps + 1) / (steps + 1)
        zs, pair_idx, alpha_all = [], [], []
        for k in range(len(pairs)):
            for alpha in alphas:
                zs.append(_interp(a[k], b[k], float(alpha), mode))
                pair_idx.append(k)
                alpha_all.append(alpha)
        return self._finish(f"interpolation_{mode}", {"n": len(zs), "n_pairs": len(pairs), "steps": steps, "mode": mode},
                            np.array(zs), t0, meta={"pair_index": np.array(pair_idx), "alpha": np.array(alpha_all)},
                            temperature=temperature, seed=seed)


def _interp(a: np.ndarray, b: np.ndarray, alpha: float, mode: str) -> np.ndarray:
    if mode == "linear":
        return (1 - alpha) * a + alpha * b
    if mode == "slerp":  # spherical: keeps the vector length closer to that of real latent points
        na, nb = np.linalg.norm(a), np.linalg.norm(b)
        cos = float(np.clip(a @ b / (na * nb + 1e-12), -1.0, 1.0))
        omega = np.arccos(cos)
        if omega < 1e-4:
            return (1 - alpha) * a + alpha * b
        return (np.sin((1 - alpha) * omega) * a + np.sin(alpha * omega) * b) / np.sin(omega)
    raise ValueError("mode must be 'linear' or 'slerp'")
