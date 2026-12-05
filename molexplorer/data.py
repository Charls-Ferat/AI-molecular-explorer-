"""QM9 download, cleaning, leak-free splitting and the SELFIES vocabulary.

Why SELFIES? Every SELFIES string decodes to a chemically valid molecule, so the VAE can
spend its capacity learning chemistry instead of learning bracket matching. The flip side:
validity is almost guaranteed by construction, so it is a weak signal in our evaluation
(we report it anyway, and say so).
"""
from __future__ import annotations

import hashlib
import time
import urllib.request
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import selfies as sf

from . import chem
from .utils import DataError, MoleculeError, get_logger, library_versions, read_json, retry_with_backoff, write_json

log = get_logger()

# Verified source (checked while building this project): a 132,040-molecule QM9 SMILES list that ships
# inside the SELFIES repository (Apache-2.0). QM9 itself is released by its authors under CC0 1.0.
# The second entry is the MoleculeNet copy of QM9 (about 133,885 molecules); it is only a fallback.
QM9_SOURCES = [
    {
        "name": "selfies-repo-mirror",
        "url": "https://raw.githubusercontent.com/aspuru-guzik-group/selfies/master/examples/vae_example/datasets/0SelectedSMILES_QM9.txt",
        "license": "Repo: Apache-2.0. QM9 data: CC0 1.0 (Ramakrishnan et al., Sci. Data 1, 140022, 2014).",
    },
    {
        "name": "moleculenet-qm9",
        "url": "http://deepchem.io.s3-website-us-west-1.amazonaws.com/datasets/qm9.csv",
        "license": "QM9 data: CC0 1.0 (MoleculeNet copy).",
    },
]
MIN_EXPECTED_ROWS = 100_000  # a real QM9 file has >130k rows; anything much smaller is wrong

SPECIALS = ["[PAD]", "[SOS]", "[EOS]", "[UNK]"]
PAD, SOS, EOS, UNK = 0, 1, 2, 3


# ---------------------------------------------------------------- vocabulary
@dataclass
class Vocab:
    tokens: list[str]  # real SELFIES tokens (no specials)
    max_tokens: int    # longest molecule seen in the TRAINING split

    def __post_init__(self):
        self.itos = SPECIALS + list(self.tokens)
        self.stoi = {t: i for i, t in enumerate(self.itos)}

    @property
    def size(self) -> int:
        return len(self.itos)

    @property
    def seq_len(self) -> int:
        return self.max_tokens + 2  # room for [SOS] and [EOS]

    def covers(self, toks: list[str]) -> bool:
        return len(toks) <= self.max_tokens and all(t in self.stoi for t in toks)

    def encode(self, toks: list[str]) -> list[int]:
        unknown = [t for t in toks if t not in self.stoi]
        if unknown:
            raise MoleculeError(
                f"The model does not know these SELFIES tokens: {sorted(set(unknown))}. "
                "It was trained on QM9 (C, N, O, F, up to 9 heavy atoms).",
                code="unsupported_molecule",
            )
        if len(toks) > self.max_tokens:
            raise MoleculeError(
                f"Molecule is too long for the model ({len(toks)} tokens, limit {self.max_tokens}).",
                code="unsupported_molecule",
            )
        ids = [SOS] + [self.stoi[t] for t in toks] + [EOS]
        return ids + [PAD] * (self.seq_len - len(ids))

    def decode(self, ids) -> list[str]:
        """Token ids to SELFIES tokens. Stops at [EOS]; special tokens are skipped."""
        out = []
        for i in ids:
            i = int(i)
            if i == EOS:
                break
            if i >= len(SPECIALS):
                out.append(self.itos[i])
        return out

    def to_dict(self) -> dict:
        return {"tokens": self.tokens, "max_tokens": self.max_tokens}

    @classmethod
    def from_dict(cls, d: dict) -> "Vocab":
        return cls(tokens=list(d["tokens"]), max_tokens=int(d["max_tokens"]))


def ids_to_smiles(ids, vocab: Vocab) -> str | None:
    """Token ids -> canonical SMILES, or None if nothing sensible comes out."""
    selfies_str = "".join(vocab.decode(ids))
    if not selfies_str:
        return None
    try:
        return chem.canonical(sf.decoder(selfies_str))
    except Exception:
        return None


def smiles_to_tokens(smiles: str) -> list[str]:
    """Canonical SMILES -> SELFIES tokens. Raises MoleculeError for invalid input."""
    can = chem.canonical(smiles)
    if can is None:
        raise MoleculeError(f"'{smiles}' is not a valid molecule (RDKit could not parse it).", code="invalid_smiles")
    try:
        return list(sf.split_selfies(sf.encoder(can)))
    except Exception as exc:
        raise MoleculeError(f"Could not convert '{smiles}' to SELFIES: {exc}", code="unsupported_molecule")


# ---------------------------------------------------------------- download
def read_raw_smiles(path: Path) -> list[str]:
    """Read a SMILES column from a CSV/TXT file (column named 'smiles', or one SMILES per line)."""
    try:
        df = pd.read_csv(path)
    except Exception as exc:
        raise DataError(f"Could not read {path}: {exc}") from exc
    for col in df.columns:
        if str(col).strip().lower() == "smiles":
            return df[col].dropna().astype(str).tolist()
    if df.shape[1] == 1:  # header-less file: the first line was read as the header
        return [str(df.columns[0])] + df.iloc[:, 0].dropna().astype(str).tolist()
    raise DataError(f"No 'smiles' column found in {path} (columns: {list(df.columns)}).")


def _fetch(url: str, dest: Path, timeout: int = 60) -> None:
    req = urllib.request.Request(url, headers={"User-Agent": "molexplorer-ai/1.0"})
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(req, timeout=timeout) as resp, open(tmp, "wb") as fh:
        while chunk := resp.read(1 << 16):
            fh.write(chunk)
    tmp.replace(dest)  # only a complete download ever gets the final name


def download_qm9(raw_dir: Path, force: bool = False, sources: list[dict] | None = None, attempts: int = 4) -> Path:
    """Download QM9 SMILES into raw_dir (skipped if already there). Retries with exponential backoff."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / "qm9_smiles.csv"
    if dest.exists() and not force:
        log.info("Raw QM9 file already present: %s", dest)
        return dest
    errors = []
    for src in sources or QM9_SOURCES:
        try:
            log.info("Downloading QM9 from %s", src["url"])
            retry_with_backoff(_fetch, src["url"], dest, attempts=attempts)
            rows = len(read_raw_smiles(dest))
            if rows < MIN_EXPECTED_ROWS:
                raise DataError(f"downloaded file has only {rows} rows (expected >= {MIN_EXPECTED_ROWS})")
            write_json(raw_dir / "SOURCE.json", {
                **src,
                "rows": rows,
                "bytes": dest.stat().st_size,
                "sha256": hashlib.sha256(dest.read_bytes()).hexdigest(),
                "downloaded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            })
            return dest
        except Exception as exc:
            errors.append(f"- {src['name']}: {exc}")
            dest.unlink(missing_ok=True)
    raise DataError(
        "Could not download QM9:\n" + "\n".join(errors)
        + "\nManual option: save any QM9 SMILES file (a 'smiles' column) and run\n"
          "  python -m molexplorer.cli prepare --source-file path/to/qm9.csv"
    )


# ---------------------------------------------------------------- preprocessing
def preprocess(
    raw_path: Path,
    out_dir: Path,
    seed: int = 42,
    fractions: tuple[float, float, float] = (0.8, 0.1, 0.1),
    max_molecules: int | None = None,
    source_info: dict | None = None,
) -> dict:
    """Clean -> canonicalize -> de-duplicate -> SELFIES -> split -> vocabulary (from TRAIN only)."""
    t0 = time.time()
    raw = read_raw_smiles(raw_path)
    report: dict = {"raw_rows": len(raw), "source": source_info or {"file": str(raw_path)}}

    # 1) RDKit parse + canonical spelling; drop broken or multi-part (salt/mixture) entries
    canon, n_invalid, n_fragments = [], 0, 0
    for s in raw:
        c = chem.canonical(s)
        if c is None:
            n_invalid += 1
        elif "." in c:
            n_fragments += 1
        else:
            canon.append(c)
    unique = list(dict.fromkeys(canon))  # keeps first occurrence
    report.update(invalid_smiles=n_invalid, multi_fragment=n_fragments, duplicates_removed=len(canon) - len(unique))

    # 2) SELFIES, and keep only molecules whose SELFIES round-trips to the same structure
    rows, n_enc, n_rt = [], 0, 0
    for smi in unique:
        try:
            s = sf.encoder(smi)
        except Exception:
            n_enc += 1
            continue
        if chem.canonical(sf.decoder(s)) != smi:
            n_rt += 1
            continue
        rows.append((smi, s))
    report.update(selfies_encode_failures=n_enc, selfies_roundtrip_failures=n_rt, clean_molecules=len(rows))

    if max_molecules and max_molecules < len(rows):  # debugging only, and loudly recorded
        pick = np.random.default_rng(seed).choice(len(rows), size=max_molecules, replace=False)
        rows = [rows[i] for i in sorted(pick)]
        report["subset"] = True
        log.warning("DEBUG SUBSET: using only %d molecules. Do not use for the final experiment.", len(rows))
    else:
        report["subset"] = False
    if len(rows) < 50:
        raise DataError(f"Only {len(rows)} usable molecules after cleaning; refusing to continue.")

    # 3) Split on unique molecules, so no molecule can appear in two splits
    perm = np.random.default_rng(seed).permutation(len(rows))
    n_train = int(fractions[0] * len(rows))
    n_val = int(fractions[1] * len(rows))
    parts = {
        "train": perm[:n_train],
        "val": perm[n_train:n_train + n_val],
        "test": perm[n_train + n_val:],
    }

    # 4) Vocabulary comes from TRAIN only (no peeking at val/test)
    tok = {name: [list(sf.split_selfies(rows[i][1])) for i in idx] for name, idx in parts.items()}
    vocab = Vocab(tokens=sorted({t for toks in tok["train"] for t in toks}), max_tokens=max(len(t) for t in tok["train"]))

    out_dir.mkdir(parents=True, exist_ok=True)
    sets = {}
    for name, idx in parts.items():
        df = pd.DataFrame({
            "smiles": [rows[i][0] for i in idx],
            "selfies": [rows[i][1] for i in idx],
            "n_tokens": [len(t) for t in tok[name]],
            "in_vocab": [vocab.covers(t) for t in tok[name]],  # val/test molecules the model cannot represent
        })
        df.to_csv(out_dir / f"{name}.csv", index=False)
        sets[name] = set(df["smiles"])
        report[f"{name}_size"] = len(df)
        report[f"{name}_outside_vocab"] = int((~df["in_vocab"]).sum())

    leak = {
        "train_val": len(sets["train"] & sets["val"]),
        "train_test": len(sets["train"] & sets["test"]),
        "val_test": len(sets["val"] & sets["test"]),
    }
    if any(leak.values()):  # cannot happen after de-duplication, but we check rather than assume
        raise DataError(f"Data leakage detected between splits: {leak}")

    write_json(out_dir / "vocab.json", vocab.to_dict())
    report.update(
        leakage_overlaps=leak, seed=seed, fractions=list(fractions),
        vocab_size=vocab.size, max_tokens=vocab.max_tokens,
        seconds=round(time.time() - t0, 1), versions=library_versions(),
        decisions=[
            "SMILES canonicalized with RDKit; invalid and multi-fragment entries dropped",
            "De-duplicated on canonical SMILES BEFORE splitting (no duplicate can leak across splits)",
            "Kept only molecules whose SELFIES decodes back to the same canonical SMILES",
            "Vocabulary and maximum length computed from the training split only",
            "No filtering by size or element: QM9 is already limited to <=9 heavy atoms of C, N, O, F",
        ],
    )
    write_json(out_dir / "preprocess_report.json", report)
    log.info("Preprocessing done: %s", {k: report[k] for k in ("clean_molecules", "train_size", "val_size", "test_size")})
    return report


# ---------------------------------------------------------------- loading
def require_processed(processed_dir: Path) -> None:
    needed = ["train.csv", "val.csv", "test.csv", "vocab.json"]
    missing = [n for n in needed if not (processed_dir / n).exists()]
    if missing:
        raise DataError(
            f"Processed data not found in {processed_dir} (missing {missing}). "
            "Run: python -m molexplorer.cli prepare"
        )


def load_vocab(processed_dir: Path) -> Vocab:
    require_processed(processed_dir)
    return Vocab.from_dict(read_json(processed_dir / "vocab.json"))


def load_split(processed_dir: Path, name: str, only_in_vocab: bool = False) -> pd.DataFrame:
    require_processed(processed_dir)
    df = pd.read_csv(processed_dir / f"{name}.csv")
    return df[df["in_vocab"]].reset_index(drop=True) if only_in_vocab else df


def encode_dataframe(df: pd.DataFrame, vocab: Vocab):
    """Table of SELFIES strings -> (ids, lengths) tensors. Lengths include [SOS] and [EOS]."""
    import torch

    ids = [vocab.encode(list(sf.split_selfies(s))) for s in df["selfies"]]
    lengths = [int(np.count_nonzero(row)) for row in ids]  # PAD is 0 and never appears inside
    return torch.tensor(ids, dtype=torch.long), torch.tensor(lengths, dtype=torch.long)
