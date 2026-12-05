"""Everything that touches RDKit: validation, fingerprints, descriptors and generation metrics.

Terms used below:
  validity    share of generated strings that RDKit can turn into a real molecule
  uniqueness  share of valid molecules that are different from each other
  novelty     share of unique valid molecules that are NOT in the training set
  diversity   1 - average Tanimoto similarity between pairs of molecules (higher = more varied)
Novelty is only "not seen in QM9". It says nothing about synthesizability, biological
activity or patentability.
"""
from __future__ import annotations

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.Scaffolds import MurckoScaffold

RDLogger.DisableLog("rdApp.*")  # RDKit prints a warning for every bad SMILES; we count them instead

_MORGAN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
QM9_ELEMENTS = {"C", "N", "O", "F", "H"}
QM9_MAX_HEAVY = 9
PROPERTY_NAMES = ["mw", "logp", "hbd", "hba", "tpsa", "heavy_atoms", "rotatable_bonds", "rings"]


# ---------------------------------------------------------------- basic molecule handling
def mol_from_smiles(smiles: str | None):
    """RDKit molecule, or None if the string is empty or not a valid structure."""
    if not smiles or not isinstance(smiles, str):
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None or mol.GetNumAtoms() == 0:
        return None
    return mol


def canonical(smiles: str | None) -> str | None:
    """Canonical SMILES (one standard spelling per molecule) or None if invalid."""
    mol = mol_from_smiles(smiles)
    return Chem.MolToSmiles(mol) if mol is not None else None


def fingerprint(mol):
    """Morgan fingerprint (radius 2, 2048 bits): the usual choice for structural similarity."""
    return _MORGAN.GetFingerprint(mol)


def fingerprints(smiles_list: list[str]) -> list:
    out = []
    for s in smiles_list:
        mol = mol_from_smiles(s)
        if mol is not None:
            out.append(fingerprint(mol))
    return out


def tanimoto(fp_a, fp_b) -> float:
    return float(DataStructs.TanimotoSimilarity(fp_a, fp_b))


# ---------------------------------------------------------------- descriptors
def descriptors(mol) -> dict[str, float]:
    return {
        "mw": float(Descriptors.MolWt(mol)),
        "logp": float(Crippen.MolLogP(mol)),
        "hbd": int(Lipinski.NumHDonors(mol)),
        "hba": int(Lipinski.NumHAcceptors(mol)),
        "tpsa": float(rdMolDescriptors.CalcTPSA(mol)),
        "heavy_atoms": int(mol.GetNumHeavyAtoms()),
        "rotatable_bonds": int(rdMolDescriptors.CalcNumRotatableBonds(mol)),
        "rings": int(rdMolDescriptors.CalcNumRings(mol)),
    }


def descriptor_table(smiles_list: list[str]) -> dict[str, np.ndarray]:
    """Descriptors for many molecules, as one array per property."""
    rows = []
    for s in smiles_list:
        mol = mol_from_smiles(s)
        if mol is not None:
            rows.append(descriptors(mol))
    return {k: np.array([r[k] for r in rows], dtype=float) for k in PROPERTY_NAMES}


# ---------------------------------------------------------------- diversity helpers
def mean_pairwise_distance(fps: list, max_n: int = 2000, seed: int = 0) -> float:
    """Average (1 - Tanimoto) over all pairs; subsampled when there are many molecules."""
    if len(fps) < 2:
        return float("nan")
    if len(fps) > max_n:
        idx = np.random.default_rng(seed).choice(len(fps), size=max_n, replace=False)
        fps = [fps[i] for i in idx]
    total, count = 0.0, 0
    for i in range(1, len(fps)):
        sims = DataStructs.BulkTanimotoSimilarity(fps[i], fps[:i])
        total += float(np.sum(sims))
        count += i
    return 1.0 - total / count


def nearest_neighbor_similarity(fps: list, reference_fps: list) -> np.ndarray:
    """For each fingerprint, the highest Tanimoto similarity to any reference fingerprint."""
    return np.array([max(DataStructs.BulkTanimotoSimilarity(fp, reference_fps)) for fp in fps])


def scaffold_of(mol) -> str:
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol)
    except Exception:
        return ""


def in_qm9_domain(mol) -> bool:
    """Same size and element limits as QM9 (up to 9 heavy atoms, only C/N/O/F)."""
    if mol.GetNumHeavyAtoms() > QM9_MAX_HEAVY:
        return False
    return all(a.GetSymbol() in QM9_ELEMENTS for a in mol.GetAtoms())


# ---------------------------------------------------------------- the main metric function
def generation_metrics(
    smiles: list[str | None],
    train_set: set[str],
    train_fps: list | None = None,
    train_props: dict[str, np.ndarray] | None = None,
    seed: int = 0,
    nn_sample: int = 300,
    div_sample: int = 2000,
) -> dict[str, float]:
    """Score one batch of decoded molecules (None entries are failed decodes)."""
    from scipy.stats import wasserstein_distance

    n = len(smiles)
    valid = [s for s in smiles if s]
    unique = list(dict.fromkeys(valid))
    novel = [s for s in unique if s not in train_set]

    out: dict[str, float] = {
        "n_generated": n,
        "n_valid": len(valid),
        "n_unique": len(unique),
        "n_novel": len(novel),
        "validity": len(valid) / n if n else 0.0,
        "uniqueness": len(unique) / len(valid) if valid else 0.0,
        "novelty": len(novel) / len(unique) if unique else 0.0,
        # share of the whole budget that ended up as a new, distinct molecule
        "novel_unique_yield": len(novel) / n if n else 0.0,
    }

    mols = [mol_from_smiles(s) for s in unique]
    mols = [m for m in mols if m is not None]
    fps = [fingerprint(m) for m in mols]
    out["diversity_unique"] = mean_pairwise_distance(fps, div_sample, seed)

    novel_mols = [mol_from_smiles(s) for s in novel]
    novel_mols = [m for m in novel_mols if m is not None]
    novel_fps = [fingerprint(m) for m in novel_mols]
    out["diversity_novel"] = mean_pairwise_distance(novel_fps, div_sample, seed)

    scaffolds = {scaffold_of(m) for m in mols}
    out["scaffold_ratio"] = len(scaffolds) / len(mols) if mols else float("nan")
    out["in_qm9_domain"] = float(np.mean([in_qm9_domain(m) for m in mols])) if mols else float("nan")

    # How close are the "new" molecules to something we trained on? (sampled, it is the slow part)
    if train_fps is not None and novel_fps:
        rng = np.random.default_rng(seed)
        pick = rng.choice(len(novel_fps), size=min(nn_sample, len(novel_fps)), replace=False)
        out["nn_sim_to_train_novel"] = float(nearest_neighbor_similarity([novel_fps[i] for i in pick], train_fps).mean())
    else:
        out["nn_sim_to_train_novel"] = float("nan")

    # Property summaries of the unique valid molecules
    props = descriptor_table(unique)
    for key in ("mw", "logp", "hbd", "hba", "heavy_atoms"):
        out[f"{key}_mean"] = float(props[key].mean()) if len(props[key]) else float("nan")
    if train_props is not None:
        for key in ("mw", "logp"):
            out[f"{key}_wasserstein_vs_train"] = (
                float(wasserstein_distance(props[key], train_props[key])) if len(props[key]) else float("nan")
            )
    return out
