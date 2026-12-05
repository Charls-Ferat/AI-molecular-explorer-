"""The research experiment: does structured exploration beat random sampling?

Design (kept deliberately simple and fair):
  * ONE trained model, the same greedy decoder, the same decoding budget for every method
  * several random seeds; each seed also picks its own reference molecules / pairs
  * two random baselines: the prior N(0, I) and a Gaussian fitted to real molecules' latent
    codes ("aggregate"). The second one is the stricter baseline, because the prior can have
    "holes" that real molecules never use.
  * we report the numbers as they come out. A method "wins" only if it beats the baseline in
    most seeds; with few seeds that is weak evidence and the report says so.
"""
from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import chem
from .data import load_split
from .generate import ExplorationResult, MoleculeGenerator
from .utils import get_logger, write_json

log = get_logger()

BASELINES = ["random_prior", "random_aggregate"]
KEY_METRICS = [
    "validity", "uniqueness", "novelty", "novel_unique_yield", "diversity_unique", "diversity_novel",
    "scaffold_ratio", "in_qm9_domain", "nn_sim_to_train_novel",
    "mw_mean", "logp_mean", "hbd_mean", "hba_mean", "heavy_atoms_mean",
    "mw_wasserstein_vs_train", "logp_wasserstein_vs_train",
    "seconds_total", "seconds_decode", "seconds_rdkit",
]
COMPARED = ["validity", "novelty", "novel_unique_yield", "diversity_unique"]  # "higher is better" metrics


def _run_method(gen: MoleculeGenerator, name: str, seed: int, budget: int, refs, pairs, sigma_by_name: dict) -> ExplorationResult:
    if name == "random_prior":
        return gen.generate_random(budget, seed, source="prior")
    if name == "random_aggregate":
        return gen.generate_random(budget, seed, source="aggregate")
    if name.startswith("neighborhood_s"):
        return gen.explore_neighborhood(refs, budget, sigma=sigma_by_name[name], seed=seed)
    if name == "interpolation_linear":
        return gen.interpolate(pairs, steps=budget // len(pairs), mode="linear", seed=seed)
    if name == "interpolation_slerp":
        return gen.interpolate(pairs, steps=budget // len(pairs), mode="slerp", seed=seed)
    raise ValueError(f"unknown method {name}")


def run_experiment(
    gen: MoleculeGenerator,
    out_dir: Path,
    budget: int = 5000,
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
    n_refs: int = 100,
    n_pairs: int = 100,
    sigmas: tuple[float, ...] = (0.1, 0.25, 0.5, 1.0),
) -> dict:
    """Run every method for every seed and save per-run rows, a summary and the comparisons."""
    if budget % n_pairs:
        raise ValueError(f"budget ({budget}) must be divisible by n_pairs ({n_pairs}) so every method decodes the same number of points")
    out_dir.mkdir(parents=True, exist_ok=True)
    sigma_by_name = {f"neighborhood_s{s:g}": s for s in sigmas}
    methods = BASELINES + list(sigma_by_name) + ["interpolation_linear", "interpolation_slerp"]

    train_set, train_fps, train_props = gen.train_set, gen.train_fps, gen.train_props()
    rows, saved = [], {}
    t0 = time.time()
    for seed in seeds:
        refs, pairs = gen.pick_references(n_refs, seed), gen.pick_pairs(n_pairs, seed)
        for name in methods:
            res = _run_method(gen, name, seed, budget, refs, pairs, sigma_by_name)
            m = chem.generation_metrics(res.smiles, train_set, train_fps, train_props, seed=seed)
            m.update(method=name, seed=seed, seconds_total=res.seconds_total,
                     seconds_decode=res.seconds_decode, seconds_rdkit=res.seconds_rdkit)
            rows.append(m)
            if seed == seeds[0]:  # keep one seed's samples for plots and inspection
                saved[name] = res
            log.info("seed %d | %-22s valid %.3f uniq %.3f novel %.3f div %.3f yield %.3f", seed, name,
                     m["validity"], m["uniqueness"], m["novelty"], m["diversity_unique"], m["novel_unique_yield"])
    runs = pd.DataFrame(rows)
    runs.to_csv(out_dir / "experiment_runs.csv", index=False)

    summary = summarize(runs)
    summary.to_csv(out_dir / "experiment_summary.csv")
    comparisons = compare_to_baselines(runs)
    verdict = research_verdict(comparisons, n_seeds=len(seeds))

    samples_dir = out_dir / "samples"
    samples_dir.mkdir(exist_ok=True)
    for name, res in saved.items():
        pd.DataFrame({"smiles": res.smiles}).to_csv(samples_dir / f"{name}_seed{seeds[0]}.csv", index=False)
    np.savez_compressed(out_dir / f"latents_seed{seeds[0]}.npz", **{n: r.latents for n, r in saved.items()})

    result = {
        "config": {"budget": budget, "seeds": list(seeds), "n_refs": n_refs, "n_pairs": n_pairs, "sigmas": list(sigmas),
                   "checkpoint_meta": gen.meta},
        "methods": methods, "summary": summary.reset_index().to_dict(orient="records"),
        "comparisons": comparisons, "verdict": verdict, "seconds": round(time.time() - t0, 1),
    }
    write_json(out_dir / "experiment_summary.json", result)
    return result


def summarize(runs: pd.DataFrame) -> pd.DataFrame:
    """Mean and standard deviation over seeds, one row per method."""
    metrics = [m for m in KEY_METRICS if m in runs.columns]
    g = runs.groupby("method", sort=False)[metrics]
    out = pd.concat([g.mean().add_suffix("_mean"), g.std(ddof=1).add_suffix("_std")], axis=1)
    cols = []
    for m in metrics:  # keep mean and std next to each other
        cols += [f"{m}_mean", f"{m}_std"]
    return out[cols]


def compare_to_baselines(runs: pd.DataFrame) -> list[dict]:
    """Paired by seed: mean difference and in how many seeds the method beat the baseline."""
    out = []
    pivot = {m: runs.pivot(index="seed", columns="method", values=m) for m in COMPARED}
    for method in runs["method"].unique():
        if method in BASELINES:
            continue
        for base in BASELINES:
            row = {"method": method, "baseline": base}
            for m in COMPARED:
                diff = pivot[m][method] - pivot[m][base]
                row[f"{m}_diff"] = float(diff.mean())
                row[f"{m}_wins"] = int((diff > 0).sum())
            out.append(row)
    return out


def research_verdict(comparisons: list[dict], n_seeds: int, validity_tolerance: float = 0.05, min_win_fraction: float = 0.8) -> list[dict]:
    """Rule-based reading of the numbers, so the conclusion never goes beyond the data.

    "Improves" means: positive mean difference AND better in >= 80% of seeds.
    "Validity ok" means: validity dropped by at most 5 percentage points.
    """
    need = math.ceil(min_win_fraction * n_seeds)
    verdicts = []
    for c in comparisons:
        nov = c["novelty_diff"] > 0 and c["novelty_wins"] >= need
        div = c["diversity_unique_diff"] > 0 and c["diversity_unique_wins"] >= need
        val_ok = c["validity_diff"] >= -validity_tolerance
        if nov and div and val_ok:
            label = "supported"
        elif (nov or div) and val_ok:
            label = "partially supported (" + ("novelty only" if nov else "diversity only") + ")"
        else:
            label = "not supported"
        verdicts.append({"method": c["method"], "baseline": c["baseline"], "improves_novelty": nov,
                         "improves_diversity": div, "validity_ok": val_ok, "verdict": label})
    return verdicts


# ---------------------------------------------------------------- is the latent space meaningful?
def latent_diagnostics(gen: MoleculeGenerator, out_dir: Path, seed: int = 0, n_test: int = 3000, n_train: int = 10000) -> dict:
    """Evidence (not claims) about the latent space: reconstruction, KL use, property predictability, neighbours."""
    from rdkit import DataStructs
    from scipy.stats import spearmanr
    from sklearn.linear_model import Ridge
    from sklearn.metrics import r2_score

    test_df = load_split(gen.processed_dir, "test", only_in_vocab=True)
    test = test_df.sample(min(n_test, len(test_df)), random_state=seed).reset_index(drop=True)
    mu, logvar = gen.encode_dataframe(test, with_logvar=True)
    recon, _, _ = gen.decode(mu)
    kl_per_dim = (-0.5 * (1 + logvar - mu ** 2 - np.exp(logvar))).mean(axis=0)
    out = {
        "n_test_molecules": len(test),
        "reconstruction_exact_match": float(np.mean([a == b for a, b in zip(recon, test["smiles"])])),
        "reconstruction_valid": float(np.mean([r is not None for r in recon])),
        "active_units": int((mu.var(axis=0) > 0.01).sum()),
        "latent_dim": gen.latent_dim,
        "kl_total_nats": float(kl_per_dim.sum()),
        "mu_norm_mean": float(np.linalg.norm(mu, axis=1).mean()),
        "prior_norm_expected": float(np.sqrt(gen.latent_dim)),  # typical length of a draw from N(0, I)
    }

    # (a) Can a plain linear model read molecular properties off the latent vector?
    train = gen._train_df().sample(min(n_train, len(gen._train_df())), random_state=seed)
    mu_tr = gen.encode_dataframe(train)
    props_tr, props_te = chem.descriptor_table(train["smiles"].tolist()), chem.descriptor_table(test["smiles"].tolist())
    rng = np.random.default_rng(seed)
    r2, r2_control = {}, {}
    for key in ("mw", "logp", "hbd", "hba", "tpsa", "heavy_atoms"):
        r2[key] = float(r2_score(props_te[key], Ridge(alpha=1.0).fit(mu_tr, props_tr[key]).predict(mu)))
        shuffled = rng.permutation(props_tr[key])  # control: should score about zero
        r2_control[key] = float(r2_score(props_te[key], Ridge(alpha=1.0).fit(mu_tr, shuffled).predict(mu)))
    out["property_r2_linear_probe"], out["property_r2_shuffled_control"] = r2, r2_control

    # (b) Do nearby latent points mean similar molecules?
    fps = chem.fingerprints(test["smiles"].tolist())
    n = len(fps)
    ia, ib = rng.integers(0, n, 20000), rng.integers(0, n, 20000)
    keep = ia != ib
    ia, ib = ia[keep], ib[keep]
    sims = np.array([DataStructs.TanimotoSimilarity(fps[a], fps[b]) for a, b in zip(ia, ib)])
    dists = np.linalg.norm(mu[ia] - mu[ib], axis=1)
    out["spearman_latent_distance_vs_tanimoto_similarity"] = float(spearmanr(dists, sims).statistic)  # negative = good

    sub = min(500, n)
    d2 = ((mu[:sub, None, :] - mu[None, :, :]) ** 2).sum(-1)
    d2[np.arange(sub), np.arange(sub)] = np.inf
    nn_idx = d2.argmin(axis=1)
    out["mean_tanimoto_latent_nearest_neighbor"] = float(np.mean([DataStructs.TanimotoSimilarity(fps[i], fps[j]) for i, j in enumerate(nn_idx)]))
    out["mean_tanimoto_random_pair"] = float(sims.mean())
    write_json(out_dir / "latent_diagnostics.json", out)
    return out
