"""Plots and molecule grids. Every function saves a PNG when given a path and also returns the figure/image."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import chem
from .utils import get_logger

log = get_logger()


def _plt():
    import matplotlib.pyplot as plt  # imported late so the backend can be chosen first (CLI uses Agg)

    return plt


def _save(fig, path):
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, dpi=140, bbox_inches="tight")
    return fig


# ---------------------------------------------------------------- molecule grids
def draw_molecule_grid(smiles: list[str], legends: list[str] | None = None, path=None, per_row: int = 5, size=(230, 190)):
    """Grid picture of molecules (skips anything RDKit cannot read)."""
    from rdkit.Chem import Draw

    pairs = [(chem.mol_from_smiles(s), (legends[i] if legends else s)) for i, s in enumerate(smiles)]
    pairs = [(m, lg) for m, lg in pairs if m is not None]
    if not pairs:
        return None
    img = Draw.MolsToGridImage([m for m, _ in pairs], molsPerRow=per_row, subImgSize=size, legends=[lg for _, lg in pairs])
    if path:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        img.save(path)
    return img


# ---------------------------------------------------------------- training curves
def plot_training_history(history: pd.DataFrame | str | Path, path=None):
    df = pd.read_csv(history) if not isinstance(history, pd.DataFrame) else history
    plt = _plt()
    fig, ax = plt.subplots(1, 4, figsize=(17, 3.6))
    ax[0].plot(df["epoch"], df["train_loss"], label="train")
    ax[0].plot(df["epoch"], df["val_loss"], label="val (at final beta)")
    ax[0].set(title="Loss", xlabel="epoch")
    ax[0].legend()
    ax[1].plot(df["epoch"], df["val_recon"], label="reconstruction")
    ax[1].set(title="Validation reconstruction loss", xlabel="epoch")
    ax[2].plot(df["epoch"], df["val_kl"], color="tab:red", label="KL")
    ax2 = ax[2].twinx()
    ax2.plot(df["epoch"], df["beta"], color="gray", ls="--", label="beta")
    ax[2].set(title="KL divergence and beta schedule", xlabel="epoch")
    ax[3].plot(df["epoch"], df["val_token_acc"], label="token accuracy")
    if "val_exact_match" in df:
        d = df.dropna(subset=["val_exact_match"])
        ax[3].plot(d["epoch"], d["val_exact_match"], "o-", label="exact-match reconstruction")
    ax[3].set(title="Reconstruction quality", xlabel="epoch", ylim=(0, 1.02))
    ax[3].legend()
    fig.tight_layout()
    return _save(fig, path)


# ---------------------------------------------------------------- method comparison
def plot_method_comparison(summary: pd.DataFrame, path=None):
    """Bars with error bars (std over seeds) for the headline metrics."""
    plt = _plt()
    panels = [("validity", "Validity"), ("uniqueness", "Uniqueness"), ("novelty", "Novelty (vs training set)"),
              ("novel_unique_yield", "Novel unique molecules per decoded point"),
              ("diversity_unique", "Diversity (1 - mean Tanimoto)"), ("nn_sim_to_train_novel", "Similarity of novel molecules\nto nearest training molecule")]
    methods = list(summary.index)
    colors = ["#888888" if m.startswith("random") else ("#d95f02" if m.startswith("neigh") else "#1b9e77") for m in methods]
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    for ax, (key, title) in zip(axes.ravel(), panels):
        ax.bar(range(len(methods)), summary[f"{key}_mean"], yerr=summary[f"{key}_std"].fillna(0), color=colors, capsize=3)
        ax.set_xticks(range(len(methods)))
        ax.set_xticklabels(methods, rotation=60, ha="right", fontsize=8)
        ax.set_title(title, fontsize=10)
        ax.set_ylim(0, 1.05)
    fig.suptitle("Random sampling (grey) vs neighborhood (orange) vs interpolation (green)  -  mean ± std over seeds")
    fig.tight_layout()
    return _save(fig, path)


def plot_property_distributions(train_props: dict, groups: dict[str, list[str]], path=None):
    """Histograms of MW, LogP, H-bond donors and acceptors: training set vs generated molecules."""
    plt = _plt()
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.6))
    titles = {"mw": "Molecular weight", "logp": "LogP (Crippen)", "hbd": "H-bond donors", "hba": "H-bond acceptors"}
    tables = {name: chem.descriptor_table(list(dict.fromkeys(s for s in smi if s))) for name, smi in groups.items()}
    for ax, key in zip(axes, titles):
        bins = np.histogram_bin_edges(np.concatenate([train_props[key]] + [t[key] for t in tables.values() if len(t[key])]), bins=30)
        ax.hist(train_props[key], bins=bins, density=True, histtype="stepfilled", alpha=0.25, color="black", label="QM9 train")
        for name, t in tables.items():
            if len(t[key]):
                ax.hist(t[key], bins=bins, density=True, histtype="step", linewidth=1.6, label=name)
        ax.set_title(titles[key])
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    return _save(fig, path)


# ---------------------------------------------------------------- latent space maps
def project_2d(background: np.ndarray, groups: dict[str, np.ndarray], seed: int = 0):
    """UMAP map fitted on real molecules; generated points are placed on the same map.

    UMAP keeps local neighbourhoods but distorts global distances: read the map as "who is near whom",
    not as exact geometry. Falls back to PCA if umap-learn is not installed.
    """
    try:
        import umap

        reducer = umap.UMAP(n_neighbors=30, min_dist=0.1, random_state=seed)
        bg2d = reducer.fit_transform(background)
        method = "UMAP"
    except Exception as exc:  # missing package or numba trouble
        from sklearn.decomposition import PCA

        log.warning("UMAP unavailable (%s); using PCA instead.", exc)
        reducer = PCA(n_components=2, random_state=seed).fit(background)
        bg2d, method = reducer.transform(background), "PCA"
    return bg2d, {k: reducer.transform(v) for k, v in groups.items()}, method


def plot_latent_map(gen, groups: dict[str, np.ndarray], path=None, n_background: int = 6000, max_per_group: int = 1500, seed: int = 0):
    """Real molecules coloured by size (first panel); each exploration method overlaid on the same map."""
    plt = _plt()
    smiles, mu = gen.train_sample(n_background, seed)
    heavy = chem.descriptor_table(smiles)["heavy_atoms"]
    rng = np.random.default_rng(seed)
    sub = {k: v[rng.choice(len(v), size=min(max_per_group, len(v)), replace=False)] for k, v in groups.items()}
    bg2d, g2d, method = project_2d(mu, sub, seed)

    names = list(g2d)[:5]
    fig, axes = plt.subplots(2, 3, figsize=(16, 10))
    ax = axes.ravel()
    sc = ax[0].scatter(bg2d[:, 0], bg2d[:, 1], c=heavy, s=3, cmap="viridis", alpha=0.7)
    fig.colorbar(sc, ax=ax[0], label="heavy atoms")
    ax[0].set_title(f"{method} of QM9 training molecules")
    palette = plt.get_cmap("tab10")
    for i, name in enumerate(names, start=1):
        ax[i].scatter(bg2d[:, 0], bg2d[:, 1], c="lightgray", s=2)
        ax[i].scatter(g2d[name][:, 0], g2d[name][:, 1], s=5, color=palette(i), alpha=0.6)
        ax[i].set_title(name)
    for a in ax[len(names) + 1:]:
        a.axis("off")
    fig.suptitle(f"Latent space ({method}). Gray = real molecules, colour = generated points")
    fig.tight_layout()
    return _save(fig, path)


def plot_interpolation_path(gen, smiles_a: str, smiles_b: str, steps: int = 8, path=None):
    """Picture of the molecules found while walking from A to B."""
    res = gen.interpolate([(smiles_a, smiles_b)], steps=steps)
    items = [smiles_a] + [s for s in res.smiles] + [smiles_b]
    legends = ["A (start)"] + [f"t={a:.2f}" for a in res.meta["alpha"]] + ["B (end)"]
    return draw_molecule_grid([s or "" for s in items], legends, path, per_row=5)


def plot_agent_eval(cases: pd.DataFrame, path=None):
    """Pass rates per case type, plus latency per case."""
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    rates = cases.groupby("type")[["status_ok", "tool_selection_ok", "json_valid"]].mean()
    rates.plot.bar(ax=ax[0], rot=0)
    ax[0].set(title="Automatic checks by case type", ylim=(0, 1.05), ylabel="pass rate")
    ax[1].bar(cases["id"], cases["latency_s"])
    ax[1].set(title="Latency per test case", ylabel="seconds")
    ax[1].tick_params(axis="x", rotation=90, labelsize=7)
    fig.tight_layout()
    return _save(fig, path)


# ---------------------------------------------------------------- everything the experiment needs, in one call
def make_experiment_plots(gen, results_dir: Path, ckpt_dir: Path | None = None) -> list[Path]:
    """Create all figures for a finished experiment (comparison bars, property histograms, latent map, grids)."""
    results_dir = Path(results_dir)
    figs = results_dir / "figures"
    figs.mkdir(parents=True, exist_ok=True)
    made = []
    plt = _plt()

    if ckpt_dir and (Path(ckpt_dir) / "history.csv").exists():
        plot_training_history(Path(ckpt_dir) / "history.csv", figs / "training_curves.png")
        made.append(figs / "training_curves.png")

    summary_path = results_dir / "experiment_summary.csv"
    if summary_path.exists():
        summary = pd.read_csv(summary_path, index_col=0)
        plot_method_comparison(summary, figs / "method_comparison.png")
        made.append(figs / "method_comparison.png")

        samples = {p.stem.rsplit("_seed", 1)[0]: pd.read_csv(p)["smiles"].dropna().tolist() for p in (results_dir / "samples").glob("*.csv")}
        best_neigh = max((m for m in samples if m.startswith("neighborhood")), key=lambda m: summary.loc[m, "novel_unique_yield_mean"], default=None)
        chosen = {m: samples[m] for m in ("random_prior", best_neigh, "interpolation_linear") if m in samples}
        plot_property_distributions(gen.train_props(), chosen, figs / "property_distributions.png")
        made.append(figs / "property_distributions.png")

        # novel molecules, as pictures
        for name, smi in chosen.items():
            novel = [s for s in dict.fromkeys(smi) if s not in gen.train_set][:15]
            if novel:
                draw_molecule_grid(novel, None, figs / f"grid_{name}.png")
                made.append(figs / f"grid_{name}.png")

    latents = next(results_dir.glob("latents_seed*.npz"), None)
    if latents is not None:
        data = np.load(latents)
        names = [n for n in ("random_prior", "random_aggregate", best_neigh if summary_path.exists() else None, "interpolation_linear", "interpolation_slerp") if n in data.files]
        plot_latent_map(gen, {n: data[n] for n in names}, figs / "latent_map.png")
        made.append(figs / "latent_map.png")

    pair = gen.pick_pairs(1, 0)[0]
    plot_interpolation_path(gen, pair[0], pair[1], 8, figs / "interpolation_example.png")
    made.append(figs / "interpolation_example.png")
    plt.close("all")
    return made
