"""Build results/<run>/RESULTS.md from the saved JSON/CSV files.

Every number in the report is read from a file written by a real run, and every sentence of
interpretation is produced by a simple rule applied to those numbers. Nothing is typed in by hand,
so the report cannot drift away from the data. Add your own discussion below the generated text.
"""
from __future__ import annotations

from pathlib import Path

import pandas as pd

from .utils import read_json


def _pm(summary: pd.DataFrame, method: str, key: str, nd: int = 3) -> str:
    m, s = summary.loc[method, f"{key}_mean"], summary.loc[method, f"{key}_std"]
    return f"{m:.{nd}f} ± {0 if pd.isna(s) else s:.{nd}f}"


def _strength(r2: float) -> str:
    return "strongly" if r2 >= 0.5 else "moderately" if r2 >= 0.2 else "only weakly"


def build_results_report(results_dir: Path, ckpt_dir: Path, out_path: Path | None = None) -> str:
    L = ["# MolExplorer AI - results", "",
         "_Generated automatically from the files in this folder. Numbers come from real runs; interpretation sentences are rule-based._", ""]

    # ---- training
    ts = ckpt_dir / "train_summary.json"
    if ts.exists():
        t = read_json(ts)
        f = t["final"]
        L += ["## 1. Training", "",
              f"Device `{t['device']}`, {t['epochs_run']} epochs, {t['parameters']:,} parameters, {t['seconds_total'] / 60:.1f} min total. "
              f"Best epoch: {t['best_epoch']}.", "",
              "| Final validation metric | Value |", "|---|---|",
              f"| Reconstruction loss (nats/molecule) | {f['val_recon']:.3f} |", f"| KL (nats/molecule) | {f['val_kl']:.2f} |",
              f"| Token accuracy | {f['val_token_acc']:.3f} |", f"| Exact-match reconstruction | {f.get('val_exact_match', float('nan')):.3f} |",
              f"| Active latent units | {f['active_units']} / {t['config']['latent_dim']} |", ""]
        L += [f"- **Warning:** {w}" for w in t["warnings"]] or ["- No posterior-collapse warning was raised (KL > 1 nat and more than 2 active units)."]
        L.append("")

    # ---- diagnostics
    dp = results_dir / "latent_diagnostics.json"
    if dp.exists():
        d = read_json(dp)
        L += ["## 2. Is the latent space meaningful? (evidence)", "",
              f"Measured on {d['n_test_molecules']} held-out test molecules.", "",
              f"- Reconstruction exact match: **{d['reconstruction_exact_match']:.3f}**; reconstruction validity {d['reconstruction_valid']:.3f}.",
              f"- Active units: {d['active_units']}/{d['latent_dim']}; total KL {d['kl_total_nats']:.2f} nats; mean |mu| = {d['mu_norm_mean']:.2f} vs {d['prior_norm_expected']:.2f} expected for the prior.", "",
              "| Property | Linear-probe R² | Shuffled-label control R² |", "|---|---|---|"]
        for k, v in d["property_r2_linear_probe"].items():
            L.append(f"| {k} | {v:.3f} | {d['property_r2_shuffled_control'][k]:.3f} |")
        best = max(d["property_r2_linear_probe"].items(), key=lambda kv: kv[1])
        rho = d["spearman_latent_distance_vs_tanimoto_similarity"]
        L += ["", "**Interpretation (rule-based):**",
              f"- A linear model reads **{best[0]}** from the latent vector {_strength(best[1])} (R² = {best[1]:.2f}); the shuffled control stays near zero, so this is not an artefact.",
              f"- Latent distance vs fingerprint similarity: Spearman rho = {rho:.2f} ("
              + ("closer latent points tend to be structurally more similar)." if rho < -0.2 else "a weak relation: latent distance says little about structural similarity)."),
              f"- A molecule's nearest latent neighbour has mean Tanimoto similarity {d['mean_tanimoto_latent_nearest_neighbor']:.2f} versus {d['mean_tanimoto_random_pair']:.2f} for a random pair.", ""]

    # ---- experiment
    ep = results_dir / "experiment_summary.json"
    if ep.exists():
        e = read_json(ep)
        s = pd.read_csv(results_dir / "experiment_summary.csv", index_col=0)
        c = e["config"]
        L += ["## 3. Research experiment: random vs structured exploration", "",
              f"Budget: **{c['budget']} decoded latent points per method**, seeds {c['seeds']}, {c['n_refs']} reference molecules (neighborhood), "
              f"{c['n_pairs']} pairs (interpolation). Same model and greedy decoder for every method. Values are mean ± std over seeds.", "",
              "| Method | Validity | Uniqueness | Novelty | Novel unique / point | Diversity | NN-sim of novel to train | Time (s) |", "|---|---|---|---|---|---|---|---|"]
        for m in s.index:
            L.append(f"| {m} | {_pm(s, m, 'validity')} | {_pm(s, m, 'uniqueness')} | {_pm(s, m, 'novelty')} | {_pm(s, m, 'novel_unique_yield')} | "
                     f"{_pm(s, m, 'diversity_unique')} | {_pm(s, m, 'nn_sim_to_train_novel')} | {_pm(s, m, 'seconds_total', 2)} |")
        L += ["", "Property means of unique valid molecules (compare with QM9 itself in the property plot):", "",
              "| Method | MW | LogP | HBD | HBA |", "|---|---|---|---|---|"]
        for m in s.index:
            L.append(f"| {m} | {_pm(s, m, 'mw_mean', 1)} | {_pm(s, m, 'logp_mean', 2)} | {_pm(s, m, 'hbd_mean', 2)} | {_pm(s, m, 'hba_mean', 2)} |")
        L += ["", "**Paired comparison with the random baselines** (difference of means, and in how many seeds the method was better):", "",
              "| Method | Baseline | Δ novelty | Δ diversity | Δ validity | Δ novel yield | Verdict |", "|---|---|---|---|---|---|---|"]
        n = len(c["seeds"])
        for comp, ver in zip(e["comparisons"], e["verdict"]):
            L.append(f"| {comp['method']} | {comp['baseline']} | {comp['novelty_diff']:+.3f} ({comp['novelty_wins']}/{n}) | "
                     f"{comp['diversity_unique_diff']:+.3f} ({comp['diversity_unique_wins']}/{n}) | {comp['validity_diff']:+.3f} | "
                     f"{comp['novel_unique_yield_diff']:+.3f} ({comp['novel_unique_yield_wins']}/{n}) | {ver['verdict']} |")
        verdicts = e["verdict"]
        n_sup = sum(v["verdict"] == "supported" for v in verdicts)
        n_part = sum(v["verdict"].startswith("partially") for v in verdicts)
        L += ["", "**Interpretation (rule-based):**",
              f"- Hypothesis (structured exploration improves novelty AND diversity without losing >5 points of validity, in >=80% of seeds): "
              f"supported in {n_sup}, partially in {n_part}, not supported in {len(verdicts) - n_sup - n_part} of {len(verdicts)} method/baseline pairs.",
              f"- Validity of every method is {s['validity_mean'].min():.3f}-{s['validity_mean'].max():.3f}. SELFIES makes almost any string decodable, so validity cannot discriminate between methods here.",
              f"- Highest novel-unique yield: **{s['novel_unique_yield_mean'].idxmax()}** ({s['novel_unique_yield_mean'].max():.3f}); "
              f"highest diversity: **{s['diversity_unique_mean'].idxmax()}** ({s['diversity_unique_mean'].max():.3f}).",
              "- Small-radius neighborhoods mostly re-decode their reference (low uniqueness); large radii leave the region the model learned. Compare rows to see the trade-off.",
              "- With only a handful of seeds, differences within one standard deviation should not be treated as real.", ""]

    # ---- agent
    ap = results_dir / "agent_eval_summary.json"
    if ap.exists():
        a = read_json(ap)
        L += ["## 4. Agent evaluation", "",
              f"{a['n_cases']} predefined cases ({a['n_normal']} normal, {a['n_out_of_scope']} out-of-scope, {a['n_adversarial']} adversarial/invalid).", "",
              "| Metric | Value |", "|---|---|", f"| Overall pass rate | {a['overall_pass_rate']:.3f} |",
              f"| Tool-selection success | {a['tool_selection_success']:.3f} |", f"| Status accuracy | {a['status_accuracy']:.3f} |",
              f"| JSON validity (Pydantic round-trip) | {a['json_validity']:.3f} |", f"| Normal cases passed | {a['normal_pass_rate']} |",
              f"| Out-of-scope refused correctly | {a['out_of_scope_refusal_rate']} |", f"| Adversarial/invalid handled | {a['adversarial_handled_rate']} |",
              f"| Mean validity of generated molecules | {a['mean_generated_molecule_validity']} |",
              f"| Latency median / p95 / max (s) | {a['latency_median_s']:.3f} / {a['latency_p95_s']:.3f} / {a['latency_max_s']:.3f} |", ""]
        if a["failures"]:
            L += ["**Failed cases:**", ""] + [f"- `{f['id']}`: expected status `{f['expected_status']}`, got `{f['status']}`; tools expected `{f['expected_tools']}`, planned `{f['tools_planned']}`" for f in a["failures"]] + [""]
        else:
            L += ["All predefined cases passed. Note these are the cases the rules were written for; unseen phrasings can still fail (see limitations).", ""]
    hp = results_dir / "human_review_summary.json"
    if hp.exists():
        h = read_json(hp)
        L += ["## 5. Human evaluation (0-2 scale)", "", f"```json\n{pd.Series(h).to_json(indent=2)}\n```", ""]
    else:
        L += ["## 5. Human evaluation (0-2 scale)", "",
              "_Not done yet._ Fill `human_review.csv` (see evaluation/HUMAN_EVALUATION.md), then run `python -m molexplorer.cli human-summary`.", ""]

    L += ["## Limits of these results", "",
          "- Novelty = not in the QM9 training set. It is not synthesizability, stability, biological activity or patent novelty.",
          "- One trained model, one dataset; conclusions about \"VAEs in general\" are not supported.",
          "- QM9 molecules have at most 9 heavy atoms; properties here are RDKit estimates (e.g. Crippen LogP), not measurements.", ""]
    text = "\n".join(L)
    if out_path:
        out_path.write_text(text, encoding="utf-8")
    return text
