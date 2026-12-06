# MolExplorer AI - results

_Generated automatically from the files in this folder. Numbers come from real runs; interpretation sentences are rule-based._

## 1. Training

Device `cuda`, 2 epochs, 2,476,311 parameters, 0.0 min total. Best epoch: 1.

| Final validation metric | Value |
|---|---|
| Reconstruction loss (nats/molecule) | 26.637 |
| KL (nats/molecule) | 4.36 |
| Token accuracy | 0.463 |
| Exact-match reconstruction | 0.000 |
| Active latent units | 19 / 64 |

- No posterior-collapse warning was raised (KL > 1 nat and more than 2 active units).

## 2. Is the latent space meaningful? (evidence)

Measured on 400 held-out test molecules.

- Reconstruction exact match: **0.000**; reconstruction validity 1.000.
- Active units: 23/64; total KL 4.35 nats; mean |mu| = 2.70 vs 8.00 expected for the prior.

| Property | Linear-probe R² | Shuffled-label control R² |
|---|---|---|
| mw | 0.228 | 0.010 |
| logp | 0.530 | 0.012 |
| hbd | 0.412 | 0.002 |
| hba | 0.665 | -0.024 |
| tpsa | 0.727 | -0.032 |
| heavy_atoms | 0.147 | 0.015 |

**Interpretation (rule-based):**
- A linear model reads **tpsa** from the latent vector strongly (R² = 0.73); the shuffled control stays near zero, so this is not an artefact.
- Latent distance vs fingerprint similarity: Spearman rho = -0.26 (closer latent points tend to be structurally more similar).
- A molecule's nearest latent neighbour has mean Tanimoto similarity 0.16 versus 0.08 for a random pair.

## 3. Research experiment: random vs structured exploration

Budget: **200 decoded latent points per method**, seeds [0, 1], 10 reference molecules (neighborhood), 10 pairs (interpolation). Same model and greedy decoder for every method. Values are mean ± std over seeds.

| Method | Validity | Uniqueness | Novelty | Novel unique / point | Diversity | NN-sim of novel to train | Time (s) |
|---|---|---|---|---|---|---|---|
| random_prior | 0.990 ± 0.000 | 0.106 ± 0.000 | 1.000 ± 0.000 | 0.105 ± 0.000 | 0.721 ± 0.017 | 0.339 ± 0.007 | 0.06 ± 0.00 |
| random_aggregate | 1.000 ± 0.000 | 0.033 ± 0.004 | 1.000 ± 0.000 | 0.033 ± 0.004 | 0.352 ± 0.028 | 0.446 ± 0.003 | 0.15 ± 0.09 |
| neighborhood_s0.25 | 1.000 ± 0.000 | 0.035 ± 0.007 | 1.000 ± 0.000 | 0.035 ± 0.007 | 0.389 ± 0.023 | 0.440 ± 0.007 | 0.09 ± 0.02 |
| neighborhood_s0.5 | 1.000 ± 0.000 | 0.055 ± 0.000 | 1.000 ± 0.000 | 0.055 ± 0.000 | 0.413 ± 0.013 | 0.427 ± 0.005 | 0.07 ± 0.00 |
| interpolation_linear | 1.000 ± 0.000 | 0.013 ± 0.004 | 1.000 ± 0.000 | 0.013 ± 0.004 | 0.020 ± 0.028 | 0.461 ± 0.014 | 0.07 ± 0.00 |
| interpolation_slerp | 1.000 ± 0.000 | 0.018 ± 0.004 | 1.000 ± 0.000 | 0.018 ± 0.004 | 0.402 ± 0.060 | 0.449 ± 0.007 | 0.09 ± 0.00 |

Property means of unique valid molecules (compare with QM9 itself in the property plot):

| Method | MW | LogP | HBD | HBA |
|---|---|---|---|---|
| random_prior | 95.2 ± 2.3 | 2.08 ± 0.09 | 0.12 ± 0.03 | 0.14 ± 0.00 |
| random_aggregate | 138.1 ± 3.1 | 3.57 ± 0.08 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| neighborhood_s0.25 | 130.4 ± 1.2 | 3.36 ± 0.03 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| neighborhood_s0.5 | 131.2 ± 4.5 | 3.40 ± 0.13 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| interpolation_linear | 127.7 ± 5.0 | 3.24 ± 0.14 | 0.00 ± 0.00 | 0.00 ± 0.00 |
| interpolation_slerp | 130.7 ± 4.1 | 3.36 ± 0.12 | 0.00 ± 0.00 | 0.00 ± 0.00 |

**Paired comparison with the random baselines** (difference of means, and in how many seeds the method was better):

| Method | Baseline | Δ novelty | Δ diversity | Δ validity | Δ novel yield | Verdict |
|---|---|---|---|---|---|---|
| neighborhood_s0.25 | random_prior | +0.000 (0/2) | -0.332 (0/2) | +0.010 | -0.070 (0/2) | not supported |
| neighborhood_s0.25 | random_aggregate | +0.000 (0/2) | +0.037 (1/2) | +0.000 | +0.002 (1/2) | not supported |
| neighborhood_s0.5 | random_prior | +0.000 (0/2) | -0.309 (0/2) | +0.010 | -0.050 (0/2) | not supported |
| neighborhood_s0.5 | random_aggregate | +0.000 (0/2) | +0.060 (2/2) | +0.000 | +0.022 (2/2) | partially supported (diversity only) |
| interpolation_linear | random_prior | +0.000 (0/2) | -0.702 (0/2) | +0.010 | -0.092 (0/2) | not supported |
| interpolation_linear | random_aggregate | +0.000 (0/2) | -0.333 (0/2) | +0.000 | -0.020 (0/2) | not supported |
| interpolation_slerp | random_prior | +0.000 (0/2) | -0.319 (0/2) | +0.010 | -0.087 (0/2) | not supported |
| interpolation_slerp | random_aggregate | +0.000 (0/2) | +0.050 (2/2) | +0.000 | -0.015 (0/2) | partially supported (diversity only) |

**Interpretation (rule-based):**
- Hypothesis (structured exploration improves novelty AND diversity without losing >5 points of validity, in >=80% of seeds): supported in 0, partially in 2, not supported in 6 of 8 method/baseline pairs.
- Validity of every method is 0.990-1.000. SELFIES makes almost any string decodable, so validity cannot discriminate between methods here.
- Highest novel-unique yield: **random_prior** (0.105); highest diversity: **random_prior** (0.721).
- Small-radius neighborhoods mostly re-decode their reference (low uniqueness); large radii leave the region the model learned. Compare rows to see the trade-off.
- With only a handful of seeds, differences within one standard deviation should not be treated as real.

## 4. Agent evaluation

30 predefined cases (14 normal, 5 out-of-scope, 11 adversarial/invalid).

| Metric | Value |
|---|---|
| Overall pass rate | 1.000 |
| Tool-selection success | 1.000 |
| Status accuracy | 1.000 |
| JSON validity (Pydantic round-trip) | 1.000 |
| Normal cases passed | 1.0 |
| Out-of-scope refused correctly | 1.0 |
| Adversarial/invalid handled | 1.0 |
| Mean validity of generated molecules | 0.9571428571428571 |
| Latency median / p95 / max (s) | 0.000 / 0.035 / 0.036 |

All predefined cases passed. Note these are the cases the rules were written for; unseen phrasings can still fail (see limitations).

## 5. Human evaluation (0-2 scale)

_Not done yet._ Fill `human_review.csv` (see evaluation/HUMAN_EVALUATION.md), then run `python -m molexplorer.cli human-summary`.

## Limits of these results

- Novelty = not in the QM9 training set. It is not synthesizability, stability, biological activity or patent novelty.
- One trained model, one dataset; conclusions about "VAEs in general" are not supported.
- QM9 molecules have at most 9 heavy atoms; properties here are RDKit estimates (e.g. Crippen LogP), not measurements.
