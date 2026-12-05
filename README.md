# MolExplorer AI

A generative-AI application that trains a **Variational Autoencoder (VAE)** on the public **QM9** molecule dataset and uses its latent space to generate new molecules. It answers one research question and ships a small deterministic **tool-using agent** on top.

> **Research question.** Can structured exploration of a VAE's latent space (neighborhood sampling, interpolation) improve molecular novelty and structural diversity compared with random latent-space sampling, without substantially reducing molecular validity?

The VAE is trained from scratch in PyTorch and generates every molecule. No language model, API key or paid service is used anywhere.

*Course context: Evidence 1 - functional generative-AI application (RAG-or-agent guide). This project takes the **agent** route (4 tools, structured output) on top of a trained generative model. See [`docs/rubric_compliance.md`](docs/rubric_compliance.md).*

---

## Contents

```
molexplorer/            Python package (all code)
  data.py               QM9 download (retries), RDKit cleaning, leak-free split, SELFIES vocabulary
  model.py              the VAE (GRU encoder/decoder) and its loss
  train.py              training loop, KL annealing, checkpoints, collapse monitoring
  checkpoint.py         atomic save / safe load with clear errors
  generate.py           loads a checkpoint; random, neighborhood and interpolation exploration
  chem.py               RDKit: validity, canonical SMILES, fingerprints, descriptors, all metrics
  research.py           the experiment (random vs structured) and latent-space diagnostics
  viz.py                molecule grids, UMAP latent maps, comparison plots
  agent/                tools, Pydantic schemas, guardrails, interpreter, bounded agent loop, report
  evaluation.py         agent test harness + human-review sheet helpers
  results_report.py     builds results/<run>/RESULTS.md from the saved result files
  cli.py                command line interface
notebooks/MolExplorer_Colab.ipynb   Colab-ready notebook (also runs locally)
evaluation/             30 predefined test cases, 16 rephrased cases, human-evaluation rubric
tests/                  31 fast unit / smoke tests
docs/technical_note.md  architecture, deployment, costs, scaling/monitoring, guardrails
PERSONAL_GUIDE.md       private step-by-step guide for the author (not for evaluation)
```

## Requirements

Python 3.10+. Dependencies in `requirements.txt` (tested versions listed at the top of that file). A GPU is strongly recommended for **training** (Colab T4 is enough); everything else runs on CPU.

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Hardware is detected automatically (CUDA → Apple MPS → CPU); override with `--device cpu|cuda|mps`. All paths are relative to the repository, or to `$MOLEXPLORER_HOME` if set.

## Quick start (about 2 minutes, CPU)

```bash
python -m pytest -q                      # 31 tests, seconds
python -m molexplorer.cli smoke          # tiny end-to-end run: data -> train -> experiment -> agent evaluation
```
The smoke run uses a 4,000-molecule debug subset and 2 short epochs. **Its numbers are not research results**; it only proves the plumbing works.

## Full reproduction

```bash
# 1. Data: download QM9, clean, split 80/10/10, build vocabulary (about 1 minute)
python -m molexplorer.cli prepare

# 2. Train (GPU: Colab notebook recommended). Saves checkpoints/main/best.pt and last.pt
python -m molexplorer.cli train --run-name main --epochs 40
#    interrupted?  python -m molexplorer.cli train --run-name main --epochs 40 --resume

# 3. Evidence about the latent space
python -m molexplorer.cli diagnostics --run-name main

# 4. Research experiment: 8 exploration settings x 5 seeds x 5,000 decoded points, plots
python -m molexplorer.cli experiment --run-name main

# 5. Agent: ask something, evaluate the 30 predefined cases
python -m molexplorer.cli agent --run-name main --request "Generate 6 molecules around CCO and compute their LogP" --report
python -m molexplorer.cli evaluate-agent --run-name main

# 6. Human evaluation: fill results/main/human_review.csv (0-2 scale, see evaluation/HUMAN_EVALUATION.md), then
python -m molexplorer.cli human-summary --run-name main
python -m molexplorer.cli report --run-name main          # writes results/main/RESULTS.md
```
**In Colab:** open `notebooks/MolExplorer_Colab.ipynb`, set the runtime to GPU and run the cells top to bottom (`SMOKE = True` for a quick check first).
Train and test splits are fixed by `--seed` (default 42), so they are identical on every machine.

## Method summary

| Topic | Decision |
|---|---|
| Data | QM9 SMILES (see "Data" below). RDKit canonicalization, de-duplication **before** splitting, SELFIES round-trip check, vocabulary and maximum length from the **training split only** |
| Representation | SELFIES tokens |
| Model | Bi-GRU encoder → 64-d latent → GRU decoder that receives *z* at every step; 2.48 M parameters |
| Posterior-collapse defences | KL annealing, free bits, word dropout, *z* fed at every step; active units and KL logged every epoch with an automatic warning |
| Checkpoints | `best.pt` (lowest validation loss at the final β), `last.pt` (resume), both written atomically |
| Exploration | (1) random: prior N(0,I) **and** a Gaussian fitted to real molecules' latent codes (stricter baseline); (2) neighborhood: noise σ ∈ {0.1, 0.25, 0.5, 1} around 100 reference molecules; (3) interpolation (linear and spherical) between 100 pairs |
| Fairness | Same trained model, same greedy decoder, **same budget (5,000 decoded points)** for every method, 5 seeds, paired comparison |
| Metrics | validity, uniqueness, novelty vs training set, diversity (1 − mean Tanimoto, Morgan r=2), scaffold ratio, similarity of novel molecules to their nearest training molecule, MW / LogP / HBD / HBA, generation time |
| Latent evidence | reconstruction exact-match, active units, linear probe of properties from the latent vector (with shuffled-label control), latent distance vs Tanimoto, UMAP |

### Things to read carefully

* **Validity is almost trivially high** because SELFIES decodes any string to a valid molecule. It cannot separate the methods; novelty, uniqueness and diversity are the informative metrics.
* **Novelty only means "not in the QM9 training set."** It does **not** mean synthesizable, stable, biologically active or patentable. The agent says so in its reports.
* The hypothesis is **not assumed true**. The generated `RESULTS.md` applies a fixed rule (improvement in ≥ 80 % of seeds, validity drop ≤ 5 points) and reports "supported / partially supported / not supported" per method, including negative outcomes.

## Data

* Source: a 132,040-line QM9 SMILES list from the SELFIES repository (`raw.githubusercontent.com/aspuru-guzik-group/selfies/.../0SelectedSMILES_QM9.txt`, Apache-2.0 repository). It is a ~98.6 % copy of the 133,885 molecules of QM9 (Ramakrishnan et al., *Scientific Data* 1, 140022, 2014, released under CC0 1.0). The original has about 134 k molecules; this list is the version used by the SELFIES authors. If you want the MoleculeNet copy (about 133,885), pass it with `prepare --source-file`.
* Preprocessing results (counts at every step, split sizes, leakage check, library versions, source SHA-256) are written to `data/processed/preprocess_report.json` and `data/raw/SOURCE.json`.
* On the build machine the cleaning step gave 131,954 unique molecules from 132,040 lines (86 spelling duplicates removed, none invalid); expected split about 105.6 k / 13.2 k / 13.2 k. Your own `preprocess_report.json` is the authority.
* The download retries temporary errors (1 s, 2 s, 4 s back-off) and fails with instructions if the file cannot be obtained. `--max-molecules` exists for debugging only; it writes to a separate folder and the report marks `"subset": true`.

## The agent

Rule-based and deterministic: guardrails → interpret the sentence → plan (≤ 4 tool calls, ≤ 120 s) → for each call fill values from earlier steps, validate arguments (Pydantic), run, validate the output, inspect it (stop on failure, skip dependents if nothing valid came out, one automatic retry with a larger radius if a neighborhood returned only known molecules). Tools: `generate_molecules`, `calculate_properties`, `search_reference_molecules`, `analyze_latent_region`. Example:

```bash
python -m molexplorer.cli agent --run-name main --request "Find the 3 most similar reference molecules to CC(=O)O and analyze its latent region" --report
```
Output is validated JSON (default) or a Markdown report (`--report`).

## Evaluation

* `evaluation/test_cases.csv`: **30 predefined cases** (14 normal, 5 out-of-scope, 11 adversarial/invalid). Automatic metrics: status accuracy, tool-selection success, expected error/guardrail code, JSON validity (Pydantic round-trip), validity of generated molecules, latency. Individual results: `results/<run>/agent_eval_cases.csv`; aggregates: `agent_eval_summary.json`.
* `evaluation/test_cases_paraphrases.csv`: 16 rephrased requests written **after** the rules to probe generalization. On first contact 12/16 passed; three gaps were fixed afterwards (so this set is no longer an independent test) and the Spanish request remains a known failure.
* Human evaluation on a documented 0-2 scale: `evaluation/HUMAN_EVALUATION.md`. The code only prepares the sheet and summarizes it; **it never fills scores**.
* Research metrics for the VAE: `results/<run>/experiment_*.csv|json`, `latent_diagnostics.json`, figures in `results/<run>/figures/`.

**Results status.** This repository contains the code, tests and a verified smoke run. The full training run and the final experiment are launched by the author (they need a GPU and time), so no research numbers are quoted in this README. `python -m molexplorer.cli report` turns the real outputs into `results/<run>/RESULTS.md`.

## Limitations

* The interpreter is keyword-based and English-only; unusual phrasing is answered with "out of scope". Passing the 30 predefined cases is not evidence of broad language understanding.
* Results hold for one model on one dataset (QM9: ≤ 9 heavy atoms of C, N, O, F). Greedy decoding was used for all methods; sampling temperature is available but not part of the experiment.
* Five seeds give weak statistical evidence; differences inside one standard deviation are not claims.
* Training is not bit-for-bit reproducible across hardware (cuDNN GRU kernels); splits, generation given a checkpoint and seed, and all evaluation code are deterministic.
* Properties are RDKit estimates (Crippen LogP etc.), not measurements.

## Tests

`python -m pytest -q` covers: retries and backoff, RDKit metrics, split leakage and vocabulary, SELFIES round-trip, model forward/loss/generate, checkpoint save/load/errors and resume, the three exploration methods and determinism, Pydantic validation, agent chaining, guardrails, bounded loop, tool-crash handling, the evaluation harness and the human-review summary.
