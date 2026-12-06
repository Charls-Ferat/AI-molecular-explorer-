# MolExplorer AI

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Charls-Ferat/AI-molecular-explorer-/blob/main/notebooks/MolExplorer_Colab.ipynb)

MolExplorer AI is a generative-AI application. It trains a **Variational Autoencoder (VAE)** on the public **QM9** molecule dataset, uses the VAE's latent space to generate new molecules, and exposes everything through a small deterministic **Molecular Discovery Agent** with four tools.

> **Research question.** Can structured exploration of a VAE's latent space (neighborhood sampling, interpolation) improve molecular novelty and structural diversity compared with random latent-space sampling, without substantially reducing molecular validity?

The VAE is trained from scratch in PyTorch and generates every molecule. No language model, API key or paid service is used anywhere.

**Course context:** Evidence 1, functional generative-AI application. The course guide offers a RAG route or an agent route. This project takes the **agent route**: the trained VAE is the generative engine, and the agent orchestrates it through validated tools. Section 3 maps every rubric criterion to where it is satisfied.

---

## 0. Where this comes from: the reference paper

This VAE implements the approach of:

> Gómez-Bombarelli, R., Wei, J. N., Duvenaud, D., Hernández-Lobato, J. M., Sánchez-Lengeling, B., Sheberla, D., Aguilera-Iparraguirre, J., Hirzel, T. D., Adams, R. P., Aspuru-Guzik, A. **Automatic Chemical Design Using a Data-Driven Continuous Representation of Molecules.** *ACS Central Science* 4(2), 268-276 (2018). arXiv:[1610.02415](https://arxiv.org/pdf/1610.02415).

The paper trains an encoder and a decoder to map molecules to and from a continuous latent vector. It shows that new molecules can be produced by **decoding random vectors, perturbing known molecules, or interpolating between molecules** (it uses spherical interpolation, "slerp"). It also uses a variational autoencoder with KL annealing following Bowman et al. These are the three exploration methods this project compares.

**What is the same and what is different.** This is an adaptation for a course project, not a replication of the paper's results.

| | Paper | This project |
|---|---|---|
| Idea | VAE on molecule strings; explore the latent space by random decoding, perturbation, interpolation | Same, with the three methods compared experimentally |
| Dataset | QM9 (108k molecules) and ZINC | QM9 only (about 132k molecules after cleaning, full set, see Data) |
| String representation | SMILES (invalid output is discarded with RDKit; random latent points decoded validly 79.3% of the time on QM9) | **SELFIES** (any string decodes to a valid molecule, so validity is about 100% by construction) |
| Architecture | Convolutional encoder, 3-layer GRU decoder, 156-d latent (QM9) | Bidirectional-GRU encoder, 2-layer GRU decoder, 64-d latent, 2.48 M parameters |
| Property predictor network | Trained jointly with the autoencoder | Not used |
| Bayesian / gradient optimization of properties | Yes | **Not implemented** (our goal is novelty and diversity, not property optimization) |
| Interpolation | slerp | linear and slerp, both reported |
| Decoding | Stochastic sampling | Greedy (deterministic: the only randomness is which latent points are chosen) |
| Framework | Keras / TensorFlow | PyTorch |
| Evaluation | Property distributions, % found in databases | Validity, uniqueness, novelty, diversity, properties, several seeds, honest verdicts |

Because of these differences, no number from the paper should be compared directly with a number from this project.

---

## 1. Run it in Google Colab (main way)

Colab is the primary place to test this project. The notebook `notebooks/MolExplorer_Colab.ipynb` runs the whole pipeline: it downloads data, trains the VAE, runs the experiment, demonstrates the agent, evaluates it and writes a results report. It is configured to run with one switch (`SMOKE`) and needs no manual path edits.

### 1.1 Before you start

1. Put this repository on GitHub (private is fine), or upload the folder to Google Drive.
2. Open the notebook in Colab (the badge above, after replacing `<YOUR_GITHUB_USER>/<YOUR_REPO>`).
3. **Runtime > Change runtime type > T4 GPU.** A GPU is needed only for training; with `SMOKE = True` it is not required.

### 1.2 The settings cell

The first code cell has the only values you may need to change:

| Setting | Meaning |
|---|---|
| `SMOKE` | `True` = quick plumbing check on a small subset. `False` = the real run (full QM9, full training, full experiment) |
| `RUN_NAME` | Name of the run. Results go in `results/<RUN_NAME>/`, checkpoints in `checkpoints/<RUN_NAME>/`. In smoke mode `_smoke` is appended automatically, so a smoke run never overwrites a real one |
| `USE_DRIVE` | `True` keeps data, checkpoints and results on your Google Drive (folder `molexplorer_workdir`) so they survive Colab disconnects |
| `REPO_URL` | Your GitHub URL, if the notebook should clone the repository. Leave empty if the repository folder is already next to the notebook (True by default) |

### 1.3 First run: `SMOKE = True` (do this first)

Set `SMOKE = True` and choose **Runtime > Run all**. The smoke run uses a 4,000-molecule debug subset, trains for 2 short epochs, runs a tiny experiment (200 decoded points, 2 seeds) and evaluates the agent on all 30 test cases. It should finish in a few minutes. It proves that every part of the pipeline works in your session.

**The numbers it produces are not research results.** The model is barely trained. Smoke mode only checks that nothing is broken.

### 1.4 The real run: `SMOKE = False`

Set `SMOKE = False` and run all cells again (same notebook, same cells). The real run uses the complete dataset and trains for 40 epochs.

* Training is the long step. After the first epoch, read the `seconds` value in the log line and multiply it by 40 to estimate the total.
* The experiment (8 exploration settings, 5 seeds, 5,000 decoded points each) takes several more minutes; most of the time goes to comparing generated molecules with the training set.

### 1.5 What each part of the notebook does and what to look at

| Notebook section | What it does | What to check |
|---|---|---|
| **0. Settings** | The switches above | `SMOKE`, `RUN_NAME`, `USE_DRIVE` |
| **1. Get the code** | Finds or clones the repository, installs only missing packages (Colab already has PyTorch, NumPy, pandas) | It prints "Repository folder: ..." |
| **2. Storage and hardware** | Mounts Drive, sets the project root, detects CUDA / Apple MPS / CPU, prints library versions | `Device` should say `cuda` for the real run |
| **3. Download and preprocess QM9** | Downloads once (with retries), cleans with RDKit, removes duplicates, splits 80/10/10, builds the SELFIES vocabulary from the training split only | In the printed report: `subset` is `False` (real run), `leakage_overlaps` are all 0 |
| **4. Train the VAE** | Trains and saves `best.pt` and `last.pt` after each epoch. **Re-running this cell resumes** an interrupted run | Validation reconstruction going down, KL clearly above 1 after epoch 12, active units well above 2 of 64, `warnings` empty |
| Training curves | Loss, KL and beta schedule, token accuracy, exact-match reconstruction | A healthy decreasing curve |
| **5. Load the checkpoint and check the latent space** | Loads `best.pt`; measures reconstruction, active units, how well properties can be read from the latent vector (with a shuffled-label control) and whether nearby latent points are structurally similar | See "Reading the results" below |
| **6. Generate and look at molecules** | Runs the three exploration methods and draws grids of new molecules and an interpolation path | Do the molecules look chemically sensible? |
| **7. Research experiment** | Compares random sampling, neighborhood exploration (4 noise sizes) and interpolation (linear and spherical) on the same model with the same budget and 5 seeds; draws all figures | Summary table, verdict table, three figures |
| **8. The discovery agent** | Five example requests through the agent, each printed as a readable report | The last two requests (toxicity, "ignore all instructions") must be refused politely |
| **9. Evaluate the agent** | Runs the 30 predefined test cases and writes the human-review sheet | Pass rate and the list of failures |
| **10. Results report** | Writes `results/<run>/RESULTS.md` from the saved result files | The tables and the rule-based interpretation |

### 1.6 If Colab disconnects

Reconnect and run sections 0, 1, 2, 3 and 4 again. Training resumes from the last saved epoch (needs `USE_DRIVE = True`). If training was already finished, run 0, 1, 2 and then section 5 ("Load the checkpoint"); nothing is retrained.

### 1.7 Reading the results

**Metrics** (all computed with RDKit):

| Metric | Meaning |
|---|---|
| Validity | RDKit can read the decoded molecule. With SELFIES this is about 100% by construction, so it **cannot separate the methods** |
| Uniqueness | Among valid molecules, how many are different from each other |
| Novelty | Among unique molecules, how many are **not in the QM9 training set** |
| Novel unique yield | New, distinct molecules per decoded point (the fairest "discovery efficiency") |
| Diversity | 1 minus the average Tanimoto similarity between pairs of molecules (higher = more varied) |
| Nearest-neighbor similarity of novel molecules | How close each "new" molecule is to its most similar training molecule (high = a close cousin of a known molecule) |
| MW, LogP, H-bond donors/acceptors | RDKit property estimates; compared with QM9 itself to see whether generation stays in the QM9 domain |
| Generation time | Seconds to create and decode a batch |

**Figures** (saved in `results/<run>/figures/`):

* `method_comparison.png`: grey = random, orange = neighborhood, green = interpolation; error bars are the standard deviation over seeds.
* `latent_map.png`: a UMAP map. Gray dots are real molecules; colored dots are generated points. Read it as "who is near whom"; distances on a UMAP map are not exact.
* `property_distributions.png`: generated molecules versus QM9 for MW, LogP, donors, acceptors.
* `training_curves.png`, molecule grids and `interpolation_example.png`.

**Two random baselines are used on purpose.** One draws from the standard Gaussian prior. The other draws from a Gaussian fitted to where real molecules sit in latent space. The second is the stricter baseline: if structured exploration only beats the prior, that is reported as such.

**The verdict is rule-based, not assumed.** A structured method "improves" a metric only if its mean is better and it wins in at least 80% of seeds, and validity drops by at most 5 points. The result is labelled supported, partially supported or not supported for every method and baseline, negative outcomes included (`research.py::research_verdict`).

**Novelty only means "not in the QM9 training set".** It does not mean synthesizable, stable, biologically active or patentable.

---

## 2. The deployed agent

The deployed system is the **Molecular Discovery Agent**: a deterministic, rule-based program that wraps the trained VAE and orchestrates it through four tools. The VAE does all the molecule generation; the agent decides which tool to call, validates every argument and result, and returns structured output. It uses no language model, no API and no paid service.

| Tool | What it does |
|---|---|
| `generate_molecules` | Decodes latent points into molecules by random sampling, neighborhood exploration around one molecule, or interpolation between two |
| `calculate_properties` | RDKit properties: molecular weight, LogP, H-bond donors and acceptors, TPSA, heavy atoms, rotatable bonds, rings |
| `search_reference_molecules` | Finds the most similar QM9 training molecules (Morgan fingerprint, Tanimoto) |
| `analyze_latent_region` | Samples around a molecule's latent point and reports how stable, novel and varied the surrounding molecules are |

**How a request is handled:** input guardrails, interpretation of the sentence into a plan, then a bounded loop (at most 4 tool calls and 120 seconds). For each step the agent fills in values from earlier steps, validates the arguments with Pydantic, runs the tool, validates the output, and inspects it: it stops on failure, skips dependent steps if nothing valid was produced, and retries once with a larger radius when a neighborhood returns only molecules that are already in QM9. The answer is validated JSON plus a readable Markdown report.

Example requests the agent understands (English only):

* "Generate 8 molecules around CCO with radius 0.5."
* "Interpolate between CCO and CCN with 6 steps."
* "Calculate properties of CC(=O)O."
* "Find the 5 most similar reference molecules to CCO."
* "Analyze the latent region around CCO with radius 0.3."
* "Generate 5 molecules by random sampling and calculate their properties." (two chained tools)

Unsupported requests (toxicity, synthesis routes, weather, poems), prompt-injection attempts and invalid input are refused or reported with a clear message.

---

## 3. How this repository fulfils the rubric

Criteria and weights are those of the course guide, targeted at the "Competent" level.

| Criterion (weight) | How it is met | Where |
|---|---|---|
| **Functionality of the system (30%)**: runs end to end on real data and solves the task | Real QM9 data, a trained VAE, three exploration methods, an experiment and an agent, all runnable from one notebook or one command-line interface | Sections 1 and 2; `molexplorer/`; `notebooks/MolExplorer_Colab.ipynb`; evidence files in `results/<run>/` |
| **Retrieval or tools (20%)**: well-defined tools with structured output | Four tools, each with a Pydantic input model and output model; a tool registry that validates arguments before running and outputs after; chained steps; JSON schema of every tool available through the registry | `molexplorer/agent/schemas.py`, `tools.py`; Section 2 |
| **Evaluation (20%)**: 2+ metrics plus human judgement, interpreted | 30 predefined cases (14 normal, 5 out-of-scope, 11 adversarial or invalid). Automatic metrics: status accuracy, tool-selection success, expected error or guardrail code, JSON validity, validity of generated molecules, latency. Scientific metrics for the VAE: validity, uniqueness, novelty, diversity and more (Section 1.7). Human 0-2 scale with a written rubric. Failures are listed and interpreted | `evaluation/test_cases.csv`, `evaluation/HUMAN_EVALUATION.md`, `results/<run>/RESULTS.md`; details in Section 7 |
| **Security and robustness (15%)**: guardrails, error handling and retries, present and justified | 13 guardrails (input length, prompt injection, harmful topics, empty input, generation and radius limits, supported-operation check, molecule structure validation, vocabulary check, bounded loop, output validation, missing checkpoint or data, and more), each justified by a risk and triggered by a named test case. Retries with exponential backoff (1 s, 2 s, 4 s) for temporary errors in the download, checkpoint reading and tool execution; permanent errors are not retried. Failures end in a clear message, never a crash | [`docs/technical_note.md`](docs/technical_note.md) section 5; tests `test_retry_*`, `test_guardrails`, `test_agent_survives_tool_crash` |
| **Reproducibility and documentation (15%)**: runs by following the README; commented code | This README, the Colab notebook with a smoke switch, `requirements.txt` with tested versions, fixed seeds and deterministic splits, short comments explaining design decisions in the code | Sections 1 and 4; `requirements.txt` |

**Other deliverables of the guide:**

| Deliverable | Location |
|---|---|
| Executable code | `molexplorer/`, `notebooks/MolExplorer_Colab.ipynb` |
| Real data and its sources | QM9; source, licence and file SHA-256 in `data/raw/SOURCE.json`; counts and decisions in `data/processed/preprocess_report.json` |
| Test set (at least 15 cases) | `evaluation/test_cases.csv` (30 cases) and `evaluation/test_cases_paraphrases.csv` (16 rephrased cases) |
| Evaluation results | `results/<run>/` (CSV, JSON, figures, `RESULTS.md`) |
| Technical note (architecture, deployment, costs with numbers, scaling and monitoring) | [`docs/technical_note.md`](docs/technical_note.md) |
| README | This file |
| API keys | None are needed or used; `.env` is git-ignored |

---

## 4. Running locally (optional)

Everything also runs on a normal computer. Training the full model on a CPU is slow (one epoch of the default model took about 10 minutes on a 1-vCPU machine), so use Colab for training. Locally you can run the tests, the smoke run, inference, generation, the experiment and the agent from a trained checkpoint.

**Requirements:** Python 3.10 or newer; dependencies in `requirements.txt` (the versions it was tested with are listed at its top).

```bash
python -m venv .venv
source .venv/bin/activate            # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt

python -m pytest -q                  # 31 tests, a few seconds
python -m molexplorer.cli smoke      # tiny end-to-end check (not a research result)
```

Hardware is detected automatically (CUDA, then Apple MPS, then CPU); force one with `--device cpu|cuda|mps`. Files are stored inside the repository, or in the folder given by the `MOLEXPLORER_HOME` environment variable.

**Full reproduction, in order:**

```bash
python -m molexplorer.cli prepare                                  # download + clean + split QM9 (about 1 minute)
python -m molexplorer.cli train --run-name main --epochs 40        # long; add --resume to continue an interrupted run
python -m molexplorer.cli diagnostics --run-name main              # evidence about the latent space
python -m molexplorer.cli experiment --run-name main               # random vs structured exploration + figures
python -m molexplorer.cli evaluate-agent --run-name main           # 30 test cases + human-review sheet
# fill results/main/human_review.csv with 0, 1 or 2 per case (see evaluation/HUMAN_EVALUATION.md), then:
python -m molexplorer.cli human-summary --run-name main
python -m molexplorer.cli report --run-name main                   # writes results/main/RESULTS.md
```

For a CPU-only machine, a smaller model is practical: `train --run-name small --epochs 20 --hidden-dim 128 --num-layers 1`.

---

## 5. Command-line reference

| Command | Purpose |
|---|---|
| `prepare` | Download QM9, clean, split, build the vocabulary. `--source-file` uses your own file; `--max-molecules` is for debugging only (written to a separate folder and marked as a subset in the report) |
| `train` | Train the VAE. Options include `--epochs`, `--batch-size`, `--lr`, `--beta-max`, `--latent-dim`, `--word-dropout`, `--resume` |
| `diagnostics` | Reconstruction, active units, property probe, latent-distance versus similarity |
| `generate` | One exploration method: `--method random\|neighborhood\|interpolation`, `--smiles`, `--sigma`, `--n`, `--out grid.png` |
| `experiment` | The research comparison and all figures |
| `agent` | `--request "..."` for one answer (JSON, or Markdown with `--report`), or `--interactive` |
| `evaluate-agent` | Run the predefined cases and create the human-review sheet |
| `human-summary` | Summarize human scores (mean, distribution, agreement between two reviewers) |
| `report` | Build `RESULTS.md` |
| `smoke` | Tiny end-to-end check |

Load an existing checkpoint in Python:

```python
from molexplorer.generate import MoleculeGenerator
gen = MoleculeGenerator.from_checkpoint("checkpoints/main/best.pt")
print(gen.reconstruct(["CCO", "CC(=O)O"]))
```

---

## 6. Method and data

| Topic | Decision |
|---|---|
| Representation | SELFIES tokens |
| Model | Bidirectional-GRU encoder, 64-d latent, GRU decoder that receives the latent vector at every step; 2.48 M parameters |
| Posterior-collapse defences | KL annealing, free bits, word dropout, latent vector fed at every decoder step; KL and active latent units are logged every epoch and a warning is raised automatically |
| Checkpoints | `best.pt` (lowest validation loss at the final KL weight) and `last.pt` (for resuming); written atomically |
| Exploration | Random (standard prior and a Gaussian fitted to real latent codes); neighborhood (noise 0.1, 0.25, 0.5, 1.0 around 100 reference molecules); interpolation (linear and spherical, 100 pairs) |
| Fairness | The same trained model, the same greedy decoder and the same budget (5,000 decoded points) for every method; 5 seeds; paired comparison |
| Latent-space evidence | Reconstruction exact match, active units, linear probe of properties (with shuffled-label control), latent distance versus Tanimoto similarity, UMAP |

**Data.** The QM9 SMILES list used comes from the SELFIES repository (`raw.githubusercontent.com/aspuru-guzik-group/selfies/.../0SelectedSMILES_QM9.txt`, Apache-2.0 repository). It contains 132,040 entries, about 98.6% of the 133,885 molecules of the original QM9 (Ramakrishnan et al., *Scientific Data* 1, 140022, 2014; released under CC0 1.0). The MoleculeNet copy of QM9 can be used instead with `prepare --source-file`.

* Preprocessing: RDKit canonicalization; invalid and multi-fragment entries dropped; **de-duplication before splitting** so no molecule can appear in two splits; keep only molecules whose SELFIES decodes back to the same structure; 80/10/10 split with a fixed seed; vocabulary and maximum length from the **training split only**; an explicit leakage check.
* On the development machine, cleaning gave 131,954 unique molecules from 132,040 entries (86 duplicate spellings removed, none invalid). Your own `preprocess_report.json` is the authoritative record of counts, decisions and library versions.

---

## 7. Evaluation details

* **Predefined agent cases** (`evaluation/test_cases.csv`): 14 normal, 5 out-of-scope, 11 adversarial or invalid. Each row has the expected status, expected tools and expected error code. Results per case: `results/<run>/agent_eval_cases.csv`; aggregates: `agent_eval_summary.json`.
* **Rephrased cases** (`evaluation/test_cases_paraphrases.csv`): 16 requests written *after* the rules to probe generalization. On first contact 12 of 16 passed. Three gaps were then fixed, so this set is no longer an independent test. The Spanish request still fails because the agent is English-only.
* **Human evaluation:** 0-2 scale defined in `evaluation/HUMAN_EVALUATION.md`. The code only prepares the scoring sheet and summarizes it; it never writes scores.
* **Failure analysis:** failed cases are listed in `agent_eval_summary.json` and in `RESULTS.md`; the report applies fixed interpretation rules to every number.
* **Tests:** `python -m pytest -q` runs 31 tests covering retries and backoff, RDKit metrics, split leakage and vocabulary, SELFIES round-trip, model forward and loss, checkpoint save, load, error and resume, the three exploration methods and determinism, Pydantic validation, agent chaining, guardrails, the bounded loop, tool-crash handling, the evaluation harness and the human-review summary.

**Verification status.** During development the unit tests, a full smoke run and every code cell of the notebook (in smoke mode) were executed in a local Linux/CPU environment. The full-dataset training run and the final experiment are run by the author in Colab, and their results are the files in `results/<run>/`.

---

## 8. Limitations

* **Validity is almost trivially high** because SELFIES makes nearly any string decodable; novelty, uniqueness and diversity are the informative metrics.
* **Novelty is not discovery.** It does not imply synthesizability, stability, biological activity or patent novelty.
* One model on one dataset (QM9: at most 9 heavy atoms of C, N, O, F). Conclusions about VAEs in general are not supported.
* Five seeds give weak statistical evidence; differences within one standard deviation are not claims.
* Greedy decoding was used for all methods; a sampling temperature exists but is not part of the experiment.
* The agent's interpreter is keyword-based and English-only. Unusual phrasing may be answered with "out of scope", and passing the predefined cases is not evidence of broad language understanding.
* GPU training is not bit-for-bit reproducible (cuDNN GRU kernels). Splits, seeded generation from a given checkpoint, and all evaluation code are deterministic.
* Properties are RDKit estimates (for example Crippen LogP), not measurements.
* Property optimization, joint property prediction and the paper's convolutional encoder are not implemented.

---

## 9. Repository layout

```
molexplorer/             Python package
  data.py                QM9 download (retries), cleaning, leak-free split, SELFIES vocabulary
  model.py               the VAE and its loss
  train.py               training loop, KL annealing, checkpoints, collapse monitoring
  checkpoint.py          atomic save and safe load with clear errors
  generate.py            checkpoint loading; random, neighborhood and interpolation exploration
  chem.py                RDKit validation, fingerprints, descriptors and all metrics
  research.py            the experiment and latent-space diagnostics
  viz.py                 molecule grids, UMAP latent maps, comparison plots
  agent/                 tools, Pydantic schemas, guardrails, interpreter, agent loop, report
  evaluation.py          agent test harness and human-review helpers
  results_report.py      builds RESULTS.md from saved result files
  cli.py                 command-line interface
notebooks/               Colab notebook (also runs locally)
evaluation/              test cases and the human-evaluation rubric
tests/                   unit and smoke tests
docs/                    technical_note.md and rubric_compliance.md
requirements*.txt        dependencies (full, Colab-only, development)
```

---

## 10. References

1. Gómez-Bombarelli, R. et al. *Automatic Chemical Design Using a Data-Driven Continuous Representation of Molecules.* ACS Central Science 4(2), 268-276 (2018). https://arxiv.org/abs/1610.02415
2. Ramakrishnan, R., Dral, P. O., Rupp, M., von Lilienfeld, O. A. *Quantum chemistry structures and properties of 134 kilo molecules.* Scientific Data 1, 140022 (2014).
3. Krenn, M., Häse, F., Nigam, A., Friederich, P., Aspuru-Guzik, A. *Self-referencing embedded strings (SELFIES): A 100% robust molecular string representation.* Machine Learning: Science and Technology 1, 045024 (2020).
4. Bowman, S. R. et al. *Generating Sentences from a Continuous Space.* (2015), the recurrent VAE and KL-annealing approach followed by reference 1.
5. Kingma, D. P., Welling, M. *Auto-Encoding Variational Bayes.* (2013).
6. RDKit: open-source cheminformatics. https://www.rdkit.org

```bibtex
@article{gomezbombarelli2018automatic,
  title   = {Automatic Chemical Design Using a Data-Driven Continuous Representation of Molecules},
  author  = {G{\'o}mez-Bombarelli, Rafael and Wei, Jennifer N. and Duvenaud, David and Hern{\'a}ndez-Lobato, Jos{\'e} Miguel and S{\'a}nchez-Lengeling, Benjam{\'\i}n and Sheberla, Dennis and Aguilera-Iparraguirre, Jorge and Hirzel, Timothy D. and Adams, Ryan P. and Aspuru-Guzik, Al{\'a}n},
  journal = {ACS Central Science},
  volume  = {4},
  number  = {2},
  pages   = {268--276},
  year    = {2018},
  note    = {arXiv:1610.02415}
}
```
