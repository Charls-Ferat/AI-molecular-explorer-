# Compliance matrix - Evidence 1 rubric ("Guía de la Evidencia 1")

Status legend: **Done** = implemented and verified here; **Needs your run** = code is ready and tested, but the evidence file only exists after you train / evaluate (nothing is pre-filled or invented).

## Rubric criteria (level targeted: Competente 3, with the guide's "Sobresaliente" suggestions)

| Criterion (weight) | Rubric "Competente" | How this project meets it | Evidence | Status |
|---|---|---|---|---|
| **Funcionalidad del sistema (30 %)** | Runs end to end on real data and solves the task | Real QM9 → clean → train VAE → generate → validate/measure → agent; one CLI and one notebook | `README.md`, `notebooks/MolExplorer_Colab.ipynb`, `python -m molexplorer.cli smoke` (verified, 31 tests) | Done (smoke); full training **Needs your run** |
| **Recuperación o herramientas (20 %)** | Well-defined tools with structured output | 4 tools with Pydantic input and output models, JSON schemas via `ToolRegistry.describe()`, validated chaining (`$generated`) | `molexplorer/agent/schemas.py`, `tools.py`; tests `test_tools_validate_arguments`, `test_agent_chains_tools...` | Done |
| **Evaluación (20 %)** | 2+ metrics + human criterion, interpreted | Agent: status accuracy, tool selection, error-code match, JSON validity, molecule validity, latency; VAE: validity, uniqueness, novelty, diversity, scaffold ratio, NN-similarity, properties, time. Human 0-2 scale. Rule-based interpretation + your paragraph. 30 cases (14 normal / 5 out-of-scope / 11 adversarial) | `evaluation/`, `results/<run>/RESULTS.md` | Harness Done; scores and interpretation **Need your run** |
| **Seguridad y robustez (15 %)** | Guardrails + error handling + retries, present and justified | 13 guardrails, each with a triggering test case; retries with exponential backoff (download, checkpoint read, tool execution for temporary errors); graceful errors; bounded loop; plan B: clear message instead of crash | `docs/technical_note.md` §5; tests `test_retry_*`, `test_guardrails`, `test_agent_survives_tool_crash` | Done |
| **Reproducibilidad y documentación (15 %)** | Runs by following the README; commented code | README + notebook + pinned tested versions + seeds + deterministic splits; short comments on design decisions | `README.md`, `requirements.txt` | Done; the guide's clean-environment run is **yours to do** |

## "Sobresaliente" suggestions from the guide

| Suggestion | Status |
|---|---|
| Compare two configurations with the same metrics | Supported (random vs 4 neighborhood radii vs 2 interpolation modes is built in). Comparing two *training* configurations: train two runs and run `experiment` on both (PERSONAL_GUIDE §14) - **Needs your run** |
| Analyse failures, not only count them | `agent_eval_summary.json` lists failures; first paraphrase run: 12/16 with causes documented in README; interpret yours in RESULTS.md |
| Justify each guardrail with a test that triggers it | Done (technical note §5) |

## Guide's deliverables table

| Piece | Location |
|---|---|
| Executable code | `molexplorer/`, notebook |
| Corpus / tools | QM9 (real, source + SHA-256 recorded) / 4 tools |
| Test set (≥ 15) | `evaluation/test_cases.csv` (30) + `test_cases_paraphrases.csv` (16) |
| Evaluation results | `results/<run>/` - **Needs your run** |
| Technical note (1-2 pages) | `docs/technical_note.md` (3 blanks for your GPU numbers) |
| README | `README.md` |
| Peer review (step 8) | Yours, after submission |

## Guide's "errores frecuentes" check

| Error | Avoided? |
|---|---|
| Invented / AI-generated corpus | Yes, real QM9 |
| Test cases written after tuning | **Partly**: the 30 cases came from the guide's pattern first, but I had them in view while writing the agent rules. The 16 paraphrases are the honest check; do not edit either file to force passes |
| Metrics without interpretation | Rule-based text generated; add your own |
| Notebook only runs in your session | Tested stage by stage; do the clean-runtime test yourself |
| API key in code | No keys exist |
| Guardrails never tested | Each has a case |

## Your additional requirements (project brief) - quick map

| Requirement | Status |
|---|---|
| Real VAE trained on full QM9, no LLM-invented structures | Done in code; **full training is yours to launch** |
| Documented preprocessing, leak-free splits, counts, licences | Done (`preprocess_report.json`, README Data) |
| Checkpoints save/load, reproducible inference | Done (atomic saves, resume, tests) |
| Posterior-collapse defences | Done (annealing, free bits, word dropout, z at every step, monitoring + warning) |
| 3 exploration methods, same model and budget | Done |
| Validity / uniqueness / novelty / diversity / properties / time | Done |
| UMAP + visualizations, structure grids | Done (UMAP with PCA fallback) |
| Honest reporting incl. negative results; novelty ≠ synthesizability etc. | Done (rule-based verdict, report footers) |
| Deterministic agent, 4 tools, Pydantic, bounded loop | Done |
| Colab + local, auto hardware detection, no hard-coded paths | Done (`MOLEXPLORER_HOME`, CUDA/MPS/CPU) |
| ≥ 15 cases: ≥ 10 normal, ≥ 3 out-of-scope, ≥ 2 adversarial; human 0-2 | Done (30 cases); scores are yours |
| README, PERSONAL_GUIDE, technical note, requirements, no secrets | Done |
