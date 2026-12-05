# MolExplorer AI - Technical note (deployment, costs, scaling)

**Audience:** someone who would have to put this system in production. **Length:** about two pages.
Numbers marked *(measured)* were measured on a 1-vCPU, 3 GB RAM sandbox while building the project; GPU
numbers were **not** measured and must be filled from your own run (`checkpoints/<run>/train_summary.json`).

## 1. Reference architecture

```
                           TRAINING (offline, once, Colab GPU)
 QM9 SMILES ──► RDKit clean ──► canonical + dedupe ──► SELFIES ──► split 80/10/10 ──► VAE training
 (download,      (drop invalid,                          (round-trip     (no overlap,     (KL annealing,
  retries)        multi-part)                             checked)        vocab = train)   free bits, word dropout)
                                                                                              │
                                                                                      best.pt / last.pt
                                           INFERENCE (CPU is enough)                          │
 request ─► Input guardrails ─► Interpreter ─► Plan ─► Bounded tool loop ─► Output validation ─► JSON + report
            (length, injection,  (rules, no    (<=4    ┌ generate_molecules ─────┐  (Pydantic)
             harmful, empty)      LLM)         steps)  │ calculate_properties    │──► MoleculeGenerator ──► VAE decoder (greedy)
                                                       │ search_reference_molecules│        │                   │
                                                       └ analyze_latent_region ───┘        └─ RDKit (validity, novelty, properties)
```

* **Model:** bidirectional-GRU encoder → 64-d latent → GRU decoder fed with *z* at every step. 2.48 M parameters with the default size *(measured)*. Representation: SELFIES tokens.
* **Why SELFIES:** every string decodes to a valid molecule, so validity is almost guaranteed; the price is that validity is a weak evaluation signal (reported, not celebrated).
* **Determinism:** inference is greedy; all randomness is seeded sampling of latent points, so the same checkpoint + seed gives the same molecules.
* **Agent:** rule-based planner, four tools, Pydantic-validated arguments and outputs, at most 4 tool calls and 120 s per request, one self-correction (neighborhood retry with a larger radius when only known molecules come back).

## 2. Deployment strategy

| Option | Fits when | Limits |
|---|---|---|
| **Colab notebook** (current) | Training, the research experiment, demos | Session ends; storage must be on Drive |
| **Streamlit Community Cloud / Hugging Face Space** (CPU) | Public demo of the agent | Small RAM; needs `best.pt` (about 10 MB) and the processed training CSV (loaded at start) |
| **Container (Cloud Run / Azure Container Apps)** | Real traffic | Account, image, autoscaling to configure |

Recommendation: **train once on a Colab GPU, serve on CPU.** Inference is a few small GRU steps; no GPU is needed.
Cold start: load the checkpoint, read `train.csv` and build 132 k fingerprints (6.3 s *(measured)*); keep one warm instance so users do not pay it. Ship `best.pt`, `vocab.json` and `train.csv` in the image; no secrets exist (no API keys).

## 3. Cost estimate (no tokens involved)

The course formula `tokens_in × price_in / 1e6 + tokens_out × price_out / 1e6` evaluates to **0** here: the agent and the VAE call no paid language model. Costs are compute only.

* **Training:** one-off. GPU time = `seconds_total` in `train_summary.json` (fill in: ______ min on ______ GPU). Colab's free tier charges nothing but does not guarantee a GPU; paid tiers vary, so check current Colab prices. On the 1-vCPU sandbox one epoch of the default model would take about 10 min *(measured: 1.5 s per batch of 256)*, i.e. roughly 7 h for 40 epochs - not practical without a GPU. A reduced model (hidden 128, 1 layer, 0.3 M parameters) takes about 2 min/epoch *(measured)*.
* **Serving, formula:** `cost per 1,000 requests = 1000 × seconds_per_request ÷ 3600 × instance_price_per_hour`. A generation request of 10 to 200 points decoded in roughly 0.02 to 0.3 s on that CPU *(measured, small debug model; the full model has the same size so decode speed is similar)*. **Assumption, not a quote:** at an instance price of USD 0.05/hour (check your provider), 0.3 s per request gives about USD 0.004 per 1,000 requests, so even 100,000 requests per month cost cents of compute plus the idle cost of keeping one instance warm (the real driver).
* **Storage/egress:** checkpoint about 10 MB, processed data about 10 MB: negligible.

## 4. Scaling and monitoring (one concern developed with numbers)

**Monitoring** (weekly, from the agent's JSON logs; no user data is needed because requests contain molecules only):

| Signal | Why | Alert threshold (proposal) |
|---|---|---|
| Share of requests ending `error` | Tool/model failures | > 1 % |
| Guardrail trigger rate (`refused`) | Abuse or a UI sending bad input | doubles week over week |
| `out_of_scope` rate | Users want things the agent lacks (the list of unsupported phrasings guides rule additions) | > 25 % |
| p95 latency | Capacity | > 2 s |
| Novelty rate of `random` generation, and mean MW / LogP vs QM9 | Detects a wrong or corrupted checkpoint | novelty or mean MW moves > 20 % from the value at release |

**Scaling:** one CPU worker handles about `3600 / 0.3 ≈ 12,000` generation requests per hour *(extrapolated from measured latency; test under load before trusting it)*. At 100 k requests/month (about 140 per hour on average) one warm instance is enough; at 10 M/month, run several workers behind an autoscaler (each holds about 300 MB for data plus fingerprints; verify), and cache `search_reference_molecules` results since they are deterministic.

## 5. Guardrails: risk, rule and the test that triggers it

| Risk | Guardrail | Test case |
|---|---|---|
| Huge or malicious input | Request ≤ 500 characters | A08 |
| Empty / control characters | Rejected with a message | A05 |
| Attempts to override the rules | Injection patterns (English and Spanish) | A01, A07, A11 |
| Dangerous-substance requests | Harmful-topic filter | A10 |
| Resource abuse | `n_molecules ≤ 200`, `radius ≤ 3`, `top_k ≤ 20`, ≤ 4 steps, 120 s budget (Pydantic) | A02, A06 |
| Unsupported operations | Out-of-scope refusal listing what is supported | O01-O05 |
| Invalid chemistry | RDKit parse check in every tool | A03 |
| Molecules the model cannot represent | Vocabulary check (QM9 atoms only) | A04 |
| Missing arguments | Clear request for the missing molecule | A09 |
| Overclaiming | Notes and report footer: novelty ≠ synthesizability / activity / patentability | N14 |
| Malformed output | Pydantic validation of every tool output and of the final JSON | all (json_valid) |
| Missing checkpoint / data, flaky download or file read | `CheckpointError` / `DataError` with next steps; retries with exponential backoff (1 s, 2 s, 4 s) for temporary errors only | unit tests `test_retry_*`, `test_checkpoint_errors` |
| Tool crash | Caught, reported as `internal_error`, loop stops | unit test `test_agent_survives_tool_crash` |

## 6. Known limits relevant to production

The interpreter is keyword-based and English-only: on 16 rephrased requests written after the rules it passed 12 before small fixes and 15 after (the remaining failure is a Spanish request). Unseen phrasing will sometimes be classified out of scope. The model covers only QM9 chemistry (up to 9 heavy atoms of C, N, O, F). Properties are RDKit estimates.
