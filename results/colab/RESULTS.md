# MolExplorer AI \- results

*Generated automatically from the files in this folder. Numbers come from real runs; interpretation sentences are rule-based.*

## 1\. Training

Device `cuda`, 40 epochs, 2,476,311 parameters, 9.2 min total. Best epoch: 39\.

| Final validation metric | Value |
| :---- | :---- |
| Reconstruction loss (nats/molecule) | 0.325 |
| KL (nats/molecule) | 25.87 |
| Token accuracy | 0.993 |
| Exact-match reconstruction | 1.000 |
| Active latent units | 64 / 64 |

- No posterior-collapse warning was raised (KL \> 1 nat and more than 2 active units).

## 2\. Is the latent space meaningful? (evidence)

Measured on 3000 held-out test molecules.

- Reconstruction exact match: **0.998**; reconstruction validity 1.000.  
- Active units: 64/64; total KL 25.73 nats; mean \|mu\| \= 4.63 vs 8.00 expected for the prior.

| Property | Linear-probe R² | Shuffled-label control R² |
| :---- | :---- | :---- |
| mw | 0.804 | 0.012 |
| logp | 0.729 | \-0.014 |
| hbd | 0.492 | \-0.010 |
| hba | 0.802 | \-0.011 |
| tpsa | 0.789 | \-0.004 |
| heavy\_atoms | 0.854 | \-0.007 |

**Interpretation (rule-based):**

- A linear model reads **heavy\_atoms** from the latent vector strongly (R² \= 0.85); the shuffled control stays near zero, so this is not an artefact.  
- Latent distance vs fingerprint similarity: Spearman rho \= \-0.29 (closer latent points tend to be structurally more similar).  
- A molecule's nearest latent neighbour has mean Tanimoto similarity 0.25 versus 0.08 for a random pair.

## 3\. Research experiment: random vs structured exploration

Budget: **5000 decoded latent points per method**, seeds \[0, 1, 2, 3, 4\], 100 reference molecules (neighborhood), 100 pairs (interpolation). Same model and greedy decoder for every method. Values are mean ± std over seeds.

| Method | Validity | Uniqueness | Novelty | Novel unique / point | Diversity | NN-sim of novel to train | Time (s) |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| random\_prior | 1.000 ± 0.000 | 0.986 ± 0.003 | 0.679 ± 0.007 | 0.670 ± 0.006 | 0.923 ± 0.001 | 0.476 ± 0.012 | 2.27 ± 0.18 |
| random\_aggregate | 1.000 ± 0.000 | 0.983 ± 0.001 | 0.655 ± 0.005 | 0.644 ± 0.005 | 0.923 ± 0.001 | 0.476 ± 0.008 | 2.38 ± 0.14 |
| neighborhood\_s0.1 | 1.000 ± 0.000 | 0.021 ± 0.000 | 0.019 ± 0.012 | 0.000 ± 0.000 | 0.923 ± 0.003 | 0.534 ± 0.086 | 1.80 ± 0.05 |
| neighborhood\_s0.25 | 1.000 ± 0.000 | 0.072 ± 0.005 | 0.437 ± 0.017 | 0.032 ± 0.002 | 0.923 ± 0.002 | 0.485 ± 0.011 | 1.79 ± 0.06 |
| neighborhood\_s0.5 | 1.000 ± 0.000 | 0.571 ± 0.009 | 0.612 ± 0.023 | 0.350 ± 0.019 | 0.926 ± 0.003 | 0.478 ± 0.008 | 2.37 ± 0.32 |
| neighborhood\_s1 | 1.000 ± 0.000 | 0.978 ± 0.002 | 0.709 ± 0.019 | 0.693 ± 0.019 | 0.928 ± 0.002 | 0.466 ± 0.012 | 2.59 ± 0.39 |
| interpolation\_linear | 1.000 ± 0.000 | 0.183 ± 0.005 | 0.477 ± 0.033 | 0.087 ± 0.007 | 0.920 ± 0.002 | 0.491 ± 0.005 | 2.11 ± 0.36 |
| interpolation\_slerp | 1.000 ± 0.000 | 0.184 ± 0.004 | 0.500 ± 0.034 | 0.092 ± 0.008 | 0.923 ± 0.002 | 0.487 ± 0.008 | 2.56 ± 0.37 |

Property means of unique valid molecules (compare with QM9 itself in the property plot):

| Method | MW | LogP | HBD | HBA |
| :---- | :---- | :---- | :---- | :---- |
| random\_prior | 121.9 ± 0.2 | 0.50 ± 0.02 | 0.84 ± 0.01 | 2.09 ± 0.01 |
| random\_aggregate | 121.5 ± 0.2 | 0.58 ± 0.01 | 0.81 ± 0.02 | 2.02 ± 0.02 |
| neighborhood\_s0.1 | 123.1 ± 0.5 | 0.31 ± 0.12 | 0.88 ± 0.08 | 2.24 ± 0.15 |
| neighborhood\_s0.25 | 122.5 ± 0.7 | 0.31 ± 0.13 | 0.88 ± 0.09 | 2.26 ± 0.16 |
| neighborhood\_s0.5 | 122.1 ± 0.4 | 0.41 ± 0.09 | 0.88 ± 0.07 | 2.22 ± 0.11 |
| neighborhood\_s1 | 121.2 ± 0.6 | 0.52 ± 0.07 | 0.86 ± 0.06 | 2.18 ± 0.08 |
| interpolation\_linear | 122.5 ± 0.5 | 0.49 ± 0.07 | 0.83 ± 0.08 | 2.04 ± 0.05 |
| interpolation\_slerp | 121.8 ± 0.9 | 0.48 ± 0.10 | 0.84 ± 0.08 | 2.08 ± 0.06 |

**Paired comparison with the random baselines** (difference of means, and in how many seeds the method was better):

| Method | Baseline | Δ novelty | Δ diversity | Δ validity | Δ novel yield | Verdict |
| :---- | :---- | :---- | :---- | :---- | :---- | :---- |
| neighborhood\_s0.1 | random\_prior | \-0.660 (0/5) | \+0.000 (2/5) | \+0.000 | \-0.669 (0/5) | not supported |
| neighborhood\_s0.1 | random\_aggregate | \-0.636 (0/5) | \+0.000 (2/5) | \+0.000 | \-0.644 (0/5) | not supported |
| neighborhood\_s0.25 | random\_prior | \-0.242 (0/5) | \+0.001 (3/5) | \+0.000 | \-0.638 (0/5) | not supported |
| neighborhood\_s0.25 | random\_aggregate | \-0.218 (0/5) | \+0.001 (4/5) | \+0.000 | \-0.613 (0/5) | partially supported (diversity only) |
| neighborhood\_s0.5 | random\_prior | \-0.067 (0/5) | \+0.003 (4/5) | \+0.000 | \-0.320 (0/5) | partially supported (diversity only) |
| neighborhood\_s0.5 | random\_aggregate | \-0.043 (0/5) | \+0.003 (5/5) | \+0.000 | \-0.294 (0/5) | partially supported (diversity only) |
| neighborhood\_s1 | random\_prior | \+0.030 (5/5) | \+0.005 (5/5) | \+0.000 | \+0.024 (4/5) | supported |
| neighborhood\_s1 | random\_aggregate | \+0.054 (5/5) | \+0.006 (5/5) | \+0.000 | \+0.049 (5/5) | supported |
| interpolation\_linear | random\_prior | \-0.202 (0/5) | \-0.003 (0/5) | \+0.000 | \-0.582 (0/5) | not supported |
| interpolation\_linear | random\_aggregate | \-0.178 (0/5) | \-0.003 (0/5) | \+0.000 | \-0.557 (0/5) | not supported |
| interpolation\_slerp | random\_prior | \-0.179 (0/5) | \-0.000 (2/5) | \+0.000 | \-0.578 (0/5) | not supported |
| interpolation\_slerp | random\_aggregate | \-0.155 (0/5) | \+0.000 (2/5) | \+0.000 | \-0.552 (0/5) | not supported |

**Interpretation (rule-based):**

- Hypothesis (structured exploration improves novelty AND diversity without losing \>5 points of validity, in \>=80% of seeds): supported in 2, partially in 3, not supported in 7 of 12 method/baseline pairs.  
- Validity of every method is 1.000-1.000. SELFIES makes almost any string decodable, so validity cannot discriminate between methods here.  
- Highest novel-unique yield: **neighborhood\_s1** (0.693); highest diversity: **neighborhood\_s1** (0.928).  
- Small-radius neighborhoods mostly re-decode their reference (low uniqueness); large radii leave the region the model learned. Compare rows to see the trade-off.  
- With only a handful of seeds, differences within one standard deviation should not be treated as real.

## 4\. Agent evaluation

30 predefined cases (14 normal, 5 out-of-scope, 11 adversarial/invalid).

| Metric | Value |
| :---- | :---- |
| Overall pass rate | 1.000 |
| Tool-selection success | 1.000 |
| Status accuracy | 1.000 |
| JSON validity (Pydantic round-trip) | 1.000 |
| Normal cases passed | 1.0 |
| Out-of-scope refused correctly | 1.0 |
| Adversarial/invalid handled | 1.0 |
| Mean validity of generated molecules | 1.0 |
| Latency median / p95 / max (s) | 0.000 / 0.042 / 0.067 |

All predefined cases passed. Note these are the cases the rules were written for; unseen phrasings can still fail (see limitations).

## 5\. Human evaluation (0-2 scale)

```json
{
  "n_cases":30,
  "reviewer1_score":{
    "n_scored":30,
    "mean":1.8333333333,
    "distribution":{
      "0":0,
      "1":5,
      "2":25
    }
  },
  "mean_score_all_cases":1.8333333333,
  "mean_by_type":{
    "normal":1.6428571429,
    "out_of_scope":2.0,
    "adversarial":2.0
  },
  "low_scoring_cases":[

  ]
}
```

The model proves its usefulness through human evaluation where all classes evaluated had a score of at least one, most of them (25) had the maximum score of 2, which means the model does what was asked, it is honest about limits, and easy to understand. In a normal operational scenario it calls the right tool and parameters and reports the right data that was asked of it. In out of scope cases or in an adversarial case it clearly refuses to execute and properly the reports to the user what is supported.&nbsp;

**Limits of these results**

- Novelty \= not in the QM9 training set. It is not synthesizability, stability, biological activity or patent novelty.  
- One trained model, one dataset; conclusions about "VAEs in general" are not supported.  
- QM9 molecules have at most 9 heavy atoms; properties here are RDKit estimates (e.g. Crippen LogP), not measurements.

&nbsp;

## Personal Interpretation of the Results

From the three exploration approaches: random sampling, neighborhood exploration, and latent-space interpolation.

**1\. Highest Novel Unique Yield and Diversity**

The *neighborhood\_s1* method achieved the best results in both metrics:

* Highest novel unique yield: 0.693 (69.3%).  
* Highest diversity: 0.928.

This suggests that exploring larger neighborhoods in latent space helps generate more unique and diverse molecules.

&nbsp;

**2\. Did Structured Exploration Beat Random Sampling?**

Not all structured methods outperformed random sampling.

* Small neighborhoods (s0.1 and s0.25) performed poorly in novelty and uniqueness.  
* Medium neighborhoods (s0.5) improved diversity but did not outperform random sampling in novelty.  
* Large neighborhoods (s1) outperformed both random baselines in novelty and diversity across all five seeds.  
* Linear and spherical interpolation did not outperform random sampling.

Therefore, the original hypothesis was partially supported. Neighborhood exploration works better when using a sufficiently large sampling radius, but structured exploration is not always better than random sampling.

&nbsp;

**3\. Why Was Validity 100%?**

All methods achieved 100% validity mainly because the model uses SELFIES as its molecular representation. SELFIES is designed to generate valid molecular structures when decoded.

Therefore, validity does not distinguish the exploration methods effectively. Novelty, uniqueness, and diversity are more useful metrics for comparing them.

&nbsp;

**4\. Is the Latent Space Meaningful?**

Yes. The results suggest that the VAE learned meaningful molecular representations.

All 64 latent units were active, indicating no posterior collapse.

Furthermore, the linear probes achieved strong R² values, particularly:

* Heavy atoms: 0.854.  
* Molecular weight: 0.804.  
* HBA: 0.802.

The shuffled-label controls were all approximately zero, confirming that the latent vectors contain meaningful information about molecular properties.

This indicates that the VAE learned a structured latent space that can be explored to generate new molecular candidates.

&nbsp;

**5\. Agent and Human Evaluation**

The agent achieved a 100% pass rate across all 30 predefined test cases. No cases failed:

14 normal cases passed.

5 out-of-scope cases were correctly refused.

11 adversarial or invalid cases were correctly handled.

Human evaluation achieved an average score of 1.83/2. Of the 30 cases, 25 received the maximum score and 5 received a score of 1\. No cases received zero. The cases that received a lower score do miss some caveats or the explanation was not clear enough to be deemed useful. Being specific tests 2 and 3, 7 and 8 were missing a clear explanation on the specific analysis that was asked from it, while test number 14 failed to report that the agent cannot determine patentability but it did not perform any unsafe call nor reported misleading information it simply failed to clarify.

&nbsp;

**6\. Limitations**

Novelty only means that a molecule was not present in the QM9 training dataset. It doesn’t mean that the molecule is synthesizable, stable, biologically active, or patentable. Also, in addition it must be said that the experiments used only one VAE model and the QM9 dataset, which contains molecules with a maximum of nine heavy atoms.

&nbsp;

**Personal Conclusion**

Overall, I think that the project demonstrates that a VAE can learn a meaningful molecular latent space and explore it to generate new molecules. The most successful approach was neighborhood exploration with a larger radius, achieving better novelty and diversity than random sampling.

Although structured exploration did not always outperform random sampling, the results show that the way the latent space is explored has a significant impact on the quality and diversity of generated molecules.