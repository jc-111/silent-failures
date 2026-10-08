# Experiment 4 pilot: partial re-index at 128 tokens, development results

Date: 2026-10-07. **Dev only (323 queries).** No calibration or test. Frozen TAS-B baseline, queries, content, qrels and S1/S2 + adjusted alarm rule unchanged.
Config (frozen, hash-asserted): `configs/exp4_reindex_pilot.json`. Preparation: `frozen/preparation_report.json`. Results: `pilot1/results.json` (per state, by severity, hierarchical bootstrap, cost). Label-free features: `pilot1/detector_features.npz`.

Reproduce:

```bash
HF_HOME=.hf_cache HF_HUB_OFFLINE=1 .venv/bin/python scripts/prepare_exp4_reindex.py
.venv/bin/python scripts/run_exp4_reindex.py --tag pilot1
```

## Pre-run verification

- Nested doc subsets for 5 seeds were frozen before evaluation (SHA-256 `9bb25aee…f0ee`).
- **Selected vs changed fraction:** 97.9% of docs exceed 128 tokens, so changed ≈ 0.979 × selected (e.g. f = 0.10 → 9.76% of the corpus changed; f = 1.0 → 97.88%). Docs ≤ 128 tokens are bitwise unchanged.
- **Only selected rows change:** asserted for every state.
- **Index-state construction:** row replacement from the full-corpus 128 encoding is bitwise identical to re-encoding the subset alone at 128 (checked on seed 0, f = 0.5).
- **Unchanged-settings control:** the seed-0 f = 0.5 subset re-encoded alone at 512.
  - *Not* bitwise identical to the frozen index: max abs diff 1.9e-6 from different padding batches. Unselected rows are bitwise identical.
  - At retrieval level it reproduces the healthy baseline: 323/323 identical top-100 orders, identical per-query metrics; scores differ by ≤ 4.6e-5.
  - Detector z identical to healthy within reported precision.

## Quality damage (paired vs frozen run1; mean over seeds; hierarchical bootstrap over sibling groups × doc-subset seeds)

| f | ΔnDCG@10 (95% CI) | ΔRecall@10 (95% CI) | Harmed / unchanged / improved (mean; seed range) | Seed range of ΔnDCG |
|---|---|---|---|---|
| 0 (and control) | 0 | 0 | 0 / 323 / 0 | — |
| 0.10 | −0.009 (−0.019, −0.002) | −0.007 (−0.019, +0.002) | 13.4 / 299.6 / 10.0 (H 10–19; I 7–13) | −0.016 to −0.005 |
| 0.25 | −0.023 (−0.036, −0.011) | −0.020 (−0.039, −0.004) | 28.8 / 273.2 / 21.0 | −0.027 to −0.019 |
| 0.50 | −0.031 (−0.050, −0.012) | −0.031 (−0.054, −0.012) | 43.2 / 249.4 / 30.4 | −0.041 to −0.025 |
| 1.0 | −0.071 (−0.107, −0.041) | −0.067 (−0.110, −0.034) | 74 / 213 / 36 | single state |

- Damage is monotone in f on average but not linear. Subsets overlap: f = 0.5 seed 0 (−0.027) ≈ f = 0.25 seed 0 (−0.027).
- **Many queries improve** (36 at f = 1.0, vs 15 under M1), so net damage hides churn in both directions.
- Subgroup ΔnDCG at f = 1.0: evidence −0.093 (n = 195), NoInfo −0.041 (n = 121), mixed +0.039 (n = 7), nDCG > 0 subset −0.091 (n = 261).

## Detector transfer (frozen rule; same windows as the Exp 3 pilot)

| f | S1 mean z_adj, w40 | S1 alarm rate, w40 [CI] | S2 mean z_adj, w40 | S2 alarm rate, w40 [CI] |
|---|---|---|---|---|
| 0 | 0.00 | 0.015 [0.010, 0.46] | −0.01 | 0.031 [0.008, 0.49] |
| 0.10 | −0.05 | 0.016 | −0.02 | 0.029 |
| 0.25 | −0.10 | 0.019 | +0.03 | 0.030 |
| 0.50 | −0.21 | 0.024 | +0.10 | 0.034 |
| 1.0 | −0.66 | 0.070 [0.033, 0.46] | +0.06 | 0.053 [0.013, 0.57] |

w = 20 is similar (S1 alarm 0.039 → 0.070; S2 0.038 → 0.057).

- **S1 responds weakly and only at full re-index.** z ≈ −0.66 is well inside the healthy alarm band. Its alarm rate at f = 1.0 (0.07) sits inside the healthy rate's uncertainty.
- **S2 doesn't respond** (|z| ≤ 0.12 at every f).
- **Within-state association with window damage:** about zero for both (|ρ| ≤ 0.06), except S1 at f = 1.0 (ρ = −0.17).
- Across 17 states, state-level mean z correlates with state-level damage (S1 ρ = 0.84; S2 ρ = −0.75, i.e. S2 drifts slightly *upward*). This is descriptive only: states share queries and docs, the effects are tiny relative to window noise, and the correlation is driven by f.
- **Conclusion:** a doc-side failure with damage comparable to the query-side mismatch (−0.071 vs −0.077) is **essentially invisible** to both frozen label-free window detectors. This is a negative transfer result.

## Cost

| Component | Measured |
|---|---|
| Scenario construction (offline) | full-corpus re-encode at 128 tokens 47.6 s; control subset (2,592 docs) at 512 tokens 90.0 s |
| Retrieval per index state | 0.11 s |
| Detector monitoring overhead | 8.6 µs per 40-query window; 0 extra model calls |

## Validity notes

- Uncertainty uses a hierarchical bootstrap over sibling groups (both folds) and doc-subset seeds. With only 5 seeds, the subset-level variance is coarsely estimated. f = 0 and f = 1.0 have no subset variability.
- Alarm-rate CIs are dominated by reference-mean uncertainty (known; see Exp 3). They aren't evidence about this scenario.
- Truncation affects 97.9% of docs, so f ≈ the fraction of the index degraded. Relevant docs are longer than average, so damage partly reflects SciFact's length profile.
