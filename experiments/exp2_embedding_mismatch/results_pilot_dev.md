# Experiment 2 pilot: query-side pooling mismatch, development results

Date: 2026-10-07. **Development split only (n = 323).** Calibration and test queries were never encoded. No windows, detectors or damage thresholds.
Config: `configs/exp2_pooling_pilot.json` (+ `configs/exp1_baseline.json`). Code: `scripts/run_exp2_pooling.py`, `sfrd/encoding.py`.
Artifacts: `pilot1/` (`manifest.json`, `results_dev.json` with full tables, `per_query_dev.csv`; query embeddings and run files are git-ignored and hashed in the manifest). `pilot2/` is an independent repeat.

Reproduce:

```bash
.venv/bin/python -m pytest -q
HF_HOME=.hf_cache HF_HUB_OFFLINE=1 .venv/bin/python scripts/run_exp2_pooling.py --tag pilot1
```

## Implementation checks

- **Tests: 37/37 pass.** New tests:
  - mean pooling equals a manual attention-masked mean computed with plain `transformers` (tolerance 1e-4), and differs materially from an unmasked mean;
  - the CLS path equals the first-token state;
  - a mean-pooled query is the same alone and inside a padded batch;
  - transformer weights are identical between the CLS and mean variants, and only the pooling mode differs;
  - query L2 normalisation is a positive rescale;
  - positive query rescaling preserves exact-search order away from near-ties.
- **Run-time assertions:**
  - frozen run1 corpus and query embeddings, run file, split and secondary subset all match their recorded SHA-256;
  - corpus embeddings were not modified during the run (hash before and after);
  - every condition evaluates exactly the 323 dev queries;
  - pytrec_eval agrees to < 1e-9 in every condition.
- **Reproducibility:** pilot1 and pilot2, run as separate processes, produced bitwise-identical query embeddings, run files and top-100 indices.

## Primary results: all 323 dev queries, paired against frozen run1

| Condition | nDCG@10 (95% CI) | Δ nDCG@10 (paired 95% CI) | Recall@10 | Δ Recall@10 (paired 95% CI) |
|---|---|---|---|---|
| Frozen baseline (run1) | 0.6825 (0.639–0.726) | | 0.7862 | |
| C0 healthy repeat | 0.6825 | 0.0000 (0.000, 0.000) | 0.7862 | 0.0000 |
| **M1 mean pooling** | **0.6054 (0.559–0.652)** | **−0.0771 (−0.100, −0.056)** | 0.7108 | **−0.0753 (−0.105, −0.048)** |
| C1 query L2-normalised | 0.6825 | 0.0000 (0.000, 0.000) | 0.7862 | 0.0000 |

**Per-query outcomes for M1 (nDCG@10):**
- 84 harmed, 224 unchanged, 15 improved. Recall@10: 29 harmed, 292 unchanged, 2 improved.
- Harm is concentrated: the median harmed query drops 0.30, and 23 queries go from nDCG > 0 to 0.
- No baseline-zero query recovered (0 → > 0: none).

## Secondary results for M1 (sizes always reported)

| Subgroup | n | Baseline → M1 nDCG@10 | Δ nDCG@10 (95% CI) | Harmed / unchanged / improved | Δ Recall@10 (95% CI) |
|---|---|---|---|---|---|
| Evidence | 195 | 0.871 → 0.783 | −0.088 (−0.121, −0.057) | 51 / 138 / 6 | −0.064 (−0.099, −0.033) |
| NoInfo | 121 | 0.384 → 0.320 | −0.063 (−0.098, −0.032) | 30 / 84 / 7 | −0.101 (−0.157, −0.050) |
| Mixed | 7 | 0.590 → 0.584 | −0.006 (−0.074, 0.082) | 3 / 2 / 2 | +0.036 (−0.107, 0.214) |
| Frozen nDCG > 0 subset | 261 | 0.845 → 0.749 | −0.095 (−0.124, −0.069) | 84 / 162 / 15 | −0.093 (−0.130, −0.059) |

The nDCG > 0 subset estimate is conditioned on baseline success, so it's larger than the population effect by construction (see R3 limitations).

## Ranking, embedding and score changes (descriptive; not evidence of quality damage)

| | C0 | M1 | C1 |
|---|---|---|---|
| Mean top-10 overlap with run1 | 1.000 | 0.644 | 1.000 |
| Mean top-100 overlap | 1.000 | 0.707 | 1.000 |
| Same top-1 doc | 323 | 235 | 323 |
| Identical top-100 order | 323 | 0 | 289 |
| Query norm, mean (run1: 10.905) | 10.905 | 10.340 | 1.000 |
| Cosine to run1 query embedding | 1.000 | mean 0.947 (min 0.901) | 1.000 |
| Top-1 score, mean (SD) (run1: 103.56 (5.52)) | 103.56 (5.52) | 95.09 (3.49) | 9.49 (0.40) |
| Top-1 − top-2 margin, mean (run1: 2.92) | 2.92 | 1.78 | 0.27 |

- **Top-10 overlap is a weak per-query indicator of harm under M1.** 224 queries have unchanged nDCG even though only 3 keep an identical top-10 set; most churn happens among non-relevant docs. Queries at overlap 0.4–0.5 have mean Δ of −0.14 and −0.05. This overlap also needs a healthy reference encoder at monitoring time, which has a cost.
- **The score-scale shift is larger for the harmless control (C1, about ×0.09) than for the harmful condition (M1, about −8% top-1).** Any raw score-level statistic would rank C1 as the bigger "change".

## C1 control: verification

- Rankings and quality are preserved at metric depth: all 323 top-10 lists are identical, and nDCG@10 and Recall@10 match per query.
- **Deviation from "rankings identical by construction":** 34/323 queries have a different *order* within the top-100, though the same top-100 *set*. Every first divergence is at rank ≥ 21 (median 62), between adjacent docs whose original scores differ by ≤ 1.8e-6 relative (about 15 float32 ulps). This is float32 rounding on near-ties: (q/‖q‖)·d isn't bit-identical to (q·d)/‖q‖. It's not a pipeline error, but it means C1 is "rank-preserving at metric depth", not bitwise rank-identical at depth 100.
