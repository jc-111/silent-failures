# Experiment 1: healthy TAS-B baseline, development results

Date: 2026-10-07. **Development split only (323 queries).** Test not evaluated; calibration queries not encoded or used.
Configuration: `configs/exp1_baseline.json`. Split: `data/splits/scifact_optA_dev40_seed0.json` (SHA-256 `86c69236…d106`, verified at run time).
Evidence: `run1/` and `run2/` (`manifest.json`, `summary_dev.json`, `per_query_dev.csv`; embeddings and run file are git-ignored and their hashes are in the manifest), `determinism_run1_vs_run2.json`.

Reproduce:

```bash
HF_HOME=.hf_cache HF_HUB_OFFLINE=1 .venv/bin/python scripts/run_exp1_baseline.py --tag run1
.venv/bin/python scripts/compare_runs.py run1 run2
```

## Pre-execution checks (asserted in code)

- Split checksum matches; dev has 323 unique queries; no overlap with test, calibration or the excluded duplicates. Model file checksums match the pinned revision; fp32 on CPU; `max_seq_length` = 512.
- **Denominator:** metrics are computed for every dev qrels query (n = 323). A query missing from the run would score 0; in this run none were missing.
- **Identical query sets:** run keys = dev qrels keys = our evaluated set = pytrec_eval's evaluated set.
- Relevance is binary BEIR qrels, unchanged.

## Retrieval quality (dev, n = 323)

| Metric | Mean | 95% bootstrap CI |
|---|---|---|
| **nDCG@10** | **0.6825** | 0.6392 – 0.7255 |
| Recall@10 | 0.7862 | 0.7426 – 0.8282 |

- pytrec_eval agreement: max per-query difference 2.2e-16.
- Per-query nDCG@10 distribution: 172 queries (53%) = 1.0; 62 (19%) = 0.
- First relevant rank: 1 → 185; 2–10 → 76; 11–100 → 30; not in top 100 → 32. Recall@100 (diagnostic only) is 0.895.
- These are dev numbers. They are **not comparable** to the published BEIR TAS-B SciFact score, which is on the test split, and no such comparison was made.

## Breakdowns (descriptive; no configuration changed as a result)

| Group | n | nDCG@10 (95% CI) | Recall@10 |
|---|---|---|---|
| Evidence (all relevant docs have SciFact evidence) | 195 | 0.871 (0.835–0.905) | 0.956 |
| **NoInfo (cited, no evidence)** | 121 | **0.384 (0.313–0.455)** | 0.522 |
| Mixed | 7 | 0.590 | 0.610 |
| Relevant docs: none truncated | 262 | 0.663 (0.616–0.711) | 0.770 |
| Relevant docs: all truncated | 55 | 0.770 (0.672–0.860) | 0.855 |
| Relevant docs: some truncated | 6 | 0.731 | 0.861 |
| 1 relevant doc | 292 | 0.693 | 0.798 |
| 2+ relevant docs | 31 | 0.583 | 0.675 |

- **NoInfo drives most failures.** 56 of the 62 zero-nDCG queries and 29 of the 32 queries with no relevant doc in the top 100 are NoInfo.
- **No sign that truncation hurts.** Queries whose relevant docs are all truncated score *higher*. Within evidence-status strata: evidence queries 0.896 (all truncated, n=43) vs 0.866 (none truncated, n=148); NoInfo queries 0.319 (n=12) vs 0.387 (n=107). These are small, confounded groups (long docs differ in other ways), so this doesn't show truncation is harmless. It only shows no visible damage at this sample size.

## Reproducibility

- **Two independent runs (fresh processes): bitwise-identical** corpus and query embeddings, top-100 run files, per-query metrics and summaries (`determinism_run1_vs_run2.json`).
- Ties: 4 adjacent equal-score pairs within top-100, all at ranks 50–100 among non-relevant docs, resolved by doc ID descending. They can't affect @10 metrics.
- Determinism was verified on this machine with 8 torch threads. Bit-equality is not guaranteed across hardware, thread counts or library versions; this wasn't tested.

## Runtime and resources (M1 Pro, CPU fp32, 8 threads; run1 / run2)

| Item | Measured |
|---|---|
| Corpus encoding, 5,183 docs | 181.5 s / 178.1 s wall (about 610 CPU-s) |
| Dev query encoding, batch | 1.0 s for 323 queries |
| Single-query encoding latency | median 31.4 ms, p95 34.6 ms |
| Exact search, single query | median 1.9 ms, p95 2.2 ms |
| Exact search, all 323 dev queries | 0.11 s |
| Peak resident memory | about 2.38 GB |
| Storage | corpus embeddings 15.2 MB, dev query embeddings 0.95 MB, run file 1.4 MB |
