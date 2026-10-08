# Experiment 1 preparation report

Date: 2026-10-07. Status: **prepared; retrieval NOT run. Dev/calibration split PENDING APPROVAL.**
No test-split retrieval or evaluation was performed. Raw data unchanged.

## Environment and pins

- Python 3.12.10, macOS arm64 (M1 Pro, 16 GB). Virtual env `.venv/`. Top-level pins in `requirements.txt`; full freeze in `requirements.lock`.
- Model: `sentence-transformers/msmarco-distilbert-base-tas-b` at revision `b12d9352e776979147078a8975a4885042984fd1`, cached in `.hf_cache/`. Only safetensors, tokenizer and config files were downloaded (253 MB). File SHA-256 values are in `configs/exp1_baseline.json`.
- Model configuration as shipped: CLS pooling, `max_seq_length` 512 (including [CLS]/[SEP]), lower-cased BERT WordPiece tokenizer, 768-dimensional output.
- Reproduce:
  ```bash
  python3 -m venv .venv && .venv/bin/pip install -r requirements.lock
  .venv/bin/python -m pytest -q
  HF_HOME=.hf_cache .venv/bin/python scripts/measure_truncation.py
  HF_HOME=.hf_cache .venv/bin/python scripts/make_split_candidates.py
  ```

## Metric implementation (`sfrd/metrics.py`, `tests/test_metrics.py`)

**28/28 tests pass.**
- Hand-computed cases: relevant doc at ranks 1, 2, 10, 11; two relevant docs; a relevant doc not retrieved; more than 10 relevant docs; zero-relevant queries rejected; tie order; a query missing from the run.
- Exact agreement (to 1e-9) with `pytrec_eval` (`ndcg_cut_10`, `recall_10`) on 10 randomised suites of 200 queries. Five of these suites have heavily tied integer scores, which confirms that the tie rule (score descending, then doc ID descending) matches trec_eval.
- Synthetic runs on real SciFact *train* qrels: oracle run → 1.0 / 1.0; run with no relevant docs → 0 / 0; random run matches pytrec_eval and its expected Recall@10 (10/N).
- **One documented difference from pytrec_eval:** pytrec_eval silently drops queries that have no run entries. Ours scores them 0.
- Bootstrap CI helper: deterministic for a given seed.

## Truncation (actual TAS-B tokens, `truncation_report.json`)

| | Docs | Truncated (>512 tokens) | Share |
|---|---|---|---|
| Whole corpus | 5,183 | 455 | **8.8%** |
| Relevant docs of the Option A pool | 565 | 99 | **17.5%** |

- Option A queries: 153/807 (19.0%) have at least one truncated relevant doc; 142 (17.6%) have *all* their relevant docs truncated.
- Among truncated docs, a median of 68 tokens (12% of content) is lost; p90 is 291 tokens (36%); the maximum is 1,427 tokens (74%).
- Token lengths: corpus median 316, p95 568, max 1,939. Queries: max 79, none truncated.
- [UNK] rate is 0.004% of corpus tokens. The model's own `tokenize()` caps input at 512, confirmed on the longest doc.
- The earlier word-count estimate (about 5%) was too low. Real truncation is about 1.6× higher across the corpus and about 2× higher for relevant docs.

## Candidate dev/calibration splits (`split_candidates.json`, `data/splits/candidates/`)

- **Pool:** 807 queries, 490 shared-relevant-doc groups (272 singletons; largest has 8 queries); 535 queries (66%) are in multi-query groups, mostly claim/negation siblings.
- **Assignment:** greedy by group, balancing query count, NoInfo, truncated-relevant and multi-query-group membership.
- **Seed sensitivity:** across 20 seeds, dev size varies by at most 1 query and the NoInfo-share gap is ≤ 0.005.
- **Design fix:** a first version without multi-query-group balancing pushed sibling groups into calibration (dev 25%: 32% vs 78% in multi-query groups). It was corrected before comparison and is kept here as a design note.

| Candidate | Dev / Cal | Groups | % in multi-query groups (dev / cal) | NoInfo (dev / cal) | Multi-relevant (dev / cal) | Truncated-rel (dev / cal) | Option B (dev / cal) | Worst-case dev 95% CI ± | 50-query windows in cal |
|---|---|---|---|---|---|---|---|---|---|
| dev25 | 201 / 606 | 145 / 345 | 56% / 70% | .373 / .375 | .085 / .099 | .189 / .190 | 141 / 396 | 0.069 | 12 |
| dev33 | 269 / 538 | 186 / 304 | 61% / 69% | .375 / .374 | **.063 / .112** | .190 / .190 | 181 / 356 | 0.060 | 10 |
| **dev40** | **323 / 484** | 212 / 278 | **64% / 68%** | .375 / .374 | **.096 / .095** | .189 / .190 | 220 / 317 | 0.055 | 9 |
| dev50 | 403 / 404 | 245 / 245 | 66% / 66% | .375 / .374 | .104 / .087 | .191 / .188 | 266 / 271 | 0.049 | 8 |

The worst-case CI assumes a per-query SD of 0.5, so it uses no retrieval results.

**Recommendation: dev40 (323 dev / 484 calibration).**
- Dev will also be where degradation scenarios are checked for real quality damage and where detector features are developed, not just pipeline checks. So it needs more than the 1/3 proposed earlier.
- Calibration stays the larger side, for reference statistics and thresholds.
- dev40 is the smallest-dev option that keeps group structure (64% / 68%) and multi-relevant share (.096 / .095) closely matched.
- dev33 has a two-fold multi-relevant imbalance, which matters because Recall@10 depends on the number of relevant docs.
- dev25 leaves dev noisy and structurally skewed.
- dev50 is best balanced but cuts calibration to 404, which may be tight if calibration later needs separate reference and threshold subsets.
- This choice used no retrieval results.
