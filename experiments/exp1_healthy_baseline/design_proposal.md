# Experiment 1: Healthy Retrieval Baseline, design proposal

Date: 2026-10-07. Status: **PROPOSAL, PENDING APPROVAL.** Nothing implemented or run.
Builds on approved decisions D1–D5 (`RESEARCH_LOG.md`).

**Goal:** a reproducible, healthy dense-retrieval reference on SciFact. It records per-query nDCG@10 and Recall@10 on the dev and calibration queries, with a validated metric implementation. Later degradation and detector experiments are measured against it. This experiment includes no degradation and no detectors.

---

## 1. Embedding model

**Selection rule.** Choose using criteria fixed in advance: documented training data, no SciFact/BEIR-target supervision, size, licence. **Don't use SciFact leaderboard scores (BEIR/MTEB) to choose.** Those scores are computed on the BEIR SciFact test split, so ranking models by them would be indirect test-set selection (violates D5).

| Candidate | Documented training data | SciFact/BEIR exposure | Size / max length | Notes |
|---|---|---|---|---|
| **`sentence-transformers/msmarco-distilbert-base-tas-b`** (TAS-B) | MS MARCO only (model card), on DistilBERT (Wikipedia + BookCorpus) | **None documented.** No S2ORC. SciFact is zero-shot, as in the BEIR paper | 66M params / 512 tokens, dot product | Apache-2.0. Evaluated in the BEIR paper, so a published reference exists. Older (2021) and weaker than current models |
| `intfloat/e5-base-v2` | Pre-training on CCPairs **including S2ORC title–abstract and citation pairs**. Fine-tuned on MS MARCO, NQ, NLI | No SciFact fine-tuning. S2ORC exposure is indirect, and SciFact's corpus comes from S2ORC. Paper removes only exact-string matches with eval sets | 110M / 512, cosine, needs `query:`/`passage:` prefixes | MIT, stronger. Contamination can be argued but not ruled out |
| `sentence-transformers/all-MiniLM-L6-v2` | 1.17B pairs, **including S2ORC citation pairs and SPECTER triplets** | Same S2ORC concern, plus citation-pair supervision close to how SciFact claims were written | 22M / 256 (trained at 128) | Fast, but truncates about 60% of docs (est.) |
| `BAAI/bge-base-en-v1.5` | English fine-tuning data **not itemised** in the model card or C-Pack paper | **Unknown**, so it can't be audited | 110M / 512 | MIT. Fails the "documented training data" criterion |

**Recommendation: TAS-B.**
- It's the only candidate whose documented training data excludes both SciFact and its source corpus (S2ORC).
- That makes the "healthy baseline" a clean zero-shot reference, which matters for a project about honest evaluation.
- Small enough to run on CPU.
- **Trade-off:** it isn't state-of-the-art. The research question is about detecting degradation, not peak retrieval quality, so a credible, mid-strength baseline with headroom in both directions is fine. Say this plainly in the write-up.
- Keep e5-base-v2 as the documented alternative. A second model may later be needed for an "embedding mismatch" scenario; that's not decided here.

## 2. Document representation and long abstracts

**Representation.** Use `title + " " + text`. This is the BEIR convention and matches how TAS-B was evaluated in BEIR. Queries use `text` only, and `metadata` is always dropped.

**Length (word-count estimate; exact token counts are measured in step 0 once the tokenizer is available).**
- Median 204 words; p95 356; p99 473; max about 1,540.
- At roughly 1.4 WordPiece tokens per word for biomedical text, a 512-token limit truncates about 4–6% of docs.
- Relevant docs are longer than average: 90 of 667 (13.5%) exceed 350 words. Truncation may therefore hit relevant docs more than average.

| Option | Pros | Cons |
|---|---|---|
| **Truncate at 512 tokens (recommended)** | BEIR-standard; one vector per doc; simple; easy to compare | Loses the tail of about 5% of docs |
| Split into passages, score the doc by its best passage (MaxP) | No content lost | Changes the retrieval unit; adds aggregation choices; complicates later document-level degradation scenarios |
| First-k sentences, or title only | Cheap | Arbitrary; loses information |

**Recommendation:** truncate at 512. Measure the exact share of truncated docs, report it, and check on dev only whether queries with a truncated relevant doc score worse. If they clearly do, escalate rather than switching to passages silently.

## 3. Exact similarity search

- **Scoring:** dot product on **unnormalised** embeddings, because TAS-B was trained with dot product. Normalising to cosine would change the model's behaviour, and score magnitudes matter for later score-based detectors.
- **Search:** brute-force exact search. For 1,109 × 5,183 × 768 this is one NumPy matrix multiply (about 4 GFLOP, under 1 s). FAISS `IndexFlatIP` is equivalent but adds a dependency. Recommendation: NumPy. Approximate search (HNSW/IVF) is excluded so it can't confound results.
- **Output:** keep the top 100 per query as a TREC-format run file. Top-10 feeds the metrics; deeper ranks support diagnostics and later score-distribution monitoring.
- **Ties:** sort by score descending, then doc ID. Match trec_eval's rule (score descending, then docid descending) so the cross-check is exact, and log how many ties occur. Float ties should be rare.

## 4. Development / calibration split (implements D1 and D2)

- **Pool:** 807 train queries (809 minus 871 and 1291).
- **Grouping:** connected components of queries that share a relevant doc. About 490 groups; largest 8; 85/86 and 89/90 land in the same group automatically. A group is never split across dev and calibration.
- **Ratio:** about 1/3 dev (~270 queries) and 2/3 calibration (~537). With the model fixed in advance, dev only needs to support pipeline and configuration checks. Calibration needs more queries to estimate healthy reference statistics and window behaviour.
- **Stratification:** by NoInfo status (about 37.6% overall). Assign whole groups with a fixed, recorded seed.
- **Option B nesting:** perform the split once on pool A, then define Option B as each subset ∩ the 537 queries not linked to test. That makes primary and robustness analyses directly comparable.
- **Output:** `data/splits/scifact_v1.json` with ID lists, seed, rule, counts and SHA-256 of the source qrels.

## 5. nDCG@10 and Recall@10

**Definitions** (BEIR/trec_eval, binary gains, D4 relevance):
- nDCG@10 = Σ_{i≤10} rel_i / log2(i+1), divided by the ideal value over min(|R|, 10) relevant docs.
- Recall@10 = |R ∩ top-10| / |R|.
- Both are per query and macro-averaged. Queries with zero hits score 0; none have empty R.
- The implementation is a small NumPy/stdlib module, so the metric logic can be read directly.

**Validation, all before any real retrieval run:**
1. Hand-computed unit tests: one relevant doc at rank 1, 2, 10 and 11; multiple relevant docs; |R| > 10; relevant doc absent; duplicate doc IDs in a run (rejected); ties.
2. Synthetic runs on the real dev qrels: oracle → 1.0 / 1.0; all relevant docs removed → 0 / 0; random permutation → matches the analytic expectation within bootstrap error.
3. Cross-check against `pytrec_eval` (`ndcg_cut_10`, `recall_10`) on the same run files: per-query absolute difference ≤ 1e-6.
4. **Pipeline check without touching test:** run the official `beir` evaluation code on the *dev* split and confirm it agrees with ours.
5. Report the mean with a 95% percentile bootstrap CI over queries (10,000 resamples, fixed seed). Save per-query values.

## 6. Reproducibility and cost

**Reproducibility requirements**
- Python venv with a pinned lockfile. New dependencies: `torch` (CPU), `sentence-transformers`, `numpy`, plus dev-only `pytrec_eval` and `beir`.
- Model pinned to an exact Hugging Face commit hash; record the tokenizer config.
- **Canonical embeddings on CPU in fp32.** Apple MPS results can differ in low-order bits. Save embeddings as `.npy` with SHA-256, plus a run manifest (config, versions, hashes, seed, hardware, timings).
- Determinism check: re-encode a fixed sample and confirm identical top-10 rankings.
- Raw data read-only; outputs go under `experiments/exp1_healthy_baseline/`.
- Recommend `git init` before implementation, with data and embeddings excluded via `.gitignore`.

**Expected cost (M1 Pro, 16 GB; estimates to be replaced by measured values)**

| Item | Estimate |
|---|---|
| Model download | about 260 MB, one time |
| Encode 5,183 docs (CPU fp32, ≤512 tokens) | about 2–6 min |
| Encode 1,109 queries | under 15 s |
| Exact search, all queries | under 1 s |
| Embedding storage | about 16 MB corpus + 3 MB queries |
| Metrics + bootstrap | seconds |

Per-query encoding latency is measured and recorded, because it anchors the later monitoring-overhead comparison.

## 7. Scope of the Experiment 1 run (proposed)

- **Run and report:** dev and calibration metrics (per query, mean, CI); a truncation diagnostic on dev; NoInfo/evidence breakdown (descriptive); measured costs.
- **Not run:** the BEIR test split. The frozen baseline's test score is computed only at final evaluation (D5). The BEIR paper's TAS-B SciFact score is *not* used as a check, because comparing to it requires a test run.
