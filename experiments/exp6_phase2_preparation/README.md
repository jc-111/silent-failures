# Phase 2 preparation: FiQA partitions and A3/A4 cost benchmark

Approved preparation stage only. No faults, no retrieval outcomes, no detectors, no model training, no thresholds. Official FiQA test untouched for retrieval. Phase 1 artifacts unchanged.

## Partitions (frozen)

- Config: `configs/phase2_prep.json` (seed 20261008). Script: `scripts/make_fiqa_partitions.py` (refuses to overwrite).
- Manifest: `data/splits/fiqa_phase2_partitions_seed20261008.json`, SHA-256 `87bf51a250ba9226f260c36ef5d4732fbc2b32b65958794a2c56e476fa597920` (pinned in `tests/test_fiqa_partitions.py`).

| Partition | Queries | Source | Disjoint w = 40 windows |
|---|---|---|---|
| lr_train | 2,000 | official train | 50 |
| development | 1,250 | official train | 31 |
| calibration | 1,250 (40 canaries + 1,210 window pool) | official train | 30 (window pool) |
| healthy_validation | 1,497 (998 train + 499 official dev) | train + dev | 37 |
| excluded | 3 (2 train, 1 official dev) | linked to a test query | — |
| official test | 648 | untouched | 16 |

**Leakage rule:** queries are linked if their normalised token sets have Jaccard >= 0.7, or if they have relevant docs with identical non-empty text (14 links). Linked queries share a partition. Components touching test are excluded; train members of components touching official dev go to healthy validation. Test qrels and test query text were read only to build these links.
- The 0.7 cut was chosen after inspecting pairs: the 0.7-0.8 band holds clear paraphrases (e.g. FiQA queries 7393 / 7574, two wordings of the same definition question), while the 0.6-0.7 band is mostly topical (e.g. 2539 / 9356, "how does X work?" for two different concepts). [Public copy: query text replaced by FiQA query ids.]
- **Residual risk:** 87 queries carry a StackExchange "[duplicate]" tag; their originals may be paraphrases that lexical matching misses. FiQA has no shared relevant docs, so this is topical, not label, leakage.

**Tests:** disjointness, sizes, split membership, no test IDs, no link crossing partitions, deterministic rebuild, manifest hash, exhaustive candidate search (`tests/test_fiqa_partitions.py`).

## Empty-text relevant documents

All 38 empty docs have empty titles and empty metadata (FiQA has no titles anywhere), so nothing can be recovered. Standard BEIR labels are kept.
- Affected train/dev queries by partition (some relevant docs empty): lr_train 12, development 6, calibration 7, healthy validation 9.
- **2 queries have only empty relevant docs** (lr_train 1, calibration 1): their relevant docs can be retrieved only via the empty-text embedding, so they carry essentially no damage signal.
- 1 test query is affected (count only).

## Cross-encoder pin

`cross-encoder/ms-marco-MiniLM-L-6-v2` at revision `233902d25c440f23af6f7d6e94d2946bac0bee0a`; only `config.json`, `model.safetensors` (90.9 MB) and tokenizer files downloaded into the git-ignored `.hf_cache/`. Per-file SHA-256 in `configs/phase2_prep.json`; `model.safetensors` matches the Hub LFS hash and the benchmark asserts all hashes before loading.

## A3/A4 CPU benchmark (`benchmark_report.json`)

`scripts/benchmark_monitoring_cost.py`; M1 Pro CPU, torch default 8 threads, fp32. Timing only: 40 development query texts, a seeded random 57,638 x 768 search matrix, and seeded random corpus docs standing in for each query's top-10 (no retrieval). "Long" docs are drawn from the longest 10% of docs and act as an upper bound, because real top-10 lengths are unknown until retrieval is run (relevant docs are longer than average). Median (p95) over 30 repeats.

| Per check (w = 40) | Extra calls | 8 threads | 1 thread (10 repeats) |
|---|---|---|---|
| Live serving reference, 40 queries at batch 1 | (40 encodes + 40 searches) | ~1,260 ms (25.8 + 5.6 ms per query) | ~1,150 ms |
| S1/S2 | 0 | ~0 (Phase 1: about 9 µs) | ~0 |
| **A3**: encode 40 canaries + 40 searches + RBO | 40 encodes, 40 searches | **114 ms** (85 + 29 + 0.1) | 169 ms |
| **A4, r = 1** (400 pairs) | 400 cross-encoder pairs | **2.9 s** (3.0); long docs 8.7 s (10.4) | 8.5 s; long 23.4 s |
| **A4, r = 0.25** (100 pairs) | 100 pairs | **1.4 s** (1.4); long docs 3.0 s (3.4) | 2.7 s; long 5.9 s |

Relative to serving the same 40 live queries one at a time, A3 adds about 9% compute per check; A4 adds about 2.3-7x at r = 1 and 1.1-2.4x at r = 0.25. A3's cost is fixed per check, so its share falls if more than 40 live queries arrive per check; A4's cost scales with the number of sampled queries. Memory: cross-encoder 22.7M parameters, peak process RSS 747 MB with both models loaded. A4 at r = 0.25 is not 4x cheaper than r = 1 because of batching/padding effects.
