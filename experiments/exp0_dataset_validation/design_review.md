# Experiment 0 follow-up: data and evaluation design review

Date: 2026-10-07. Status: **evidence complete; all recommendations PENDING APPROVAL.**
Raw files were not modified (SHA-256 checked again after both audit scripts ran).

Reproduce:

```bash
python3 scripts/validate_scifact.py
python3 scripts/audit_scifact_labels_overlap.py
```

Evidence: `validation_report.json`, `label_overlap_audit.json` (this folder).

---

## 1. The 485 / 1,258 cited-but-no-evidence judgments

**How it was derived.** For every qrels pair (query q, doc d), the pair is tagged *evidence* if `d` is a key of q's `metadata` field, and *cited, no evidence* otherwise. In BEIR's `queries.jsonl`, `metadata` holds SciFact's `evidence` dict (doc_id → rationales with sentence indices and a SUPPORT/CONTRADICT label).

| Split | Qrels pairs | Evidence | Cited, no evidence | Claims with no evidence on any doc | Mixed claims |
|---|---|---|---|---|---|
| train | 919 | 564 | 355 | 304 / 809 | 25 |
| test | 339 | 209 | 130 | 112 / 300 | 13 |
| total | 1,258 | 773 | **485 (38.6%)** | 416 / 1,109 | 38 |

Every metadata doc is a qrels positive (0 exceptions). No claim mixes SUPPORT and CONTRADICT.

**What the upstream annotations mean.**
- SciFact `data.md` defines `evidence` as rationales keyed by document ID, and `cited_doc_ids` as the documents cited by the claim's source citation sentence. It says cited documents without annotated evidence appear in `cited_doc_ids` but not in `evidence`.
- The SciFact paper labels each claim–abstract pair Supports, Refutes or NoInfo. NoInfo abstracts are cited abstracts with no gold rationale sentences.
- In SciFact's own abstract-level evaluation, only Supports/Refutes abstracts are gold. NoInfo abstracts are not.

**Is the conclusion supported?** Mostly, with one caveat.
- *Directly verified from the local files:* 485 qrels positives have no SciFact evidence annotation, and 416 claims have no evidence on any of their qrels documents.
- *Inferred, not verified:* that these 485 docs are exactly SciFact's NoInfo `cited_doc_ids`. The BEIR paper doesn't say how SciFact qrels were built. The inference is strong: (a) every evidence doc is a qrels positive; (b) NoInfo claims, which by definition have no evidence, still have positives; (c) per-split counts match SciFact (809 train, 300 dev). Exact confirmation needs the original `claims_*.jsonl` release. That would be a new download, so I didn't fetch it (see the open questions).
- *Consequence:* BEIR SciFact relevance means "cited by the claim's source sentence", which is broader than SciFact's "contains evidence". Per the constraints, the relevance definition stays unchanged. The evidence/NoInfo tag is a descriptive breakdown only.

## 2. Train/test duplicate claims

**Exact duplicates across splits (2 pairs).** Both are NoInfo claims with identical qrels:

| Test ID | Train ID | Text | Qrels (both) | Evidence |
|---|---|---|---|---|
| 870 | 871 | "Obesity decreases life quality." | 195689316 | none |
| 1292 | 1291 | "There is no association between HNF4A mutations and diabetes risks." | 56893404 | none |

Duplicates within train: 85/86 (identical qrels: 7521113, 22406695) and 89/90 (qrels differ: {7521113, 22406695} vs {22406695}).

**Larger finding: claim siblings across splits.** SciFact writes several claims from one citation sentence, often as a claim plus its negation, and the train/dev split didn't group them.
- 196 of 300 test queries (65%) share at least one relevant doc with a train query.
- 272 of 809 train queries are linked to a test query this way.
- Examples: test 54 "AMPK activation **increases** … fibrosis" vs train 55 "… **reduces** …" (same doc 49556906); test 1270 / train 1269 (male/female swapped, same doc).
- The NoInfo share is similar with and without a sibling (36.7% vs 38.5%), so the sibling subset isn't obviously different in label mix.

**Why it matters.** No retriever is trained here, so the model weights don't leak. The risk is to **detector calibration**. Healthy reference statistics computed on train queries would describe near-copies of most test queries, so false-positive rates measured on healthy test windows could be optimistic compared with novel queries. A second risk: public embedding models may have been fine-tuned on BEIR/SciFact train data, which this audit cannot check.

## 3. Proposed split strategy (pending approval)

Raw files stay untouched. Splits would be stored as derived query-ID lists (for example `data/splits/*.json`) with seed, rule and hashes.

| Role | Source | Used for | Must not be used for |
|---|---|---|---|
| **Final evaluation** | BEIR test, all 300 queries, untouched | One final run per approved configuration | Any selection or tuning |
| **Development** | Part of the eligible train pool | Pipeline checks, configuration choices (model, text formatting, truncation), metric validation | Threshold calibration |
| **Calibration** | Disjoint remainder of the eligible train pool | Healthy reference statistics, detector thresholds | Configuration selection |

Rules:
1. **Grouped split.** Dev and calibration are split by train doc-sharing group (490 connected components; largest has 8 queries), so siblings never straddle dev and calibration. Use a fixed seed and stratify by NoInfo status.
2. **Eligible train pool, two options:**
   - **Option A (standard):** all 809 train queries except the 2 exact cross-split duplicates (871, 1291), leaving 807 eligible. Siblings are documented as a limitation.
   - **Option B (conservative, recommended):** only the 537 train queries that share no relevant doc with any test query. This removes the near-duplicate link to test. It uses test *qrels structure* only, never test results. Cost: about a third smaller pool (roughly 200 dev / 337 calibration).
3. **Sensitivity on test, not a replacement.** Report test metrics on all 300 queries (primary) and separately on the 104 test queries without a train sibling. If the two disagree, that's a finding to report.
4. Monitoring inputs get query text only. `metadata` is dropped by the loader.

## 4. Provenance and licensing

**Provenance (confirmed by counts; byte-level confirmation not possible).**
- The local files match BEIR SciFact: 5,183 docs; 300 test queries with 1.13 relevant docs per query (BEIR table: 1.1); 809 train queries.
- The BEIR paper (Appendix D.9) says it used SciFact's "original publicly available dev split" (300 claims) as test, and all original documents as corpus. 1,109 = 809 + 300; SciFact's 300-claim test split isn't included.
- Published download: `https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip`, md5 `5f7d1de60b170fc8027bb7898e2efca1`. The md5 can't be checked because only extracted files are present. Local per-file SHA-256 values are recorded in `README.md`.
- Citations: Wadden et al., "Fact or Fiction: Verifying Scientific Claims", EMNLP 2020. Thakur et al., "BEIR", NeurIPS 2021 Datasets & Benchmarks.

**Licensing: the sources conflict.**

| Source | Stated terms |
|---|---|
| SciFact repo `LICENSE.md` (current, from the data owner) | Claims and evidence annotations: **CC BY 4.0**. Corpus abstracts (from S2ORC): **ODC-By 1.0**. Code: Apache 2.0 |
| BEIR paper, Appendix E | SciFact "Provided under the CC BY-NC 2.0 license" |
| Hugging Face `BeIR/scifact` card | `cc-by-sa-4.0` (appears to be a generic BEIR card value) |
| BEIR README | Doesn't host or license datasets; users must check permission themselves |

Recommendation: treat the SciFact `LICENSE.md` as authoritative, since it comes from the data owner. Attribute both SciFact and BEIR. Keep the project non-commercial, which satisfies the strictest listed terms (CC BY-NC 2.0). **Don't commit the raw data to the repository**: ship a download instruction plus checksums instead. (Not legal advice.)

## 5. Minimal evaluation protocol for the healthy dense baseline (pending approval)

**Fixed inputs**
- Query = `text` only. Document = `title + " " + text`, the usual BEIR dense-retrieval convention. Record this choice and the truncation length (the longest doc has 1,524 words, so truncation affects some docs).
- Retrieval: exact (brute-force) inner-product search over L2-normalised embeddings, top-100 stored. Using exact search keeps ANN approximation error from becoming a confound. Ties are broken by doc ID, and that rule is recorded.
- Log: model name and revision hash, library versions, hardware, batch size, normalisation, seed, and hashes of the embedding cache.

**Metrics** (BEIR / trec_eval definitions, binary gains, unchanged relevance)
- nDCG@10 = DCG@10 / IDCG@10, with DCG = Σ rel_i / log2(i+1) over ranks 1–10. IDCG uses min(|relevant|, 10) ideal hits.
- Recall@10 = |relevant ∩ top-10| / |relevant|.
- Both are computed per query and macro-averaged over queries. Per-query values are saved, because later window-level analysis needs them.
- Uncertainty: 95% percentile bootstrap CI over queries (fixed seed, 10,000 resamples). Later healthy-vs-degraded comparisons are paired by query.

**Metric validation (before any real run)**
1. Unit tests with hand-computed cases: a single relevant doc at ranks 1, 2 and 11; multiple relevant docs; a relevant doc missing from the run; more than 10 relevant docs; ties.
2. Synthetic runs on real qrels: an oracle run must give nDCG@10 = Recall@10 = 1.0; a run with all relevant docs removed must give 0; a random run must be near its analytic expectation.
3. Cross-check against `pytrec_eval`, the trec_eval wrapper BEIR uses, on the same run files: agreement to at least 1e-6 per query. This adds a dev-only dependency.
4. Check BEIR's `ignore_identical_ids` behaviour. No query ID equals a corpus ID in SciFact (checked: 0), so it can't change results here.
5. Determinism: re-encode and re-run once, and confirm identical top-10 rankings.

**Selection discipline**
- All configuration choices are made on dev only. Test is run once, after the configuration is frozen.
- Optional: compare the frozen model's test nDCG@10 with its published BEIR/MTEB SciFact score as an implementation sanity check, not for selection. This needs approval because it involves looking at test.

## 6. Unresolved questions

1. Byte-level provenance: do you still have the original `scifact.zip`? Its md5 can be checked locally without downloading anything.
2. Whether to confirm the NoInfo inference against the original SciFact `claims_*.jsonl` (requires downloading `data.tar.gz` from the SciFact S3 bucket, which needs your permission).
3. Embedding-model contamination: model selection should check whether a candidate model's training data includes SciFact or BEIR train/test. That belongs to the model-selection decision, not to this review.
