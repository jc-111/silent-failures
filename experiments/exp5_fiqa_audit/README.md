# Experiment 5: FiQA-2018 structural audit (Phase 2, read-only)

No encoding, retrieval, faults, detectors or models. Phase 1 artifacts untouched.

**Source:** `https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip`, downloaded 2026-10-08.
- Archive: 17,948,027 bytes, md5 `17918ed23cd04fb15047f73e6c3bd9d9` (matches the md5 published in the BEIR README), SHA-256 `32c7df99ed21252fdfb2cf3f5673502a8d245ee0c44c4a133570d92ce2b3ad02`.
- Extracted to `data/fiqa/` (`corpus.jsonl`, `queries.jsonl`, `qrels/{train,dev,test}.tsv`); archive deleted after extraction. Per-file SHA-256 in `audit_report.json`. Raw data is git-ignored.

**Reproduce:** `HF_HOME=.hf_cache HF_HUB_OFFLINE=1 .venv/bin/python scripts/audit_fiqa.py`

**Test-qrels use:** structural only (counts, label values, broken references, cross-split query/relevant-doc sharing). Relevant-doc lengths are reported for train and dev only.

## Key facts
- 57,638 docs (no titles; 38 empty-text docs, **all of them relevant to some query**: train 35, dev 2, test 1). 6,648 queries.
- Splits: train 5,500 / dev 500 / test 648 queries; 14,166 / 1,238 / 1,706 binary judgments. No broken references, duplicate IDs, duplicate pairs or query-ID overlap.
- Relevant per query: mean 2.58 / 2.48 / 2.63; single-relevant share 36.7% / 40.0% / 34.0% (SciFact test: 92%).
- **No sibling structure:** no relevant doc is shared by two queries, in or across splits, so every query is its own group.
- Duplicates: no exact duplicate query text. Near-duplicate queries (token Jaccard >= 0.8): 1 train-train, 1 dev-train, 1 test-train pair. Two non-empty duplicate-text doc pairs (one links a train and a dev query).
- Lengths (TAS-B tokenizer): corpus median 120 tokens, 46.8% > 128, 4.2% > 512. Train/dev relevant docs are longer: median 176, 65.2% > 128, 8.0% > 512. Queries median 15 tokens.
