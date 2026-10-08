# Experiment 0: SciFact Dataset Validation

Date: 2026-10-07. Read-only check; the raw files were not modified.

Reproduce:

```bash
python3 scripts/validate_scifact.py --data-dir data/scifact --out experiments/exp0_dataset_validation/validation_report.json
```

Full machine-readable output: `validation_report.json` (stdlib only, Python 3.12.10, macOS arm64).

## Source and provenance

- Location: `data/scifact/` (supplied by the user; not re-downloaded).
- Format: BEIR layout (`corpus.jsonl`, `queries.jsonl`, `qrels/{train,test}.tsv`). File mtimes are 2021-03-19, consistent with the public BEIR `scifact.zip` release.
- Underlying dataset: SciFact (Wadden et al., EMNLP 2020, "Fact or Fiction: Verifying Scientific Claims"), repackaged by BEIR (Thakur et al., NeurIPS 2021 Datasets & Benchmarks).
- No README, licence file or download URL is in the local folder, so the exact download source cannot be confirmed from the files alone. Provenance and licence were checked against upstream documentation in the follow-up (`design_review.md` §4). The licence statements conflict across sources.

| File | Bytes | SHA-256 |
|---|---|---|
| corpus.jsonl | 8,106,566 | dec31c8182f3d744c7d2c09423756fd1d17cbef75808db13ba01cc0aab4d1ac6 |
| queries.jsonl | 209,731 | 8ff84a7c903f722981cd8d595c022660140c51867b27608a6d4910db86080313 |
| qrels/train.tsv | 14,502 | a53f2114831916c096b6c37d9e54da68cef4efdcdbd5ed46533601af972acf1d |
| qrels/test.tsv | 5,389 | 0864bb985e0ca2367ba217977e72004d549054b2b06666ed9d4825ac7c21284c |

## Counts

| Item | Count |
|---|---|
| Corpus documents (title + abstract) | 5,183 |
| Queries (claims) in queries.jsonl | 1,109 |
| Train: queries / judgments / unique relevant docs | 809 / 919 / 565 |
| Test: queries / judgments / unique relevant docs | 300 / 339 / 283 |
| Dev split | not present (BEIR ships train + test only) |

All judgments are binary (score = 1). Relevant docs per query: test 277 × 1, 14 × 2, 4 × 3, 3 × 4, 2 × 5; train 732 × 1, 53 × 2, 16 × 3, 7 × 4, 1 × 5.

## Integrity checks

| Check | Result |
|---|---|
| JSON parse errors / blank lines | 0 |
| Duplicate corpus IDs / query IDs | 0 / 0 |
| Missing or empty `_id`, `title`, `text` | 0 |
| Duplicate corpus content under different IDs | 0 |
| Malformed or duplicate qrels rows | 0 |
| Qrels query IDs missing from queries.jsonl | 0 |
| Qrels doc IDs missing from corpus | 0 |
| Query IDs shared between train and test qrels | 0 |
| Queries with no qrels in any split | 0 |

## Findings that affect evaluation

1. **Query metadata leaks gold labels.** 693 queries carry a `metadata` field mapping corpus doc IDs to SciFact evidence sentences and SUPPORT/CONTRADICT labels. Every metadata doc ID is also a qrels positive. Any label-free monitoring input must strip this field.
2. **Duplicate claim text across IDs.** (The follow-up found a much larger near-duplicate "sibling" overlap: 196/300 test queries share a relevant doc with a train query. See `design_review.md` §2.) Four pairs: 85/86 (both train, identical qrels), 89/90 (both train, differing qrels), 870 (test) / 871 (train), 1291 (train) / 1292 (test). The last two pairs cross the train/test boundary with identical text and identical relevant doc, which leaks from train into test.
3. **"Relevant" means cited, not necessarily evidence-bearing.** 485 of 1,258 qrel pairs (train 355, test 130) have no evidence annotation (SciFact NOT_ENOUGH_INFO cited docs). BEIR counts them as relevant.
4. **Mostly one relevant doc per query** (~92% of test queries). nDCG@10 and Recall@10 behave close to a single-document rank measure, and Recall@10 is near-binary per query.
5. **Small test set.** 300 queries. Per-window metrics will be noisy if monitoring windows split this further.
6. **Shared relevant docs across splits.** 181 docs are relevant in both train and test.
7. **Sparse coverage.** 4,516 of 5,183 docs are never judged relevant. Unjudged docs are treated as non-relevant, so some measured changes may reflect missing judgments rather than real degradation.
8. **BEIR "test" is the original SciFact dev set.** The original SciFact test labels are hidden, so there is no separate held-out split beyond train/test.
