# Experiment 4: second degradation scenario, design proposal

Date: 2026-10-07. Status: **PROPOSAL, PENDING APPROVAL.** Nothing implemented or run; test untouched; detectors and thresholds unchanged (exploratory adjusted rule retained).

## Candidate A: partial re-index with a shortened sequence limit (index-side config drift) — recommended

- **Mechanism:** a re-indexing or backfill job re-embeds a fraction *f* of the corpus with a wrong `max_seq_length` (e.g. 128 instead of 512). Same model, same pooling, same dimension, so it fails silently. This is a common config regression in embedding pipelines.
- **What changes:** only the stored embeddings of the affected docs (shorter content seen). Queries, model, search, k, tie rule and the unaffected docs are all unchanged.
- **Severity:** fraction f of the corpus re-indexed (seeded random doc subset, nested across levels). Proposed grid: f ∈ {0, 0.10, 0.25, 0.50, 1.0}. Truncation length is fixed at one predeclared value.
- **Validity of SciFact judgments:** good. Doc IDs and doc *content* are unchanged; only the representation is degraded, so the qrels still describe what should be retrieved.
- **Caveats:**
  - Docs ≤ 128 tokens are unaffected (natural partial exposure).
  - Relevant docs are longer than average (17.5% already exceed 512 tokens vs 8.8% of the corpus), so a shorter limit may hit relevant docs more than random docs. The damage then partly reflects the length distribution of SciFact's relevant docs, which must be reported.
- **Cost:** re-encode at most the full corpus at the shorter length, about 1–2 min on CPU. No new model or dependency.

## Candidate B: missing documents (ingestion drop)

- **Mechanism:** a failed ingestion batch leaves a random fraction *f* of docs absent from the index.
- **What changes:** the searchable set only. Nothing else.
- **Validity:** measurable, but damage is almost mechanical: a query is harmed if and only if its relevant doc was dropped (or it moves into the top 10 because better candidates disappeared). With about 1.1 relevant docs per query, expected damage is about f × baseline success. It mostly measures qrels coverage, not retrieval behaviour.
- **Detection relevance:** scores barely change unless dropped docs were top-ranked, so it's a valid "truly silent" case. But the label-free signal is expected to be near-absent, and that conclusion is largely predictable in advance.

## Controls (for A)

- **C0-doc:** re-index the same random fraction with the *approved* config. It must be bitwise-identical to the frozen corpus embeddings (null).
- **Natural null subset:** docs already ≤ the shortened limit, reported separately; their representation is unchanged by construction.
- **Benign variant (proposed):** re-index the fraction with the approved config but a different batch size or ordering, as a near-null numeric perturbation. It would show whether detectors react to non-harmful re-index noise.
- **Healthy reference:** the frozen run1 baseline. Comparison is paired per query.

## What A adds beyond pooling mismatch

- **Document-side and system-wide:** every query can be affected through its candidate set. Exposure is a property of the *index* (fraction f), not of per-query traffic prevalence. That tests whether query-window detectors can see index-wide drift.
- Damage per query depends on whether *its* relevant docs (and competitors) were re-indexed. That gives a different damage–signal relationship from M1.
- Doc-side truncation shrinks some doc vectors and changes score scales for a subset of docs. It's a second, independent test of scale-sensitive (S1) vs scale-invariant (S2) statistics.

## Main methodological risks

1. **Window design doesn't transfer.** Prevalence-based windows assume per-query exposure. Index-side faults expose every window equally, so severity becomes f. Windows still sample queries, but there's no healthy/faulty mix within a window, and healthy and degraded windows differ only by system state.
2. **Length confounding** (above): damage concentrated on long relevant docs.
3. **Possible improvement.** Truncation could help some queries (e.g. noisy abstract tails). Report the harmed/improved split.
4. **Small damage at low f.** Low-f windows may carry negligible damage, as at low prevalence before.
5. **Dependence:** the same doc subset affects many queries, which adds a shared-cause correlation. Uncertainty must also be bootstrapped over the random doc subset (draw several subsets per f), not only over query groups.

## Decisions requiring approval

1. Scenario A (recommended) vs B.
2. Shortened limit: 128 (recommended: a clear but realistic regression) vs 256.
3. Severity grid f ∈ {0, .10, .25, .50, 1.0}, plus multiple seeded doc subsets per f (recommended: 5).
4. Controls: C0-doc null (required) and the near-null batch/order variant (optional).
5. Window design for index-side faults: severity = system state f; windows of 40/20 queries as before.
