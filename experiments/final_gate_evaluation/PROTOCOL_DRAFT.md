# Regression gate: held-out evaluation protocol (DRAFT — not frozen, not approved for execution)

Status: draft for user approval. No FiQA test retrieval outcome has been computed. Items marked **[DECISION]** need approval before freezing.

## 1. What is tested
Does the **frozen** labeled-canary gate predict harmful retrieval-quality change on **unseen test queries**, for fresh realisations of known fault families and for one **unseen** fault family?

## 2. Frozen elements (unchanged from development)
- **Gate rule:** block iff the mean paired ΔnDCG@10 (candidate − healthy) over the canaries is ≤ −0.02.
- **Retriever:** TAS-B, exact search, the frozen healthy corpus index, the frozen partitions.
- **Primary canary set:** 160 calibration queries, `data/splits/regression_gate_primary_canaries_160.json`. Selected by a fixed rule: the next seeded draw, index 10, which was never evaluated. It was not chosen for performance.
- **Canary-selection sensitivity:** the 10 development samples at each budget (20/40/80/160), unchanged.
- **Canary labels:** official-train qrels for calibration queries only.

## 3. Truth
- Mean paired ΔnDCG@10 over the **648 official FiQA test queries**, using official test qrels. Harmful iff ≤ −0.02, with descriptive sensitivity at 0.01 / 0.04.
- Test truth 95% CI: query bootstrap, B = 2000. States whose CI contains −0.02 are flagged ambiguous and kept.
- Healthy validation remains unused and reserved.

## 4. Update states
| Group | States | Realisations |
|---|---|---|
| Harmless or mixed controls | NOOP (C0), C1 (L2 normalisation), ANN (IVF nprobe 64) | deterministic |
| M1 query pooling bug | p ∈ {.05, .10, .25, .50, 1.0} via per-query routing | fresh routing seed 90002 (Decision A) |
| R128 partial re-index | f ∈ {.10, .25, .50} × 10 seeds, plus f = 1.0 | fresh seeds 3000 + s (Decision A) |
| IDM ID misalignment | f ∈ {.02, .05, .10, .25} × 10 seeds | fresh seeds 4000 + s (Decision A) |
| **Unseen: shard loss** | corpus split into 20 equal shards by `default_rng(5000 + s).permutation`; lose m ∈ {1, 2, 5} shards (f = .05, .10, .25); lost docs are removed from the index | **Decision B — APPROVED in principle:** 20 deterministic, label-independent shards; 1/2/5 shards lost; 10 seeds each, 30 states; never run on development |

**Decision A — APPROVED in principle (2026-10-08): fresh, pre-frozen seeds independent of development.** With the development seeds, canary decisions would be identical to development (the same canaries meet the same states), so only the truth side would be new. Fresh seeds make both the gate decision and the truth new. Deterministic states (NOOP, C1, ANN, R128 f = 1.0, M1 p = 1.0) are necessarily repeats.

## 5. Comparators (same canaries, same states)
- A3: block on any canary top-10 change.
- S1 / S2: Phase 1 |z_adj| > 1.96 rule with the calibration reference (known caveat: the reference overlaps the canary frame).
- Secondary, descriptive only: confident-harm and confident-safe t-bound rules.

## 6. Reporting (all pre-defined)
- **Primary table (k = 160 primary set, δ = 0.02):** harmful blocked, non-harmful blocked, harmful missed. Shown by family and severity, separately for known families and the unseen shard-loss family, and with and without ambiguous states.
- **Independent units:** each count is also given at the level of independent realisations (seeds / deterministic states). No CI over states treats them as independent.
- **Canary-selection sensitivity:** mean and min-max over the 10 samples at each budget.
- **Agreement:** Spearman and MAE between canary Δ and test truth.
- **Cost:** per-check CPU time and the labeled-query budget.
- **Development to test:** the test truth shift against development truth, for states shared with development (deterministic states).

## 7. Pre-specified interpretation [DECISION C]
The gate is described as **confirmed on held-out data** only if, at k = 160 with the primary set:
1. among non-ambiguous states, it blocks more harmful states than S1 and S2 **and** false-blocks fewer non-harmful states than A3;
2. on the unseen shard-loss family, it blocks a majority of non-ambiguous harmful states while false-blocking a minority of non-ambiguous non-harmful ones.

Otherwise the result is reported as **not confirmed**. In both cases the full tables are reported.

## 8. Execution safeguards (to implement before execution)
- Stage A computes canary-side gate and baseline decisions for every state and hashes them before stage B loads test qrels.
- One-shot test guard (approval flag + environment variable + marker file), as in Phase 1.
- Plumbing dry run with development queries standing in for test; never used to alter choices.
- Hashes of the protocol, the canary file and the code are asserted.

## 9. What this can and cannot establish
**Can:** whether one frozen gate rule, with one fixed labeled canary set, predicts harmful versus non-harmful updates on unseen queries of the same dataset. This covers fresh realisations of three known fault families and one unseen mechanism, for one retriever, along with its cost.

**Cannot:**
- generalisation to other datasets, retrievers, real update types or production base rates (the harmful/non-harmful mix is designed, so precision-like rates are not meaningful);
- robustness to query drift between labelling and release;
- statistical guarantees on miss or false-block rates (few independent realisations);
- general "unseen failure" robustness. **One unseen family is one example**, not a sample of failure types.

## 7-R. PROPOSED replacement for §7 (pending user approval; §7 above remains the draft of record until approved)

Primary set k = 160, δ = 0.02. Ambiguous = test-truth 95% CI contains −0.02.

1. **Error rates per family, ambiguous states excluded.**
   - Miss rate = harmful states passed / harmful states.
   - False-block rate = non-harmful states blocked / non-harmful states.
   - Groups: M1, R128, IDM (known), shard loss (unseen), and controls (NOOP, C1, ANN).
   - Each rate is reported with its number of states and of independent realisations; nested severities and single-routing M1 count as one realisation.
2. **Equal family weight.**
   - Known-family macro miss rate = mean over known families that have ≥ 1 non-ambiguous harmful state.
   - Macro false-block rate = mean over known families plus controls.
   - IDM therefore counts as one family. Families resting on a single realisation are flagged.
3. **Baseline comparison.** Macro balanced error, BER = ½(macro miss + macro false-block), for the gate versus A3, S1 and S2 on the same canaries. Misses and false blocks are also shown separately.
4. **Ambiguous states** are reported separately with their decisions and truth CIs, and never counted as errors. If more than half of a family's states are ambiguous, that family is INCONCLUSIVE.
5. **Verdict:**
   - **GO:** on known families, the gate's BER is below each of A3, S1 and S2, macro miss ≤ 0.25 and macro false-block ≤ 0.25. On shard loss, miss ≤ 0.25 and false-block ≤ 0.25. And at least 6 of the 10 development canary samples at k = 160 meet the same known-family limits (no selection fragility).
   - **NO-GO:** on known families, the gate's BER is not below the best baseline's, **or** macro miss > 0.5, **or** macro false-block > 0.5.
   - **INCONCLUSIVE:** anything else. This includes passing on known families but failing or not being evaluable on shard loss, too many ambiguous states, or selection fragility.
6. **Sanity check (not a criterion):** NOOP and C1 must pass; a block there indicates an implementation fault and stops interpretation.

The 0.25 limits are roughly twice the development error (macro miss ≈ 0.13, false-block ≈ 0.10 at k = 160). They were informed by development results, and this is disclosed.
