# Regression gate: held-out evaluation protocol (FROZEN)

Frozen 2026-10-08, before any FiQA test retrieval outcome was computed. Machine-readable twin: `configs/final_gate_evaluation.json`. Supersedes `PROTOCOL_DRAFT.md`, which is kept for history. §7 is the user-approved §7-R with the user's clarifications.

## 1. Question
Does the frozen labeled-canary gate predict harmful retrieval-quality change on unseen test queries? This is tested on fresh realisations of known fault families and on one unseen fault family.

## 2. Frozen gate (unchanged from development)
- **Rule:** block iff the mean paired ΔnDCG@10 (candidate − healthy) over the canaries is ≤ −0.02 (δ = 0.02).
- **Primary canaries:** the 160 calibration queries in `data/splits/regression_gate_primary_canaries_160.json`, selected by rule and never evaluated.
- **Labels:** official-train qrels for calibration queries.
- **Retriever:** TAS-B, exact search, the frozen healthy index.
- **Robustness only:** the 10 development samples at each budget (20/40/80/160) are correlated robustness checks, **not independent confirmation**.

## 3. Truth
- Mean paired ΔnDCG@10 over the 648 official test queries (official test qrels). Harmful iff ≤ −0.02.
- **Ambiguous** iff the query-bootstrap 95% CI (B = 2000, seed 95) contains −0.02.
- Descriptive δ sensitivity: 0.01 and 0.04.
- Healthy validation stays unused.

## 4. Update states (109)
- **Controls:** NOOP, C1, ANN (deterministic; nprobe 64).
- **M1:** p ∈ {.05, .10, .25, .50, 1.0}, per-query routing with the fresh seed 90002 (one realisation, nested in p).
- **R128:** f ∈ {.10, .25, .50} × seeds 3000 + s (s = 0-9), nested in f within a seed, plus f = 1.0 (deterministic).
- **IDM:** f ∈ {.02, .05, .10, .25} × seeds 4000 + s, nested in f within a seed.
- **Unseen shard loss:** corpus rows permuted by `default_rng(5000 + s)` (s = 0-9) and split into 20 equal shards. Shards 0..m−1 are lost for m ∈ {1, 2, 5} (nested in m); lost docs are removed from the index. This family was never run on development.

**Independent realisation ids:** M1 = one; R128 full = one; R128/IDM/shard = one per seed; each control = one.

## 5. Comparators (same canaries and states)
- A3: block on any canary top-10 change.
- S1, S2: the Phase 1 |z_adj| > 1.959964 rule, with the calibration window-pool reference.
- The t-bound rules are descriptive only.

## 6. Reporting
- Per family: numerator and denominator for misses and false blocks; independent-realisation counts; single-realisation families flagged.
- Two truth versions: (a) ambiguous states excluded, (b) all states with the fixed −0.02 point truth.
- Undefined denominators are reported as undefined, never as zero error.
- Canary-sample robustness at every budget, agreement (Spearman, MAE), cost, and development-to-test shift for repeated deterministic states.

## 7. Interpretation (approved §7-R with clarifications)
Primary set, k = 160, δ = 0.02.
1. **Rates per group.**
   - Miss = harmful states passed / harmful states. False block = non-harmful states blocked / non-harmful states.
   - Groups: known families M1, R128, IDM; unseen shard loss; controls (NOOP, C1, ANN).
   - Undefined if the denominator is 0.
2. **Equal family weight.**
   - Macro miss = mean over known families with a defined miss rate. Macro false block = mean over known families and controls with a defined rate.
   - Families with no evaluable states contribute nothing (never a zero). IDM counts as one family.
3. **Balanced error:** BER = ½(macro miss + macro false block), for the gate and for each of A3, S1 and S2. It is undefined if either part is undefined.
4. **Ambiguity.**
   - Ambiguous states are reported separately and excluded in truth version (a).
   - A family with more than half of its states ambiguous is **INCONCLUSIVE**.
   - Shard loss is evaluable only if ≥ 3 distinct realisations produce non-ambiguous harmful states **and** ≥ 3 produce non-ambiguous non-harmful states; otherwise shard loss is INCONCLUSIVE.
5. **Sanity (gate only).** If the gate blocks NOOP or C1, interpretation stops and the cause is investigated. A bug is not assumed.
6. **Verdict,** evaluated in this order.
   - **NO-GO** (truth version a), if any holds:
     - gate BER ≥ the best defined baseline BER;
     - macro miss > 0.5;
     - macro false block > 0.5.
   - **GO,** only if all hold, under truth version (a) **and** again under truth version (b):
     - gate BER < BER of each of A3, S1 and S2;
     - macro miss ≤ 0.25 and macro false block ≤ 0.25;
     - at least 2 known families have a defined miss rate (so no single family carries the miss estimate);
     - no known family is INCONCLUSIVE;
     - shard loss is evaluable, with miss ≤ 0.25 and false block ≤ 0.25;
     - at least 6 of the 10 development canary samples at k = 160 meet the known-family limits (version a).
   - **INCONCLUSIVE:** otherwise. This includes a GO under (a) that fails under (b).

**Disclosure:** the 0.25 limits are about twice the development error (macro miss ≈ 0.13, false block ≈ 0.10 at k = 160) and were informed by development results. The "≥ 2 known families with a defined miss rate" condition implements the instruction that IDM must not dominate the conclusion.

## 8. Execution safeguards
- Stage A computes canary-side decisions for all states, budgets and samples, then hashes and writes them before stage B loads truth qrels.
- Stage B encodes and retrieves the truth queries and computes truth.
- Test mode requires `--i-have-explicit-approval` and `SFRD_GATE_TEST_APPROVED=YES`, and refuses to run if `experiments/final_gate_evaluation/GATE_TEST_EXECUTED` exists. The marker is written before execution.
- The protocol, config, canary files and partition manifest hashes are asserted.
- The dev dry run uses the 1,250 development queries as truth stand-in (plumbing only; never alters choices).

## 9. Can / cannot establish
- **Can:** whether the frozen gate with one fixed canary set predicts harmful versus non-harmful updates on unseen FiQA test queries, for fresh realisations of three known families and one unseen mechanism, and at what cost.
- **Cannot:**
  - other datasets, retrievers, real update types or base rates;
  - query drift;
  - statistical guarantees on miss or false-block rates;
  - general unseen-failure robustness (one unseen family is one example).
