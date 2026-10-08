# Retrieval Quality Regression Gate: feasibility protocol (prospective)

Frozen before any gate decision or performance was computed. Machine-readable twin: `configs/regression_gate.json` (SHA-256 `2045f975d4a4cff9ea827734432d58dd842bc5b2a7931de57bfb0eb574bf578d`).

## Scope change (documented, not retroactive)
Phases 1-2 asked whether retrieval degradation can be detected **without labels at monitoring time**. Those results stand unchanged.

This study asks a different, narrower engineering question: before deploying a system update, can a **small set of previously labeled canary queries** predict whether the update harms retrieval quality on **independent, unseen queries**? Labels are used, and the check runs before release rather than continuously. Nothing here re-answers the label-free question. `PROJECT_CHARTER.md` is not modified; whether to amend it is left to the user.

## Design
- **Gate:** for each candidate system state, compute paired ΔnDCG@10 (candidate − healthy) on k labeled canaries from the calibration partition. Primary rule: block iff the mean Δ is ≤ −0.02.
- **Truth:** mean paired ΔnDCG@10 on the 1,250 development queries. These are never seen by the gate, are disjoint by sibling group, and are near-duplicate-separated.
- **Update states (79):** no-op, C1, ANN, M1 at 5 prevalences, R128 (3 fractions × 10 seeds + full), and ID misalignment (4 fractions × 10 seeds). These are the label-only constructions and seeds. M1 prevalence is read as the fraction of queries served by the buggy path, via a deterministic per-query routing rule. Query-mix shift is excluded.
- **Budgets:** 20, 40, 80 and 160 canaries, each with 10 preselected seeded samples.
- **Secondary rules:** confident-harm and confident-safe, using one-sided 95% t-bounds. No tuning.
- **Baselines on the same canaries:** S1/S2 (Phase 1 |z_adj| rule) and A3 (any top-10 change).
- **Units:** update states are the units, and they are not independent within a family × severity cell. Canary-sample variation is reported as a range. States whose truth CI contains the threshold are flagged as ambiguous and kept.
- **Not used:** healthy validation, official dev qrels, official test. No training, no new data or faults, no expansion after results.
