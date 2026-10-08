# Experiment 9: Retrieval Quality Regression Gate feasibility (development only)

Protocol: `PROTOCOL.md` and `configs/regression_gate.json` (SHA-256 `2045f975…578d`, frozen before execution). Code: `scripts/run_regression_gate.py`; tests: `tests/test_regression_gate.py`. Canary samples: `data/splits/regression_gate_canary_samples.json`. Gate decisions were hashed before the truth stage (`stage_a_decisions.json`). Results: `gate_results.json`. Healthy validation, official dev qrels and official test were not loaded. No model was trained.

## Setup
79 candidate update states in 16 family × severity cells. Truth is the mean paired ΔnDCG@10 on the 1,250 development queries, which the gate never sees.
- At δ = 0.02, **23 states are harmful**: M1 full, R128 full, 1 IDM f = .05 realisation, and all 20 IDM f = .10/.25 realisations.
- **8 states are ambiguous** (truth CI contains −0.02), including R128 full.

## Primary rule: block iff the canary mean ΔnDCG@10 ≤ −0.02
Counts over the 79 states: mean (min-max) across 10 canary samples.

| Canaries | Harmful blocked (of 23) | Non-harmful blocked (of 56) | Harmful missed | Spearman(canary Δ, true Δ) | MAE |
|---|---|---|---|---|---|
| 20 | 16.2 (12-20) | 8.7 (1-16) | 6.8 | 0.59 | 0.017 |
| 40 | 18.0 (14-21) | 9.5 (3-18) | 5.0 | 0.66 | 0.014 |
| 80 | 19.3 (16-22) | 8.0 (4-22) | 3.7 | 0.77 | 0.009 |
| 160 | 20.1 (19-21) | 5.2 (0-10) | 2.9 | 0.84 | 0.007 |

Excluding the 8 ambiguous states at k = 160: 19.1 of 21 harmful blocked, 3.3 false blocks, 1.9 missed.

**Block rate by cell (k = 40 → 160):**
- IDM f = .25: 0.98 → 1.00
- M1 full: 0.9 → 0.9
- IDM f = .10: 0.65 → 0.82
- R128 full: 0.5 → 0.8
- False blocks concentrate just below the threshold: M1 p = .5 (true −0.013) 0.6 → 0.6, IDM f = .05 (−0.015) 0.29 → 0.24, R128 f = .5 (−0.011) 0.29 → 0.22, ANN (−0.007) 0.6 → 0.1.
- No-op and C1: 0 at every budget.

## Baselines on the same canaries
- **A3 (any top-10 change):** blocks all 23 harmful states but also about 54 of 56 non-harmful ones. It is a change detector.
- **S1 / S2 (Phase 1 |z| rule):** miss most harmful states (S1 at k = 160: 1.1 blocked, 5.4 false blocks; S2: 3.3 / 6.5). Results swing widely across canary samples (some samples block 42-54 states) because the unpaired reference overlaps the canary frame and z grows with k.

## Secondary rules (not tuned)
- **Confident-harm** (upper bound ≤ −0.02): almost no false blocks (≤ 0.2) but misses many (k = 160: 10.1 missed).
- **Confident-safe** (lower bound > −0.02 to pass): misses almost nothing (k = 160: 0.1) but false-blocks 23-28 states.

## δ sensitivity (k = 160, point rule)
- δ = 0.01: 33.6 of 39 blocked, 9.2 false.
- δ = 0.04: 9.9 of 10 blocked, 2.4 false.

## Cost per release check (M1 Pro CPU)
Encode and search k canaries on the candidate index: 0.08 s (k = 20), 0.13 s (40), 0.23 s (80), 0.43 s (160). One-time labels: k queries (sample 0 had 80 / 127 / 236 / 381 relevance judgments). Building the candidate index is a deployment cost and is not counted.

## Limitations
- **Units:** update states are not independent. Realisations within a cell share queries and construction, and **21 of 23 harmful states are one family (IDM)** (erratum: an earlier version said 20; see `experiments/final_gate_evaluation/readiness_audit.json`): M1 and R128 contribute one harmful state each. Behind the 23 harmful states are only 12 independent fault realisations (10 IDM seeds, M1 full, R128 full). Per-family generalisation is therefore untested, and no CI over states is reported.
- **Truth is itself an estimate:** the development mean has a CI half-width of about ±0.009, and 8 states are ambiguous. Some gate "errors" near −0.02 are irreducible at this evaluation size.
- **Same distribution:** canaries and evaluation queries come from the same FiQA distribution at the same time; query drift between labelling and release is not modelled. Faults are simulated, there is one retriever and one dataset.
- **M1 partial states** use a deterministic routing translation of the documented prevalence; one routing realisation.
- **Baselines:** S1/S2 are the existing Phase 1 rules, not an optimised paired label-free check, so the comparison is to the existing checks only.
