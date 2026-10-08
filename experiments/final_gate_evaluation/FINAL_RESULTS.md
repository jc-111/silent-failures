# Regression gate: held-out results (single execution)

Executed once, 2026-10-08, with explicit user approval, from commit `4c41518`.
- Pre-run checks: protocol, config, runner, canary and partition hashes matched the frozen values; 83/83 tests passed; no prior marker existed.
- The marker `GATE_TEST_EXECUTED` was written before execution.
- **Stage-A gate decisions hash `3260e721…f38d` is identical to the development dry runs**, so gate decisions were fixed before any test label was read.
- Full output: `test_final/results.json`, `test_final/stage_a_*`, `test_final_stdout.log`. No change was made after execution.

## Verdict (pre-registered §7): **INCONCLUSIVE**
- The GO conditions all hold with ambiguous states excluded.
- They fail with all 109 states at the fixed −0.02 point truth:
  - macro miss is 0.35 (> 0.25), driven by the single R128 harmful state;
  - shard-loss miss is 4/15 = 0.27 (> 0.25).
- Per §7 (clarification 3), a GO that depends on excluding ambiguous states is INCONCLUSIVE. No NO-GO condition fired.
- Robustness: 9/10 development canary samples at k = 160 meet the known-family limits.

## Primary gate (160 canaries, δ = 0.02; 648 test queries)
| Group | Excluding ambiguous: missed / harmful, false blocks / non-harmful | All states (point truth) | Harmful realisations |
|---|---|---|---|
| IDM | 0/14, 0/11 | 1/20, 0/20 | 10 seeds |
| M1 | 0/1, 0/3 | 0/1, 0/4 | 1 (single routing) |
| R128 | — (no non-ambiguous harmful), 0/24 | **1/1**, 0/30 | 1 (deterministic full re-index) |
| Shard loss (unseen) | 0/10, 0/8 | 4/15, 3/15 | 10 seeds |
| Controls | —, 1/3 (ANN) | —, 1/3 | — |
| **Total** | **0/25 missed, 1/49 false blocks** | **6/37 missed, 4/72 false blocks** | |

- 35 of 109 states are ambiguous (truth CI contains −0.02), concentrated in IDM f = .05, R128 f = .5, shard m = 2, M1 p = .5 and R128 full.
- **Missed (point truth):** R128 full (truth −0.0245, canary estimate −0.0001), IDM f = .10 s9, and shard m = 2 s4/s6/s7/s8.
- **False blocks:** ANN (truth −0.003, canary −0.020) and shard m = 2 s0/s1/s9.
- All errors fall in ambiguous states except R128 full's canary estimate, which was far from its truth.
- Agreement of canary Δ with test Δ across states: Spearman 0.81, MAE 0.008.

## Baselines (balanced error; excluding ambiguous / all states)
- Gate 0.042 / 0.217
- S2 0.250 / 0.365
- A3 0.417 / 0.417 (blocks almost every change; false-block 0.83)
- S1 0.417 / 0.500

δ sensitivity (all states): gate 0.267 at δ = 0.01 and 0.054 at δ = 0.04, the lowest balanced error at each δ.

## Development → test (deterministic repeats)
- M1 full −0.0325 → −0.0341
- R128 full −0.0221 → −0.0245
- ANN −0.0066 → −0.0029

## Cost
- The runner recorded stage timings: stage A, all 109 states × 41 canary sets, 96 s; total 149 s.
- Per-check cost was not re-measured by the runner. The feasibility benchmark gives 0.43 s CPU per 160-canary check, plus 160 one-time labeled queries.

## Interpretation limits
- **Clear cases separate cleanly; near-threshold cases do not.**
- Two families rest on one harmful realisation each; for R128 that single state was missed, so R128 harmful detection is **not** supported.
- 10 canary samples are correlated robustness checks, and one of them (k = 160, s7) misses 57% of known-family harm.
- One dataset, one retriever, simulated faults, and one unseen family.
