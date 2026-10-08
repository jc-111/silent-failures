# Final held-out evaluation: results

Executed once on 2026-10-07 under the frozen protocol and approved Amendment 1, with explicit user approval, from commit `de78c4b`. All frozen hashes were asserted at start, and stage-1 detector outputs were hashed before labels loaded (see `test_final/stage1_manifest.json`). Full results: `test_final/results.json`. Dev comparison: `dev_dryrun5_amend1_final/results.json` (same code). No method, threshold, scenario or definition was changed after the test run. Test n = 300 (247 sibling groups).

## Retrieval quality

| | Dev (n = 323) | Test (n = 300) |
|---|---|---|
| Healthy nDCG@10 / Recall@10 | 0.683 / 0.786 | **0.643 / 0.762** |
| M1 ΔnDCG@10 (95% CI) | −0.077 (−0.108, −0.051) | **−0.069 (−0.094, −0.044)** |
| M1 ΔRecall@10 | −0.075 | −0.088 (−0.124, −0.053) |
| M1 harmed / unchanged / improved | 84 / 224 / 15 | 71 / 211 / 18 |
| R128 f = 0.10, across realisations | −0.009 (−0.018, −0.002) | **−0.007 (−0.016, +0.001)** |
| R128 f = 0.25 | −0.023 (−0.036, −0.010) | −0.019 (−0.032, −0.008) |
| R128 f = 0.50 | −0.031 (−0.050, −0.013) | −0.036 (−0.056, −0.017) |
| R128 f = 1.0 | −0.071 (−0.106, −0.038) | **−0.067 (−0.098, −0.039)**; 66 / 210 / 24 |
| R128 fixed indexes with CI excluding 0 (f = .10 / .25 / .50) | 1 / 5 / 5 of 5 | 2 / 4 / 4 of 5 |
| Between-subset SD (f = .10 / .25 / .50) | .004 / .003 / .006 | .008 / .007 / .012 |
| C1, C0, R128 control | Δ = 0 exactly | Δ = 0 exactly (all top-10 / top-100 checks pass) |

**Subgroups (test ΔnDCG, M1):** evidence −0.069 (n = 175); NoInfo −0.071 (n = 112); mixed −0.050 (n = 13); R3 −0.092 (n = 232); no-sibling −0.080 (n = 104).
**R128 f = 1.0:** evidence −0.078; NoInfo −0.052; R3 −0.099; no-sibling −0.042.
**External sanity check (now permissible):** healthy test nDCG@10 = 0.643, consistent with the BEIR paper's TAS-B SciFact figure (about 0.643).

## Detectors (primary reference: 484 calibration queries; w = 40)

| | S1 dev | S1 test | S2 dev | S2 test |
|---|---|---|---|---|
| Healthy alarm, conditional | 0.081 | 0.042 | 0.077 | 0.035 |
| Healthy alarm, unconditional over reference: mean (median) [p10, p90] | 0.100 (0.080) | **0.059 (0.048) [0.030, 0.105]** | 0.093 (0.077) | **0.054 (0.038) [0.027, 0.107]** |
| Disjoint healthy windows | 0/8 | 0/7 [0, 0.41] | 1/8 | 1/7 [0.004, 0.58] |
| M1 p = .10: mean z shift / alarm | −1.02 / 0.07 | −1.04 / 0.12 | −0.35 / 0.04 | −0.34 / 0.03 |
| M1 p = .25: shift / alarm / abs AUROC / signed AUROC | −2.55 / 0.52 / 0.84 / 0.97 | **−2.62 / 0.70 / 0.94 / 0.98** | −0.88 / 0.03 / 0.43 / 0.76 | **−0.86 / 0.06 / 0.56 / 0.75** |
| M1 p = .50: alarm / signed AUROC | 1.00 / 1.00 | 1.00 / 1.00 | 0.17 / 0.93 | 0.30 / 0.92 |
| C1 p = .05: alarm (benign) | 0.998 | **1.000** | 0.077 | **0.035** (= healthy) |
| R128 f = 1.0: shift / alarm / abs AUROC / signed AUROC | −0.79 / 0.066 / 0.47 / 0.71 | **−0.76 / 0.073 / 0.56 / 0.72** [signed CI 0.64–0.78] | +0.06 / 0.10 / 0.52 / 0.48 | **+0.15 / 0.076 / 0.53 / 0.46** |
| R128 f = 0.5 (seed 0): shift / alarm | −0.18 / 0.069 | −0.29 / 0.039 | +0.23 / 0.12 | +0.01 / 0.046 |
| Within-severity ρ(abs z, damage), M1 p ≤ .5 | −0.04 to −0.16 | −0.01 to −0.07 | +0.02 to −0.18 | +0.01 to −0.13 |

- **Option B reference (317):** test healthy unconditional alarm 0.085 (S1) and 0.068 (S2), higher and more variable than with the primary reference. Exposure shifts are essentially unchanged (e.g. M1 p = .25 S1 −2.6).
- **w = 20:** same pattern. Healthy unconditional 0.053 (S1) and 0.045 (S2).
- **No-sibling subset (104):** M1 shifts match the full set (S1 −2.55 at p = .25). R128 f = 1.0 S1 −0.48, S2 +0.37.

**Cost:** healthy query encoding 26 ms (median, CPU); exact search 1.8 ms per query; detectors 8.7 µs per 40-query window, 0 extra model calls, about 6 floats of state. Scenario construction (offline): M1 test re-encode 0.9 s; R128 corpus at 128 tokens 47.6 s.

## Supported conclusions

1. Both failures cause measurable quality loss on held-out queries: query-side pooling mismatch −0.069 and full 128-token re-index −0.067 nDCG@10. Damage replicates dev within CIs.
2. Partial re-index damage grows with f on average, but at f = 0.10 it isn't distinguishable from 0 on test.
3. Frozen label-free score detectors **track injected exposure, not damage**: within-severity |ρ| ≤ 0.13 for p ≤ 0.5, on dev and test.
4. **S1** responds strongly to query-side mismatch (alarm 0.70 at 25% exposure) but **alarms on 100% of benign C1 windows**. It can't separate harmful from harmless score shifts.
5. **S2** is immune to C1 by construction but much less sensitive (alarm 0.06 at 25%, 0.30 at 50% M1 exposure).
6. **Index-side truncation is close to invisible at the alarm level.** S1 has a small, consistent directional shift at full re-index (signed AUROC 0.72; alarm 0.073 vs healthy 0.042). S2 doesn't respond.
7. Monitoring overhead is negligible (microseconds, no model calls).

## Not supported

- Any 5% FPR control. Test healthy rates are about 0.04–0.06 under the primary reference but vary with the reference draw (p90 about 0.11), and calibration can't validate them.
- Harmful-degradation detection performance.
- Detection delay.
- Generalisation beyond SciFact, TAS-B and these two scenarios.
- Production validity.

## Differences from dev (reported, not selected)

- Healthy FPR was lower on test than dev: the test windows happened to sit closer to the calibration reference (a sample offset).
- M1 harm was evenly split between evidence and NoInfo queries on test; on dev, evidence queries were harmed more.
- R128 f = 0.10 lost significance on test.
- Between-subset R128 variability was about 2× dev.
- The S1 absolute-z AUROC for M1 at low exposure rose above 0.5 on test (offset effect, as anticipated in Amendment 1).

## Erratum (2026-10-07, found by the claims audit; results unchanged)

Supported conclusion 3 said within-severity |ρ| ≤ 0.13 for p ≤ 0.5 "on dev and test". The saved results show a maximum |ρ| of **0.18 on dev** (S2, p = 0.5: −0.176) and **0.13 on test** (S2, p = 0.5: −0.131). The conclusion (weak association between anomaly score and damage at fixed exposure) is unchanged. See `claims_audit.json`.
