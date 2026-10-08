# Experiment 8: Phase 2 detection pilot (development only)

Pre-registered in `configs/phase2_pilot.json` (SHA-256 `7dae4146…4056`) before any detector output. Stage 1 (`scripts/run_phase2_pilot_features.py`) computed label-free features and hashed them (`stage1_manifest.json`) before stage 2 (`scripts/run_phase2_pilot_eval.py`) loaded development / lr_train qrels. Healthy validation, official dev qrels and official test were never loaded. Full results: `pilot_results.json`. Tests: `tests/test_phase2_pilot.py`. C1 audit: `c1_near_tie_audit.json`.

## Primary results (5 adequacy-passing conditions, equal weight; overlapping windows; 95% query-bootstrap CI)

| Detector | Within-severity harm AUROC | Harm TPR | Alarm on non-harmful windows of the same conditions |
|---|---|---|---|
| S1 | 0.509 [0.493, 0.528] | 0.42 | 0.43 |
| S2 | 0.501 [0.481, 0.520] | 0.18 | 0.18 |
| A3 canaries (state-level) | 0.503 | 1.00 | 1.00 |
| A4 r = 0.25 | 0.520 [0.495, 0.526] | 0.12 | 0.12 |
| A4 r = 1 (cost reference) | 0.528 [0.515, 0.547] | 0.33 | 0.29 |
| Untrained OR | 0.500 | 1.00 | 1.00 |
| LR (all families) | 0.525 [0.498, 0.531] | 0.87 | 0.86 |
| LR (leave-one-family-out) | 0.497 [0.474, 0.507] | 0.89 | 0.88 |

Per condition, index-side faults (R128 f = 1.0, IDM f = .05/.10): S1/S2 alarm 3-7% (= healthy); A3 alarms 100%.

**Controls (alarm rate):** development healthy S1 .041, S2 .031, A3 0, A4 .059, OR .033, LR .052 (5% is a calibration target, not validated). C1 (zero damage): S1 and OR 1.00 at every p, others at healthy level, A3 0 (3 of 30 canary sets would alarm via float32 near-ties). QMIX long queries: S1 .35, OR .20. ANN (mixed damage): A3/OR 1.00 on both harmful and non-harmful windows; LR .28 / .23.

**Pre-registered comparisons:**
- A3 TPR on index-side minus S1: +0.96 [0.89, 0.96], but A3 alarms equally on non-harmful ranking changes (1.00 vs 1.00).
- A4 r = 0.25 AUROC minus S1: +0.011 [−0.025, 0.021]. A4 r = 1: +0.019 [0.002, 0.037].
- LR AUROC minus S1: +0.017 [−0.015, 0.026].
- LR leave-one-family-out TPR vs the untrained OR and best single signal: M1 −0.24 [−0.30, −0.22], R128 0.00, IDM −0.05 [−0.09, −0.02].

**A3 canary-selection sensitivity:** all 30 canary sets detect every index-side state (including the near-harmless R128 f = .10 and IDM f = .02) and ANN; M1 at p = .05 alarms with probability 0.87 per check.

**Cost:** cross-encoder on real retrieved top-10s ran at 99 pairs/s (about 1.0 s per check at r = 0.25, 4.0 s at r = 1, vs about 1.26 s to serve 40 queries). A3: about 114 ms per check (benchmark).

## Go/no-go (pre-registered rules)
- **A3:** STOP as a harm detector (non-harmful ranking changes alarm as often as harmful ones). Kept as a system-change / integrity check: it detects index-side faults that S1/S2 miss.
- **A4:** STOP (r = 0.25 shows no within-severity gain; the r = 1 gain of about 0.02 AUROC costs more compute than serving).
- **LR:** STOP (does not beat the untrained combination on held-out families; it mostly re-learns A3 and S1).

## Validity notes
- Bootstrap CIs: see "CI audit" below. (An earlier version of this note blamed duplicate queries; the audit refuted that.)
- Primary conditions were selected from development damage labels; one dataset, one retriever, simulated faults.
- Within-severity AUROC is bounded by label noise (15-25% of windows near δ; 48% of queries at nDCG = 0).
- A3's zero healthy alarms is a deterministic-simulation artefact.

## CI audit (after the pilot; diagnostic only, no reported number changed)

Two of all reported intervals exclude their point estimate: S1 TPR on R128 f = 1.0 (0.043 vs [0.044, 0.138]) and the equal-weight S1 TPR that averages it (0.425 vs [0.425, 0.464]). `scripts/audit_pilot_bootstrap.py` → `bootstrap_audit.json` compared the fixed pre-registered windows with (b) fresh windows from the unresampled pool and (c) the query-resampled bootstrap (B = 200 each).

- **Cause: estimand mismatch, not duplication.** Point estimates are conditional on the single pre-registered set of 1,000 overlapping windows. The bootstrap redraws windows in every replicate, so its CI is an interval for the alarm rate averaged over window draws.
- The pre-registered set happens to have low dispersion: S1 window-mean SD 0.415 vs 0.435 [0.417, 0.455] over fresh sets. Fewer windows cross the fixed thresholds, so its alarm rates sit low.
- Fresh windows *without* any query resampling already shift S1 TPR on R128 f = 1.0 to 0.074 [0.051, 0.096], and the S1 healthy alarm rate from 0.041 to 0.056 [0.040, 0.071]. Query resampling adds little: 0.62 duplicate queries per window, and similar means.
- Resampling scheme and weighting were verified consistent: realisations are averaged identically, and empty-class cases are excluded identically, in point and bootstrap.
- **Consequences:**
  - Alarm-rate CIs should be read as intervals for the window-draw-averaged rate. The reported points are conditional on one window set and, for S1/S2, about 0.01-0.03 lower.
  - The development healthy alarm rate of S1 averaged over window draws is about 0.056, not 0.041. The 5% target is still a calibration target, not validated.
  - No go/no-go verdict changes: the A3 vs S1 TPR gap is about 0.9; A4/LR verdicts rest on AUROC differences whose points lie inside their CIs.
