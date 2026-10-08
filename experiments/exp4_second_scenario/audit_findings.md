# Methodological audit of Exp 3 / Exp 4 (dev only)

Date: 2026-10-07. Evidence: `audit.json` (`scripts/audit_exp3_exp4.py`). No new scenarios, detectors, tuning, calibration or test access.

## 1. Healthy FPR: 0.079 (Exp 3) vs 0.015 (Exp 4)

**This isn't a procedural discrepancy. The two numbers are different estimands.**
- 0.015 (S1, w = 40) is the healthy alarm rate **conditional on one fixed reference split** (seed-0 group folds). Exp 4 used exactly the same windows and the same reference as the Exp 3 pilot (verified identical), and Exp 3 pilot2 reports the same 0.015 under the adjusted rule.
- 0.079 is the **unconditional** mean over 500 random group-separated reference/evaluation splits of dev.
- The conditional FPR is highly skewed across reference draws: S1 p10 / median / p90 = 0.008 / 0.037 / 0.21 (S2: 0.008 / 0.034 / 0.21). The seed-0 split sits at the 23rd percentile for S1 and the 47th for S2.
- Sampling, threshold (|z_adj| > 1.96) and evaluation code are otherwise identical.

**Interpretation change:**
- *All* absolute alarm rates reported in the Exp 3 pilot and Exp 4 are conditional on one favourable-to-typical reference draw.
- Exp 4's S1 alarm rate at f = 1.0 (0.070) is **below the unconditional healthy rate (0.079)**, so it isn't evidence of detection.
- The paired mean-z shift (−0.66 at f = 1.0, identical windows) is the reference-robust quantity, and it lies well inside healthy noise.
- The negative transfer finding is **strengthened**.
- Exp 3 M1 conclusions based on mean-z shifts and alarm-rate *differences* at high exposure stand. Low-exposure alarm-rate gains are within reference-draw variability.

## 2. Exp 4 confidence intervals

- **Repeated queries:** the same 323 dev queries appear in every index state (paired). The hierarchical bootstrap resamples sibling groups once per replicate and applies the same pool to every chosen seed, so pairing and group dependence are respected.
- **Reported CIs** combine query sampling and index realisation (resampling 5 seeds with replacement). With only 5 seeds the between-realisation component is coarse and slightly underestimated.
- **Conditional on a fixed index** (group bootstrap within one seed):

| f | Between-seed SD of ΔnDCG | Mean conditional CI width | Seeds whose conditional CI excludes 0 |
|---|---|---|---|
| 0.10 | 0.0041 | 0.023 | **1/5** |
| 0.25 | 0.0029 | 0.039 | 5/5 |
| 0.50 | 0.0061 | 0.048 | 5/5 |

- Query sampling dominates uncertainty. Index-realisation variability is small.
- **Correction:** at f = 0.10, the damage is negative *on average across index realisations*, but for a typical single re-indexed index it isn't distinguishable from 0 at this sample size.

## 3. Changed fraction and label independence

- The actual changed fraction is 0.976–0.986 × the selected fraction at every level (f = 0.10: 9.76–9.86%; 0.25: 24.4–24.5%; 0.50: 48.8–49.1%; 1.0: 97.88%). The remainder are docs ≤ 128 tokens, whose embeddings are bitwise unchanged.
- Selection = `default_rng(seed).permutation(n_docs)[:round(f·n)]`. The preparation script never loads qrels, so selection uses no labels.
- Descriptive check: the share of dev-relevant docs selected varies around f as expected under random selection (f = 0.10: 0.081–0.113; f = 0.50: 0.421–0.506).

## 4. Findings that remain reliable

- M1 query-side mismatch causes measurable damage (Δ −0.077, CI excludes 0).
- C1 preserves top-10 quality while shifting scores.
- S1 is scale-sensitive (alarms on C1); S2 is scale-invariant.
- Both detectors respond to M1 exposure (mean-z shifts) but don't rank windows by damage at fixed exposure.
- Partial re-index at 128 tokens causes damage at f ≥ 0.25 for any realisation, and on average at f = 0.10.
- **Neither detector responds to the re-index fault** (strengthened by audit point 1).
- Healthy FPR isn't controlled: it depends strongly on the reference draw (unconditional about 0.08, median about 0.04, p90 about 0.21).
- **Needs qualification:** all absolute alarm rates (conditional on one reference split), and f = 0.10 "damage" for an individual index.
