# Healthy-only calibration feasibility check: predeclaration

Written 2026-10-07, **before any calibration query was encoded**. Config: `configs/exp3_calibration_check.json`.

**Frozen alarm rule (approved formula, not revised after this point):** alarm iff |z_adj| > 1.96, where z_adj = (T − μ_ref) / (σ_ref · √(1/w + 1/n_ref)). Applies to S1 and S2, w ∈ {40, 20}.
**Known limitation, carried in from the dev check (`rule_assumption_check_dev.json`):** sibling clustering inflates reference-mean variance (design effect 1.5–1.7). The rule is therefore expected to be anti-conservative: about 8% unconditional healthy FPR in dev split simulations at w = 40, versus nominal 5%.

**Procedure (healthy only; no fault conditions; no quality metrics; test untouched):**
1. Encode the 484 calibration queries with the approved TAS-B config and run exact search against the frozen corpus. Compute S1/S2 features.
2. Split calibration sibling groups into halves A and B (seed 0).
3. For each direction (reference A → threshold B, then B → A): estimate μ, σ, n_ref on the reference half. On the threshold half, report:
   - (a) alarms on disjoint windows, with an exact binomial (Clopper–Pearson) interval;
   - (b) alarm rate on 1,000 overlapping windows (descriptive, not independent);
   - (c) the empirical 95th percentile of |z_adj|, with a group-bootstrap CI, **reported to show feasibility, not adopted as a threshold**.
4. Over 200 random group splits of calibration: mean and spread of the healthy alarm rate, plus the design effect.
5. Descriptive comparison of healthy feature mean/SD between calibration and dev.

**Interpretation rules:**
- The threshold half informs feasibility only. It is not presented as independent validation of a 5% FPR.
- No claim of reliable 5% control.
- The rule isn't revised in response to these outcomes. Any revision would be proposed separately for approval and evaluated on fresh data.
