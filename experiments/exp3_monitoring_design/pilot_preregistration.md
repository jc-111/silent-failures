# Experiment 3 pilot: pre-registered design (dev only)

Written 2026-10-07, **before** any detector statistic was computed. Approved inputs: w = 40 (primary), w = 20 (sensitivity); p ∈ {0, .05, .10, .25, .50, 1.0}; continuous ΔnDCG@10; detectors S1 and S2; C1 benign control; provisional 5% FPR target.
Config: `configs/exp3_pilot.json`. Code: `sfrd/monitoring.py` (label-free), `scripts/run_exp3_pilot.py`.

## 1. Dependence: overlap, repeats and sibling groups

- **Unit of independence = sibling group** (dev queries sharing a relevant doc; 212 groups, 323 queries). Groups are used only to *structure sampling and uncertainty*. They are never detector inputs.
- **Group-separated cross-fitting:** dev groups are split into two folds (seeded greedy balance on query count). Direction A→B: reference statistics from fold A, windows from fold B; then B→A. No query or group appears in both the reference and the evaluated windows of one direction.
- **Windows:** w distinct queries per window (no repeats within a window), drawn from the evaluation fold. Windows overlap across draws, and siblings can co-occur inside a window (as in real traffic).
- **Uncertainty:** cluster bootstrap. Each replicate resamples groups with replacement *independently in both folds*, recomputes the reference statistics, redraws windows from the resampled evaluation pool, and recomputes every summary. The 1,000 windows per condition only stabilise point estimates; **they aren't counted as independent observations**.
- **Effective sample size reported explicitly:** groups per fold; number of disjoint windows; a disjoint-window healthy alarm count; and the variance inflation of healthy window means relative to the iid formula s²/w·fpc.

## 2. Detector formulas (per query q, from its own top-100 scores only)

- **S1** (top-1 score): x₁(q) = s₁(q).
- **S2** (relative margin): x₂(q) = (s₁ − s₁₀)/s₁.
  - Invariant to positive query rescaling.
  - Defined only when s₁ > 0, otherwise an error is raised.
  - Dev ranges: healthy s₁ ∈ [92.4, 121.4]; M1 [87.7, 106.2]; C1 [8.5, 10.5]. All are far from 0, so the ratio is stable.
  - In float32, C1 vs healthy S2 differ by < 1e-5 (unit-tested).
- **Window statistic:** T = mean of x over the window.
- **Anomaly score:** z = (T − μ_ref) / (σ_ref/√w), where μ_ref and σ_ref (ddof 1) are the per-query mean and SD on the reference fold's healthy queries. The anomaly score is |z|.
- **Alarm:** |z| > 1.96, which is a *nominal* two-sided 5% under an iid-normal approximation. This is provisional, not a calibrated guarantee.
- Not computed: shadow comparisons, per-query top-10 overlap, any label-derived quantity.

## 3. Exposure, seeds and pairing

- k = round(p·w): w = 40 → {0, 2, 4, 10, 20, 40}; w = 20 → {0, 1, 2, 5, 10, 20}.
- Each window's query order is a random permutation. The first k queries are "exposed", so exposure is **nested** across p.
- **Paired:** the same windows and the same exposed positions are used for M1 and C1 and for every p. Healthy = k = 0.
- Seeds:
  - fold split 0;
  - windows: point estimates use seed 1000·w + direction (0 for A→B, 1 for B→A);
  - bootstrap master seed 7, B = 300 replicates, 500 windows per condition per replicate.

## 4. Damage measurement (separate evaluation stage)

- Detector outputs (z per window/condition/p) are written to disk first.
- A separate stage then loads per-query nDCG@10 (frozen healthy, M1) and computes ΔnDCG_W = mean over the window of (served − healthy).
- C1 damage is 0 by verified construction (all top-10 lists identical).
- **No binary damage label and no harm AUROC.**
- Reported:
  - mean ΔnDCG_W and the share of windows with ΔnDCG_W = 0, per p;
  - Spearman ρ(|z|, ΔnDCG_W) within each p > 0, and pooled over p > 0. The pooled value is confounded by p, which drives both quantities.

## 5. Outcomes reported

Per detector, w, condition and p:
- mean z;
- alarm rate (injected exposure, explicitly *not* harm detection);
- healthy alarm rate (FPR);
- C1 alarm rate (benign false alarm);
- damage association;
- bootstrap CIs;
- cost (feature and window-statistic compute time, state size).

## 6. Can calibration support a 5% FPR target? (counts only; no calibration data accessed)

| | Dev fold (pilot) | Calibration (484 q, 278 groups) |
|---|---|---|
| Disjoint w = 40 windows | about 4 per fold | 12 |
| Disjoint w = 20 windows | about 8 per fold | 24 |

- An *empirical* 95th-percentile threshold needs many independent healthy windows. Twelve windows can't place a 5% quantile at all.
- *Verifying* an achieved FPR of 0.05 to ±0.02 (95%) needs about 456 independent windows. With 12 disjoint windows and zero alarms, the 95% upper bound on the FPR is about 0.25 (rule of three).
- **Conclusion: available data can't calibrate or verify a 5% FPR empirically.** Thresholds can only be set parametrically (relying on the normal/iid approximation, whose validity is exactly what the variance-inflation diagnostic checks). Their realised FPR can be bounded only loosely.
