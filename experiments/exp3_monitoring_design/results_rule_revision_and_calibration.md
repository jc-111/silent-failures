# Exp 3: alarm-rule revision and healthy-only calibration feasibility

Date: 2026-10-07. Artifacts:
- `pilot2_rule_comparison/results.json`: both rules on identical dev windows. pilot1 is preserved and reproduced exactly.
- `rule_assumption_check_dev.json`: 500 random group splits of dev, healthy only.
- `calibration_check/results.json`: frozen rule, healthy calibration only. No quality metrics, no fault conditions, test untouched.
- Predeclaration: `calibration_check_predeclaration.md`. Frozen-file hashes are asserted at run time.

## 1. Rule comparison on dev (w = 40)

z_adj = z × √(1/w) / √(1/w + 1/n_ref) = 0.896·z at n_ref ≈ 161. It's a constant rescaling, so **the detection ranking (ROC) is identical and only the operating point moves.**

| | Original | Adjusted |
|---|---|---|
| Healthy alarm, unconditional (500 dev splits), S1 / S2 | 0.114 / 0.121 | **0.079 / 0.084** |
| Share of splits with healthy alarm > 10%, S1 / S2 | 0.37 / 0.36 | 0.23 / 0.24 |
| M1 alarm at p = .10 / .25 / .50, S1 | 0.13 / 0.70 / 1.00 | 0.09 / 0.60 / 1.00 |
| M1 alarm at p = .25 / .50 / 1.0, S2 | 0.15 / 0.47 / 0.99 | 0.10 / 0.38 / 0.98 |
| C1 alarm at k ≥ 2, S1 / S2 | 1.00 / healthy rate | 1.00 / healthy rate |

At w = 20: healthy 0.083 → 0.067 (S1) and 0.085 → 0.068 (S2).

**Assumption check**
- Window means are close to normal (|skew| ≤ 0.16, excess kurtosis about 0). Within-window variance matches iid. Numerics are stable.
- **Violated:** reference-mean independence. Sibling groups inflate the variance of half-sample means (design effect 1.50 for S1 and 1.69 for S2 on dev; 1.48–1.71 on calibration). The formula is therefore still anti-conservative.

## 2. Healthy-only calibration check (frozen rule)

Calibration: 484 queries, 278 groups, halves of 242/242 queries (139/139 groups). Encoding took 1.6 s.

| w | Detector | Disjoint-window alarms (exact 95% CI), dir A→B; B→A | Overlapping alarm rate (descriptive) | Random-split mean alarm [p10, p90]; share > 10% | Empirical q95 of abs(z_adj) [group-bootstrap CI] (not adopted) |
|---|---|---|---|---|---|
| 40 | S1 | 0/6 [0, 0.46]; 0/6 [0, 0.46] | 0.010; 0.037 | 0.067 [0.012, 0.160]; 0.21 | 1.48 [1.33, 2.99]; 1.86 [1.60, 3.11] |
| 40 | S2 | 1/6 [0.004, 0.64]; 0/6 [0, 0.46] | 0.040; 0.084 | 0.077 [0.012, 0.165]; 0.21 | 1.89 [1.36, 3.69]; 2.18 [1.69, 3.42] |
| 20 | S1 | 0/12 [0, 0.26]; 0/12 [0, 0.26] | 0.016; 0.068 | 0.063 [0.020, 0.114]; 0.14 | 1.49 [1.39, 2.55]; 2.10 [1.69, 3.08] |
| 20 | S2 | 0/12 [0, 0.26]; 0/12 [0, 0.26] | 0.039; 0.067 | 0.060 [0.020, 0.115]; 0.14 | 1.89 [1.42, 3.25]; 2.10 [1.75, 3.10] |

**Reference transfer (descriptive):** healthy mean S1 is 103.11 in calibration vs 103.56 in dev, about 0.57 window-SE at w = 40. A reference estimated on one query sample shifts alarm rates on another.

## 3. Conclusions

- The adjusted rule reduces false alarms by about 30% relative to the original, at a modest, purely mechanical loss of sensitivity at intermediate exposure. Discrimination is unchanged.
- **Statistical credibility of calibration: low.**
  - Only 6 (w = 40) or 12 (w = 20) independent healthy windows per direction, so the exact CIs on the alarm rate reach 0.26–0.64.
  - The empirical threshold can't be pinned: q95 CIs span about 1.3–3.7.
  - The unconditional healthy alarm rate is about 6–8%, not 5%, and in about 14–21% of reference draws it exceeds 10%.
- No 5% FPR control is claimed. The threshold half isn't presented as validation. The rule wasn't revised after seeing these outcomes.
