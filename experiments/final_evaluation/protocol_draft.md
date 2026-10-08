# Final evaluation protocol (DRAFT, PENDING APPROVAL)

Date: 2026-10-07. Nothing executed. Test (300 queries) is untouched until this protocol is approved and frozen (hashes recorded in RESEARCH_LOG before the first test encoding).

## 1. Frozen components (no changes allowed)

- **Retrieval:**
  - TAS-B at revision `b12d9352…`, CLS pooling, 512 tokens, title + abstract;
  - exact unnormalised dot product, top-100, doc-ID-descending tie-break;
  - frozen corpus embeddings (run1).
- **Scenarios:**
  - **M1** query-side mean pooling, with prevalence p ∈ {0, .05, .10, .25, .50, 1.0} in windows;
  - **R128** partial re-index at 128 tokens, f ∈ {0, .10, .25, .50, 1.0}, using the *same frozen 5 nested doc subsets*.
- **Controls:**
  - C0 healthy repeat;
  - C1 query L2 normalisation (benign score shift, at the M1 prevalence grid);
  - R128 unchanged-settings re-index control (frozen file).
- **Detectors:**
  - S1 (mean top-1 score) and S2 (mean (s1 − s10)/s1);
  - alarm iff |z_adj| > 1.96, z_adj = (T − μ_ref)/(σ_ref·√(1/w + 1/n_ref)), as an exploratory baseline;
  - no tuning.
- **Windows:**
  - w = 40 primary and 20 sensitivity;
  - 1,000 overlapping windows per condition (seed rule 1000·w + 2), with nested exposed positions;
  - M1/C1/R128 paired on identical windows.

## 2. Data roles

| Data | Use |
|---|---|
| Calibration healthy (484 queries) | Reference μ_ref, σ_ref. **Proposed: all 484 queries (n_ref = 484)**, because the threshold is parametric and nothing is fitted on a threshold half |
| Test (300 queries, all) | One evaluation of every frozen condition. Healthy, M1 and C1 query encodings; R128 states from the frozen subsets |
| Test sibling groups (from test qrels) | Uncertainty structure only |
| 104 no-sibling test subset (D3) | Secondary sensitivity |
| Test nDCG > 0 subset (R3) | Defined from the frozen healthy *test* baseline before any degraded test evaluation; evaluation-only |

## 3. Continuous quality damage

- Per condition: paired ΔnDCG@10 and ΔRecall@10 vs healthy test, with harmed/unchanged/improved counts.
- Group-bootstrap 95% CIs (sibling groups, B = 2,000).
- R128 is reported both **conditional on each fixed index** (per subset) and **across index realisations** (hierarchical over groups × 5 subsets; noted as coarse).
- Subgroups: evidence / NoInfo / mixed, nDCG > 0 subset and the no-sibling subset, always with sizes.
- No binary damage label.

## 4. False alarms

- **Healthy alarm rate on test windows**, two ways:
  - (a) conditional on the realised calibration reference;
  - (b) unconditional, by re-drawing the reference via a group bootstrap of calibration groups (B = 1,000) while holding the test windows fixed, plus a group bootstrap over test groups.
- Report the median, mean and p10/p90, not just the mean.
- Disjoint-window counts (7 at w = 40, 15 at w = 20) with exact binomial CIs.
- **Benign false alarms:** C1 alarm rate by prevalence, and the R128 unchanged-control alarm rate, on the same windows.

## 5. Comparing detectors without a binary damage threshold

1. **Response to exposure:** paired mean z_adj shift vs healthy on identical windows, per scenario and severity, with group-bootstrap CIs. This is the primary detector-response measure and is reference-robust.
2. **Alarm rates** per condition vs the healthy rate under the same reference (reported with the reference-variability bands from §4).
3. **Damage tracking:** Spearman ρ(|z_adj|, window ΔnDCG) *within* each severity level (primary), and pooled (reported as confounded by severity).
4. **Benign specificity:** the C1 and unchanged-control alarm rates.
5. *Optional (decision):* threshold-free **injected-exposure** discrimination (healthy vs exposed windows), labelled explicitly as exposure, not harm.

## 6. Limitations stated up front

- Effective sample size: 300 test queries; about 7 disjoint w = 40 windows; sibling links with train (196/300); one dataset; one model; two scenarios.
- The alarm rule's iid reference assumption is violated (design effect about 1.5–1.7). The FPR is expected to exceed 5% and to vary strongly with the reference draw.
- Simulated exposure: outcomes are pre-computed per query and recombined. No temporal stream.

## 7. Conclusions that cannot be supported

- Reliable or controlled 5% FPR (or any specific FPR guarantee).
- Detection delay or time-to-detect (no sequential monitoring was implemented).
- Harm-detection AUROC, precision or recall (no approved binary damage definition).
- That alarms indicate quality damage, as opposed to exposure or distribution change.
- Generalisation beyond SciFact, TAS-B, these two scenarios, or to production systems.
- Per-query detection performance.
- That R128 at f = 0.10 damages any specific index.
