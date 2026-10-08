# Silent Failures: Detecting Retrieval Degradation in RAG Systems — Final Technical Report

**Status:** final synthesis of a completed, pre-registered study (revised after independent review; see §13). No experiment was run for this report.
**Scope:** one dataset (BEIR SciFact), one retriever (TAS-B), two injected failure scenarios, two label-free retrieval-score-based detectors. Findings are limited to this setting.
**Traceability:** every internal number is checked against saved artifacts by `scripts/audit_report_claims.py` (139 claims, 0 mismatches; `experiments/final_evaluation/claims_audit.json`). The one external number (TAS-B SciFact nDCG@10 = 0.643) comes from [2]. Figures are generated from saved results by `scripts/make_report_figures.py`. Decisions and their timing are recorded in `RESEARCH_LOG.md`.

Labels used throughout: **Observed** = measured result; **Interpretation** = our reading of observed results; **Hypothesis** = untested explanation.

---

## 1. Research question and motivation

Can meaningful retrieval-quality degradation in a RAG retriever be detected **without continuous relevance labels** at monitoring time? And when does detection work, fail, and what does it cost?

Retrieval failures are often *silent*: dimensions match, scores look plausible, and nothing errors. Production systems rarely have fresh relevance judgments, so monitoring must rely on label-free signals. This study tests two such signals against controlled failures whose real quality impact is measured offline with ground-truth labels. An injected fault is never assumed to cause damage.

## 2. Dataset, provenance and retrieval baseline

**Dataset and provenance** (`experiments/exp0_dataset_validation/`):
- **Source:** SciFact [1] in the BEIR format [2] (download `public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip`, published md5 `5f7d1de6…`). Only extracted files were available, so per-file SHA-256 values are recorded instead. BEIR's test split is SciFact's public dev split.
- **Licences, as stated by upstream sources (they conflict):**
  - SciFact repository: claims CC BY 4.0; abstracts ODC-By 1.0 (from S2ORC).
  - BEIR paper: CC BY-NC 2.0.
  - This project is non-commercial and doesn't redistribute the raw data.
- **Size:** 5,183 abstracts and 1,109 claims. Train qrels: 809 queries / 919 judgments. Test qrels: 300 / 339. All judgments are binary; 92% of test queries have one relevant doc.
- **Validity issues:**
  - query `metadata` contains gold doc IDs; it's removed from all monitoring inputs;
  - **485 of 1,258 relevant pairs (38.6%) are "cited, no evidence" (NoInfo)**. BEIR relevance means *cited by the claim's source sentence*, broader than *contains evidence*. The standard BEIR relevance was kept;
  - **196 of 300 test queries share a relevant doc with a train query** (claim/negation siblings), plus two exact duplicates. The train copies of the duplicates were excluded.

**Data roles and test-data history:**
- Dev (323) and calibration (484) were drawn from the train pool, split by sibling group.
- **Test relevance judgments were read before the final run only for dataset integrity and overlap analysis**: counts, duplicates, sibling links, and defining the 104-query no-sibling subset and the Option B calibration subset.
- **No test retrieval outcome was computed or used for model, configuration, detector or threshold selection.**
- The final retrieval and detection evaluation on test was **executed once**.

**Retriever** (frozen; `configs/exp1_baseline.json`):
- TAS-B [3], `msmarco-distilbert-base-tas-b` at a pinned revision. Its documented fine-tuning data is MS MARCO only; that isn't proof of zero pretraining contamination.
- CLS pooling; title + abstract at a 512-token limit (8.8% of docs truncated; 17.5% of dev/calibration relevant docs).
- Exact unnormalised dot product, top-100, deterministic ties.
- Metrics follow trec_eval definitions, cross-checked with pytrec_eval [4].
- Two independent runs were bitwise identical.

| Healthy baseline | nDCG@10 | Recall@10 |
|---|---|---|
| Dev (323) | 0.683 | 0.786 |
| **Test (300)** | **0.643** | **0.762** |

**Observed:** the test nDCG@10 matches the TAS-B SciFact value reported in [2] (0.643). This external check was made only after the single test run.

## 3. Failure scenarios and controls

| ID | Mechanism (realistic analogue) | What changes | Severity |
|---|---|---|---|
| **M1** | Query-side pooling mismatch: queries encoded with masked mean pooling instead of CLS (integration bug) | Query embeddings only | Prevalence p ∈ {5, 10, 25, 50, 100}% of window queries |
| **R128** | Partial re-index with a 128-token limit (re-index config regression) | Embeddings of a random fraction f of docs | f ∈ {0.10, 0.25, 0.50} × 5 nested random doc subsets, plus f = 1.0 (97.9% of docs actually change) |
| C0 | Healthy re-encode | Nothing (bitwise) | — |
| **C1** | Benign control: L2-normalise each query vector (positive rescale) | Score scale only; top-10 identical by construction (verified) | Same p grid as M1 |
| R128-ctrl | Re-index with unchanged settings | Low-order float bits (≤ 1.9e-6); rankings identical | — |

Doc-subset selection used seeded permutations only, never labels.

## 4. Label-free retrieval-score-based detectors

Per query, from its own top-10 retrieval scores:
- **S1** = top-1 score s₁.
- **S2** = relative margin (s₁ − s₁₀)/s₁. Invariant to positive query rescaling.

Window statistic: T = mean over w queries (w = 40 primary, 20 sensitivity).
Anomaly score: **z_adj = (T − μ_ref)/(σ_ref·√(1/w + 1/n_ref))**, where μ_ref and σ_ref come from healthy calibration queries (n_ref = 484). Alarm iff |z_adj| > 1.96, as an **exploratory, frozen threshold, not a calibrated 5% rule**.
Cost: about 6 floats of state, about 9 µs per 40-query window, no extra model calls.

## 5. Evaluation methodology

- **Quality damage (offline only):** paired per-query ΔnDCG@10 and ΔRecall@10 vs the frozen healthy run; harmed/unchanged/improved counts; subgroups always reported with n. **No binary damage threshold was defined**, so harm-detection AUROC, precision and recall are **not** reported.
- **Detector response:**
  - primary: paired mean z shift on identical windows;
  - **injected-exposure AUROC**: healthy vs exposed windows. The primary version uses |z_adj|; a secondary signed version (−z_adj, Amendment 1, approved before test access) exists because |z| folds a downward shift when the evaluated set is offset from the reference;
  - alarm rates at the frozen threshold;
  - within-severity Spearman ρ between |z_adj| and window damage.
- **Uncertainty** (implementation verified for this report):
  - Overlapping windows (1,000 per condition) are never treated as independent.
  - Quality CIs: cluster bootstrap over **sibling groups** (test: 247 groups, B = 2,000).
  - Detector CIs (mean shift, alarm rate, AUROC): sibling-group bootstrap (B = 500) that redraws windows from each resampled pool. This is a standard two-stage resampling scheme, but its CIs are **approximate**:
    - Resampling groups with replacement duplicates some queries in the pool, so a bootstrap window can contain the same query twice. A rough analytic estimate is 2.6 duplicate pairs per 40-query window (0.6 at w = 20); real windows have none.
    - This inflates the spread of bootstrap window means (roughly +6% SD at w = 40), which probably widens AUROC CIs somewhat rather than narrowing them.
    - Each replicate uses 500 windows, which adds Monte Carlo noise.
    - All 216 reported AUROC point estimates lie inside their CIs.
  - **Detector CIs are conditional on the realised calibration reference.** Reference uncertainty is quantified separately, for the healthy alarm rate only (calibration-group bootstrap, B = 1,000).
  - The signed AUROC depends only on the ordering of window means, so it's unaffected by the reference. CIs for absolute-z AUROC and alarm rates exclude reference uncertainty and are therefore too narrow by that amount.
  - R128 quality is reported conditional on a fixed index and across 5 subset realisations.
  - Exact binomial CIs on the few disjoint windows (7 at w = 40 on test).
- **Label separation:** detector outputs were computed and hashed before any label was loaded (enforced by code structure and tests).
- **Process:** dev pilots → pre-registration → frozen protocol plus one amendment → dev dry run → **single** test execution.

## 6. Results: retrieval quality damage

![Quality damage](figures/fig1_quality_damage.svg)

*Figure 1. ΔnDCG@10 vs the frozen healthy baseline with 95% sibling-group bootstrap CIs; dev (hollow) and test (filled). R128 at f < 1 is the mean over 5 doc subsets with the across-realisation CI. Controls are exactly 0.*

| ΔnDCG@10 (95% CI) | Dev (323) | **Test (300)** |
|---|---|---|
| M1, 100% exposure | −0.077 (−0.108, −0.051) | **−0.069 (−0.094, −0.044)** |
| M1 harmed / unchanged / improved | 84 / 224 / 15 | 71 / 211 / 18 |
| R128, f = 1.0 | −0.071 (−0.106, −0.038) | **−0.067 (−0.098, −0.039)** |
| R128 harmed / unchanged / improved | 74 / 213 / 36 | 66 / 210 / 24 |
| R128, f = 0.50 (across realisations) | −0.031 (−0.050, −0.013) | −0.036 |
| R128, f = 0.25 | −0.023 | −0.019 |
| R128, f = 0.10 | −0.009 (−0.018, −0.002) | **−0.007 (−0.016, +0.001)** |
| C1, C0, R128-ctrl | 0 exactly | 0 exactly |

**Observed:**
- Both scenarios reduced retrieval quality on held-out queries, by similar amounts at full severity. Dev magnitudes replicate within CIs.
- R128 damage rises with f on average.
- At f = 0.10 the test estimate is small and its CI includes zero. **This means the damage wasn't distinguishable from zero at this sample size, not that it was absent.** Effects up to about −0.016 are compatible with the data.
- Both faults also *improve* some queries (up to 36), so net means hide two-way churn.

**Subgroups (test, M1):** evidence −0.069 (n = 175); NoInfo −0.071 (n = 112); no-sibling −0.080 (n = 104). On dev, evidence queries were harmed more than NoInfo (−0.088 vs −0.063); this ordering didn't replicate.

## 7. Results: detectors

![Alarm rate vs exposure](figures/fig2_alarm_vs_exposure.svg)

*Figure 2. Test alarm rate at the frozen threshold vs the share of window queries exposed: M1 (injected pooling mismatch; damage varies by window and can be zero) and C1 (benign, zero damage). The dotted line is the healthy rate under the same reference.*

![Alarm summary](figures/fig3_alarm_summary.svg)

*Figure 3. Test alarm rates at w = 40 for healthy, C1 at 5%, M1 at 25% and full re-index. Mean window damage: 0, 0, −0.016 and −0.067 nDCG@10.*

| Test, w = 40 | S1 | S2 |
|---|---|---|
| Healthy alarm (realised reference) | 0.042 | 0.035 |
| M1 25%: mean z shift | −2.62 | −0.86 |
| M1 25%: alarm rate | 0.70 | 0.06 |
| M1 25%: exposure AUROC, abs \| signed [signed 95% CI] | 0.94 \| 0.98 [0.97, 0.99] | 0.56 \| 0.75 [0.73, 0.79] |
| M1 50%: alarm rate | 1.00 | 0.30 |
| **C1 5% (zero damage): alarm rate** | **1.00** | 0.035 (= healthy) |
| R128 f = 1.0: mean z shift | −0.76 | +0.15 |
| R128 f = 1.0: alarm rate | 0.073 | 0.076 |
| R128 f = 1.0: exposure AUROC, abs \| signed [signed 95% CI] | 0.56 \| 0.72 [0.64, 0.78] | 0.53 \| 0.46 |
| Max within-severity \|ρ(\|z\|, damage)\|, M1 p ≤ 50% | 0.07 | 0.13 |

### 7.1 Sensitivity versus specificity

**Observed:**
- At the frozen threshold, S1 alarms on 70% of windows at 25% M1 exposure (signed exposure AUROC 0.98). **It also alarms on 100% of C1 windows at 5% exposure, where quality is unchanged** (benign-change AUROC 1.0).
- C1 shifts S1 further than M1 does: mean z shift −5.7 at 5% C1 vs −2.6 at 25% M1.
- S2 doesn't respond to C1 but alarms on only 30% of windows at 50% M1 exposure.

**Interpretation:**
- **Thresholds govern part of this trade-off.** A higher S1 threshold would lower alarm rates on both conditions, and S2's sensitivity would rise at a lower threshold (with more healthy alarms). Only the frozen threshold was evaluated.
- **Part of the trade-off comes from feature design.** S1 responds to any change in score scale, and C1 moves its mean further than M1 does. So raising the S1 threshold would likely suppress M1 alarms before C1 alarms. That is an inference from mean shifts, not evaluated.
- S2's scale invariance removes the C1 response by construction, at the cost of a smaller response to M1.
- In this setting, an S1 alarm reflects score-distribution change. On its own it isn't evidence of quality damage.

### 7.2 Exposure versus quality damage (evaluated settings only)

**Observed:**
- Across severity levels, anomaly scores and window damage rise together (pooled S1 ρ = −0.72 on test, driven by severity).
- **At fixed exposure, anomaly scores were only weakly associated with window damage:** max |ρ| 0.13 on test and 0.18 on dev, for M1 at p ≤ 50%.
- At 5% exposure, mean window damage is −0.003 nDCG@10.

**Interpretation:**
- *Empirically, for these two detectors, these two scenarios and these window sizes,* the scores reflect the share of affected traffic far more than how much quality the affected windows lost.
- This doesn't show that score-based detectors can't track damage in general.
- **Hypothesis:** damage depends on which queries are affected, and a window-mean score feature doesn't capture that.

### 7.3 Document-side degradation (R128)

**Observed:**
- Full 128-token re-index (−0.067 nDCG@10, comparable to M1) produced a **weak alarm response at the frozen threshold**: S1 0.073 and S2 0.076, vs healthy 0.042 and 0.035.
- S1 nonetheless shows **some signed discrimination** (mean shift −0.76 window-SE; signed exposure AUROC 0.72 [0.64, 0.78]).
- S2 shows none (shift +0.15; signed AUROC 0.46).
- For partial re-index (f ≤ 0.5), alarm rates stayed near healthy levels.

**Interpretation:**
- At the evaluated threshold, these retrieval-score-based detectors would rarely alarm on this document-side fault.
- S1's directional shift suggests a weak, real signal that this alarm rule doesn't exploit.

**Hypothesis:** truncation shifts many doc vectors in similar directions, so top-1 scores change little relative to between-query variation.

## 8. False alarms and reference dependence

![FPR reference dependence](figures/fig4_fpr_reference_dependence.svg)

*Figure 4. Healthy alarm rate across 1,000 calibration-group bootstrap draws of the reference (test windows fixed): p10–p90 range, median (dot) and mean (open diamond). The nominal 0.05 was not validated.*

| Healthy alarm rate, w = 40 | S1 | S2 |
|---|---|---|
| Test, realised reference | 0.042 | 0.035 |
| Test, over reference draws: mean (p10–p90) | 0.059 (0.030–0.105) | 0.054 (0.027–0.107) |
| Test, Option B reference (317): mean | 0.085 | 0.068 |
| Dev, over reference draws: mean (p10–p90) | 0.100 (0.046–0.185) | 0.093 (0.030–0.187) |
| Test disjoint windows | 0/7 [0, 0.41] | 1/7 [0.004, 0.58] |

**Observed:**
- The healthy alarm rate varied strongly with the reference sample drawn, and with the offset between reference and monitored queries. It was lower on test than on dev.
- The alarm rule's iid assumption is violated by sibling clustering (design effect of the reference mean 1.50 for S1 and 1.69 for S2 on dev).
- Calibration offers only 6 independent 40-query windows per half.

**Finding:** **reliable 5% false-positive control was not demonstrated under the evaluated calibration procedure.** The nominal 0.05 wasn't verified, and the available calibration data was too small to verify it. Whether other procedures (larger references, cluster-robust variance) would achieve control wasn't tested.

## 9. Operational cost and practical implications

| Component | Measured (M1 Pro CPU) |
|---|---|
| Healthy query encoding | 26 ms median per query |
| Exact search | 1.8 ms median per query |
| **Detector computation** | **about 9 µs per 40-query window; 0 extra model calls** |
| Scenario construction (offline, research only) | corpus at 128 tokens 47.6 s; full corpus at 512 tokens 181.5 s |

**Interpretation:**
- Detector *computation* is negligible.
- Total operational cost is likely dominated by components this study **didn't measure**:
  - investigating alarms (realised healthy rates of about 4% here, but up to about 10% at the 90th percentile of reference draws);
  - building and maintaining a representative healthy reference;
  - offline relevance labelling to confirm damage.
- **Practical reading (not a production claim):** in this setting, cheap score statistics flagged query-side encoding changes, didn't separate harmful from harmless changes (S1), responded weakly at the frozen threshold to an index-side fault, and would need corroborating evidence before action.

## 10. Negative findings, uncertainty and limitations

- **Negative findings (preserved):**
  - S1 alarms on a benign change;
  - S2 has low sensitivity at the frozen threshold;
  - alarm response to R128 is weak;
  - association with damage at fixed exposure is weak;
  - FPR control wasn't demonstrated;
  - R128 at f = 0.10 isn't distinguishable from zero on test.
- **Uncertainty:**
  - Sibling-group bootstrap; effective sample size is small (247 test groups; 7 disjoint w = 40 windows).
  - Detector CIs are conditional on the realised reference (§5).
  - R128 realisation variance comes from 5 subsets (test between-subset SD 0.008–0.012).
- **Dataset limits:**
  - Relevance is "cited", and 38.6% of relevant pairs carry no evidence.
  - Per-query metrics are near-binary.
  - 65% of test queries have train siblings; the 104-query no-sibling subset agrees in direction.
  - Relevant docs are longer than average, so R128 damage partly reflects SciFact's length profile.
- **Not evaluated:**
  - **detection delay / time-to-detect** (no sequential monitoring);
  - **harmful-degradation AUROC** (no approved binary damage definition);
  - alternative thresholds;
  - real traffic drift; other models or datasets; production deployment.
- **Simulation:** window exposure recombines pre-computed per-query outcomes (exact for this deterministic pipeline), and there's no temporal structure.
- Choices informed by dev or calibration outcomes are disclosed in `PROTOCOL_FROZEN.md` §0 and `AMENDMENT_1.md`. No test retrieval outcome informed any choice (§2).

## 11. Conclusions (for SciFact + TAS-B + the two evaluated scenarios)

1. **Both injected failures reduced retrieval quality on held-out queries** (ΔnDCG@10 −0.069 for query pooling mismatch, −0.067 for full 128-token re-index). Damage from 10% re-indexing wasn't distinguishable from zero at this sample size.
2. **Empirically, at fixed exposure, the two retrieval-score-based detectors were only weakly associated with actual window damage.** Their responses mainly reflected the share of affected traffic.
3. **The sensitivity–specificity behaviour reflects both threshold and feature design.** At the frozen threshold, S1 detected query-side mismatch but also alarmed on a harmless rescale; S2 avoided that by design but was weak.
4. **Document-side degradation produced a weak alarm response at the frozen threshold**, despite damage comparable to the query-side fault. S1 showed some signed discrimination.
5. **Reliable 5% false-positive control was not demonstrated** under the evaluated calibration procedure. Healthy alarm rates depended strongly on the reference sample.

## 12. Future research directions (hypotheses; none tested here)

- Index-side, label-free checks (e.g. embedding-norm or length statistics at ingestion) for document-side faults.
- Threshold sweeps and directional alarm rules, evaluated on fresh data.
- Sequential monitoring to measure detection delay.
- A pre-registered binary damage definition, enabling harm-detection evaluation on fresh data.
- Cluster-robust reference uncertainty and larger healthy references.
- Replication on other datasets, retrievers and naturally occurring drift.

## 13. Revision note

Revised after independent review, with no change to any result, setting or record. The changes:
- conclusions scoped to the evaluated settings;
- detector-CI approximation (within-window duplication, Monte Carlo noise) stated;
- figure labels describe M1 as *injected* rather than harmful in every window;
- figure text made ASCII-only;
- captions added;
- the threshold-vs-feature-design trade-off clarified;
- R128 described as a weak alarm response at the frozen threshold, with S1 showing some signed discrimination;
- "retrieval-score-based detectors" wording;
- test-data history made explicit;
- CIs crossing zero no longer read as absence of damage;
- the FPR claim narrowed to "not demonstrated";
- provenance and references added;
- detector-CI conditioning on the reference stated.

## References

1. Wadden, D. et al. *Fact or Fiction: Verifying Scientific Claims.* EMNLP 2020. Data: github.com/allenai/scifact.
2. Thakur, N. et al. *BEIR: A Heterogeneous Benchmark for Zero-shot Evaluation of Information Retrieval Models.* NeurIPS 2021 Datasets and Benchmarks (arXiv:2104.08663).
3. Hofstätter, S. et al. *Efficiently Teaching an Effective Dense Retriever with Balanced Topic Aware Sampling* (TAS-B). SIGIR 2021. Model: `sentence-transformers/msmarco-distilbert-base-tas-b`.
4. Van Gysel, C. and de Rijke, M. *Pytrec_eval: An Extremely Fast Python Interface to trec_eval.* SIGIR 2018.

## Artifact index

| Topic | Artifact |
|---|---|
| Dataset validation | `experiments/exp0_dataset_validation/` |
| Healthy baseline | `experiments/exp1_healthy_baseline/` |
| Pooling mismatch pilot | `experiments/exp2_embedding_mismatch/` |
| Detection pilot, alarm rule, calibration | `experiments/exp3_monitoring_design/` |
| Re-index pilot and audit | `experiments/exp4_second_scenario/` |
| Frozen protocol, amendment, dry run, final results | `experiments/final_evaluation/` |
| Decisions and timing | `RESEARCH_LOG.md` |
