# Research Log

## 2026-10-07: Experiment 0, SciFact dataset validation

**Status:** Provisionally accepted by the user. Read-only, no research decisions taken.
**Evidence:** `experiments/exp0_dataset_validation/` (README + validation_report.json), `scripts/validate_scifact.py`.

**Findings**
- The local BEIR-format SciFact passes all structural integrity checks: 5,183 docs, 1,109 queries, train 809 queries / 919 judgments, test 300 / 339. No duplicate IDs, no missing values, no broken references, and no query-ID overlap between splits.
- Validity risks: (1) query `metadata` contains gold doc IDs and labels; (2) two claims appear with identical text and qrels in both train and test (870/871, 1291/1292); (3) about 39% of qrel pairs are cited-but-no-evidence docs; (4) about 92% of test queries have exactly one relevant doc; (5) there is no dev split.

## 2026-10-07: Experiment 0 follow-up, data and evaluation design review

**Status:** Evidence complete. **All recommendations below are PENDING APPROVAL. Nothing has been adopted.**
**Evidence:** `experiments/exp0_dataset_validation/design_review.md`, `label_overlap_audit.json`, `scripts/audit_scifact_labels_overlap.py`. Raw data unchanged (SHA-256 checked again).

**Confirmed findings**
- 485 / 1,258 qrels positives (38.6%) have no SciFact evidence annotation. 416 claims have no evidence on any relevant doc. Upstream docs define these as cited abstracts with no rationale (NoInfo). BEIR's relevance is therefore "cited", which is broader than SciFact's "contains evidence". That these are exactly SciFact's `cited_doc_ids` is a strong inference; it hasn't been byte-verified against the original release.
- Exact cross-split duplicates: test 870 / train 871 and test 1292 / train 1291. Both are NoInfo claims with identical qrels.
- **New:** 196 / 300 test queries share a relevant doc with at least one train query, mostly claim/negation siblings written from the same citation sentence. 272 train queries are linked to test this way. The main risk is optimistic detector calibration if train is used as the healthy reference.
- Provenance: counts match BEIR SciFact; BEIR test = SciFact dev (BEIR paper, Appendix D.9). The zip md5 can't be checked because only extracted files are present.
- Licence statements conflict: SciFact LICENSE.md says CC BY 4.0 (claims) + ODC-By 1.0 (abstracts); the BEIR paper says CC BY-NC 2.0; the HF card says CC BY-SA 4.0.

**Recommendations (PENDING APPROVAL)**
1. BEIR test (300) is used for final evaluation only, untouched. Also report the 104-query no-sibling subset as a sensitivity analysis.
2. Grouped (by shared relevant doc), seeded, NoInfo-stratified split of an eligible train pool into dev and calibration. Preferred pool: Option B, the 537 train queries not linked to test. Alternative: Option A, 807 queries (excluding only 871 and 1291).
3. Keep the relevance definition unchanged. Use the evidence/NoInfo tag only for descriptive breakdowns.
4. Licence handling: treat SciFact LICENSE.md as authoritative, attribute SciFact and BEIR, stay non-commercial, and don't commit raw data.
5. Baseline evaluation protocol: exact search; nDCG@10 / Recall@10 per BEIR/trec_eval definitions; per-query storage and bootstrap CIs; metric validation through unit tests, oracle/empty/random runs and a pytrec_eval cross-check; configuration chosen on dev only; a single frozen run on test.

**Open questions:** md5 check of the original zip (if the user still has it); permission to download the original SciFact release to verify the NoInfo inference; embedding-model training-data contamination (part of the model-selection decision).

## 2026-10-07: APPROVED Experiment 0 decisions

**Status:** Approved by the user. These replace the "pending approval" items above where they overlap. Raw data stays untouched; every split is a derived list of query IDs.

| # | Decision | Rationale |
|---|---|---|
| D1 | **Primary dev/calibration pool = Option A**: all 809 BEIR train queries except the two exact cross-split duplicates, train 871 and 1291. That leaves 807 eligible queries. | Keeps the standard BEIR train pool and the largest calibration sample. It removes the only verbatim test leaks (text and qrels identical to test 870 and 1292). The remaining claim/negation siblings (272 train queries share a relevant doc with test) are accepted as a documented limitation. |
| D2 | **Option B is a future robustness check**: repeat calibration-dependent analyses using only the 537 train queries that share no relevant doc with any test query. | Tests whether detector calibration is inflated by near-duplicate siblings without shrinking the primary pool. Uses test qrels structure only, never test results. |
| D3 | **Secondary sensitivity analysis on the 104 test queries without a train sibling.** All 300 test queries remain the primary result. | Shows whether conclusions depend on the sibling-linked majority (196 of 300) of test queries. It's reported alongside the primary result, never instead of it. |
| D4 | **Standard BEIR relevance judgments are the primary ground truth.** These are binary "cited" relevance and include the 485 NoInfo pairs. | Keeps results comparable with published BEIR numbers and avoids changing the relevance definition. The evidence/NoInfo tag is for descriptive breakdowns only. |
| D5 | **All 300 BEIR test queries are reserved for final evaluation.** They aren't used for model, configuration or threshold selection. | Prevents test leakage into any design choice. |

Still open from the Exp 0 review: md5 of the original zip, permission to download the original SciFact release, and licence handling (recommendation stands, not yet confirmed).

## 2026-10-07: Experiment 1 design proposal (PENDING APPROVAL)

**Evidence:** `experiments/exp1_healthy_baseline/design_proposal.md`. Nothing implemented or run.
**Proposed (PENDING APPROVAL):**
- Model: TAS-B (`msmarco-distilbert-base-tas-b`). It's chosen on documented training data (MS MARCO only, no S2ORC/SciFact), not on SciFact leaderboard scores.
- Documents: title + " " + text, truncated at 512 tokens.
- Search: exact NumPy dot-product search on unnormalised embeddings, top-100 stored.
- Split: grouped, NoInfo-stratified split of the 807-query Option A pool, about 1/3 dev and 2/3 calibration; Option B is nested inside it.
- Metrics: own nDCG@10 / Recall@10, validated by unit tests, synthetic runs and a pytrec_eval cross-check.
- Reproducibility: CPU fp32 canonical embeddings; pinned environment and model revision.
- No test run in Experiment 1.

**Noted risks:** selecting a model by SciFact leaderboard score would be indirect test selection; S2ORC exposure in most modern embedding models; relevant docs are longer than average (13.5% of relevant docs vs about 5% of all docs exceed about 350 words), so truncation may matter; Option A sibling overlap may make calibration optimistic (D2 covers this).

## 2026-10-07: APPROVED Experiment 1 design (healthy retrieval baseline)

**Status:** Design approved by the user. Preparation complete; **retrieval not yet run.**

| # | Approved decision |
|---|---|
| E1 | Dataset SciFact (BEIR format); relevance = standard BEIR qrels (D4) |
| E2 | Model `sentence-transformers/msmarco-distilbert-base-tas-b`, pinned at revision `b12d9352e776979147078a8975a4885042984fd1`. Chosen on documented training data (MS MARCO only), not on SciFact scores. **This doesn't prove the model is free of all pretraining contamination**: DistilBERT/BERT pretraining corpora and MS MARCO overlap were not audited. |
| E3 | Document = title + " " + abstract; initial max sequence length 512 tokens (including special tokens); no chunking |
| E4 | Exact dot-product retrieval on unnormalised embeddings; top-100 kept; ties broken by doc ID descending (trec_eval convention) |
| E5 | nDCG@10 primary, Recall@10 supporting |
| E6 | Option A dev/calibration pool (807 queries); all 300 test queries reserved for final evaluation |

**Confirmed preparation results** (`experiments/exp1_healthy_baseline/preparation_report.md`)
- Git initialised; raw data, model cache, venv, embeddings and run files excluded. Dependencies pinned (`requirements.txt`, `requirements.lock`).
- Metric implementation agrees exactly with pytrec_eval, including tied scores; 28/28 tests pass. Documented difference: queries missing from a run score 0 instead of being dropped.
- **Actual TAS-B truncation: 8.8% of corpus docs, but 17.5% of Option A relevant docs.** 19.0% of Option A queries have a truncated relevant doc; 17.6% have all relevant docs truncated. Median loss among truncated docs is 12% of tokens (p90 36%). Truncation is concentrated on relevant docs, so it may lower the baseline. Any change (for example chunking) would need approval.
- Design note: the first split generator skewed sibling groups into calibration. It was fixed by balancing multi-query-group membership, before any comparison.

**PENDING APPROVAL: dev/calibration split ratio.** Recommendation is `optA_dev40_seed0` (323 dev / 484 calibration). Alternatives: dev25, dev33, dev50 (see report). The choice used no retrieval results.

## 2026-10-07: APPROVED Experiment 1 split

**Decision (approved by user):** split `optA_dev40_seed0`, meaning 323 development and 484 calibration queries from the Option A pool. All 300 test queries stay untouched. Frozen copy: `data/splits/scifact_optA_dev40_seed0.json` (read-only), SHA-256 `86c69236df339603c347168f8b5766fa79c01b8bdd0df22d78b87cada6b5d106`, identical to the candidate file.
**Rationale:** the smallest dev share that keeps sibling-group structure (64% vs 68%) and multi-relevant share (.096 vs .095) matched between sides. Dev is large enough for later scenario-damage checks; calibration remains the larger side. Chosen without any retrieval results.

## 2026-10-07: Experiment 1 results, healthy TAS-B baseline (development only)

**Status:** Complete for dev. Test not evaluated; calibration not used. Approved configuration unchanged. Details: `experiments/exp1_healthy_baseline/results_dev.md`.

**Confirmed results (dev, n = 323)**
- nDCG@10 = **0.6825** (95% bootstrap CI 0.639–0.726). Recall@10 = 0.786 (0.743–0.828). Our metrics match pytrec_eval to within 2.2e-16 on an identical query set, with every dev query in the denominator.
- Per-query nDCG@10 is bimodal: 53% of queries score 1.0 and 19% score 0. 32 queries have no relevant doc in the top 100.
- **NoInfo queries account for most failures:** nDCG@10 0.384 vs 0.871 for evidence queries; 56 of the 62 zero-score queries are NoInfo.
- Truncation: no visible harm. Queries whose relevant docs are all truncated score 0.770 vs 0.663 for none truncated, and the pattern holds within evidence strata. Groups are small and confounded, so this is not evidence that truncation is harmless.
- Reproducibility: two fresh runs are bitwise identical (embeddings, rankings, metrics). Ties appear only at ranks ≥ 50 among non-relevant docs.
- Cost: corpus encoding about 180 s wall on CPU; single-query encoding median 31 ms; exact search median 1.9 ms per query; peak memory about 2.4 GB.

**Limitations:** dev results aren't comparable to published test numbers. Determinism was verified on one machine and thread count only. Contamination-free pretraining is not established (see E2).

**Pending approval:** how degradation damage is reported given the NoInfo/floor effect (see the latest report).

## 2026-10-07: APPROVED quality-reporting decisions for degradation experiments

**Status:** Approved by the user.

| # | Decision |
|---|---|
| R1 | **Primary:** standard BEIR nDCG@10 and Recall@10 over **all** evaluated queries. Full-query results are always reported and preserved. |
| R2 | **Subgroups:** always report evidence vs NoInfo (and mixed) with subgroup sizes. |
| R3 | **Secondary:** analysis restricted to queries with healthy-baseline nDCG@10 > 0, always reported next to the primary result with its size. |
| R4 | The secondary subset is defined from the **frozen** healthy baseline (run1), before any degradation experiment. |
| R5 | Relevance labels and any quality-based subgroup membership (evidence/NoInfo, nDCG > 0) are **never** inputs to monitoring-time detectors. |

**Frozen healthy reference (dev):** `experiments/exp1_healthy_baseline/run1`. Output hashes in its `manifest.json`: corpus embeddings `6985c8c0…14f0`, dev query embeddings `2dc240e4…11c5`, run file `33e1ac8c…cb9ef`. run2 is bitwise identical.
**Secondary subset (frozen):** `data/splits/eval_only/dev_baseline_ndcg10_gt0.json` (read-only, SHA-256 `3dec215ff2b7e74a887665e12d34ccb7543262b5c5512bc9c8740801fae54898`). It has 261 of 323 dev queries (evidence 189, NoInfo 65, mixed 7). It's stored under `eval_only/` and marked evaluation-only.

**Limitations of these choices**
- **The nDCG > 0 subset is conditioned on the baseline outcome.** Damage measured on it is biased upward compared with the full population: it removes queries that can't get worse, and regression to the mean is possible for queries just above 0. It describes "damage among queries the system currently serves", not population quality. That's why it's secondary only.
- The subset is defined on dev only. Equivalent subsets for calibration or test would have to be defined from their own frozen baselines, and would use labels, so they're evaluation-only too.
- Evidence/NoInfo is a property of the SciFact annotation, not of the query text a deployed system would see. Subgroup differences describe label quality as much as retrieval behaviour.
- Small subgroups (mixed n = 7; NoInfo in the subset n = 65) give wide CIs. Report them, but don't interpret them alone.

## 2026-10-07: Experiment 2 design proposal, embedding mismatch (PENDING APPROVAL)

**Evidence:** `experiments/exp2_embedding_mismatch/design_proposal.md`. Nothing implemented or run.
**Proposed (PENDING APPROVAL):**
- Primary scenario: query-side pooling mismatch (approved TAS-B checkpoint, masked mean pooling instead of CLS). Corpus index frozen; no new model or dependency.
- Severity: prevalence p ∈ {0, .05, .10, .25, .50, 1.0}. Exp 2 measures per-query outcomes at p = 0 (frozen run1) and p = 1 only.
- Controls: C0 healthy repeat; C1 benign query rescale (rankings unchanged by construction, scores rescaled); C2 fp16 near-null; C3 query-mix shift (defined now, used later).
- Comparison: paired per-query Δ vs run1 with paired bootstrap CI; harmed/unchanged/improved counts; R1–R3 reporting.
- Deferred: model version skew with a second 768-d model (needs approval).
**Key risk:** pooling changes query norms, so a score-scale shift may be detectable whether or not quality is harmed. C1 exists to expose that.

## 2026-10-07: APPROVED Experiment 2 pilot, query-side pooling mismatch

**Approved:** CLS → masked mean pooling on the frozen TAS-B checkpoint, query side only; corpus embeddings unchanged (frozen run1); exact unnormalised dot product; full-query dev evaluation primary; evidence/NoInfo and frozen nDCG > 0 subsets secondary; C0 healthy reproducibility control; C1 positive query normalisation as a score-shift control; paired comparison against the frozen Exp 1 baseline.
**Deferred:** fp16 control (C2), NoInfo-heavy workload control (C3), second embedding model, monitoring windows, detectors and thresholds. No binary meaningful-damage threshold is applied in this pilot.

## 2026-10-07: Experiment 2 pilot results, query-side pooling mismatch (development only)

**Status:** Complete on dev (n = 323). No calibration/test, windows, detectors or damage threshold. Details: `experiments/exp2_embedding_mismatch/results_pilot_dev.md`; artifacts in `pilot1/` (repeat `pilot2/` is bitwise identical).

**Confirmed findings**
- **M1 (CLS → masked mean pooling, queries only) produced measurable quality loss:** nDCG@10 0.6825 → 0.6054, paired Δ −0.077 (95% CI −0.100, −0.056). Recall@10 Δ −0.075 (−0.105, −0.048). Per query: 84 harmed / 224 unchanged / 15 improved; harm is concentrated (median harmed Δ −0.30; 23 queries drop to 0).
- Subgroups (Δ nDCG@10): evidence −0.088 (n = 195); NoInfo −0.063 (n = 121); mixed −0.006 (n = 7, uninformative); frozen nDCG > 0 subset −0.095 (n = 261; larger by construction).
- **C0:** bitwise-identical embeddings and run to the frozen baseline.
- **C1:** quality and all top-10 lists unchanged, but the score scale drops by about ×0.09.
- **The harmless control shifts raw scores far more than the harmful condition** (M1 top-1 score −8%). Score-scale statistics on their own can't separate harm from benign change in this setting.
- Top-10 overlap with the healthy run is only weakly related to per-query harm (mean overlap 0.64, yet 224 queries are unchanged in nDCG).
- Query embeddings under M1 stay close to healthy (cosine mean 0.947); norms drop 5%.

**Methodological notes**
- C1 isn't bitwise rank-identical at depth 100: 34 queries reorder near-tied docs (relative score gap ≤ 1.8e-6, ranks ≥ 21; top-100 sets identical) because of float32 rounding. Rank-preservation for C1 is therefore defined at metric depth (top-10) plus top-100 set equality.
- The pilot measures injected condition vs measured quality change separately. Whether −0.077 counts as "meaningful degradation" isn't decided (no threshold applied).

**Unresolved decisions (awaiting user):** whether M1 is accepted as a damaging scenario for detector experiments (damage criterion); how C1 rank-preservation is defined; what comes next (severity windows/monitoring unit vs further scenarios). No further experiment has been started.

## 2026-10-07: Experiment 2 pilot review and Experiment 3 monitoring design (PENDING APPROVAL)

**User review of the Exp 2 pilot (carried forward; not new approvals):**
- Pooling mismatch produced measurable aggregate quality damage on dev.
- No meaningful-damage threshold will be chosen retrospectively from the observed −0.077.
- C1 preserves top-10 rankings and quality despite large score-scale changes; it doesn't preserve exact order at every depth.
- Monitoring windows and exposure prevalence are designed before any further scenarios.

**Exp 3 proposal:** `experiments/exp3_monitoring_design/design_proposal.md`. Nothing implemented, no detector run, calibration and test untouched.

**Outstanding decisions (PENDING APPROVAL):**
1. Monitoring unit: window-level primary (per-query association as dev diagnostic only).
2. Window size: w = 40 primary, w = 20 sensitivity; resampled overlapping windows, 1,000 per condition; paired across conditions.
3. Prevalence grid p ∈ {0, .05, .10, .25, .50, 1.0} with exact counts.
4. Damage threshold τ for a binary measured-damage label: must be set before any detector result, or damage reported only continuously.
5. Uncertainty: cluster bootstrap over sibling groups (not over windows).
6. Calibration use: healthy-only encoding; split into reference and threshold halves by group; target FPR value.
7. Detectors: S1 mean top-1 score (baseline); optional S2 scale-invariant relative margin, declared before any results.
8. C3 NoInfo-heavy control: include now or keep deferred.

**Known validity risks:** pseudo-replication from overlapping windows and sibling claims; low-prevalence windows mostly carry negligible damage; scale-sensitive detectors are expected to alarm on C1.

## 2026-10-07: APPROVED Exp 3 pilot design and dev-only results

**Approved by user:** w = 40 primary, w = 20 sensitivity; p ∈ {0, .05, .10, .25, .50, 1.0}; continuous ΔnDCG@10 damage; detectors S1 (mean top-1 score) and S2 (mean (s1 − s10)/s1); C1 benign control; 5% FPR as a provisional target only.
**Pre-registration:** `experiments/exp3_monitoring_design/pilot_preregistration.md`, written before computation. Group-separated two-fold cross-fitting; cluster bootstrap over sibling groups; nested, paired exposure; fixed seeds. No deviations.

**Confirmed findings (dev, w = 40)** — details: `experiments/exp3_monitoring_design/results_pilot_dev.md`
- Exposure response: S1 alarm rate 0.13 / 0.70 / 1.00 at p = .10 / .25 / .50; S2 alarm rate 0.06 / 0.15 / 0.47.
- C1: S1 alarms on 100% of windows from 5% exposure; S2 is unaffected (feature difference ≤ 2.6e-6).
- At fixed exposure, neither detector tracks window damage (|Spearman ρ| ≤ 0.13 for p ≤ .5). Pooled ρ (−0.75 S1, −0.63 S2) is driven by prevalence.
- Low prevalence means little damage: at p = .05, 47% of injected windows have zero damage (mean −0.004).
- Healthy alarm rate isn't controlled: point estimates of 0.029 (S1) and 0.055 (S2) depend on the fold, and cluster-bootstrap upper bounds reach 0.53 and 0.72. The cause is reference-mean uncertainty (about 160 reference queries); within-window sibling dependence is negligible (variance inflation 0.93–1.04).
- Calibration feasibility (counts only): calibration gives 12 disjoint w = 40 windows. A 5% FPR can't be empirically calibrated or verified; verifying ±0.02 would need about 456 independent windows.
- Cost: no extra model calls; about 10 µs per window.

**Open decisions (awaiting user):** (1) an alarm rule that accounts for reference uncertainty before any calibration run; (2) whether final evaluation stays continuous-only or gets a binary damage definition (it can no longer be set blind to dev results); (3) the next research action.

## 2026-10-07: Exp 3 alarm-rule revision (approved formula) and freeze, before calibration access

**Approved by user:** a limited revision to the uncertainty-adjusted z, SE = σ·√(1/w + 1/n_ref), plus one healthy-only calibration feasibility check.

**Dev evidence (before calibration):** `experiments/exp3_monitoring_design/pilot2_rule_comparison/`, `rule_assumption_check_dev.json`
- The original-rule results reproduce pilot1 exactly. pilot1 is preserved unchanged.
- **The adjusted rule rescales the original z by a constant** (0.896 at w = 40, n_ref ≈ 161). Detection ranking (ROC) is therefore unchanged; only the operating point moves.
- Healthy alarm rate, unconditional over 500 random group splits of dev, w = 40:
  - S1: 0.114 → 0.079 (share of splits above 10%: 0.37 → 0.23).
  - S2: 0.121 → 0.084 (0.36 → 0.24).
  - At w = 20: 0.083 → 0.067 (S1) and 0.085 → 0.068 (S2).
- **Assumption check:**
  - Window means are close to normal (skew ≤ 0.16, excess kurtosis about 0). Within-window variance matches iid.
  - **But sibling clustering inflates reference-mean variance (design effect 1.50 for S1, 1.69 for S2).** The iid formula therefore under-states SE and stays anti-conservative.
  - Numerically stable (guards for σ > 0, n_ref ≥ 2).
  - This corrects the pilot note that dependence was "negligible": that held only within windows.
- Sensitivity cost on the dev pilot (w = 40 alarm rate, original → adjusted): S1 0.13 → 0.09 (p = .10), 0.70 → 0.60 (p = .25), 1.00 → 1.00 (p = .50). S2 0.15 → 0.10 (p = .25), 0.47 → 0.38 (p = .50). C1 S1 alarm stays at 1.00.
- The pilot's bootstrap FPR CIs (upper bounds 0.53–0.72) partly double-count reference uncertainty; the random-split check is the better estimate.

**FROZEN before calibration access:** the approved formula unchanged; config `configs/exp3_calibration_check.json` (SHA-256 `7eba8520…13fa`), `sfrd/monitoring.py` (`4031ae65…9fd5`), predeclaration `calibration_check_predeclaration.md` (`34ea6889…07db1`). A cluster-robust variant was **not** adopted; it's escalated as a decision.

## 2026-10-07: Exp 3 healthy-only calibration feasibility check (frozen rule)

**Status:** Complete; ran exactly per the predeclaration. Healthy calibration queries only (484; 278 groups; group-separated halves 242/242). No quality metrics, no fault conditions, test untouched. Details: `experiments/exp3_monitoring_design/results_rule_revision_and_calibration.md`.

**Confirmed findings**
- Disjoint healthy windows: 0/6, 0/6 (S1, w = 40) and 1/6, 0/6 (S2). Exact 95% CIs on the alarm rate reach 0.46–0.64; at w = 20, 0/12 per direction (CI up to 0.26).
- Over 200 random group splits, unconditional healthy alarm rate at w = 40: S1 0.067, S2 0.077; about 21% of splits exceed 10%. At w = 20: 0.063 and 0.060.
- The design effect of sibling clustering (1.48–1.71) replicates on calibration.
- The empirical 95th percentile of |z_adj| (descriptive, not adopted) has a group-bootstrap CI of about [1.3, 3.7], so a threshold can't be set empirically.
- Healthy S1 mean differs between calibration and dev by about 0.57 window-SE: reference transfer across query samples is itself a false-alarm source.

**Conclusion:** the adjusted rule is better calibrated than the original (unconditional healthy FPR about 6–8% vs 8–12%) with unchanged discrimination. Neither achieves, nor can be shown to achieve, 5% with the available data. **No 5% FPR control is claimed.**

**Decisions pending (user):**
1. Whether to adopt a cluster-robust reference SE (group-level variance of the reference mean) as a further revision. It would be assessed on dev splits only and frozen before final evaluation; it can't be validated on calibration again without reuse.
2. How final evaluation reports false alarms: as an estimated rate with group-bootstrap bounds (recommended), not as a controlled operating point.

## 2026-10-07: APPROVED decisions after the Exp 3 calibration check

| # | Decision |
|---|---|
| M1 | Keep the uncertainty-adjusted alarm rule (SE = σ√(1/w + 1/n_ref), \|z_adj\| > 1.96) as an **exploratory baseline**. |
| M2 | **Defer** cluster-robust alarm-rule changes. |
| M3 | Report estimated FPR with cluster-aware (group-bootstrap / random-group-split) uncertainty and explicit sample-size limits. |
| M4 | **Never claim** 5% FPR control has been achieved. |
| M5 | Keep all original and adjusted detector results (pilot1, pilot2_rule_comparison, calibration_check). |

## 2026-10-07: Experiment 4 proposal, second degradation scenario (PENDING APPROVAL)

**Evidence:** `experiments/exp4_second_scenario/design_proposal.md`. Nothing implemented or run.
- **Recommended:** A, partial re-index with a shortened sequence limit (index-side config drift; same model; severity = corpus fraction f; content and qrels unchanged).
- **Alternative:** B, missing documents (ingestion drop). Valid but damage is near-mechanical and the label-free signal is predictably weak.
- **Key risks:** prevalence windows don't map onto index-wide faults; relevant docs are longer, so truncation damage is length-confounded; doc-subset dependence needs bootstrapping over subsets.
- **Pending:** scenario choice, truncation length (128 recommended), f grid and subset count, controls, and the window design for system-wide faults.

## 2026-10-07: APPROVED Experiment 4 design, partial re-index with 128-token limit

**Approved:**
- Frozen TAS-B baseline with 512-token documents. A selected fraction f of docs is re-indexed at a 128-token limit; queries, content, model and retrieval settings are unchanged.
- f ∈ {0, .10, .25, .50, 1.0}, with five seeded nested doc subsets for intermediate levels.
- Required unchanged-settings re-index control.
- Frozen S1/S2 detectors and the adjusted alarm rule (no retuning).
- w = 40 primary, 20 sensitivity; dev only; no binary damage threshold.

## 2026-10-07: Experiment 4 pilot results, partial re-index at 128 tokens (dev only)

**Status:** Complete per the approved design; config frozen and hash-asserted. No calibration, test, new model or detector. Details: `experiments/exp4_second_scenario/results_pilot_dev.md`.

**Pre-run checks:** only selected rows change (asserted). Changed fraction = 0.979 × selected fraction. The unchanged-settings control is not bitwise identical (≤ 1.9e-6, from re-encoding batch composition) but reproduces healthy retrieval exactly (all rankings and metrics).

**Confirmed findings**
- ΔnDCG@10 by f (mean over 5 seeds, hierarchical bootstrap CI):
  - f = 0.10: −0.009 (−0.019, −0.002)
  - f = 0.25: −0.023 (−0.036, −0.011)
  - f = 0.50: −0.031 (−0.050, −0.012)
  - f = 1.0: −0.071 (−0.107, −0.041)
- Recall@10 is similar.
- Harmed/improved: 13/10, 29/21, 43/30, 74/36. There's substantial two-way churn.
- **Detector transfer is negative.** At f = 1.0, S1 has mean z_adj −0.66 and alarm rate 0.070 (healthy 0.015, within its uncertainty); S2 doesn't respond (z ≤ 0.12, alarm 0.053). At f ≤ 0.5 both stay at the healthy rate.
- Within-state association with window damage is about 0 (|ρ| ≤ 0.06; S1 −0.17 at f = 1.0).
- Damage comparable to M1 (−0.071 vs −0.077) is essentially invisible to query-side score statistics when the fault is on the index side.
- Cost: construction 48 s (full corpus at 128) and 90 s (control subset at 512); detector overhead about 9 µs per window, 0 model calls.

**Open (awaiting user):** whether to (a) record the negative transfer and freeze the scenario/detector set for final-evaluation design, or (b) propose an index-side, label-free check (e.g. embedding-norm or length statistics at ingestion) as a separately pre-registered detector. (b) would add a new detector and needs approval.

## 2026-10-07: APPROVED Option A after Exp 4; methodological audit; final protocol draft

**Approved by user:** keep the negative detector-transfer finding (R128); no new detectors or scenarios; proceed toward the final evaluation design.

**Audit (dev only)** — evidence: `experiments/exp4_second_scenario/audit_findings.md`, `audit.json`
- **FPR "discrepancy" resolved.** Exp 4's 0.015 is conditional on one fixed reference split (identical windows and reference to the Exp 3 pilot; pilot2 adjusted = 0.015). Exp 3's 0.079 is unconditional over 500 random splits. Conditional FPR is skewed (S1 p10/median/p90 = 0.008/0.037/0.21); the seed-0 split is at the 23rd percentile.
  - **Interpretation change:** all absolute alarm rates in Exp 3/4 are reference-conditional. R128 S1 at f = 1.0 (0.070) is below the unconditional healthy rate, which strengthens the negative transfer. Paired mean-z shifts remain the reliable detector measure.
- **Exp 4 CIs** combine query sampling and index realisation, with pairing across states respected. Between-seed SD (0.003–0.006) is small relative to conditional CI widths (0.023–0.048).
  - **Correction:** at f = 0.10, only 1/5 fixed indexes show damage distinguishable from 0. "Damage at f = 0.10" holds only on average across realisations.
- **Changed fraction:** 0.976–0.986 × selected (f = 1.0: 97.88%). Selection is seeded permutation only (no labels loaded); relevant-doc coverage is consistent with random selection.

**Final protocol draft (PENDING APPROVAL):** `experiments/final_evaluation/protocol_draft.md`. Frozen scenarios M1 and R128 with controls C0, C1 and the R128 unchanged control; frozen S1/S2 and z_adj; continuous damage only; paired mean-z shift as the primary detector-response measure; healthy FPR reported conditional and unconditional on the reference; explicit list of unsupported claims.

**Decisions pending:**
1. Calibration reference = all 484 healthy calibration queries.
2. Whether to report injected-exposure discrimination (threshold-free, labelled as exposure, not harm).
3. Whether to run the Option B (D2) robustness check in the final evaluation.

## 2026-10-07: APPROVED final-evaluation decisions; protocol FROZEN (test not accessed)

**Approved by user:**
1. The healthy reference uses all 484 calibration queries. This sample is **not** independent FPR validation.
2. Threshold-free **injected-exposure** discrimination is included, explicitly distinguished from harmful-degradation detection.
3. The Option B robustness check is included (reference = calibration ∩ Option B, 317 queries / 186 groups). The full 300-query test set is primary; the 104-query no-sibling subset is secondary.

**Frozen protocol:** `experiments/final_evaluation/PROTOCOL_FROZEN.md` (SHA-256 `3e016cf6…d83d`) and `configs/final_evaluation.json` (`1db04fe7…0a2c`). Code hashes: `sfrd/monitoring.py` `4031ae65…9fd5`, `encoding.py` `20c30434…65ff`, `metrics.py` `123f860a…9d1b`, `retrieval.py` `82dd2822…1196`. Tests: 46/46 pass.
- Scenarios: M1 (p grid) and R128 (f grid × 5 frozen subsets). Controls: C0, C1, R128 unchanged control.
- Detectors S1/S2: two-sided |z_adj| > 1.96, exploratory.
- Windows: w = 40/20, test seeds 1000·w + 2.
- Primary detector measure: paired mean-z shift. Also reported: injected-exposure AUROC, alarm rates, within-severity damage association, and healthy FPR (conditional, reference-unconditional, disjoint exact CIs).
- Uncertainty: test-group bootstrap and calibration-reference bootstrap kept separate; R128 conditional vs across realisations.
- Stage-1/stage-2 label separation.
- Unsupported claims listed (5% FPR control, harm AUROC, detection delay, generalisation).
- Choices informed by dev/calibration outcomes are disclosed in protocol §0.
- Draft-to-frozen edit: the window-damage definition for M1/C1 was made precise (sum of exposed Δ / w) before freezing.

**Not yet ready to run:** `scripts/run_final_evaluation.py` isn't implemented. Per protocol §12 it must pass a dev dry run (plumbing only) before the single test execution.

## 2026-10-07: Final-evaluation implementation and dev dry run

**Status:** Implementation complete; dev dry run PASS on all plumbing checks (`experiments/final_evaluation/dry_run_report.md`). Dev numbers aren't treated as findings. Test files untouched.
- Safeguards: approval flag + env var + one-shot marker; frozen hashes asserted. 56/56 tests pass.
- Verified:
  - denominators (323);
  - stage-1 label separation;
  - reference (484 / Option B 317);
  - C0 bitwise; C1 top-10 identical; R128 control rankings identical;
  - reproduction of earlier dev quality results;
  - R3 subset identical to the frozen subset;
  - pytrec_eval agreement;
  - bitwise-deterministic outputs across two runs.

**ESCALATED (protocol unchanged):** the frozen exposure AUROC uses two-sided |z_adj|. When the evaluated set is offset from the calibration reference (dev: about +0.5 to +0.6 SE), a real downward shift can *lower* |z|, giving AUROC < 0.5 despite a clear mean-z shift (e.g. S2, M1 p = .25: shift −0.88, AUROC 0.43). Decision needed before the test run: (a) keep as frozen with an interpretation note, or (b) amend to also report a signed-shift AUROC (disclosed amendment).

## 2026-10-07: APPROVED protocol amendment 1, signed-shift exposure AUROC (before test access)

**Approved by user (Option B, strict conditions):** add the AUROC of −z_adj as a **secondary directional diagnostic** for S1 and S2 across all scenarios and controls. The frozen primary |z_adj| AUROC and every other metric and setting are unchanged.
**Rationale:** the dev dry run showed that the two-sided |z_adj| AUROC can fall below 0.5 under a real downward shift when evaluated windows are offset from the calibration reference. The amendment was motivated by this structural property, not by detector performance, and approved before any test access. Neither AUROC is selected post hoc; both are reported with the paired mean-z shift, and only as *injected-exposure* discrimination (never harm detection).
**Verification (dev plumbing):**
- Pre-amendment metrics are byte-identical (excluding timing) to `dev_dryrun1`; stage-1 hash unchanged; amended runs deterministic.
- 59/59 tests pass.
- C1 preserved: S1 benign AUROC 0.999 / 1.0, S2 0.5 / 0.5.
- Expected disagreement observed: offset folding (e.g. S2 M1 p = .25: abs 0.43 vs signed 0.76) and upward shifts (S2 R128: signed < 0.5).

**Hashes:**
- `AMENDMENT_1.md` `1992c3c1…54b7` (asserted by the script)
- `PROTOCOL_FROZEN.md` `3e016cf6…d83d` (unchanged)
- `configs/final_evaluation.json` `1db04fe7…0a2c` (unchanged)
- `scripts/run_final_evaluation.py` `ecf45800…b9bb`
- `sfrd/monitoring.py` `4031ae65…9fd5` (unchanged)

Test not executed (no `FINAL_TEST_EXECUTED` marker).

## 2026-10-07: FINAL held-out evaluation executed (once)

**Status:** Executed once with explicit user approval, from commit `de78c4b`. Frozen protocol + Amendment 1; all hashes asserted. Stage-1 outputs hashed before labels loaded (stage-1 npz SHA-256 recorded in `test_final/stage1_manifest.json`). One-run marker written. No changes after execution. Details: `experiments/final_evaluation/FINAL_RESULTS.md`.

**Key test results (n = 300):**
- Healthy nDCG@10 0.643 (consistent with the published BEIR TAS-B figure).
- M1 ΔnDCG −0.069 (−0.094, −0.044). R128 f = 1.0: −0.067 (−0.098, −0.039). R128 f = 0.10: −0.007 (CI includes 0).
- S1, M1 p = .25: shift −2.62, alarm 0.70, AUROC abs 0.94 / signed 0.98. S2: −0.86, alarm 0.06, AUROC 0.56 / 0.75.
- C1: S1 alarm 1.00; S2 = healthy.
- R128 f = 1.0: S1 shift −0.76, alarm 0.073 vs healthy 0.042, signed AUROC 0.72; S2 no response.
- Healthy FPR unconditional over reference: S1 0.059, S2 0.054 (p90 about 0.11). Option B: 0.085 / 0.068.
- Within-severity damage association |ρ| ≤ 0.13.

**Conclusions:** damage replicates; detectors track exposure, not harm; S1 is sensitive but non-specific (C1); S2 is specific but insensitive; index-side truncation is near-invisible at alarm level. FPR isn't controlled or validated. No detection-delay or harm-AUROC claims.
**Contradictions/differences vs dev:** lower test FPR (reference offset); R128 f = 0.10 not significant on test; M1 NoInfo vs evidence pattern differs; larger between-subset variability. Negative findings preserved.

## 2026-10-07: Final research synthesis (no new experiments)

**Report:** `reports/FINAL_REPORT.md`, with figures `reports/figures/fig1_quality_damage.svg`, `fig2_alarm_vs_exposure.svg`, `fig3_alarm_summary.svg`, `fig4_fpr_reference_dependence.svg` (generated from saved results by `scripts/make_report_figures.py`).
**Claims audit:** `scripts/audit_report_claims.py` checks 138 numerical claims against saved artifacts; 0 mismatches (`experiments/final_evaluation/claims_audit.json`). One external figure is cited: BEIR paper TAS-B SciFact nDCG@10 = 0.643, verified against the paper.
**Erratum found by the audit:** `FINAL_RESULTS.md` conclusion 3 overstated the within-severity bound ("|ρ| ≤ 0.13 on dev and test"). Dev max is 0.18 and test 0.13. An erratum was appended; the conclusion is unchanged. The earlier chat summary repeated the test-only bound.
No test access, no new experiments, and no changes to metrics, thresholds or scenarios.

## 2026-10-07: Final report methodological revision (after independent review)

**No results, settings or records changed; no experiments run.** Revised `reports/FINAL_REPORT.md`:
1. "Detectors track exposure, not harm" is restated as an empirical finding: at fixed exposure, in the evaluated settings, anomaly scores were weakly associated with damage (max |ρ| 0.13 test, 0.18 dev).
2. The sensitivity/specificity discussion now attributes the trade-off to both the (single, frozen) threshold and feature design. The inference that raising the S1 threshold would suppress M1 before C1 is labelled untested.
3. R128 is described as a weak alarm response at the frozen threshold, with S1 showing some signed discrimination (AUROC 0.72 [0.64, 0.78]).
4. "Query-side statistics" is replaced by "retrieval-score-based detectors".
5. Test-data history is explicit: test qrels were used before the final run only for integrity/overlap analysis (sibling links, no-sibling subset, Option B). No test retrieval outcome informed any choice. The final evaluation ran once.
6. R128 f = 0.10 is stated as "not distinguishable from zero", not "no damage".
7. The FPR claim is narrowed to "reliable 5% control not demonstrated under the evaluated calibration procedure".
8. Provenance (source URL, md5, conflicting licences) and references (SciFact, BEIR, TAS-B, pytrec_eval) added.

**Bootstrap verification:** the implementation matches the protocol. Detector CIs resample test sibling groups and redraw windows but are **conditional on the realised calibration reference**; reference uncertainty is bootstrapped only for the healthy alarm rate. The signed AUROC is analytically reference-invariant; absolute-z AUROC and alarm-rate CIs omit reference uncertainty. The report now states this. Claims audit: 139 claims, 0 mismatches.

## 2026-10-07: Report cleanup before portfolio preparation (no experiments, no result changes)

- **Figures:**
  - Figure 2/3 labels now describe M1 as *injected* exposure, not harmful in every window. Figure 3 states mean window damage, read from results.
  - All SVG text is ASCII-only (removed Δ, −, ≈, –, ◆); the generator asserts this.
  - All four figures parse as valid XML and were visually checked after rendering. Clipped legend and subtitle text fixed.
  - Captions added to the report.
- **Bootstrap review (judgment: limited, not invalidating):**
  - The detector CIs use a two-stage scheme: resample test sibling groups with replacement, then redraw windows from the resampled pool. This represents uncertainty from which groups formed the test set.
  - Known approximations:
    - within-window duplicate queries (analytic estimate about 2.6 pairs per 40-query window), which inflate the spread of bootstrap window means by about 6% SD and probably widen rather than narrow the CIs;
    - Monte Carlo noise from 500 windows per replicate;
    - conditioning on the realised calibration reference (except the signed AUROC, which is reference-invariant).
  - All 216 AUROC point estimates lie inside their CIs.
  - The report now labels detector CIs as approximate. No CI or point estimate was changed.
- Claims audit: 139/139 match. Tests: 59/59 pass.

## 2026-10-07: GitHub portfolio preparation (no experiments, no result changes)

- Added `README.md`: question, approach, three findings (exposure explicitly distinguished from harm), figures, limitations, structure, dataset setup, reproduction steps, and the one-shot test policy.
- Added `scripts/verify_data.py`, which checks a local SciFact copy against the Exp 0 SHA-256 values (verified OK).
- **Audit:** 118 tracked files, `.git` is 1.2 MB. Raw data, model weights, caches, venv, embeddings, run files and npz outputs are all git-ignored (verified with `git check-ignore`).
- **Open items for the user:**
  - `final_test_stdout.log` contains one absolute local path (it includes the OS username), and the history contains it too;
  - no code LICENSE yet;
  - whether to publish `CLAUDE_CODE_EXECUTION_RULES.md`;
  - remote/push not done (needs approval).

## 2026-10-08: Phase 2, Experiment 5 FiQA-2018 structural audit (no retrieval)

**Status:** Phase 2 direction approved; pilot implementation **not** approved. Audit only: no encoding, retrieval, faults, detectors or models. Phase 1 artifacts unchanged.
**Evidence:** `experiments/exp5_fiqa_audit/` (README + `audit_report.json`), `scripts/audit_fiqa.py`. Archive md5 matches the BEIR-published value.

**Findings**
- Integrity passes: 57,638 docs, train/dev/test 5,500 / 500 / 648 queries, binary labels, mean 2.5-2.6 relevant per query (34-40% single-relevant).
- No relevant doc is shared between queries, so there are no sibling groups. The independent unit is the query. Topical similarity between queries remains.
- 38 empty-text docs, all relevant (1 in test). 3 near-duplicate cross-split query pairs. Relevant docs are longer than the corpus average (65% vs 47% > 128 tokens).
- Disjoint w = 40 windows: official dev 12, official test 16. Validating a 5% healthy alarm rate on official dev alone could only rule out rates above about 27%.

**Open (pending approval):** partition sizes, qrels handling of empty docs, cross-encoder download for a CPU cost benchmark, harm-adequacy minimums.

## 2026-10-08: Phase 2 preparation, FiQA partitions and A3/A4 cost benchmark (approved scope)

**Status:** Approved preparation only. No faults, retrieval outcomes, detectors, training or thresholds. Official test untouched for retrieval. Evidence: `experiments/exp6_phase2_preparation/`.
- **Approved decisions applied:** FiQA partitions (seed 20261008; manifest SHA-256 `87bf51a2…7920`); standard BEIR labels kept; harm-adequacy minimums adopted as *provisional feasibility checks, not proof of power*; cross-encoder downloaded for benchmarking only (revision `233902d2…ee0a`, hashes recorded).
- **Partitions:** lr_train 2,000 / development 1,250 / calibration 1,250 (40 canaries) / healthy validation 1,497. Three queries linked to test by near-duplicate text are excluded, including one official-dev query, so healthy validation has 499 rather than 500 official-dev queries (execution-level consequence of the approved leakage rule). 65/65 tests pass.
- **Empty docs:** no titles or metadata to recover; 2 train-side queries have only empty relevant docs.
- **Benchmark (M1 Pro, 8 threads):** A3 about 114 ms per 40-query check (~9% of serving those queries); A4 2.9 s (r = 1) and 1.4 s (r = 0.25) on random docs, up to 8.7 s / 3.0 s on long docs. Timing-only stand-ins, not retrieved top-10s.

## 2026-10-08: Phase 2 label-only harm stage PRE-REGISTERED (before any FiQA retrieval)

**Approved by user:** label-only harm stage on development; 10 index-side realisations; up to 30 disjoint canary sets (1 fixed primary + sensitivity sets, canary-selection sensitivity only); A4 at r = 0.25 as pilot candidate with r = 1 as cost reference (no cost budget set); δ = 0.02 provisional.
**Frozen before any encoding, retrieval or damage:** `configs/phase2_label_only.json` SHA-256 `85da352c263dae38f29bcf85a1caa277a6ec6b1296af28a731d89de35cfb7eb4`. It fixes the conditions (H, C0, M1, C1, R128, IDM, ANN), severity grids, subset seeds and construction rules, window seeds, harm label, near-δ band, and adequacy checks.
- Execution-level choices recorded there: the IDM grid {0.02, 0.05, 0.10, 0.25} (lower than R128 because misalignment removes each affected doc's own vector), the ANN nprobe rule (label-free, ≥ 0.95 top-10 overlap with exact search on calibration queries), and the realisation rule "≥ 3 of 5" scaled to "≥ 6 of 10".

## 2026-10-08: Phase 2 label-only harm stage executed (development only)

**Status:** Executed as pre-registered; no deviations in construction. No detector outputs, models, thresholds or final-test access. Evidence: `experiments/exp7_label_only_harm/`.
- **Damage is smaller than on SciFact:** M1 full exposure −0.033, R128 full −0.022, IDM −0.006 to −0.071 across f. Healthy dev nDCG@10 is 0.284, and 48% of dev queries have healthy nDCG@10 = 0 (floor: they cannot be harmed).
- **Adequacy:** global PASS on the pre-registered rule; 5 of 13 fault conditions pass, 8 are flagged and kept. δ and severities unchanged.
- **Benign controls:** ANN (nprobe 64 by the label-free rule) is *not* harmless: −0.007 [−0.011, −0.003], 3/31 disjoint windows harmful. It stays a control, labelled by measured damage.
- **Check deviation:** C1 top-10 not identical in 2/1,250 queries (float32 near-ties, gaps ≤ 9.2e-5); zero damage. On SciFact it was identical.
- **Pending:** user review of δ = 0.02 and adequacy flags before the detection pilot.

## 2026-10-08: Phase 2 detection pilot APPROVED and PRE-REGISTERED (development only)

**Approved by user:** δ = 0.02 frozen for the pilot (descriptive 0.01 / 0.04); the 5 adequacy-passing conditions are primary and the other 8 descriptive (eligibility came from development damage labels before detector evaluation, so it is not a confirmatory finding); ANN is a mixed-damage control labelled by measured damage; S1/S2, A3, A4, untrained combination and LR on the approved partitions. Healthy validation and official test are not used.
**C1 audit (before detector execution):** the 2 top-10 differences are float32 near-ties (float64 relative gaps 1.1e-6 and 1.2e-7). In both, the float64 order matches C1, so the stored float32 H order is the one perturbed by batched-matmul rounding. No retrieval bug. The invariant "C1 top-10 identical" is violated at float32 precision; original results preserved. Evidence: `experiments/exp8_detection_pilot/c1_near_tie_audit.json`.
**Note:** δ = 0.02 in a 40-query window equals a summed loss of 0.8 nDCG@10. It is not exactly one query losing a relevant hit (correcting the earlier informal description).
**Frozen before any detector output:** `configs/phase2_pilot.json` SHA-256 `7dae4146272d821efa272d4d3920e91ef8adbb34e0519a208f6593b018f34056`, covering signals, windows, seeds, thresholds, LR specification, metrics, bootstrap and go/no-go rules.
**Stage 1 complete (before any label load):** `experiments/exp8_detection_pilot/stage1_features.npz` SHA-256 `25eba0eeac6e4302f336a8e26c79fe91bccf78dd3b349292a657ab0dda63cf3d`. Development top-100 rankings matched the label-only runs for every state. Cross-encoder: 113,843 unique top-10 pairs, 99 pairs/s on real retrieved documents.

## 2026-10-08: Phase 2 detection pilot executed (development only)

**Status:** Executed as pre-registered; no deviations. Evidence: `experiments/exp8_detection_pilot/` (README, `pilot_results.json`). No held-out data used.
- **Main finding:** no detector separates harmful from non-harmful windows within a fault severity. Equal-weight AUROC: S1 0.51, S2 0.50, A3 0.50, A4 (r = 0.25) 0.52, A4 (r = 1) 0.53, OR 0.50, LR 0.53, LR leave-one-family-out 0.50.
- **A3 canaries:** a reliable change detector. Every index-side state alarms on all 30 canary sets (S1/S2 alarm at the healthy rate), with no alarms on healthy/C1/QMIX. It alarms equally on non-harmful ranking changes (ANN; near-harmless IDM f = .02 / R128 f = .10). Pre-registered verdict: STOP as harm detector, keep as change/integrity check.
- **A4:** STOP. At r = 0.25 there is no gain over S1 (+0.011 [−0.025, 0.021]); at r = 1 the gain is +0.019 [0.002, 0.037] at more compute than serving. Good specificity (controls near healthy) but TPR ≈ non-harmful alarm rate.
- **LR:** STOP. Leave-one-family-out does not beat the untrained OR rule or the best single signal (M1 −0.24, R128 0, IDM −0.05). Its coefficients load on A3 and S1, so it re-learns change detection.
- **S1** again alarms on C1 (100%) and on long-query mix shift (35%).
- **Caveats:** approximate bootstrap CIs (duplicate-query inflation), label noise near δ, development-selected conditions, single dataset/retriever.
- **Pending:** user decision on whether and how to proceed to held-out evaluation.

## 2026-10-08: Pilot CI audit and Phase 2 harm-detection pilot CLOSED (held-out test not spent)

**CI audit (diagnostic only; no reported result changed):** `experiments/exp8_detection_pilot/bootstrap_audit.json`, `scripts/audit_pilot_bootstrap.py`.
- Two intervals excluded their point estimates (S1 TPR on R128 f = 1.0, and the equal-weight S1 TPR that averages it).
- Cause: the point estimates are conditional on the one pre-registered window set, while the bootstrap redraws windows each replicate. The fixed set has low window-mean dispersion (S1 SD 0.415 vs 0.435 [0.417, 0.455] over fresh sets). Fresh windows without query resampling reproduce the shift; duplicate queries (0.62 per window) do not explain it.
- **Erratum:** the pilot summary and README first attributed the gap to duplicate-query variance inflation; that explanation was wrong and is corrected in the README.
- Implication: S1/S2 alarm-rate points are about 0.01-0.03 below the window-draw average (S1 development healthy ≈ 0.056 averaged over window draws, vs 0.041). No go/no-go verdict changes. Audit verdict: LIMITED.

**Closure (user decision):** the Phase 2 harm-detection pilot is closed without using healthy validation or the official FiQA test, both of which remain unspent.
- **Preserved negative finding:** no evaluated label-free signal or combination separated harmful from non-harmful windows within a fault severity on development (AUROC 0.50-0.53). Window-level harm detection was **not** achieved.
- **A3 canaries:** useful as a retrieval ranking-change check. It detected every index-side state, which S1/S2 missed, across all 30 canary sets, with no alarms on healthy/C1/QMIX. It alarms equally on harmless ranking changes, so it is **not validated as a harm detector**.
- **A4 and LR:** neither showed meaningful improvement over S1/S2 or the untrained combination in this development pilot. A4 r = 0.25: +0.011 [−0.025, 0.021] AUROC; LR did not beat the untrained OR rule with families held out.
- **Unresolved:** whether any label-free signal can track window-level harm (possibly bounded by label noise near δ and the zero-nDCG floor); held-out confirmation of A3 as a change detector; real (non-deterministic) healthy churn for A3.

## 2026-10-08: Regression-gate feasibility study, SCOPE CHANGE and protocol frozen (before execution)

**User-directed scope change:** a new, narrower question, "Can a small labeled canary set predict harmful retrieval-quality regressions on unseen queries before deployment?" This is a pre-deployment, labeled release check, not a live label-free monitor. Phase 1/2 results and conclusions are unchanged; the charter is not modified.
**Protocol frozen:** `experiments/exp9_regression_gate/PROTOCOL.md` and `configs/regression_gate.json` (SHA-256 `2045f975d4a4cff9ea827734432d58dd842bc5b2a7931de57bfb0eb574bf578d`), before any gate output.
**Execution-level translations recorded:**
- M1 prevalence becomes deterministic per-query routing (p = 1.0 identical to the documented M1).
- C1 is included at p = 1.0 only, because all prevalences have identical zero damage.
- 79 update states in 16 family × severity cells.

## 2026-10-08: Regression-gate feasibility study executed (development only)

**Status:** Executed as frozen; no deviations. Evidence: `experiments/exp9_regression_gate/` (README, `gate_results.json`). No training, no held-out data, no expansion.
- **Finding:** labeled-canary paired ΔnDCG@10 predicts unseen-query damage, with reliability rising with budget. Point rule, δ = 0.02, 79 states (23 harmful):
  - k = 20: 16.2 blocked, 8.7 false, 6.8 missed;
  - k = 160: 20.1 blocked, 5.2 false, 2.9 missed.
  - Spearman between canary and true Δ rises from 0.59 to 0.84.
  - Errors concentrate near the threshold.
- **Baselines:** A3 blocks nearly every change (about 54/56 false blocks); S1/S2 miss most harmful states and are unstable across canary samples.
- **Cost:** 0.08-0.43 s CPU per check plus k one-time labeled queries.
- **Limitations:** 20/23 harmful states are IDM; states are correlated within cells; truth CI ±0.009 with 8 ambiguous states; same-distribution canaries; simulated faults.

## 2026-10-08: Regression gate recorded as a scoped direction; final-readiness review (no test access)

**Approved by user:** record the pre-deployment labeled-canary release gate as a new, explicitly scoped direction (charter addendum added; original sections unchanged). Held-out execution **not** approved.
**Readiness audit** (`experiments/final_gate_evaluation/readiness_audit.json`, `scripts/audit_gate_readiness.py`; saved artifacts only):
- **79 states verified.** Harmful at δ = 0.02: 23 = M1 full 1 + R128 full 1 + IDM 21 (f = .05 s2, plus all 10 seeds at f = .10 and at f = .25).
- **Erratum:** the feasibility README, log entry and summary said "20 of 23 harmful states are IDM"; the correct figure is 21. README corrected. Two harmful states are near the threshold (R128 full −0.022, IDM f = .05 s2 −0.021).
- **Dependence:**
  - all states share the same 1,250 truth queries, canary samples and healthy system;
  - severities within a seed are nested (R128, IDM; M1 routing nested across p);
  - there are about 25 independent realisations behind 79 states, and only **12 independent realisations behind the 23 harmful states**.
- **Primary canary set (160):** frozen by rule as the next seeded draw (index 10), never evaluated: `data/splits/regression_gate_primary_canaries_160.json`.
**Draft held-out protocol:** `experiments/final_gate_evaluation/PROTOCOL_DRAFT.md`. Pending decisions: fresh fault realisations, shard-loss definition, interpretation criteria. Implementation, test guard and development dry run are still to be done.

## 2026-10-08: Regression-gate held-out protocol FROZEN (test not accessed)

**Approved by user:**
- **Decision A:** fresh, pre-frozen seeds independent of development (M1 routing 90002, R128 3000 + s, IDM 4000 + s).
- **Decision B:** 20 deterministic, label-independent shards; lose 1/2/5 shards; 10 seeds (5000 + s).
- **Decision C:** §7-R with clarifications:
  - undefined denominators are never counted as zero;
  - shard loss needs ≥ 3 realisations per class;
  - GO must hold both with ambiguous states excluded and with all states at point truth;
  - equal family weighting, with single-realisation families flagged;
  - NOOP/C1 sanity applies to the gate only (investigate, don't assume a bug);
  - the 10 canary samples are correlated robustness checks (6-of-10 rule kept).
- **Implementation choice disclosed in §7:** "≥ 2 known families with a defined miss rate", implementing "IDM must not dominate".
**Frozen:** `experiments/final_gate_evaluation/PROTOCOL_FROZEN.md` SHA-256 `5fbdbcfbcb28291fc8ba402e57cd85c25b7146a6617ad8e396a26036c2985be2`; `configs/final_gate_evaluation.json` SHA-256 `d77725d75c1502e477440234e353089708a418b37ec647d45c34812253d3a126`.
**Runner and development dry run (plumbing only; no test access):**
- `scripts/run_final_gate_evaluation.py` SHA-256 `504b4c7b4da67af87fe06be5771d9343e0628e871a34bdf791c4c20b28602d4a`; tests in `tests/test_final_gate.py`; 83/83 tests pass.
- Test mode refused without the flag and environment variable (no marker written, no output directory created).
- Two dev dry runs (`dev_dryrun1/2`) are identical apart from timing. Stage-A decisions SHA-256 `3260e721…f38d`; because the canaries and states are fixed, the test run's stage A must reproduce this hash before truth is loaded.
- Development encodings match the label-only encodings bitwise.
- The dry-run verdict (INCONCLUSIVE) is not a finding and changed no choice. It shows a foreseeable property of §7: with equal family weights, R128 has a single, near-threshold harmful state (full re-index). Under the all-states point truth, one miss there sets the R128 miss rate to 1.0 and pushes macro miss above 0.25, so a GO can fail the ambiguity-robustness condition on a single borderline state.

## 2026-10-08: Regression-gate HELD-OUT evaluation executed once — verdict INCONCLUSIVE

**Status:** Executed once with explicit user approval from `4c41518`. Hashes verified, 83/83 tests passed, marker written first. Stage-A decisions hash identical to the dev dry runs (`3260e721…`). No post-hoc change. Evidence: `experiments/final_gate_evaluation/FINAL_RESULTS.md`, `test_final/`.
- **Verdict (pre-registered): INCONCLUSIVE.** GO holds with ambiguous states excluded (0/25 harmful missed, 1/49 false blocks, BER 0.042) but not with all states at point truth (6/37 missed, 4/72 false blocks; macro miss 0.35 from R128's single harmful state; shard miss 0.27).
- **Unseen shard loss:** 10/10 non-ambiguous harmful states blocked and 0/8 false blocks. Errors are confined to the m = 2 severity near the threshold.
- **Baselines:** gate BER 0.042 / 0.217 vs S2 0.25 / 0.365, A3 0.417, S1 0.417 / 0.5.
- **Key weakness:** R128 full re-index (truth −0.0245) was missed with a canary estimate of −0.0001. One of 10 robustness canary sets at k = 160 missed 57% of known-family harm. 35/109 states are ambiguous.

## 2026-10-08: Retrieval release gate CLI prototype (no new experiments)

**Approved by user:** a minimal, reproducible CLI prototype. The held-out verdict remains INCONCLUSIVE and is not reinterpreted.
- **Code:** `sfrd/release_gate.py` (`python -m sfrd.release_gate`). It applies the frozen rule only; the config cannot change δ or k. Exit codes 0/1/2; fails closed on missing canaries.
- **Uncertainty:** a paired-t interval and a review advisory, both labelled descriptive and not part of the rule, with no thresholds tuned.
- **Examples:**
  - committed synthetic fixtures;
  - FiQA examples regenerated locally by `scripts/make_release_gate_examples.py` (git-ignored, no redistribution). All 7 candidates (2 passes, 3 detections, the missed full re-index, the ANN false block) reproduce the saved held-out stage-A mean Δ (< 1e-12) and decisions.
- **Observation (descriptive):** at 160 canaries the interval half-width (~0.024) exceeds δ. The advisory fired on 5 of 7 examples, including the missed re-index and two correct detections, so it does not discriminate correct from incorrect decisions.
- **Overhead:** about 3 ms to read and evaluate 160 canaries; about 0.6 s per process (imports). Retrieval is not included.
- Tests: 91/91 pass (8 new). Docs: `examples/release_gate/README.md`.
