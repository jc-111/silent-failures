# Final evaluation protocol (FROZEN)

Frozen: 2026-10-07, before any test-split encoding, retrieval or evaluation. Machine-readable twin: `configs/final_evaluation.json`. File hashes are recorded in `RESEARCH_LOG.md` and in the git commit that freezes this protocol.
Supersedes `protocol_draft.md`, which is kept for history.

## 0. Choices made after inspecting dev or calibration outcomes (disclosed)

| Choice | Informed by |
|---|---|
| Adjusted alarm rule z_adj (SE = σ√(1/w + 1/n_ref)) | Exp 3 dev pilot (reference uncertainty) |
| Not adopting a cluster-robust SE (deferred) | Dev/calibration design-effect findings |
| Reporting unconditional and conditional FPR, and paired mean-z as the primary detector measure | Exp 3/4 audit (reference-draw dependence) |
| Dev/calibration split ratio dev40 | Structural balance only (no retrieval results) |
| Calibration reference = all 484 queries | Exp 3 calibration feasibility check |
| Exposure discrimination as a threshold-free summary | Approved after the dev pilots |
| R128 scenario and its parameters (128 tokens, f grid) | Fixed before its dev pilot |

No scenario, detector, threshold, window size or seed was changed after seeing a detector's *performance* on a scenario.

## 1. Frozen retrieval system

TAS-B `sentence-transformers/msmarco-distilbert-base-tas-b` at revision `b12d9352e776979147078a8975a4885042984fd1` (file SHA-256 in `configs/exp1_baseline.json`):
- CLS pooling, `max_seq_length` 512, fp32 CPU, batch 32;
- document = title + " " + abstract; query = text only (metadata dropped);
- exact unnormalised dot product; top-100; ties broken by score descending, then doc ID descending;
- corpus index = frozen `experiments/exp1_healthy_baseline/run1/embeddings/corpus.npy` (SHA-256 `6985c8c0…14f0`).

## 2. Data roles and units

| Set | Size | Role |
|---|---|---|
| Test (BEIR test, all) | 300 queries | **Primary** final evaluation; used once |
| Test no-sibling subset | 104 queries (`label_overlap_audit.json: test_query_ids_without_sibling`) | **Secondary** sensitivity |
| Test nDCG > 0 subset (R3) | Defined at run time from the frozen *healthy* test run, **before** any degraded test evaluation, saved read-only with its hash | Secondary, evaluation-only |
| Calibration, all | 484 queries, 278 sibling groups | Healthy reference μ_ref, σ_ref, n_ref = 484 (**primary reference**) |
| Calibration ∩ Option B | 317 queries, 186 groups (`calibration_option_b` in the split file) | **Option B robustness** reference, n_ref = 317 |
| Dev | 323 | Not used in the final evaluation |

- The calibration reference sample is **not** independent FPR validation. False alarms are measured only on test windows.
- **Units:** the query (quality), the window (detection), and the sibling group (uncertainty). Test sibling groups are built from test qrels: queries sharing ≥ 1 relevant doc form a group (connected components).

## 3. Scenarios, severities and controls (all paired on the same test queries and windows)

| ID | Construction | Severity grid | Expected quality change |
|---|---|---|---|
| H | Healthy test queries (CLS) on the frozen corpus | — | 0 (reference state) |
| C0 | Re-encode test queries with the approved config | — | 0, bitwise (pipeline check) |
| **M1** | Test queries encoded with attention-masked mean pooling (`sfrd.encoding.load_tasb(..., "mean")`); frozen corpus | Prevalence p ∈ {0, .05, .10, .25, .50, 1.0}; exposed queries = first k = round(p·w) positions of each window | Measured |
| **C1** | Healthy test query embeddings L2-normalised; frozen corpus | Same p grid and positions as M1 | 0 at top-10 (verified at run time) |
| **R128** | Rows of the frozen index for the frozen subsets (`experiments/exp4_second_scenario/frozen/doc_subsets.json`, SHA-256 `9bb25aee…f0ee`) replaced by their 128-token embeddings (`corpus_maxlen128.npy`, SHA-256 `d939b9e0…f8`) | f ∈ {0, .10, .25, .50} × seeds 0–4, plus f = 1.0 | Measured |
| R128-ctrl | Frozen unchanged-settings re-index (`control_unchanged_seed0_f0.5.npy`, SHA-256 in `configs/final_evaluation.json`) | — | 0 (rankings verified at run time) |

## 4. Detectors (frozen; monitoring-time inputs = the query's own top-10 retrieval scores only)

- Per query: x₁ = s₁ (top-1 score); x₂ = (s₁ − s₁₀)/s₁ (raise an error if s₁ ≤ 0).
- Window statistic: T = mean of x over the window's w queries.
- **z_adj = (T − μ_ref) / (σ_ref · √(1/w + 1/n_ref))**, where μ_ref and σ_ref (ddof 1) come from healthy reference queries (§2).
- **Score direction:** two-sided. The anomaly score is |z_adj|; signed z is reported descriptively.
- **Alarm:** |z_adj| > 1.959964, as an exploratory baseline. It is not a calibrated 5% rule.
- Code: `sfrd/monitoring.py` (SHA-256 `4031ae65…9fd5`), functions `per_query_features`, `reference_stats`, `window_z_adjusted`.

## 5. Windows and seeds

- w = 40 (primary) and w = 20 (sensitivity), drawn from the 300 test queries.
- 1,000 overlapping windows per w via `sample_windows(300, w, 1000, default_rng(1000·w + 2))`. Queries are distinct within a window; the column order defines the exposed positions (nested in p).
- The **same windows** are used for H, M1, C1, R128 and R128-ctrl.
- Disjoint windows: `default_rng(500 + 10·w + 2).permutation(300)`, giving 7 windows at w = 40 and 15 at w = 20.
- No-sibling subset (104): windows `sample_windows(104, w, 1000, default_rng(1000·w + 3))`; disjoint 2 (w = 40) / 5 (w = 20). Descriptive only.
- Bootstrap seeds: test groups 41; calibration reference 43; R128 hierarchical 47.

## 6. Quality damage (offline; labels never reach detectors)

- Per query: ΔnDCG@10 and ΔRecall@10 = condition − H (sfrd.metrics, cross-checked with pytrec_eval to 1e-9 on identical query sets).
- **M1 and C1:** per-query full exposure (p = 1); window damage at prevalence p = (sum of Δ over the window's exposed positions) / w, with unexposed queries contributing 0.
- **R128:** per index state.
- Report: mean Δ, harmed/unchanged/improved, and subgroups (evidence/NoInfo/mixed, R3, no-sibling), always with n.
- **No binary damage label.**

## 7. Detector reporting (no harm AUROC)

1. **Primary: paired mean z_adj shift** vs H on identical windows, per scenario × severity × detector × w.
2. **Exposure discrimination (threshold-free):**
   - AUROC of |z_adj| for exposed-condition windows vs the paired H windows, per scenario and severity.
   - **Labelled "injected-exposure AUROC". It measures discrimination of fault exposure, not of harmful degradation.**
   - For C1 and R128-ctrl the same statistic is reported as a "benign-change AUROC" (higher = less specific).
3. **Alarm rates** at the exploratory rule, for H (healthy FPR), C1, R128-ctrl, M1 by p and R128 by f.
4. **Damage tracking:** Spearman ρ(|z_adj|, window ΔnDCG) within each severity (primary) and pooled (labelled as confounded by severity).
5. **Healthy FPR**, reported three ways:
   - (a) conditional on the realised 484-query reference;
   - (b) unconditional over reference uncertainty: group bootstrap of calibration (278 groups, B = 1,000) with test windows fixed, reporting the mean, median and p10/p90;
   - (c) disjoint-window alarm counts with exact Clopper–Pearson CIs.
6. **Option B:** repeat items 1, 3 and 5 with the 317-query Option B reference. Quality results don't depend on the reference and aren't repeated.

## 8. Uncertainty (no window treated as independent)

- **Test-side:** cluster bootstrap over test sibling groups (B = 2,000 for quality; B = 500 for detector summaries, with windows redrawn from each resampled pool, 500 per condition).
- **Reference-side:** calibration group bootstrap (§7.5b). Reported separately, not merged into the test-side CIs.
- **R128:**
  - conditional on each fixed index (group bootstrap per subset);
  - across realisations (hierarchical: groups × 5 subsets with replacement), noted as coarse (5 subsets);
  - f = 1.0 has no realisation variance.
- Overlapping windows only stabilise point estimates. Effective sample size is reported as the number of test groups and disjoint windows.

## 9. Label separation

- **Stage 1 (monitoring):** encodings → retrieval → per-query features → window z.
  - Inputs are test query texts, frozen embeddings and calibration healthy features.
  - Written to `stage1_detector_outputs.npz`, with its SHA-256 logged **before** stage 2 starts.
- **Stage 2 (offline evaluation):** loads test qrels, evidence tags and subsets; computes damage, AUROC and associations.
- The only stage-1 use of qrels is the sibling-group structure for bootstrap resampling. It's passed as index lists, never to detector functions; the API test forbids label parameters.

## 10. Cost measurements

- **Scenario construction:** M1 test re-encode time. R128 uses the frozen embeddings, with construction costs already recorded.
- **Monitoring:**
  - healthy per-query encoding latency (batch 1, median/p95);
  - per-query search latency;
  - detector overhead per window (µs) and state size;
  - extra model calls (0).

## 11. Unsupported claims (stated in every write-up)

- Any controlled, calibrated or reliable 5% (or other) FPR.
- **Harmful-degradation AUROC, precision or recall**, or alarms as evidence of harm.
- **Detection delay / time-to-detect** (no sequential monitoring).
- Production validity; generalisation beyond SciFact, TAS-B and these two scenarios.
- Per-query detection.
- Damage from R128 at f = 0.10 for a specific index.
- Calibration-sample alarm rates as independent validation.

## 12. Execution conditions

- Run once, after implementing `scripts/run_final_evaluation.py` and passing a **dry run on dev**: the same code path with dev queries substituted for test, used only to check plumbing, never to alter choices.
- Any implementation deviation from this protocol is logged as a deviation, not silently fixed.
