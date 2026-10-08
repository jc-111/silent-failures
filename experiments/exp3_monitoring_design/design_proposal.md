# Experiment 3: Label-free monitoring and detection evaluation, design proposal

Date: 2026-10-07. Status: **PROPOSAL, PENDING APPROVAL.** Nothing implemented or run; calibration and test untouched.
Inputs: frozen healthy baseline (Exp 1 run1), Exp 2 pilot (M1 mean pooling, C1 query normalisation), reporting rules R1–R5.

---

## 1. Monitoring unit

| Option | For | Against |
|---|---|---|
| Per-query detection | Finest granularity | Per-query quality is near-binary and noisy; the pilot shows per-query harm is concentrated in about 26% of queries and only weakly visible in label-free signals; it's not how production drift monitoring works |
| **Query window (recommended)** | Matches production monitoring of batches or periods; prevalence is naturally defined per window; aggregate damage is measurable | Fewer independent units; overlap issues (§6) |

Per-query signal–damage association can be reported as a *diagnostic* on dev, never as the primary detection result.

## 2. Window construction and size

- Each window is a set of *w* distinct dev queries, sampled without replacement within the window and in no particular order (non-sequential monitoring; detection delay is deferred).
- 323 dev queries allow only 8 disjoint windows of 40, so windows are **resampled** from the pool and overlap across windows (§6).
- Sizes chosen so prevalence gives integer fault counts:
  - **w = 40 primary** (8 disjoint possible; faulty counts 2, 4, 10, 20, 40);
  - **w = 20 sensitivity** (1, 2, 5, 10, 20).
  - w ≥ 80 isn't supported by 323 queries with enough distinct windows.
- These sizes are fixed **before** any detector statistic is computed. They are not chosen from detector performance.

## 3. Exposure prevalence and sampling

- Pre-registered grid: p ∈ {0, 0.05, 0.10, 0.25, 0.50, 1.0}; faulty count k = p·w exactly.
- For each window: draw the query set S (seeded), then draw the faulty subset F ⊂ S of size k uniformly (seeded). Faulty queries take their M1 outcome; the rest take the healthy outcome.
- Per-query outcomes are deterministic and pre-computed (pilot), so windows are cheap simulations. No re-encoding.
- Paired construction: each S is evaluated at every p and at the control. Composition is identical across conditions, and only exposure varies.
- Number of windows per condition: 1,000 (fixed). Window count does **not** reduce uncertainty (§6).
- RNG: `numpy.random.default_rng(seed)` with seeds recorded; the window index files are saved.

## 4. Window types

| Type | Construction | Injected label | Expected measured damage |
|---|---|---|---|
| Healthy | p = 0 | 0 | 0 by definition (paired) |
| Degraded | p > 0, M1 on k queries | 1 | Measured; may be 0 at low p |
| Benign control (C1) | k queries replaced by their L2-normalised (C1) version, at the same p grid | 0 | 0 (rank-preserving at top-10) |
| Query-mix control (C3) | **Deferred** (needs approval): healthy windows over-sampling NoInfo queries; evidence tags would be used only to *build* windows, never as detector input | 0 | Real nDCG drop with no fault |

## 5. Offline quality damage (never visible to detectors)

- Window damage Δ_W = mean over q ∈ W of [nDCG@10(served q) − nDCG@10(healthy q)]. This is paired, so composition-neutral. Recall@10 is computed the same way.
- Expected damage scales with exposure, about p × (−0.077), so **most low-prevalence degraded windows carry negligible damage**. At w = 40 and p = 0.05, P(both faulty queries unharmed) ≈ 0.74² ≈ 0.55.
- Two labels are always reported separately:
  1. injected label (p > 0);
  2. measured damage. This is reported continuously (association between the detector statistic and Δ_W) and, **only once a threshold τ is approved in advance**, as a binary label Δ_W ≤ −τ.
- Data isolation: detector code receives only per-query monitoring features (scores, embedding norms). Qrels, evidence tags, the nDCG > 0 subset and Δ_W are held in a separate evaluation module that runs after detector statistics are frozen to disk.

## 6. Pseudo-replication risks

- Overlapping resampled windows share queries, so windows aren't independent. A naive CI or significance test over 1,000 windows would be far too narrow.
- Sibling claims (shared relevant docs; dev has 212 groups among 323 queries) are correlated, so query-level resampling also understates variance.
- Repeated identical queries can't occur within a window (sampling without replacement) but recur across windows.
- **Uncertainty method:** a *cluster bootstrap over sibling groups*. Resample dev groups with replacement, rebuild all windows from the resampled pool, recompute AUROC/TPR/FPR; B = 1,000. Report percentile CIs from this, never from window counts.
- A disjoint-window analysis (8 windows of 40) is reported as a sanity check on the effective sample size.

## 7. Separation of data roles

| Split | Role in Exp 3 |
|---|---|
| Dev (323) | Design and develop detector statistics and window construction; report development detection results |
| Calibration (484) | **Healthy only:** reference distribution and alarm threshold at a fixed target FPR. Proposed: split calibration by sibling group into a reference half and a threshold half, so the threshold isn't fitted on the reference sample |
| Test (300) | Untouched until every choice (statistics, w, p grid, τ, threshold rule) is frozen; one final evaluation (+ 104-query no-sibling sensitivity, D3) |

Calibration needs healthy TAS-B encoding of calibration queries. The M1 condition isn't needed on calibration because thresholds are set from healthy windows only.

## 8. Simplest detector baseline and cost

- **Proposed baseline (pre-registered):**
  - **S1 mean top-1 retrieval score** of the window, compared with the healthy reference as a two-sided z-statistic using the reference mean and SD of window means.
  - Cost: zero extra model calls or latency. One float per query is already produced by retrieval; O(1) state per window.
- **Expected and informative failure:** S1 is scale-sensitive, so it should alarm on C1 (about ×0.09 scale change). The C1 false-alarm rate is a primary result, not something to tune away.
- **Optional second statistic (needs approval, must be fixed before results):**
  - **S2 relative margin** (top1 − top10) / top1. It's invariant to positive query rescaling, so C1 should not move it by construction.
  - Same zero cost.
  - Risk: picked knowing C1 exists. It must be declared with S1 now, and neither tuned afterwards.
- No shadow (healthy-encoder) comparison: it isn't assumed available in production.
- Per-query top-10 overlap is excluded because it needs a shadow run.

**Detection metrics:**
- AUROC (healthy vs window type) per prevalence and window size;
- TPR at the calibration-fixed threshold;
- C1 alarm rate;
- association with Δ_W;
- all with cluster-bootstrap CIs;
- undefined AUROC reported explicitly.

## 9. Pilot facts carried forward (dev, descriptive)

- M1: Δ nDCG@10 −0.077 (−0.100, −0.056); 84/224/15 harmed/unchanged/improved; top-1 score mean 103.6 → 95.1 (healthy SD 5.5).
- C1: quality identical, top-1 score 103.6 → 9.5. Not bitwise rank-identical beyond rank 20 because of float32 near-ties.
