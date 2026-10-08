# Experiment 2: Controlled Retrieval Degradation (embedding mismatch), design proposal

Date: 2026-10-07. Status: **PROPOSAL, PENDING APPROVAL.** Nothing implemented or run.
Builds on: frozen healthy reference `experiments/exp1_healthy_baseline/run1` (TAS-B, dev n = 323) and reporting decisions R1–R5.

---

## 1. Realistic embedding-migration failure mechanisms

| Mechanism | How it happens in practice | Silent? | Needs a new model? |
|---|---|---|---|
| **M1. Encoder config drift (query side)** | The query service loads the same checkpoint through a different code path: generic mean pooling instead of the model's CLS pooling, an added normalisation step, a different max length. Common when a model is re-wrapped outside its original library. | Yes: same dimension, plausible scores | **No** |
| M2. Encoder config drift (index side) | A re-index job uses a different pooling or length setting than the original index. | Yes | No |
| **M3. Model version skew** | The index is re-embedded with model B while queries still use model A, or the other way round (staged rollout, partial deploy). | Only if dimensions match | **Yes** |
| M4. Partial index migration | A backfill re-embeds only part of the corpus with model B; the index is mixed. | Only if dimensions match | Yes |
| M5. Dimension-incompatible swap (e.g. 768 → 384) | Shape error on the first query. | **No: fails loudly** | Yes |

M5 is out of scope because it isn't a *silent* failure.

**Dimension and space compatibility**
- TAS-B (CLS, 768-d, dot product) vs **TAS-B mean-pooled** (768-d): same hidden states, so the space is partially compatible. The quality effect is unknown and has to be measured.
- TAS-B vs `msmarco-distilbert-base-v4`: 768-d, mean pooling, Apache-2.0. Separately trained, so the spaces are expected to be **incompatible** and cross-model retrieval is likely close to random. This hasn't been measured.
- `e5-base-v2` is also 768-d; the same expectation applies.
- Dimension compatibility is exactly what makes M3 and M4 *silent*. It doesn't imply the spaces are compatible.

## 2. Recommended scenario (simplest valid experiment)

**Primary scenario: M1, query-side pooling mismatch.** Dev queries are encoded with the *approved TAS-B checkpoint* using attention-masked **mean pooling** instead of CLS pooling. Everything else is held fixed: the corpus index (frozen run1 embeddings, untouched), tokenizer, 512 limit, unnormalised dot product, top-100, tie rule and metrics.

Why this one:
- No new model and no new dependency. The `sentence_transformers.models.Pooling` module is already installed.
- **Exactly one variable changes** (query pooling), and it's a realistic, documented class of integration bug.
- It's cheap: about 1 s to re-encode 323 queries; the corpus isn't re-encoded.
- The outcome isn't predetermined. Mean-pooled TAS-B may keep much of its quality, and if it does, that's a valid finding (per the rules, it isn't silently made more severe).

**Deferred (needs approval of a second model): M3 version skew** with `msmarco-distilbert-base-v4`. This is the canonical "migration" case, but it is likely catastrophic per query. It's worth running only after M1 shows whether subtle mismatches are measurable.

## 3. Severity design

The mismatch is binary per query, so severity is controlled by **prevalence**: the fraction *p* of queries in a monitoring window served by the mismatched encoder. This matches a partial rollout or one bad replica behind a load balancer.

- Grid (pre-registered): **p ∈ {0, 0.05, 0.10, 0.25, 0.50, 1.0}**.
- Experiment 2 itself only needs **two per-query conditions on dev**: healthy (frozen run1) and fully mismatched (p = 1).
- Any window at prevalence *p* is then a sample of queries where a random *p*-fraction take their mismatched outcome. Window construction is deferred to the detector experiment, once the monitoring unit is approved.
- The per-query mechanism is identical at every severity. Only prevalence changes, so severity isn't confounded with mechanism.
- Not proposed: interpolating embeddings (α-mixing). It gives continuous severity but has no real-world counterpart.

## 4. Controls

| Control | Construction | Expected quality change | What it tests |
|---|---|---|---|
| **C0 Healthy repeat** | Re-encode dev queries with the approved config | **None (bitwise)** | Pipeline determinism; any "difference" is a bug |
| **C1 Benign rescale (null)** | Scale each query embedding by a positive constant (e.g. L2-normalise queries only) | **None: rankings unchanged by construction** (per-query positive scaling keeps dot-product order), but scores change scale | Separates *distribution change* from *quality damage*. A detector that fires on C1 is detecting an artefact, not harm |
| **C2 Near-null numeric drift** | Query encoding in fp16, cast back to fp32 | Expected about 0; measured | Sensitivity floor: tiny real perturbation |
| **C3 Query-mix shift (no fault)** | Healthy encoder; windows over-sampling NoInfo queries | Real nDCG drop with **no system fault** | A quality drop caused by the workload, not the system. Defined now, used in the detector experiment |

C1 matters most. Pooling changes almost certainly change the **norm** of query vectors and therefore the score scale. Without C1, a score-statistic detector could "succeed" on M1 purely through the scale shift.

## 5. Comparison against the frozen healthy baseline

- **Paired per query** on the same 323 dev queries: Δ_q = nDCG@10(mismatch) − nDCG@10(run1); the same for Recall@10.
- Report:
  - mean Δ with a paired bootstrap 95% CI (10,000 resamples, seed 0);
  - the number of queries harmed, unchanged and improved;
  - top-10 overlap with run1 (a label-free diagnostic);
  - all of this for R1 (all queries), R2 (evidence / NoInfo / mixed) and R3 (frozen nDCG > 0 subset, n = 261), with sizes.
- **Injected vs measured labels kept separate:** the injected label is "condition = M1". The measured label is the quality change.
- Whether a condition counts as "meaningful degradation" needs a pre-registered threshold (decision D-3 below).

## 6. Signals available to a label-free detector (inventory only; nothing run)

- Query embeddings: norm, per-dimension statistics, distance to a reference set.
- Retrieval scores: top-1, top-10 mean, top-1 − top-2 margin, spread of the top-100 scores.
- Retrieved IDs: doc-frequency concentration (hubness), overlap with a reference.
- Latency.
- **Not available:** qrels, evidence/NoInfo tags, the nDCG > 0 subset (R5).
- *Shadow comparison against a healthy encoder* is label-free but needs a second encoder in production. It's an operational-cost design choice, so flag it, not assume it.

## 7. Confounders and failure cases

1. **Scale artefact.** Mean pooling changes query norms, so score shifts may be detectable regardless of harm. Mitigated by C1 and by reporting score-scale changes explicitly.
2. **Floor effect.** 62 dev queries already score 0 and can't degrade. Handled by R3 and by reporting the full population.
3. **No measurable damage.** M1 may barely hurt quality. If so, record it as a finding and propose M3 as a separate, approved step. Don't intensify M1.
4. **Improvement.** Mean pooling could *help* some queries (Δ > 0). Report the harmed/improved split; the mean alone can hide this.
5. **Window composition.** NoInfo share varies between windows and shifts nDCG without any fault (C3). Detector experiments must stratify or control for it.
6. **Truncation.** It's unchanged on the query side (max 79 tokens), so there's no interaction in M1. It would matter for the index-side variants (M2/M4).
7. **Reuse of dev.** Scenario design and damage measurement both use dev, which is approved for this. Calibration and test are untouched. The severity grid and damage threshold must be fixed *before* any detector is evaluated.
8. **Implementation.** Mean pooling must exclude padding (attention mask). Unit-test it against a manual masked mean.

## 8. Cost

- Encoding dev queries for M1, C0, C1 and C2: a few seconds each.
- Exact search: about 0.1 s per condition.
- No corpus re-encoding.
- Total: well under 5 minutes on the existing CPU setup.
