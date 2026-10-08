# Experiment 3 pilot: label-free window detection, development results

Date: 2026-10-07. **Dev only (323 queries).** Calibration and test not accessed. Design pre-registered in `pilot_preregistration.md` before any statistic was computed; no deviations.
Artifacts: `pilot1/results.json` (point estimates per direction, pooled, cluster-bootstrap CIs, diagnostics, cost, input hashes) and `pilot1/detector_outputs_w*_dir*.npz` (window indices and z-scores, written before labels were loaded). Config: `configs/exp3_pilot.json`. Tests: 44/44 pass (`tests/test_monitoring.py` adds scale-invariance, stability, z-formula, seeded sampling, nested exposure, and a check that the detector API has no label parameters).

Reproduce:

```bash
.venv/bin/python scripts/run_exp3_pilot.py --tag pilot1
```

## Structure and effective sample size

- 212 sibling groups. Folds: 162/161 queries, 106/106 groups. Cross-fitted in both directions.
- Independent healthy windows available per fold: **4 at w = 40, 8 at w = 20.** Disjoint-window healthy alarms: 0/8 (w = 40), 1/32 (w = 20, S2). That's uninformative about a 5% rate.
- Variance inflation of healthy window means vs iid: 0.93–1.04. Within-window sibling dependence is negligible for these features.
- **The dominant dependence problem is reference uncertainty, not window overlap.** The reference mean comes from about 160 queries, so its standard error is about 0.5 window-SE at w = 40. Reference-vs-evaluation mean offsets were −0.51 to +0.53 window-SE.

## Results, w = 40 (primary). Point estimate pooled over both directions [cluster-bootstrap 95% CI]

| Faulty queries k (p) | Mean ΔnDCG@10 per window | Windows with zero damage | S1 mean z | S1 alarm rate | S2 mean z | S2 alarm rate |
|---|---|---|---|---|---|---|
| 0 (0%) | 0 | 100% | 0.00 | **0.029 [0.023, 0.53]** | −0.01 | **0.055 [0.022, 0.72]** |
| 2 (5%) | −0.004 | 47% | −0.49 | 0.059 | −0.20 | 0.058 |
| 4 (10%) | −0.008 | 23% | −0.98 | 0.129 | −0.39 | 0.059 |
| 10 (25%) | −0.019 | 3% | −2.44 | 0.698 | −0.94 | 0.145 |
| 20 (50%) | −0.038 | 0% | −4.87 | 1.000 | −1.87 | 0.470 |
| 40 (100%) | −0.076 | 0% | −9.74 | 1.000 | −3.74 | 0.992 |

**C1 benign control (zero damage):**
- S1 alarm rate is **1.000 from k = 2** (z −5.4 at k = 2, −108 at k = 40).
- S2 is unchanged at every k: alarm rate 0.055, identical to healthy. The C1 vs healthy feature difference is ≤ 2.6e-6.

**Within-prevalence association**, Spearman ρ(|z|, ΔnDCG_W); negative means a larger anomaly goes with more damage:
- S1: +0.01, −0.03, −0.07, −0.12, −0.30 for k = 2…40.
- S2: +0.01, −0.02, −0.10, −0.13, −0.30.
- Pooled over p > 0: S1 −0.75, S2 −0.63. These pooled values are driven by prevalence, which moves both quantities.

w = 20 shows the same pattern (full table in `results.json`): S1 alarms 0.39 at p = .25 and 0.96 at p = .5; S2 0.09 and 0.23; C1 S1 alarm 0.97 at k = 1.

## Cost

- Zero extra model calls; detectors reuse the retrieval's own top-10 scores.
- Window statistic plus z: about 10 µs per 40-query window. State: 2 floats per detector plus a running sum.
- Cluster bootstrap (offline analysis): about 10 s.

## Interpretation and limits

- Both detectors respond to M1 exposure monotonically. S1 is about 2.6× more sensitive than S2 per unit of exposure.
- **S1 can't tell harmful from harmless change.** It alarms on every C1 window, with z-scores 10× larger than full M1 exposure.
- **S2 is immune to C1 by construction, but weaker:** below 50% exposure its alarm rate stays close to the healthy rate.
- **Neither detector ranks windows by actual damage at fixed exposure** (|ρ| ≤ 0.13 for p ≤ 50%). They detect *exposure*. Damage per window varies mostly with *which* queries are exposed, and the score features don't capture that.
- **Healthy FPR isn't reliably 5%.** The point estimate depends on the fold split (S1 direction A→B 0.053 vs B→A 0.005), and the bootstrap upper bounds reach 0.53 (S1) and 0.72 (S2). The nominal z threshold ignores reference-mean estimation error.
- Simulation limits: exposure is simulated by swapping pre-computed per-query outcomes (exact for this deterministic pipeline); one fault type; dev only. No harm AUROC is reported because no binary damage definition is approved.
