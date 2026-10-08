# Experiment 7: label-only harm stage (Phase 2, development partition)

Pre-registered in `configs/phase2_label_only.json` (SHA-256 `85da352c…7eb4`, logged before any FiQA retrieval). No detector features, no models, no thresholds, no final-test access. Retrieval scores were discarded; only top-100 indices are stored (`runs_top100_indices.npz`, git-ignored). Results: `label_only_results.json`; per-query deltas: `per_query_dev.csv`.

Scripts: `scripts/prepare_phase2_label_only.py` (encodings, canary sets), `scripts/run_phase2_label_only.py` (index states, retrieval, damage, adequacy); construction tests in `tests/test_phase2_faults.py`. Canary sets: `data/splits/fiqa_phase2_canary_sets_seed70003.json` (primary unchanged + 29 sensitivity sets).

Encoding cost (M1 Pro CPU): corpus at 512 tokens 1,177 s; at 128 tokens 520 s.

## Results (development, 1,250 queries, w = 40, 31 disjoint windows)

Healthy nDCG@10 0.284 [0.265, 0.304]; **596 / 1,250 queries (48%) have healthy nDCG@10 = 0** and so cannot be harmed.

| Condition | Mean query ΔnDCG@10 | Disjoint windows harmful / non-harmful (index-side: median over 10 realisations) | Near δ |
|---|---|---|---|
| M1 p = .05 / .10 / .25 / .50 / 1.0 | full exposure −0.033 [−0.042, −0.024] | 1/30, 3/28, 8/23, 13/18, 20/11 | 0, 1, 7, 3, 8 |
| R128 f = .10 / .25 / .50 | −0.001 / −0.004 / −0.011 (realisation SD ≤ 0.003) | 0/31, 3/28, 9/22 | 1, 4, 6.5 |
| R128 f = 1.0 | −0.022 [−0.032, −0.013] | 17/14 | 5 |
| IDM f = .02 / .05 / .10 / .25 | −0.006 / −0.015 / −0.030 / −0.071 | 3/28, 10.5/20.5, 20.5/10.5, 31/0 | 3, 6, 4, 0 |
| ANN (nprobe 64, top-10 overlap 0.97) | −0.007 [−0.011, −0.003] | 3/28 | 3 |
| C0, C1 | 0 exactly | 0/31 | 0 |

**Pre-registered check deviation:** C1's top-10 was expected to be identical to H, but 2 of 1,250 queries reorder (1 changes its top-10 set) because of float32 near-ties (score gaps ≤ 9.2e-5 on scores near 95). Damage is exactly 0 for every query.

**Adequacy (provisional, pre-registered):** global PASS (3 families have a passing condition). Passing conditions: M1 p = .50 and 1.0, R128 f = 1.0, IDM f = .05 and .10. Flagged and kept: M1 p ≤ .25, R128 f ≤ .50 (f = .10 also fails the realisation rule, 2/10), IDM f = .02 (also < 30 damaged queries), IDM f = .25 (no non-harmful windows).
