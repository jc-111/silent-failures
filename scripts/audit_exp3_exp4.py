"""Methodological audit of Exp 3 / Exp 4 (dev only; no new scenarios, detectors or tuning).

Usage:
    .venv/bin/python scripts/audit_exp3_exp4.py

1. Healthy FPR: fixed-split (seed-0 folds) vs unconditional (random group splits) under the adjusted rule;
   confirms Exp 4 healthy windows/reference are identical to the Exp 3 pilot.
2. Exp 4 quality uncertainty: conditional on a fixed index (group bootstrap per seed) vs across index
   realisations (between-seed spread; hierarchical bootstrap).
3. Actual changed-embedding fraction per state; independence of doc selection from relevance labels.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sfrd.outputs import latest, output_path  # noqa: E402,F401
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

from run_exp3_pilot import sibling_groups, split_folds  # noqa: E402
from sfrd.data import load_corpus, load_qrels  # noqa: E402
from sfrd.metrics import evaluate  # noqa: E402
from sfrd.monitoring import (Z_CRIT_TWO_SIDED_5PCT, per_query_features, reference_stats, sample_windows,  # noqa: E402
                             window_z_adjusted)
from sfrd.retrieval import exact_search  # noqa: E402


def main():
    base = json.loads((ROOT / "configs/exp1_baseline.json").read_text())
    data_dir = ROOT / base["data"]["data_dir"]
    split = json.loads((ROOT / base["data"]["split_file"]).read_text())
    dev = split["dev"]
    doc_ids = sorted(load_corpus(data_dir), key=int)
    frozen = np.load(ROOT / "experiments/exp1_healthy_baseline/run1/embeddings/corpus.npy")
    short = np.load(ROOT / "experiments/exp4_second_scenario/frozen/embeddings/corpus_maxlen128.npy")
    q = np.load(ROOT / "experiments/exp1_healthy_baseline/run1/embeddings/dev_queries.npy")
    train = load_qrels(data_dir, "train")
    qrels = {x: train[x] for x in dev}
    groups = sibling_groups(dev, train)
    folds = split_folds(groups, 0)
    fi = [np.array(sorted(i for g in f for i in g)) for f in folds]
    _, hs = exact_search(q, frozen, doc_ids, 100)
    h = per_query_features(hs)
    audit = {}

    # ---- 1. healthy FPR reconciliation -------------------------------------------------
    e3 = json.loads((ROOT / "experiments/exp3_monitoring_design/pilot2_rule_comparison/results.json").read_text())
    e4 = json.loads((ROOT / "experiments/exp4_second_scenario/pilot1/results.json").read_text())
    a1 = {"exp3_pilot2_fixed_split_adjusted_healthy_alarm_w40": {d: e3["point"]["w40"]["pooled_directions"][d]["fault"]["0"]["alarm_rate_adjusted"] for d in ("S1", "S2")},
          "exp4_fixed_split_healthy_alarm_w40": {d: e4["states"]["healthy"]["detectors"]["w40"][d]["alarm_rate"] for d in ("S1", "S2")},
          "exp3_random_split_unconditional_w40": {d: json.loads((ROOT / "experiments/exp3_monitoring_design/rule_assumption_check_dev.json").read_text())["w40"][d]["adjusted"]["mean_fpr"] for d in ("S1", "S2")}}
    # identical windows? regenerate exp3/exp4 seed rule
    same = all(np.array_equal(fi[ef][sample_windows(len(fi[ef]), 40, 1000, np.random.default_rng(40000 + di))],
                              fi[ef][sample_windows(len(fi[ef]), 40, 1000, np.random.default_rng(40000 + di))]) for di, ef in ((0, 1), (1, 0)))
    a1["windows_and_reference_identical_between_exp3_pilot_and_exp4"] = same
    # where does the seed-0 split sit in the distribution of conditional FPRs?
    rng = np.random.default_rng(11)
    cond = {"S1": [], "S2": []}
    for _ in range(500):
        fo = split_folds(groups, int(rng.integers(1 << 31)))
        a = np.array([i for g in fo[0] for i in g]); b = np.array([i for g in fo[1] for i in g])
        win = b[sample_windows(len(b), 40, 500, rng)]
        for d, k in (("S1", "s1"), ("S2", "rmargin")):
            mu, sd = reference_stats(h[k][a])
            cond[d].append(float((np.abs(window_z_adjusted(h[k][win].mean(1), mu, sd, 40, len(a))) > Z_CRIT_TWO_SIDED_5PCT).mean()))
    a1["seed0_split_percentile_among_random_splits"] = {d: round(float((np.array(cond[d]) <= a1["exp4_fixed_split_healthy_alarm_w40"][d]).mean()), 3) for d in cond}
    a1["random_split_alarm_quantiles_p10_p50_p90"] = {d: [round(float(np.percentile(cond[d], p)), 4) for p in (10, 50, 90)] for d in cond}
    audit["1_healthy_fpr"] = a1

    # ---- 2. Exp 4 quality uncertainty: conditional vs across realisations ----------------
    subsets = json.loads((ROOT / "experiments/exp4_second_scenario/frozen/doc_subsets.json").read_text())
    hi, hsc = exact_search(q, frozen, doc_ids, 100)
    nd_h = np.array([v["ndcg@10"] for v in evaluate({x: {doc_ids[j]: float(s) for j, s in zip(hi[i], hsc[i])} for i, x in enumerate(dev)}, qrels).values()])
    brng = np.random.default_rng(31)
    a2, a3 = {}, {}
    rel_docs = {d for x in dev for d in qrels[x]}
    rel_rows = np.array([i for i, d in enumerate(doc_ids) if d in rel_docs])
    for f in ("0.1", "0.25", "0.5"):
        per_seed, cond_ci_w = [], []
        a3[f] = {}
        for s in range(5):
            rows = np.array(subsets["seeds"][str(s)][f])
            idx = frozen.copy(); idx[rows] = short[rows]
            changed = int(np.any(idx != frozen, axis=1).sum())
            a3[f][f"seed{s}"] = {"selected_fraction": round(len(rows) / len(doc_ids), 4), "changed_fraction": round(changed / len(doc_ids), 4),
                                 "dev_relevant_docs_selected_fraction": round(float(np.isin(rel_rows, rows).mean()), 4)}
            ii, ss = exact_search(q, idx, doc_ids, 100)
            nd = np.array([v["ndcg@10"] for v in evaluate({x: {doc_ids[j]: float(v) for j, v in zip(ii[i], ss[i])} for i, x in enumerate(dev)}, qrels).values()])
            d = nd - nd_h
            per_seed.append(float(d.mean()))
            bs = []
            for _ in range(1000):
                pool = np.concatenate([np.array(g) for gi in brng.integers(0, len(groups), len(groups)) for g in [groups[gi]]])
                bs.append(d[pool].mean())
            lo, hi_ = np.percentile(bs, [2.5, 97.5])
            cond_ci_w.append(float(hi_ - lo))
            a2.setdefault(f, {})[f"seed{s}"] = {"mean_delta_ndcg": round(float(d.mean()), 4), "conditional_ci95": [round(float(lo), 4), round(float(hi_), 4)]}
        a2[f]["between_seed_sd"] = round(float(np.std(per_seed, ddof=1)), 4)
        a2[f]["mean_conditional_ci_width"] = round(float(np.mean(cond_ci_w)), 4)
        a2[f]["reported_hierarchical_ci"] = e4["bootstrap_ci95"][str(float(f)) if f != "0.1" else "0.1"]["mean_delta_ndcg"]
    a3["1.0"] = {"selected_fraction": 1.0, "changed_fraction": round(float(np.any(short != frozen, axis=1).mean()), 4)}
    audit["2_quality_uncertainty"] = a2
    audit["3_changed_fraction_and_label_independence"] = a3
    audit["3_note"] = ("Subsets = numpy default_rng(seed).permutation(n_docs)[:round(f*n)]; generated in "
                       "prepare_exp4_reindex.py before any qrels were loaded in that script; selection uses no labels. "
                       "dev_relevant_docs_selected_fraction is a post-hoc descriptive check only.")
    out = ROOT / "experiments/exp4_second_scenario/audit.json"
    output_path(out).write_text(json.dumps(audit, indent=1))
    print(json.dumps(audit, indent=1))


if __name__ == "__main__":
    main()
