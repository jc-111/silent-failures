"""Check the assumptions behind z_adj = (T - mu_ref) / (sd * sqrt(1/w + 1/n_ref)) on dev, healthy only.

Usage:
    .venv/bin/python scripts/exp3_rule_assumptions.py

Repeats random group-separated reference/evaluation splits of the dev queries and measures, using
label-free healthy features only:
  - unconditional healthy alarm rate (averaged over splits) for the original and adjusted rules,
  - its spread across splits (conditional FPR given one reference sample),
  - design effect of the reference-minus-evaluation mean difference (sibling-group dependence),
  - normality of healthy window means (skewness / excess kurtosis).
Groups (shared relevant docs) structure the splits only; no quality labels are read.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sfrd.outputs import latest, output_path  # noqa: E402,F401

import numpy as np  # noqa: E402
from scipy.stats import kurtosis, skew  # noqa: E402

from sfrd.data import load_corpus, load_qrels  # noqa: E402
from sfrd.monitoring import (Z_CRIT_TWO_SIDED_5PCT, per_query_features, reference_stats, sample_windows,  # noqa: E402
                             window_z, window_z_adjusted)
from sfrd.retrieval import exact_search  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from run_exp3_pilot import sibling_groups, split_folds  # noqa: E402

N_SPLITS, N_WINDOWS, SEED = 500, 500, 11


def main():
    base = json.loads((ROOT / "configs/exp1_baseline.json").read_text())
    data_dir = ROOT / base["data"]["data_dir"]
    dev = json.loads((ROOT / base["data"]["split_file"]).read_text())["dev"]
    corpus = np.load(ROOT / "experiments/exp1_healthy_baseline/run1/embeddings/corpus.npy")
    q = np.load(ROOT / "experiments/exp1_healthy_baseline/run1/embeddings/dev_queries.npy")
    _, s = exact_search(q, corpus, sorted(load_corpus(data_dir), key=int), 100)
    feats = per_query_features(s)
    groups = sibling_groups(dev, load_qrels(data_dir, "train"))

    out = {"n_splits": N_SPLITS, "windows_per_split": N_WINDOWS, "seed": SEED}
    rng = np.random.default_rng(SEED)
    splits = [split_folds(groups, int(rng.integers(1 << 31))) for _ in range(N_SPLITS)]
    for w in (40, 20):
        res = {}
        for det, key in (("S1", "s1"), ("S2", "rmargin")):
            x = feats[key]
            fpr_o, fpr_a, diffs, iid_var = [], [], [], []
            means_all = []
            for folds in splits:
                ref = np.array([i for g in folds[0] for i in g])
                ev = np.array([i for g in folds[1] for i in g])
                mu, sd = reference_stats(x[ref])
                win = ev[sample_windows(len(ev), w, N_WINDOWS, rng)]
                m = x[win].mean(axis=1)
                means_all.append(m[:20])
                fpr_o.append(float((np.abs(window_z(m, mu, sd, w)) > Z_CRIT_TWO_SIDED_5PCT).mean()))
                fpr_a.append(float((np.abs(window_z_adjusted(m, mu, sd, w, len(ref))) > Z_CRIT_TWO_SIDED_5PCT).mean()))
                diffs.append(mu - x[ev].mean())
                iid_var.append(x.var(ddof=1) * (1 / len(ref) + 1 / len(ev)))
            fo, fa = np.array(fpr_o), np.array(fpr_a)
            m = np.concatenate(means_all)
            res[det] = {
                "original": {"mean_fpr": round(fo.mean(), 4), "p10_p90_fpr": [round(np.percentile(fo, 10), 4), round(np.percentile(fo, 90), 4)],
                             "share_splits_fpr_gt_0.10": round(float((fo > 0.10).mean()), 4)},
                "adjusted": {"mean_fpr": round(fa.mean(), 4), "p10_p90_fpr": [round(np.percentile(fa, 10), 4), round(np.percentile(fa, 90), 4)],
                             "share_splits_fpr_gt_0.10": round(float((fa > 0.10).mean()), 4)},
                "design_effect_ref_minus_eval_mean": round(float(np.var(diffs, ddof=1) / np.mean(iid_var)), 3),
                "window_mean_skew": round(float(skew(m)), 3), "window_mean_excess_kurtosis": round(float(kurtosis(m)), 3),
                "per_query_skew": round(float(skew(x)), 3),
            }
        out[f"w{w}"] = res
    path = ROOT / "experiments/exp3_monitoring_design/rule_assumption_check_dev.json"
    output_path(path).write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
