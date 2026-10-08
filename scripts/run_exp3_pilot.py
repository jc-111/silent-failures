"""Experiment 3 pilot: label-free window detection on dev (pre-registered in
experiments/exp3_monitoring_design/pilot_preregistration.md).

Usage:
    .venv/bin/python scripts/run_exp3_pilot.py --tag pilot1

Stage 1 (label-free): per-query features from retrieval scores -> window z-scores, saved to disk.
Stage 2 (evaluation): loads per-query nDCG@10 and computes window damage / associations.
Sibling groups and folds come from qrels; they structure sampling and uncertainty only and are
never passed to detector functions.
"""

import argparse
import hashlib
import json
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sfrd.outputs import latest, output_path  # noqa: E402,F401

import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from sfrd.data import load_corpus  # noqa: E402
from sfrd.monitoring import (Z_CRIT_TWO_SIDED_5PCT, exposed_window_means, per_query_features,  # noqa: E402
                             reference_stats, sample_windows, window_z)
from sfrd.retrieval import exact_search  # noqa: E402

DETECTORS = ("S1", "S2")
FEATURE_KEY = {"S1": "s1", "S2": "rmargin"}


def sha256_array(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


# ---------------------------------------------------------------- design structure (uses qrels)
def sibling_groups(dev_ids, qrels):
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for q in dev_ids:
        for d in qrels[q]:
            parent[find("q" + q)] = find("d" + d)
    groups = defaultdict(list)
    for i, q in enumerate(dev_ids):
        groups[find("q" + q)].append(i)
    return sorted(groups.values(), key=lambda g: g[0])


def split_folds(groups, seed):
    rng = np.random.default_rng(seed)
    order = [groups[i] for i in rng.permutation(len(groups))]
    order.sort(key=len, reverse=True)
    folds = [[], []]
    for g in order:
        folds[0 if sum(map(len, folds[0])) <= sum(map(len, folds[1])) else 1].append(g)
    return folds


# ---------------------------------------------------------------- stage 1: label-free detectors
def detector_outputs(features, ref_idx, eval_pool, w, ks, n_windows, rng):
    """features: {condition: {feature_name: per-query array}} (scores only).
    Returns windows (indices into the global query arrays) and z[detector][condition][k]."""
    pos = sample_windows(len(eval_pool), w, n_windows, rng)
    windows = np.asarray(eval_pool)[pos]
    z = {}
    for det in DETECTORS:
        key = FEATURE_KEY[det]
        mu, sd = reference_stats(features["healthy"][key][ref_idx])
        z[det] = {}
        for cond in ("fault", "benign_control"):
            z[det][cond] = {k: window_z(exposed_window_means(windows, features["healthy"][key], features[cond][key], k),
                                        mu, sd, w) for k in ks}
    return windows, z


# ---------------------------------------------------------------- stage 2: evaluation with labels
def window_damage(windows, nd_healthy, nd_fault, k):
    mask = np.zeros(windows.shape[1], dtype=bool)
    mask[:k] = True
    return np.where(mask, nd_fault[windows] - nd_healthy[windows], 0.0).mean(axis=1)


def summarize(windows, z, ks, nd_h, nd_f, w, n_ref):
    # Revised rule (approved 2026-10-07): z_adj = z * sqrt(1/w) / sqrt(1/w + 1/n_ref)
    factor = np.sqrt(1.0 / w) / np.sqrt(1.0 / w + 1.0 / n_ref)
    out = {}
    for det in DETECTORS:
        out[det] = {}
        for cond in ("fault", "benign_control"):
            out[det][cond] = {}
            for k in ks:
                zz = z[det][cond][k]
                rec = {"mean_z": float(zz.mean()), "alarm_rate": float((np.abs(zz) > Z_CRIT_TWO_SIDED_5PCT).mean()),
                       "alarm_rate_adjusted": float((np.abs(zz * factor) > Z_CRIT_TWO_SIDED_5PCT).mean())}
                if cond == "fault" and k > 0:
                    dmg = window_damage(windows, nd_h, nd_f, k)
                    rho = spearmanr(np.abs(zz), dmg).statistic if dmg.std() > 0 else float("nan")
                    rec["spearman_absz_vs_damage"] = float(rho)
                out[det][cond][k] = rec
    dmg = {k: window_damage(windows, nd_h, nd_f, k) for k in ks}
    out["damage"] = {k: {"mean_delta_ndcg": float(dmg[k].mean()), "share_zero_damage": float((dmg[k] == 0).mean()),
                         "p10": float(np.percentile(dmg[k], 10)), "p90": float(np.percentile(dmg[k], 90))} for k in ks}
    for det in DETECTORS:
        absz = np.concatenate([np.abs(z[det]["fault"][k]) for k in ks if k > 0])
        d = np.concatenate([dmg[k] for k in ks if k > 0])
        out[det]["pooled_spearman_absz_vs_damage_p_gt_0"] = float(spearmanr(absz, d).statistic)
    return out


def merge(a, b):
    """Average two direction summaries (equal windows per direction)."""
    if isinstance(a, dict):
        return {k: merge(a[k], b[k]) for k in a}
    return (a + b) / 2


def flatten(d, prefix=()):
    if isinstance(d, dict):
        for k, v in d.items():
            yield from flatten(v, prefix + (str(k),))
    else:
        yield prefix, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp3_pilot.json")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    cfg = json.loads((ROOT / args.config).read_text())
    base = json.loads((ROOT / cfg["baseline_config"]).read_text())
    out_dir = ROOT / "experiments" / "exp3_monitoring_design" / args.tag
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = ROOT / base["data"]["data_dir"]
    split = json.loads((ROOT / base["data"]["split_file"]).read_text())
    assert hashlib.sha256((ROOT / base["data"]["split_file"]).read_bytes()).hexdigest() == base["data"]["split_sha256"]
    dev_ids = split["dev"]

    # ---- inputs (verified) --------------------------------------------------------
    run1 = json.loads((ROOT / cfg["frozen_corpus_dir"] / "manifest.json").read_text())
    corpus = np.load(ROOT / cfg["frozen_corpus_dir"] / "embeddings" / "corpus.npy")
    assert sha256_array(corpus) == run1["outputs_sha256"]["corpus_embeddings"]
    exp2 = ROOT / cfg["exp2_pilot_dir"]
    e2man = json.loads((exp2 / "manifest.json").read_text())["outputs_sha256"]
    doc_ids = sorted(load_corpus(data_dir), key=int)

    t = time.perf_counter()
    features, top_scores = {}, {}
    for role, cond in cfg["conditions"].items():
        q = np.load(exp2 / "embeddings" / f"{cond}_dev_queries.npy")
        assert sha256_array(q) == e2man[cond]["query_embeddings"], cond
        _, s = exact_search(q, corpus, doc_ids, 100)
        top_scores[role] = s
    retrieval_s = time.perf_counter() - t
    t = time.perf_counter()
    for role, s in top_scores.items():
        features[role] = per_query_features(s)
    feature_s = time.perf_counter() - t
    c1_s2_maxdiff = float(np.abs(features["benign_control"]["rmargin"] - features["healthy"]["rmargin"]).max())

    # ---- design structure (qrels used only here, for groups/folds) ----------------
    from sfrd.data import load_qrels

    train = load_qrels(data_dir, "train")
    groups = sibling_groups(dev_ids, train)
    folds = split_folds(groups, cfg["folds"]["seed"])
    fold_idx = [sorted(i for g in f for i in g) for f in folds]
    assert not set(fold_idx[0]) & set(fold_idx[1]) and len(fold_idx[0]) + len(fold_idx[1]) == len(dev_ids)
    directions = [(0, 1), (1, 0)]  # (reference fold, evaluation fold)

    # ---- stage 1: point-estimate detector outputs, saved before labels are loaded --
    point = {}
    for w in cfg["window_sizes"]:
        ks = [int(round(p * w)) for p in cfg["prevalence"]]
        for di, (rf, ef) in enumerate(directions):
            rng = np.random.default_rng(1000 * w + di)
            windows, z = detector_outputs(features, fold_idx[rf], fold_idx[ef], w, ks, cfg["windows_point_estimate"], rng)
            point[(w, di)] = (windows, z, ks)
            np.savez_compressed(out_dir / f"detector_outputs_w{w}_dir{di}.npz", windows=windows,
                                **{f"{det}_{cond}_k{k}": z[det][cond][k] for det in DETECTORS
                                   for cond in ("fault", "benign_control") for k in ks})

    # Monitoring cost: one window statistic from already-available scores
    s_one = top_scores["healthy"][:40]
    t = time.perf_counter()
    for _ in range(2000):
        f = per_query_features(s_one)
        _ = window_z([f["s1"].mean()], 100.0, 5.0, 40), window_z([f["rmargin"].mean()], 0.06, 0.03, 40)
    window_cost_us = (time.perf_counter() - t) / 2000 * 1e6

    # ---- stage 2: evaluation (labels loaded only now) -----------------------------
    import csv

    rows = {r["query_id"]: r for r in csv.DictReader(open(exp2 / "per_query_dev.csv"))}
    nd_h = np.array([float(rows[q]["baseline_ndcg@10"]) for q in dev_ids])
    nd_f = np.array([float(rows[q]["M1_mean_pooling_ndcg@10"]) for q in dev_ids])
    nd_c1 = np.array([float(rows[q]["C1_query_l2_normalised_ndcg@10"]) for q in dev_ids])
    assert np.array_equal(nd_c1, nd_h), "C1 damage is not zero"

    results = {"point": {}, "diagnostics": {}, "bootstrap_ci95": {}}
    for w in cfg["window_sizes"]:
        ks = point[(w, 0)][2]
        summ = [summarize(point[(w, di)][0], point[(w, di)][1], ks, nd_h, nd_f, w, len(fold_idx[directions[di][0]]))
                for di in range(2)]
        results["point"][f"w{w}"] = {"pooled_directions": merge(*summ), "by_direction": summ}

        diag = {}
        for di, (rf, ef) in enumerate(directions):
            windows = point[(w, di)][0]
            n_eval = len(fold_idx[ef])
            fpc = (n_eval - w) / (n_eval - 1)
            d = {"reference_queries": len(fold_idx[rf]), "eval_queries": n_eval,
                 "reference_groups": len(folds[rf]), "eval_groups": len(folds[ef]),
                 "disjoint_windows": n_eval // w}
            perm = np.random.default_rng(500 + 10 * w + di).permutation(fold_idx[ef])
            disjoint = perm[: (n_eval // w) * w].reshape(-1, w)
            for det in DETECTORS:
                key = FEATURE_KEY[det]
                h = features["healthy"][key]
                mu, sd = reference_stats(h[fold_idx[rf]])
                means = h[windows].mean(axis=1)
                iid_var = h[fold_idx[ef]].var(ddof=1) / w * fpc
                dz = window_z(h[disjoint].mean(axis=1), mu, sd, w)
                d[det] = {"variance_inflation_vs_iid": float(means.var(ddof=1) / iid_var),
                          "ref_minus_eval_mean_in_window_se": float((mu - h[fold_idx[ef]].mean()) / (sd / np.sqrt(w))),
                          "disjoint_healthy_alarms": int((np.abs(dz) > Z_CRIT_TWO_SIDED_5PCT).sum()),
                          "disjoint_windows_evaluated": int(len(dz))}
            diag[f"dir{di}"] = d
        results["diagnostics"][f"w{w}"] = diag

    # ---- cluster bootstrap over sibling groups (both folds) --------------------------
    bcfg = cfg["bootstrap"]
    brng = np.random.default_rng(bcfg["seed"])
    reps = defaultdict(list)
    t = time.perf_counter()
    for _ in range(bcfg["replicates"]):
        rs_folds = [[i for gi in brng.integers(0, len(f), len(f)) for i in f[gi]] for f in folds]
        for w in cfg["window_sizes"]:
            ks = [int(round(p * w)) for p in cfg["prevalence"]]
            summ = []
            for rf, ef in directions:
                windows, z = detector_outputs(features, np.array(rs_folds[rf]), rs_folds[ef], w, ks,
                                              bcfg["windows_per_condition"], brng)
                summ.append(summarize(windows, z, ks, nd_h, nd_f, w, len(rs_folds[rf])))
            for path, v in flatten(merge(*summ)):
                reps[(f"w{w}",) + path].append(v)
    bootstrap_s = time.perf_counter() - t
    for path, vals in reps.items():
        v = np.array(vals, dtype=float)
        v = v[~np.isnan(v)]
        node = results["bootstrap_ci95"]
        for p in path[:-1]:
            node = node.setdefault(p, {})
        node[path[-1]] = [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)] if len(v) else None
        node = results.setdefault("bootstrap_mean", {})
        for p in path[:-1]:
            node = node.setdefault(p, {})
        node[path[-1]] = round(float(v.mean()), 4) if len(v) else None
        if path[-1] in ("alarm_rate", "alarm_rate_adjusted"):
            node = results.setdefault("bootstrap_share_above_0.10", {})
            for p in path[:-1]:
                node = node.setdefault(p, {})
            node[path[-1]] = round(float((v > 0.10).mean()), 4)

    results["meta"] = {
        "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "config": cfg,
        "dev_queries": len(dev_ids), "sibling_groups": len(groups),
        "fold_sizes_queries": [len(f) for f in fold_idx], "fold_sizes_groups": [len(f) for f in folds],
        "feature_ranges": {role: {k: [float(v.min()), float(v.max())] for k, v in f.items()} for role, f in features.items()},
        "c1_vs_healthy_S2_max_abs_diff": c1_s2_maxdiff,
        "cost": {"retrieval_three_conditions_s": round(retrieval_s, 3), "features_three_conditions_s": round(feature_s, 4),
                 "window_statistic_us_per_window_w40": round(window_cost_us, 2),
                 "detector_state": "2 floats per detector (reference mean, SD) + running window sum",
                 "extra_model_calls": 0},
        "bootstrap_runtime_s": round(bootstrap_s, 1),
        "inputs_sha256": {"corpus": run1["outputs_sha256"]["corpus_embeddings"],
                          **{c: e2man[c]["query_embeddings"] for c in cfg["conditions"].values()}},
    }
    output_path(out_dir / "results.json").write_text(json.dumps(results, indent=1, default=float))
    print("done", out_dir)


if __name__ == "__main__":
    main()
