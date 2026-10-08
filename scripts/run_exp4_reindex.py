"""Experiment 4 pilot: partial re-index at 128 tokens, dev only, frozen S1/S2 detectors.

Usage:
    .venv/bin/python scripts/run_exp4_reindex.py --tag pilot1

Index states: healthy (f=0, frozen), unchanged-settings control, f in {.10,.25,.50} x 5 nested seeds,
f=1.0. Queries are the frozen healthy dev embeddings in every state.
Detector stage uses only retrieval scores; quality labels are joined afterwards.
"""

import argparse
import csv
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
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from run_exp3_pilot import sibling_groups, split_folds  # noqa: E402
from sfrd.data import load_corpus, load_qrels, load_query_evidence  # noqa: E402
from sfrd.metrics import evaluate  # noqa: E402
from sfrd.monitoring import (Z_CRIT_TWO_SIDED_5PCT, per_query_features, reference_stats, sample_windows,  # noqa: E402
                             window_z_adjusted)
from sfrd.retrieval import exact_search  # noqa: E402

KEYS = {"S1": "s1", "S2": "rmargin"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha_arr(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    cfg_path = ROOT / "configs/exp4_reindex_pilot.json"
    assert sha(cfg_path) == "cd747f52c0687dcdfe329808529dfd55620e53d50cf7762399d2e11465b84079", "frozen config changed"
    cfg = json.loads(cfg_path.read_text())
    base = json.loads((ROOT / cfg["baseline_config"]).read_text())
    assert sha(ROOT / cfg["detectors_frozen"]["rule_config"]) == cfg["detectors_frozen"]["rule_config_sha256"]
    assert sha(ROOT / "sfrd/monitoring.py") == cfg["detectors_frozen"]["monitoring_py_sha256"]
    assert sha(ROOT / cfg["doc_subsets"]) == cfg["doc_subsets_sha256"]
    out = ROOT / "experiments/exp4_second_scenario" / args.tag
    out.mkdir(parents=True, exist_ok=True)
    data_dir = ROOT / base["data"]["data_dir"]

    run1 = json.loads((ROOT / "experiments/exp1_healthy_baseline/run1/manifest.json").read_text())
    frozen = np.load(ROOT / cfg["frozen_corpus"])
    q = np.load(ROOT / cfg["frozen_dev_queries"])
    assert sha_arr(frozen) == run1["outputs_sha256"]["corpus_embeddings"]
    assert sha_arr(q) == run1["outputs_sha256"]["dev_query_embeddings"]
    short = np.load(ROOT / cfg["short_corpus"])
    control = np.load(ROOT / cfg["control_corpus"])
    assert sha_arr(short) == cfg["short_corpus_sha256"] and sha_arr(control) == cfg["control_corpus_sha256"]
    subsets = json.loads((ROOT / cfg["doc_subsets"]).read_text())
    doc_ids = sorted(load_corpus(data_dir), key=int)
    dev = json.loads((ROOT / base["data"]["split_file"]).read_text())["dev"]

    # ---- index states ---------------------------------------------------------
    states = {"healthy": (0.0, None, frozen), "control_unchanged": (None, 0, control)}
    for s in cfg["seeds"]:
        for f in (0.10, 0.25, 0.50):
            rows = np.array(subsets["seeds"][str(s)][str(f)])
            idx = frozen.copy()
            idx[rows] = short[rows]
            changed = np.flatnonzero(np.any(idx != frozen, axis=1))
            assert set(changed) <= set(rows.tolist()), "unselected document embedding changed"
            states[f"f{f}_seed{s}"] = (f, s, idx)
    states["f1.0"] = (1.0, None, short)

    # ---- stage 1: retrieval + label-free features ---------------------------------
    t_ret = {}
    top, feats = {}, {}
    for name, (_, _, emb) in states.items():
        t = time.perf_counter()
        top[name] = exact_search(q, emb, doc_ids, 100)
        t_ret[name] = time.perf_counter() - t
        feats[name] = per_query_features(top[name][1])
    np.savez_compressed(out / "detector_features.npz", **{f"{n}_{k}": v for n in feats for k, v in feats[n].items()})

    # ---- stage 2: quality (labels) ----------------------------------------------
    train = load_qrels(data_dir, "train")
    qrels = {x: train[x] for x in dev}
    pq = {}
    for name, (idx, sc) in top.items():
        run = {x: {doc_ids[j]: float(v) for j, v in zip(idx[i], sc[i])} for i, x in enumerate(dev)}
        e = evaluate(run, qrels)
        pq[name] = {m: np.array([e[x][m] for x in dev]) for m in ("ndcg@10", "recall@10")}
    base_csv = {r["query_id"]: float(r["ndcg@10"]) for r in csv.DictReader(open(ROOT / "experiments/exp1_healthy_baseline/run1/per_query_dev.csv"))}
    assert np.allclose(pq["healthy"]["ndcg@10"], [base_csv[x] for x in dev], atol=1e-6)
    d_nd = {n: pq[n]["ndcg@10"] - pq["healthy"]["ndcg@10"] for n in states}
    d_rc = {n: pq[n]["recall@10"] - pq["healthy"]["recall@10"] for n in states}

    evidence = load_query_evidence(data_dir)
    ev = np.array(["noinfo" if not (evidence[x] & set(qrels[x])) else "evidence" if evidence[x] >= set(qrels[x]) else "mixed" for x in dev])
    subset = set(json.loads((ROOT / "data/splits/eval_only/dev_baseline_ndcg10_gt0.json").read_text())["query_ids"])
    in_sub = np.array([x in subset for x in dev])

    groups = sibling_groups(dev, train)
    folds = split_folds(groups, cfg["folds"]["seed"])
    fold_idx = [np.array(sorted(i for g in fo for i in g)) for fo in folds]
    directions = [(0, 1), (1, 0)]

    def quality(name):
        dn, dr = d_nd[name], d_rc[name]
        return {"mean_delta_ndcg": float(dn.mean()), "mean_delta_recall": float(dr.mean()),
                "harmed": int((dn < -1e-12).sum()), "unchanged": int((np.abs(dn) <= 1e-12).sum()), "improved": int((dn > 1e-12).sum()),
                "evidence": float(dn[ev == "evidence"].mean()), "noinfo": float(dn[ev == "noinfo"].mean()),
                "mixed": float(dn[ev == "mixed"].mean()), "ndcg_gt0_subset": float(dn[in_sub].mean())}

    def detector(name, w, n_windows, rng_for, folds_override=None):
        """Alarm rate, mean z_adj, window damage and within-state Spearman, pooled over both directions."""
        fi = folds_override or fold_idx
        res = defaultdict(list)
        for di, (rf, ef) in enumerate(directions):
            rng = rng_for(di)
            win = fi[ef][sample_windows(len(fi[ef]), w, n_windows, rng)]
            dmg = d_nd[name][win].mean(1)
            res["damage"].append(dmg)
            for det, key in KEYS.items():
                mu, sd = reference_stats(feats["healthy"][key][fi[rf]])
                z = window_z_adjusted(feats[name][key][win].mean(1), mu, sd, w, len(fi[rf]))
                res[det].append(z)
        dmg = np.concatenate(res["damage"])
        o = {"mean_window_damage": float(dmg.mean())}
        for det in KEYS:
            z = np.concatenate(res[det])
            o[det] = {"mean_z_adj": float(z.mean()), "alarm_rate": float((np.abs(z) > Z_CRIT_TWO_SIDED_5PCT).mean())}
            o[det]["spearman_absz_vs_damage"] = float(spearmanr(np.abs(z), dmg).statistic) if dmg.std() > 0 else None
        return o

    results = {"states": {}, "by_severity": {}, "bootstrap_ci95": {}}
    for name, (f, s, _) in states.items():
        results["states"][name] = {"f": f, "seed": s, "quality": quality(name), "retrieval_s": round(t_ret[name], 3),
                                   "detectors": {f"w{w}": detector(name, w, cfg["windows_point_estimate"],
                                                                   lambda di, w=w: np.random.default_rng(1000 * w + di))
                                                 for w in cfg["window_sizes"]}}
    # severity-level means over seeds (point)
    sev_states = {0.0: ["healthy"], 0.10: [f"f0.1_seed{s}" for s in cfg["seeds"]], 0.25: [f"f0.25_seed{s}" for s in cfg["seeds"]],
                  0.50: [f"f0.5_seed{s}" for s in cfg["seeds"]], 1.0: ["f1.0"], "control": ["control_unchanged"]}
    for f, names in sev_states.items():
        Q = [results["states"][n]["quality"] for n in names]
        entry = {"n_states": len(names),
                 "quality_mean_over_seeds": {k: float(np.mean([x[k] for x in Q])) for k in Q[0]},
                 "quality_range_over_seeds": {k: [float(min(x[k] for x in Q)), float(max(x[k] for x in Q))] for k in ("mean_delta_ndcg", "harmed", "improved")}}
        for w in cfg["window_sizes"]:
            D = [results["states"][n]["detectors"][f"w{w}"] for n in names]
            entry[f"w{w}"] = {"mean_window_damage": float(np.mean([d["mean_window_damage"] for d in D]))}
            for det in KEYS:
                entry[f"w{w}"][det] = {k: float(np.mean([d[det][k] for d in D if d[det][k] is not None])) if any(d[det][k] is not None for d in D) else None
                                       for k in ("mean_z_adj", "alarm_rate", "spearman_absz_vs_damage")}
                entry[f"w{w}"][det]["alarm_rate_range_over_seeds"] = [min(d[det]["alarm_rate"] for d in D), max(d[det]["alarm_rate"] for d in D)]
        results["by_severity"][str(f)] = entry

    # across-state association (17 degraded/healthy states, descriptive; states share queries and docs)
    names = [n for n in states if n != "control_unchanged"]
    for w in cfg["window_sizes"]:
        dm = [results["states"][n]["quality"]["mean_delta_ndcg"] for n in names]
        results.setdefault("across_states_spearman", {})[f"w{w}"] = {
            det: float(spearmanr([results["states"][n]["detectors"][f"w{w}"][det]["mean_z_adj"] for n in names], dm).statistic) for det in KEYS}

    # ---- hierarchical bootstrap: sibling groups (both folds) x doc-subset seeds ----------------------
    b = cfg["bootstrap"]
    rng = np.random.default_rng(b["seed"])
    reps = defaultdict(list)
    for _ in range(b["replicates"]):
        rf = [np.array([i for gi in rng.integers(0, len(fo), len(fo)) for i in fo[gi]]) for fo in folds]
        pool = np.concatenate(rf)
        for f, nm in sev_states.items():
            chosen = [nm[i] for i in rng.integers(0, len(nm), len(nm))]
            reps[(str(f), "mean_delta_ndcg")].append(np.mean([d_nd[n][pool].mean() for n in chosen]))
            reps[(str(f), "mean_delta_recall")].append(np.mean([d_rc[n][pool].mean() for n in chosen]))
            for w in cfg["window_sizes"]:
                D = [detector(n, w, b["windows_per_state"], lambda di: rng, folds_override=rf) for n in chosen]
                for det in KEYS:
                    reps[(str(f), f"w{w}", det, "alarm_rate")].append(np.mean([d[det]["alarm_rate"] for d in D]))
                    reps[(str(f), f"w{w}", det, "mean_z_adj")].append(np.mean([d[det]["mean_z_adj"] for d in D]))
    for path, v in reps.items():
        node = results["bootstrap_ci95"]
        for p in path[:-1]:
            node = node.setdefault(p, {})
        node[path[-1]] = [round(float(np.percentile(v, 2.5)), 4), round(float(np.percentile(v, 97.5)), 4)]

    # ---- cost -------------------------------------------------------------------------
    prep = json.loads((ROOT / "experiments/exp4_second_scenario/frozen/preparation_report.json").read_text())
    s40 = top["f1.0"][1][:40]
    t = time.perf_counter()
    for _ in range(2000):
        ff = per_query_features(s40)
        window_z_adjusted([ff["s1"].mean()], 100.0, 5.0, 40, 160), window_z_adjusted([ff["rmargin"].mean()], 0.06, 0.03, 40, 160)
    results["cost"] = {"scenario_construction_s": prep["construction_cost_s"],
                       "retrieval_per_state_s_mean": round(float(np.mean(list(t_ret.values()))), 3),
                       "detector_overhead_us_per_40q_window": round((time.perf_counter() - t) / 2000 * 1e6, 2),
                       "detector_extra_model_calls": 0}
    results["meta"] = {"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "config_sha256": sha(cfg_path),
                       "selected_vs_changed": prep["selected_vs_changed_fraction"], "f1.0_changed": prep["f1.0"],
                       "control_check": prep["control_unchanged_settings_seed0_f0.5"]}
    output_path(out / "results.json").write_text(json.dumps(results, indent=1))
    print("done")


if __name__ == "__main__":
    main()
