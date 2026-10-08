"""Healthy-only calibration feasibility check for the frozen Exp 3 alarm rule.

Usage:
    HF_HOME=.hf_cache HF_HUB_OFFLINE=1 .venv/bin/python scripts/run_exp3_calibration_check.py

Follows experiments/exp3_monitoring_design/calibration_check_predeclaration.md exactly.
Encodes calibration queries with the approved healthy config only; computes no quality metrics;
never touches test queries. Qrels are read solely to form sibling groups for separation.
"""

import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sfrd.outputs import latest, output_path  # noqa: E402,F401
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from scipy.stats import beta  # noqa: E402

from run_exp3_pilot import sibling_groups, split_folds  # noqa: E402
from sfrd.data import load_corpus, load_qrels, load_queries  # noqa: E402
from sfrd.encoding import encode, load_tasb  # noqa: E402
from sfrd.monitoring import (Z_CRIT_TWO_SIDED_5PCT, per_query_features, reference_stats, sample_windows,  # noqa: E402
                             window_z_adjusted)
from sfrd.retrieval import exact_search  # noqa: E402

FROZEN = {"configs/exp3_calibration_check.json": "7eba8520203138896e2a6099337f9b21c8ee7c0a7b2e7a3e13f36367f8d513fa",
          "sfrd/monitoring.py": "4031ae6558d9dbddd44601aaced0dda7094a5833a9f524e2f6455a6b6a939fd5"}
KEYS = {"S1": "s1", "S2": "rmargin"}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def clopper_pearson(x, n, alpha=0.05):
    lo = 0.0 if x == 0 else float(beta.ppf(alpha / 2, x, n - x + 1))
    hi = 1.0 if x == n else float(beta.ppf(1 - alpha / 2, x + 1, n - x))
    return [round(lo, 4), round(hi, 4)]


def main():
    for p, h in FROZEN.items():
        assert sha(ROOT / p) == h, f"frozen file changed: {p}"
    cfg = json.loads((ROOT / "configs/exp3_calibration_check.json").read_text())
    base = json.loads((ROOT / cfg["baseline_config"]).read_text())
    data_dir = ROOT / base["data"]["data_dir"]
    assert sha(ROOT / base["data"]["split_file"]) == base["data"]["split_sha256"]
    split = json.loads((ROOT / base["data"]["split_file"]).read_text())
    cal = split["calibration"]
    test_ids = set(load_qrels(data_dir, "test"))
    assert len(cal) == 484 and not set(cal) & test_ids and not set(cal) & set(split["dev"])
    out_dir = ROOT / "experiments/exp3_monitoring_design/calibration_check"
    (out_dir / "embeddings").mkdir(parents=True, exist_ok=True)

    # ---- healthy encoding + retrieval (frozen corpus) ---------------------------------
    m = base["model"]
    snap = Path(snapshot_download(m["name"], revision=m["revision"], local_files_only=True, allow_patterns=list(m["sha256"])))
    assert all(sha(snap / f) == h for f, h in m["sha256"].items())
    run1 = json.loads((ROOT / cfg["frozen_corpus_dir"] / "manifest.json").read_text())
    corpus = np.load(ROOT / cfg["frozen_corpus_dir"] / "embeddings/corpus.npy")
    assert hashlib.sha256(corpus.tobytes()).hexdigest() == run1["outputs_sha256"]["corpus_embeddings"]
    queries = load_queries(data_dir)
    t = time.perf_counter()
    q = encode(load_tasb(m, "cls"), [queries[x] for x in cal], base["encoding"]["batch_size"])
    enc_s = time.perf_counter() - t
    np.save(out_dir / "embeddings/calibration_queries_healthy.npy", q)
    _, s = exact_search(q, corpus, sorted(load_corpus(data_dir), key=int), 100)
    feats = per_query_features(s)

    # dev healthy features, for a descriptive transfer comparison
    dq = np.load(ROOT / cfg["frozen_corpus_dir"] / "embeddings/dev_queries.npy")
    _, ds = exact_search(dq, corpus, sorted(load_corpus(data_dir), key=int), 100)
    dfeats = per_query_features(ds)

    groups = sibling_groups(cal, load_qrels(data_dir, "train"))
    halves = split_folds(groups, cfg["halves"]["seed"])
    idx = [np.array(sorted(i for g in h for i in g)) for h in halves]

    res = {"n_calibration": len(cal), "n_groups": len(groups),
           "halves_queries": [len(i) for i in idx], "halves_groups": [len(h) for h in halves],
           "feature_mean_sd": {d: {"calibration": [round(float(feats[k].mean()), 5), round(float(feats[k].std(ddof=1)), 5)],
                                   "dev": [round(float(dfeats[k].mean()), 5), round(float(dfeats[k].std(ddof=1)), 5)]}
                               for d, k in KEYS.items()},
           "directions": {}, "random_splits": {}}
    brng = np.random.default_rng(cfg["group_bootstrap_for_empirical_quantile"]["seed"])
    for w in cfg["window_sizes"]:
        for di, (rf, tf) in enumerate([(0, 1), (1, 0)]):
            ref, thr = idx[rf], idx[tf]
            perm = np.random.default_rng(500 + 10 * w + di).permutation(thr)
            disjoint = perm[: (len(thr) // w) * w].reshape(-1, w)
            win = thr[sample_windows(len(thr), w, cfg["overlapping_windows"], np.random.default_rng(1000 * w + di))]
            d = {"n_ref": len(ref), "n_threshold_half": len(thr)}
            for det, key in KEYS.items():
                x = feats[key]
                mu, sd = reference_stats(x[ref])
                zd = window_z_adjusted(x[disjoint].mean(1), mu, sd, w, len(ref))
                zo = window_z_adjusted(x[win].mean(1), mu, sd, w, len(ref))
                q95 = []
                for _ in range(cfg["group_bootstrap_for_empirical_quantile"]["replicates"]):
                    rr = np.array([i for gi in brng.integers(0, len(halves[rf]), len(halves[rf])) for i in halves[rf][gi]])
                    tt = np.array([i for gi in brng.integers(0, len(halves[tf]), len(halves[tf])) for i in halves[tf][gi]])
                    m2, s2 = reference_stats(x[rr])
                    ww = tt[sample_windows(len(tt), w, 300, brng)]
                    q95.append(np.percentile(np.abs(window_z_adjusted(x[ww].mean(1), m2, s2, w, len(rr))), 95))
                n_alarm = int((np.abs(zd) > Z_CRIT_TWO_SIDED_5PCT).sum())
                d[det] = {"disjoint_windows": int(len(zd)), "disjoint_alarms": n_alarm,
                          "disjoint_alarm_rate_exact_ci95": clopper_pearson(n_alarm, len(zd)),
                          "disjoint_z_adj": [round(float(v), 3) for v in zd],
                          "overlapping_alarm_rate_descriptive": round(float((np.abs(zo) > Z_CRIT_TWO_SIDED_5PCT).mean()), 4),
                          "ref_minus_threshold_mean_in_adj_se": round(float((mu - x[thr].mean()) / (sd * np.sqrt(1 / w + 1 / len(ref)))), 3),
                          "empirical_q95_abs_z_adj_not_adopted": round(float(np.percentile(np.abs(zo), 95)), 3),
                          "empirical_q95_group_bootstrap_ci95": [round(float(np.percentile(q95, 2.5)), 3), round(float(np.percentile(q95, 97.5)), 3)]}
            res["directions"][f"w{w}_dir{di}"] = d

        rs = cfg["random_split_repeats"]
        rng = np.random.default_rng(rs["seed"] + w)
        rsplit = {}
        for det, key in KEYS.items():
            x = feats[key]
            fprs, diffs, iidv = [], [], []
            for _ in range(rs["n"]):
                hv = split_folds(groups, int(rng.integers(1 << 31)))
                a = np.array([i for g in hv[0] for i in g])
                b = np.array([i for g in hv[1] for i in g])
                mu, sd = reference_stats(x[a])
                ww = b[sample_windows(len(b), w, rs["windows_per_split"], rng)]
                fprs.append(float((np.abs(window_z_adjusted(x[ww].mean(1), mu, sd, w, len(a))) > Z_CRIT_TWO_SIDED_5PCT).mean()))
                diffs.append(mu - x[b].mean())
                iidv.append(x.var(ddof=1) * (1 / len(a) + 1 / len(b)))
            f = np.array(fprs)
            rsplit[det] = {"mean_alarm_rate": round(float(f.mean()), 4),
                           "p10_p90": [round(float(np.percentile(f, 10)), 4), round(float(np.percentile(f, 90)), 4)],
                           "share_splits_above_0.10": round(float((f > 0.10).mean()), 4),
                           "design_effect_half_mean_difference": round(float(np.var(diffs, ddof=1) / np.mean(iidv)), 3)}
        res["random_splits"][f"w{w}"] = rsplit

    res["meta"] = {"utc": datetime.now(timezone.utc).isoformat(timespec="seconds"), "frozen_files_sha256": FROZEN,
                   "calibration_query_embeddings_sha256": hashlib.sha256(q.tobytes()).hexdigest(),
                   "calibration_encode_s": round(enc_s, 2), "quality_metrics_computed": False, "test_accessed": False}
    output_path(out_dir / "results.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k != "directions"}, indent=1))
    for k, v in res["directions"].items():
        print(k, {det: {kk: v[det][kk] for kk in ("disjoint_windows", "disjoint_alarms", "disjoint_alarm_rate_exact_ci95",
                                                   "overlapping_alarm_rate_descriptive", "ref_minus_threshold_mean_in_adj_se",
                                                   "empirical_q95_abs_z_adj_not_adopted", "empirical_q95_group_bootstrap_ci95")}
                  for det in KEYS})


if __name__ == "__main__":
    main()
