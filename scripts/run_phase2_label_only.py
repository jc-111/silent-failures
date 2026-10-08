"""Phase 2 label-only stage, step 2: index states, retrieval on development, paired damage, adequacy.

Usage (after scripts/prepare_phase2_label_only.py):
    .venv/bin/python scripts/run_phase2_label_only.py

Follows configs/phase2_label_only.json (hash asserted). Retrieval scores are never stored or used:
only top-100 doc indices are kept, so no detector feature exists after this stage. Damage is measured
on the development partition only.
"""

import csv
import hashlib
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sfrd.outputs import latest, output_path  # noqa: E402,F401

import numpy as np  # noqa: E402

from sfrd.data import load_qrels  # noqa: E402
from sfrd.encoding import l2_normalize_rows  # noqa: E402
from sfrd.metrics import ndcg_at_k, recall_at_k  # noqa: E402
from sfrd.monitoring import exposed_window_means, sample_windows  # noqa: E402
from sfrd.retrieval import exact_search  # noqa: E402

CFG_PATH = ROOT / "configs/phase2_label_only.json"
PREREG_SHA256 = "85da352c263dae38f29bcf85a1caa277a6ec6b1296af28a731d89de35cfb7eb4"
OUT = ROOT / "experiments/exp7_label_only_harm"
EMB = OUT / "embeddings"
N_SEEDS = 10


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def subset(n, f, seed_base, s):
    return np.random.default_rng(seed_base + s).permutation(n)[: int(round(f * n))]


def r128_index(healthy, short, f, s):
    idx = healthy.copy()
    rows = subset(len(healthy), f, 1000, s)
    idx[rows] = short[rows]
    return idx


def idm_index(healthy, f, s):
    idx = healthy.copy()
    rows = subset(len(healthy), f, 2000, s)
    idx[rows] = healthy[np.roll(rows, -1)]  # row rows[i] gets the embedding of rows[i+1], cyclically
    return idx


class IVF:
    """Label-free IVF approximate search with the exact-search tie-break inside probed lists."""

    def __init__(self, docs, doc_ids, n_clusters, seed):
        from sklearn.cluster import KMeans
        km = KMeans(n_clusters=n_clusters, random_state=seed, n_init=1, max_iter=25).fit(docs)
        self.centroids = km.cluster_centers_.astype(np.float32)
        self.lists = [np.flatnonzero(km.labels_ == c) for c in range(n_clusters)]
        self.docs = docs
        self.desc_pos = np.empty(len(doc_ids), dtype=np.int64)
        self.desc_pos[np.argsort(np.array(doc_ids, dtype=object))[::-1]] = np.arange(len(doc_ids))

    def search(self, queries, nprobe, top_k=100):
        probes = np.argsort(-(queries @ self.centroids.T), axis=1, kind="stable")[:, :nprobe]
        out = np.empty((len(queries), top_k), dtype=np.int64)
        for i, q in enumerate(queries):
            cand = np.concatenate([self.lists[c] for c in probes[i]])
            s = self.docs[cand] @ q
            order = np.lexsort((self.desc_pos[cand], -s))[:top_k]
            assert len(order) == top_k
            out[i] = cand[order]
        return out


def per_query_metrics(top_idx, qids, doc_ids, qrels):
    nd, rc = np.empty(len(qids)), np.empty(len(qids))
    for i, q in enumerate(qids):
        ranked = [doc_ids[j] for j in top_idx[i, :10]]
        nd[i] = ndcg_at_k(ranked, qrels[q], 10)
        rc[i] = recall_at_k(ranked, qrels[q], 10)
    return nd, rc


def query_bootstrap_ci(x, b=2000, seed=71):
    rng = np.random.default_rng(seed)
    means = x[rng.integers(0, len(x), size=(b, len(x)))].mean(axis=1)
    return [round(float(np.quantile(means, 0.025)), 4), round(float(np.quantile(means, 0.975)), 4)]


def window_summary(delta_q, windows, k, delta, band):
    """Window damage (exposed = first k positions) and class counts for one condition state."""
    wd = exposed_window_means(windows, np.zeros_like(delta_q), delta_q, k)
    harmful = wd <= -delta
    exposed = windows[:, :k]
    damaged_all = {int(q) for q in np.unique(exposed) if delta_q[q] < 0}
    return wd, {
        "harmful": int(harmful.sum()), "non_harmful": int((~harmful).sum()),
        "near_delta": int((np.abs(wd + delta) <= band).sum()),
        "distinct_damaged_queries_exposed": len(damaged_all),
        "distinct_damaged_queries_in_harmful_windows": len({int(q) for row, h in zip(exposed, harmful) if h
                                                            for q in row if delta_q[q] < 0}),
        "mean_window_delta": round(float(wd.mean()), 4),
    }


def main():
    assert sha_file(CFG_PATH) == PREREG_SHA256, "pre-registration changed"
    cfg = json.loads(CFG_PATH.read_text())
    inp, conds = cfg["inputs"], cfg["conditions"]
    assert sha_file(ROOT / inp["partition_manifest"]) == inp["partition_manifest_sha256"]
    manifest = json.loads((ROOT / inp["partition_manifest"]).read_text())
    prep = json.loads(latest(OUT / "prepare_manifest.json").read_text())
    assert prep["prereg_sha256"] == PREREG_SHA256

    dev = manifest["partitions"]["development"]
    corpus_ids = [json.loads(line)["_id"] for line in open(ROOT / inp["data_dir"] / "corpus.jsonl", encoding="utf-8")]
    doc_ids = sorted(corpus_ids, key=int)
    healthy = np.load(EMB / "corpus_512.npy")
    short = np.load(EMB / "corpus_128.npy")
    qh = np.load(EMB / "dev_cls.npy")
    q0 = np.load(EMB / "dev_cls_repeat.npy")
    qm = np.load(EMB / "dev_mean.npy")
    calpool = np.load(EMB / "calpool_cls.npy")
    for name, arr in [("corpus_512", healthy), ("corpus_128", short), ("dev_cls", qh), ("dev_cls_repeat", q0),
                      ("dev_mean", qm), ("calpool_cls", calpool)]:
        assert hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest() == prep["sha256"][name], name

    checks = {"C0_bitwise_identical": bool(np.array_equal(qh, q0))}
    runs, timing = {}, {}

    def search(name, queries, index):
        t = time.perf_counter()
        idx, _scores = exact_search(queries, index, doc_ids, top_k=100)  # scores discarded
        del _scores
        runs[name] = idx
        timing[name] = round(time.perf_counter() - t, 1)
        print(name, timing[name], flush=True)

    search("H", qh, healthy)
    search("C0", q0, healthy)
    checks["C0_top100_identical"] = bool(np.array_equal(runs["C0"], runs["H"]))
    search("M1", qm, healthy)
    search("C1", l2_normalize_rows(qh), healthy)
    checks["C1_top10_identical"] = bool(np.array_equal(runs["C1"][:, :10], runs["H"][:, :10]))
    checks["C1_top100_identical"] = bool(np.array_equal(runs["C1"], runs["H"]))
    search("R128_f1.0", qh, short)
    for f in conds["R128"]["grid"]:
        for s in range(N_SEEDS):
            search(f"R128_f{f}_s{s}", qh, r128_index(healthy, short, f, s))
    for f in conds["IDM"]["grid"]:
        for s in range(N_SEEDS):
            search(f"IDM_f{f}_s{s}", qh, idm_index(healthy, f, s))

    # ANN: label-free nprobe selection on calibration window-pool queries, then development retrieval
    t = time.perf_counter()
    ivf = IVF(healthy, doc_ids, 256, 0)
    exact_cal, _ = exact_search(calpool, healthy, doc_ids, top_k=100)
    overlap = {}
    chosen = None
    for nprobe in [4, 8, 16, 32, 64]:
        approx = ivf.search(calpool, nprobe)
        overlap[nprobe] = round(float(np.mean([len(set(a[:10]) & set(e[:10])) / 10
                                               for a, e in zip(approx, exact_cal)])), 4)
        if overlap[nprobe] >= 0.95:
            chosen = nprobe
            break
    assert chosen is not None, overlap
    runs["ANN"] = ivf.search(qh, chosen)
    timing["ANN"] = round(time.perf_counter() - t, 1)
    checks["ANN_nprobe_selection"] = {"calibration_top10_overlap": overlap, "chosen_nprobe": chosen,
                                      "dev_top10_overlap_with_H": round(float(np.mean(
                                          [len(set(a[:10]) & set(e[:10])) / 10
                                           for a, e in zip(runs["ANN"], runs["H"])])), 4)}

    np.savez_compressed(OUT / "runs_top100_indices.npz", **runs)

    # ---- Stage boundary: qrels are loaded only now ----
    qrels = load_qrels(ROOT / inp["data_dir"], "train")
    metrics = {name: per_query_metrics(idx, dev, doc_ids, qrels) for name, idx in runs.items()}
    h_nd, h_rc = metrics["H"]
    delta = {name: (nd - h_nd, rc - h_rc) for name, (nd, rc) in metrics.items()}

    wcfg, hcfg = cfg["windows"], cfg["harm"]
    d, band, w = hcfg["delta_provisional"], 0.005, wcfg["w"]
    overlapping = sample_windows(len(dev), w, 1000, np.random.default_rng(70001))
    disjoint = np.random.default_rng(70002).permutation(len(dev))[:1240].reshape(31, w)

    def cond_entry(name, k):
        dq, dr = delta[name]
        _, dis = window_summary(dq, disjoint, k, d, band)
        _, ovl = window_summary(dq, overlapping, k, d, band)
        return {"disjoint": dis, "overlapping": {kk: ovl[kk] for kk in ("harmful", "non_harmful", "near_delta",
                                                                          "mean_window_delta")}}

    results = {"healthy": {"ndcg10": round(float(h_nd.mean()), 4), "recall10": round(float(h_rc.mean()), 4),
                           "ndcg10_ci": query_bootstrap_ci(h_nd), "queries_ndcg_zero": int((h_nd == 0).sum())},
               "conditions": {}}

    def query_level(name):
        dq, dr = delta[name]
        return {"mean_delta_ndcg10": round(float(dq.mean()), 4), "ci": query_bootstrap_ci(dq),
                "mean_delta_recall10": round(float(dr.mean()), 4),
                "harmed": int((dq < 0).sum()), "unchanged": int((dq == 0).sum()), "improved": int((dq > 0).sum())}

    for fam in ("M1", "C1"):
        q = query_level(fam)
        results["conditions"][fam] = {"query_level_full_exposure": q, "by_severity": {}}
        for p in conds[fam]["grid"]:
            results["conditions"][fam]["by_severity"][str(p)] = cond_entry(fam, int(round(p * w)))
    for name in ("C0", "ANN"):
        results["conditions"][name] = {"query_level": query_level(name), "window": cond_entry(name, w)}

    def realised(fam, f, seeds):
        per = []
        for s in seeds:
            name = f"{fam}_f{f}_s{s}" if s is not None else f"{fam}_f{f}"
            e = cond_entry(name, w)
            e["query_level"] = query_level(name)
            e["seed"] = s
            per.append(e)
        means = np.array([e["query_level"]["mean_delta_ndcg10"] for e in per])
        dis = lambda key: [e["disjoint"][key] for e in per]
        return {
            "per_realisation": per,
            "across_realisations": {
                "mean_delta_ndcg10": round(float(means.mean()), 4),
                "sd": round(float(means.std(ddof=1)), 4) if len(means) > 1 else None,
                "range": [round(float(means.min()), 4), round(float(means.max()), 4)],
                "disjoint_harmful_median": float(np.median(dis("harmful"))),
                "disjoint_harmful_range": [min(dis("harmful")), max(dis("harmful"))],
                "disjoint_non_harmful_median": float(np.median(dis("non_harmful"))),
                "disjoint_near_delta_median": float(np.median(dis("near_delta"))),
                "distinct_damaged_queries_median": float(np.median(dis("distinct_damaged_queries_exposed"))),
                "realisations_with_harmful_disjoint_window": int(sum(h > 0 for h in dis("harmful"))),
                "n_realisations": len(per),
            },
        }

    results["conditions"]["R128"] = {str(f): realised("R128", f, range(N_SEEDS)) for f in conds["R128"]["grid"]}
    results["conditions"]["R128"]["1.0"] = realised("R128", 1.0, [None])
    results["conditions"]["IDM"] = {str(f): realised("IDM", f, range(N_SEEDS)) for f in conds["IDM"]["grid"]}

    # ---- Provisional adequacy (pre-registered checks; flag, never drop) ----
    adequacy = {}

    def judge(label, harmful, non_harmful, damaged, realisations=None):
        flags = []
        if harmful < 10:
            flags.append("harmful_disjoint<10")
        if non_harmful < 10:
            flags.append("non_harmful_disjoint<10")
        if damaged < 30:
            flags.append("distinct_damaged_queries<30")
        if realisations is not None and realisations < 6:
            flags.append("realisations_with_harm<6_of_10")
        adequacy[label] = {"pass": not flags, "flags": flags}

    for fam in ("M1",):
        for p, e in results["conditions"][fam]["by_severity"].items():
            ds = e["disjoint"]
            judge(f"{fam}_p{p}", ds["harmful"], ds["non_harmful"], ds["distinct_damaged_queries_exposed"])
    for fam in ("R128", "IDM"):
        for f, e in results["conditions"][fam].items():
            a = e["across_realisations"]
            judge(f"{fam}_f{f}", a["disjoint_harmful_median"], a["disjoint_non_harmful_median"],
                  a["distinct_damaged_queries_median"],
                  a["realisations_with_harmful_disjoint_window"] if a["n_realisations"] > 1 else None)
    families_mixed = sorted({k.split("_")[0] for k, v in adequacy.items() if v["pass"]})
    results["adequacy"] = {"per_condition": adequacy, "families_with_passing_condition": families_mixed,
                           "global_pass": len(families_mixed) >= 2}
    results["checks"] = checks
    results["timing_s"] = timing
    results["prereg_sha256"] = PREREG_SHA256

    with open(output_path(OUT / "per_query_dev.csv"), "w", newline="") as f:
        names = ["H"] + [n for n in runs if n != "H"]
        wr = csv.writer(f)
        wr.writerow(["query_id", "n_relevant", "ndcg10_H"] + [f"d_ndcg10_{n}" for n in names[1:]])
        for i, q in enumerate(dev):
            wr.writerow([q, len(qrels[q]), round(float(h_nd[i]), 6)]
                        + [round(float(delta[n][0][i]), 6) for n in names[1:]])
    output_path(OUT / "label_only_results.json").write_text(json.dumps(results, indent=1) + "\n")
    print(json.dumps({"healthy": results["healthy"], "checks": checks, "adequacy": results["adequacy"]}, indent=1))


if __name__ == "__main__":
    main()
