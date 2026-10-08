"""Regression-gate feasibility study (development only), following configs/regression_gate.json.

Usage:
    HF_HOME=.hf_cache HF_HUB_OFFLINE=1 .venv/bin/python scripts/run_regression_gate.py

Stage A (gate side): retrieval for all 1,250 calibration queries under each candidate state, paired
delta nDCG@10 from calibration labels, gate and baseline decisions for every budget x canary sample.
Decisions are hashed before stage B. Stage B (truth side): mean paired delta on the 1,250 development
queries from the frozen label-only per-query file, then gate performance. Healthy-validation and
official-test queries are never loaded.
"""

import csv
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sfrd.outputs import latest, output_path  # noqa: E402,F401
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
from scipy.stats import spearmanr, t as student_t  # noqa: E402

from sfrd.data import load_corpus, load_qrels, load_queries  # noqa: E402
from sfrd.encoding import encode, l2_normalize_rows, load_tasb  # noqa: E402
from sfrd.metrics import ndcg_at_k  # noqa: E402
from run_phase2_label_only import IVF, idm_index, r128_index  # noqa: E402
from run_phase2_pilot_features import fast_exact_search  # noqa: E402

CFG_PATH = ROOT / "configs/regression_gate.json"
GATE_SHA256 = "2045f975d4a4cff9ea827734432d58dd842bc5b2a7931de57bfb0eb574bf578d"
E7 = ROOT / "experiments/exp7_label_only_harm"
OUT = ROOT / "experiments/exp9_regression_gate"
SAMPLES_PATH = ROOT / "data/splits/regression_gate_canary_samples.json"
P_GRID, R128_GRID, IDM_GRID = [0.05, 0.10, 0.25, 0.50, 1.0], [0.10, 0.25, 0.50], [0.02, 0.05, 0.10, 0.25]
RULES = ["point", "confident_harm", "confident_safe", "S1", "S2", "A3"]


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def routed(ids, p):
    """Deterministic per-query routing to the buggy M1 path (nested in p)."""
    return np.array([np.random.default_rng([90001, int(q)]).random() < p for q in ids])


def states():
    out = [("NOOP", "NOOP", None), ("C1", "C1", None), ("ANN", "ANN", None)]
    out += [(f"M1_p{p}", "M1", p) for p in P_GRID]
    out += [("R128_f1.0", "R128", 1.0)] + [(f"R128_f{f}_s{s}", "R128", f) for f in R128_GRID for s in range(10)]
    out += [(f"IDM_f{f}_s{s}", "IDM", f) for f in IDM_GRID for s in range(10)]
    return out


def cell(name):
    return name.rsplit("_s", 1)[0] if name.startswith(("R128_f0", "IDM")) else name


def gate_decisions(d_ndcg, delta, k_rows):
    """Point and t-bound decisions for one state; d_ndcg is per-canary paired delta."""
    x = d_ndcg[k_rows]
    k = len(x)
    m, sd = float(x.mean()), float(x.std(ddof=1))
    half = student_t.ppf(0.95, k - 1) * sd / np.sqrt(k)
    return {"mean": m, "point": m <= -delta, "confident_harm": m + half <= -delta,
            "confident_safe": not (m - half > -delta)}


def main():
    assert sha_file(CFG_PATH) == GATE_SHA256, "protocol changed"
    cfg = json.loads(CFG_PATH.read_text())
    manifest_path = ROOT / "data/splits/fiqa_phase2_partitions_seed20261008.json"
    assert sha_file(manifest_path) == cfg["inputs"]["partition_manifest_sha256"]
    parts = json.loads(manifest_path.read_text())["partitions"]
    cal, dev, pool_ids = parts["calibration"], parts["development"], parts["calibration_window_pool"]
    assert not set(parts["healthy_validation"]) & (set(cal) | set(dev))

    # Canary samples: preselected and frozen before any decision.
    samples = {str(k): [sorted(np.random.default_rng(90000 + 100 * k + i).choice(len(cal), k, replace=False).tolist())
                        for i in range(10)] for k in cfg["canaries"]["budgets"]}
    payload = {"rule": cfg["canaries"]["rule"], "frame": "calibration partition order", "samples": samples}
    if SAMPLES_PATH.exists():
        assert json.loads(SAMPLES_PATH.read_text()) == payload
    else:
        SAMPLES_PATH.write_text(json.dumps(payload) + "\n")

    # ---------------- Stage A: gate side (calibration labels only) ----------------
    corpus = load_corpus(ROOT / "data/fiqa")
    queries = load_queries(ROOT / "data/fiqa")
    doc_ids = sorted(corpus, key=int)
    desc_pos = np.empty(len(doc_ids), dtype=np.int64)
    desc_pos[np.argsort(np.array(doc_ids, dtype=object))[::-1]] = np.arange(len(doc_ids))
    base = json.loads((ROOT / "configs/exp1_baseline.json").read_text())
    healthy = np.load(E7 / "embeddings/corpus_512.npy")
    short = np.load(E7 / "embeddings/corpus_128.npy")
    (OUT / "embeddings").mkdir(parents=True, exist_ok=True)
    tasb, tasb_mean = load_tasb(base["model"], "cls"), load_tasb(base["model"], "mean")
    texts = [queries[q] for q in cal]
    emb = {}
    for name, model in (("cls", tasb), ("mean", tasb_mean)):
        path = OUT / "embeddings" / f"cal_{name}.npy"
        if not path.exists():
            np.save(path, encode(model, texts, base["encoding"]["batch_size"]))
        emb[name] = np.load(path)

    ivf = IVF(healthy, doc_ids, 256, 0)

    def run(q, index, ann=False):
        if ann:
            idx = ivf.search(q, 64)
            return idx[:, :10], np.stack([healthy[idx[i, :10]] @ q[i] for i in range(len(q))])
        idx, sc = fast_exact_search(q, index, desc_pos)
        return idx[:, :10], sc[:, :10]

    t0 = time.perf_counter()
    h_top, h_sc = run(emb["cls"], healthy)
    m1_top, m1_sc = run(emb["mean"], healthy)
    top, sc = {}, {}
    for name, fam, sev in states():
        if fam == "NOOP":
            top[name], sc[name] = run(emb["cls"], healthy)  # re-run: must be identical to healthy
        elif fam == "C1":
            top[name], sc[name] = run(l2_normalize_rows(emb["cls"]), healthy)
        elif fam == "ANN":
            top[name], sc[name] = run(emb["cls"], healthy, ann=True)
        elif fam == "M1":
            r = routed(cal, sev)[:, None]
            top[name], sc[name] = np.where(r, m1_top, h_top), np.where(r, m1_sc, h_sc)
        elif name == "R128_f1.0":
            top[name], sc[name] = run(emb["cls"], short)
        else:
            s = int(name.rsplit("_s", 1)[1])
            index = r128_index(healthy, short, sev, s) if fam == "R128" else idm_index(healthy, sev, s)
            top[name], sc[name] = run(emb["cls"], index)
    retrieval_s = time.perf_counter() - t0
    assert np.array_equal(top["NOOP"], h_top)

    qrels_all = load_qrels(ROOT / "data/fiqa", "train")
    cal_qrels = {q: qrels_all[q] for q in cal}

    def ndcg(t):
        return np.array([ndcg_at_k([doc_ids[j] for j in row], cal_qrels[q], 10) for q, row in zip(cal, t)])

    h_nd = ndcg(h_top)
    cal_delta = {name: ndcg(top[name]) - h_nd for name, _, _ in states()}

    # S1/S2 reference from healthy calibration window-pool queries (same pool as the pilot).
    pos_in_cal = {q: i for i, q in enumerate(cal)}
    pool_rows = np.array([pos_in_cal[q] for q in pool_ids])
    feat = lambda s: {"S1": s[:, 0].astype(np.float64), "S2": ((s[:, 0] - s[:, 9]) / s[:, 0]).astype(np.float64)}
    h_feat = feat(h_sc)
    ref = {f: (h_feat[f][pool_rows].mean(), h_feat[f][pool_rows].std(ddof=1), len(pool_rows)) for f in ("S1", "S2")}

    decisions = {}
    for delta in [0.02] + cfg["ground_truth"]["delta_sensitivity"]:
        for k, smp in samples.items():
            for i, rows in enumerate(smp):
                rows = np.array(rows)
                for name, _, _ in states():
                    d = gate_decisions(cal_delta[name], delta, rows)
                    f = feat(sc[name])
                    for sig in ("S1", "S2"):
                        mu, sd, n = ref[sig]
                        z = (f[sig][rows].mean() - mu) / (sd * np.sqrt(1 / len(rows) + 1 / n))
                        d[sig] = bool(abs(z) > 1.959964)
                    d["A3"] = bool((top[name][rows] != h_top[rows]).any())
                    decisions[f"{delta}|{k}|{i}|{name}"] = {r: (bool(d[r]) if r != "mean" else d[r])
                                                            for r in ["mean"] + RULES}
    dec_path = output_path(OUT / "stage_a_decisions.json")
    dec_path.write_text(json.dumps(decisions) + "\n")
    stage_a_sha = sha_file(dec_path)
    print("stage A done", round(retrieval_s, 1), "s; decisions sha", stage_a_sha, flush=True)

    # Cost: one release check = encode k canaries + search them on the candidate index (healthy index here).
    cost = {}
    for k in cfg["canaries"]["budgets"]:
        q_texts = texts[:k]
        times = []
        for _ in range(5):
            t1 = time.perf_counter()
            q = encode(tasb, q_texts, base["encoding"]["batch_size"])
            fast_exact_search(q, healthy, desc_pos)
            times.append(time.perf_counter() - t1)
        n_judg = [len(cal_qrels[cal[j]]) for j in samples[str(k)][0]]
        cost[str(k)] = {"check_seconds_median": round(float(np.median(times)), 3),
                        "labeled_queries": k, "judgments_in_sample0": int(sum(n_judg))}

    # ---------------- Stage B: truth on unseen development queries ----------------
    with open(E7 / "per_query_dev.csv") as fh:
        reader = csv.reader(fh)
        header = next(reader)
        rows_csv = list(reader)
    assert [r[0] for r in rows_csv] == dev
    col = lambda c: np.array([float(r[header.index(f"d_ndcg10_{c}")]) for r in rows_csv])
    dev_delta = {}
    for name, fam, sev in states():
        if fam == "NOOP":
            dev_delta[name] = col("C0")
        elif fam == "M1":
            dev_delta[name] = col("M1") * routed(dev, sev)
        else:
            dev_delta[name] = col(name)
    rng = np.random.default_rng(95)
    boot_idx = rng.integers(0, len(dev), size=(2000, len(dev)))
    truth = {}
    for name, _, _ in states():
        x = dev_delta[name]
        means = x[boot_idx].mean(axis=1)
        truth[name] = {"mean": float(x.mean()), "ci": [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]}

    results = {"protocol_sha256": GATE_SHA256, "stage_a_sha256": stage_a_sha, "cost": cost,
               "retrieval_seconds_all_states_1250_queries": round(retrieval_s, 1), "truth": truth, "by_delta": {}}
    names = [n for n, _, _ in states()]
    for delta in [0.02] + cfg["ground_truth"]["delta_sensitivity"]:
        harmful = {n: truth[n]["mean"] <= -delta for n in names}
        ambiguous = {n: truth[n]["ci"][0] <= -delta <= truth[n]["ci"][1] for n in names}
        out = {"n_states": len(names), "n_harmful": int(sum(harmful.values())),
               "n_ambiguous": int(sum(ambiguous.values())), "harmful_states": [n for n in names if harmful[n]],
               "ambiguous_states": [n for n in names if ambiguous[n]], "budgets": {}}
        for k in samples:
            per_rule = {}
            for rule in RULES:
                tp, fp, fn, tp_c, fp_c, fn_c = [], [], [], [], [], []
                for i in range(10):
                    blk = {n: decisions[f"{delta}|{k}|{i}|{n}"][rule] for n in names}
                    tp.append(sum(blk[n] and harmful[n] for n in names))
                    fp.append(sum(blk[n] and not harmful[n] for n in names))
                    fn.append(sum(not blk[n] and harmful[n] for n in names))
                    clear = [n for n in names if not ambiguous[n]]
                    tp_c.append(sum(blk[n] and harmful[n] for n in clear))
                    fp_c.append(sum(blk[n] and not harmful[n] for n in clear))
                    fn_c.append(sum(not blk[n] and harmful[n] for n in clear))
                stat = lambda v: {"mean": round(float(np.mean(v)), 2), "min": int(min(v)), "max": int(max(v))}
                by_cell = {}
                for c in dict.fromkeys(cell(n) for n in names):
                    members = [n for n in names if cell(n) == c]
                    by_cell[c] = {"block_rate": round(float(np.mean([decisions[f"{delta}|{k}|{i}|{n}"][rule]
                                                                     for i in range(10) for n in members])), 3),
                                  "n_states": len(members), "n_harmful": int(sum(harmful[n] for n in members)),
                                  "true_mean_delta": round(float(np.mean([truth[n]["mean"] for n in members])), 4)}
                per_rule[rule] = {"blocked_harmful": stat(tp), "blocked_nonharmful": stat(fp), "missed_harmful": stat(fn),
                                  "non_ambiguous": {"blocked_harmful": stat(tp_c), "blocked_nonharmful": stat(fp_c),
                                                    "missed_harmful": stat(fn_c)},
                                  "by_cell": by_cell}
            est = np.array([[decisions[f"{delta}|{k}|{i}|{n}"]["mean"] for n in names] for i in range(10)])
            tru = np.array([truth[n]["mean"] for n in names])
            agree = {"spearman_mean": round(float(np.mean([spearmanr(e, tru).statistic for e in est])), 3),
                     "mae_mean": round(float(np.mean(np.abs(est - tru))), 4),
                     "mae_range": [round(float(np.abs(e - tru).mean()), 4) for e in (est[np.argmin(np.abs(est - tru).mean(1))],
                                                                                    est[np.argmax(np.abs(est - tru).mean(1))])]}
            out["budgets"][k] = {"rules": per_rule, "agreement": agree}
        results["by_delta"][str(delta)] = out
    output_path(OUT / "gate_results.json").write_text(json.dumps(results, indent=1) + "\n")
    print(json.dumps({"cost": cost, "n_harmful": results["by_delta"]["0.02"]["n_harmful"],
                      "ambiguous": results["by_delta"]["0.02"]["n_ambiguous"]}, indent=1))


if __name__ == "__main__":
    main()
