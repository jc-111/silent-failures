"""Final evaluation, implementing experiments/final_evaluation/PROTOCOL_FROZEN.md.

Development dry run (plumbing only, default):
    HF_HOME=.hf_cache HF_HUB_OFFLINE=1 .venv/bin/python scripts/run_final_evaluation.py --split dev --tag dryrun1

Final test run (ONE time, only after explicit user approval):
    SFRD_FINAL_TEST_APPROVED=YES HF_HOME=.hf_cache HF_HUB_OFFLINE=1 \
        .venv/bin/python scripts/run_final_evaluation.py --split test --tag final --i-have-explicit-approval

Dev dry-run substitutions (plumbing only): evaluated queries = 323 dev queries; train qrels;
secondary "no-sibling" subset = dev Option B queries (stand-in, no test information used).

Stage 1 (monitoring) uses only query texts, frozen embeddings and calibration healthy features.
Stage 2 (offline evaluation) loads relevance labels after stage-1 outputs are written and hashed.
"""

import argparse
import hashlib
import json
import os
import platform
import statistics
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402

PROTOCOL_SHA = "3e016cf6043146b55bd87e323c3addc4f8783f9beaa0e2f132ebb3b402d5d83d"
CONFIG_SHA = "1db04fe75f4d393725e9a4ef3baa395480f2242c1ea59110ba9cd0c9334f97a4"
AMENDMENT1_SHA = "1992c3c145af1916cae54e93ce52c212b7c9f30704ffec7ca8e758dbe36854b7"
CAL_EMB_SHA = "979b849afbce88977fa1b119c906a08536a05fc703806a588cc74afc8eb7b7b5"
KEYS = {"S1": "s1", "S2": "rmargin"}
TEST_MARKER = ROOT / "experiments/final_evaluation/FINAL_TEST_EXECUTED"


class FinalTestNotApproved(RuntimeError):
    pass


def guard_split(split, approved_flag, env=os.environ):
    """Refuse test execution unless every explicit approval condition holds and it hasn't run before."""
    if split == "dev":
        return
    if split != "test":
        raise ValueError(split)
    if not approved_flag or env.get("SFRD_FINAL_TEST_APPROVED") != "YES":
        raise FinalTestNotApproved("final test execution requires --i-have-explicit-approval and SFRD_FINAL_TEST_APPROVED=YES")
    if TEST_MARKER.exists():
        raise FinalTestNotApproved(f"final test already executed ({TEST_MARKER}); protocol allows one run")


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha_arr(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def auc(pos, neg):
    """Mann-Whitney AUC: P(score_pos > score_neg) + 0.5 P(tie)."""
    from scipy.stats import rankdata

    pos, neg = np.asarray(pos), np.asarray(neg)
    r = rankdata(np.concatenate([pos, neg]))
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def exposure_aurocs(z_cond, z_healthy):
    """Frozen primary: AUROC of |z_adj|. Amendment 1 (secondary diagnostic): AUROC of -z_adj (directional)."""
    zc, zh = np.asarray(z_cond), np.asarray(z_healthy)
    return auc(np.abs(zc), np.abs(zh)), auc(-zc, -zh)


def clopper_pearson(x, n, alpha=0.05):
    from scipy.stats import beta

    lo = 0.0 if x == 0 else float(beta.ppf(alpha / 2, x, n - x + 1))
    hi = 1.0 if x == n else float(beta.ppf(1 - alpha / 2, x + 1, n - x))
    return [round(lo, 4), round(hi, 4)]


def pct(v, qs=(2.5, 97.5)):
    v = np.asarray([x for x in v if x is not None and not np.isnan(x)])
    return [round(float(np.percentile(v, q)), 4) for q in qs] if len(v) else None


# =============================================================== stage 1 (label-free)
def stage1(cfg, base, split, eval_ids, out_dir):
    from sfrd.data import load_corpus, load_queries
    from sfrd.encoding import encode, l2_normalize_rows, load_tasb
    from sfrd.monitoring import per_query_features, reference_stats, sample_windows, window_z_adjusted, exposed_window_means
    from sfrd.retrieval import exact_search

    data_dir = ROOT / base["data"]["data_dir"]
    doc_ids = sorted(load_corpus(data_dir), key=int)
    queries = load_queries(data_dir)  # metadata dropped
    split_file = json.loads((ROOT / base["data"]["split_file"]).read_text())
    corpus = np.load(ROOT / "experiments/exp1_healthy_baseline/run1/embeddings/corpus.npy")
    assert sha_arr(corpus) == cfg["frozen_corpus_embeddings_sha256"]
    short = np.load(ROOT / "experiments/exp4_second_scenario/frozen/embeddings/corpus_maxlen128.npy")
    assert sha_arr(short) == cfg["scenarios"]["R128"]["corpus_maxlen128_sha256"]
    ctrl = np.load(ROOT / cfg["scenarios"]["R128_ctrl"]["file"])
    assert sha_arr(ctrl) == cfg["scenarios"]["R128_ctrl"]["sha256"]
    subsets = json.loads((ROOT / cfg["scenarios"]["R128"]["doc_subsets"]).read_text())
    bs = base["encoding"]["batch_size"]
    timing = {}

    cls_model = load_tasb(base["model"], "cls")
    texts = [queries[x] for x in eval_ids]
    t = time.perf_counter()
    q_h = encode(cls_model, texts, bs)
    timing["healthy_encode_batch_s"] = time.perf_counter() - t
    q_c0 = encode(cls_model, texts, bs)
    mean_model = load_tasb(base["model"], "mean")
    t = time.perf_counter()
    q_m1 = encode(mean_model, texts, bs)
    timing["M1_construction_encode_s"] = time.perf_counter() - t
    q_c1 = l2_normalize_rows(q_h)
    lat = []
    for x in texts[:5]:
        encode(cls_model, [x], 1)
    for x in texts:
        t = time.perf_counter()
        encode(cls_model, [x], 1)
        lat.append((time.perf_counter() - t) * 1000)

    # calibration healthy reference (re-encoded, hash-checked against the calibration check)
    cal = split_file["calibration"]
    q_cal = encode(cls_model, [queries[x] for x in cal], bs)
    cal_hash_match = sha_arr(q_cal) == CAL_EMB_SHA
    assert cal_hash_match, "calibration healthy embeddings differ from the frozen calibration check"
    _, cal_scores = exact_search(q_cal, corpus, doc_ids, 100)
    cal_f = per_query_features(cal_scores)
    optb = set(split_file["calibration_option_b"])
    optb_idx = np.array([i for i, x in enumerate(cal) if x in optb])
    assert len(cal) == cfg["reference"]["n_ref_primary"] and len(optb_idx) == cfg["reference"]["n_ref_option_b"]
    refs = {"primary": np.arange(len(cal)), "option_b": optb_idx}
    ref_stats = {r: {d: reference_stats(cal_f[k][ix]) + (len(ix),) for d, k in KEYS.items()} for r, ix in refs.items()}

    # index states
    states = {"H": corpus, "R128_ctrl": ctrl, "R128_f1.0": short}
    for s in cfg["scenarios"]["R128"]["seeds"]:
        for f in ("0.1", "0.25", "0.5"):
            rows = np.array(subsets["seeds"][str(s)][f])
            idx = corpus.copy()
            idx[rows] = short[rows]
            assert set(np.flatnonzero(np.any(idx != corpus, axis=1))) <= set(rows.tolist())
            states[f"R128_f{f}_seed{s}"] = idx

    retrieved, feats = {}, {}
    t = time.perf_counter()
    for name, qe in (("H", q_h), ("C0", q_c0), ("M1", q_m1), ("C1", q_c1)):
        retrieved[name] = exact_search(qe, corpus, doc_ids, 100)
    for name, emb in states.items():
        if name != "H":
            retrieved[name] = exact_search(q_h, emb, doc_ids, 100)
    timing["retrieval_all_conditions_s"] = time.perf_counter() - t
    search_lat = []
    for i in range(min(100, len(q_h))):
        t = time.perf_counter()
        exact_search(q_h[i:i + 1], corpus, doc_ids, 100)
        search_lat.append((time.perf_counter() - t) * 1000)
    for name, (_, sc) in retrieved.items():
        feats[name] = per_query_features(sc)

    # windows
    n = len(eval_ids)
    wcfg = cfg["windows"]
    windows = {w: sample_windows(n, w, wcfg["n_overlapping"], np.random.default_rng(1000 * w + 2)) for w in wcfg["sizes"]}
    disjoint = {w: np.random.default_rng(500 + 10 * w + 2).permutation(n)[: (n // w) * w].reshape(-1, w) for w in wcfg["sizes"]}

    z = {}  # (ref, w, det, condition, severity) -> z array over windows
    t = time.perf_counter()
    for r, st in ref_stats.items():
        for w, win in windows.items():
            for d, k in KEYS.items():
                mu, sd, nref = st[d]
                h = feats["H"][k]
                z[(r, w, d, "H", "0")] = window_z_adjusted(h[win].mean(1), mu, sd, w, nref)
                z[(r, w, d, "H_disjoint", "0")] = window_z_adjusted(h[disjoint[w]].mean(1), mu, sd, w, nref)
                for cond in ("C0", "M1", "C1"):
                    for p in cfg["scenarios"]["M1"]["prevalence"]:
                        kk = int(round(p * w))
                        z[(r, w, d, cond, str(p))] = window_z_adjusted(exposed_window_means(win, h, feats[cond][k], kk), mu, sd, w, nref)
                for name in states:
                    if name != "H":
                        z[(r, w, d, name, "state")] = window_z_adjusted(feats[name][k][win].mean(1), mu, sd, w, nref)
    timing["window_z_all_s"] = time.perf_counter() - t
    s40 = retrieved["H"][1][:40]
    t = time.perf_counter()
    for _ in range(2000):
        ff = per_query_features(s40)
        window_z_adjusted([ff["s1"].mean()], 100.0, 5.0, 40, 484), window_z_adjusted([ff["rmargin"].mean()], 0.06, 0.03, 40, 484)
    detector_us = (time.perf_counter() - t) / 2000 * 1e6

    arrays = {"|".join(map(str, key)): v for key, v in z.items()}
    arrays.update({f"windows_w{w}": v for w, v in windows.items()})
    arrays.update({f"disjoint_w{w}": v for w, v in disjoint.items()})
    arrays.update({f"feat|{c}|{k}": v[k] for c, v in feats.items() for k in v})
    arrays.update({f"calfeat|{k}": v for k, v in cal_f.items()})
    path = out_dir / "stage1_detector_outputs.npz"
    np.savez(path, **arrays)
    stage1_hash = sha(path)
    meta = {
        "stage1_sha256": stage1_hash, "n_eval": n, "ref_stats": {r: {d: list(v) for d, v in s.items()} for r, s in ref_stats.items()},
        "C0_bitwise_equal_H": bool(np.array_equal(q_c0, q_h)), "calibration_embeddings_hash_match": bool(cal_hash_match),
        "c1_vs_h_rmargin_max_abs_diff": float(np.abs(feats["C1"]["rmargin"] - feats["H"]["rmargin"]).max()),
        "query_embedding_sha256": {"H": sha_arr(q_h), "M1": sha_arr(q_m1), "C1": sha_arr(q_c1)},
        "cost": {"M1_construction_encode_s": round(timing["M1_construction_encode_s"], 3),
                 "R128_construction_s_recorded": json.loads((ROOT / "experiments/exp4_second_scenario/frozen/preparation_report.json").read_text())["construction_cost_s"],
                 "healthy_query_encode_latency_ms": {"median": round(statistics.median(lat), 2), "p95": round(sorted(lat)[int(0.95 * len(lat))], 2)},
                 "search_latency_ms": {"median": round(statistics.median(search_lat), 3), "p95": round(sorted(search_lat)[int(0.95 * len(search_lat))], 3)},
                 "detector_overhead_us_per_40q_window": round(detector_us, 2), "detector_state": "mu, sd, n_ref per detector + running window sum",
                 "extra_model_calls": 0},
    }
    return {"retrieved": retrieved, "feats": feats, "z": z, "windows": windows, "disjoint": disjoint,
            "states": list(states), "ref_stats": ref_stats, "cal_f": cal_f, "refs": refs, "doc_ids": doc_ids, "meta": meta}


# =============================================================== stage 2 (offline, labels)
def stage2(cfg, base, split, eval_ids, s1, out_dir, subset2_ids, cal_ids):
    from scipy.stats import spearmanr

    import pytrec_eval
    from run_exp3_pilot import sibling_groups
    from sfrd.data import load_qrels, load_query_evidence
    from sfrd.metrics import evaluate
    from sfrd.monitoring import Z_CRIT_TWO_SIDED_5PCT, reference_stats, sample_windows, window_z_adjusted, exposed_window_means

    data_dir = ROOT / base["data"]["data_dir"]
    all_q = load_qrels(data_dir, "train" if split == "dev" else "test")
    qrels = {x: all_q[x] for x in eval_ids}
    assert len(qrels) == len(eval_ids)
    doc_ids, n = s1["doc_ids"], len(eval_ids)
    ZC = Z_CRIT_TWO_SIDED_5PCT

    def metrics(name):
        idx, sc = s1["retrieved"][name]
        run = {x: {doc_ids[j]: float(v) for j, v in zip(idx[i], sc[i])} for i, x in enumerate(eval_ids)}
        e = evaluate(run, qrels)
        assert len(e) == n
        ref = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10", "recall.10"}).evaluate(run)
        assert set(ref) == set(e)
        assert max(abs(e[x]["ndcg@10"] - ref[x]["ndcg_cut_10"]) for x in eval_ids) < 1e-9
        return {m: np.array([e[x][m] for x in eval_ids]) for m in ("ndcg@10", "recall@10")}

    # R3 subset from the healthy run, saved before any degraded metric is computed
    pq = {"H": metrics("H")}
    r3 = [x for i, x in enumerate(eval_ids) if pq["H"]["ndcg@10"][i] > 0]
    r3_path = out_dir / f"r3_subset_{split}.json"
    r3_path.write_text(json.dumps({"rule": "healthy nDCG@10 > 0 (evaluation-only)", "query_ids": r3}))
    r3_hash = sha(r3_path)
    for name in ["C0", "M1", "C1"] + [s for s in s1["states"] if s != "H"]:
        pq[name] = metrics(name)
    d = {name: {m: pq[name][m] - pq["H"][m] for m in ("ndcg@10", "recall@10")} for name in pq}

    hi, ci = s1["retrieved"]["H"][0], s1["retrieved"]["C1"][0]
    checks = {
        "denominator_all_conditions": n,
        "C0_quality_identical": bool(np.all(d["C0"]["ndcg@10"] == 0)),
        "C1_top10_identical_all_queries": bool(all(set(hi[i, :10]) == set(ci[i, :10]) for i in range(n))),
        "C1_quality_identical": bool(np.all(d["C1"]["ndcg@10"] == 0) and np.all(d["C1"]["recall@10"] == 0)),
        "R128_ctrl_quality_identical": bool(np.all(d["R128_ctrl"]["ndcg@10"] == 0)),
        "R128_ctrl_top100_identical_queries": int(sum(np.array_equal(hi[i], s1["retrieved"]["R128_ctrl"][0][i]) for i in range(n))),
    }

    evidence = load_query_evidence(data_dir)
    evc = np.array(["noinfo" if not (evidence[x] & set(qrels[x])) else "evidence" if evidence[x] >= set(qrels[x]) else "mixed" for x in eval_ids])
    r3m = np.isin(eval_ids, r3)
    sub2 = np.isin(eval_ids, subset2_ids)
    groups = sibling_groups(eval_ids, all_q)
    group_arrays = [np.array(g) for g in groups]

    def group_boot(B, seed):
        rng = np.random.default_rng(seed)
        for _ in range(B):
            yield np.concatenate([group_arrays[i] for i in rng.integers(0, len(groups), len(groups))])

    pools_q = list(group_boot(cfg["bootstrap"]["test_groups_quality"]["B"], cfg["bootstrap"]["test_groups_quality"]["seed"]))

    def qsummary(name):
        out = {}
        for m in ("ndcg@10", "recall@10"):
            dd = d[name][m]
            out[m] = {"healthy_mean": round(float(pq["H"][m].mean()), 4), "condition_mean": round(float(pq[name][m].mean()), 4),
                      "delta_mean": round(float(dd.mean()), 4), "delta_ci95": pct([dd[p].mean() for p in pools_q]),
                      "harmed": int((dd < -1e-12).sum()), "unchanged": int((np.abs(dd) <= 1e-12).sum()), "improved": int((dd > 1e-12).sum())}
        dd = d[name]["ndcg@10"]
        out["subgroups_delta_ndcg"] = {g: {"n": int(msk.sum()), "delta_mean": round(float(dd[msk].mean()), 4) if msk.any() else None}
                                       for g, msk in (("evidence", evc == "evidence"), ("noinfo", evc == "noinfo"), ("mixed", evc == "mixed"),
                                                      ("R3_healthy_ndcg_gt0", r3m), ("secondary_subset", sub2))}
        return out

    quality = {name: qsummary(name) for name in ["C0", "M1", "C1", "R128_ctrl", "R128_f1.0"] + [s for s in s1["states"] if "seed" in s]}
    # R128 across realisations (hierarchical: groups x subsets)
    rng = np.random.default_rng(cfg["bootstrap"]["r128_hierarchical"]["seed"])
    r128 = {}
    for f in ("0.1", "0.25", "0.5"):
        names = [f"R128_f{f}_seed{s}" for s in cfg["scenarios"]["R128"]["seeds"]]
        hier = []
        for p in pools_q:
            ch = [names[i] for i in rng.integers(0, 5, 5)]
            hier.append(np.mean([d[c]["ndcg@10"][p].mean() for c in ch]))
        r128[f] = {"mean_over_subsets": round(float(np.mean([d[c]["ndcg@10"].mean() for c in names])), 4),
                   "across_realisations_ci95": pct(hier),
                   "between_subset_sd": round(float(np.std([d[c]["ndcg@10"].mean() for c in names], ddof=1)), 4),
                   "conditional_per_subset": {c: quality[c]["ndcg@10"]["delta_ci95"] for c in names}}

    # ---- detector summaries ----
    z, W = s1["z"], s1["windows"]
    prev = cfg["scenarios"]["M1"]["prevalence"]
    r128_names = [s for s in s1["states"] if s.startswith("R128")]

    def mdamage(w, p, pool_idx=None):
        win = W[w] if pool_idx is None else pool_idx
        kk = int(round(p * w))
        return d["M1"]["ndcg@10"][win[:, :kk]].sum(1) / w

    det = {}
    for r in ("primary", "option_b"):
        for w in cfg["windows"]["sizes"]:
            for dn in KEYS:
                zh = z[(r, w, dn, "H", "0")]
                node = det.setdefault(r, {}).setdefault(f"w{w}", {}).setdefault(dn, {})
                zd = z[(r, w, dn, "H_disjoint", "0")]
                node["healthy"] = {"alarm_rate_conditional": round(float((np.abs(zh) > ZC).mean()), 4),
                                   "disjoint_alarms": int((np.abs(zd) > ZC).sum()), "disjoint_windows": int(len(zd)),
                                   "disjoint_exact_ci95": clopper_pearson(int((np.abs(zd) > ZC).sum()), len(zd))}
                for cond in ("M1", "C1", "C0"):
                    for p in prev:
                        zc = z[(r, w, dn, cond, str(p))]
                        e = {"mean_z_shift": round(float((zc - zh).mean()), 4), "mean_z": round(float(zc.mean()), 4),
                             "alarm_rate": round(float((np.abs(zc) > ZC).mean()), 4)}
                        if p > 0:
                            a_abs, a_signed = exposure_aurocs(zc, zh)
                            label = "exposure_auroc" if cond == "M1" else "benign_change_auroc"
                            e[label] = round(a_abs, 4)
                            e[label + "_signed_amendment1"] = round(a_signed, 4)
                            if cond == "M1":
                                dm = mdamage(w, p)
                                e["mean_window_damage"] = round(float(dm.mean()), 4)
                                e["spearman_absz_vs_damage"] = round(float(spearmanr(np.abs(zc), dm).statistic), 4) if dm.std() > 0 else None
                        node.setdefault(cond, {})[str(p)] = e
                for name in r128_names:
                    zc = z[(r, w, dn, name, "state")]
                    dm = d[name]["ndcg@10"][W[w]].mean(1)
                    a_abs, a_signed = exposure_aurocs(zc, zh)
                    label = "benign_change_auroc" if name == "R128_ctrl" else "exposure_auroc"
                    e = {"mean_z_shift": round(float((zc - zh).mean()), 4), "alarm_rate": round(float((np.abs(zc) > ZC).mean()), 4),
                         label: round(a_abs, 4), label + "_signed_amendment1": round(a_signed, 4),
                         "mean_window_damage": round(float(dm.mean()), 4),
                         "spearman_absz_vs_damage": round(float(spearmanr(np.abs(zc), dm).statistic), 4) if dm.std() > 0 else None}
                    node.setdefault("R128", {})[name] = e
                pooled_z = np.concatenate([np.abs(z[(r, w, dn, "M1", str(p))]) for p in prev if p > 0])
                pooled_d = np.concatenate([mdamage(w, p) for p in prev if p > 0])
                node["M1_pooled_spearman_confounded_by_severity"] = round(float(spearmanr(pooled_z, pooled_d).statistic), 4)

    # healthy FPR unconditional over calibration reference (calibration group bootstrap, test windows fixed)
    cal_groups = [np.array(g) for g in sibling_groups(cal_ids, load_qrels(data_dir, "train"))]
    pos = {x: i for i, x in enumerate(cal_ids)}
    optb_set = set(s1["refs"]["option_b"].tolist())
    fpr_ref = defaultdict(list)
    rng = np.random.default_rng(cfg["bootstrap"]["calibration_reference"]["seed"])
    for _ in range(cfg["bootstrap"]["calibration_reference"]["B"]):
        pool = np.concatenate([cal_groups[i] for i in rng.integers(0, len(cal_groups), len(cal_groups))])
        pools = {"primary": pool, "option_b": np.array([i for i in pool if i in optb_set])}
        for r, pl in pools.items():
            for w in cfg["windows"]["sizes"]:
                for dn, k in KEYS.items():
                    mu, sd = reference_stats(s1["cal_f"][k][pl])
                    zz = window_z_adjusted(s1["feats"]["H"][k][W[w]].mean(1), mu, sd, w, len(pl))
                    fpr_ref[(r, w, dn)].append(float((np.abs(zz) > ZC).mean()))
    for (r, w, dn), v in fpr_ref.items():
        v = np.array(v)
        det[r][f"w{w}"][dn]["healthy"]["alarm_rate_unconditional_over_reference"] = {
            "mean": round(float(v.mean()), 4), "median": round(float(np.median(v)), 4),
            "p10_p90": [round(float(np.percentile(v, 10)), 4), round(float(np.percentile(v, 90)), 4)]}

    # test-side (evaluated-split) group bootstrap of detector summaries, windows redrawn per replicate
    bcfg = cfg["bootstrap"]["test_groups_detector"]
    rng = np.random.default_rng(bcfg["seed"])
    reps = defaultdict(list)
    for _ in range(bcfg["B"]):
        pool = np.concatenate([group_arrays[i] for i in rng.integers(0, len(groups), len(groups))])
        for w in cfg["windows"]["sizes"]:
            win = pool[sample_windows(len(pool), w, bcfg["windows"], rng)]
            for r in ("primary", "option_b"):
                for dn, k in KEYS.items():
                    mu, sd, nref = s1["ref_stats"][r][dn]
                    hfe = s1["feats"]["H"][k]
                    zh = window_z_adjusted(hfe[win].mean(1), mu, sd, w, nref)
                    reps[(r, w, dn, "healthy", "alarm_rate")].append(float((np.abs(zh) > ZC).mean()))
                    for p in prev:
                        if p == 0:
                            continue
                        kk = int(round(p * w))
                        for cond in ("M1", "C1"):
                            zc = window_z_adjusted(exposed_window_means(win, hfe, s1["feats"][cond][k], kk), mu, sd, w, nref)
                            reps[(r, w, dn, cond, str(p), "mean_z_shift")].append(float((zc - zh).mean()))
                            reps[(r, w, dn, cond, str(p), "alarm_rate")].append(float((np.abs(zc) > ZC).mean()))
                            if r == "primary":
                                a_abs, a_signed = exposure_aurocs(zc, zh)
                                reps[(r, w, dn, cond, str(p), "auroc")].append(a_abs)
                                reps[(r, w, dn, cond, str(p), "auroc_signed_amendment1")].append(a_signed)
                    for name in r128_names:
                        zc = window_z_adjusted(s1["feats"][name][k][win].mean(1), mu, sd, w, nref)
                        reps[(r, w, dn, name, "mean_z_shift")].append(float((zc - zh).mean()))
                        reps[(r, w, dn, name, "alarm_rate")].append(float((np.abs(zc) > ZC).mean()))
                        if r == "primary":
                            a_abs, a_signed = exposure_aurocs(zc, zh)
                            reps[(r, w, dn, name, "auroc")].append(a_abs)
                            reps[(r, w, dn, name, "auroc_signed_amendment1")].append(a_signed)
    boot = {"|".join(map(str, key)): pct(v) for key, v in reps.items()}

    # secondary-subset detector windows (descriptive)
    sub_idx = np.flatnonzero(sub2)
    secondary = {}
    for w in cfg["windows"]["sizes"]:
        if len(sub_idx) < w:
            continue
        win = sub_idx[sample_windows(len(sub_idx), w, cfg["windows"]["n_overlapping"], np.random.default_rng(1000 * w + 3))]
        for dn, k in KEYS.items():
            mu, sd, nref = s1["ref_stats"]["primary"][dn]
            hfe = s1["feats"]["H"][k]
            zh = window_z_adjusted(hfe[win].mean(1), mu, sd, w, nref)
            e = {"healthy_alarm_rate": round(float((np.abs(zh) > ZC).mean()), 4), "disjoint_windows": int(len(sub_idx) // w)}
            for p in prev[1:]:
                zc = window_z_adjusted(exposed_window_means(win, hfe, s1["feats"]["M1"][k], int(round(p * w))), mu, sd, w, nref)
                e[f"M1_{p}_mean_z_shift"] = round(float((zc - zh).mean()), 4)
            for name in ("R128_f1.0",):
                zc = window_z_adjusted(s1["feats"][name][k][win].mean(1), mu, sd, w, nref)
                e[f"{name}_mean_z_shift"] = round(float((zc - zh).mean()), 4)
            secondary.setdefault(f"w{w}", {})[dn] = e

    return {"checks": checks, "r3_subset_sha256": r3_hash, "r3_n": len(r3), "secondary_subset_n": int(sub2.sum()),
            "groups": len(groups), "quality": quality, "r128_realisations": r128, "detectors": det,
            "detector_bootstrap_ci95": boot, "secondary_subset_detectors": secondary}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--tag", required=True)
    ap.add_argument("--i-have-explicit-approval", action="store_true")
    args = ap.parse_args()
    guard_split(args.split, args.i_have_explicit_approval)

    assert sha(ROOT / "experiments/final_evaluation/PROTOCOL_FROZEN.md") == PROTOCOL_SHA, "protocol changed"
    assert sha(ROOT / "configs/final_evaluation.json") == CONFIG_SHA, "frozen config changed"
    assert sha(ROOT / "experiments/final_evaluation/AMENDMENT_1.md") == AMENDMENT1_SHA, "amendment 1 changed"
    cfg = json.loads((ROOT / "configs/final_evaluation.json").read_text())
    for mod, key in (("monitoring", "monitoring_py_sha256"), ("encoding", "encoding_py_sha256"), ("metrics", "metrics_py_sha256"), ("retrieval", "retrieval_py_sha256")):
        assert sha(ROOT / f"sfrd/{mod}.py") == cfg["detectors"][key], f"sfrd/{mod}.py changed"
    base = json.loads((ROOT / cfg["retrieval_config"]).read_text())
    assert sha(ROOT / cfg["retrieval_config"]) == cfg["retrieval_config_sha256"]
    assert sha(ROOT / cfg["split_file"]) == cfg["split_sha256"]
    assert sha(ROOT / cfg["scenarios"]["R128"]["doc_subsets"]) == cfg["scenarios"]["R128"]["doc_subsets_sha256"]
    split_file = json.loads((ROOT / cfg["split_file"]).read_text())

    if args.split == "dev":
        eval_ids = split_file["dev"]
        subset2 = split_file["dev_option_b"]  # stand-in secondary subset for plumbing
        # Dev mode never reads test files; dev/test disjointness was verified in Exp 0 and the split is hash-frozen.
        assert len(eval_ids) == 323 and not set(eval_ids) & set(split_file["calibration"])
    else:
        from sfrd.data import load_qrels
        eval_ids = sorted(load_qrels(ROOT / base["data"]["data_dir"], "test"), key=int)
        assert len(eval_ids) == 300
        assert sha(ROOT / cfg["no_sibling_test_source"]) == cfg["no_sibling_test_source_sha256"]
        subset2 = json.loads((ROOT / cfg["no_sibling_test_source"]).read_text())["train_test_doc_sharing"]["test_query_ids_without_sibling"]
        assert len(subset2) == 104

    out_dir = ROOT / "experiments/final_evaluation" / f"{args.split}_{args.tag}"
    out_dir.mkdir(parents=True, exist_ok=False)
    if args.split == "test":
        TEST_MARKER.write_text(datetime.now(timezone.utc).isoformat())

    t0 = time.perf_counter()
    s1 = stage1(cfg, base, args.split, eval_ids, out_dir)
    (out_dir / "stage1_manifest.json").write_text(json.dumps(s1["meta"], indent=1))  # written before labels are loaded
    s2 = stage2(cfg, base, args.split, eval_ids, s1, out_dir, subset2, split_file["calibration"])
    import sentence_transformers
    import torch

    result = {"split": args.split, "tag": args.tag, "n_eval": len(eval_ids), "stage1": s1["meta"], "stage2": s2,
              "protocol_sha256": PROTOCOL_SHA, "config_sha256": CONFIG_SHA, "amendment1_sha256": AMENDMENT1_SHA,
              "environment": {"python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__,
                              "torch_threads": torch.get_num_threads(), "sentence_transformers": sentence_transformers.__version__,
                              "numpy": np.__version__},
              "runtime_s": round(time.perf_counter() - t0, 1), "utc": datetime.now(timezone.utc).isoformat(timespec="seconds")}
    (out_dir / "results.json").write_text(json.dumps(result, indent=1, default=float))
    print("done", out_dir)


if __name__ == "__main__":
    main()
