"""Post-hoc, exploratory analysis of the missed R128 full re-index (no retrieval, no models, no new runs).

Usage:
    .venv/bin/python experiments/r128_posthoc_analysis/analyze_r128.py

Reads only existing artifacts and writes analysis.json next to this script. If analysis.json already
exists (the tracked copy), the run is written to reruns/analysis.json instead (sfrd.outputs convention;
reruns/ is git-ignored), so the published result cannot be silently overwritten. It never loads an encoder,
never searches an index, and never recomputes held-out (test) retrieval outcomes. Test qrels and query
text are read only for label- and text-side descriptors (user decision A).
"""

import csv
import hashlib
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from sfrd import release_gate  # noqa: E402
from sfrd.data import load_corpus, load_qrels, load_queries  # noqa: E402
from sfrd.outputs import output_path  # noqa: E402

OUT = Path(__file__).resolve().parent
EX = ROOT / "examples/release_gate/fiqa"
EMB = ROOT / "experiments/exp7_label_only_harm/embeddings"
FGE = ROOT / "experiments/final_gate_evaluation"
STATE = "R128_f1.0"
EXPOSED_COS_GAP = 1e-5  # 1 - cos(512-token, 128-token embedding); see exposure.threshold_check


def sha_arr(a):
    """Array-content hash, as recorded by scripts/prepare_phase2_label_only.py."""
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def r(x, n=4):
    return None if x is None else round(float(x), n)


def profile(delta, healthy):
    """Distribution, cancellation and concentration summaries for one group's per-query deltas."""
    d, h = np.asarray(delta, float), np.asarray(healthy, float)
    n = len(d)
    neg, pos = np.sort(d[d < 0]), np.sort(d[d > 0])[::-1]
    loss, gain = -neg.sum(), pos.sum()
    out = {
        "n": n, "mean": r(d.mean(), 5), "healthy_mean_ndcg": r(h.mean()), "sd": r(d.std(ddof=1)), "se_iid": r(d.std(ddof=1) / math.sqrt(n), 5),
        "worse": int((d < 0).sum()), "unchanged": int((d == 0).sum()), "better": int((d > 0).sum()),
        "share_changed": r((d != 0).mean(), 3),
        "gross_loss_per_query": r(loss / n, 5), "gross_gain_per_query": r(gain / n, 5),
        "cancellation_ratio_gain_over_loss": r(gain / loss, 3) if loss else None,
        "mean_loss_given_worse": r(neg.mean()) if len(neg) else None,
        "mean_gain_given_better": r(pos.mean()) if len(pos) else None,
        "quantiles_nonzero": {str(q): r(np.quantile(d[d != 0], q)) for q in (0.05, 0.25, 0.5, 0.75, 0.95)},
        "healthy_ndcg_zero": int((h == 0).sum()),
        "healthy_ndcg_zero_better": int(((h == 0) & (d > 0)).sum()),
        "healthy_ndcg_positive_worse": int(((h > 0) & (d < 0)).sum()),
        "top5_losers_share_of_gross_loss": r(-neg[:5].sum() / loss, 3) if loss else None,
        "top10pct_losers_share_of_gross_loss": r(-neg[: max(1, len(neg) // 10)].sum() / loss, 3) if loss else None,
        "top5_gainers_share_of_gross_gain": r(pos[:5].sum() / gain, 3) if gain else None,
        # Size-comparable concentration: the most extreme 3.125% of all queries (5 of 160, 39 of 1,250).
        "top3pct_queries_share_of_gross_gain": r(pos[: round(0.03125 * n)].sum() / gain, 3) if gain else None,
        "top3pct_queries_share_of_gross_loss": r(-neg[: round(0.03125 * n)].sum() / loss, 3) if loss else None,
    }
    # Mean sensitivity to the most influential queries (diagnostic only; nothing is excluded from any rule).
    order = np.argsort(d)
    sens = {}
    for k in (1, 3, 5, 10):
        sens[f"drop_{k}_most_negative"] = r(np.delete(d, order[:k]).mean(), 5)
        sens[f"drop_{k}_most_positive"] = r(np.delete(d, order[-k:]).mean(), 5)
    out["mean_sensitivity"] = sens
    out["min_queries_to_cross_minus_0.02"] = None
    if d.mean() > -0.02:  # how many of the largest gains would have to be absent for the mean to reach -0.02
        for k in range(1, n):
            if np.delete(d, order[-k:]).mean() <= -0.02:
                out["min_queries_to_cross_minus_0.02"] = k
                break
    return out


def strat_means(delta, keys):
    """Mean delta and count per stratum label."""
    delta, keys = np.asarray(delta, float), np.asarray(keys)
    return {str(k): {"n": int((keys == k).sum()), "mean": r(delta[keys == k].mean(), 5),
                     "worse": int((delta[keys == k] < 0).sum()), "better": int((delta[keys == k] > 0).sum())}
            for k in sorted(set(keys.tolist()))}


def require(ok, what):
    """Fail fast: stop before any comparison if a provenance check does not hold."""
    if not ok:
        raise SystemExit(f"provenance check failed: {what}")


def main():
    res = {"note": "exploratory post-hoc; not confirmatory; held-out verdict remains INCONCLUSIVE"}
    cfg = json.loads((ROOT / "configs/final_gate_evaluation.json").read_text())
    parts = json.loads((ROOT / "data/splits/fiqa_phase2_partitions_seed20261008.json").read_text())["partitions"]
    primary = json.loads((ROOT / cfg["primary_canaries"]).read_text())
    samples = json.loads((ROOT / "data/splits/regression_gate_canary_samples.json").read_text())
    stage_a = json.loads((FGE / "test_final/stage_a_decisions.json").read_text())
    test_res = json.loads((FGE / "test_final/results.json").read_text())
    dry_res = json.loads((FGE / "dev_dryrun1/results.json").read_text())
    manifest = json.loads((ROOT / "experiments/exp7_label_only_harm/prepare_manifest.json").read_text())

    # ---------------- 1. Provenance and metric definitions ----------------
    prov = {}
    prov["embeddings_sha_match_exp7_manifest"] = {
        n: sha_arr(np.load(EMB / f"{n}.npy")) == manifest["sha256"][n] for n in ("corpus_512", "corpus_128")}
    cal = parts["calibration"]
    can_ids = [cal[i] for i in primary["rows"]]
    prov["canary_ids_match_primary_file"] = can_ids == primary["query_ids"] == release_gate.read_canaries(
        EX / "canaries.txt")
    train, test = load_qrels(ROOT / "data/fiqa", "train"), load_qrels(ROOT / "data/fiqa", "test")
    ex_qrels = release_gate.read_qrels(EX / "qrels.tsv")
    prov["canary_qrels_equal_official_train"] = all(ex_qrels[q] == train[q] for q in can_ids)
    rep = release_gate.evaluate_gate(release_gate.read_run(EX / "current.trec"),
                                     release_gate.read_run(EX / f"candidate_{STATE}.trec"), ex_qrels, can_ids)
    saved = stage_a[f"primary_160|{STATE}"]
    prov["canary_mean_vs_stage_a_abs_diff"] = abs(rep["mean_delta"] - saved["mean_delta"])
    prov["canary_decision_matches_stage_a"] = (rep["decision"] == "BLOCK") == saved["gate@0.02"]
    dev_rows = list(csv.DictReader(open(ROOT / "experiments/exp7_label_only_harm/per_query_dev.csv")))
    dev_ids = [x["query_id"] for x in dev_rows]
    d_dev = np.array([float(x[f"d_ndcg10_{STATE}"]) for x in dev_rows])
    h_dev = np.array([float(x["ndcg10_H"]) for x in dev_rows])
    prov["dev_ids_equal_development_partition"] = dev_ids == parts["development"]
    prov["test_results_config_sha_matches_config_file"] = test_res["config_sha256"] == hashlib.sha256(
        (ROOT / "configs/final_gate_evaluation.json").read_bytes()).hexdigest()
    prov["dev_csv_mean_vs_final_runner_dev_dryrun"] = {
        "csv": r(d_dev.mean(), 8), "runner": r(dry_res["truth"][STATE]["mean"], 8),
        "abs_diff": float(abs(d_dev.mean() - dry_res["truth"][STATE]["mean"]))}
    prov["partition_overlaps"] = {
        "calibration_development": len(set(cal) & set(parts["development"])),
        "calibration_test": len(set(cal) & set(test)), "development_test": len(set(parts["development"]) & set(test))}
    prov["metric"] = ("nDCG@10, binary gain, ideal DCG over all judged relevant docs (sfrd.metrics.ndcg_at_k) in all "
                      "three sources; canaries and development use official-train qrels, test uses official-test "
                      "qrels; delta = candidate - healthy, exact search, frozen 512-token healthy index vs 128-token "
                      "full re-index (corpus_128.npy).")
    prov["test_truth"] = test_res["truth"][STATE] | {
        "n": test_res["n_truth_queries"], "bootstrap": cfg["truth"]}
    prov["test_per_query_available"] = False
    res["provenance"] = prov
    for n, ok in prov["embeddings_sha_match_exp7_manifest"].items():
        require(ok, f"{n} array hash differs from the exp7 manifest")
    require(prov["canary_ids_match_primary_file"], "canary ids differ from the frozen primary canary file")
    require(prov["canary_qrels_equal_official_train"], "canary qrels differ from official train qrels")
    require(prov["canary_mean_vs_stage_a_abs_diff"] < 1e-12, "canary mean differs from saved stage A")
    require(prov["canary_decision_matches_stage_a"], "canary decision differs from saved stage A")
    require(prov["dev_ids_equal_development_partition"], "development csv ids differ from the partition")
    require(prov["dev_csv_mean_vs_final_runner_dev_dryrun"]["abs_diff"] < 1e-6, "development csv mean differs from runner")
    require(all(v == 0 for v in prov["partition_overlaps"].values()), "partitions overlap")
    require(prov["test_results_config_sha_matches_config_file"], "test results were not produced with this config")
    require(test_res["n_truth_queries"] == len(test) == 648, "unexpected number of test queries")

    # ---------------- 2. Per-query profiles (canaries and development only) ----------------
    pq = rep["per_query"]
    d_can = np.array([p["delta"] for p in pq])
    h_can = np.array([p["ndcg_current"] for p in pq])
    res["profile"] = {"canaries_160": profile(d_can, h_can), "development_1250": profile(d_dev, h_dev)}
    res["profile"]["canary_minus_dev_mean"] = {
        "diff": r(d_can.mean() - d_dev.mean(), 5),
        "welch_se": r(math.sqrt(d_can.var(ddof=1) / len(d_can) + d_dev.var(ddof=1) / len(d_dev)), 5)}
    res["profile"]["canary_top_contributors"] = sorted(
        [{"query_id": p["query_id"], "delta": r(p["delta"]), "healthy": r(p["ndcg_current"])} for p in pq],
        key=lambda x: x["delta"])
    res["profile"]["canary_top_contributors"] = (res["profile"]["canary_top_contributors"][:5]
                                                 + res["profile"]["canary_top_contributors"][-5:])

    # ---------------- 3. Sampling variation (existing canary sets only) ----------------
    samp = {}
    for k in (20, 40, 80, 160):
        m = np.array([stage_a[f"k{k}_s{i}|{STATE}"]["mean_delta"] for i in range(10)])
        samp[f"k{k}"] = {"means": [r(x) for x in m], "mean_of_means": r(m.mean()), "sd_of_means": r(m.std(ddof=1)),
                         "blocked_at_0.02": int((m <= -0.02).sum())}
    m160 = np.array([stage_a[f"k160_s{i}|{STATE}"]["mean_delta"] for i in range(10)])
    samp["primary_160"] = r(saved["mean_delta"], 5)
    samp["primary_above_all_10_k160"] = bool(saved["mean_delta"] > m160.max())
    samp["primary_overlap_with_each_k160_sample"] = primary["overlap_with_dev_samples"]
    fpc = math.sqrt(1 - 160 / len(cal))
    sd_ref = {"canary_sd": float(d_can.std(ddof=1)), "dev_sd": float(d_dev.std(ddof=1))}
    samp["analytic_se_160"] = {k: {"iid": r(v / math.sqrt(160), 5), "with_fpc_N1250": r(v / math.sqrt(160) * fpc, 5)}
                               for k, v in sd_ref.items()}
    ref_means = {"dev_1250": float(d_dev.mean()), "test_648": float(test_res["truth"][STATE]["mean"]),
                 "mean_of_10_k160_samples": float(m160.mean())}
    norm_cdf = lambda z: 0.5 * (1 + math.erf(z / math.sqrt(2)))
    se = float(d_dev.std(ddof=1)) / math.sqrt(160) * fpc
    samp["normal_approx_using_dev_sd_with_fpc"] = {
        "se": r(se, 5),
        **{f"z_primary_vs_{k}": r((saved["mean_delta"] - v) / se, 2) for k, v in ref_means.items()},
        **{f"P_pass_if_true_mean_is_{k}": r(1 - norm_cdf((-0.02 - v) / se), 3) for k, v in ref_means.items()}}
    t = test_res["truth"][STATE]
    t_se = (t["ci"][1] - t["ci"][0]) / (2 * 1.959964)
    samp["canary_vs_test"] = {
        "canary_ci_iid_normal": [r(saved["mean_delta"] - 1.959964 * d_can.std(ddof=1) / math.sqrt(160)),
                                 r(saved["mean_delta"] + 1.959964 * d_can.std(ddof=1) / math.sqrt(160))],
        "test_se_from_bootstrap_ci_width": r(t_se, 5),
        "canary_above_test_ci_upper": bool(saved["mean_delta"] > t["ci"][1]),
        "z_diff_independent_sets": r((saved["mean_delta"] - t["mean"])
                                     / math.sqrt(d_can.var(ddof=1) / 160 + t_se ** 2), 2)}
    samp["normal_approx_status"] = ("modelled under the normal approximation and the caveats below; "
                                    "not an empirical or validated miss rate")
    samp["assumption_caveats"] = [
        "per-query deltas are zero-inflated and heavy-tailed, so a normal approximation for a 160-mean is rough",
        "development SD is used as a proxy for the calibration pool; their distributions may differ",
        "the 10 k=160 samples overlap each other and the primary set (about 20-26 shared queries each)",
        "the 10 samples are one realisation each from a finite 1,250-query pool; their SD is itself noisy",
        "the test CI is a query bootstrap of one fixed 648-query set, not a sampling distribution of canary sets"]
    res["sampling"] = samp

    # Is the primary set optimistic for every state, or mainly for R128 full? (existing stage-A means only)
    names = sorted({k.split("|", 1)[1] for k in stage_a if k.startswith("primary_160|")})
    xs = []
    for nm in names:
        sm = np.array([stage_a[f"k160_s{i}|{nm}"]["mean_delta"] for i in range(10)])
        prim, tru = stage_a[f"primary_160|{nm}"]["mean_delta"], test_res["truth"][nm]["mean"]
        xs.append({"state": nm, "primary": r(prim), "mean_10_k160": r(sm.mean()), "sd_10_k160": r(sm.std(ddof=1)),
                   "primary_minus_samples": r(prim - sm.mean()), "primary_minus_test": r(prim - tru),
                   "test": r(tru)})
    gaps = np.array([x["primary_minus_samples"] for x in xs if x["sd_10_k160"] and x["sd_10_k160"] > 0])
    res["primary_set_across_states"] = {
        "n_states_with_sample_variation": int(len(gaps)),
        "median_primary_minus_samples": r(np.median(gaps), 5),
        "share_states_primary_above_samples_mean": r((gaps > 0).mean(), 3),
        "largest_positive_gaps": sorted(xs, key=lambda x: -(x["primary_minus_samples"] or 0))[:6],
        "r128_family": [x for x in xs if x["state"].startswith("R128")]}

    # ---------------- 4. Exposure and query characteristics ----------------
    a, b = np.load(EMB / "corpus_512.npy"), np.load(EMB / "corpus_128.npy")
    gap = 1 - (a * b).sum(1) / (np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1))
    exposed = gap > EXPOSED_COS_GAP
    doc_ids = sorted(load_corpus(ROOT / "data/fiqa"), key=int)
    pos = {d: i for i, d in enumerate(doc_ids)}
    identical = (a == b).all(1)
    require(not (identical & exposed).any(), "a bitwise-identical row is above the exposure threshold")
    res["exposure_definition"] = {
        "rule": f"a document is exposed iff 1 - cos(512-token emb, 128-token emb) > {EXPOSED_COS_GAP}",
        "meaning": "its embedding changed under the 128-token re-index (proxy for truncation); NOT harm",
        "threshold_check": {f"gap>{t}": int((gap > t).sum()) for t in (0, 1e-7, 1e-6, 1e-5, 1e-4, 1e-3)},
        "threshold_check_note": ("gap is computed in float32, so bitwise-identical rows can show a gap of about "
                                 "1e-7 from rounding; the row counts below are exact"),
        "n_docs": int(len(a)), "bitwise_identical_rows": int(identical.sum()),
        "nonidentical_rows": int((~identical).sum()), "exposed_docs": int(exposed.sum()),
        "nonidentical_below_threshold": int((~identical & ~exposed).sum()),
        "share_corpus_exposed": r(exposed.mean(), 3)}
    queries = load_queries(ROOT / "data/fiqa")

    def label_side(ids, qrels):
        rel = [[d for d, v in qrels[q].items() if v > 0] for q in ids]
        n_rel = np.array([len(x) for x in rel])
        frac = np.array([np.mean([exposed[pos[d]] for d in x]) for x in rel])
        cls = np.where(frac == 0, "none", np.where(frac == 1, "all", "some"))
        qlen = np.array([len(queries[q].split()) for q in ids])
        rel_gap = np.array([np.mean([gap[pos[d]] for d in x]) for x in rel])
        return {"n_rel": n_rel, "frac": frac, "cls": cls, "qlen": qlen, "rel_gap": rel_gap}

    test_ids = sorted(test, key=int)
    groups = {"canaries_160": label_side(can_ids, train), "development_1250": label_side(dev_ids, train),
              "test_648": label_side(test_ids, test)}
    desc = {}
    for g, v in groups.items():
        desc[g] = {"n": len(v["cls"]), "mean_n_relevant": r(v["n_rel"].mean(), 2),
                   "share_single_relevant": r((v["n_rel"] == 1).mean(), 3),
                   "mean_frac_relevant_exposed": r(v["frac"].mean(), 3),
                   "relevant_exposure_class_share": {c: r((v["cls"] == c).mean(), 3) for c in ("none", "some", "all")},
                   "mean_relevant_cos_gap": r(v["rel_gap"].mean(), 4),
                   "median_query_words": float(np.median(v["qlen"])), "mean_query_words": r(v["qlen"].mean(), 1)}
    res["label_text_side_descriptors"] = desc

    # Retrieval-side exposure from existing healthy runs (canaries and development only).
    cur = release_gate.read_run(EX / "current.trec")
    cand = release_gate.read_run(EX / f"candidate_{STATE}.trec")
    runs = np.load(ROOT / "experiments/exp7_label_only_harm/runs_top100_indices.npz")
    top_exp_can = np.array([np.mean([exposed[pos[d]] for d in cur[q]]) for q in can_ids])
    top_exp_dev = exposed[runs["H"][:, :10]].mean(1)
    chg_can = np.array([set(cur[q]) != set(cand[q]) for q in can_ids])
    chg_dev = np.array([set(x) != set(y) for x, y in zip(runs["H"][:, :10], runs[STATE][:, :10])])
    res["retrieval_side_exposure"] = {
        "canaries_160": {"mean_frac_healthy_top10_exposed": r(top_exp_can.mean(), 3),
                         "share_top10_set_changed": r(chg_can.mean(), 3)},
        "development_1250": {"mean_frac_healthy_top10_exposed": r(top_exp_dev.mean(), 3),
                             "share_top10_set_changed": r(chg_dev.mean(), 3)}}

    # Within-group association of delta with exposure and floor (descriptive; canaries and development).
    floor = lambda h: np.where(h == 0, "floor", "above_floor")
    within = {}
    for g, d, h in (("canaries_160", d_can, h_can), ("development_1250", d_dev, h_dev)):
        cls = groups[g]["cls"]
        within[g] = {"by_relevant_exposure": strat_means(d, cls), "by_floor": strat_means(d, floor(h)),
                     "by_floor_x_exposure": strat_means(d, np.char.add(np.char.add(floor(h), "|"), cls))}
    res["within_group"] = within

    # Composition check: development stratum means reweighted to another group's stratum shares.
    dev_cls, dev_fl = groups["development_1250"]["cls"], floor(h_dev)
    dev_by = {c: d_dev[dev_cls == c].mean() for c in ("none", "some", "all")}
    dev_by2 = {(f, c): d_dev[(dev_fl == f) & (dev_cls == c)].mean() for f in ("floor", "above_floor")
               for c in ("none", "some", "all") if ((dev_fl == f) & (dev_cls == c)).any()}
    comp = {}
    for g in ("canaries_160", "test_648"):
        cls = groups[g]["cls"]
        comp[f"dev_means_reweighted_to_{g}_relevant_exposure"] = r(sum(dev_by[c] * (cls == c).mean()
                                                                      for c in dev_by), 5)
    can_cls, can_fl = groups["canaries_160"]["cls"], floor(h_can)
    comp["dev_means_reweighted_to_canary_floor_x_exposure"] = r(sum(
        v * ((can_fl == f) & (can_cls == c)).mean() for (f, c), v in dev_by2.items()), 5)
    comp["note"] = ("standardisation of development stratum means to another group's composition; "
                    "descriptive only, strata fixed before looking (3 relevant-exposure classes, floor yes/no)")
    # Gap decomposition by healthy floor: mean = share_floor * mean_floor + share_above * mean_above.
    dec = {}
    for g, d, h in (("canaries_160", d_can, h_can), ("development_1250", d_dev, h_dev)):
        f0 = h == 0
        dec[g] = {"share_floor": r(f0.mean(), 3), "mean_floor": r(d[f0].mean(), 5),
                  "floor_improved": int((d[f0] > 0).sum()), "floor_n": int(f0.sum()),
                  "floor_mean_gain_given_improved": r(d[f0 & (d > 0)].mean()),
                  "mean_above": r(d[~f0].mean(), 5), "floor_improved_rate": r((d[f0] > 0).mean(), 3),
                  "above_worse_rate": r((d[~f0] < 0).mean(), 3), "above_better_rate": r((d[~f0] > 0).mean(), 3)}
    c, v = dec["canaries_160"], dec["development_1250"]
    dec["gap_terms_at_canary_shares"] = {
        "floor_term": r(c["share_floor"] * (c["mean_floor"] - v["mean_floor"]), 5),
        "above_floor_term": r((1 - c["share_floor"]) * (c["mean_above"] - v["mean_above"]), 5),
        "share_term": r((c["share_floor"] - v["share_floor"]) * (v["mean_floor"] - v["mean_above"]), 5)}
    dec["expected_canary_floor_improvers_at_dev_rate"] = r(c["floor_n"] * v["floor_improved_rate"], 1)
    dec["status"] = "post-hoc subgroup description; exploratory, not a causal explanation"
    comp["floor_decomposition"] = dec
    res["composition"] = comp

    output_path(OUT / "analysis.json").write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
