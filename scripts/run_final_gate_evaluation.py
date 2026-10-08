"""Regression gate: guarded one-shot held-out evaluation (follows PROTOCOL_FROZEN.md).

Dev dry run (plumbing only; the 1,250 development queries stand in for the test truth set):
    HF_HOME=.hf_cache HF_HUB_OFFLINE=1 .venv/bin/python scripts/run_final_gate_evaluation.py --split dev --tag dev_dryrun1

Held-out run (once, only with explicit user approval):
    SFRD_GATE_TEST_APPROVED=YES HF_HOME=.hf_cache HF_HUB_OFFLINE=1 \
        .venv/bin/python scripts/run_final_gate_evaluation.py --split test --tag test_final --i-have-explicit-approval

Stage A (canary side) builds every update state, retrieves the calibration queries, computes gate and
baseline decisions from calibration labels only, and writes + hashes them. Stage B (truth side) loads the
truth queries and their qrels only afterwards, retrieves them under every state and applies §7.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402

from sfrd.data import load_corpus, load_qrels, load_queries  # noqa: E402
from sfrd.encoding import encode, l2_normalize_rows, load_tasb  # noqa: E402
from sfrd.metrics import ndcg_at_k  # noqa: E402
from run_phase2_label_only import IVF, idm_index, r128_index, subset  # noqa: E402
from run_phase2_pilot_features import fast_exact_search  # noqa: E402

OUT = ROOT / "experiments/final_gate_evaluation"
PROTOCOL_SHA256 = "5fbdbcfbcb28291fc8ba402e57cd85c25b7146a6617ad8e396a26036c2985be2"
CONFIG_SHA256 = "d77725d75c1502e477440234e353089708a418b37ec647d45c34812253d3a126"
CONFIG_PATH = ROOT / "configs/final_gate_evaluation.json"
TEST_MARKER = OUT / "GATE_TEST_EXECUTED"
KNOWN = ("M1", "R128", "IDM")
DETECTORS = ("gate", "A3", "S1", "S2")


class GateTestNotApproved(RuntimeError):
    pass


def guard_split(split, approved_flag, env=os.environ, marker=None):
    """Refuse test execution unless every explicit approval condition holds and it has never run."""
    marker = TEST_MARKER if marker is None else marker
    if split == "dev":
        return
    if split != "test":
        raise ValueError(split)
    if not approved_flag or env.get("SFRD_GATE_TEST_APPROVED") != "YES":
        raise GateTestNotApproved("test requires --i-have-explicit-approval and SFRD_GATE_TEST_APPROVED=YES")
    if marker.exists():
        raise GateTestNotApproved(f"held-out gate test already executed ({marker}); one run allowed")


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


# ---------------------------------------------------------------- update states

def update_states(cfg):
    """(name, group, severity, realisation id) for all 109 states, in protocol order."""
    st = cfg["states"]
    out = [(c, "controls", None, c) for c in st["controls"]]
    out += [(f"M1_p{p}", "M1", p, "M1") for p in st["M1"]["grid"]]
    out += [("R128_f1.0", "R128", 1.0, "R128_full")]
    out += [(f"R128_f{f}_s{s}", "R128", f, f"R128_s{s}") for f in st["R128"]["grid"] for s in range(st["R128"]["seeds"])]
    out += [(f"IDM_f{f}_s{s}", "IDM", f, f"IDM_s{s}") for f in st["IDM"]["grid"] for s in range(st["IDM"]["seeds"])]
    out += [(f"SHARD_m{m}_s{s}", "SHARD", m, f"SHARD_s{s}") for m in st["SHARD"]["lost"] for s in range(st["SHARD"]["seeds"])]
    return out


def routed(ids, p, seed):
    return np.array([np.random.default_rng([seed, int(q)]).random() < p for q in ids])


def shard_keep(n_docs, n_shards, m, seed_base, s):
    """Keep-mask after losing shards 0..m-1 of a seeded permutation split into n_shards equal shards."""
    shards = np.array_split(np.random.default_rng(seed_base + s).permutation(n_docs), n_shards)
    keep = np.ones(n_docs, dtype=bool)
    for sh in shards[:m]:
        keep[sh] = False
    return keep


class Retriever:
    def __init__(self, cfg, healthy, short, doc_ids):
        self.cfg, self.healthy, self.short = cfg, healthy, short
        self.desc_pos = np.empty(len(doc_ids), dtype=np.int64)
        self.desc_pos[np.argsort(np.array(doc_ids, dtype=object))[::-1]] = np.arange(len(doc_ids))
        a = cfg["ann"]
        self.ivf = IVF(healthy, doc_ids, a["n_clusters"], a["kmeans_seed"])

    def search(self, q, index, keep=None):
        if keep is None:
            idx, sc = fast_exact_search(q, index, self.desc_pos)
            return idx[:, :10], sc[:, :10]
        rows = np.flatnonzero(keep)
        idx, sc = fast_exact_search(q, index[rows], self.desc_pos[rows])
        return rows[idx[:, :10]], sc[:, :10]

    def run_all(self, states, q_cls, q_mean, ids):
        """Top-10 indices and scores per state for one query set."""
        st = self.cfg["states"]
        h_top, h_sc = self.search(q_cls, self.healthy)
        m_top, m_sc = self.search(q_mean, self.healthy)
        top, sc = {"H": h_top}, {"H": h_sc}
        for name, group, sev, _ in states:
            if name == "NOOP":
                top[name], sc[name] = self.search(q_cls, self.healthy)
            elif name == "C1":
                top[name], sc[name] = self.search(l2_normalize_rows(q_cls), self.healthy)
            elif name == "ANN":
                idx = self.ivf.search(q_cls, self.cfg["ann"]["nprobe"])[:, :10]
                top[name], sc[name] = idx, np.stack([self.healthy[idx[i]] @ q_cls[i] for i in range(len(q_cls))])
            elif group == "M1":
                r = routed(ids, sev, st["M1"]["routing_seed"])[:, None]
                top[name], sc[name] = np.where(r, m_top, h_top), np.where(r, m_sc, h_sc)
            elif name == "R128_f1.0":
                top[name], sc[name] = self.search(q_cls, self.short)
            elif group == "R128":
                s = int(name.rsplit("_s", 1)[1])
                top[name], sc[name] = self.search(q_cls, r128_index(self.healthy, self.short, sev, st["R128"]["seed_base"] - 1000 + s))
            elif group == "IDM":
                s = int(name.rsplit("_s", 1)[1])
                top[name], sc[name] = self.search(q_cls, idm_index(self.healthy, sev, st["IDM"]["seed_base"] - 2000 + s))
            elif group == "SHARD":
                s = int(name.rsplit("_s", 1)[1])
                keep = shard_keep(len(self.healthy), st["SHARD"]["n_shards"], sev, st["SHARD"]["seed_base"], s)
                top[name], sc[name] = self.search(q_cls, self.healthy, keep)
        assert np.array_equal(top["NOOP"], h_top)
        return top, sc


def ndcg_delta(top, ids, qrels, doc_ids):
    nd = lambda t: np.array([ndcg_at_k([doc_ids[j] for j in row], qrels[q], 10) for q, row in zip(ids, t)])
    h = nd(top["H"])
    return {name: nd(t) - h for name, t in top.items() if name != "H"}


# ---------------------------------------------------------------- §7 metrics and verdict

def group_rates(blocked, harmful, ambiguous, states, exclude_ambiguous):
    """Per-group miss / false-block numerators, denominators, rates (None if undefined) and realisation counts."""
    out = {}
    for g in ("controls",) + KNOWN + ("SHARD",):
        members = [(n, r) for n, grp, _, r in states if grp == g and not (exclude_ambiguous and ambiguous[n])]
        h = [(n, r) for n, r in members if harmful[n]]
        nh = [(n, r) for n, r in members if not harmful[n]]
        missed = sum(not blocked[n] for n, _ in h)
        fblock = sum(blocked[n] for n, _ in nh)
        all_members = [n for n, grp, _, _ in states if grp == g]
        out[g] = {
            "harmful": len(h), "missed": missed, "miss_rate": missed / len(h) if h else None,
            "non_harmful": len(nh), "false_blocked": fblock, "false_block_rate": fblock / len(nh) if nh else None,
            "harmful_realisations": len({r for _, r in h}), "non_harmful_realisations": len({r for _, r in nh}),
            "single_realisation_harmful_evidence": len({r for _, r in h}) == 1,
            "ambiguous_share": sum(ambiguous[n] for n in all_members) / len(all_members),
        }
    miss = [out[g]["miss_rate"] for g in KNOWN if out[g]["miss_rate"] is not None]
    fb = [out[g]["false_block_rate"] for g in KNOWN + ("controls",) if out[g]["false_block_rate"] is not None]
    macro_miss = float(np.mean(miss)) if miss else None
    macro_fb = float(np.mean(fb)) if fb else None
    ber = 0.5 * (macro_miss + macro_fb) if macro_miss is not None and macro_fb is not None else None
    return {"groups": out, "macro_miss": macro_miss, "macro_false_block": macro_fb, "ber": ber,
            "n_known_families_with_miss_rate": len(miss)}


def go_conditions(gate, baselines, vcfg, shard_min):
    lim = vcfg["go_limit"]
    sh = gate["groups"]["SHARD"]
    checks = {
        "ber_below_each_baseline": gate["ber"] is not None and all(
            b["ber"] is not None and gate["ber"] < b["ber"] for b in baselines.values()),
        "macro_miss_le_limit": gate["macro_miss"] is not None and gate["macro_miss"] <= lim,
        "macro_false_block_le_limit": gate["macro_false_block"] is not None and gate["macro_false_block"] <= lim,
        "known_families_with_miss_rate": gate["n_known_families_with_miss_rate"] >= vcfg["min_known_families_with_miss_rate"],
        "shard_evaluable": sh["harmful_realisations"] >= shard_min and sh["non_harmful_realisations"] >= shard_min,
        "shard_miss_le_limit": sh["miss_rate"] is not None and sh["miss_rate"] <= lim,
        "shard_false_block_le_limit": sh["false_block_rate"] is not None and sh["false_block_rate"] <= lim,
    }
    return checks


def known_limits_met(m, lim):
    return m["macro_miss"] is not None and m["macro_false_block"] is not None and \
        m["macro_miss"] <= lim and m["macro_false_block"] <= lim


def verdict(sanity_ok, gate_a, gate_b, base_a, base_b, robust_passes, vcfg):
    if not sanity_ok:
        return "STOP_INVESTIGATE", {"reason": "gate blocked NOOP or C1"}
    defined = [b["ber"] for b in base_a.values() if b["ber"] is not None]
    nogo = {
        "ber_not_below_best_baseline": gate_a["ber"] is not None and bool(defined) and gate_a["ber"] >= min(defined),
        "macro_miss_gt_nogo": gate_a["macro_miss"] is not None and gate_a["macro_miss"] > vcfg["nogo_limit"],
        "macro_false_block_gt_nogo": gate_a["macro_false_block"] is not None and gate_a["macro_false_block"] > vcfg["nogo_limit"],
    }
    shard_min = vcfg["shard_min_realisations_each_class"]
    go_a = go_conditions(gate_a, base_a, vcfg, shard_min)
    go_b = go_conditions(gate_b, base_b, vcfg, shard_min)
    fam_inconclusive = {g: gate_a["groups"][g]["ambiguous_share"] > vcfg["family_ambiguous_max_share"]
                        for g in KNOWN + ("SHARD",)}
    detail = {"nogo_checks": nogo, "go_checks_excluding_ambiguous": go_a, "go_checks_all_point_truth": go_b,
              "family_inconclusive": fam_inconclusive, "robustness_samples_meeting_limits": robust_passes}
    if any(nogo.values()):
        return "NO-GO", detail
    go = all(go_a.values()) and all(go_b.values()) and not any(fam_inconclusive.values()) and \
        robust_passes >= vcfg["robustness_min_samples"]
    if go:
        return "GO", detail
    if all(go_a.values()) and not all(go_b.values()):
        detail["note"] = "GO conditions hold only with ambiguous states excluded"
    return "INCONCLUSIVE", detail


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--i-have-explicit-approval", action="store_true")
    args = ap.parse_args()
    guard_split(args.split, args.i_have_explicit_approval)
    assert sha_file(OUT / "PROTOCOL_FROZEN.md") == PROTOCOL_SHA256, "protocol changed"
    assert sha_file(CONFIG_PATH) == CONFIG_SHA256, "config changed"
    cfg = json.loads(CONFIG_PATH.read_text())
    manifest_path = ROOT / "data/splits/fiqa_phase2_partitions_seed20261008.json"
    assert sha_file(manifest_path) == cfg["partition_manifest_sha256"]
    parts = json.loads(manifest_path.read_text())["partitions"]
    out_dir = OUT / args.tag
    out_dir.mkdir(parents=True, exist_ok=False)
    if args.split == "test":
        TEST_MARKER.write_text(datetime.now(timezone.utc).isoformat() + "\n")

    states = update_states(cfg)
    assert len(states) == 109
    base = json.loads((ROOT / "configs/exp1_baseline.json").read_text())
    corpus = load_corpus(ROOT / "data/fiqa")
    queries = load_queries(ROOT / "data/fiqa")
    doc_ids = sorted(corpus, key=int)
    healthy = np.load(ROOT / "experiments/exp7_label_only_harm/embeddings/corpus_512.npy")
    short = np.load(ROOT / "experiments/exp7_label_only_harm/embeddings/corpus_128.npy")
    tasb, tasb_mean = load_tasb(base["model"], "cls"), load_tasb(base["model"], "mean")
    bs = base["encoding"]["batch_size"]
    retr = Retriever(cfg, healthy, short, doc_ids)
    all_train = load_qrels(ROOT / "data/fiqa", "train")
    t0 = time.perf_counter()

    # ---------------- Stage A: canary side (calibration labels only) ----------------
    cal = parts["calibration"]
    assert not set(cal) & set(parts["healthy_validation"])
    primary = json.loads((ROOT / cfg["primary_canaries"]).read_text())
    samples = json.loads((ROOT / cfg["robustness_canaries"]).read_text())["samples"]
    assert [cal[i] for i in primary["rows"]] == primary["query_ids"]
    canary_sets = {"primary_160": primary["rows"]}
    canary_sets.update({f"k{k}_s{i}": rows for k, smp in samples.items() for i, rows in enumerate(smp)})
    cal_cls = encode(tasb, [queries[q] for q in cal], bs)
    cal_mean = encode(tasb_mean, [queries[q] for q in cal], bs)
    cal_top, cal_sc = retr.run_all(states, cal_cls, cal_mean, cal)
    cal_delta = ndcg_delta(cal_top, cal, {q: all_train[q] for q in cal}, doc_ids)
    pos = {q: i for i, q in enumerate(cal)}
    pool = np.array([pos[q] for q in parts["calibration_window_pool"]])
    feat = lambda s: {"S1": s[:, 0].astype(np.float64), "S2": ((s[:, 0] - s[:, 9]) / s[:, 0]).astype(np.float64)}
    hf = feat(cal_sc["H"])
    ref = {f: (hf[f][pool].mean(), hf[f][pool].std(ddof=1), len(pool)) for f in ("S1", "S2")}
    decisions = {}
    for cname, rows in canary_sets.items():
        rows = np.array(rows)
        for name, _, _, _ in states:
            f = feat(cal_sc[name])
            d = {"mean_delta": float(cal_delta[name][rows].mean())}
            for delta in [cfg["delta"]] + cfg["delta_sensitivity"]:
                d[f"gate@{delta}"] = d["mean_delta"] <= -delta
            for sig in ("S1", "S2"):
                mu, sd, n = ref[sig]
                d[sig] = bool(abs((f[sig][rows].mean() - mu) / (sd * np.sqrt(1 / len(rows) + 1 / n))) > 1.959964)
            d["A3"] = bool((cal_top[name][rows] != cal_top["H"][rows]).any())
            decisions[f"{cname}|{name}"] = d
    stage_a_seconds = time.perf_counter() - t0
    dec_path = out_dir / "stage_a_decisions.json"
    dec_path.write_text(json.dumps(decisions, sort_keys=True) + "\n")
    stage_a = {"stage_a_sha256": sha_file(dec_path), "written_utc": datetime.now(timezone.utc).isoformat(),
               "n_states": len(states), "n_canary_sets": len(canary_sets), "seconds": round(stage_a_seconds, 1)}
    (out_dir / "stage_a_manifest.json").write_text(json.dumps(stage_a, indent=1) + "\n")
    print("stage A", stage_a, flush=True)

    # ---------------- Stage B: truth side (loaded only now) ----------------
    if args.split == "test":
        truth_qrels = load_qrels(ROOT / "data/fiqa", "test")
        truth_ids = sorted(truth_qrels, key=int)
    else:
        truth_ids = parts["development"]
        truth_qrels = {q: all_train[q] for q in truth_ids}
    assert not set(truth_ids) & set(cal)
    t_cls = encode(tasb, [queries[q] for q in truth_ids], bs)
    t_mean = encode(tasb_mean, [queries[q] for q in truth_ids], bs)
    plumbing = {}
    if args.split == "dev":
        plumbing["dev_cls_matches_label_only_encoding"] = bool(np.array_equal(
            t_cls, np.load(ROOT / "experiments/exp7_label_only_harm/embeddings/dev_cls.npy")))
    t_top, _ = retr.run_all(states, t_cls, t_mean, truth_ids)
    t_delta = ndcg_delta(t_top, truth_ids, truth_qrels, doc_ids)
    rng = np.random.default_rng(cfg["truth"]["bootstrap_seed"])
    boot = rng.integers(0, len(truth_ids), size=(cfg["truth"]["bootstrap_B"], len(truth_ids)))
    truth = {}
    for name, _, _, _ in states:
        x = t_delta[name]
        bm = x[boot].mean(axis=1)
        truth[name] = {"mean": float(x.mean()), "ci": [float(np.quantile(bm, 0.025)), float(np.quantile(bm, 0.975))]}

    def evaluate(delta, cname, detector):
        harmful = {n: truth[n]["mean"] <= -delta for n, _, _, _ in states}
        ambiguous = {n: truth[n]["ci"][0] <= -delta <= truth[n]["ci"][1] for n, _, _, _ in states}
        key = f"gate@{delta}" if detector == "gate" else detector
        blocked = {n: decisions[f"{cname}|{n}"][key] for n, _, _, _ in states}
        return {"excluding_ambiguous": group_rates(blocked, harmful, ambiguous, states, True),
                "all_point_truth": group_rates(blocked, harmful, ambiguous, states, False),
                "ambiguous_states": {n: {"truth": truth[n], "blocked": blocked[n]} for n in ambiguous if ambiguous[n]}}

    vcfg = cfg["verdict"]
    d0 = cfg["delta"]
    primary_res = {det: evaluate(d0, "primary_160", det) for det in DETECTORS}
    sanity_ok = not decisions["primary_160|NOOP"][f"gate@{d0}"] and not decisions["primary_160|C1"][f"gate@{d0}"]
    robust = {c: evaluate(d0, c, "gate") for c in canary_sets if c != "primary_160"}
    robust_passes = sum(known_limits_met(robust[f"k{vcfg['robustness_budget']}_s{i}"]["excluding_ambiguous"], vcfg["go_limit"])
                        for i in range(10))
    v, detail = verdict(sanity_ok,
                        primary_res["gate"]["excluding_ambiguous"], primary_res["gate"]["all_point_truth"],
                        {d: primary_res[d]["excluding_ambiguous"] for d in ("A3", "S1", "S2")},
                        {d: primary_res[d]["all_point_truth"] for d in ("A3", "S1", "S2")}, robust_passes, vcfg)
    names = [n for n, _, _, _ in states]
    est = np.array([decisions[f"primary_160|{n}"]["mean_delta"] for n in names])
    tru = np.array([truth[n]["mean"] for n in names])
    budget_summary = {}
    for k in samples:
        rs = [robust[f"k{k}_s{i}"]["excluding_ambiguous"] for i in range(10)]
        budget_summary[k] = {"macro_miss": [r["macro_miss"] for r in rs], "macro_false_block": [r["macro_false_block"] for r in rs],
                             "ber": [r["ber"] for r in rs]}
    results = {
        "split": args.split, "tag": args.tag, "protocol_sha256": PROTOCOL_SHA256, "config_sha256": CONFIG_SHA256,
        "stage_a": stage_a, "plumbing": plumbing, "n_truth_queries": len(truth_ids),
        "verdict": v, "verdict_detail": detail, "sanity_gate_noop_c1_pass": sanity_ok,
        "primary": primary_res, "truth": truth,
        "delta_sensitivity": {str(d): {det: evaluate(d, "primary_160", det)["all_point_truth"] for det in DETECTORS}
                              for d in cfg["delta_sensitivity"]},
        "robustness_by_budget_excluding_ambiguous": budget_summary,
        "agreement_primary": {"spearman": float(spearmanr(est, tru).statistic), "mae": float(np.abs(est - tru).mean())},
        "seconds_total": round(time.perf_counter() - t0, 1),
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"verdict": v, "sanity": sanity_ok, "plumbing": plumbing,
                      "gate_a": {k: primary_res["gate"]["excluding_ambiguous"][k] for k in ("macro_miss", "macro_false_block", "ber")}},
                     indent=1))


if __name__ == "__main__":
    main()
