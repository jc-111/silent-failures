"""Phase 2 detection pilot, stage 2: labels, thresholds, Logistic Regression, metrics, bootstrap.

Usage (after scripts/run_phase2_pilot_features.py):
    HF_HOME=.hf_cache HF_HUB_OFFLINE=1 .venv/bin/python scripts/run_phase2_pilot_eval.py

Follows configs/phase2_pilot.json. Loads stage-1 features (hash asserted) and only then the qrels of the
development and lr_train queries. Healthy-validation and official-test queries are never loaded.
Writes experiments/exp8_detection_pilot/pilot_results.json.
"""

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sfrd.outputs import latest, output_path  # noqa: E402,F401

import numpy as np  # noqa: E402
from scipy.stats import spearmanr  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.metrics import roc_auc_score  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

from sfrd.data import load_qrels, load_queries  # noqa: E402
from sfrd.metrics import ndcg_at_k  # noqa: E402
from sfrd.monitoring import sample_windows  # noqa: E402

CFG_PATH = ROOT / "configs/phase2_pilot.json"
PILOT_SHA256 = "7dae4146272d821efa272d4d3920e91ef8adbb34e0519a208f6593b018f34056"
OUT = ROOT / "experiments/exp8_detection_pilot"
W, R_SAMPLE, Z_SIGNALS = 40, 10, ("S1", "S2", "A4r025", "A4r1")
P_GRID, R128_GRID, IDM_GRID = [0.05, 0.10, 0.25, 0.50, 1.0], [0.10, 0.25, 0.50], [0.02, 0.05, 0.10, 0.25]
PRIMARY = [("M1", 0.50), ("M1", 1.0), ("R128", 1.0), ("IDM", 0.05), ("IDM", 0.10)]
DETECTORS = ["S1", "S2", "S1_phase1", "S2_phase1", "A3", "A4r025", "A4r1", "OR", "LR"]


def sha_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sample_positions(n_windows, seed=80011):
    rng = np.random.default_rng(seed)
    return np.stack([rng.choice(W, size=R_SAMPLE, replace=False) for _ in range(n_windows)])


class Pool:
    """Per-query features and labels for one query set, for the healthy state and one condition state."""

    def __init__(self, feats, prefix, state, delta=None):
        self.h = {s: feats[f"{prefix}|H|{s}"] for s in ("S1", "S2", "A4")}
        self.f = {s: feats[f"{prefix}|{state}|{s}"] for s in ("S1", "S2", "A4")}
        self.delta = delta


class Monitor:
    def __init__(self, ref, thresholds=None, cal_pct=None, lr=None):
        self.ref, self.thr, self.cal_pct, self.lr = ref, thresholds, cal_pct, lr

    def window_signals(self, pool, windows, k, a3, positions, query_index=None):
        """Signed z per signal, A3 per window and window damage. query_index maps window positions to pool rows."""
        rows = windows if query_index is None else query_index[windows]
        exposed = np.zeros(W, dtype=bool)
        exposed[:k] = True
        out = {}
        for sig, base in (("S1", "S1"), ("S2", "S2"), ("A4r1", "A4"), ("A4r025", "A4")):
            vals = np.where(exposed, pool.f[base][rows], pool.h[base][rows])
            if sig == "A4r025":
                vals, w_eff = np.take_along_axis(vals, positions, axis=1), R_SAMPLE
            else:
                w_eff = W
            mu, sd, n = self.ref[base]
            out[sig] = (vals.mean(axis=1) - mu) / (sd * np.sqrt(1 / w_eff + 1 / n))
        out["A3"] = a3
        if pool.delta is not None:
            out["damage"] = np.where(exposed, pool.delta[rows], 0.0).mean(axis=1)
        return out

    def scores(self, sig):
        s = {"S1": np.abs(sig["S1"]), "S2": np.abs(sig["S2"]), "A4r025": np.abs(sig["A4r025"]),
             "A4r1": np.abs(sig["A4r1"]), "A3": sig["A3"]}
        s["S1_phase1"], s["S2_phase1"] = s["S1"], s["S2"]
        if self.cal_pct is not None:
            s["OR"] = np.max([np.searchsorted(self.cal_pct[x], s[x], side="right") / len(self.cal_pct[x])
                              for x in ("S1", "S2", "A4r025")], axis=0) + (sig["A3"] > 0)
        if self.lr is not None:
            s["LR"] = {name: m.predict_proba(lr_features(sig))[:, 1] for name, m in self.lr.items()}
        return s

    def alarms(self, s):
        a = {d: s[d] > self.thr[d] for d in ("S1", "S2", "A4r025", "A4r1", "OR")}
        a["S1_phase1"], a["S2_phase1"] = s["S1"] > 1.959964, s["S2"] > 1.959964
        a["A3"] = s["A3"] > 0
        a["LR"] = {name: v > self.thr[f"LR|{name}"] for name, v in s["LR"].items()}
        return a


def lr_features(sig):
    return np.column_stack([sig["S1"], sig["S2"], sig["A4r025"], sig["A3"]])


def a3_per_window(change, p, n_windows, full=False):
    """A3 per check: canaries exposed independently with probability p (query-side) or all (state-level)."""
    if full or p >= 1.0:
        return np.full(n_windows, change.mean())
    out = np.empty(n_windows)
    for i in range(n_windows):
        u = np.random.default_rng(80031 + i).random(len(change))
        out[i] = (change * (u < p)).mean()
    return out


def auroc(score, label):
    if label.all() or not label.any():
        return None
    return float(roc_auc_score(label, score))


def summarise(scores, alarms, damage, delta, lr_name):
    harmful = damage <= -delta
    res = {"n": int(len(damage)), "n_harmful": int(harmful.sum()), "mean_damage": float(damage.mean())}
    for d in DETECTORS:
        sc = scores[d][lr_name] if d == "LR" else scores[d]
        al = alarms[d][lr_name] if d == "LR" else alarms[d]
        r = {"alarm": float(al.mean()), "harm_auroc": auroc(sc, harmful),
             "tpr": float(al[harmful].mean()) if harmful.any() else None,
             "nonharm_alarm": float(al[~harmful].mean()) if (~harmful).any() else None}
        if np.ptp(sc) > 0 and np.ptp(damage) > 0:
            r["spearman_score_damage"] = float(spearmanr(sc, damage).statistic)
        res[d] = r
    return res


def main():
    assert sha_file(CFG_PATH) == PILOT_SHA256
    meta = json.loads(latest(OUT / "stage1_manifest.json").read_text())
    assert meta["pilot_sha256"] == PILOT_SHA256
    assert sha_file(OUT / "stage1_features.npz") == meta["stage1_sha256"], "stage-1 features changed"
    feats = dict(np.load(OUT / "stage1_features.npz"))
    manifest = json.loads((ROOT / "data/splits/fiqa_phase2_partitions_seed20261008.json").read_text())["partitions"]
    dev, lr_ids = manifest["development"], manifest["lr_train"]
    canaries = json.loads((ROOT / "data/splits/fiqa_phase2_canary_sets_seed70003.json").read_text())
    corpus_ids = sorted((json.loads(line)["_id"] for line in open(ROOT / "data/fiqa/corpus.jsonl")), key=int)

    # ---- labels (loaded only now; restricted to development and lr_train) ----
    all_train = load_qrels(ROOT / "data/fiqa", "train")
    qrels = {q: all_train[q] for q in dev + lr_ids}

    def ndcg(prefix, state, ids):
        return np.array([ndcg_at_k([corpus_ids[j] for j in row], qrels[q], 10)
                         for q, row in zip(ids, feats[f"{prefix}|{state}|top10"])])

    dev_states, train_states = meta["dev_states"], meta["train_states"]
    dev_h, lr_h = ndcg("dev", "H", dev), ndcg("lr", "H", lr_ids)
    dev_delta = {s: ndcg("dev", s, dev) - dev_h for s in dev_states}
    lr_delta = {s: ndcg("lr", s, lr_ids) - lr_h for s in train_states}
    with open(ROOT / "experiments/exp7_label_only_harm/per_query_dev.csv") as f:
        header = f.readline().strip().split(",")
        rows = [line.strip().split(",") for line in f]
    for s in dev_states:
        if s != "H":
            col = header.index(f"d_ndcg10_{s}")
            assert np.allclose([float(r[col]) for r in rows], dev_delta[s], atol=1e-6), s

    # ---- reference and healthy calibration windows ----
    ref = {}
    for s in ("S1", "S2", "A4"):
        x = feats[f"calpool|H|{s}"]
        ref[s] = (float(x.mean()), float(x.std(ddof=1)), len(x))
    cal_pool = Pool(feats, "calpool", "H")
    cal_windows = sample_windows(len(manifest["calibration_window_pool"]), W, 1000, np.random.default_rng(80001))
    pos1000 = sample_positions(1000)
    mon = Monitor(ref)
    cal_sig = mon.window_signals(cal_pool, cal_windows, 0, np.zeros(1000), pos1000)
    cal_scores = mon.scores(cal_sig)
    thr = {d: float(np.quantile(cal_scores[d], 0.95)) for d in ("S1", "S2", "A4r025", "A4r1")}
    cal_pct = {d: np.sort(cal_scores[d]) for d in ("S1", "S2", "A4r025")}
    mon.cal_pct = cal_pct
    thr["OR"] = float(np.quantile(mon.scores(cal_sig)["OR"], 0.95))

    # ---- Logistic Regression on lr_train windows ----
    train_cfgs = [("H", 0.0)] + [("C1", p) for p in P_GRID] + [("M1", p) for p in P_GRID]
    train_cfgs += [(s, 1.0) for s in train_states if s.startswith("R128_f0")] + [("R128_f1.0", 1.0)]
    train_cfgs += [(s, 1.0) for s in train_states if s.startswith("IDM")] + [("ANN", 1.0)]
    Xs, ys, fams = [], [], []
    pos300 = sample_positions(300)
    for i, (state, p) in enumerate(train_cfgs):
        windows = sample_windows(len(lr_ids), W, 300, np.random.default_rng(80002 + i))
        k = int(round(p * W)) if state in ("M1", "C1") else (0 if state == "H" else W)
        change = feats[f"canaryprimary|{state}|A3"]
        a3 = a3_per_window(change, p, 300, full=state not in ("M1", "C1")) if state != "H" else np.zeros(300)
        sig = mon.window_signals(Pool(feats, "lr", state, lr_delta[state]), windows, k, a3, pos300)
        Xs.append(lr_features(sig))
        ys.append(sig["damage"] <= -0.02)
        fams += [state.split("_")[0]] * 300
    X, y, fams = np.vstack(Xs), np.concatenate(ys), np.array(fams)
    models, lr_train_info = {}, {}
    for name, drop in (("all", None), ("noM1", "M1"), ("noR128", "R128"), ("noIDM", "IDM")):
        keep = fams != drop
        m = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
        m.fit(X[keep], y[keep])
        models[name] = m
        lr_train_info[name] = {"n_windows": int(keep.sum()), "n_harmful": int(y[keep].sum()),
                               "coef_standardised": [round(float(c), 4) for c in m[-1].coef_[0]]}
    mon.lr = models
    cal_lr = mon.scores(cal_sig)["LR"]
    for name in models:
        thr[f"LR|{name}"] = float(np.quantile(cal_lr[name], 0.95))
    mon.thr = thr

    # ---- development evaluation configurations ----
    overlapping = sample_windows(len(dev), W, 1000, np.random.default_rng(70001))
    disjoint = np.random.default_rng(70002).permutation(len(dev))[:1240].reshape(31, W)
    pos31 = sample_positions(31)
    from transformers import AutoTokenizer
    base = json.loads((ROOT / "configs/exp1_baseline.json").read_text())["model"]
    tok = AutoTokenizer.from_pretrained(base["name"], revision=base["revision"])
    queries = load_queries(ROOT / "data/fiqa")
    qlen = np.array([len(tok(queries[q])["input_ids"]) for q in dev])
    order = np.argsort(qlen, kind="stable")
    quart = len(dev) // 4
    qmix_pools = {"QMIX_short": order[:quart], "QMIX_long": order[-quart:]}

    def configs():
        yield "H", "H", 0.0, None
        for fam in ("M1", "C1"):
            for p in P_GRID:
                yield f"{fam}_p{p}", fam, p, None
        yield "R128_f1.0", "R128_f1.0", 1.0, None
        for f in R128_GRID:
            for s in range(10):
                yield f"R128_f{f}_s{s}", f"R128_f{f}_s{s}", 1.0, None
        for f in IDM_GRID:
            for s in range(10):
                yield f"IDM_f{f}_s{s}", f"IDM_f{f}_s{s}", 1.0, None
        yield "ANN", "ANN", 1.0, None
        for name, pool in qmix_pools.items():
            yield name, "H", 0.0, pool

    def evaluate(state, p, qpool, windows, positions, index_map=None, a3_change=None, delta_map=None):
        k = int(round(p * W)) if state in ("M1", "C1") else (0 if state == "H" else W)
        change = feats[f"canary|{state}|A3"][:40] if a3_change is None else a3_change
        a3 = np.zeros(len(windows)) if state == "H" else a3_per_window(
            change, p, len(windows), full=state not in ("M1", "C1"))
        if qpool is not None:
            index_map = qpool if index_map is None else index_map
        pool = Pool(feats, "dev", state, dev_delta[state] if delta_map is None else delta_map)
        sig = mon.window_signals(pool, windows, k, a3, positions, index_map)
        s = mon.scores(sig)
        return s, mon.alarms(s), sig["damage"]

    def qmix_windows(pool_rows, seed):
        return sample_windows(len(pool_rows), W, 1000, np.random.default_rng(seed))

    results = {"thresholds": thr, "reference": {k: list(v) for k, v in ref.items()}, "lr_training": lr_train_info,
               "configs": {}, "disjoint": {}, "delta_sensitivity": {}}
    hs, _, _ = evaluate("H", 0.0, None, overlapping, pos1000)
    for name, state, p, qpool in configs():
        if qpool is not None:
            windows = qmix_windows(qpool, 80021 if name == "QMIX_short" else 80022)
            s, a, dmg = evaluate(state, p, qpool, windows, pos1000)
        else:
            s, a, dmg = evaluate(state, p, None, overlapping, pos1000)
            sd, ad, dd = evaluate(state, p, None, disjoint, pos31)
            results["disjoint"][name] = {"n_harmful": int((dd <= -0.02).sum()), "n": 31,
                                         **{d: {"alarmed_harmful": int((ad[d]["all"] if d == "LR" else ad[d])
                                                                       [dd <= -0.02].sum()),
                                                "alarmed_nonharmful": int((ad[d]["all"] if d == "LR" else ad[d])
                                                                          [dd > -0.02].sum())}
                                            for d in DETECTORS}}
        fam = name.split("_")[0]
        lr_name = {"M1": "noM1", "R128": "noR128", "IDM": "noIDM"}.get(fam)
        entry = {"main": summarise(s, a, dmg, 0.02, "all")}
        if lr_name:
            entry["LR_lofo"] = summarise(s, a, dmg, 0.02, lr_name)["LR"]
        for dsens in (0.01, 0.04):
            results["delta_sensitivity"].setdefault(str(dsens), {})[name] = {
                d: summarise(s, a, dmg, dsens, "all")[d] for d in ("S1", "S2", "A3", "A4r025", "OR", "LR")}
        exposure = None
        if name != "H" and qpool is None:
            exposure = {d: auroc(np.concatenate([hs[d]["all"] if d == "LR" else hs[d],
                                                 s[d]["all"] if d == "LR" else s[d]]),
                                 np.r_[np.zeros(1000, bool), np.ones(1000, bool)]) for d in DETECTORS}
        entry["exposure_auroc"] = exposure
        results["configs"][name] = entry
        print(name, flush=True)

    # ---- aggregate primary metrics ----
    def realised(fam, f):
        return [f"{fam}_f{f}_s{s}" for s in range(10)] if not (fam == "R128" and f == 1.0) else ["R128_f1.0"]

    def cond_names(fam, sev):
        return [f"M1_p{sev}"] if fam == "M1" else realised(fam, sev)

    def metric_from(entries, d, metric, lofo=False):
        vals = [(e["LR_lofo"] if (lofo and d == "LR") else e["main"][d])[metric] for e in entries]
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else None

    def primary_table(res_configs):
        table = {}
        for fam, sev in PRIMARY:
            ents = [res_configs[n] for n in cond_names(fam, sev)]
            table[f"{fam}_{sev}"] = {d: {m: metric_from(ents, d, m) for m in ("harm_auroc", "tpr", "nonharm_alarm")}
                                     for d in DETECTORS}
            table[f"{fam}_{sev}"]["LR_lofo"] = {m: metric_from(ents, "LR", m, lofo=True)
                                                for m in ("harm_auroc", "tpr", "nonharm_alarm")}
        avg = {}
        for d in DETECTORS + ["LR_lofo"]:
            avg[d] = {m: float(np.mean([table[c][d][m] for c in table if table[c][d][m] is not None]))
                      for m in ("harm_auroc", "tpr", "nonharm_alarm")}
        table["equal_weight_mean"] = avg
        return table

    def controls_table(res_configs):
        c = {"dev_healthy": {d: res_configs["H"]["main"][d]["alarm"] for d in DETECTORS}}
        for p in P_GRID:
            c[f"C1_p{p}"] = {d: res_configs[f"C1_p{p}"]["main"][d]["alarm"] for d in DETECTORS}
        for q in qmix_pools:
            c[q] = {d: res_configs[q]["main"][d]["alarm"] for d in DETECTORS}
        ann = res_configs["ANN"]["main"]
        c["ANN_harmful_windows"] = {d: ann[d]["tpr"] for d in DETECTORS}
        c["ANN_nonharmful_windows"] = {d: ann[d]["nonharm_alarm"] for d in DETECTORS}
        return c

    results["primary"] = primary_table(results["configs"])
    results["controls"] = controls_table(results["configs"])

    # ---- A3 canary-selection sensitivity (state level, 30 sets) ----
    sets = [canaries["primary"]] + canaries["sensitivity_sets"]
    all_ids = canaries["primary"] + [q for s in canaries["sensitivity_sets"] for q in s]
    pos_of = {q: i for i, q in enumerate(all_ids)}
    sens = {}
    for state in dev_states:
        change = feats[f"canary|{state}|A3"]
        per_set = [change[[pos_of[q] for q in s]] for s in sets]
        sens[state] = {"any_change_full_exposure_fraction_of_sets": float(np.mean([(c > 0).any() for c in per_set])),
                       "mean_A3_full_exposure": [round(float(c.mean()), 4) for c in per_set]}
        if state in ("M1", "C1"):
            sens[state]["alarm_probability_by_p"] = {
                str(p): [round(float(1 - (1 - p) ** int((c > 0).sum())), 4) for c in per_set] for p in P_GRID}
    results["a3_canary_sensitivity"] = sens

    # ---- query bootstrap (B = 200) for primary metrics and controls ----
    rng = np.random.default_rng(81)
    boot = []
    for b in range(200):
        qidx = rng.integers(0, len(dev), size=len(dev))
        win = sample_windows(len(dev), W, 1000, rng)
        cfg_res = {}
        needed = {"H": ("H", 0.0), "ANN": ("ANN", 1.0)}
        for p in P_GRID:
            needed[f"C1_p{p}"] = ("C1", p)
        for fam, sev in PRIMARY:
            if fam == "M1":
                needed[f"M1_p{sev}"] = ("M1", sev)
            else:
                names = realised(fam, sev)
                picks = rng.integers(0, len(names), size=len(names))
                for j, pk in enumerate(picks):
                    needed[f"{fam}_f{sev}_boot{j}"] = (names[pk], 1.0)
        for name, (state, p) in needed.items():
            s, a, dmg = evaluate(state, p, None, win, pos1000, index_map=qidx)
            ent = {"main": summarise(s, a, dmg, 0.02, "all")}
            fam = state.split("_")[0]
            lr_name = {"M1": "noM1", "R128": "noR128", "IDM": "noIDM"}.get(fam)
            if lr_name:
                ent["LR_lofo"] = summarise(s, a, dmg, 0.02, lr_name)["LR"]
            cfg_res[name] = ent
        for qname, qpool in qmix_pools.items():
            sub = qpool[rng.integers(0, len(qpool), size=len(qpool))]
            windows = qmix_windows(sub, int(rng.integers(1 << 30)))
            s, a, dmg = evaluate("H", 0.0, sub, windows, pos1000)
            cfg_res[qname] = {"main": summarise(s, a, dmg, 0.02, "all")}

        def table_b(res_configs):
            t = {}
            for fam, sev in PRIMARY:
                names = [f"M1_p{sev}"] if fam == "M1" else [n for n in res_configs if n.startswith(f"{fam}_f{sev}_boot")]
                ents = [res_configs[n] for n in names]
                t[f"{fam}_{sev}"] = {d: {m: metric_from(ents, d, m) for m in ("harm_auroc", "tpr", "nonharm_alarm")}
                                     for d in DETECTORS}
                t[f"{fam}_{sev}"]["LR_lofo"] = {m: metric_from(ents, "LR", m, lofo=True)
                                                for m in ("harm_auroc", "tpr", "nonharm_alarm")}
            return t

        boot.append({"primary": table_b(cfg_res), "controls": controls_table(cfg_res)})
        if b % 20 == 0:
            print("bootstrap", b, flush=True)

    def ci(vals):
        v = [x for x in vals if x is not None]
        return [round(float(np.quantile(v, 0.025)), 4), round(float(np.quantile(v, 0.975)), 4)] if v else None

    conds = [f"{fam}_{sev}" for fam, sev in PRIMARY]

    def boot_avg(bt, d, m, subset=None):
        cs = subset or conds
        vals = [bt["primary"][c][d][m] for c in cs if bt["primary"][c][d][m] is not None]
        return float(np.mean(vals)) if vals else None

    point_avg = lambda d, m, subset=None: float(np.mean([results["primary"][c][d][m] for c in (subset or conds)
                                                         if results["primary"][c][d][m] is not None]))
    cis = {d: {m: ci([boot_avg(bt, d, m) for bt in boot]) for m in ("harm_auroc", "tpr", "nonharm_alarm")}
           for d in DETECTORS + ["LR_lofo"]}
    results["primary_equal_weight_ci"] = cis
    results["primary_per_condition_ci"] = {c: {d: {m: ci([bt["primary"][c][d][m] for bt in boot])
                                                   for m in ("harm_auroc", "tpr", "nonharm_alarm")}
                                               for d in DETECTORS + ["LR_lofo"]} for c in conds}
    results["controls_ci"] = {c: {d: ci([bt["controls"][c][d] for bt in boot]) for d in DETECTORS}
                              for c in results["controls"]}

    # ---- pre-registered paired comparisons ----
    def better_baseline(m, subset=None):
        return max(("S1", "S2"), key=lambda d: point_avg(d, m, subset))

    def paired(d, m, subset=None, vs=None):
        base = vs or better_baseline(m, subset)
        diffs = [None if boot_avg(bt, d, m, subset) is None else boot_avg(bt, d, m, subset) - boot_avg(bt, base, m, subset)
                 for bt in boot]
        return {"vs": base, "point": round(point_avg(d, m, subset) - point_avg(base, m, subset), 4), "ci": ci(diffs)}

    index_side = ["R128_1.0", "IDM_0.05", "IDM_0.1"]
    comparisons = {
        "A3_tpr_index_side": paired("A3", "tpr", index_side),
        "A3_nonharm_alarm_index_side": {"A3": point_avg("A3", "nonharm_alarm", index_side),
                                        "A3_tpr": point_avg("A3", "tpr", index_side)},
        "A4r025_within_severity_auroc": paired("A4r025", "harm_auroc"),
        "A4r1_within_severity_auroc": paired("A4r1", "harm_auroc"),
        "OR_within_severity_auroc": paired("OR", "harm_auroc"),
        "LR_all_within_severity_auroc": paired("LR", "harm_auroc"),
    }
    best_single = max(("S1", "S2", "A3", "A4r025"), key=lambda d: point_avg(d, "tpr"))
    lofo = {}
    for fam, held in (("M1", ["M1_0.5", "M1_1.0"]), ("R128", ["R128_1.0"]), ("IDM", ["IDM_0.05", "IDM_0.1"])):
        best_fam = max(("S1", "S2", "A3", "A4r025"), key=lambda d: point_avg(d, "tpr", held))
        lofo[fam] = {"LR_lofo_tpr": point_avg("LR_lofo", "tpr", held),
                     "vs_best_single": paired("LR_lofo", "tpr", held, vs=best_fam),
                     "vs_OR": paired("LR_lofo", "tpr", held, vs="OR"),
                     "LR_lofo_nonharm_alarm": point_avg("LR_lofo", "nonharm_alarm", held),
                     "OR_nonharm_alarm": point_avg("OR", "nonharm_alarm", held)}
    lofo_all = {"vs_best_single": paired("LR_lofo", "tpr", vs=best_single), "vs_OR": paired("LR_lofo", "tpr", vs="OR")}
    comparisons["LR_lofo"] = {"by_family": lofo, "equal_weight": lofo_all}
    results["comparisons"] = comparisons
    results["bootstrap"] = {"B": 200, "conditioning": "LR, reference and thresholds fixed; A3 canary set fixed"}
    output_path(OUT / "pilot_results.json").write_text(json.dumps(results, indent=1, default=float) + "\n")
    print(json.dumps({"thresholds": thr, "primary_equal_weight": results["primary"]["equal_weight_mean"],
                      "comparisons": comparisons, "controls": results["controls"]}, indent=1, default=float))


if __name__ == "__main__":
    main()
