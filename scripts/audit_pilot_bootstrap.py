"""Audit of the pilot's query-bootstrap CIs (diagnostic only; reported results are not changed).

Usage:
    .venv/bin/python scripts/audit_pilot_bootstrap.py

Uses the saved stage-1 features, the saved thresholds in pilot_results.json, and development labels
only. For S1/S2/A4 it compares, on development healthy windows and on R128 f = 1.0 windows:
  (a) the point estimate on the fixed pre-registered windows,
  (b) fresh windows drawn from the original pool (window-sampling variation only, no duplicates),
  (c) fresh windows drawn from a query-resampled pool (the pilot's bootstrap; duplicates possible),
plus the within-window duplicate rate and the window-mean SD in each scheme. If (b) is centred on (a)
and (c) is shifted, the CI displacement comes from duplicate queries inflating window-mean variance
against fixed thresholds, not from a mismatch of estimands or weighting.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sfrd.outputs import latest, output_path  # noqa: E402,F401
spec = importlib.util.spec_from_file_location("ppe", ROOT / "scripts" / "run_phase2_pilot_eval.py")
ppe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ppe)

from sfrd.data import load_qrels  # noqa: E402
from sfrd.metrics import ndcg_at_k  # noqa: E402
from sfrd.monitoring import sample_windows  # noqa: E402

OUT = ROOT / "experiments/exp8_detection_pilot"
B = 200


def main():
    res = json.loads((OUT / "pilot_results.json").read_text())
    feats = dict(np.load(OUT / "stage1_features.npz"))
    dev = json.loads((ROOT / "data/splits/fiqa_phase2_partitions_seed20261008.json").read_text())["partitions"]["development"]
    corpus_ids = sorted((json.loads(line)["_id"] for line in open(ROOT / "data/fiqa/corpus.jsonl")), key=int)
    all_train = load_qrels(ROOT / "data/fiqa", "train")
    qrels = {q: all_train[q] for q in dev}

    def ndcg(state):
        return np.array([ndcg_at_k([corpus_ids[j] for j in row], qrels[q], 10)
                         for q, row in zip(dev, feats[f"dev|{state}|top10"])])

    h = ndcg("H")
    ref = {k: tuple(v) for k, v in res["reference"].items()}
    mon = ppe.Monitor(ref, thresholds=res["thresholds"])
    pos = ppe.sample_positions(1000)
    fixed = sample_windows(len(dev), 40, 1000, np.random.default_rng(70001))
    report = {"B": B, "thresholds": {d: res["thresholds"][d] for d in ("S1", "S2", "A4r025", "A4r1")}}

    for state, k in (("H", 0), ("R128_f1.0", 40)):
        pool = ppe.Pool(feats, "dev", state, ndcg(state) - h)

        def rates(windows, index_map=None):
            sig = mon.window_signals(pool, windows, k, np.zeros(len(windows)), pos, index_map)
            harmful = sig["damage"] <= -0.02
            out = {}
            for d in ("S1", "S2", "A4r025", "A4r1"):
                alarm = np.abs(sig[d]) > res["thresholds"][d]
                out[d] = float(alarm[harmful].mean()) if state != "H" and harmful.any() else float(alarm.mean())
            raw = pool.f["S1"][windows if index_map is None else index_map[windows]]
            out["S1_window_mean_sd"] = float(raw.mean(axis=1).std())
            return out

        point = rates(fixed)
        rng_b, rng_c = np.random.default_rng(91), np.random.default_rng(81)
        fresh, resampled, dup = [], [], []
        for _ in range(B):
            fresh.append(rates(sample_windows(len(dev), 40, 1000, rng_b)))
            qidx = rng_c.integers(0, len(dev), size=len(dev))
            win = sample_windows(len(dev), 40, 1000, rng_c)
            rows = qidx[win]
            dup.append(float(np.mean([40 - len(np.unique(r)) for r in rows])))
            resampled.append(rates(win, qidx))

        def summ(vals, key):
            v = np.array([x[key] for x in vals])
            return {"mean": round(float(v.mean()), 4), "ci": [round(float(np.quantile(v, 0.025)), 4),
                                                              round(float(np.quantile(v, 0.975)), 4)]}

        report[state] = {
            "estimand": "alarm rate on all windows" if state == "H" else "alarm rate on harmful windows (TPR)",
            "point_fixed_windows": {k2: round(v, 4) for k2, v in point.items()},
            "fresh_windows_no_resampling": {key: summ(fresh, key) for key in point},
            "query_resampled_bootstrap": {key: summ(resampled, key) for key in point},
            "mean_duplicate_queries_per_window_bootstrap": round(float(np.mean(dup)), 2),
        }
    output_path(OUT / "bootstrap_audit.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
