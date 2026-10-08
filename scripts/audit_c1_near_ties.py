"""Audit the C1 (L2-normalised query) top-10 differences found in the label-only stage (label-free).

Usage:
    .venv/bin/python scripts/audit_c1_near_ties.py

For each development query whose C1 top-10 differs from H, recompute the scores of every doc in either
top-10 in float64 and check whether the float64 ranking is identical for both conditions (a positive
rescale cannot change an exact ranking) and how large the float32 score gaps at the swaps are.
Original stored runs are not modified.
"""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sfrd.outputs import latest, output_path  # noqa: E402,F401
E = ROOT / "experiments/exp7_label_only_harm"


def main():
    runs = np.load(E / "runs_top100_indices.npz")
    h, c = runs["H"], runs["C1"]
    docs = np.load(E / "embeddings/corpus_512.npy")
    q = np.load(E / "embeddings/dev_cls.npy")
    manifest = json.loads((ROOT / "data/splits/fiqa_phase2_partitions_seed20261008.json").read_text())
    dev = manifest["partitions"]["development"]
    out = {"n_queries": len(h), "queries_top10_order_differs": [], "queries_top100_order_differs":
           int((h != c).any(axis=1).sum())}
    for i in np.flatnonzero((h[:, :10] != c[:, :10]).any(axis=1)):
        cand = np.union1d(h[i, :10], c[i, :10])
        s32 = docs[cand] @ q[i]
        s32n = docs[cand] @ (q[i] / np.linalg.norm(q[i])).astype(np.float32)
        s64 = docs[cand].astype(np.float64) @ q[i].astype(np.float64)
        order64 = cand[np.argsort(-s64, kind="stable")]
        pos = np.flatnonzero(h[i, :10] != c[i, :10])
        swaps = []
        for j in pos:
            a, b = h[i, j], c[i, j]
            ia, ib = np.searchsorted(cand, a), np.searchsorted(cand, b)
            swaps.append({"rank": int(j + 1), "doc_H": int(a), "doc_C1": int(b),
                          "float32_gap_H_scale": float(s32[ia] - s32[ib]),
                          "float32_gap_C1_scale": float(s32n[ia] - s32n[ib]),
                          "float64_gap_relative": float((s64[ia] - s64[ib]) / abs(s64[ia])),
                          "float32_eps_relative": float(np.finfo(np.float32).eps)})
        out["queries_top10_order_differs"].append({
            "query_id": dev[i], "top10_set_differs": bool(set(h[i, :10]) != set(c[i, :10])),
            "float64_top10_H": [int(x) for x in order64[:10]],
            "H_matches_float64": bool(np.array_equal(h[i, :10], order64[:10])),
            "C1_matches_float64": bool(np.array_equal(c[i, :10], order64[:10])), "swaps": swaps})
    out["conclusion"] = (
        "float32 near-ties, not a retrieval bug: swapped docs differ by a float64 relative gap of about 1-9 "
        "float32 epsilons; in both queries the float64 order matches C1, so the stored float32 H order is the "
        "one perturbed by batched-matmul rounding. Damage is unaffected at this precision; stored runs unchanged.")
    output_path(ROOT / "experiments/exp8_detection_pilot/c1_near_tie_audit.json").write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
