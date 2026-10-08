"""Compare two Experiment 1 runs for determinism (embeddings, rankings, metrics).

Usage:
    .venv/bin/python scripts/compare_runs.py run1 run2
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sfrd.outputs import latest, output_path  # noqa: E402,F401

import numpy as np

BASE = Path(__file__).resolve().parents[1] / "experiments" / "exp1_healthy_baseline"


def main(a, b):
    A, B = BASE / a, BASE / b
    out = {"runs": [a, b]}
    for name in ["corpus.npy", "dev_queries.npy"]:
        x, y = np.load(A / "embeddings" / name), np.load(B / "embeddings" / name)
        out[name] = {"bitwise_identical": bool(np.array_equal(x, y)), "max_abs_diff": float(np.abs(x - y).max())}
    out["run_file_identical"] = (A / "runs" / "dev_top100.trec").read_bytes() == (B / "runs" / "dev_top100.trec").read_bytes()
    out["per_query_csv_identical"] = (A / "per_query_dev.csv").read_bytes() == (B / "per_query_dev.csv").read_bytes()
    sa, sb = (json.loads((p / "summary_dev.json").read_text()) for p in (A, B))
    out["summary_identical"] = sa == sb
    ma, mb = (json.loads((p / "manifest.json").read_text()) for p in (A, B))
    out["outputs_sha256_identical"] = ma["outputs_sha256"] == mb["outputs_sha256"]
    out["timings"] = {a: ma["timings"], b: mb["timings"]}
    out["peak_rss_mb"] = {a: ma["peak_rss_mb"], b: mb["peak_rss_mb"]}
    output_path(BASE / f"determinism_{a}_vs_{b}.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(*sys.argv[1:3])
