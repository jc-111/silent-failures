"""Phase 2: CPU cost benchmark for the A3 (canary) and A4 (cross-encoder) signals.

Usage (pinned models must already be in the local HF cache):
    HF_HOME=.hf_cache HF_HUB_OFFLINE=1 .venv/bin/python scripts/benchmark_monitoring_cost.py

Timing only. No labels, no faults, no retrieval outcomes: queries are development-partition texts,
search runs against a seeded random corpus-sized matrix, and cross-encoder inputs pair those queries
with seeded random corpus docs (a stand-in for each query's top-10).
"""

import argparse
import hashlib
import json
import platform
import resource
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sfrd.outputs import latest, output_path  # noqa: E402,F401

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sentence_transformers import CrossEncoder  # noqa: E402

from sfrd.encoding import encode, load_tasb  # noqa: E402


def timed(fn, repeats, warmup):
    for _ in range(warmup):
        fn()
    out = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        fn()
        out.append((time.perf_counter() - t0) * 1000)
    s = sorted(out)
    return {"median_ms": round(statistics.median(s), 3), "p95_ms": round(s[min(len(s) - 1, int(0.95 * len(s)))], 3),
            "min_ms": round(s[0], 3), "repeats": repeats}


def search(q, docs, k=100):
    scores = q @ docs.T
    idx = np.argpartition(-scores, k, axis=1)[:, :k]
    return np.take_along_axis(scores, idx, axis=1)


def rbo_at_k(a, b, p=0.9):
    """Truncated rank-biased overlap of two top-k lists (A3 per-canary statistic)."""
    s, seen_a, seen_b = 0.0, set(), set()
    for d, (x, y) in enumerate(zip(a, b), start=1):
        seen_a.add(x)
        seen_b.add(y)
        s += p ** (d - 1) * len(seen_a & seen_b) / d
    return (1 - p) * s


def check_hashes(snapshot_dir, expected):
    for name, sha in expected.items():
        got = hashlib.sha256((Path(snapshot_dir) / name).read_bytes()).hexdigest()
        assert got == sha, f"{name}: {got} != {sha}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase2_prep.json")
    ap.add_argument("--tasb-config", default="configs/exp1_baseline.json")
    ap.add_argument("--out", default="experiments/exp6_phase2_preparation/benchmark_report.json")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    bc, ce_cfg = cfg["benchmark"], cfg["cross_encoder"]
    tasb_cfg = json.loads(Path(args.tasb_config).read_text())["model"]
    manifest = json.loads(Path(cfg["partitions"]["output"]).read_text())
    w, k, reps, warm = bc["window_size"], bc["top_k_scored"], bc["repeats"], bc["warmup"]
    rng = np.random.default_rng(bc["seed"])

    queries, corpus = {}, []
    with open(Path(cfg["data"]["data_dir"]) / "queries.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            queries[r["_id"]] = r["text"]
    with open(Path(cfg["data"]["data_dir"]) / "corpus.jsonl", encoding="utf-8") as f:
        corpus = [json.loads(line)["text"] for line in f]
    dev_ids = manifest["partitions"]["development"]
    q_texts = [queries[dev_ids[i]] for i in rng.choice(len(dev_ids), w, replace=False)]
    nonempty = [t for t in corpus if t.strip()]
    long_docs = sorted(nonempty, key=len)[-len(nonempty) // 10:]
    pairs_random = [(q, nonempty[i]) for q in q_texts for i in rng.choice(len(nonempty), k, replace=False)]
    pairs_long = [(q, long_docs[i]) for q in q_texts for i in rng.choice(len(long_docs), k, replace=False)]

    docs = rng.standard_normal((len(corpus), 768), dtype=np.float32)
    rep = {"machine": {"cpu": platform.processor() or platform.machine(), "python": platform.python_version(),
                       "torch": torch.__version__, "torch_threads_default": torch.get_num_threads(),
                       "platform": platform.platform()},
           "setup": {"window_size": w, "top_k_scored": k, "n_corpus": len(corpus),
                     "doc_variants": {"random": "seeded random non-empty corpus docs",
                                      "long": "seeded random docs from the longest 10% by characters (upper bound)"}}}

    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    tasb = load_tasb(tasb_cfg)
    from huggingface_hub import snapshot_download
    ce_dir = snapshot_download(ce_cfg["name"], revision=ce_cfg["revision"], local_files_only=True,
                               allow_patterns=list(ce_cfg["sha256"]))
    check_hashes(ce_dir, ce_cfg["sha256"])
    ce = CrossEncoder(ce_dir, max_length=ce_cfg["max_length"], device=ce_cfg["device"])
    rep["models"] = {"tasb_params": sum(p.numel() for p in tasb.parameters()),
                     "cross_encoder_params": sum(p.numel() for p in ce.model.parameters()),
                     "peak_rss_mb_after_loading_both": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1),
                     "peak_rss_mb_before_loading": round(rss0 / 2**20, 1)}

    qv = encode(tasb, q_texts, batch_size=w)
    lists = [list(range(i, i + 10)) for i in range(w)]
    shifted = [lst[1:] + [99999] for lst in lists]
    results = {}
    for threads in (torch.get_num_threads(), 1):
        torch.set_num_threads(threads)
        r = reps if threads != 1 else max(5, reps // 3)
        t = {
            "live_encode_1_query": timed(lambda: encode(tasb, q_texts[:1], batch_size=1), r, warm),
            "live_search_1_query": timed(lambda: search(qv[:1], docs), r, warm),
            "a3_encode_40_canaries_batched": timed(lambda: encode(tasb, q_texts, batch_size=w), r, warm),
            "a3_search_40_canaries": timed(lambda: search(qv, docs), r, warm),
            "a3_rbo_40_canaries": timed(lambda: [rbo_at_k(a, b) for a, b in zip(lists, shifted)], r, warm),
        }
        for rate in bc["a4_sampling_rates"]:
            n = int(round(rate * w)) * k
            for name, pairs in (("random", pairs_random), ("long", pairs_long)):
                t[f"a4_cross_encoder_{n}_pairs_{name}_docs"] = timed(
                    lambda pairs=pairs, n=n: ce.predict(pairs[:n], batch_size=32, show_progress_bar=False), r, warm)
        results[f"threads_{threads}"] = t
    rep["timings"] = results
    rep["model_calls_per_check"] = {
        "S1_S2": {"extra_encodes": 0, "extra_searches": 0, "cross_encoder_pairs": 0},
        "A3": {"extra_encodes": w, "extra_searches": w, "cross_encoder_pairs": 0},
        **{f"A4_r{rate}": {"extra_encodes": 0, "extra_searches": 0, "cross_encoder_pairs": int(round(rate * w)) * k}
           for rate in bc["a4_sampling_rates"]},
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    output_path(args.out).write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
