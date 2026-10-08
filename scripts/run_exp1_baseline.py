"""Experiment 1: healthy TAS-B baseline, development split only.

Usage:
    HF_HOME=.hf_cache HF_HUB_OFFLINE=1 .venv/bin/python scripts/run_exp1_baseline.py --tag run1

Never loads test qrels for evaluation and never encodes calibration or test queries.
Outputs go to experiments/exp1_healthy_baseline/<tag>/ (embeddings and run file are git-ignored).
"""

import argparse
import csv
import hashlib
import json
import platform
import resource
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from sfrd.outputs import latest, output_path  # noqa: E402,F401

import numpy as np  # noqa: E402
import pytrec_eval  # noqa: E402
import sentence_transformers  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
from huggingface_hub import snapshot_download  # noqa: E402
from sentence_transformers import SentenceTransformer  # noqa: E402

from sfrd.data import doc_text, load_corpus, load_qrels, load_queries, load_query_evidence  # noqa: E402
from sfrd.metrics import bootstrap_ci, evaluate, mean  # noqa: E402
from sfrd.retrieval import count_ties, exact_search  # noqa: E402


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sha256_array(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def peak_rss_mb():
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**20 if sys.platform == "darwin" else r / 2**10  # bytes on macOS, KiB on Linux


def summarize_group(per_query, ids, cfg):
    ev = cfg["evaluation"]
    out = {"n": len(ids)}
    if not ids:
        return out
    for m in ("ndcg@10", "recall@10"):
        vals = [per_query[q][m] for q in ids]
        lo, hi = bootstrap_ci(vals, ev["bootstrap_resamples"], seed=ev["bootstrap_seed"])
        out[m] = {"mean": round(mean(vals), 4), "ci95": [round(lo, 4), round(hi, 4)]}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp1_baseline.json")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    cfg = json.loads((ROOT / args.config).read_text())
    out_dir = ROOT / "experiments" / "exp1_healthy_baseline" / args.tag
    (out_dir / "embeddings").mkdir(parents=True, exist_ok=True)
    (out_dir / "runs").mkdir(parents=True, exist_ok=True)
    data_dir = ROOT / cfg["data"]["data_dir"]
    mcfg = cfg["model"]
    timings = {}

    # ---- Pre-execution checks ------------------------------------------------
    split_path = ROOT / cfg["data"]["split_file"]
    assert sha256_file(split_path) == cfg["data"]["split_sha256"], "split file checksum mismatch"
    split = json.loads(split_path.read_text())
    dev_ids = split["dev"]
    train = load_qrels(data_dir, "train")
    test_query_ids = set(load_qrels(data_dir, "test"))  # IDs only, for the leakage assertion
    assert len(dev_ids) == len(set(dev_ids)) == 323
    assert set(dev_ids) <= set(train), "dev query without train qrels"
    assert not set(dev_ids) & test_query_ids, "dev query in test split"
    assert not set(dev_ids) & set(split["calibration"]), "dev/calibration overlap"
    assert not set(dev_ids) & set(cfg["data"]["excluded_train_queries"])
    dev_qrels = {q: train[q] for q in dev_ids}
    assert all(set(v.values()) == {1} for v in dev_qrels.values()), "non-binary relevance"

    snap = Path(snapshot_download(mcfg["name"], revision=mcfg["revision"], local_files_only=True,
                                 allow_patterns=list(mcfg["sha256"])))
    for fname, expected in mcfg["sha256"].items():
        assert sha256_file(snap / fname) == expected, f"model file checksum mismatch: {fname}"

    torch.manual_seed(0)
    if cfg["encoding"]["torch_threads"]:
        torch.set_num_threads(cfg["encoding"]["torch_threads"])
    t = time.perf_counter()
    model = SentenceTransformer(mcfg["name"], revision=mcfg["revision"], device=mcfg["device"])
    timings["model_load_s"] = time.perf_counter() - t
    assert model.max_seq_length == mcfg["max_seq_length"]
    assert next(model.parameters()).dtype == torch.float32

    corpus = load_corpus(data_dir)
    doc_ids = sorted(corpus, key=int)
    queries = load_queries(data_dir)  # metadata dropped by the loader

    # ---- Encode -------------------------------------------------------------
    bs = cfg["encoding"]["batch_size"]
    t, c = time.perf_counter(), time.process_time()
    doc_emb = model.encode([doc_text(corpus[d]) for d in doc_ids], batch_size=bs, convert_to_numpy=True,
                           normalize_embeddings=False, show_progress_bar=False).astype(np.float32, copy=False)
    timings["corpus_encode_s"] = time.perf_counter() - t
    timings["corpus_encode_cpu_s"] = time.process_time() - c

    t = time.perf_counter()
    q_emb = model.encode([queries[q] for q in dev_ids], batch_size=bs, convert_to_numpy=True,
                         normalize_embeddings=False, show_progress_bar=False).astype(np.float32, copy=False)
    timings["dev_query_encode_batch_s"] = time.perf_counter() - t

    # Per-query online latency (batch of 1), after warm-up
    for q in dev_ids[:5]:
        model.encode([queries[q]], show_progress_bar=False)
    lat = []
    for q in dev_ids:
        t = time.perf_counter()
        model.encode([queries[q]], show_progress_bar=False)
        lat.append((time.perf_counter() - t) * 1000)

    # ---- Exact search ---------------------------------------------------------
    t = time.perf_counter()
    idx, top_scores = exact_search(q_emb, doc_emb, doc_ids, top_k=cfg["retrieval"]["top_k"])
    timings["exact_search_all_dev_s"] = time.perf_counter() - t
    search_lat = []
    for i in range(len(dev_ids)):
        t = time.perf_counter()
        exact_search(q_emb[i:i + 1], doc_emb, doc_ids, top_k=cfg["retrieval"]["top_k"])
        search_lat.append((time.perf_counter() - t) * 1000)

    np.save(out_dir / "embeddings" / "corpus.npy", doc_emb)
    np.save(out_dir / "embeddings" / "dev_queries.npy", q_emb)
    run = {q: {doc_ids[j]: float(s) for j, s in zip(idx[i], top_scores[i])} for i, q in enumerate(dev_ids)}
    run_path = out_dir / "runs" / "dev_top100.trec"
    with open(run_path, "w") as f:
        for i, q in enumerate(dev_ids):
            for r, (j, s) in enumerate(zip(idx[i], top_scores[i]), 1):
                f.write(f"{q} Q0 {doc_ids[j]} {r} {s:.8f} tasb_exact_dot\n")

    # ---- Evaluate (dev only) ------------------------------------------------
    assert set(run) == set(dev_qrels), "run and qrels query sets differ"
    per_query = evaluate(run, dev_qrels, k=cfg["evaluation"]["k"])
    assert len(per_query) == len(dev_ids), "evaluation denominator != dev size"
    ref = pytrec_eval.RelevanceEvaluator(dev_qrels, {"ndcg_cut.10", "recall.10"}).evaluate(run)
    assert set(ref) == set(per_query), "reference evaluated a different query set"
    max_diff = max(max(abs(per_query[q]["ndcg@10"] - ref[q]["ndcg_cut_10"]),
                       abs(per_query[q]["recall@10"] - ref[q]["recall_10"])) for q in dev_ids)
    assert max_diff < 1e-9, max_diff

    # Diagnostics: rank of first relevant doc within the stored top-100
    first_rel = {}
    for i, q in enumerate(dev_ids):
        ranks = [r for r, j in enumerate(idx[i], 1) if doc_ids[j] in dev_qrels[q]]
        first_rel[q] = ranks[0] if ranks else None
    recall100 = {q: sum(doc_ids[j] in dev_qrels[q] for j in idx[i]) / len(dev_qrels[q]) for i, q in enumerate(dev_ids)}

    # Breakdowns (descriptive only)
    truncated = set(json.loads((ROOT / "experiments/exp1_healthy_baseline/truncation_report.json").read_text())["truncated_doc_ids"])
    evidence = load_query_evidence(data_dir)

    def trunc_cat(q):
        n = sum(d in truncated for d in dev_qrels[q])
        return "none" if n == 0 else ("all" if n == len(dev_qrels[q]) else "some")

    def ev_cat(q):
        n = len(evidence[q] & set(dev_qrels[q]))
        return "noinfo" if n == 0 else ("evidence" if n == len(dev_qrels[q]) else "mixed")

    cats = {"truncation_of_relevant_docs": trunc_cat, "evidence_status": ev_cat,
            "n_relevant": lambda q: "1" if len(dev_qrels[q]) == 1 else "2+"}
    breakdowns = {name: {v: summarize_group(per_query, [q for q in dev_ids if fn(q) == v], cfg)
                         for v in sorted({fn(q) for q in dev_ids})} for name, fn in cats.items()}

    nd = [per_query[q]["ndcg@10"] for q in dev_ids]
    summary = {
        "split": "dev", "n_queries": len(dev_ids),
        "overall": summarize_group(per_query, dev_ids, cfg),
        "per_query_distribution": {
            "ndcg@10_zero": sum(v == 0 for v in nd), "ndcg@10_one": sum(v == 1 for v in nd),
            "first_relevant_rank": {"1": sum(first_rel[q] == 1 for q in dev_ids),
                                    "2-10": sum(1 for q in dev_ids if first_rel[q] and 2 <= first_rel[q] <= 10),
                                    "11-100": sum(1 for q in dev_ids if first_rel[q] and first_rel[q] > 10),
                                    "not_in_top100": sum(first_rel[q] is None for q in dev_ids)},
            "recall@100_diagnostic_mean": round(mean(recall100.values()), 4),
        },
        "breakdowns": breakdowns,
        "pytrec_eval_max_abs_diff": max_diff,
        "ties_within_top100": count_ties(top_scores),
        "score_stats": {"top1_mean": round(float(top_scores[:, 0].mean()), 4),
                        "top10_mean": round(float(top_scores[:, :10].mean()), 4)},
    }

    with open(output_path(out_dir / "per_query_dev.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["query_id", "ndcg@10", "recall@10", "first_relevant_rank", "n_relevant",
                    "truncation_of_relevant_docs", "evidence_status", "top1_score"])
        for i, q in enumerate(dev_ids):
            w.writerow([q, f"{per_query[q]['ndcg@10']:.6f}", f"{per_query[q]['recall@10']:.6f}",
                        first_rel[q] or "", len(dev_qrels[q]), trunc_cat(q), ev_cat(q), f"{top_scores[i, 0]:.6f}"])

    timings = {k: round(v, 3) for k, v in timings.items()}
    timings["query_encode_latency_ms"] = {"median": round(statistics.median(lat), 2),
                                          "p95": round(sorted(lat)[int(0.95 * len(lat))], 2)}
    timings["search_latency_ms"] = {"median": round(statistics.median(search_lat), 3),
                                    "p95": round(sorted(search_lat)[int(0.95 * len(search_lat))], 3)}
    manifest = {
        "tag": args.tag, "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": cfg,
        "environment": {"python": platform.python_version(), "platform": platform.platform(),
                        "processor": platform.processor(), "torch": torch.__version__,
                        "torch_threads": torch.get_num_threads(), "sentence_transformers": sentence_transformers.__version__,
                        "transformers": transformers.__version__, "numpy": np.__version__},
        "inputs_sha256": {"corpus.jsonl": sha256_file(data_dir / "corpus.jsonl"),
                          "queries.jsonl": sha256_file(data_dir / "queries.jsonl"),
                          "qrels/train.tsv": sha256_file(data_dir / "qrels" / "train.tsv"),
                          "split": cfg["data"]["split_sha256"]},
        "outputs_sha256": {"corpus_embeddings": sha256_array(doc_emb), "dev_query_embeddings": sha256_array(q_emb),
                           "run_file": sha256_file(run_path), "top100_indices": sha256_array(idx)},
        "shapes": {"corpus": list(doc_emb.shape), "dev_queries": list(q_emb.shape)},
        "timings": timings,
        "peak_rss_mb": round(peak_rss_mb(), 1),
        "storage_mb": {"corpus_embeddings": round(doc_emb.nbytes / 2**20, 2), "dev_query_embeddings": round(q_emb.nbytes / 2**20, 2),
                       "run_file": round(run_path.stat().st_size / 2**20, 2)},
    }
    output_path(out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    output_path(out_dir / "summary_dev.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({"summary": summary, "timings": timings, "peak_rss_mb": manifest["peak_rss_mb"],
                      "outputs_sha256": manifest["outputs_sha256"]}, indent=2))


if __name__ == "__main__":
    main()
