"""Experiment 2 pilot: query-side CLS -> mean pooling mismatch, dev split only.

Usage:
    HF_HOME=.hf_cache HF_HUB_OFFLINE=1 .venv/bin/python scripts/run_exp2_pooling.py --tag pilot1

Conditions (corpus embeddings are the frozen Exp 1 run1 embeddings in every condition):
  C0_healthy_repeat, M1_mean_pooling, C1_query_l2_normalised.
Calibration and test queries are never encoded. No windows, detectors or damage thresholds.
"""

import argparse
import csv
import hashlib
import json
import platform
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

from sfrd.data import load_qrels, load_queries, load_query_evidence  # noqa: E402
from sfrd.encoding import encode, l2_normalize_rows, load_tasb  # noqa: E402
from sfrd.metrics import bootstrap_ci, evaluate, mean  # noqa: E402
from sfrd.retrieval import count_ties, exact_search  # noqa: E402


def sha256_file(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def sha256_array(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def ci(vals, bcfg):
    lo, hi = bootstrap_ci(vals, bcfg["resamples"], seed=bcfg["seed"])
    return [round(lo, 4), round(hi, 4)]


def score_stats(top_scores):
    return {"top1_mean": round(float(top_scores[:, 0].mean()), 4),
            "top1_sd": round(float(top_scores[:, 0].std()), 4),
            "top10_mean": round(float(top_scores[:, :10].mean()), 4),
            "top1_minus_top2_mean": round(float((top_scores[:, 0] - top_scores[:, 1]).mean()), 4),
            "top1_minus_top10_mean": round(float((top_scores[:, 0] - top_scores[:, 9]).mean()), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp2_pooling_pilot.json")
    ap.add_argument("--tag", required=True)
    args = ap.parse_args()
    cfg = json.loads((ROOT / args.config).read_text())
    base_cfg = json.loads((ROOT / cfg["baseline_config"]).read_text())
    bcfg, tol = cfg["bootstrap"], cfg["unchanged_tolerance"]
    out_dir = ROOT / "experiments" / "exp2_embedding_mismatch" / args.tag
    for sub in ("embeddings", "runs"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    data_dir = ROOT / base_cfg["data"]["data_dir"]

    # ---- Frozen inputs, verified by checksum -----------------------------------
    assert sha256_file(ROOT / base_cfg["data"]["split_file"]) == base_cfg["data"]["split_sha256"]
    dev_ids = json.loads((ROOT / base_cfg["data"]["split_file"]).read_text())["dev"]
    frozen = ROOT / cfg["frozen_baseline_dir"]
    fman = json.loads((frozen / "manifest.json").read_text())
    corpus_emb = np.load(frozen / "embeddings" / "corpus.npy")
    frozen_q = np.load(frozen / "embeddings" / "dev_queries.npy")
    assert sha256_array(corpus_emb) == fman["outputs_sha256"]["corpus_embeddings"], "frozen corpus embeddings changed"
    assert sha256_array(frozen_q) == fman["outputs_sha256"]["dev_query_embeddings"], "frozen query embeddings changed"
    assert sha256_file(frozen / "runs" / "dev_top100.trec") == fman["outputs_sha256"]["run_file"]
    assert sha256_file(ROOT / cfg["secondary_subset_file"]) == cfg["secondary_subset_sha256"]
    subset = set(json.loads((ROOT / cfg["secondary_subset_file"]).read_text())["query_ids"])
    corpus_sha_before = sha256_array(corpus_emb)

    from sfrd.data import load_corpus

    doc_ids = sorted(load_corpus(data_dir), key=int)  # same order as Exp 1 encoding
    train = load_qrels(data_dir, "train")
    dev_qrels = {q: train[q] for q in dev_ids}
    queries = load_queries(data_dir)
    evidence = load_query_evidence(data_dir)
    top_k = base_cfg["retrieval"]["top_k"]
    bs = base_cfg["encoding"]["batch_size"]

    # Frozen healthy per-query metrics, recomputed from the frozen run file and checked against the CSV
    frozen_run = {}
    for line in open(frozen / "runs" / "dev_top100.trec"):
        q, _, d, _, s, _ = line.split()
        frozen_run.setdefault(q, {})[d] = float(s)
    base_pq = evaluate(frozen_run, dev_qrels)
    csv_pq = {r["query_id"]: r for r in csv.DictReader(open(frozen / "per_query_dev.csv"))}
    assert all(abs(base_pq[q]["ndcg@10"] - float(csv_pq[q]["ndcg@10"])) < 1e-6 for q in dev_ids)
    _, base_scores = exact_search(frozen_q, corpus_emb, doc_ids, top_k)
    base_idx, _ = exact_search(frozen_q, corpus_emb, doc_ids, top_k)

    # ---- Build condition query embeddings -------------------------------------------
    timings = {}
    texts = [queries[q] for q in dev_ids]
    t = time.perf_counter()
    cls_model = load_tasb(base_cfg["model"], "cls")
    q_c0 = encode(cls_model, texts, bs)
    timings["C0_encode_s"] = time.perf_counter() - t
    t = time.perf_counter()
    mean_model = load_tasb(base_cfg["model"], "mean")
    q_m1 = encode(mean_model, texts, bs)
    timings["M1_encode_s"] = time.perf_counter() - t
    q_c1 = l2_normalize_rows(frozen_q)
    conditions = {"C0_healthy_repeat": q_c0, "M1_mean_pooling": q_m1, "C1_query_l2_normalised": q_c1}

    results, per_query_rows, manifest_out = {}, {}, {}
    ev_cat = {q: ("noinfo" if not (evidence[q] & set(dev_qrels[q]))
                  else "evidence" if evidence[q] >= set(dev_qrels[q]) else "mixed") for q in dev_ids}
    for name, q_emb in conditions.items():
        t = time.perf_counter()
        idx, top_scores = exact_search(q_emb, corpus_emb, doc_ids, top_k)
        search_s = time.perf_counter() - t
        run = {q: {doc_ids[j]: float(s) for j, s in zip(idx[i], top_scores[i])} for i, q in enumerate(dev_ids)}
        assert set(run) == set(dev_qrels)
        pq = evaluate(run, dev_qrels)
        assert len(pq) == len(dev_ids)
        ref = pytrec_eval.RelevanceEvaluator(dev_qrels, {"ndcg_cut.10", "recall.10"}).evaluate(run)
        assert set(ref) == set(pq)
        diff = max(max(abs(pq[q]["ndcg@10"] - ref[q]["ndcg_cut_10"]), abs(pq[q]["recall@10"] - ref[q]["recall_10"])) for q in dev_ids)
        assert diff < 1e-9

        run_path = out_dir / "runs" / f"{name}_top100.trec"
        with open(run_path, "w") as f:
            for i, q in enumerate(dev_ids):
                for r, (j, s) in enumerate(zip(idx[i], top_scores[i]), 1):
                    f.write(f"{q} Q0 {doc_ids[j]} {r} {s:.8f} {name}\n")
        np.save(out_dir / "embeddings" / f"{name}_dev_queries.npy", q_emb)

        d_nd = {q: pq[q]["ndcg@10"] - base_pq[q]["ndcg@10"] for q in dev_ids}
        d_rc = {q: pq[q]["recall@10"] - base_pq[q]["recall@10"] for q in dev_ids}
        ov10 = {q: len(set(idx[i, :10]) & set(base_idx[i, :10])) / 10 for i, q in enumerate(dev_ids)}
        ov100 = {q: len(set(idx[i]) & set(base_idx[i])) / top_k for i, q in enumerate(dev_ids)}
        same_top1 = sum(idx[i, 0] == base_idx[i, 0] for i in range(len(dev_ids)))
        identical_top100 = sum(np.array_equal(idx[i], base_idx[i]) for i in range(len(dev_ids)))
        cos = (q_emb * frozen_q).sum(1) / (np.linalg.norm(q_emb, axis=1) * np.linalg.norm(frozen_q, axis=1))

        def block(ids):
            if not ids:
                return {"n": 0}
            out = {"n": len(ids)}
            for m, dd in (("ndcg@10", d_nd), ("recall@10", d_rc)):
                vals = [pq[q][m] for q in ids]
                deltas = [dd[q] for q in ids]
                out[m] = {"baseline_mean": round(mean(base_pq[q][m] for q in ids), 4),
                          "condition_mean": round(mean(vals), 4), "condition_ci95": ci(vals, bcfg),
                          "paired_delta_mean": round(mean(deltas), 4), "paired_delta_ci95": ci(deltas, bcfg),
                          "harmed": sum(x < -tol for x in deltas), "unchanged": sum(abs(x) <= tol for x in deltas),
                          "improved": sum(x > tol for x in deltas)}
            return out

        results[name] = {
            "primary_all_queries": block(dev_ids),
            "secondary": {"evidence": block([q for q in dev_ids if ev_cat[q] == "evidence"]),
                          "noinfo": block([q for q in dev_ids if ev_cat[q] == "noinfo"]),
                          "mixed": block([q for q in dev_ids if ev_cat[q] == "mixed"]),
                          "baseline_ndcg10_gt0_subset": block([q for q in dev_ids if q in subset])},
            "ranking_vs_baseline": {"mean_top10_overlap": round(mean(ov10.values()), 4),
                                    "top10_overlap_distribution": {str(k / 10): sum(abs(v - k / 10) < 1e-9 for v in ov10.values()) for k in range(11)},
                                    "mean_top100_overlap": round(mean(ov100.values()), 4),
                                    "same_top1": int(same_top1), "identical_top100_order": int(identical_top100)},
            "embedding_change": {"query_norm_mean": round(float(np.linalg.norm(q_emb, axis=1).mean()), 4),
                                 "query_norm_sd": round(float(np.linalg.norm(q_emb, axis=1).std()), 4),
                                 "baseline_query_norm_mean": round(float(np.linalg.norm(frozen_q, axis=1).mean()), 4),
                                 "cosine_to_baseline_query": {"mean": round(float(cos.mean()), 6), "min": round(float(cos.min()), 6),
                                                              "max": round(float(cos.max()), 6)},
                                 "bitwise_equal_to_frozen_queries": bool(np.array_equal(q_emb, frozen_q))},
            "score_stats": score_stats(top_scores), "baseline_score_stats": score_stats(base_scores),
            "ties_within_top100": count_ties(top_scores),
            "run_identical_to_frozen_run_file": run_path.read_bytes() == (frozen / "runs" / "dev_top100.trec").read_bytes().replace(b"tasb_exact_dot", name.encode()),
            "pytrec_eval_max_abs_diff": diff, "search_s": round(search_s, 4),
        }
        per_query_rows[name] = (pq, d_nd, d_rc, ov10, idx, top_scores)
        manifest_out[name] = {"query_embeddings": sha256_array(q_emb), "run_file": sha256_file(run_path),
                              "top100_indices": sha256_array(idx)}

    assert sha256_array(corpus_emb) == corpus_sha_before, "corpus embeddings were modified"

    with open(output_path(out_dir / "per_query_dev.csv"), "w", newline="") as f:
        w = csv.writer(f)
        header = ["query_id", "evidence_status", "in_baseline_ndcg_gt0_subset", "baseline_ndcg@10", "baseline_recall@10",
                  "baseline_top1_score"]
        for name in conditions:
            header += [f"{name}_ndcg@10", f"{name}_delta_ndcg@10", f"{name}_delta_recall@10", f"{name}_top10_overlap",
                       f"{name}_top1_score"]
        w.writerow(header)
        for i, q in enumerate(dev_ids):
            row = [q, ev_cat[q], int(q in subset), f"{base_pq[q]['ndcg@10']:.6f}", f"{base_pq[q]['recall@10']:.6f}",
                   f"{base_scores[i, 0]:.6f}"]
            for name in conditions:
                pq, d_nd, d_rc, ov10, _, ts = per_query_rows[name]
                row += [f"{pq[q]['ndcg@10']:.6f}", f"{d_nd[q]:.6f}", f"{d_rc[q]:.6f}", f"{ov10[q]:.1f}", f"{ts[i, 0]:.6f}"]
            w.writerow(row)

    manifest = {
        "tag": args.tag, "utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "config": cfg, "baseline_config": base_cfg,
        "environment": {"python": platform.python_version(), "platform": platform.platform(), "torch": torch.__version__,
                        "torch_threads": torch.get_num_threads(), "sentence_transformers": sentence_transformers.__version__,
                        "numpy": np.__version__},
        "frozen_inputs_sha256": {"corpus_embeddings": fman["outputs_sha256"]["corpus_embeddings"],
                                 "dev_query_embeddings": fman["outputs_sha256"]["dev_query_embeddings"],
                                 "run_file": fman["outputs_sha256"]["run_file"], "split": base_cfg["data"]["split_sha256"],
                                 "secondary_subset": cfg["secondary_subset_sha256"]},
        "outputs_sha256": manifest_out,
        "timings_s": {k: round(v, 3) for k, v in timings.items()},
    }
    output_path(out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2))
    output_path(out_dir / "results_dev.json").write_text(json.dumps(results, indent=2))
    print(json.dumps({n: {"primary": r["primary_all_queries"], "ranking": r["ranking_vs_baseline"],
                          "embedding": r["embedding_change"], "scores": r["score_stats"],
                          "run_identical": r["run_identical_to_frozen_run_file"]} for n, r in results.items()}, indent=1))


if __name__ == "__main__":
    main()
