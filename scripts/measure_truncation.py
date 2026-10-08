"""Measure TAS-B token lengths and truncation rates (no encoding, no retrieval).

Usage (model files must already be in the local HF cache at the pinned revision):
    HF_HOME=.hf_cache HF_HUB_OFFLINE=1 .venv/bin/python scripts/measure_truncation.py

Reports corpus-wide truncation and truncation of relevant docs for the Option A train pool.
Test-split qrels are not used.
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sfrd.outputs import latest, output_path  # noqa: E402,F401

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sentence_transformers import SentenceTransformer  # noqa: E402

from sfrd.data import doc_text, load_corpus, load_qrels, load_queries  # noqa: E402


def summarize(lengths):
    s = sorted(lengths)
    q = lambda p: s[min(len(s) - 1, int(p * len(s)))]
    return {"n": len(s), "min": s[0], "p50": q(0.5), "p90": q(0.9), "p95": q(0.95), "p99": q(0.99), "max": s[-1],
            "mean": round(statistics.mean(s), 1)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp1_baseline.json")
    ap.add_argument("--out", default="experiments/exp1_healthy_baseline/truncation_report.json")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    data_dir = cfg["data"]["data_dir"]
    excluded = set(cfg["data"]["excluded_train_queries"])

    model = SentenceTransformer(cfg["model"]["name"], revision=cfg["model"]["revision"], device="cpu")
    tok = model.tokenizer
    limit = model.max_seq_length
    assert limit == cfg["model"]["max_seq_length"], (limit, cfg["model"]["max_seq_length"])

    corpus = load_corpus(data_dir)
    queries = load_queries(data_dir)
    train = {q: r for q, r in load_qrels(data_dir, "train").items() if q not in excluded}

    # Full (untruncated) length including [CLS]/[SEP]
    doc_ids = sorted(corpus)
    texts = [doc_text(corpus[d]) for d in doc_ids]
    full = tok(texts, add_special_tokens=True, truncation=False)["input_ids"]
    doc_len = dict(zip(doc_ids, (len(x) for x in full)))
    unk_id = tok.unk_token_id
    unk = sum(x.count(unk_id) for x in full)
    total_tokens = sum(len(x) for x in full)

    # Confirm the model's own tokenize() truncates to the limit
    longest = max(doc_ids, key=doc_len.get)
    feats = model.tokenize([doc_text(corpus[longest])])
    model_len = int(feats["input_ids"].shape[1])

    truncated = {d for d, n in doc_len.items() if n > limit}
    pool_rel = sorted({d for rels in train.values() for d in rels})
    pool_rel_trunc = [d for d in pool_rel if d in truncated]
    q_with_trunc = [q for q, rels in train.items() if any(d in truncated for d in rels)]
    q_all_trunc = [q for q, rels in train.items() if all(d in truncated for d in rels)]
    lost = [doc_len[d] - limit for d in truncated]
    lost_frac = [(doc_len[d] - limit) / (doc_len[d] - 2) for d in truncated]

    q_ids = sorted(queries)
    q_full = tok([queries[q] for q in q_ids], add_special_tokens=True, truncation=False)["input_ids"]

    report = {
        "model": cfg["model"]["name"], "revision": cfg["model"]["revision"],
        "max_seq_length_including_special_tokens": limit,
        "tokenizer": {"class": type(tok).__name__, "do_lower_case": getattr(tok, "do_lower_case", None),
                      "unk_rate_corpus": unk / total_tokens, "unk_tokens_corpus": unk},
        "model_tokenize_check": {"longest_doc": longest, "full_length": doc_len[longest], "model_input_length": model_len},
        "corpus": {
            "length": summarize(list(doc_len.values())),
            "truncated": len(truncated), "truncated_share": len(truncated) / len(doc_len),
            "tokens_lost": summarize(lost) if lost else None,
            "fraction_of_content_lost": summarize(lost_frac) if lost_frac else None,
        },
        "option_a_pool": {
            "n_queries": len(train),
            "relevant_docs": len(pool_rel),
            "relevant_docs_length": summarize([doc_len[d] for d in pool_rel]),
            "relevant_docs_truncated": len(pool_rel_trunc),
            "relevant_docs_truncated_share": len(pool_rel_trunc) / len(pool_rel),
            "queries_with_any_truncated_relevant_doc": len(q_with_trunc),
            "queries_with_all_relevant_docs_truncated": len(q_all_trunc),
        },
        "queries_all": {"length": summarize([len(x) for x in q_full]), "truncated": sum(len(x) > limit for x in q_full)},
        "truncated_doc_ids": sorted(truncated),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    output_path(out).write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "truncated_doc_ids"}, indent=2))


if __name__ == "__main__":
    main()
