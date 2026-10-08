"""Read-only loaders for the BEIR-format SciFact files.

Query `metadata` (SciFact evidence annotations, which contain gold doc IDs) is never
returned by `load_queries`; use `load_query_evidence` explicitly for descriptive analysis.
"""

import csv
import json
from collections import defaultdict
from pathlib import Path


def load_corpus(data_dir):
    """Return {doc_id: {"title": str, "text": str}}."""
    corpus = {}
    with open(Path(data_dir) / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            corpus[r["_id"]] = {"title": r["title"], "text": r["text"]}
    return corpus


def doc_text(doc):
    """Approved document representation: title + ' ' + abstract."""
    return f"{doc['title']} {doc['text']}"


def load_queries(data_dir):
    """Return {query_id: text}. Metadata is deliberately dropped."""
    queries = {}
    with open(Path(data_dir) / "queries.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            queries[r["_id"]] = r["text"]
    return queries


def load_query_evidence(data_dir):
    """Return {query_id: set(doc_ids with SciFact evidence)}. For descriptive breakdowns only."""
    evidence = {}
    with open(Path(data_dir) / "queries.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            evidence[r["_id"]] = set(r.get("metadata") or {})
    return evidence


def load_qrels(data_dir, split):
    """Return {query_id: {doc_id: relevance}} for one split ('train' or 'test')."""
    qrels = defaultdict(dict)
    with open(Path(data_dir) / "qrels" / f"{split}.tsv", encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)
        for q, d, s in reader:
            qrels[q][d] = int(s)
    return dict(qrels)
