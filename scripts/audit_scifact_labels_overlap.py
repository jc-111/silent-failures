"""Experiment 0 follow-up: read-only audit of SciFact evidence status and train/test overlap.

Usage:
    python scripts/audit_scifact_labels_overlap.py [--data-dir data/scifact] [--out experiments/exp0_dataset_validation/label_overlap_audit.json]

Classification rule (no relevance definition is changed; this is a descriptive tag only):
  A qrels pair (query q, doc d) is "evidence" if d is a key in q's `metadata` field
  (BEIR's copy of the SciFact `evidence` dict: doc_id -> rationales with SUPPORT/CONTRADICT),
  and "cited, no evidence" otherwise (SciFact NoInfo cited abstracts).
"""

import argparse
import csv
import json
import sys
import re
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sfrd.outputs import latest, output_path  # noqa: E402,F401


def load(data_dir):
    queries = {}
    with open(data_dir / "queries.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            queries[r["_id"]] = r
    qrels = {}
    for path in sorted((data_dir / "qrels").glob("*.tsv")):
        split = defaultdict(set)
        with open(path, encoding="utf-8", newline="") as f:
            reader = csv.reader(f, delimiter="\t")
            next(reader)
            for q, d, _ in reader:
                split[q].add(d)
        qrels[path.stem] = split
    return queries, qrels


def evidence_breakdown(queries, split_qrels):
    pairs = Counter()
    claims = Counter()
    labels = Counter()
    for q, docs in split_qrels.items():
        ev_docs = set(queries[q].get("metadata") or {})
        n_ev = len(docs & ev_docs)
        pairs["evidence"] += n_ev
        pairs["cited_no_evidence"] += len(docs) - n_ev
        if n_ev == 0:
            claims["no_evidence_any_doc"] += 1
        elif n_ev == len(docs):
            claims["all_docs_evidence"] += 1
        else:
            claims["mixed"] += 1
        claim_labels = {e["label"] for v in (queries[q].get("metadata") or {}).values() for e in v}
        labels["|".join(sorted(claim_labels)) or "NONE"] += 1
    return {"pairs": dict(pairs), "claims": dict(claims), "claim_labels": dict(labels)}


def tokens(text):
    return set(re.sub(r"[^a-z0-9 ]", "", text.lower()).split())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/scifact")
    ap.add_argument("--out", default="experiments/exp0_dataset_validation/label_overlap_audit.json")
    args = ap.parse_args()
    queries, qrels = load(Path(args.data_dir))
    train, test = qrels["train"], qrels["test"]

    report = {"evidence_breakdown": {s: evidence_breakdown(queries, qrels[s]) for s in qrels}}

    # Exact duplicate claim text (case/whitespace-insensitive)
    by_text = defaultdict(list)
    for q in queries:
        by_text[" ".join(queries[q]["text"].lower().split())].append(q)
    split_of = {q: s for s in qrels for q in qrels[s]}
    report["exact_duplicate_claims"] = [
        {
            "text": queries[ids[0]]["text"],
            "queries": [
                {"id": q, "split": split_of[q], "qrels": sorted(qrels[split_of[q]][q]),
                 "evidence_docs": sorted(queries[q].get("metadata") or {})}
                for q in sorted(ids, key=int)
            ],
            "crosses_split": len({split_of[q] for q in ids}) > 1,
        }
        for ids in by_text.values() if len(ids) > 1
    ]

    # Test queries whose relevant docs are also relevant to some train query ("siblings")
    doc_to_train = defaultdict(set)
    for q, docs in train.items():
        for d in docs:
            doc_to_train[d].add(q)
    siblings = {}
    for q, docs in test.items():
        sib = sorted({t for d in docs for t in doc_to_train.get(d, ())}, key=int)
        if sib:
            tq = tokens(queries[q]["text"])
            siblings[q] = [
                {"train_id": t, "jaccard": round(len(tq & tokens(queries[t]["text"])) / len(tq | tokens(queries[t]["text"])), 3)}
                for t in sib
            ]
    linked_train = sorted({s["train_id"] for v in siblings.values() for s in v}, key=int)
    report["train_test_doc_sharing"] = {
        "test_queries_with_train_sibling": len(siblings),
        "test_queries_without_train_sibling": len(test) - len(siblings),
        "train_queries_linked_to_test": len(linked_train),
        "train_queries_not_linked_to_test": len(train) - len(linked_train),
        "test_query_ids_without_sibling": sorted(set(test) - set(siblings), key=int),
        "train_query_ids_linked_to_test": linked_train,
        "test_siblings": siblings,
    }

    # Doc-sharing groups within train (connected components), for a grouped dev/calibration split
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for q, docs in train.items():
        for d in docs:
            parent[find("q" + q)] = find("d" + d)
    groups = defaultdict(list)
    for q in train:
        groups[find("q" + q)].append(q)
    sizes = Counter(len(v) for v in groups.values())
    report["train_doc_sharing_groups"] = {"n_groups": len(groups), "group_size_counts": dict(sorted(sizes.items()))}

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    output_path(out).write_text(json.dumps(report, indent=2))
    summary = {k: v for k, v in report.items() if k != "train_test_doc_sharing"}
    summary["train_test_doc_sharing"] = {
        k: v for k, v in report["train_test_doc_sharing"].items() if not isinstance(v, (list, dict))
    }
    print(json.dumps(summary, indent=2))
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
