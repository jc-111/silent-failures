"""Experiment 0: read-only validation of the local BEIR-format SciFact dataset.

Usage:
    python scripts/validate_scifact.py [--data-dir data/scifact] [--out experiments/exp0_dataset_validation/validation_report.json]

The raw files are only read, never modified. Uses the Python standard library only.
"""

import argparse
import csv
import hashlib
import json
import platform
import statistics
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sfrd.outputs import latest, output_path  # noqa: E402,F401


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path):
    """Return (records, parse_errors). Blank lines are counted as errors."""
    records, errors = [], []
    with open(path, encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            if not line.strip():
                errors.append({"line": lineno, "error": "blank line"})
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as e:
                errors.append({"line": lineno, "error": str(e)})
    return records, errors


def length_stats(values):
    if not values:
        return {}
    return {
        "min": min(values),
        "median": statistics.median(values),
        "mean": round(statistics.mean(values), 2),
        "max": max(values),
    }


def check_jsonl_ids(records, required_fields):
    ids = [r.get("_id") for r in records]
    dup = [i for i, c in Counter(ids).items() if c > 1]
    missing = {f: sum(1 for r in records if f not in r) for f in required_fields}
    empty = {
        f: sum(1 for r in records if f in r and (r[f] is None or (isinstance(r[f], str) and not r[f].strip())))
        for f in required_fields
    }
    non_string_ids = sum(1 for i in ids if not isinstance(i, str))
    keysets = Counter(tuple(sorted(r.keys())) for r in records)
    return {
        "n_records": len(records),
        "n_unique_ids": len(set(ids)),
        "duplicate_ids": dup,
        "non_string_ids": non_string_ids,
        "missing_fields": missing,
        "empty_fields": empty,
        "key_schemas": {"|".join(k): v for k, v in keysets.items()},
    }


def load_qrels(path):
    rows, errors = [], []
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader, None)
        for lineno, row in enumerate(reader, 2):
            if len(row) != 3 or any(not c.strip() for c in row):
                errors.append({"line": lineno, "row": row})
                continue
            q, d, s = row
            try:
                s = int(s)
            except ValueError:
                errors.append({"line": lineno, "row": row, "error": "non-integer score"})
                continue
            rows.append((q, d, s))
    return header, rows, errors


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/scifact")
    ap.add_argument("--out", default="experiments/exp0_dataset_validation/validation_report.json")
    args = ap.parse_args()
    data_dir = Path(args.data_dir)

    files = sorted(p for p in data_dir.rglob("*") if p.is_file() and p.name != ".DS_Store")
    report = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "data_dir": str(data_dir),
        "files": {
            str(p.relative_to(data_dir)): {"bytes": p.stat().st_size, "sha256": sha256(p)} for p in files
        },
    }

    # Corpus
    corpus, corpus_err = load_jsonl(data_dir / "corpus.jsonl")
    c = check_jsonl_ids(corpus, ["_id", "title", "text"])
    c["parse_errors"] = corpus_err
    c["empty_title_count"] = sum(1 for r in corpus if not (r.get("title") or "").strip())
    c["empty_text_count"] = sum(1 for r in corpus if not (r.get("text") or "").strip())
    c["text_word_length"] = length_stats([len((r.get("text") or "").split()) for r in corpus])
    c["title_word_length"] = length_stats([len((r.get("title") or "").split()) for r in corpus])
    c["metadata_nonempty"] = sum(1 for r in corpus if r.get("metadata"))
    # Exact duplicate content under different IDs
    content = defaultdict(list)
    for r in corpus:
        content[((r.get("title") or "").strip(), (r.get("text") or "").strip())].append(r["_id"])
    c["duplicate_content_groups"] = [ids for ids in content.values() if len(ids) > 1]
    text_only = defaultdict(list)
    for r in corpus:
        t = (r.get("text") or "").strip()
        if t:
            text_only[t].append(r["_id"])
    c["duplicate_text_groups"] = [ids for ids in text_only.values() if len(ids) > 1]
    report["corpus"] = c
    corpus_ids = {r["_id"] for r in corpus}

    # Queries
    queries, query_err = load_jsonl(data_dir / "queries.jsonl")
    q = check_jsonl_ids(queries, ["_id", "text"])
    q["parse_errors"] = query_err
    q["text_word_length"] = length_stats([len((r.get("text") or "").split()) for r in queries])
    qtext = defaultdict(list)
    for r in queries:
        qtext[(r.get("text") or "").strip().lower()].append(r["_id"])
    q["duplicate_text_groups"] = [ids for ids in qtext.values() if len(ids) > 1]
    # Metadata: SciFact rationale/label annotations keyed by corpus doc id
    meta_nonempty = [r for r in queries if r.get("metadata")]
    label_counts = Counter()
    meta_doc_refs = set()
    for r in meta_nonempty:
        for doc_id, evs in r["metadata"].items():
            meta_doc_refs.add((r["_id"], doc_id))
            for ev in evs:
                label_counts[ev.get("label")] += 1
    q["metadata_nonempty"] = len(meta_nonempty)
    q["metadata_evidence_labels"] = dict(label_counts)
    report["queries"] = q
    query_ids = {r["_id"] for r in queries}

    # Qrels per split
    splits = {}
    qrel_pairs_all = set()
    split_qids = {}
    for path in sorted((data_dir / "qrels").glob("*.tsv")):
        split = path.stem
        header, rows, errs = load_qrels(path)
        pairs = [(a, b) for a, b, _ in rows]
        per_query = Counter(a for a, _ in pairs)
        qids = set(per_query)
        split_qids[split] = qids
        qrel_pairs_all |= set(pairs)
        splits[split] = {
            "header": header,
            "n_judgments": len(rows),
            "n_queries": len(qids),
            "n_unique_docs": len({b for _, b in pairs}),
            "score_values": dict(Counter(s for *_, s in rows)),
            "duplicate_pairs": [p for p, n in Counter(pairs).items() if n > 1],
            "malformed_rows": errs,
            "qids_missing_from_queries": sorted(qids - query_ids, key=int),
            "docids_missing_from_corpus": sorted({b for _, b in pairs} - corpus_ids),
            "relevant_docs_per_query": dict(sorted(Counter(per_query.values()).items())),
        }
    report["qrels"] = splits

    # Cross-file checks
    names = sorted(split_qids)
    overlaps = {
        f"{a}&{b}": sorted(split_qids[a] & split_qids[b], key=int)
        for i, a in enumerate(names) for b in names[i + 1:]
    }
    judged = set().union(*split_qids.values()) if split_qids else set()
    unjudged = sorted(query_ids - judged, key=int)
    meta_qids = {r["_id"] for r in meta_nonempty}
    report["cross_checks"] = {
        "split_query_overlap": overlaps,
        "queries_without_any_qrels": len(unjudged),
        "queries_without_any_qrels_with_metadata": len(set(unjudged) & meta_qids),
        "metadata_pairs": len(meta_doc_refs),
        "metadata_pairs_not_in_qrels": len(meta_doc_refs - qrel_pairs_all),
        "qrel_pairs_not_in_metadata": len(qrel_pairs_all - meta_doc_refs),
        "metadata_docids_missing_from_corpus": len({d for _, d in meta_doc_refs} - corpus_ids),
        "corpus_docs_never_judged_relevant": len(corpus_ids - {d for _, d in qrel_pairs_all}),
    }

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    output_path(out).write_text(json.dumps(report, indent=2))
    print(json.dumps({k: v for k, v in report.items() if k != "files"}, indent=2, default=str)[:20000])
    print(f"\nWrote {out}")


if __name__ == "__main__":
    main()
