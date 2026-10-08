"""Phase 2, Experiment 5: read-only structural audit of BEIR FiQA-2018 (no encoding, no retrieval).

Usage (tokenizer files must already be in the local HF cache at the pinned revision):
    HF_HOME=.hf_cache HF_HUB_OFFLINE=1 .venv/bin/python scripts/audit_fiqa.py

Test qrels are used only for structural checks: counts, label values, broken references,
duplicate queries and relevant-doc sharing with train/dev (sibling links). Relevant-document
characteristics (lengths, truncation) are reported for train and dev only.
"""

import argparse
import csv
import hashlib
import json
import sys
import re
import statistics
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sfrd.outputs import latest, output_path  # noqa: E402,F401

SPLITS = ("train", "dev", "test")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_jsonl(path):
    rows, ids = {}, Counter()
    with open(path, encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            ids[r["_id"]] += 1
            rows[r["_id"]] = r
    return rows, [i for i, c in ids.items() if c > 1]


def load_qrels(path):
    qrels, rows, dup_pairs = defaultdict(dict), 0, 0
    with open(path, encoding="utf-8", newline="") as f:
        reader = csv.reader(f, delimiter="\t")
        header = next(reader)
        for q, d, s in reader:
            rows += 1
            if d in qrels[q]:
                dup_pairs += 1
            qrels[q][d] = int(s)
    return dict(qrels), header, rows, dup_pairs


def norm(text):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()


def summarize(values):
    s = sorted(values)
    q = lambda p: s[min(len(s) - 1, int(p * len(s)))]
    return {"n": len(s), "min": s[0], "p10": q(0.1), "p50": q(0.5), "p90": q(0.9), "p99": q(0.99),
            "max": s[-1], "mean": round(statistics.mean(s), 2)}


def components(qrels_by_split, splits):
    """Connected components of queries that share >= 1 relevant doc, over the given splits."""
    parent = {}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    owner = {}
    for sp in splits:
        for q, docs in qrels_by_split[sp].items():
            node = (sp, q)
            parent.setdefault(node, node)
            for d in docs:
                if d in owner:
                    parent[find(node)] = find(owner[d])
                else:
                    owner[d] = node
    groups = defaultdict(list)
    for node in parent:
        groups[find(node)].append(node)
    return list(groups.values())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="data/fiqa")
    ap.add_argument("--config", default="configs/exp1_baseline.json")
    ap.add_argument("--out", default="experiments/exp5_fiqa_audit/audit_report.json")
    args = ap.parse_args()
    data = Path(args.data_dir)
    rep = {"files_sha256": {str(p.relative_to(data)): sha256(p)
                            for p in sorted(data.rglob("*")) if p.is_file() and not p.name.startswith(".")}}

    corpus, dup_doc_ids = load_jsonl(data / "corpus.jsonl")
    queries, dup_q_ids = load_jsonl(data / "queries.jsonl")
    qrels, headers, rows, dup_pairs = {}, {}, {}, {}
    for sp in SPLITS:
        qrels[sp], headers[sp], rows[sp], dup_pairs[sp] = load_qrels(data / "qrels" / f"{sp}.tsv")

    # 1. Integrity
    split_sets = {sp: set(qrels[sp]) for sp in SPLITS}
    in_any = set().union(*split_sets.values())
    rep["integrity"] = {
        "n_docs": len(corpus), "n_queries": len(queries),
        "duplicate_doc_ids": len(dup_doc_ids), "duplicate_query_ids": len(dup_q_ids),
        "docs_empty_text": sum(not r["text"].strip() for r in corpus.values()),
        "docs_nonempty_title": sum(bool(r.get("title", "").strip()) for r in corpus.values()),
        "docs_nonempty_metadata": sum(bool(r.get("metadata")) for r in corpus.values()),
        "queries_empty_text": sum(not r["text"].strip() for r in queries.values()),
        "queries_nonempty_metadata": sum(bool(r.get("metadata")) for r in queries.values()),
        "queries_without_qrels": len(set(queries) - in_any),
        "qrels_headers": headers, "qrels_rows": rows, "qrels_duplicate_pairs": dup_pairs,
        "qrels_unknown_query_ids": {sp: len(split_sets[sp] - set(queries)) for sp in SPLITS},
        "qrels_unknown_doc_ids": {sp: sum(d not in corpus for v in qrels[sp].values() for d in v) for sp in SPLITS},
        "query_id_overlap_between_splits": {f"{a}-{b}": len(split_sets[a] & split_sets[b])
                                            for i, a in enumerate(SPLITS) for b in SPLITS[i + 1:]},
    }

    # 2. Label distribution
    rep["labels"] = {}
    for sp in SPLITS:
        per_q = [len(v) for v in qrels[sp].values()]
        rep["labels"][sp] = {
            "n_queries": len(qrels[sp]), "n_judgments": sum(per_q),
            "score_values": dict(Counter(s for v in qrels[sp].values() for s in v.values())),
            "relevant_per_query": summarize(per_q),
            "share_queries_with_1_relevant": round(sum(n == 1 for n in per_q) / len(per_q), 4),
            "relevant_per_query_hist": {str(k): v for k, v in sorted(Counter(min(n, 10) for n in per_q).items())},
        }

    # 3. Duplicates (exact text after normalisation)
    qtext = defaultdict(list)
    for sp in SPLITS:
        for q in qrels[sp]:
            qtext[norm(queries[q]["text"])].append((sp, q))
    dup_groups = [v for v in qtext.values() if len(v) > 1]
    cross = Counter("-".join(sorted({sp for sp, _ in g})) for g in dup_groups if len({sp for sp, _ in g}) > 1)
    same_rels = sum(len({frozenset(qrels[sp][q]) for sp, q in g}) == 1 for g in dup_groups)
    dtext = Counter(norm(r["text"]) for r in corpus.values())
    all_rel_docs = {d for sp in SPLITS for v in qrels[sp].values() for d in v}
    rel_dup_docs = sum(dtext[norm(corpus[d]["text"])] > 1 for d in all_rel_docs)
    rep["duplicates"] = {
        "query_text_duplicate_groups": len(dup_groups),
        "queries_in_duplicate_groups": sum(len(g) for g in dup_groups),
        "cross_split_duplicate_groups": dict(cross),
        "duplicate_groups_with_identical_qrels": same_rels,
        "doc_text_duplicate_groups": sum(c > 1 for c in dtext.values()),
        "docs_in_duplicate_groups": sum(c for c in dtext.values() if c > 1),
        "relevant_docs_with_duplicate_text": rel_dup_docs,
        "examples_cross_split": [g for g in dup_groups if len({sp for sp, _ in g}) > 1][:5],
    }

    # 4. Sibling structure (queries sharing >= 1 relevant doc)
    rel_owner = defaultdict(set)
    for sp in SPLITS:
        for q, v in qrels[sp].items():
            for d in v:
                rel_owner[d].add((sp, q))
    sib = {}
    for sp in SPLITS:
        linked = Counter()
        for q, v in qrels[sp].items():
            others = {o for d in v for o in rel_owner[d]} - {(sp, q)}
            for other_sp in {o[0] for o in others}:
                linked[other_sp] += 1
            if not others:
                linked["none"] += 1
        sib[sp] = {"queries_with_sibling_in": dict(linked)}
    for name, sps in {"train": ["train"], "dev": ["dev"], "test": ["test"], "train+dev": ["train", "dev"]}.items():
        comps = components(qrels, sps)
        sizes = [len(c) for c in comps]
        sib[f"groups_{name}"] = {"n_groups": len(comps), "size": summarize(sizes),
                                 "singletons": sum(s == 1 for s in sizes),
                                 "largest_group_share": round(max(sizes) / sum(sizes), 4)}
    comps_all = components(qrels, list(SPLITS))
    mixed = Counter("-".join(sorted({sp for sp, _ in c})) for c in comps_all if len({sp for sp, _ in c}) > 1)
    sib["cross_split_groups"] = dict(mixed)
    rep["siblings"] = sib

    # 5. Relevant-document characteristics (train and dev only) and corpus lengths
    from transformers import AutoTokenizer
    cfg = json.loads(Path(args.config).read_text())
    tok = AutoTokenizer.from_pretrained(cfg["model"]["name"], revision=cfg["model"]["revision"])
    ids = list(corpus)
    texts = [corpus[d]["text"] if not corpus[d].get("title") else f"{corpus[d]['title']} {corpus[d]['text']}"
             for d in ids]
    lengths = {}
    for i in range(0, len(ids), 2000):
        enc = tok(texts[i:i + 2000], add_special_tokens=True, truncation=False)["input_ids"]
        lengths.update({d: len(e) for d, e in zip(ids[i:i + 2000], enc)})

    def doc_stats(doc_ids):
        ls = [lengths[d] for d in doc_ids]
        return {"n": len(ls), "tokens": summarize(ls),
                "share_over_128": round(sum(x > 128 for x in ls) / len(ls), 4),
                "share_over_512": round(sum(x > 512 for x in ls) / len(ls), 4)}

    rel_trdev = {d for sp in ("train", "dev") for v in qrels[sp].values() for d in v}
    qlens = {sp: [len(tok(queries[q]["text"])["input_ids"]) for q in qrels[sp]] for sp in ("train", "dev")}
    rep["lengths"] = {
        "corpus": doc_stats(ids),
        "relevant_docs_train_dev": doc_stats(sorted(rel_trdev)),
        "query_tokens": {sp: summarize(v) for sp, v in qlens.items()},
        "docs_relevant_to_any_split": len(all_rel_docs),
        "share_corpus_relevant_to_any_split": round(len(all_rel_docs) / len(corpus), 4),
    }

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    output_path(args.out).write_text(json.dumps(rep, indent=2) + "\n")
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
