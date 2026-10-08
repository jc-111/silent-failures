"""Phase 2: build the frozen FiQA partitions (no encoding, no retrieval).

Usage:
    .venv/bin/python scripts/make_fiqa_partitions.py [--config configs/phase2_prep.json]

Official-train queries are split into lr_train / development / calibration / healthy-validation extra;
official dev joins healthy validation; official test is never assigned. Queries linked as near-duplicates
(token Jaccard or identical relevant-doc text) stay together: components touching test are excluded
(train and official-dev members alike), components touching official dev go to healthy validation. Test qrels are read only to build these links.
"""

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

SPLITS = ("train", "dev", "test")


def norm(text):
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]", " ", text.lower())).strip()


def load(data_dir):
    queries = {}
    with open(data_dir / "queries.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            queries[r["_id"]] = r["text"]
    docs = {}
    with open(data_dir / "corpus.jsonl", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            docs[r["_id"]] = r["text"]
    qrels = {}
    for sp in SPLITS:
        m = defaultdict(set)
        with open(data_dir / "qrels" / f"{sp}.tsv", encoding="utf-8", newline="") as f:
            reader = csv.reader(f, delimiter="\t")
            next(reader)
            for q, d, _ in reader:
                m[q].add(d)
        qrels[sp] = dict(m)
    return queries, docs, qrels


def near_duplicate_links(queries, docs, qrels, jaccard_min):
    """Return a list of (q1, q2, reason) linking queries across all official splits."""
    qids = sorted(q for sp in SPLITS for q in qrels[sp])
    toks = {q: set(norm(queries[q]).split()) for q in qids}
    inv = defaultdict(set)
    for q, t in toks.items():
        for w in t:
            inv[w].add(q)
    links = set()
    for q, t in toks.items():
        # Any pair with Jaccard >= jaccard_min shares at least one of q's rarest
        # ceil((1 - jaccard_min) * |t|) + 1 tokens, so this candidate set is exhaustive.
        n_rare = int(np.ceil((1 - jaccard_min) * len(t))) + 1
        rare = sorted(t, key=lambda w: (len(inv[w]), w))[:n_rare]
        for q2 in set().union(*(inv[w] for w in rare)) if rare else ():
            if q2 > q and len(t & toks[q2]) / len(t | toks[q2]) >= jaccard_min:
                links.add((q, q2, "query_text"))
    by_text = defaultdict(set)
    for sp in SPLITS:
        for q, ds in qrels[sp].items():
            for d in ds:
                if docs[d].strip():
                    by_text[norm(docs[d])].add(q)
    for qs in by_text.values():
        qs = sorted(qs)
        for q2 in qs[1:]:
            links.add((qs[0], q2, "relevant_doc_text"))
    return sorted(links)


def components(nodes, links):
    parent = {n: n for n in nodes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b, _ in links:
        parent[find(a)] = find(b)
    groups = defaultdict(list)
    for n in nodes:
        groups[find(n)].append(n)
    return sorted(sorted(g) for g in groups.values())


def build(cfg, data_dir):
    pc = cfg["partitions"]
    queries, docs, qrels = load(data_dir)
    split_of = {q: sp for sp in SPLITS for q in qrels[sp]}
    links = near_duplicate_links(queries, docs, qrels, pc["near_duplicate_rule"]["query_token_jaccard_min"])
    comps = components(sorted(split_of), links)

    excluded, forced_hv, free = [], [], []
    for comp in comps:
        splits_in = {split_of[q] for q in comp}
        if "test" in splits_in:
            excluded += [q for q in comp if split_of[q] != "test"]
            continue
        train_members = [q for q in comp if split_of[q] == "train"]
        if not train_members:
            continue
        if "dev" in splits_in:
            forced_hv += train_members
        else:
            free.append(train_members)

    rng = np.random.default_rng(pc["seed"])
    order = rng.permutation(len(free))
    targets = dict(pc["sizes"])
    parts = {name: [] for name in targets}
    hv_extra = list(forced_hv)
    for i in order:
        comp = free[i]
        for name, size in targets.items():
            if len(parts[name]) + len(comp) <= size:
                parts[name] += comp
                break
        else:
            hv_extra += comp

    canary_rng = np.random.default_rng(pc["seed"] + 1)
    cal_sorted = sorted(parts["calibration"])
    canaries = sorted(cal_sorted[i] for i in canary_rng.choice(len(cal_sorted), pc["n_canaries"], replace=False))
    official_dev = sorted(set(qrels["dev"]) - set(excluded))
    out = {
        "config": "configs/phase2_prep.json",
        "seed": pc["seed"],
        "rules": {k: pc[k] for k in ("near_duplicate_rule", "linked_to_test", "linked_to_official_dev")},
        "partitions": {
            "lr_train": sorted(parts["lr_train"]),
            "development": sorted(parts["development"]),
            "calibration": cal_sorted,
            "calibration_canaries": canaries,
            "calibration_window_pool": sorted(set(cal_sorted) - set(canaries)),
            "healthy_validation": sorted(hv_extra + official_dev),
            "healthy_validation_from_train": sorted(hv_extra),
        },
        "excluded_linked_to_test": sorted(excluded),
        "forced_to_healthy_validation": sorted(forced_hv),
        "links": [list(link) for link in links],
        "official_test_query_count": len(qrels["test"]),
    }
    out["counts"] = {k: len(v) for k, v in out["partitions"].items()}
    out["counts"]["excluded_linked_to_test"] = len(excluded)
    out["counts"]["near_duplicate_links"] = len(links)
    return out, split_of, comps


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/phase2_prep.json")
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    out, _, _ = build(cfg, Path(cfg["data"]["data_dir"]))
    path = Path(cfg["partitions"]["output"])
    if path.exists():
        sys.exit(f"{path} already exists (frozen); refusing to overwrite")
    text = json.dumps(out, indent=1) + "\n"
    path.write_text(text)
    print(json.dumps(out["counts"], indent=2))
    print("sha256", hashlib.sha256(text.encode()).hexdigest())


if __name__ == "__main__":
    main()
