"""Generate candidate dev/calibration splits of the Option A train pool (no retrieval results used).

Usage:
    .venv/bin/python scripts/make_split_candidates.py

Rules (approved D1/D2):
- Pool = BEIR train queries minus the cross-split exact duplicates (871, 1291): 807 queries.
- Queries sharing any relevant doc form one group (connected components); groups are never split.
- Groups are assigned greedily (largest first; seeded shuffle breaks ties) to whichever side keeps
  query count, NoInfo count, truncated-relevant-doc count and multi-query-group membership
  closest to the target ratio. (Without the last feature, largest-first pushes most sibling
  groups into calibration.)
- Option B subsets = each side intersected with train queries sharing no relevant doc with test.
Only label structure and token lengths are used. No retrieval scores exist yet.
"""

import argparse
import hashlib
import json
import math
import random
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from sfrd.outputs import latest, output_path  # noqa: E402,F401

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from sfrd.data import load_qrels, load_query_evidence  # noqa: E402

FRACTIONS = [0.25, 1 / 3, 0.40, 0.50]
SEEDS = range(20)


def groups_by_shared_docs(qrels):
    parent = {}

    def find(x):
        while parent.setdefault(x, x) != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for q, rels in qrels.items():
        for d in rels:
            parent[find("q" + q)] = find("d" + d)
    groups = defaultdict(list)
    for q in qrels:
        groups[find("q" + q)].append(q)
    return sorted((sorted(g, key=int) for g in groups.values()), key=lambda g: int(g[0]))


def assign(groups, features, frac, seed):
    rng = random.Random(seed)
    order = groups[:]
    rng.shuffle(order)
    order.sort(key=len, reverse=True)  # stable: shuffle decides ties
    totals = {k: sum(features[k][q] for g in groups for q in g) for k in features}
    target = {"dev": frac, "calibration": 1 - frac}
    acc = {s: Counter() for s in target}
    out = {s: [] for s in target}
    for g in order:
        gf = {k: sum(features[k][q] for q in g) for k in features}

        def cost(side):
            c = 0.0
            for s in target:
                for k in features:
                    v = acc[s][k] + (gf[k] if s == side else 0)
                    c += ((v - target[s] * totals[k]) / max(totals[k], 1)) ** 2
            return c

        side = min(target, key=lambda s: (cost(s), s))
        out[side].extend(g)
        for k in features:
            acc[side][k] += gf[k]
    return {s: sorted(v, key=int) for s, v in out.items()}


def describe(ids, qrels, groups_of, evidence, trunc, option_b, query_len):
    n = len(ids)
    sizes = Counter(len(groups_of[q]) for q in ids)
    gids = {id(groups_of[q]) for q in ids}
    noinfo = sum(1 for q in ids if not (evidence[q] & set(qrels[q])))
    mixed = sum(1 for q in ids if 0 < len(evidence[q] & set(qrels[q])) < len(qrels[q]))
    nrel = [len(qrels[q]) for q in ids]
    return {
        "queries": n,
        "groups": len(gids),
        "queries_in_multi_query_groups": sum(c for s, c in sizes.items() if s > 1),
        "largest_group": max(len(groups_of[q]) for q in ids),
        "noinfo_share": round(noinfo / n, 3),
        "mixed_evidence_share": round(mixed / n, 3),
        "mean_relevant_per_query": round(statistics.mean(nrel), 3),
        "multi_relevant_share": round(sum(x > 1 for x in nrel) / n, 3),
        "truncated_relevant_share": round(sum(trunc[q] for q in ids) / n, 3),
        "option_b_queries": sum(1 for q in ids if q in option_b),
        "mean_query_tokens": round(statistics.mean(query_len[q] for q in ids), 1),
        "worst_case_95ci_halfwidth": round(1.96 * 0.5 / math.sqrt(n), 3),
        "disjoint_windows_25": n // 25,
        "disjoint_windows_50": n // 50,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/exp1_baseline.json")
    ap.add_argument("--truncation", default="experiments/exp1_healthy_baseline/truncation_report.json")
    ap.add_argument("--out-dir", default="data/splits/candidates")
    ap.add_argument("--summary", default="experiments/exp1_healthy_baseline/split_candidates.json")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    cfg = json.loads(Path(args.config).read_text())
    data_dir = Path(cfg["data"]["data_dir"])
    excluded = set(cfg["data"]["excluded_train_queries"])

    train_all = load_qrels(data_dir, "train")
    test = load_qrels(data_dir, "test")
    qrels = {q: r for q, r in train_all.items() if q not in excluded}
    evidence = load_query_evidence(data_dir)
    truncated_docs = set(json.loads(Path(args.truncation).read_text())["truncated_doc_ids"])
    test_docs = {d for r in test.values() for d in r}
    option_b = {q for q, r in qrels.items() if not (set(r) & test_docs)}

    from transformers import AutoTokenizer  # local cache only

    tok = AutoTokenizer.from_pretrained(cfg["model"]["name"], revision=cfg["model"]["revision"])
    from sfrd.data import load_queries

    queries = load_queries(data_dir)
    query_len = {q: len(tok(queries[q])["input_ids"]) for q in qrels}

    groups = groups_by_shared_docs(qrels)
    groups_of = {q: g for g in groups for q in g}
    features = {
        "queries": {q: 1 for q in qrels},
        "noinfo": {q: int(not (evidence[q] & set(qrels[q]))) for q in qrels},
        "trunc": {q: int(any(d in truncated_docs for d in qrels[q])) for q in qrels},
        "multi": {q: int(len(groups_of[q]) > 1) for q in qrels},
    }
    trunc = features["trunc"]

    source_hashes = {
        p: hashlib.sha256((data_dir / p).read_bytes()).hexdigest()
        for p in ["queries.jsonl", "qrels/train.tsv", "qrels/test.tsv"]
    }
    pool_stats = describe(sorted(qrels, key=int), qrels, groups_of, evidence, trunc, option_b, query_len)
    summary = {
        "pool": {"size": len(qrels), "excluded": sorted(excluded, key=int), "groups": len(groups),
                 "group_size_counts": dict(sorted(Counter(len(g) for g in groups).items())),
                 "option_b_size": len(option_b), "stats": pool_stats},
        "candidates": {},
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    for frac in FRACTIONS:
        name = f"optA_dev{round(frac * 100):02d}_seed{args.seed}"
        split = assign(groups, features, frac, args.seed)
        assert not set(split["dev"]) & set(split["calibration"])
        assert len(split["dev"]) + len(split["calibration"]) == len(qrels)
        for g in groups:  # no group straddles the split
            assert len({("dev" if q in split["dev"] else "cal") for q in g}) == 1
        # Stability of balance across seeds (same rule, different tie-breaking)
        seed_noinfo_gap, seed_dev_size = [], []
        for s in SEEDS:
            alt = assign(groups, features, frac, s)
            share = lambda ids: sum(features["noinfo"][q] for q in ids) / len(ids)
            seed_noinfo_gap.append(abs(share(alt["dev"]) - share(alt["calibration"])))
            seed_dev_size.append(len(alt["dev"]))
        record = {
            "name": name, "dev_fraction_target": round(frac, 4), "seed": args.seed,
            "rule": "grouped by shared relevant doc; greedy balance of queries, NoInfo, truncated-relevant, multi-query-group membership",
            "source_sha256": source_hashes,
            "dev": split["dev"], "calibration": split["calibration"],
            "dev_option_b": [q for q in split["dev"] if q in option_b],
            "calibration_option_b": [q for q in split["calibration"] if q in option_b],
        }
        output_path(out_dir / f"{name}.json").write_text(json.dumps(record, indent=1))
        summary["candidates"][name] = {
            "dev": describe(split["dev"], qrels, groups_of, evidence, trunc, option_b, query_len),
            "calibration": describe(split["calibration"], qrels, groups_of, evidence, trunc, option_b, query_len),
            "across_20_seeds": {"dev_size_range": [min(seed_dev_size), max(seed_dev_size)],
                                "max_noinfo_share_gap": round(max(seed_noinfo_gap), 4)},
        }
    output_path(args.summary).write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
