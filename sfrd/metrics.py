"""nDCG@k and Recall@k with trec_eval semantics.

Conventions (match trec_eval / pytrec_eval `ndcg_cut_k` and `recall_k`):
- A run is {query_id: {doc_id: score}}. Documents are ranked by score descending,
  ties broken by doc_id descending (string comparison), as trec_eval does.
- Gain is the qrels relevance value (binary here); discount is log2(rank + 1).
- Ideal DCG uses every judged doc with relevance > 0 for the query.
- Recall@k = relevant docs in top k / all relevant docs.
- Unlike pytrec_eval, queries in qrels with no run entry score 0 instead of being
  silently omitted; queries with no relevant docs raise an error.
"""

import math
import random


def rank(doc_scores):
    """Return doc ids ordered by score descending, then doc id descending."""
    return [d for d, _ in sorted(doc_scores.items(), key=lambda x: (x[1], x[0]), reverse=True)]


def ndcg_at_k(ranked, rels, k=10):
    relevant = {d: r for d, r in rels.items() if r > 0}
    if not relevant:
        raise ValueError("query has no relevant documents")
    dcg = sum(relevant.get(d, 0) / math.log2(i + 2) for i, d in enumerate(ranked[:k]))
    ideal = sorted(relevant.values(), reverse=True)[:k]
    idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg


def recall_at_k(ranked, rels, k=10):
    relevant = {d for d, r in rels.items() if r > 0}
    if not relevant:
        raise ValueError("query has no relevant documents")
    return len(relevant & set(ranked[:k])) / len(relevant)


def evaluate(run, qrels, k=10):
    """Return {query_id: {"ndcg@k": float, "recall@k": float}} for every query in qrels."""
    out = {}
    for q, rels in qrels.items():
        ranked = rank(run.get(q, {}))
        out[q] = {f"ndcg@{k}": ndcg_at_k(ranked, rels, k), f"recall@{k}": recall_at_k(ranked, rels, k)}
    return out


def mean(values):
    values = list(values)
    return sum(values) / len(values)


def bootstrap_ci(values, n_resamples=10_000, alpha=0.05, seed=0):
    """Percentile bootstrap CI for the mean over queries."""
    values = list(values)
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(rng.choices(values, k=n)) / n for _ in range(n_resamples))
    lo = means[int(math.floor(alpha / 2 * n_resamples))]
    hi = means[int(math.ceil((1 - alpha / 2) * n_resamples)) - 1]
    return lo, hi
