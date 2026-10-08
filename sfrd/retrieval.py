"""Exact dot-product search with deterministic tie-breaking (no normalisation, no ANN)."""

import numpy as np


def exact_search(query_emb, doc_emb, doc_ids, top_k=100):
    """Return (indices, scores), each shaped (n_queries, top_k).

    Ranking: score descending, then doc id descending (string order), matching
    trec_eval / sfrd.metrics.rank so stored ranks and metric ranks agree.
    """
    scores = query_emb @ doc_emb.T  # float32, exact
    # Position of each doc id in descending string order; smaller = ranked earlier on ties.
    desc_pos = np.empty(len(doc_ids), dtype=np.int64)
    desc_pos[np.argsort(np.array(doc_ids, dtype=object))[::-1]] = np.arange(len(doc_ids))
    idx = np.empty((scores.shape[0], top_k), dtype=np.int64)
    for i, row in enumerate(scores):
        order = np.lexsort((desc_pos, -row))  # last key is primary
        idx[i] = order[:top_k]
    return idx, np.take_along_axis(scores, idx, axis=1)


def count_ties(top_scores):
    """Number of adjacent equal-score pairs within each query's stored ranking."""
    return int((np.diff(top_scores, axis=1) == 0).sum())
