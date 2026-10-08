import numpy as np

from sfrd.metrics import rank
from sfrd.retrieval import count_ties, exact_search


def test_exact_search_matches_brute_force_and_metric_ranking():
    rng = np.random.default_rng(0)
    docs = rng.normal(size=(50, 8)).astype(np.float32)
    queries = rng.normal(size=(5, 8)).astype(np.float32)
    doc_ids = [str(1000 + i) for i in range(50)]
    idx, scores = exact_search(queries, docs, doc_ids, top_k=10)
    for qi in range(5):
        full = {doc_ids[j]: float(queries[qi] @ docs[j]) for j in range(50)}
        assert [doc_ids[j] for j in idx[qi]] == rank(full)[:10]
        np.testing.assert_allclose(scores[qi], [full[doc_ids[j]] for j in idx[qi]], rtol=1e-6)


def test_ties_broken_by_doc_id_descending_like_trec_eval():
    docs = np.array([[1.0], [1.0], [2.0], [1.0]], dtype=np.float32)
    doc_ids = ["10", "9", "5", "100"]  # string order: "9" > "5" > "100" > "10"
    idx, scores = exact_search(np.array([[1.0]], dtype=np.float32), docs, doc_ids, top_k=4)
    ranked = [doc_ids[j] for j in idx[0]]
    assert ranked == ["5", "9", "100", "10"]
    assert ranked == rank({d: float(s) for d, s in zip(doc_ids, docs[:, 0])})
    assert count_ties(scores) == 2


def test_positive_query_rescaling_preserves_ranking_without_near_ties():
    rng = np.random.default_rng(1)
    docs = rng.normal(size=(200, 16)).astype(np.float32)
    queries = rng.normal(size=(20, 16)).astype(np.float32)
    doc_ids = [str(i) for i in range(200)]
    idx_a, s_a = exact_search(queries, docs, doc_ids, top_k=50)
    scaled = queries / np.linalg.norm(queries, axis=1, keepdims=True)
    idx_b, s_b = exact_search(scaled.astype(np.float32), docs, doc_ids, top_k=50)
    assert np.array_equal(idx_a, idx_b)
    assert not np.allclose(s_a, s_b)


def test_no_normalisation_applied():
    docs = np.array([[10.0, 0.0], [0.0, 1.0]], dtype=np.float32)
    idx, scores = exact_search(np.array([[0.2, 1.0]], dtype=np.float32), docs, ["a", "b"], top_k=2)
    # Cosine would prefer "b" (0.98 vs 0.20); unnormalised dot prefers "a" (2.0 vs 1.0).
    assert idx[0].tolist() == [0, 1]
    np.testing.assert_allclose(scores[0], [2.0, 1.0])
