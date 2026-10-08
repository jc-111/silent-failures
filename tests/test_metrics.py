import math
import random
from pathlib import Path

import pytest
import pytrec_eval

from sfrd.metrics import bootstrap_ci, evaluate, ndcg_at_k, rank, recall_at_k

DATA_DIR = Path(__file__).resolve().parents[1] / "data" / "scifact"
TOL = 1e-9


def reference(run, qrels, k=10):
    ev = pytrec_eval.RelevanceEvaluator(qrels, {f"ndcg_cut.{k}", f"recall.{k}"})
    return ev.evaluate(run)


def assert_matches_reference(run, qrels, k=10):
    ours = evaluate(run, qrels, k)
    ref = reference(run, qrels, k)
    for q in qrels:
        if q not in ref:  # pytrec_eval drops queries absent from the run; ours scores them 0
            assert ours[q] == {f"ndcg@{k}": 0.0, f"recall@{k}": 0.0}
            continue
        assert abs(ours[q][f"ndcg@{k}"] - ref[q][f"ndcg_cut_{k}"]) < TOL, q
        assert abs(ours[q][f"recall@{k}"] - ref[q][f"recall_{k}"]) < TOL, q


# ---- Hand-computed cases --------------------------------------------------

def ranked_with_relevant_at(position, n=20):
    docs = [f"n{i:02d}" for i in range(n)]
    docs.insert(position - 1, "rel")
    return docs


@pytest.mark.parametrize("position,expected", [(1, 1.0), (2, 1 / math.log2(3)), (10, 1 / math.log2(11)), (11, 0.0)])
def test_single_relevant_ndcg(position, expected):
    assert ndcg_at_k(ranked_with_relevant_at(position), {"rel": 1}) == pytest.approx(expected, abs=TOL)


@pytest.mark.parametrize("position,expected", [(1, 1.0), (10, 1.0), (11, 0.0)])
def test_single_relevant_recall(position, expected):
    assert recall_at_k(ranked_with_relevant_at(position), {"rel": 1}) == expected


def test_two_relevant_at_ranks_1_and_3():
    ranked = ["a", "x", "b", "y"]
    rels = {"a": 1, "b": 1}
    dcg = 1 + 1 / math.log2(4)
    idcg = 1 + 1 / math.log2(3)
    assert ndcg_at_k(ranked, rels) == pytest.approx(dcg / idcg, abs=TOL)
    assert recall_at_k(ranked, rels) == 1.0


def test_relevant_not_retrieved_counts_in_ideal():
    rels = {"a": 1, "missing": 1}
    assert ndcg_at_k(["a", "x"], rels) == pytest.approx(1 / (1 + 1 / math.log2(3)), abs=TOL)
    assert recall_at_k(["a", "x"], rels) == 0.5


def test_more_than_k_relevant():
    rels = {f"r{i}": 1 for i in range(12)}
    ranked = [f"r{i}" for i in range(12)]
    assert ndcg_at_k(ranked, rels) == pytest.approx(1.0, abs=TOL)
    assert recall_at_k(ranked, rels) == pytest.approx(10 / 12, abs=TOL)


def test_zero_relevant_rejected():
    with pytest.raises(ValueError):
        ndcg_at_k(["a"], {"a": 0})
    with pytest.raises(ValueError):
        recall_at_k(["a"], {})


def test_tie_break_doc_id_descending():
    assert rank({"a": 1.0, "c": 1.0, "b": 2.0}) == ["b", "c", "a"]


def test_missing_query_scores_zero():
    out = evaluate({}, {"q1": {"d1": 1}})
    assert out["q1"] == {"ndcg@10": 0.0, "recall@10": 0.0}


def test_bootstrap_ci_brackets_mean_and_is_deterministic():
    vals = [0.0, 1.0] * 50
    lo, hi = bootstrap_ci(vals, n_resamples=2000, seed=1)
    assert lo < 0.5 < hi
    assert (lo, hi) == bootstrap_ci(vals, n_resamples=2000, seed=1)
    assert bootstrap_ci([0.3] * 10, n_resamples=500) == (pytest.approx(0.3), pytest.approx(0.3))


# ---- Cross-check against pytrec_eval ---------------------------------------

def random_case(rng, n_queries=200, n_docs=60, tied_scores=False):
    qrels, run = {}, {}
    docs = [f"d{i:03d}" for i in range(n_docs)]
    for qi in range(n_queries):
        q = f"q{qi}"
        rel_docs = rng.sample(docs, rng.choice([1, 1, 1, 2, 3, 5, 12]))
        qrels[q] = {d: 1 for d in rel_docs}
        retrieved = rng.sample(docs, rng.randint(1, 40))
        if tied_scores:
            run[q] = {d: float(rng.randint(0, 4)) for d in retrieved}
        else:
            run[q] = {d: rng.random() for d in retrieved}
    return run, qrels


@pytest.mark.parametrize("seed", range(5))
def test_random_runs_match_pytrec_eval(seed):
    run, qrels = random_case(random.Random(seed))
    assert_matches_reference(run, qrels)


@pytest.mark.parametrize("seed", range(5))
def test_heavily_tied_runs_match_pytrec_eval(seed):
    run, qrels = random_case(random.Random(100 + seed), tied_scores=True)
    assert_matches_reference(run, qrels)


def test_query_missing_from_run_matches_documented_behaviour():
    run, qrels = random_case(random.Random(7), n_queries=20)
    del run["q3"]
    assert_matches_reference(run, qrels)


# ---- Synthetic runs on real SciFact train qrels (no retrieval, no test split) ----

needs_data = pytest.mark.skipif(not DATA_DIR.exists(), reason="SciFact data not present")


@pytest.fixture(scope="module")
def train_qrels():
    from sfrd.data import load_corpus, load_qrels

    return load_qrels(DATA_DIR, "train"), sorted(load_corpus(DATA_DIR))


@needs_data
def test_oracle_run_scores_one(train_qrels):
    qrels, _ = train_qrels
    run = {q: {d: 100.0 - i for i, d in enumerate(sorted(rels))} for q, rels in qrels.items()}
    out = evaluate(run, qrels)
    assert all(v["ndcg@10"] == pytest.approx(1.0) and v["recall@10"] == 1.0 for v in out.values())
    assert_matches_reference(run, qrels)


@needs_data
def test_run_without_relevant_docs_scores_zero(train_qrels):
    qrels, corpus_ids = train_qrels
    run = {q: {d: float(-i) for i, d in enumerate([d for d in corpus_ids if d not in rels][:100])} for q, rels in qrels.items()}
    out = evaluate(run, qrels)
    assert all(v["ndcg@10"] == 0.0 and v["recall@10"] == 0.0 for v in out.values())
    assert_matches_reference(run, qrels)


@needs_data
def test_random_run_matches_reference_and_expectation(train_qrels):
    qrels, corpus_ids = train_qrels
    rng = random.Random(0)
    run = {q: {d: rng.random() for d in rng.sample(corpus_ids, 100)} for q in qrels}
    assert_matches_reference(run, qrels)
    # Expected Recall@10 for a uniformly random top-10 of N docs is 10/N for every query.
    mean_recall = sum(v["recall@10"] for v in evaluate(run, qrels).values()) / len(qrels)
    assert mean_recall == pytest.approx(10 / len(corpus_ids), abs=0.01)
