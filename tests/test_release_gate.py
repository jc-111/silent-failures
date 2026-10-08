import json
from pathlib import Path

import pytest

from sfrd import release_gate as rg
from sfrd.metrics import rank

ROOT = Path(__file__).resolve().parents[1]
SYN = ROOT / "examples/release_gate/synthetic"
FIQA = ROOT / "examples/release_gate/fiqa"


def run_of(lists):
    return {q: {d: float(len(docs) - i) for i, d in enumerate(docs)} for q, docs in lists.items()}


def test_synthetic_regression_blocks_and_rescale_passes():
    qrels = rg.read_qrels(SYN / "qrels.txt")
    cur = rg.read_run(SYN / "current.trec")
    r = rg.evaluate_gate(cur, rg.read_run(SYN / "candidate_regressed.trec"), qrels)
    assert r["decision"] == "BLOCK" and r["counts"] == {"harmed": 2, "unchanged": 2, "improved": 0, "topk_changed": 2}
    assert [p["query_id"] for p in r["most_harmed"]] == ["q1", "q3"]
    r2 = rg.evaluate_gate(cur, rg.read_run(SYN / "candidate_rescaled.trec"), qrels)
    assert r2["decision"] == "PASS" and r2["mean_delta"] == 0 and not r2["review_advisory"]


def test_cli_exit_codes(tmp_path):
    args = ["--current", str(SYN / "current.trec"), "--qrels", str(SYN / "qrels.txt")]
    assert rg.main(args + ["--candidate", str(SYN / "candidate_regressed.trec"), "--json", str(tmp_path / "r.json")]) == 1
    assert json.loads((tmp_path / "r.json").read_text())["decision"] == "BLOCK"
    assert rg.main(args + ["--candidate", str(SYN / "candidate_rescaled.trec")]) == 0
    bad = tmp_path / "bad.json"
    bad.write_text('{"delta": 0.03}')
    assert rg.main(args + ["--candidate", str(SYN / "candidate_rescaled.trec"), "--config", str(bad)]) == 2


def test_threshold_is_inclusive():
    ids = [f"q{i}" for i in range(50)]
    qrels = {q: {"rel": 1} for q in ids}
    cur = run_of({q: ["rel", "x"] for q in ids})
    cand = run_of({q: (["x", "y"] if q == "q0" else ["rel", "x"]) for q in ids})  # one query loses 1.0
    r = rg.evaluate_gate(cur, cand, qrels)
    assert r["mean_delta"] == -0.02 and r["decision"] == "BLOCK"


def test_fails_closed_on_missing_canary_and_empty_relevance():
    qrels = {"a": {"d": 1}, "b": {"d": 1}}
    run = run_of({"a": ["d"], "b": ["d"]})
    with pytest.raises(rg.GateInputError):
        rg.evaluate_gate(run, run_of({"a": ["d"]}), qrels)
    with pytest.raises(rg.GateInputError):
        rg.evaluate_gate(run, run, {"a": {"d": 1}, "b": {"d": 0}})


def test_advisory_when_interval_contains_threshold():
    ids = [f"q{i}" for i in range(10)]
    qrels = {q: {"rel": 1} for q in ids}
    cur = run_of({q: ["rel", "x"] for q in ids})
    cand = run_of({q: (["x", "rel"] if q in ("q0",) else ["rel", "x"]) for q in ids})
    r = rg.evaluate_gate(cur, cand, qrels)
    assert r["decision"] == "BLOCK" and r["review_advisory"]  # mean -0.037, wide interval
    assert r["descriptive_interval"]["part_of_rule"] is False


def test_qrels_formats_and_run_ties(tmp_path):
    trec = tmp_path / "q.txt"
    trec.write_text("1 0 a 1\n1 0 b 0\n")
    beir = tmp_path / "q.tsv"
    beir.write_text("query-id\tcorpus-id\tscore\n1\ta\t1\n1\tb\t0\n")
    assert rg.read_qrels(trec) == rg.read_qrels(beir) == {"1": {"a": 1, "b": 0}}
    run = tmp_path / "r.trec"
    run.write_text("1 Q0 a 1 5.0 t\n1 Q0 b 2 5.0 t\n")
    assert rank(rg.read_run(run)["1"]) == ["b", "a"]  # ties: doc id descending, as in trec_eval
    run.write_text("1 Q0 a 1 5.0 t\n1 Q0 a 2 4.0 t\n")
    with pytest.raises(rg.GateInputError):
        rg.read_run(run)


def test_config_locks_frozen_rule(tmp_path):
    cfg = tmp_path / "c.json"
    cfg.write_text('{"k": 5}')
    with pytest.raises(rg.GateInputError):
        rg.load_config(cfg)
    cfg.write_text('{"interval_confidence": 0.9}')
    assert rg.load_config(cfg)["delta"] == 0.02


@pytest.mark.skipif(not (FIQA / "expected.json").exists(), reason="FiQA examples not generated")
def test_fiqa_examples_reproduce_saved_held_out_decisions():
    expected = json.loads((FIQA / "expected.json").read_text())
    for name, e in expected.items():
        code = rg.main(["--current", str(FIQA / "current.trec"), "--candidate", str(FIQA / f"candidate_{name}.trec"),
                        "--qrels", str(FIQA / "qrels.tsv"), "--canaries", str(FIQA / "canaries.txt")])
        assert code == (1 if e["decision"] == "BLOCK" else 0), name
    assert expected["R128_f1.0"]["decision"] == "PASS"  # the documented miss
