import hashlib
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CFG = json.loads((ROOT / "configs" / "phase2_prep.json").read_text())
DATA = ROOT / CFG["data"]["data_dir"]
MANIFEST = ROOT / CFG["partitions"]["output"]
MANIFEST_SHA256 = "87bf51a250ba9226f260c36ef5d4732fbc2b32b65958794a2c56e476fa597920"

spec = importlib.util.spec_from_file_location("mfp", ROOT / "scripts" / "make_fiqa_partitions.py")
mfp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mfp)

needs_data = pytest.mark.skipif(not (DATA / "corpus.jsonl").exists(), reason="FiQA not downloaded")
MAIN = ("lr_train", "development", "calibration", "healthy_validation")


@pytest.fixture(scope="module")
def manifest():
    return json.loads(MANIFEST.read_text())


def test_manifest_hash_frozen():
    assert hashlib.sha256(MANIFEST.read_bytes()).hexdigest() == MANIFEST_SHA256


def test_partitions_disjoint_and_sized(manifest):
    p = manifest["partitions"]
    seen = set()
    for name in MAIN:
        assert not seen & set(p[name])
        seen |= set(p[name])
    for name, size in CFG["partitions"]["sizes"].items():
        assert len(p[name]) == size
    assert set(p["calibration_canaries"]) <= set(p["calibration"])
    assert not set(p["calibration_canaries"]) & set(p["calibration_window_pool"])
    assert set(p["calibration_canaries"]) | set(p["calibration_window_pool"]) == set(p["calibration"])
    assert not seen & set(manifest["excluded_linked_to_test"])


@needs_data
def test_split_membership_and_no_test(manifest):
    _, _, qrels = mfp.load(DATA)
    p = manifest["partitions"]
    for name in ("lr_train", "development", "calibration"):
        assert set(p[name]) <= set(qrels["train"])
    assert set(qrels["dev"]) - set(manifest["excluded_linked_to_test"]) <= set(p["healthy_validation"])
    used = set().union(*(set(p[n]) for n in MAIN))
    assert not used & set(qrels["test"])
    assert used | set(manifest["excluded_linked_to_test"]) == set(qrels["train"]) | set(qrels["dev"])


@needs_data
def test_no_near_duplicate_link_crosses_partitions(manifest):
    p = manifest["partitions"]
    where = {q: n for n in MAIN for q in p[n]}
    for q in manifest["excluded_linked_to_test"]:
        where[q] = "excluded"
    _, _, qrels = mfp.load(DATA)
    for q in qrels["test"]:
        where[q] = "test"
    for a, b, _ in manifest["links"]:
        pa, pb = where[a], where[b]
        assert pa == pb or {pa, pb} == {"excluded", "test"}, (a, b, pa, pb)


@needs_data
def test_rebuild_is_identical(manifest):
    out, _, _ = mfp.build(CFG, DATA)
    assert out["partitions"] == manifest["partitions"]
    assert out["links"] == manifest["links"]


def test_jaccard_candidate_search_is_exhaustive():
    docs = {"d1": "x", "d2": "y"}
    queries = {"a": "w1 w2 w3 w4 w5 w6 w7 w8 w9 w10", "b": "w1 w2 w3 w4 w5 w6 w7 w8 w9 z1",
               "c": "common common2 q", "d": "common common2 r"}
    qrels = {"train": {"a": {"d1"}, "c": {"d1"}}, "dev": {"b": {"d2"}}, "test": {"d": {"d2"}}}
    links = mfp.near_duplicate_links(queries, docs, qrels, 0.7)
    assert ("a", "b", "query_text") in links  # Jaccard 9/11 = 0.82
    assert not any({x, y} == {"c", "d"} for x, y, _ in links)  # Jaccard 0.5
