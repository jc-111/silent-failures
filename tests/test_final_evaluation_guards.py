import importlib.util
import inspect
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_final_evaluation", ROOT / "scripts" / "run_final_evaluation.py")
rfe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rfe)


def test_dev_allowed():
    rfe.guard_split("dev", False, env={})


@pytest.mark.parametrize("flag,env", [(False, {}), (True, {}), (False, {"SFRD_FINAL_TEST_APPROVED": "YES"}),
                                      (True, {"SFRD_FINAL_TEST_APPROVED": "yes"})])
def test_test_split_refused_without_full_approval(flag, env):
    with pytest.raises(rfe.FinalTestNotApproved):
        rfe.guard_split("test", flag, env=env)


def test_test_split_refused_if_already_run(tmp_path, monkeypatch):
    marker = tmp_path / "FINAL_TEST_EXECUTED"
    marker.write_text("x")
    monkeypatch.setattr(rfe, "TEST_MARKER", marker)
    with pytest.raises(rfe.FinalTestNotApproved):
        rfe.guard_split("test", True, env={"SFRD_FINAL_TEST_APPROVED": "YES"})


def test_stage1_signature_has_no_label_inputs():
    params = set(inspect.signature(rfe.stage1).parameters)
    assert not params & {"qrels", "labels", "ndcg", "evidence", "subset2_ids"}


def test_stage1_source_never_loads_labels():
    src = inspect.getsource(rfe.stage1)
    for banned in ("load_qrels", "load_query_evidence", "evaluate(", "pytrec_eval", "eval_only"):
        assert banned not in src, banned


def test_auc_matches_definition():
    assert rfe.auc([2, 3], [0, 1]) == 1.0
    assert rfe.auc([0, 1], [2, 3]) == 0.0
    assert rfe.auc([1, 1], [1, 1]) == 0.5
    rng = np.random.default_rng(0)
    a, b = rng.normal(1, 1, 200), rng.normal(0, 1, 200)
    brute = np.mean([(x > y) + 0.5 * (x == y) for x in a for y in b])
    assert rfe.auc(a, b) == pytest.approx(brute)


def test_clopper_pearson_known_values():
    assert rfe.clopper_pearson(0, 7)[0] == 0.0
    assert rfe.clopper_pearson(0, 7)[1] == pytest.approx(0.4096, abs=1e-3)


def test_exposure_aurocs_primary_unchanged_and_signed_definition():
    rng = np.random.default_rng(3)
    zh, zc = rng.normal(0.6, 1, 500), rng.normal(-0.3, 1, 500)
    a_abs, a_signed = rfe.exposure_aurocs(zc, zh)
    assert a_abs == rfe.auc(np.abs(zc), np.abs(zh))
    assert a_signed == rfe.auc(-zc, -zh)
    # Offset healthy windows: a real downward shift lowers |z| (abs AUROC < .5) but signed AUROC > .5
    assert a_abs < 0.5 < a_signed


def test_signed_auroc_invariant_to_reference_offset_abs_is_not():
    rng = np.random.default_rng(4)
    zh, zc = rng.normal(0, 1, 400), rng.normal(-1, 1, 400)
    s0 = rfe.exposure_aurocs(zc, zh)
    s1 = rfe.exposure_aurocs(zc + 0.8, zh + 0.8)  # same shift, reference offset by 0.8 SE
    assert s0[1] == pytest.approx(s1[1])
    assert abs(s0[0] - s1[0]) > 0.05


def test_signed_auroc_is_complement_for_upward_shift():
    zh, zc = np.array([0.0, 1.0]), np.array([2.0, 3.0])
    assert rfe.exposure_aurocs(zc, zh)[1] == 0.0
