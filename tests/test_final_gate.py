import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("fge", ROOT / "scripts" / "run_final_gate_evaluation.py")
fge = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fge)
from run_phase2_label_only import subset  # noqa: E402

CFG = json.loads((ROOT / "configs" / "final_gate_evaluation.json").read_text())
VCFG = CFG["verdict"]
STATES = fge.update_states(CFG)


def test_guard(tmp_path):
    fge.guard_split("dev", False, env={})
    marker = tmp_path / "m"
    for flag, env in [(False, {}), (True, {}), (False, {"SFRD_GATE_TEST_APPROVED": "YES"}),
                      (True, {"SFRD_GATE_TEST_APPROVED": "yes"})]:
        with pytest.raises(fge.GateTestNotApproved):
            fge.guard_split("test", flag, env=env, marker=marker)
    fge.guard_split("test", True, env={"SFRD_GATE_TEST_APPROVED": "YES"}, marker=marker)
    marker.write_text("x")
    with pytest.raises(fge.GateTestNotApproved):
        fge.guard_split("test", True, env={"SFRD_GATE_TEST_APPROVED": "YES"}, marker=marker)


def test_state_inventory():
    assert len(STATES) == 109
    groups = [g for _, g, _, _ in STATES]
    assert groups.count("SHARD") == 30 and groups.count("IDM") == 40 and groups.count("R128") == 31
    assert len({r for *_, r in STATES}) == 3 + 1 + 1 + 10 + 10 + 10


def test_shard_keep_nested_deterministic_and_sized():
    k1, k2, k5 = (fge.shard_keep(1000, 20, m, 5000, 3) for m in (1, 2, 5))
    assert (~k1).sum() == 50 and (~k5).sum() == 250
    assert ((~k1) <= (~k2)).all() and ((~k2) <= (~k5)).all()
    assert np.array_equal(k2, fge.shard_keep(1000, 20, 2, 5000, 3))
    assert not np.array_equal(k2, fge.shard_keep(1000, 20, 2, 5000, 4))


def test_fresh_seed_mapping_for_r128_and_idm():
    rng = np.random.default_rng(0)
    healthy, short = rng.normal(size=(300, 3)), rng.normal(size=(300, 3))
    idx = fge.r128_index(healthy, short, 0.1, CFG["states"]["R128"]["seed_base"] - 1000 + 4)
    changed = set(np.flatnonzero((idx != healthy).any(axis=1)))
    assert changed == set(subset(300, 0.1, 3000, 4))
    idx = fge.idm_index(healthy, 0.1, CFG["states"]["IDM"]["seed_base"] - 2000 + 4)
    changed = set(np.flatnonzero((idx != healthy).any(axis=1)))
    assert changed <= set(subset(300, 0.1, 4000, 4))


def make(blocked_fn, truth_fn, amb_fn=lambda n: False):
    harmful = {n: truth_fn(n) for n, *_ in STATES}
    ambiguous = {n: amb_fn(n) for n, *_ in STATES}
    blocked = {n: blocked_fn(n, harmful[n]) for n, *_ in STATES}
    return (fge.group_rates(blocked, harmful, ambiguous, STATES, True),
            fge.group_rates(blocked, harmful, ambiguous, STATES, False))


def harm_truth(n):
    return n in ("M1_p1.0", "R128_f1.0") or n.startswith(("IDM_f0.1_", "IDM_f0.25_", "SHARD_m5_", "SHARD_m2_"))


def test_undefined_denominators_are_none_not_zero():
    a, _ = make(lambda n, h: h, lambda n: False)
    assert a["macro_miss"] is None and a["ber"] is None
    assert a["groups"]["M1"]["miss_rate"] is None and a["groups"]["M1"]["false_block_rate"] == 0


def test_verdict_paths():
    perfect = make(lambda n, h: h, harm_truth)
    a3 = make(lambda n, h: n != "NOOP", harm_truth)
    s1 = make(lambda n, h: False, harm_truth)
    base = lambda i: {"A3": a3[i], "S1": s1[i], "S2": s1[i]}
    v, _ = fge.verdict(True, perfect[0], perfect[1], base(0), base(1), 10, VCFG)
    assert v == "GO"
    assert fge.verdict(True, perfect[0], perfect[1], base(0), base(1), 5, VCFG)[0] == "INCONCLUSIVE"  # fragile
    assert fge.verdict(False, perfect[0], perfect[1], base(0), base(1), 10, VCFG)[0] == "STOP_INVESTIGATE"
    worst = make(lambda n, h: not h, harm_truth)
    assert fge.verdict(True, worst[0], worst[1], base(0), base(1), 10, VCFG)[0] == "NO-GO"
    # GO only when ambiguous states are excluded -> INCONCLUSIVE
    amb = lambda n: n.startswith(("IDM_f0.1_", "SHARD_m2_"))  # point-truth shard miss becomes 0.5
    wrong_on_amb = make(lambda n, h: h if not amb(n) else not h, harm_truth, amb)
    v, d = fge.verdict(True, wrong_on_amb[0], wrong_on_amb[1], base(0), base(1), 10, VCFG)
    assert all(d["go_checks_excluding_ambiguous"].values()) and v == "INCONCLUSIVE"


def test_shard_needs_three_realisations_per_class():
    only_two = lambda n: harm_truth(n) and not (n.startswith("SHARD") and not n.endswith(("_s0", "_s1")))
    m = make(lambda n, h: h, only_two)
    assert m[0]["groups"]["SHARD"]["harmful_realisations"] == 2
    checks = fge.go_conditions(m[0], {}, VCFG, 3)
    assert not checks["shard_evaluable"]
