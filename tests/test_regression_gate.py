import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("rrg", ROOT / "scripts" / "run_regression_gate.py")
rrg = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rrg)


def test_routing_is_nested_deterministic_and_full_at_p1():
    ids = [str(i) for i in range(2000)]
    a, b = rrg.routed(ids, 0.25), rrg.routed(ids, 0.5)
    assert (a <= b).all() and rrg.routed(ids, 1.0).all()
    assert np.array_equal(a, rrg.routed(ids, 0.25))
    assert 0.2 < a.mean() < 0.3


def test_gate_rules():
    d = np.r_[np.full(10, -0.1), np.zeros(10)]  # mean -0.05
    rows = np.arange(20)
    g = rrg.gate_decisions(d, 0.02, rows)
    assert g["point"] and g["confident_safe"]
    assert not rrg.gate_decisions(np.zeros(20), 0.02, rows)["confident_safe"]  # sd 0: bound = mean = 0
    noisy = np.r_[np.full(10, -0.07), np.full(10, 0.02)]  # mean -0.025, wide bound
    g2 = rrg.gate_decisions(noisy, 0.02, rows)
    assert g2["point"] and not g2["confident_harm"] and g2["confident_safe"]


def test_state_list_has_79_states_in_16_cells():
    names = [n for n, _, _ in rrg.states()]
    assert len(names) == 79 and len({rrg.cell(n) for n in names}) == 16
