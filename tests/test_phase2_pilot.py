import importlib.util
import sys
from pathlib import Path

import numpy as np

from sfrd.retrieval import exact_search

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("ppf", ROOT / "scripts" / "run_phase2_pilot_features.py")
ppf = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ppf)


def desc_positions(doc_ids):
    pos = np.empty(len(doc_ids), dtype=np.int64)
    pos[np.argsort(np.array(doc_ids, dtype=object))[::-1]] = np.arange(len(doc_ids))
    return pos


def test_fast_exact_search_matches_exact_search_including_ties():
    rng = np.random.default_rng(0)
    docs = np.round(rng.normal(size=(600, 4)), 1).astype(np.float32)  # rounding creates many ties
    docs[100:140] = docs[5]
    queries = np.round(rng.normal(size=(6, 4)), 1).astype(np.float32)
    doc_ids = [str(i * 7 % 1000) for i in range(600)]
    a, sa = exact_search(queries, docs, doc_ids, top_k=100)
    b, sb = ppf.fast_exact_search(queries, docs, desc_positions(doc_ids), top_k=100, margin=8)
    assert np.array_equal(a, b) and np.array_equal(sa, sb)


def test_rbo_change_zero_for_identical_and_one_for_disjoint():
    h = np.arange(20).reshape(2, 10)
    assert np.allclose(ppf.rbo_change(h, h), 0)
    assert np.allclose(ppf.rbo_change(h + 100, h), 1)
    swapped = h.copy()
    swapped[0, [8, 9]] = swapped[0, [9, 8]]
    top_swap = h.copy()
    top_swap[0, [0, 1]] = top_swap[0, [1, 0]]
    low, high = ppf.rbo_change(swapped, h)[0], ppf.rbo_change(top_swap, h)[0]
    assert 0 < low < high < 1  # changes near the top weigh more


spec2 = importlib.util.spec_from_file_location("ppe", ROOT / "scripts" / "run_phase2_pilot_eval.py")
ppe = importlib.util.module_from_spec(spec2)
spec2.loader.exec_module(ppe)


def test_a3_is_constant_per_state_for_full_exposure_and_varies_with_prevalence():
    change = np.r_[np.zeros(30), np.full(10, 0.5)]
    full = ppe.a3_per_window(change, 1.0, 50, full=True)
    assert np.allclose(full, change.mean())
    partial = ppe.a3_per_window(change, 0.25, 200)
    assert partial.std() > 0 and partial.max() <= change.mean() + 1e-12
    assert np.array_equal(partial, ppe.a3_per_window(change, 0.25, 200))  # seeded per window index


def test_window_signals_exposure_and_sampled_positions():
    feats = {f"x|{st}|{s}": np.full(80, v) for st, v in (("H", 1.0), ("F", 2.0)) for s in ("S1", "S2", "A4")}
    pool = ppe.Pool(feats, "x", "F", delta=np.full(80, -0.1))
    mon = ppe.Monitor({s: (1.0, 1.0, 10 ** 9) for s in ("S1", "S2", "A4")})
    windows = np.arange(80).reshape(2, 40)
    positions = np.tile(np.arange(10), (2, 1))  # sampled positions all exposed when k >= 10
    sig = mon.window_signals(pool, windows, 20, np.zeros(2), positions)
    assert np.allclose(sig["S1"], 0.5 / np.sqrt(1 / 40))  # half the window exposed
    assert np.allclose(sig["A4r025"], 1.0 / np.sqrt(1 / 10))
    assert np.allclose(sig["damage"], -0.05)
