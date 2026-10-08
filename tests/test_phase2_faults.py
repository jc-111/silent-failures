import importlib.util
from pathlib import Path

import numpy as np

from sfrd.retrieval import exact_search

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("rpl", ROOT / "scripts" / "run_phase2_label_only.py")
rpl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rpl)


def test_r128_subsets_nested_and_rows_replaced():
    rng = np.random.default_rng(0)
    healthy, short = rng.normal(size=(200, 4)), rng.normal(size=(200, 4))
    small, large = set(rpl.subset(200, 0.1, 1000, 3)), set(rpl.subset(200, 0.5, 1000, 3))
    assert small < large and len(small) == 20
    idx = rpl.r128_index(healthy, short, 0.1, 3)
    changed = {i for i in range(200) if not np.array_equal(idx[i], healthy[i])}
    assert changed == small


def test_idm_is_cyclic_shift_within_subset():
    healthy = np.arange(100, dtype=np.float32)[:, None] * np.ones((1, 3), dtype=np.float32)
    rows = rpl.subset(100, 0.1, 2000, 0)
    idx = rpl.idm_index(healthy, 0.1, 0)
    for i, r in enumerate(rows):
        assert idx[r, 0] == rows[(i + 1) % len(rows)]
    untouched = np.setdiff1d(np.arange(100), rows)
    assert np.array_equal(idx[untouched], healthy[untouched])
    assert sorted(idx[rows, 0].tolist()) == sorted(rows.tolist())  # same vectors, permuted


def test_ivf_probing_every_list_equals_exact_search():
    rng = np.random.default_rng(1)
    docs = rng.normal(size=(300, 8)).astype(np.float32)
    queries = rng.normal(size=(5, 8)).astype(np.float32)
    doc_ids = [str(i) for i in range(300)]
    ivf = rpl.IVF(docs, doc_ids, 8, 0)
    exact, _ = exact_search(queries, docs, doc_ids, top_k=100)
    assert np.array_equal(ivf.search(queries, 8), exact)


def test_window_damage_counts_only_exposed_positions():
    delta_q = np.array([-1.0, -1.0, 0.0, 0.0])
    windows = np.array([[0, 2], [2, 0], [3, 1]])
    wd, s = rpl.window_summary(delta_q, windows, 1, 0.02, 0.005)
    assert wd.tolist() == [-0.5, 0.0, 0.0]
    assert s["harmful"] == 1 and s["non_harmful"] == 2
    assert s["distinct_damaged_queries_exposed"] == 1
