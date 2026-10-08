import inspect

import numpy as np
import pytest

from sfrd import monitoring
from sfrd.monitoring import (exposed_window_means, per_query_features, reference_stats, sample_windows,
                             window_z)


def scores(rng, n=50):
    return np.sort(rng.uniform(80, 120, size=(n, 100)), axis=1)[:, ::-1]


def test_rmargin_scale_invariant_s1_not():
    rng = np.random.default_rng(0)
    s = scores(rng)
    a, b = per_query_features(s), per_query_features(s * 0.0917)
    np.testing.assert_allclose(a["rmargin"], b["rmargin"], rtol=1e-12)
    assert not np.allclose(a["s1"], b["s1"])


def test_rmargin_float32_rescale_stable():
    rng = np.random.default_rng(1)
    s = scores(rng).astype(np.float32)
    a = per_query_features(s)["rmargin"]
    b = per_query_features((s / np.float32(10.9)).astype(np.float32))["rmargin"]
    assert np.max(np.abs(a - b)) < 1e-5


def test_rmargin_rejects_nonpositive_top1():
    s = np.tile(np.linspace(1, -1, 100), (2, 1))
    s[0] = np.linspace(-0.1, -2, 100)
    with pytest.raises(ValueError):
        per_query_features(s)


def test_window_z_matches_formula():
    m, sd = reference_stats([1.0, 2.0, 3.0, 4.0])
    assert m == 2.5 and sd == pytest.approx(np.std([1, 2, 3, 4], ddof=1))
    assert window_z([2.5 + sd / 2], m, sd, 4)[0] == pytest.approx(1.0)


def test_windows_distinct_within_and_seeded():
    w1 = sample_windows(30, 10, 200, np.random.default_rng(5))
    w2 = sample_windows(30, 10, 200, np.random.default_rng(5))
    assert np.array_equal(w1, w2)
    assert all(len(set(row)) == 10 for row in w1)


def test_exposure_is_nested_and_exact():
    rng = np.random.default_rng(2)
    windows = sample_windows(40, 20, 50, rng)
    healthy, faulty = np.zeros(40), np.ones(40)
    for k in (0, 1, 5, 20):
        np.testing.assert_allclose(exposed_window_means(windows, healthy, faulty, k), k / 20)


def test_detector_api_has_no_label_inputs():
    banned = {"qrels", "ndcg", "recall", "evidence", "label", "relevance", "subset"}
    for name, fn in inspect.getmembers(monitoring, inspect.isfunction):
        params = set(inspect.signature(fn).parameters)
        assert not params & banned, (name, params & banned)


def test_adjusted_z_is_rescaled_original_and_converges():
    from sfrd.monitoring import window_z_adjusted

    z = window_z([3.0], 2.0, 1.5, 40)[0]
    za = window_z_adjusted([3.0], 2.0, 1.5, 40, 160)[0]
    assert za == pytest.approx(z * np.sqrt((1 / 40) / (1 / 40 + 1 / 160)))
    assert abs(za) < abs(z)
    assert window_z_adjusted([3.0], 2.0, 1.5, 40, 10**12)[0] == pytest.approx(z)


def test_adjusted_z_guards():
    from sfrd.monitoring import window_z_adjusted

    for args in [(1.0, 0.0, 40, 100), (1.0, 1.0, 40, 1), (1.0, 1.0, 0, 100)]:
        with pytest.raises(ValueError):
            window_z_adjusted([0.0], args[0], args[1], args[2], args[3])
