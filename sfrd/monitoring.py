"""Label-free monitoring statistics and window sampling.

Nothing in this module accepts relevance labels, quality metrics or evidence categories:
detectors see only per-query retrieval scores.
"""

import numpy as np

Z_CRIT_TWO_SIDED_5PCT = 1.959963984540054


def per_query_features(top_scores):
    """Return {"s1": top-1 score, "rmargin": (s1 - s10) / s1} from (n_queries, >=10) score arrays.

    rmargin is invariant to positive rescaling of the query vector (c*s1 - c*s10) / (c*s1).
    It requires s1 > 0; non-positive top-1 scores raise rather than produce unstable ratios.
    """
    s = np.asarray(top_scores, dtype=np.float64)
    s1, s10 = s[:, 0], s[:, 9]
    if not np.all(s1 > 0):
        raise ValueError(f"rmargin undefined: {int((s1 <= 0).sum())} queries with top-1 score <= 0")
    return {"s1": s1, "rmargin": (s1 - s10) / s1}


def reference_stats(values):
    """Healthy reference: per-query mean and SD (ddof=1)."""
    v = np.asarray(values, dtype=np.float64)
    return float(v.mean()), float(v.std(ddof=1))


def window_z(window_means, ref_mean, ref_sd, w):
    """Two-sided anomaly score: z of the window mean under an iid normal approximation."""
    return (np.asarray(window_means) - ref_mean) / (ref_sd / np.sqrt(w))


def sample_windows(pool_size, w, n_windows, rng):
    """(n_windows, w) indices into the pool: distinct within a window, overlapping across windows.

    Column order is itself a random permutation, so the first k columns are a uniform random
    k-subset of the window. Exposure is therefore nested: faulty(k) is a subset of faulty(k') for k < k'.
    """
    if w > pool_size:
        raise ValueError("window larger than pool")
    return np.stack([rng.choice(pool_size, size=w, replace=False) for _ in range(n_windows)])


def exposed_window_means(windows, healthy, faulty, k):
    """Mean of a per-query feature when the first k queries of each window are served by the faulty condition."""
    h = healthy[windows]
    f = faulty[windows]
    mask = np.zeros(windows.shape[1], dtype=bool)
    mask[:k] = True
    return np.where(mask, f, h).mean(axis=1)


def window_z_adjusted(window_means, ref_mean, ref_sd, w, n_ref):
    """Uncertainty-adjusted z: SE = sd * sqrt(1/w + 1/n_ref).

    Accounts for estimation error in the reference mean (n_ref healthy reference queries).
    Assumes iid healthy queries, window and reference disjoint, and a stationary healthy mean.
    """
    if n_ref < 2 or not ref_sd > 0 or w < 1:
        raise ValueError("need n_ref >= 2, ref_sd > 0, w >= 1")
    return (np.asarray(window_means) - ref_mean) / (ref_sd * np.sqrt(1.0 / w + 1.0 / n_ref))
