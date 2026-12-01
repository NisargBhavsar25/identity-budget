"""Resampling inference. No distributional assumptions anywhere.

Every pooled statistic here is a ratio of sums over (profile x question) cells,
and cells are NOT independent -- cells within an instrument share the question
set, fielding period and respondent sample.

The original clusters on WAVE. We have one instrument, so we cluster on
QUESTION, which is what they did for their two-wave frontier subset. State this
explicitly in the paper: our intervals cluster over question draws, not over
independent samples of people.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np

Z975, Z80 = 1.959963985, 0.8416212336


def cluster_bootstrap(cluster_ids: Sequence,
                      statistic: Callable[[np.ndarray], float],
                      values: np.ndarray,
                      n_boot: int = 10_000,
                      rng: np.random.Generator | None = None,
                      alpha: float = 0.05) -> tuple[float, float, float]:
    """Resample whole clusters with replacement; recompute the pooled statistic.

    Returns (point_estimate, lo, hi) as percentile interval.
    """
    rng = rng or np.random.default_rng(0)
    values = np.asarray(values)
    ids = np.asarray(cluster_ids)
    uniq = np.unique(ids)
    index = {c: np.flatnonzero(ids == c) for c in uniq}

    point = statistic(values)
    boots = np.empty(n_boot)
    for b in range(n_boot):
        drawn = rng.choice(uniq, size=len(uniq), replace=True)
        idx = np.concatenate([index[c] for c in drawn])
        boots[b] = statistic(values[idx])

    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(point), float(lo), float(hi)


def wild_cluster_bootstrap(cluster_ids: Sequence,
                           values: np.ndarray,
                           n_boot: int = 10_000,
                           rng: np.random.Generator | None = None,
                           alpha: float = 0.05) -> tuple[float, float]:
    """Rademacher signs on cluster-level deviations.

    Robustness check against anticonservatism when the cluster count is modest.
    The original brackets every headline inside its reported interval this way.
    Run it; report agreement in a footnote.
    """
    rng = rng or np.random.default_rng(0)
    values = np.asarray(values, float)
    ids = np.asarray(cluster_ids)
    uniq = np.unique(ids)
    grand = values.mean()

    dev = {c: values[ids == c].mean() - grand for c in uniq}
    boots = np.empty(n_boot)
    for b in range(n_boot):
        signs = rng.choice([-1.0, 1.0], size=len(uniq))
        boots[b] = grand + np.mean([s * dev[c] for s, c in zip(signs, uniq)])
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lo), float(hi)


def permutation_null(observed: float,
                     labels: np.ndarray,
                     predictions: np.ndarray,
                     strata: np.ndarray,
                     n_perm: int = 500,
                     rng: np.random.Generator | None = None) -> tuple[float, float]:
    """Null for retention-vs-relevance agreement.

    Chance is NOT 50% here, because dominance rates differ by dimension.
    Shuffle the human-dominant labels WITHIN strata, which preserves both
    marginal rates. The original finds models exceed genuine chance by only
    3-7 points (agreement 53.3-57.9% vs a null of 50.4-52.2%).

    Returns (null_mean, one_sided_p) at the resolution of the test.
    """
    rng = rng or np.random.default_rng(0)
    labels, predictions, strata = map(np.asarray, (labels, predictions, strata))
    null = np.empty(n_perm)
    for i in range(n_perm):
        shuffled = labels.copy()
        for s in np.unique(strata):
            m = strata == s
            shuffled[m] = rng.permutation(labels[m])
        null[i] = float((shuffled == predictions).mean())
    p = (np.sum(null >= observed) + 1) / (n_perm + 1)
    return float(null.mean()), float(p)


def minimum_detectable_effect(standard_error: float) -> float:
    """Two-sided shift detectable at 80% power, alpha=0.05: 2.80 * SE.

    MANDATORY for any null you report. A null without an MDE is not evidence of
    absence. The original reports MDEs of 5.9 (race) and 2.7 (religion) points
    against observed shifts of +0.6 and -0.6 -- that is what makes their
    base-vs-tuned null informative rather than empty.
    """
    return (Z975 + Z80) * standard_error


def split_sample(cluster_ids: Sequence) -> tuple[np.ndarray, np.ndarray]:
    """Disjoint halves of the question set, by index parity in sorted order.

    Every headline number gets recomputed on both halves. Note the caveat the
    original raises: halves are disjoint in questions but not in people, so this
    demonstrates stability across question sets, not respondent-level
    independence. Say so.
    """
    ids = np.asarray(cluster_ids)
    uniq = np.unique(ids)
    a, b = set(uniq[::2]), set(uniq[1::2])
    return (np.array([i in a for i in ids]), np.array([i in b for i in ids]))
