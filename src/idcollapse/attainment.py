"""Attainment of the additive ceiling: one implementation for both surveys.

WHY THIS MODULE EXISTS

The paper compares how much of the attainable additive ceiling real human
subgroups reach on Pew India against the same quantity on Pew's American
Trends Panel. For that comparison to mean anything the two sides must be
computed by the SAME code path: the same contest, the same nested ceiling,
the same Kish draws, the same cluster bootstrap. This module is that path.
`scripts/run_rennard_comparison.py` feeds it Pew India pair cells and
`scripts/run_us_attainment.py` feeds it ATP pair cells; neither script owns a
contest of its own.

THE ESTIMAND

For a set of pair cells that clear a gate,

    real share   share of cells where the additive predictor s_A + s_B beats
                 the better single by cosine to the realised pair steering
    ceiling      the mean over the same cells of the per-cell NESTED additive
                 ceiling: how often a perfectly additive population, observed
                 through multinomial noise at each region's Kish effective n
                 with the pair cell nested inside its singles, wins that same
                 contest
    attainment   real share / ceiling

The ceiling is `groundtruth.additive_ceiling_nested`; the contest is
`groundtruth.score_pair`. Neither is reimplemented here.

ROW FORMAT

Each row is a mapping with the keys the ceiling needs and nothing about where
the cell came from:

    p_pop, p_a, p_b     weighted distributions over the item's option space
    region_w, region_n  total weight and Kish effective n of the four nested
                        regions (pair, A-only, B-only, neither)
    wins                bool, the observed contest outcome for the cell

plus a `cluster` label used by the bootstrap (a question stem on Pew India, a
wave or a wave-question on ATP). Build the rows in the caller; score them here.

RANDOM-NUMBER ORDER IS PART OF THE CONTRACT

`attainment_at_gate` consumes the generator in a fixed order: one ceiling per
row in row order, then the bootstrap draws. `rennard_comparison.json` was
produced by exactly this sequence before the code moved here, and the Indian
figure it holds is not to be recomputed, so the order must not change.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np

from .groundtruth import additive_ceiling_nested, score_pair


def contest_wins(p_pop: np.ndarray, p_a: np.ndarray, p_b: np.ndarray,
                 p_pair: np.ndarray, collinearity_gate: float = 0.95) -> bool:
    """The observed contest for one cell, in steering space.

    Thin wrapper so callers build steering vectors the same way on every
    survey: s_g = p_g - p_pop, additive predictor s_A + s_B, strict win.
    """
    wins, *_ = score_pair(p_pair - p_pop, p_a - p_pop, p_b - p_pop,
                          collinearity_gate)
    return bool(wins)


def cluster_bootstrap_attainment(wins: np.ndarray, ceilings: np.ndarray,
                                 clusters: np.ndarray,
                                 rng: np.random.Generator,
                                 n_boot: int) -> tuple[float, float]:
    """95% percentile interval for mean(wins) / mean(ceilings), resampling
    whole clusters with replacement.

    Resamples cluster LABELS, so a cluster that appears twice contributes all
    its cells twice. Draws whose resampled ceiling is zero are dropped rather
    than recorded as infinite.
    """
    wins = np.asarray(wins, dtype=float)
    ceilings = np.asarray(ceilings, dtype=float)
    clusters = np.asarray(clusters)
    if wins.shape != ceilings.shape or wins.shape != clusters.shape:
        raise ValueError("wins, ceilings and clusters must be index-aligned")

    def att_stat(idx):
        c = ceilings[idx].mean()
        return float(wins[idx].mean() / c) if c else np.nan

    uniq = np.unique(clusters)
    index = {s: np.flatnonzero(clusters == s) for s in uniq}
    boots = []
    for _ in range(n_boot):
        drawn = rng.choice(uniq, size=len(uniq), replace=True)
        v = att_stat(np.concatenate([index[s] for s in drawn]))
        if np.isfinite(v):
            boots.append(v)
    if not boots:
        return float("nan"), float("nan")
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return float(lo), float(hi)


def nested_ceilings(rows: Sequence[Mapping], rng: np.random.Generator,
                    n_sim: int, collinearity_gate: float) -> np.ndarray:
    """One nested Kish-n ceiling per row, in row order."""
    out = np.empty(len(rows), dtype=float)
    for i, r in enumerate(rows):
        c, _off = additive_ceiling_nested(
            r["p_pop"], r["p_a"], r["p_b"], r["region_w"], r["region_n"],
            rng, n_sim=n_sim, collinearity_gate=collinearity_gate)
        out[i] = c
    return out


def attainment_at_gate(rows: Sequence[Mapping], rng: np.random.Generator, *,
                       n_sim: int, n_boot: int, collinearity_gate: float,
                       cluster_key: str = "cluster") -> dict:
    """Real share, nested ceiling, attainment and a cluster-bootstrap interval
    for the cells in `rows`, which the caller has already gated.

    Returns a dict with `n_cells`, `real_share`, `ceiling_kish_nested`,
    `attainment`, `ci` (95% percentile, clustered on `rows[i][cluster_key]`),
    `n_clusters`, and `ceilings` (the per-row array, so a caller can bootstrap
    a second clustering without re-running the simulation).
    """
    if not rows:
        raise ValueError("no rows: apply the gate before calling, and check "
                         "that the gate left something")
    ceilings = nested_ceilings(rows, rng, n_sim, collinearity_gate)
    wins = np.array([float(r["wins"]) for r in rows])
    clusters = np.array([r[cluster_key] for r in rows])
    real = float(wins.mean())
    ceil = float(ceilings.mean())
    att = real / ceil if ceil else float("nan")
    lo, hi = cluster_bootstrap_attainment(wins, ceilings, clusters, rng, n_boot)
    return {"n_cells": len(rows), "real_share": real,
            "ceiling_kish_nested": ceil, "attainment": att,
            "ci": [lo, hi], "n_clusters": int(len(np.unique(clusters))),
            "ceilings": ceilings}
