"""The one-feature population (F2), on a synthetic joint whose answer is known.

Two dimensions, equal weights, balanced and independent. Dimension A has two
levels (+v, -v); dimension B three (+U, -U, 0) with |U| > |v|, so the
collapse population keeps B wherever B's level is not the zero one and A
there. Through the marginal vectors that gives s_AB = s_B exactly on every
identified pair cell (alpha 0, beta 1, budget 1). The additive population
reads 2, and so does the equal mixture: under independence a mixture of
one-feature people is additive in aggregate, at half the scale.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from run_dependence_bound import (additive_population, collapse_population,  # noqa: E402
                                  draw_population, fit_additive_effects,
                                  score_pair_cells)
from run_onefeature_population import mixture_population  # noqa: E402

MU = np.array([0.30, 0.30, 0.20, 0.20])
V = 0.05 * np.array([1.0, -1.0, 0.0, 0.0]) / np.sqrt(2)
U = 0.10 * np.array([1.0, 1.0, -1.0, -1.0]) / 2.0
E_A = {0: V, 1: -V}
E_B = {0: U, 1: -U, 2: np.zeros(4)}


def joint():
    P, la, lb = [], [], []
    for a in E_A:
        for b in E_B:
            P.append(MU + E_A[a] + E_B[b])
            la.append(a)
            lb.append(b)
    labels = [np.array(la), np.array(lb)]
    level_index = [{f"a{a}": a for a in E_A}, {f"b{b}": b for b in E_B}]
    pairs = [((0, f"a{a}"), (1, f"b{b}")) for a in E_A for b in E_B]
    return np.array(P), np.ones(len(P)), labels, level_index, pairs


def budgets(P, W, labels, level_index, pairs):
    coefs = score_pair_cells(pairs, draw_population(P, None, None), W, labels,
                             level_index, 0.95)
    return [c[0] + c[1] for c in coefs if c is not None], coefs


def test_fit_recovers_the_planted_effects():
    P, W, labels, _li, _p = joint()
    mu, effects, r2 = fit_additive_effects(P, W, labels)
    assert np.allclose(mu, MU) and np.isclose(r2, 1.0)
    for lvl, e in E_A.items():
        assert np.allclose(effects[0][lvl], e)
    for lvl, e in E_B.items():
        assert np.allclose(effects[1][lvl], e)


def test_one_feature_population_reads_one_noise_free():
    P, W, labels, li, pairs = joint()
    mu, effects, _ = fit_additive_effects(P, W, labels)
    p_col, clipped, kept = collapse_population(mu, effects, labels)
    assert clipped == 0
    assert list(kept) == [1, 1, 0, 1, 1, 0]
    vals, coefs = budgets(p_col, W, labels, li, pairs)
    # pairs on B's zero level have s_B = 0 and are not identified
    assert sum(c is None for c in coefs) == 2
    assert np.allclose(vals, 1.0) and np.isclose(np.median(vals), 1.0)


def test_additive_population_reads_two_noise_free():
    P, W, labels, li, pairs = joint()
    mu, effects, _ = fit_additive_effects(P, W, labels)
    p_add, clipped = additive_population(mu, effects, labels)
    assert clipped == 0
    vals, _ = budgets(p_add, W, labels, li, pairs)
    assert np.allclose(vals, 2.0)


def test_mixture_is_the_average_of_one_feature_cells_and_reads_two():
    P, W, labels, li, pairs = joint()
    mu, effects, _ = fit_additive_effects(P, W, labels)
    p_mix, clipped = mixture_population(mu, effects, labels)
    assert clipped == 0
    assert np.allclose(p_mix, MU + (P - MU) / 2)
    assert np.allclose(p_mix.sum(1), 1.0)
    vals, _ = budgets(p_mix, W, labels, li, pairs)
    assert np.allclose(vals, 2.0)


def test_draw_converges_to_the_noise_free_reading():
    P, W, labels, li, pairs = joint()
    mu, effects, _ = fit_additive_effects(P, W, labels)
    p_col, _, _ = collapse_population(mu, effects, labels)
    drawn = draw_population(p_col, np.full(len(W), 1e7), np.random.default_rng(1))
    coefs = score_pair_cells(pairs, drawn, W, labels, li, 0.95)
    vals = [c[0] + c[1] for c in coefs if c is not None]
    assert abs(np.median(vals) - 1.0) < 0.05
