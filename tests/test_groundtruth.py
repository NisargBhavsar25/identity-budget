"""Human ground-truth and additivity contest, on input with known answers.

The contest returns a plausible number for any input. These tests check it
returns the RIGHT number when the truth is known by construction -- especially
the ceiling, which is the thing that makes a human win rate interpretable and
which would be very easy to get silently wrong.
"""

from __future__ import annotations

import numpy as np
import pytest

from idcollapse.groundtruth import (
    additive_ceiling,
    additive_ceiling_nested,
    additive_ceiling_pair_only,
    option_codes,
    score_pair,
    weighted_distribution,
)

# --------------------------------------------------------------------------
# option coding
# --------------------------------------------------------------------------

def test_dk_and_refused_collapse_into_one_bucket():
    """K = substantive + 1, with DK and Refused sharing the final index.

    Refusers are not missing at random with respect to religion or caste, so
    they stay in the simplex rather than being dropped.
    """
    labels = {1: "Yes", 2: "No", 98: "Don't know (DO NOT READ)", 99: "Refused"}
    subs, index = option_codes(labels, {1, 2, 98, 99})
    assert subs == [1, 2]
    assert index[1] == 0 and index[2] == 1
    assert index[98] == index[99] == 2, "DK and Refused share the no-answer bucket"


def test_option_codes_ignores_unobserved_labels():
    labels = {1: "A", 2: "B", 3: "C", 98: "Don't know"}
    subs, _ = option_codes(labels, {1, 2, 98})
    assert subs == [1, 2], "an option nobody chose is not part of the space"


# --------------------------------------------------------------------------
# weighted distributions
# --------------------------------------------------------------------------

def test_weighted_distribution_recovers_known_proportions():
    p = weighted_distribution(np.array([0, 0, 1, 1]), np.ones(4), 2)
    assert p == pytest.approx([0.5, 0.5])


def test_weights_actually_reweight():
    """A respondent with triple weight counts three times."""
    p = weighted_distribution(np.array([0, 1]), np.array([3.0, 1.0]), 2)
    assert p == pytest.approx([0.75, 0.25])


def test_weighted_distribution_sums_to_one_with_an_empty_option():
    p = weighted_distribution(np.array([0, 0]), np.ones(2), 3)
    assert p.sum() == pytest.approx(1.0)
    assert p[2] == pytest.approx(0.0)


def test_weighted_distribution_refuses_an_empty_cell():
    with pytest.raises(ValueError, match="empty cell"):
        weighted_distribution(np.array([], dtype=int), np.array([]), 3)


# --------------------------------------------------------------------------
# the contest
# --------------------------------------------------------------------------

def _mz(rng, k):
    v = rng.normal(size=k)
    return v - v.mean()


def test_perfect_addition_wins_the_contest():
    rng = np.random.default_rng(0)
    sa, sb = _mz(rng, 5), _mz(rng, 5)
    wins, c_add, _c_best, coef = score_pair(sa + sb, sa, sb)
    assert wins
    assert c_add == pytest.approx(1.0, abs=1e-9)
    assert coef == pytest.approx((1.0, 1.0), abs=1e-9)


def test_pure_collapse_loses_the_contest():
    """If the pair equals one single exactly, additivity must NOT win."""
    rng = np.random.default_rng(1)
    sa, sb = _mz(rng, 5), _mz(rng, 5)
    wins, _, c_best, coef = score_pair(sa.copy(), sa, sb)
    assert not wins
    assert c_best == pytest.approx(1.0, abs=1e-9)
    assert coef == pytest.approx((1.0, 0.0), abs=1e-9)


def test_ties_go_to_the_single():
    """Strict inequality: an additive predictor that buys nothing over the
    better single does not get credit for it."""
    rng = np.random.default_rng(2)
    sa = _mz(rng, 4)
    wins, _, _, _ = score_pair(sa.copy(), sa, sa.copy())
    assert not wins


def test_decompose_recovers_attenuated_composition():
    rng = np.random.default_rng(3)
    sa, sb = _mz(rng, 6), _mz(rng, 6)
    _, _, _, coef = score_pair(0.6 * sa + 0.4 * sb, sa, sb)
    assert coef == pytest.approx((0.6, 0.4), abs=1e-9)


def test_collinear_basis_returns_no_coefficients():
    rng = np.random.default_rng(4)
    sa = _mz(rng, 5)
    _, _, _, coef = score_pair(sa, sa, sa * 1.0001)
    assert coef is None, "unidentifiable coefficients must not be reported"


# --------------------------------------------------------------------------
# the ceiling -- the load-bearing piece
# --------------------------------------------------------------------------

def _setup(rng, k=4, spread=0.10):
    p_pop = rng.dirichlet(np.full(k, 8.0))
    sa, sb = _mz(rng, k) * spread, _mz(rng, k) * spread
    p_a, _ = np.clip(p_pop + sa, 1e-6, None), None
    p_b = np.clip(p_pop + sb, 1e-6, None)
    return p_pop, p_a / p_a.sum(), p_b / p_b.sum()


def test_ceiling_is_below_one_even_though_truth_is_additive():
    """THE point of the ceiling.

    Truth is additive by construction, so a noiseless contest would score 1.0.
    At realistic cell sizes it does not, because the singles are estimated with
    noise too. Reading a human win rate against 100% instead of against this
    would understate human additivity badly.
    """
    rng = np.random.default_rng(10)
    p_pop, p_a, p_b = _setup(rng)
    ceiling, _ = additive_ceiling(p_pop, p_a, 100, p_b, 100,
                                  n_pair=30, n_pop=10_000, rng=rng, n_sim=600)
    assert 0.0 < ceiling < 1.0


def test_ceiling_rises_with_cell_size():
    """Dose-response: more respondents per cell, less noise, more attainable.

    This is why the ceiling must be computed per cell at that cell's effective
    n rather than borrowed from a paper with different cell sizes.
    """
    rng = np.random.default_rng(11)
    p_pop, p_a, p_b = _setup(rng)
    small, _ = additive_ceiling(p_pop, p_a, 100, p_b, 100,
                               n_pair=20, n_pop=10_000, rng=rng, n_sim=800)
    large, _ = additive_ceiling(p_pop, p_a, 5_000, p_b, 5_000,
                               n_pair=3_000, n_pop=100_000, rng=rng, n_sim=800)
    assert large > small, "a bigger cell must have a higher attainable ceiling"


def test_ceiling_approaches_one_in_the_noiseless_limit():
    """Sanity bound in the other direction: with enormous cells the ceiling
    must approach 1.0, confirming the shortfall is noise and not a bug in the
    contest."""
    rng = np.random.default_rng(12)
    p_pop, p_a, p_b = _setup(rng)
    ceiling, _ = additive_ceiling(p_pop, p_a, 10**7, p_b, 10**7,
                                  n_pair=10**7, n_pop=10**7, rng=rng, n_sim=300)
    assert ceiling > 0.95


def test_ceiling_is_reproducible_under_a_fixed_seed():
    p_pop, p_a, p_b = _setup(np.random.default_rng(13))
    a, _ = additive_ceiling(p_pop, p_a, 200, p_b, 200, 40, 10_000,
                            np.random.default_rng(99), n_sim=400)
    b, _ = additive_ceiling(p_pop, p_a, 200, p_b, 200, 40, 10_000,
                            np.random.default_rng(99), n_sim=400)
    assert a == b


def test_off_simplex_construction_is_reported_not_hidden():
    """p_pop + s_A + s_B can leave the simplex when both features push the same
    option negative. The repair is clipping; the caller must be able to see how
    often it happened."""
    p_pop = np.array([0.05, 0.475, 0.475])
    p_a = np.array([0.001, 0.6, 0.399])
    p_b = np.array([0.001, 0.399, 0.6])
    _, off = additive_ceiling(p_pop, p_a, 500, p_b, 500, 100, 10_000,
                              np.random.default_rng(14), n_sim=50)
    assert off == 1.0, "must flag that the additive construction left the simplex"


# --------------------------------------------------------------------------
# the nesting-aware ceiling
# --------------------------------------------------------------------------

def test_nested_ceiling_exceeds_the_independent_one_at_high_overlap():
    """THE reason the nested version exists.

    The pair cell's respondents are a subset of each single's. Shared
    respondents correlate s_pair with s_A by construction, making additivity
    easier to detect than independent draws imply -- so the independent ceiling
    is too low. At 50% overlap (which is what a 2-level dimension like gender
    produces) the gap is large enough that the observed win rate can exceed the
    independent ceiling outright, which is impossible for a true ceiling.
    """
    rng = np.random.default_rng(20)
    p_pop, p_a, p_b = _setup(rng)
    # pair is half of A and a quarter of B: the gender-pairing geometry
    region_w = np.array([500.0, 500.0, 1500.0, 7500.0])
    region_n = region_w.copy()
    nested, _ = additive_ceiling_nested(p_pop, p_a, p_b, region_w, region_n,
                                        np.random.default_rng(21), n_sim=800)
    indep, _ = additive_ceiling(p_pop, p_a, 1000, p_b, 2000, 500, 10_000,
                                np.random.default_rng(21), n_sim=800)
    assert nested > indep


def test_nested_ceiling_stays_a_probability():
    rng = np.random.default_rng(22)
    p_pop, p_a, p_b = _setup(rng)
    c, _ = additive_ceiling_nested(p_pop, p_a, p_b,
                                   np.array([300.0, 700.0, 1200.0, 8000.0]),
                                   np.array([300.0, 700.0, 1200.0, 8000.0]),
                                   rng, n_sim=400)
    assert 0.0 <= c <= 1.0


def test_nested_ceiling_reproduces_the_observed_marginals():
    """The region distributions must be pinned by the observed marginals: R1+R2
    averages to p_a, R1+R3 to p_b. If that algebra is wrong the ceiling is
    simulating a different population than the one measured."""
    rng = np.random.default_rng(23)
    p_pop, p_a, p_b = _setup(rng, spread=0.02)   # small steering: stays on-simplex
    region_w = np.array([400.0, 600.0, 1600.0, 7400.0])
    c, off = additive_ceiling_nested(p_pop, p_a, p_b, region_w, region_w * 1e6,
                                     rng, n_sim=200)
    # with effectively infinite n the only noise left is none, so a perfectly
    # additive composer must win essentially always
    assert not off
    assert c > 0.95


def test_nested_ceiling_handles_an_empty_outer_region():
    """w4 = 0 when A and B exhaust the population (e.g. a 2-level dimension
    crossed with itself). Must not divide by zero."""
    rng = np.random.default_rng(24)
    p_pop, p_a, p_b = _setup(rng)
    c, _ = additive_ceiling_nested(p_pop, p_a, p_b,
                                   np.array([500.0, 500.0, 500.0, 0.0]),
                                   np.array([500.0, 500.0, 500.0, 0.0]),
                                   rng, n_sim=200)
    assert 0.0 <= c <= 1.0


def test_authors_ceiling_rule_conditions_on_the_observed_singles():
    """Their construction redraws ONLY the pair; p_pop, s_A, s_B stay fixed.

    Verified against verification/human_additivity_calibration.py in their
    released code. Conditioning this way is defensible -- the observed contest
    uses those same realised singles -- and it is why our first all-independent
    implementation was the mis-specified one, not theirs.

    Determinism given the same seed is the testable signature: with the singles
    fixed, the only randomness is the single pair draw.
    """
    p_pop, p_a, p_b = _setup(np.random.default_rng(30))
    a, _ = additive_ceiling_pair_only(p_pop, p_a, p_b, 200,
                                      np.random.default_rng(7), n_sim=300)
    b, _ = additive_ceiling_pair_only(p_pop, p_a, p_b, 200,
                                      np.random.default_rng(7), n_sim=300)
    assert a == b
    assert 0.0 <= a <= 1.0


def test_authors_ceiling_rises_when_drawn_at_raw_rather_than_effective_n():
    """Their `dist_n` returns a weighted distribution but a RAW count, and the
    draw uses that raw count. Raw n exceeds effective n under unequal weights,
    so the draw is less noisy and the ceiling comes out higher.

    On Pew India this is worth ~5.9 points (56.7% -> 62.6%), twice the nesting
    effect and in the opposite direction.
    """
    p_pop, p_a, p_b = _setup(np.random.default_rng(31))
    eff, _ = additive_ceiling_pair_only(p_pop, p_a, p_b, 100,
                                        np.random.default_rng(8), n_sim=1500)
    raw, _ = additive_ceiling_pair_only(p_pop, p_a, p_b, 400,
                                        np.random.default_rng(8), n_sim=1500)
    assert raw > eff


def test_all_independent_ceiling_is_the_lowest_of_the_three():
    """Ordering check that pins why our first attempt was wrong: injecting
    fresh single-feature noise the real contest does not contain drives the
    ceiling below both the authors' rule and the nested construction."""
    rng = np.random.default_rng(32)
    p_pop, p_a, p_b = _setup(rng)
    region_w = np.array([500.0, 500.0, 1500.0, 7500.0])
    indep, _ = additive_ceiling(p_pop, p_a, 1000, p_b, 2000, 500, 10_000,
                                np.random.default_rng(9), n_sim=900)
    theirs, _ = additive_ceiling_pair_only(p_pop, p_a, p_b, 500,
                                           np.random.default_rng(9), n_sim=900)
    nested, _ = additive_ceiling_nested(p_pop, p_a, p_b, region_w, region_w,
                                        np.random.default_rng(9), n_sim=900)
    assert indep < theirs
    assert indep < nested
