"""Item 8's estimator, and the readings built on it.

The one thing that matters here is UNBIASEDNESS UNDER SHRINKING CELLS. Item 8
exists to compare depth 1 against depth 2, and depth-2 cells are smaller, so an
estimator that carries any residual noise would manufacture growth out of
nothing. Every other model-side statistic in this project died of exactly that
class of problem. So the first tests drive the truth to a known value and check
the estimate converges to it at two very different cell sizes.

The second thing pinned here is the UNIT. Four defects in this project were
crossed quantities, so `corrected_sq` takes variances that are ALREADY divided
by their effective n or run count, and never does the division itself.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))

from idcollapse.noise import unbiased_sq_distinctiveness
from run_leave3_claims import stem_bootstrap
from run_steering_magnitude import (
    GRID,
    ORIGINAL_GROWTH,
    canon_key,
    clustered_draws,
    summarise,
    corrected_sq,
    depth_difference,
    depth_ratio,
    growth,
    paired_ratio,
    poststratification_weights,
    weighted_mean,
    per_option_var,
    plugin_var,
    quantisation_bound,
)


# --------------------------------------------------------------------------
# the estimator
# --------------------------------------------------------------------------

def test_corrected_sq_is_the_library_estimator_on_the_human_construction():
    """Fed plug-in variances, the kernel IS unbiased_sq_distinctiveness.

    Two implementations of one estimator is how a human side and a model side
    drift apart. This pins them together instead.
    """
    p_g = np.array([0.5, 0.3, 0.2])
    p_pop = np.array([0.4, 0.4, 0.2])
    n_g, n_pop = 137.0, 4021.0
    assert corrected_sq(p_g, p_pop, plugin_var(p_g, n_g),
                        plugin_var(p_pop, n_pop)) == pytest.approx(
        unbiased_sq_distinctiveness(p_g, n_g, p_pop, n_pop), rel=1e-12)


@pytest.mark.parametrize("n_group", [40, 4000])
def test_corrected_sq_is_unbiased_at_two_very_different_cell_sizes(n_group):
    """The property the whole depth comparison rests on.

    Raw squared distance is biased UP by (var_g + var_pop), and that bias grows
    as cells shrink -- which is precisely what depth does. If the correction
    only worked at large n, item 8 would report growth wherever cells got
    smaller. So the same truth is recovered at n = 40 and at n = 4,000.
    """
    rng = np.random.default_rng(11)
    p_g = np.array([0.55, 0.25, 0.20])
    p_pop = np.array([0.40, 0.35, 0.25])
    truth = float((p_g - p_pop) @ (p_g - p_pop))
    n_pop = 8000

    raw, corrected = [], []
    for _ in range(4000):
        a = rng.multinomial(n_group, p_g) / n_group
        b = rng.multinomial(n_pop, p_pop) / n_pop
        raw.append(float((a - b) @ (a - b)))
        corrected.append(corrected_sq(a, b, plugin_var(a, n_group),
                                      plugin_var(b, n_pop)))
    assert np.mean(corrected) == pytest.approx(truth, abs=0.02 * truth + 1e-5)
    assert np.mean(raw) > np.mean(corrected)        # the bias is upward


def test_corrected_sq_recovers_zero_when_there_is_no_signal():
    """A cell with no steering must average to zero, not to something positive.

    This is the failure mode that produced "roughly half of all cells have no
    steering signal" -- a statement pure noise satisfies. Here the truth is
    zero by construction, so the mean estimate must straddle it.
    """
    rng = np.random.default_rng(3)
    p = np.array([0.2, 0.3, 0.5])
    vals = []
    for _ in range(4000):
        a = rng.multinomial(60, p) / 60
        b = rng.multinomial(900, p) / 900
        vals.append(corrected_sq(a, b, plugin_var(a, 60), plugin_var(b, 900)))
    assert abs(np.mean(vals)) < 5e-4
    assert np.mean([v < 0 for v in vals]) > 0.2     # negatives are expected


def test_corrected_sq_is_unbiased_for_model_repeat_variance_too():
    """The model construction: measured repeat variance over R runs, both terms.

    R enters only through var/R, so R = 4 and R = 24 must estimate the same
    quantity. That equality is reading R5's entire basis, and it is checked
    here on synthetic runs where the truth is known before it is checked on
    Gemma C where it is not.
    """
    rng = np.random.default_rng(5)
    mu_g = np.array([0.5, 0.3, 0.2])
    mu_p = np.array([0.35, 0.4, 0.25])
    truth = float((mu_g - mu_p) @ (mu_g - mu_p))
    sd = 0.04

    def one(r_g, r_p):
        g = {i: mu_g + rng.normal(0, sd, 3) for i in range(r_g)}
        p = {i: mu_p + rng.normal(0, sd, 3) for i in range(r_p)}
        gm = np.mean([g[i] for i in sorted(g)], axis=0)
        pm = np.mean([p[i] for i in sorted(p)], axis=0)
        return corrected_sq(gm, pm, per_option_var(g) / r_g,
                            per_option_var(p) / r_p)

    at4 = float(np.mean([one(4, 4) for _ in range(3000)]))
    at24 = float(np.mean([one(24, 4) for _ in range(3000)]))
    assert at4 == pytest.approx(truth, abs=0.05 * truth)
    assert at24 == pytest.approx(truth, abs=0.05 * truth)


def test_variances_are_not_divided_twice():
    """`corrected_sq` must not re-divide what the caller already divided.

    A silent second division would shrink the correction, leave noise in the
    estimate, and read as signal. Same class as scaling a null by R.
    """
    p_g, p_pop = np.array([0.6, 0.4]), np.array([0.5, 0.5])
    v = np.array([0.01, 0.01])
    expected = float((p_g - p_pop) @ (p_g - p_pop)) - 0.02 - 0.02
    assert corrected_sq(p_g, p_pop, v, v) == pytest.approx(expected)


# --------------------------------------------------------------------------
# the reading estimators
# --------------------------------------------------------------------------

def test_depth_ratio_and_difference_on_a_hand_built_table():
    v = np.array([[0.02, 0.0, 1.0], [0.04, 0.0, 1.0],
                  [0.09, 1.0, 1.0], [0.09, 1.0, 1.0]])
    assert depth_ratio(v) == pytest.approx(0.09 / 0.03)
    assert depth_difference(v) == pytest.approx(0.06)


def test_unit_weights_reproduce_the_unweighted_reading_exactly():
    """Post-stratification must be a no-op where it is not wanted.

    The human side carries no weights and every model depth-1 cell exists, so
    those readings have to come out bit-identical to the version that had no
    weight column at all.
    """
    rng = np.random.default_rng(7)
    rows = _table(0.01, 0.02)
    plain = growth(rows, rng)
    for r in rows:
        r["weight"] = 1.0
    rng = np.random.default_rng(7)
    weighted = growth(rows, rng)
    assert (weighted["ratio_depth2_over_depth1"]["value"]
            == pytest.approx(plain["ratio_depth2_over_depth1"]["value"]))
    assert (weighted["nested_pair_minus_parent_mean"]["value"]
            == pytest.approx(plain["nested_pair_minus_parent_mean"]["value"]))


def test_poststratification_reweights_an_over_sampled_stratum_back():
    """The repair the model side needs, on a case with a known answer.

    Stratum A holds 90 of 100 frame cells but only half the sample; stratum B
    holds 10 and the other half. Unweighted, the sample mean is the midpoint
    of the two stratum means. Weighted, it must land at 0.9*A + 0.1*B.
    """
    sample = ([{"k": 3, "pairing": "a|b", "energy": 0.02} for _ in range(5)]
              + [{"k": 6, "pairing": "a|b", "energy": 0.10} for _ in range(5)])
    frame = {(3, "a|b"): 90, (6, "a|b"): 10}
    w = poststratification_weights(sample, frame)
    vals = np.array([[r["energy"], w[(r["k"], r["pairing"])]] for r in sample])
    assert np.mean(vals[:, 0]) == pytest.approx(0.06)
    assert weighted_mean(vals) == pytest.approx(0.9 * 0.02 + 0.1 * 0.10)


def test_depth_ratio_is_undefined_rather_than_misleading_when_d1_is_negative():
    """A ratio through a non-positive denominator is not a number to report.

    Corrected energies can legitimately be <= 0 in aggregate. Returning a
    large or negative ratio there would be read as an effect; NaN forces the
    UNINFORMATIVE branch instead.
    """
    v = np.array([[-0.01, 0.0, 1.0], [0.005, 0.0, 1.0], [0.02, 1.0, 1.0]])
    assert np.isnan(depth_ratio(v))
    assert depth_difference(v) == pytest.approx(0.02 - (-0.0025))


def test_paired_ratio_uses_means_not_a_mean_of_ratios():
    """mean(a)/mean(b), never mean(a/b) -- the two differ and only one is the
    ratio of the reported aggregates."""
    v = np.array([[0.04, 0.02], [0.02, 0.08]])
    assert paired_ratio(v) == pytest.approx(0.03 / 0.05)


def test_quantisation_bound_is_the_stated_formula():
    assert quantisation_bound([5, 5], 1.0) == pytest.approx(
        2 * 5 * GRID ** 2 / 12)
    assert quantisation_bound([4], 0.5) == pytest.approx(
        2 * 4 * GRID ** 2 / 12 * 0.5)
    assert quantisation_bound([], 1.0) != quantisation_bound([], 1.0)  # NaN


def test_quantisation_bound_scales_with_how_round_the_output_actually_is():
    """An arm whose run means never land on the grid gets a bound of zero.

    The bound is for rounding that is CONSTANT across runs; runs that disagree
    have their rounding absorbed by the repeat variance already.
    """
    assert quantisation_bound([5], 0.0) == 0.0
    assert quantisation_bound([5], 1.0) > quantisation_bound([5], 0.3)


def test_canon_key_is_order_independent():
    """The two sides build profile keys independently. Order must not split a
    cell in half without anyone noticing."""
    assert (canon_key("religion=Hindu|zone=South")
            == canon_key("zone=South|religion=Hindu"))


def test_original_growth_target_is_the_published_ratio():
    assert ORIGINAL_GROWTH == pytest.approx(0.0147 / 0.0082)
    assert ORIGINAL_GROWTH == pytest.approx(1.7927, abs=1e-4)


# --------------------------------------------------------------------------
# the growth verdict
# --------------------------------------------------------------------------

def _table(d1_energy, d2_energy, n_stems=10):
    """Two parents and their pair on each of `n_stems` items."""
    rows = []
    for s in range(n_stems):
        item = f"Q{s}"
        for key in ("a=1", "b=1"):
            rows.append({"key": key, "item": item, "stem": item, "depth": 1,
                         "k": 3, "energy": d1_energy})
        rows.append({"key": "a=1|b=1", "item": item, "stem": item, "depth": 2,
                     "k": 3, "energy": d2_energy})
    return rows


def test_growth_verdict_fires_on_a_clean_doubling():
    rng = np.random.default_rng(0)
    g = growth(_table(0.01, 0.02), rng)
    assert g["ratio_depth2_over_depth1"]["value"] == pytest.approx(2.0)
    assert g["nested_pair_minus_parent_mean"]["value"] == pytest.approx(0.01)
    assert g["n_nested"] == 10
    assert g["verdict"] == "GROWTH"


def test_growth_verdict_is_no_growth_when_the_depths_are_identical():
    rng = np.random.default_rng(0)
    g = growth(_table(0.01, 0.01), rng)
    assert g["ratio_depth2_over_depth1"]["value"] == pytest.approx(1.0)
    assert g["verdict"] == "NO GROWTH"


def test_a_flat_result_with_no_power_is_uninformative_not_a_null():
    """Rule 7, enforced in the verdict rather than remembered in prose.

    Identical depths with wildly noisy cells give a ratio of ~1 and an interval
    too wide to exclude the original's 1.79x. That must read UNINFORMATIVE,
    never NO GROWTH -- a null without the power to detect the effect is not
    evidence of absence.
    """
    rng = np.random.default_rng(1)
    rows = []
    for s in range(10):
        item = f"Q{s}"
        swing = 0.4 if s % 2 else -0.35
        for key in ("a=1", "b=1"):
            rows.append({"key": key, "item": item, "stem": item, "depth": 1,
                         "k": 3, "energy": 0.01 + swing})
        rows.append({"key": "a=1|b=1", "item": item, "stem": item, "depth": 2,
                     "k": 3, "energy": 0.01 + swing})
    g = growth(rows, rng)
    assert g["verdict"].startswith("UNINFORMATIVE")
    r = g["ratio_depth2_over_depth1"]
    # Either it has no power, or the ratio is undefined on too many resamples.
    # Both are reasons not to read it, and both must say so rather than
    # returning a bare NaN interval.
    assert (r["mde"] > ORIGINAL_GROWTH - 1.0
            or r["frac_resamples_undefined"] > 0.05)


def test_growth_needs_the_nested_test_to_agree_in_sign():
    """The pooled ratio alone can rise because of WHICH cells clear the gate.

    Here every pair sits BELOW its own two parents, but the depth-1 pool is
    dragged down by parents that have no pair, so the pooled ratio still
    exceeds 1. The nested test sees the truth and the verdict must follow it.
    """
    rng = np.random.default_rng(2)
    rows = []
    for s in range(12):
        item = f"Q{s}"
        for key in ("a=1", "b=1"):
            rows.append({"key": key, "item": item, "stem": item, "depth": 1,
                         "k": 3, "energy": 0.04})
        rows.append({"key": "c=1", "item": item, "stem": item, "depth": 1,
                     "k": 3, "energy": 0.001})
        rows.append({"key": "a=1|b=1", "item": item, "stem": item, "depth": 2,
                     "k": 3, "energy": 0.03})
    g = growth(rows, rng)
    assert g["ratio_depth2_over_depth1"]["value"] > 1.0
    assert g["nested_pair_minus_parent_mean"]["value"] < 0
    assert g["verdict"] != "GROWTH"


def test_leave_three_out_drop_removes_those_items_from_every_reading():
    rng = np.random.default_rng(0)
    rows = _table(0.01, 0.02, n_stems=4)
    for r in rows:
        if r["item"] == "Q0":
            r["energy"] = 99.0
    full = growth(rows, rng)
    cut = growth(rows, rng, drop=("Q0",))
    assert full["n_stems"] == 4 and cut["n_stems"] == 3
    assert cut["ratio_depth2_over_depth1"]["value"] == pytest.approx(2.0)
    assert full["ratio_depth2_over_depth1"]["value"] != pytest.approx(2.0)


# --------------------------------------------------------------------------
# the resampling scheme itself
# --------------------------------------------------------------------------

def test_clustered_draws_matches_stem_bootstrap_on_the_same_seed():
    """One resampling scheme, two entry points -- pinned rather than trusted.

    `clustered_draws` exists only to expose the draws so undefined ones can be
    counted. If it ever diverges from the bootstrap the rest of the project
    uses, item 8's intervals would be built on a different construction from
    every other interval in the paper.
    """
    rng_a = np.random.default_rng(99)
    rng_b = np.random.default_rng(99)
    stems = np.array([f"Q{i // 3}" for i in range(30)])
    values = np.linspace(0.0, 1.0, 30)
    lo, hi, se = stem_bootstrap(stems, values, rng_a, np.mean, n=300)
    d = clustered_draws(stems, values, rng_b, np.mean, n=300)
    b_lo, b_hi, b_se, undef = summarise(d)
    assert (b_lo, b_hi, b_se) == pytest.approx((lo, hi, se))
    assert undef == 0.0


def test_summarise_counts_undefined_draws_instead_of_returning_nan_silently():
    d = np.array([1.0, 2.0, 3.0, np.nan])
    lo, hi, se, undef = summarise(d)
    assert undef == pytest.approx(0.25)
    assert not np.isnan(lo) and not np.isnan(hi)
    assert summarise(np.array([np.nan, np.nan]))[3] == 1.0


def test_the_nm1_divisor_is_exactly_unbiased_and_the_plugin_one_is_not():
    """The residual that flatters a depth comparison, pinned to its size.

    E[p_hat(1-p_hat)] = p(1-p)(n-1)/n, so dividing by n under-corrects by
    exactly a factor (n-1)/n and leaves sum_i p_i(1-p_i)/n^2 behind. Depth-2
    cells are smaller, so that residual is bigger where the growth is claimed.
    """
    from run_steering_magnitude import plugin_var_unbiased

    rng = np.random.default_rng(4)
    p = np.array([0.4, 0.3, 0.2, 0.07, 0.03])
    n = 20
    draws = rng.multinomial(n, p, size=120_000) / n
    truth = float((p * (1 - p)).sum() / n)
    plug = float(np.mean([plugin_var(d, n).sum() for d in draws]))
    exact = float(np.mean([plugin_var_unbiased(d, n).sum() for d in draws]))
    assert plug / truth == pytest.approx((n - 1) / n, abs=0.005)
    assert exact == pytest.approx(truth, rel=0.005)
    assert truth - plug == pytest.approx(float((p * (1 - p)).sum()) / n ** 2,
                                         rel=0.05)
