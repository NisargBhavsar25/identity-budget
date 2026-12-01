"""Unit tests for scripts/run_attenuation_unification.py.

Every test drives a pure function on input whose answer is known by
construction. Three of them are the ones the brief for this run named
specifically:

  test_estimator_recovers_a_known_reliability_ratio
      a synthetic world built with a KNOWN reliability ratio, where the
      regression's realised attenuation and `reliability` must agree with each
      other and with the constructed lambda.

  test_shared_baseline_world_classical_overshoots_correlated_does_not
      a synthetic world with a deliberately SHARED baseline, where the classical
      reading must place the measured budget above its own additive anchor and
      the correlated-error reading must not.

  test_stem_boot_rows_matches_committed_stem_boot
  test_fits_with_identification_matches_committed_fits
      the two generalisations of committed functions, pinned bit-identical to
      the committed ones -- a reimplementation differing in the fourth decimal
      would make every comparison with the committed figures uninterpretable.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from planted_replay import ArmReplay, Draw           # noqa: E402
from run_collapse_floor import MDE_MULTIPLIER, stem_boot   # noqa: E402

import run_attenuation_unification as U              # noqa: E402


# ----------------------------------------------------------- the ratio itself

def test_reliability_is_signal_over_signal_plus_error():
    assert U.reliability(3.0, 1.0) == pytest.approx(0.75)
    assert U.reliability(1.0, 0.0) == pytest.approx(1.0)
    assert U.reliability(0.0, 1.0) == pytest.approx(0.0)


def test_reliability_rejects_negative_energy():
    with pytest.raises(ValueError):
        U.reliability(-1.0, 1.0)
    with pytest.raises(ValueError):
        U.reliability(1.0, -1.0)


def test_reliability_from_snr_agrees_with_reliability():
    for snr in (0.5, 1.0, 2.874, 3.082, 10.0):
        assert U.reliability_from_snr(snr) == pytest.approx(
            U.reliability(snr ** 2, 1.0))
    assert U.reliability_from_snr(float("inf")) == pytest.approx(1.0)


def test_reliability_does_not_depend_on_n_except_through_the_error():
    """The reviewer's point, as an identity: equal ratios, n a factor of 100 apart.

    A cell with a hundred times the sample size and a tenth the signal has the
    SAME reliability. So "its effective n is in the thousands" cannot by itself
    bound the attenuation, which is what this file exists to establish.
    """
    big_n_small_signal = U.reliability(1.0, 1.0 / 1000.0)
    small_n_big_signal = U.reliability(100.0, 100.0 / 1000.0)
    assert big_n_small_signal == pytest.approx(small_n_big_signal)


def test_pipeline_reliability_is_one_minus_noise_over_observed():
    assert U.pipeline_reliability(4.0, 1.0) == pytest.approx(0.75)
    assert U.pipeline_reliability(1.0, 2.0) == pytest.approx(0.0)  # clipped
    assert np.isnan(U.pipeline_reliability(0.0, 1.0))


def test_pipeline_reliability_is_below_replay_reliability():
    """The two bases differ by the noise floor, always in this direction."""
    for s, e in ((1.0, 0.1), (0.00686, 0.00047), (3.0, 2.0)):
        assert U.pipeline_reliability(s, e) < U.reliability(s, e)


# ------------------------------- a synthetic world with a KNOWN reliability

@pytest.mark.parametrize("lam_true", [0.5, 0.75, 0.9, 0.95])
def test_estimator_recovers_a_known_reliability_ratio(lam_true):
    """Build a world whose reliability is `lam_true`; recover it two ways.

    sigma_e^2 is solved from lambda = sigma_s^2 / (sigma_s^2 + sigma_e^2), so
    the answer is known before any number is drawn. Then:

      (a) `reliability` on the realised energies must return lambda;
      (b) the OLS slope of t = s on the noisy regressor s + e must be attenuated
          by lambda, which is the thing a reliability ratio predicts and the
          reason it is the quantity under test.
    """
    rng = np.random.default_rng(20260916)
    n, sigma_s = 200_000, 1.0
    sigma_e = np.sqrt(sigma_s ** 2 * (1.0 - lam_true) / lam_true)
    s = rng.normal(0.0, sigma_s, n)
    x = s + rng.normal(0.0, sigma_e, n)

    from_energies = U.reliability(float((s ** 2).mean()),
                                  float(sigma_e ** 2))
    assert from_energies == pytest.approx(lam_true, abs=5e-3)

    slope = float((x @ s) / (x @ x))
    assert slope == pytest.approx(lam_true, abs=5e-3)
    assert slope == pytest.approx(from_energies, abs=8e-3)


def test_pooled_and_median_aggregations_agree_on_a_homogeneous_world():
    """With one signal and one error energy, every aggregation is the same number.

    The three disagree only because the real cells are heterogeneous, which is
    why the artefact reports all three rather than choosing silently.
    """
    rows = np.column_stack([np.full(500, 4.0), np.full(500, 1.0)])
    assert U.pooled_reliability(rows) == pytest.approx(0.8)
    assert U.median_reliability(rows) == pytest.approx(0.8)
    assert U.ratio_of_medians_reliability(rows) == pytest.approx(0.8)


def test_pooled_and_median_disagree_on_a_heterogeneous_world():
    """And when they disagree, pooled is pulled by the loud cells."""
    rows = np.array([[1.0, 1.0]] * 99 + [[10_000.0, 1.0]], float)
    assert U.median_reliability(rows) == pytest.approx(0.5)
    assert U.pooled_reliability(rows) > 0.99


# ------------------------------------- the shared baseline, by construction

def test_noise_only_budget_is_two_thirds_at_equal_energies():
    """The figure run_generation_factorial's docstring states, as arithmetic."""
    assert U.noise_only_budget(1.0, 1.0) == pytest.approx(2.0 / 3.0)
    assert U.noise_only_budget(5.0, 5.0) == pytest.approx(2.0 / 3.0)


def test_noise_only_budget_is_zero_without_a_shared_baseline():
    """Classical attenuation manufactures NO budget. The analytic half of the
    overshoot answer: with no correlated error the line's intercept is zero."""
    assert U.noise_only_budget(0.0, 1.0) == pytest.approx(0.0)


def test_noise_only_budget_rises_with_the_shared_share():
    vals = [U.noise_only_budget(s0, 1.0) for s0 in (0.0, 0.25, 1.0, 4.0, 100.0)]
    assert vals == sorted(vals)
    assert vals[-1] < 1.0


def test_expected_moment_fit_is_exact_without_a_shared_baseline():
    """With S0 = 0 the closed form returns the planted truth, whatever S1 is.

    Independent regressor errors inflate the diagonal of the moment matrix only,
    and a symmetric inflation of both diagonals does not move the solution when
    the cross-moments are untouched... except through collinearity. So this is
    checked on an ORTHOGONAL basis, where it must be exactly the truth.
    """
    aa = bb = 2.0
    got = U.expected_moment_fit(aa, bb, 0.0, 0.0, 0.0, 1.0, 1.0)
    assert got[0] == pytest.approx(1.0)
    assert got[1] == pytest.approx(1.0)


def test_expected_moment_fit_recovers_one_third_from_pure_shared_noise():
    """Zero steering, equal energies: alpha = beta = 1/3 and the budget is 2/3."""
    a, b = U.expected_moment_fit(0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0)
    assert a == pytest.approx(1.0 / 3.0)
    assert b == pytest.approx(1.0 / 3.0)
    assert a + b == pytest.approx(U.noise_only_budget(1.0, 1.0))


def test_expected_moment_fit_returns_none_on_a_singular_basis():
    assert U.expected_moment_fit(0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0) is None


def test_implied_truth_inverts_the_two_point_line():
    # a line through (1, 0.42) and (2, 0.79)
    slope = 0.79 - 0.42
    intercept = 0.42 - slope
    assert U.implied_truth(0.79, slope, intercept) == pytest.approx(2.0)
    assert U.implied_truth(0.42, slope, intercept) == pytest.approx(1.0)
    assert np.isnan(U.implied_truth(0.5, 0.0, 0.0))


def test_classical_overshoot_is_impossible_above_the_additive_anchor():
    """The analytic fact, over a grid of monotone lines rather than one.

    For any positive slope, a measured value above the additive anchor maps to a
    truth above 2 -- outside the plant family -- and a value at or below it does
    not. That is a property of monotonicity, so it has to hold for every line.
    """
    rng = np.random.default_rng(7)
    for _ in range(200):
        collapse = float(rng.uniform(0.1, 0.9))
        slope = float(rng.uniform(0.05, 0.9))
        additive = collapse + slope
        assert not U.classical_overshoot_is_possible(
            slope, collapse, additive, additive + 1e-6)
        assert U.classical_overshoot_is_possible(
            slope, collapse, additive, additive - 1e-6)


def test_classical_overshoot_is_impossible_on_a_non_positive_slope():
    assert not U.classical_overshoot_is_possible(0.0, 0.5, 0.5, 0.9)
    assert not U.classical_overshoot_is_possible(-0.2, 0.5, 0.3, 0.4)


def test_shared_baseline_world_classical_overshoots_correlated_does_not():
    """A synthetic world with a deliberately shared baseline.

    Construction, with everything known in advance: two orthogonal steering
    vectors, one truth of (alpha, beta) = (1, 1) and one of (1, 0), and errors
    drawn so that a single baseline error e0 is subtracted from the regressand
    and from BOTH regressors. Then the same two-point calibration this paper
    uses is built twice -- once from replays whose baseline is exact (classical)
    and once from replays that share the drawn baseline (correlated) -- and the
    measured budget is read off a cell that carries the shared baseline, as the
    real pipeline does.

    What must hold, and does not depend on the draw:
      * with a SMALL signal, which is the one-generation regime, the SHARED
        measurement sits ABOVE the classical additive anchor, so the classical
        reading cannot reach it -- the overshoot, reproduced on synthetic data
        where the cause is known because it was built in -- while the
        correlated-error anchors bracket it;
      * with a LARGE signal, which is the committed-basis regime, there is no
        overshoot and the classical reading is near-unbiased, so the correlated
        term is not needed. The sign of the whole answer is the regime, and both
        regimes are built here.
    """
    rng = np.random.default_rng(20260916 + 1)
    dim, n_cells, reps = 6, 400, 20
    sigma_err = 0.9          # each error's per-coordinate sd

    def world(signal_scale):
        sA, sB = np.zeros((n_cells, dim)), np.zeros((n_cells, dim))
        sA[:, 0] = signal_scale
        sB[:, 1] = signal_scale
        return sA, sB

    def draw(sA, sB, alpha, beta, shared):
        """Median budget over cells x reps for one planted truth."""
        vals = []
        for _ in range(reps):
            eA = rng.normal(0.0, sigma_err, (n_cells, dim))
            eB = rng.normal(0.0, sigma_err, (n_cells, dim))
            et = rng.normal(0.0, sigma_err, (n_cells, dim))
            e0 = (rng.normal(0.0, sigma_err, (n_cells, dim)) if shared
                  else np.zeros((n_cells, dim)))
            u, v = sA + eA - e0, sB + eB - e0
            t = alpha * sA + beta * sB + et - e0
            for i in range(n_cells):
                m = np.column_stack([u[i], v[i]])
                coef, *_ = np.linalg.lstsq(m, t[i], rcond=None)
                vals.append(coef.sum())
        return float(np.median(vals))

    # ---- the small-signal regime: one generation ------------------------
    sA, sB = world(0.25)
    classical_additive = draw(sA, sB, 1.0, 1.0, shared=False)
    classical_collapse = draw(sA, sB, 1.0, 0.0, shared=False)
    shared_additive = draw(sA, sB, 1.0, 1.0, shared=True)
    shared_collapse = draw(sA, sB, 1.0, 0.0, shared=True)
    measured = draw(sA, sB, 1.0, 1.0, shared=True)   # the "real pipeline" cell

    # classical attenuation is a contraction: both anchors fall short
    assert classical_additive < 2.0
    assert classical_collapse < 1.0

    # the overshoot, built in and therefore guaranteed
    assert measured > classical_additive
    assert not U.classical_overshoot_is_possible(
        classical_additive - classical_collapse,
        classical_collapse, classical_additive, measured)

    # and the correlated-error reading can reach it
    assert U.classical_overshoot_is_possible(
        shared_additive - shared_collapse,
        shared_collapse, shared_additive, measured)
    assert shared_collapse - 1e-9 <= measured <= shared_additive + 1e-9

    # the shared baseline manufactures budget from pure noise, as predicted
    pure_noise = draw(*world(0.0), 0.0, 0.0, shared=True)
    assert pure_noise == pytest.approx(
        U.noise_only_budget(sigma_err ** 2 * dim, sigma_err ** 2 * dim),
        abs=0.05)

    # ---- the large-signal regime: the committed basis -------------------
    bigA, bigB = world(40.0)
    big_classical = draw(bigA, bigB, 1.0, 1.0, shared=False)
    big_shared = draw(bigA, bigB, 1.0, 1.0, shared=True)
    assert big_classical == pytest.approx(2.0, abs=0.05)
    assert big_shared == pytest.approx(2.0, abs=0.05)
    assert big_shared <= big_classical + 0.05      # no overshoot to explain
    assert U.classical_overshoot_is_possible(
        big_classical - draw(bigA, bigB, 1.0, 0.0, shared=False),
        draw(bigA, bigB, 1.0, 0.0, shared=False), big_classical, big_shared)


# ------------------------------------------------- the counterfactual n

def test_effective_n_for_reliability_round_trips():
    """n is solved from lambda, so pushing it back through must return lambda."""
    signal, bern = 0.01, 1.5
    for target in (0.5, 0.9, 0.99):
        n = U.effective_n_for_reliability(signal, bern, target)
        assert U.reliability(signal, bern / n) == pytest.approx(target)


def test_effective_n_for_reliability_grows_as_the_signal_shrinks():
    a = U.effective_n_for_reliability(0.01, 1.0, 0.99)
    b = U.effective_n_for_reliability(0.001, 1.0, 0.99)
    assert b == pytest.approx(10.0 * a)


def test_effective_n_for_reliability_rejects_targets_outside_the_unit_interval():
    for bad in (0.0, 1.0, -0.5, 1.5):
        with pytest.raises(ValueError):
            U.effective_n_for_reliability(0.01, 1.0, bad)


def test_effective_n_is_infinite_without_a_signal():
    assert U.effective_n_for_reliability(0.0, 1.0, 0.9) == float("inf")


# --------------------------------------------------- shares, costs, nulls

def test_shared_share_is_the_fraction_of_error_energy_that_is_common():
    assert U.shared_share(3.0, 1.0) == pytest.approx(0.25)
    assert U.shared_share(0.0, 1.0) == pytest.approx(1.0)
    assert U.shared_share(1.0, 0.0) == pytest.approx(0.0)


def test_cost_of_repeats_prices_the_three_depths_apart():
    d0 = U.cost_of_repeats(10, 30, 0.000114)
    d1 = U.cost_of_repeats(10, 780, 0.000114)
    assert d0["calls"] == 300
    assert d1["calls"] == 7800
    assert d1["usd"] == pytest.approx(26.0 * d0["usd"])
    assert U.cost_of_repeats(-5, 30, 0.000114)["calls"] == 0


def test_null_verdict_carries_an_mde_at_the_project_multiplier():
    got = U.null_verdict(0.01, 0.01, 0.01)
    assert got["mde"] == pytest.approx(MDE_MULTIPLIER * np.sqrt(2) * 0.01)
    assert got["detectable"] is False
    assert U.null_verdict(1.0, 0.01, 0.01)["detectable"] is True


def test_difference_mde_adds_in_quadrature():
    assert U.difference_mde(3.0, 4.0) == pytest.approx(MDE_MULTIPLIER * 5.0)


# ----------------------------- the two generalisations, pinned bit-identical

def test_stem_boot_rows_matches_committed_stem_boot():
    """Bit-identical to run_collapse_floor.stem_boot on one column with a mean.

    stem_boot_rows exists only so a pooled RATIO can carry a stem-clustered
    interval; it must not become a second clustered bootstrap with its own
    behaviour. Same stems, same draws, same percentiles, same fields.
    """
    rng_a = np.random.default_rng(99)
    rng_b = np.random.default_rng(99)
    stems = np.array(list("aabbccddeeffgghh"))
    values = np.linspace(0.1, 1.6, stems.size)
    want = stem_boot(stems, values, rng_a, n=500, stat=np.mean)
    got = U.stem_boot_rows(stems, values.reshape(-1, 1), rng_b, 500,
                           lambda r: r[:, 0].mean())
    for key in ("point", "se", "mde", "n", "n_stems", "excludes_zero"):
        assert got[key] == want[key], key
    assert got["ci"] == want["ci"]


def test_stem_boot_rows_drops_non_finite_rows_and_returns_none_when_empty():
    rng = np.random.default_rng(1)
    stems = np.array(["a", "b", "c"])
    rows = np.array([[np.nan, 1.0], [1.0, 1.0], [3.0, 1.0]])
    got = U.stem_boot_rows(stems, rows, rng, 50, U.pooled_reliability)
    assert got["n"] == 2
    assert U.stem_boot_rows(np.array(["a"]), np.array([[np.nan, 1.0]]),
                            rng, 50, U.pooled_reliability) is None


def test_stem_boot_rows_recovers_a_known_pooled_ratio():
    """A homogeneous world: every resample must return the constructed lambda."""
    rng = np.random.default_rng(3)
    stems = np.array(list("abcdefgh") * 4)
    rows = np.column_stack([np.full(stems.size, 9.0), np.full(stems.size, 1.0)])
    got = U.stem_boot_rows(stems, rows, rng, 200, U.pooled_reliability)
    assert got["point"] == pytest.approx(0.9)
    assert got["ci"][0] == pytest.approx(0.9)
    assert got["ci"][1] == pytest.approx(0.9)


class _StubReplay:
    """The smallest object `ArmReplay.fits` and `fits_with_identification` need.

    Both read only `self.draws` and `self.cgate`, so the committed method can be
    bound to this and the two compared on exactly the same yielded draws -- with
    no generation records read and no arm built.
    """

    cgate = 0.95

    def __init__(self, draws):
        self._draws = list(draws)

    def draws(self, side, plan, variant, reps, rng,       # noqa: ARG002
              nested=False):
        # The stub is model-side, and nesting is a survey-side construction, so
        # a True here would mean the caller asked this loop for something it
        # cannot give rather than something it quietly ignored.
        assert not nested, "the stub replays the model side, which never nests"
        yield from self._draws


def _stub_draws():
    """Draws covering every branch: a good fit, a failed draw, a collinear basis."""
    def mk(rep, stem, t, u, v, ok=True, clipped=False):
        return Draw(rep, "a|b", "Q1", stem, 3, 1.0, 1.0, clipped, ok,
                    None if not ok else np.asarray(t, float),
                    None if not ok else np.asarray(u, float),
                    None if not ok else np.asarray(v, float),
                    None, None, None, None, None)
    good = mk(0, "s1", [1.0, 1.0, -2.0], [1.0, 0.0, -1.0], [0.0, 1.0, -1.0])
    failed = mk(0, "s2", None, None, None, ok=False)
    collinear = mk(0, "s3", [1.0, -1.0, 0.0], [1.0, -1.0, 0.0],
                   [1.0, -1.0 + 1e-9, 0.0])
    clipped = mk(1, "s4", [2.0, 0.0, -2.0], [1.0, 0.0, -1.0],
                 [0.0, 1.0, -1.0], clipped=True)
    return [good, failed, collinear, clipped]


def test_fits_with_identification_matches_committed_fits():
    """Bit-identical to planted_replay.ArmReplay.fits, plus the dropped counters.

    `fits` discards the collinearity gate's refusals. Those refusals are the
    shared baseline's other cost -- a component common to both regressors drives
    |cos(u, v)| up until the basis is not identified at all -- so the
    generalisation returns them. It must change nothing else.
    """
    stub_a, stub_b = _StubReplay(_stub_draws()), _StubReplay(_stub_draws())
    want = ArmReplay.fits(stub_a, "model", 1.0, 1.0, "shared", 1,
                          np.random.default_rng(0))
    got = U.fits_with_identification(stub_b, "model", 1.0, 1.0, "shared", 1,
                                     np.random.default_rng(0))
    stems, alpha, beta, clip = want
    assert got["stems"] == stems
    assert got["alpha"] == alpha
    assert got["beta"] == beta
    assert got["clip_rate"] == clip
    # and the counters `fits` threw away
    assert got["attempted"] == 4
    assert got["draw_failed"] == 1
    assert got["unidentified"] == 1
    assert got["identified"] == 2
    assert got["identified_share"] == pytest.approx(0.5)


def test_pin_run_counts_moves_only_the_counts():
    class _R:
        pop0 = {}
        d1 = {}
        d2 = {}

    r = _R()
    pop0 = {"Q1": (np.array([0.5, 0.5]), np.array([0.25, 0.25]), 24)}
    d1 = {("x", "Q1"): (np.array([0.6, 0.4]), np.array([0.24, 0.24]), 24)}
    d2 = {("x|y", "Q1"): (np.array([0.7, 0.3]), np.array([0.21, 0.21]), 4)}
    U.pin_run_counts(r, pop0, d1, d2, 384, 1, 1)
    assert r.pop0["Q1"][2] == 384
    assert r.d1[("x", "Q1")][2] == 1
    assert r.d2[("x|y", "Q1")][2] == 1
    # the means and variances are the SAME OBJECTS: a replay must plant the best
    # available estimate of the truth, not a re-estimated one
    assert r.pop0["Q1"][0] is pop0["Q1"][0]
    assert r.d1[("x", "Q1")][1] is d1[("x", "Q1")][1]


def test_calibration_line_is_the_committed_two_point_arithmetic():
    line = U.calibration_line(0.7852643870682816, 0.4182427995434052)
    assert line["slope"] == pytest.approx(0.3670215875248764, abs=1e-12)
    assert line["intercept"] == pytest.approx(0.051221212018528806, abs=1e-12)
    assert line["invertible"] is True
    assert U.calibration_line(0.5, 0.5)["invertible"] is False


def test_pool_energy_bases_differ_and_both_are_available():
    pool = {3: np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [3.0, 0.0, 0.0]])}
    assert U.pool_energy(pool, "median")[3] == pytest.approx(1.0)
    assert U.pool_energy(pool, "mean")[3] == pytest.approx(10.0 / 3.0)
    with pytest.raises(ValueError):
        U.pool_energy(pool, "rms")


def test_unification_rng_is_derived_from_the_config_seed_and_the_tag():
    a = U.unification_rng(20260916, "replay", "shared", 1, 1, 1)
    b = U.unification_rng(20260916, "replay", "shared", 1, 1, 1)
    c = U.unification_rng(20260916, "replay", "exact", 1, 1, 1)
    assert a.integers(0, 2 ** 40) == b.integers(0, 2 ** 40)
    assert (U.unification_rng(20260916, "x").integers(0, 2 ** 40)
            != c.integers(0, 2 ** 40))


def test_tracer_rows_refuses_to_scale_the_human_instrument():
    """A survey has no repeats to buy, so a run count on it is a bug not a knob."""
    with pytest.raises(ValueError):
        U.tracer_rows(None, "human", None, {}, {}, r_own=4, r_shared=1)
