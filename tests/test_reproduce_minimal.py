"""Tests for scripts/reproduce_minimal.py -- the no-data, no-GPU reproduction.

The script is itself a self-verifying demonstration, so these tests are not a
second copy of its assertions. They test the things the script's own PASS line
cannot test about itself:

BLOCK A  the synthetic generator is deterministic under its seed, and is not
         accidentally seed-independent.
BLOCK B  the pure analysis functions, on input whose answer is known by
         construction: `invert` is the exact inverse of the repository's
         `two_point_calibration`, it refuses a flat line, `naive_gap`'s
         arithmetic, and `verify` flags what it should.
BLOCK C  the mechanism, directionally: at the cheap density the naive budget is
         pulled off the planted truth toward the variant's own pure-noise fixed
         point, and the spread between two truths a dimension apart almost
         vanishes. This is the claim the script's table displays; here it is an
         assertion.
BLOCK D  the inversion recovers every planted truth within tolerance at the
         dear density, and the script exits NONZERO when the calibration is
         corrupted -- driven through `main(calibrate_fn=...)`, never by editing
         the file.

MUTATION-TESTED, and it found something. `invert` was replaced in a scratch copy
of the script by `return measured` -- de-attenuation removed entirely. Eight
tests failed, but `rm.main()` still returned 0 and
test_dear_density_recovers_every_plant still passed: at the dear density the
attenuation is a modest correction and the 0.40 tolerance absorbed its complete
absence (worst row, shared/additive, off by 0.349). The script's `verify` gained
a second, necessary condition as a result -- the corrected budget must be
strictly closer to the planted truth than the raw one -- and
test_identity_calibration_is_caught_only_by_the_improvement_condition pins
exactly that gap so the condition is not later removed as redundant.

Against the hardened script both mutants die loudly. `invert -> return measured`
makes the script exit 1 and fails 8 tests including
test_main_exits_zero_and_prints_a_short_table; `invert` with the intercept
dropped exits 1 and fails 7, including two dear-density recoveries on the shared
variant, whose intercept is far enough from zero to matter.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import reproduce_minimal as rm
from run_planted_additive import two_point_calibration

# ---------------------------------------------------------------------------
# One run of the experiment, shared. `rm.run` is about a second; paying it once
# keeps the suite honest about what it costs a reviewer.
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def experiment():
    return rm.run(rm.SEED)


def _row(rows, density, variant, plant):
    got = [r for r in rows if (r["density"], r["variant"], r["plant"])
           == (density, variant, plant)]
    assert len(got) == 1, f"expected exactly one {density}/{variant}/{plant}"
    return got[0]


# ---------------------------------------------------------------------------
# BLOCK A -- the synthetic generator
# ---------------------------------------------------------------------------

def test_instrument_is_deterministic_under_its_seed():
    """Same seed, bit-identical instrument. Every array, not just a summary."""
    a, b = rm.synthetic_instrument(rm.SEED), rm.synthetic_instrument(rm.SEED)
    assert a.pop0.keys() == b.pop0.keys()
    for item in a.pop0:
        for i in (0, 1):
            np.testing.assert_array_equal(a.pop0[item][i], b.pop0[item][i])
    assert a.d1.keys() == b.d1.keys()
    for k in a.d1:
        np.testing.assert_array_equal(a.d1[k][0], b.d1[k][0])
    assert a.d2.keys() == b.d2.keys()
    for k in a.d2:
        np.testing.assert_array_equal(a.d2[k][0], b.d2[k][0])
    for depth in (0, 1, 2):
        np.testing.assert_array_equal(a.pools[depth][rm.K_OPTIONS],
                                      b.pools[depth][rm.K_OPTIONS])
    assert a.cells == b.cells


def test_instrument_is_not_seed_independent():
    """A different seed must actually change the instrument.

    Without this, test_instrument_is_deterministic_under_its_seed would pass on
    a generator that ignored its seed entirely.
    """
    a, b = rm.synthetic_instrument(rm.SEED), rm.synthetic_instrument(rm.SEED + 1)
    item = min(a.pop0)
    assert not np.array_equal(a.pop0[item][0], b.pop0[item][0])
    assert not np.array_equal(a.pools[1][rm.K_OPTIONS],
                              b.pools[1][rm.K_OPTIONS])


def test_instrument_shape_matches_the_declared_design():
    inst = rm.synthetic_instrument(rm.SEED)
    assert len(inst.pop0) == rm.N_STEMS
    assert len(inst.d1) == rm.N_STEMS * (rm.DIM_A_LEVELS + rm.DIM_B_LEVELS)
    assert len(inst.cells) == rm.N_CELLS
    for pm, _var, _r in inst.pop0.values():
        assert pm.shape == (rm.K_OPTIONS,)
        assert pm.sum() == pytest.approx(1.0)
        assert (pm > 0).all()
    # Steering is mean-zero by construction, so a single-feature vector is still
    # a distribution and the realised steering is vA - pm.
    for (lvl, item), (v, _var, _r) in inst.d1.items():
        assert v.sum() == pytest.approx(1.0)
        assert (v > 0).all(), f"{lvl}/{item} clipped off the simplex"


def test_pool_deltas_carry_one_generation_of_variance():
    """The pool is built as (run_i - run_j)/sqrt(2), so its per-option variance
    is one generation's p(1-p)/N_EFF. Known by construction; checked loosely
    because POOL_SIZE is finite."""
    inst = rm.synthetic_instrument(rm.SEED)
    pool = inst.pools[1][rm.K_OPTIONS]
    assert pool.shape == (rm.POOL_SIZE, rm.K_OPTIONS)
    # Mean p over the stems, since the pool mixes them.
    pm = np.mean([v[0] for v in inst.pop0.values()], axis=0)
    expect = float(np.sum(pm * (1.0 - pm)) / rm.N_EFF)
    got = float(np.mean(np.sum(pool ** 2, axis=1)))
    assert got == pytest.approx(expect, rel=0.25)


# ---------------------------------------------------------------------------
# BLOCK B -- the pure analysis functions
# ---------------------------------------------------------------------------

def test_derive_seed_is_deterministic_and_discriminating():
    assert rm.derive_seed(1, "a") == rm.derive_seed(1, "a")
    assert rm.derive_seed(1, "a") != rm.derive_seed(1, "b")
    assert rm.derive_seed(1, "a") != rm.derive_seed(2, "a")
    assert 0 <= rm.derive_seed(1, "a") < 2 ** 63


@pytest.mark.parametrize("collapse_point,additive_point",
                         [(0.5, 1.0), (0.2, 0.45), (0.93, 1.86), (1.0, 2.0),
                          (-0.3, 0.4)])
def test_invert_inverts_two_point_calibration(collapse_point, additive_point):
    """The answer is known by construction: the line passes through
    (COLLAPSE_TRUTH, collapse_point) and (ADDITIVE_TRUTH, additive_point), so
    inverting those two measurements must give those two truths exactly.
    """
    cal = two_point_calibration(collapse_point, additive_point)
    assert rm.invert(collapse_point, cal) == pytest.approx(rm.COLLAPSE_TRUTH)
    assert rm.invert(additive_point, cal) == pytest.approx(rm.ADDITIVE_TRUTH)
    # And the midpoint of the measurements is the midpoint of the truths.
    mid = 0.5 * (collapse_point + additive_point)
    assert rm.invert(mid, cal) == pytest.approx(1.5)


def test_invert_refuses_a_flat_calibration():
    """A flat line means the measurement did not identify the budget. Returning
    a number there would manufacture one."""
    assert rm.invert(0.4, {"slope": 0.0, "intercept": 0.0}) is None
    assert rm.invert(0.4, {"slope": rm.MIN_SLOPE / 2, "intercept": 0.0}) is None
    assert rm.invert(0.4, {"slope": float("nan"), "intercept": 0.0}) is None
    assert rm.invert(0.4, {"slope": rm.MIN_SLOPE * 10, "intercept": 0.0}) is not None


def test_naive_gap_arithmetic_is_what_it_says():
    c = {"point": 0.20, "se": 0.03}
    a = {"point": 0.45, "se": 0.04}
    g = rm.naive_gap(c, a)
    assert g["gap"] == pytest.approx(0.25)
    assert g["truth_gap"] == pytest.approx(1.0)
    assert g["retained"] == pytest.approx(0.25)
    assert g["se"] == pytest.approx(0.05)
    assert g["mde"] == pytest.approx(0.05 * rm.MDE_MULTIPLIER)
    assert g["resolved"] is True
    # A gap inside the MDE is not resolved, which is rule 7 applied to a null.
    assert rm.naive_gap({"point": 0.20, "se": 0.03},
                        {"point": 0.26, "se": 0.04})["resolved"] is False


def _vrow(density, recovered, measured=0.5, truth=1.5):
    return {"density": density, "variant": "exact", "plant": "held-out",
            "truth": truth, "measured": measured, "recovered": recovered}


def test_verify_accuracy_condition_is_dear_only():
    """Condition (i): tolerance on |recovered - truth|, at the dear density.

    The cheap density is deliberately out of scope -- inverting a slope near 0.1
    multiplies the measurement's error tenfold -- so a cheap row 1.0 off must
    pass as long as the correction still helped.
    """
    assert rm.verify([_vrow(rm.CHEAP, 0.6)], tol=0.4) == []      # helped, lenient
    assert rm.verify([_vrow(rm.DEAR, 1.5)], tol=0.4) == []
    assert rm.verify([_vrow(rm.DEAR, 1.5 + 0.39)], tol=0.4) == []
    assert len(rm.verify([_vrow(rm.DEAR, 1.5 + 0.41)], tol=0.4)) == 1
    assert len(rm.verify([_vrow(rm.DEAR, None)], tol=0.4)) == 1
    assert len(rm.verify([_vrow(rm.DEAR, float("nan"))], tol=0.4)) == 1


@pytest.mark.parametrize("density", [rm.CHEAP, rm.DEAR])
def test_verify_improvement_condition_applies_at_every_density(density):
    """Condition (ii): the correction must move the number closer to the truth.

    This is the condition that fails when de-attenuation is absent, and it is
    why it is not density-gated. Raw measurement 0.5 against a truth of 1.5 is
    an error of 1.0; a "recovered" value no closer than that is a failure even
    inside the tolerance.
    """
    assert rm.verify([_vrow(density, 1.4, measured=0.5)], tol=0.4) == []
    # No movement at all -- an identity calibration.
    assert len(rm.verify([_vrow(density, 0.5, measured=0.5)], tol=0.4)) == 1
    # Movement the wrong way.
    assert len(rm.verify([_vrow(density, 0.4, measured=0.5)], tol=0.4)) == 1
    # Inside the tolerance but no better than raw: still a failure.
    assert len(rm.verify([_vrow(density, 1.3, measured=1.3)], tol=0.4)) == 1


def test_tolerance_is_the_preregistered_one_and_not_a_local_choice():
    """Guards against someone widening the gate to make a future change pass."""
    from run_planted_additive import LOOSE
    assert rm.TOLERANCE == LOOSE == 0.40


# ---------------------------------------------------------------------------
# BLOCK C -- the mechanism, asserted rather than displayed
# ---------------------------------------------------------------------------

# The budget a variant returns from PURE noise -- the point attenuation drags a
# measurement toward. For "exact" it is zero: with no signal, least squares on
# noise regressors returns coefficients centred on zero. For "shared" it is 2/3,
# and that is not a rounding detail: run_generation_factorial.py's docstring
# derives it -- t = e_t - e_0, u = e_A - e_0, v = e_B - e_0 at equal variances
# gives alpha = beta = 1/3 and a budget of 2/3 out of nothing at all.
NOISE_FIXED_POINT = {"exact": 0.0, "shared": 2.0 / 3.0}


@pytest.mark.parametrize("variant", ["exact", "shared"])
@pytest.mark.parametrize("plant", ["collapse", "additive", "held-out"])
def test_cheap_naive_budget_is_biased_toward_zero(experiment, variant, plant):
    """Errors-in-variables attenuation, directionally.

    The raw budget at one generation lies strictly between the variant's
    pure-noise fixed point and the planted truth, and strictly nearer the fixed
    point -- which is the same statement as "biased toward zero" for `exact`,
    and its correct generalisation for `shared`. An earlier version of this test
    asserted `measured < 0.6 * truth` for both variants and failed on
    shared/collapse (0.681 against a truth of 1.0): 0.681 IS biased toward zero
    relative to 1.0, but it is biased toward 2/3, not toward 0, so the blanket
    factor was testing the wrong fixed point rather than finding a defect.
    """
    rows, _gaps = experiment
    r = _row(rows, rm.CHEAP, variant, plant)
    floor = NOISE_FIXED_POINT[variant]
    assert floor <= r["measured"] < r["truth"], r
    assert abs(r["measured"] - floor) < abs(r["measured"] - r["truth"]), r


@pytest.mark.parametrize("variant", ["exact", "shared"])
def test_cheap_density_loses_most_of_the_truths_spread(experiment, variant):
    """Two truths a whole dimension apart come back close together: the slope
    of the calibration line IS the share of the spread the raw budget keeps."""
    _rows, gaps = experiment
    g = gaps[(rm.CHEAP, variant)]
    assert g["truth_gap"] == pytest.approx(1.0)
    assert 0.0 < g["retained"] < 0.35, g


@pytest.mark.parametrize("variant", ["exact", "shared"])
def test_attenuation_is_weaker_at_the_dear_density(experiment, variant):
    """Buying generations buys back identification: the correction 1/slope must
    shrink, and materially, or the density axis is decoration."""
    _rows, gaps = experiment
    cheap = gaps[(rm.CHEAP, variant)]["retained"]
    dear = gaps[(rm.DEAR, variant)]["retained"]
    assert dear > cheap
    assert dear > 0.6, dear
    assert (1.0 / cheap) > 2.0 * (1.0 / dear), (cheap, dear)


def test_shared_baseline_attenuates_more_than_exact(experiment):
    """The finding run_generation_factorial's docstring names: subtracting one
    noisy baseline draw from regressand AND both regressors correlates their
    errors, and costs more identification than the exact variant at every
    density."""
    _rows, gaps = experiment
    for density in (rm.CHEAP, rm.DEAR):
        assert (gaps[(density, "shared")]["retained"]
                < gaps[(density, "exact")]["retained"]), density


# ---------------------------------------------------------------------------
# BLOCK D -- the inversion, and the failure path
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("variant", ["exact", "shared"])
@pytest.mark.parametrize("plant", ["collapse", "additive", "held-out"])
def test_dear_density_recovers_every_plant(experiment, variant, plant):
    rows, _gaps = experiment
    r = _row(rows, rm.DEAR, variant, plant)
    assert r["recovered"] is not None, r
    assert abs(r["recovered"] - r["truth"]) <= rm.TOLERANCE, r


def test_held_out_plant_is_not_a_calibration_endpoint(experiment):
    """The two endpoints invert exactly by construction; the held-out plant is
    the only row that can fail. If this ever flips, BLOCK D stops testing
    anything."""
    rows, _gaps = experiment
    assert _row(rows, rm.DEAR, "exact", "held-out")["endpoint"] is False
    assert _row(rows, rm.DEAR, "exact", "collapse")["endpoint"] is True
    for variant in ("exact", "shared"):
        for plant, truth in (("collapse", rm.COLLAPSE_TRUTH),
                             ("additive", rm.ADDITIVE_TRUTH)):
            r = _row(rows, rm.DEAR, variant, plant)
            assert r["recovered"] == pytest.approx(truth, abs=1e-9)
    # The held-out recovery, by contrast, carries real error: the two-point line
    # assumes the attenuation is a single scalar, and it is not exactly.
    err = abs(_row(rows, rm.DEAR, "exact", "held-out")["recovered"] - 1.5)
    assert err > 1e-6, "held-out row inverted exactly -- it is not held out"


def test_verify_passes_on_the_real_run(experiment):
    rows, _gaps = experiment
    assert rm.verify(rows) == []


def test_main_exits_zero_and_prints_a_short_table():
    lines = []
    assert rm.main(log=lines.append) == 0
    assert len(lines) <= 30, f"{len(lines)} lines of output; budget is ~30"
    joined = "\n".join(lines)
    assert "MECHANISM, not any of the paper's NUMBERS" in joined
    assert "PASS" in lines[-1]


def _sign_flipped(collapse_point, additive_point):
    """A corrupted calibration: the two plants swapped, so the line's slope has
    the wrong sign. Nothing is edited; this is injected through main()."""
    return two_point_calibration(additive_point, collapse_point)


def _flat(collapse_point, additive_point):
    """A corrupted calibration with no slope at all: inversion must refuse."""
    return {"slope": 0.0, "intercept": 0.0}


def _identity(collapse_point, additive_point):
    """No de-attenuation at all -- the mutant that condition (ii) was added for.

    Every dear-density row still lands inside tol 0.40 under this calibration,
    so condition (i) alone would pass it. It must fail on (ii).
    """
    return {"slope": 1.0, "intercept": 0.0}


def _halved(collapse_point, additive_point):
    """Half the true slope: over-corrects, so the recovered budget roughly
    doubles and leaves the tolerance."""
    cal = two_point_calibration(collapse_point, additive_point)
    return {"slope": 0.5 * cal["slope"], "intercept": cal["intercept"]}


@pytest.mark.parametrize("bad", [_sign_flipped, _flat, _identity, _halved])
def test_main_exits_nonzero_on_a_corrupted_calibration(bad):
    lines = []
    assert rm.main(calibrate_fn=bad, log=lines.append) == 1
    assert any(line.startswith("FAIL") for line in lines), lines


def test_identity_calibration_is_caught_only_by_the_improvement_condition():
    """Pins the reason condition (ii) exists, so nobody removes it as redundant.

    Under an identity calibration every dear-density row is inside the 0.40
    tolerance -- condition (i) sees nothing wrong -- and every row fails
    condition (ii).
    """
    rows, _gaps = rm.run(rm.SEED, calibrate_fn=_identity)
    dear = [r for r in rows if r["density"] == rm.DEAR]
    assert dear
    for r in dear:
        assert abs(r["recovered"] - r["truth"]) <= rm.TOLERANCE, (
            "condition (i) was expected to be blind to this", r)
    bad = rm.verify(rows)
    assert len(bad) == len(rows)
    assert all("did not help" in b["why"] for b in bad)
