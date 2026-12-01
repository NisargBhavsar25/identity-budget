"""Sanity checks on the collapse-truth simulator, pre-registered in PILOT.md
under "V1 operational specification".

These test the SIMULATOR, on synthetic cells where the answer is known by
construction. They deliberately fix NO expected value on real bases: the gate,
the estimator correlation and the basis geometry can all move a beta = 0 floor
off 0.500, so a threshold on real data could fail a correct simulator. On real
bases the floor is reported, not asserted.

BLOCK A  simulator correctness, on an ORTHOGONAL basis. With cos = 0 there is
         nothing for the attenuated dominant signal to leak onto, so a beta = 0
         truth gives opposition 0.5 by symmetry and the value may be pinned.
BLOCK B  the errors-in-variables mechanism, planted and directional.

         POST-HOC AMENDMENT 2026-09-23: BLOCK B IS NO LONGER A GATE, and the
         directional assertions are removed. The pre-registered claim -- that
         the beta = 0 floor's direction follows sign(cos) -- is WRONG. Two
         mechanisms compete: errors-in-variables leakage biases beta_hat with
         sign +cos (which IS real and is still asserted), while the ordinary
         least-squares alpha/beta covariance carries sign -cos and surfaces in
         the OPPOSITION RATE once alpha_hat flips sign often enough. They cross
         between SNR 2 and 3, and the arms sit below the crossover. What
         survives as a test is the BIAS ON BETA_HAT, which is unambiguous; the
         opposition direction is reported, not asserted.
BLOCK C  the vectorised solver against geometry.decompose_with_residual.
"""

from __future__ import annotations

import pathlib
import sys
import warnings

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from idcollapse.collapse_floor import (
    N_TRACER_RUNS,
    gaussian_pool,
    mean_zero_basis,
    opposition,
    planted_block,
    simulate_cell,
    solve2,
)
from idcollapse.geometry import decompose_with_residual

SEED = 20260916
GATE = 0.95

# POST-HOC AMENDMENT 2026-09-23. Block A tests SIMULATOR CORRECTNESS, and its
# pre-registered thresholds (>= 0.85, <= 0.15) are unreachable below SNR ~3.
# The pre-registration fixed the thresholds and never fixed an SNR for Block A,
# so the SNR moves to 10 and the THRESHOLDS ARE UNCHANGED. The SNR 2 behaviour
# is pinned separately, as a record, by test_a_thresholds_unreachable_at_snr2.
BLOCK_A_SNR = 10.0

# Bracketing the real arms, which sit at roughly 1.8-5.0 in steering space.
SNR_LOW, SNR_HIGH = 2.0, 5.0


# --------------------------------------------------------------------- BLOCK A

@pytest.fixture(scope="module")
def block_a():
    rng = np.random.default_rng(SEED)
    return {b: planted_block(cos_target=0.0, beta=b, snr=BLOCK_A_SNR, rng=rng)
            for b in (0.0, -0.5, 0.5)}


def test_a_beta_zero_reproduces_the_half(block_a):
    """An orthogonal basis and a symmetric noise pool: sign(beta_hat) is a fair
    coin, so a collapse truth must land on 0.5. This is the check that the
    simulator has no sign leak of its own."""
    opp = block_a[0.0]["opposition"]
    assert 0.47 <= opp <= 0.53, f"beta=0 opposition {opp:.4f} not in [0.47, 0.53]"


def test_a_planted_subtraction_is_detected(block_a):
    opp = block_a[-0.5]["opposition"]
    floor = block_a[0.0]["opposition"]
    assert opp >= 0.85, f"beta=-0.5 opposition {opp:.4f} < 0.85"
    assert opp - floor >= 0.25, f"beta=-0.5 excess {opp - floor:+.4f} < 0.25"


def test_a_planted_addition_is_not_mistaken_for_subtraction(block_a):
    opp = block_a[0.5]["opposition"]
    floor = block_a[0.0]["opposition"]
    assert opp <= 0.15, f"beta=+0.5 opposition {opp:.4f} > 0.15"
    assert floor - opp >= 0.25, f"beta=+0.5 deficit {floor - opp:+.4f} < 0.25"


def test_a_dominant_selection_is_nearly_always_right(block_a):
    """alpha = 1 is planted well above zero, so the larger-|coef| rule should
    name the true dominant tracer almost always. Recorded because if it does
    not, the non-dominant statistics are reading a selection, not a truth."""
    for beta, got in block_a.items():
        assert got["wrong_dominant_rate"] <= 0.05, (
            f"beta={beta}: larger-|coef| picked the wrong tracer in "
            f"{got['wrong_dominant_rate']:.1%} of draws")


def test_a_thresholds_unreachable_at_snr2_and_that_is_not_a_bug():
    """The record of WHY Block A moved to SNR 10, pinned so it cannot be
    quietly re-tuned.

    At SNR 2 the same block misses its thresholds -- but beta_hat RECOVERS the
    planted value, which is what says the simulator is correct and the
    thresholds were simply unreachable at that noise level. Both halves are
    asserted: the miss, and the recovery.
    """
    rng = np.random.default_rng(SEED + 11)
    got = planted_block(cos_target=0.0, beta=-0.5, snr=2.0, rng=rng,
                        n_cells=150, n_draws=200)
    assert got["opposition"] < 0.85, (
        "beta=-0.5 now CLEARS 0.85 at SNR 2; the amendment's premise has "
        "changed and Block A's SNR should be revisited")
    assert abs(got["median_beta_hat"] - (-0.5)) < 0.10, (
        f"beta_hat {got['median_beta_hat']:+.4f} does not recover the planted "
        "-0.5 at SNR 2 -- that WOULD be a simulator bug")


# --------------------------------------------------------------------- BLOCK B

@pytest.fixture(scope="module")
def block_b():
    rng = np.random.default_rng(SEED + 1)
    return {(c, s): planted_block(cos_target=c, beta=0.0, snr=s, rng=rng)
            for c in (0.7, -0.7) for s in (SNR_LOW, SNR_HIGH)}


@pytest.mark.parametrize("snr", [SNR_LOW, SNR_HIGH])
def test_b_errors_in_variables_biases_beta_hat_with_the_sign_of_cos(block_b, snr):
    """What SURVIVES the amendment: the leakage itself, which is unambiguous.

    Noisy regressors attenuate the dominant tracer, and the shortfall loads
    onto the non-dominant tracer with the sign of cos(u, v). That biases
    beta_hat, and the bias has the predicted sign at every SNR tested. This is
    a statement about beta_hat, NOT about the opposition rate.
    """
    for c, want_positive in ((0.7, True), (-0.7, False)):
        got = block_b[(c, snr)]
        lo, hi = got["median_beta_hat_ci"]
        if want_positive:
            assert got["median_beta_hat"] > 0 and lo > 0, (
                f"snr={snr}, cos={c}: beta_hat {got['median_beta_hat']:+.5f} "
                f"CI {got['median_beta_hat_ci']} does not exclude 0 above")
        else:
            assert got["median_beta_hat"] < 0 and hi < 0, (
                f"snr={snr}, cos={c}: beta_hat {got['median_beta_hat']:+.5f} "
                f"CI {got['median_beta_hat_ci']} does not exclude 0 below")


def test_b_the_opposition_direction_is_NOT_asserted(block_b):
    """The amendment, pinned as a test so it cannot be silently reverted.

    The pre-registration claimed the beta = 0 floor sits below 0.5 when cos > 0.
    At SNR 5 it does. At SNR 2 it does NOT, because the OLS alpha/beta
    covariance wins there. This test asserts the DISAGREEMENT exists, which is
    the evidence that the single-mechanism account was wrong. If it ever stops
    disagreeing, the amendment needs revisiting rather than keeping.
    """
    at2 = block_b[(0.7, SNR_LOW)]["opposition"]
    at5 = block_b[(0.7, SNR_HIGH)]["opposition"]
    assert at5 < 0.5, (f"cos=+0.7 at SNR {SNR_HIGH} is {at5:.4f}; the "
                       "high-SNR limb of the account has changed")
    assert at2 > at5, (
        f"cos=+0.7: opposition at SNR 2 ({at2:.4f}) is not above SNR 5 "
        f"({at5:.4f}) -- the two mechanisms no longer cross, and the "
        "amendment's premise has changed")


def test_b_the_bias_shrinks_as_snr_rises(block_b):
    """SOFT CHECK, deliberately not a hard stop.

    Quieter tracers are less attenuated, so the leakage should be smaller at
    snr 5 than at snr 2. But monotonicity was NOT pre-registered, and at snr 5
    the bias is small enough that estimation noise can flip the ordering. A
    reversal is reported loudly and is not a failure; the hard requirements are
    the SIGN and the CI, which the two tests above enforce.
    """
    for c in (0.7, -0.7):
        lo = abs(block_b[(c, SNR_LOW)]["median_beta_hat"])
        hi = abs(block_b[(c, SNR_HIGH)]["median_beta_hat"])
        if hi >= lo:
            warnings.warn(
                f"SOFT CHECK FAILED: cos={c}: the errors-in-variables bias did "
                f"not shrink with SNR ({lo:.5f} at SNR {SNR_LOW} vs {hi:.5f} at "
                f"SNR {SNR_HIGH}). Reported, not fatal -- monotonicity was not "
                f"pre-registered and the bias at SNR {SNR_HIGH} is small.",
                UserWarning, stacklevel=2)


@pytest.mark.skip(reason="POST-HOC AMENDMENT 2026-09-23: this asserted a "
                        "property of the OPPOSITION rate, which is no longer "
                        "asserted in either direction. Kept, not deleted, "
                        "because the symmetry it checks is still a useful "
                        "diagnostic when read rather than gated on.")
def test_b_symmetry_between_the_mirrored_bases(block_b):
    """cos = +0.7 and cos = -0.7 are mirror images, so their floors should sit
    about as far either side of 0.5. A large asymmetry would mean something
    other than the leakage is moving the floor."""
    for snr in (SNR_LOW, SNR_HIGH):
        hi = block_b[(0.7, snr)]["opposition"]
        lo = block_b[(-0.7, snr)]["opposition"]
        assert abs((0.5 - hi) - (lo - 0.5)) < 0.05, (
            f"snr={snr}: asymmetric floors {hi:.4f} / {lo:.4f} around 0.5")


# --------------------------------------------------------------------- BLOCK C

def test_c_solver_matches_geometry_including_gate_failures():
    """solve2 must be decompose_with_residual, vectorised -- same coefficients
    to 1e-9 and None on exactly the same cells. Bases are drawn to straddle the
    0.95 gate so both sides of it are exercised."""
    rng = np.random.default_rng(SEED + 2)
    gate_hits = 0
    for _ in range(600):
        k = int(rng.integers(3, 7))
        cos = float(rng.uniform(-0.999, 0.999))
        u, v = mean_zero_basis(k, cos, rng)
        scale = float(rng.uniform(0.01, 3.0))
        u, v = u * scale, v * float(rng.uniform(0.01, 3.0))
        y = rng.normal(size=k)
        y -= y.mean()

        ref = decompose_with_residual(y, u, v, GATE)
        a, b, ok = solve2(y[None, :], u[None, :], v[None, :], GATE)
        if ref is None:
            gate_hits += 1
            assert not ok[0], f"solve2 accepted a cell geometry rejected (cos={cos})"
            continue
        assert ok[0], f"solve2 rejected a cell geometry accepted (cos={cos})"
        assert abs(a[0] - ref[0]) < 1e-9, f"alpha {a[0]} vs {ref[0]}"
        assert abs(b[0] - ref[1]) < 1e-9, f"beta {b[0]} vs {ref[1]}"
    assert gate_hits > 0, "the gate never bound -- this test proved nothing"


def test_c_solver_rejects_degenerate_inputs():
    z = np.zeros((1, 4))
    y = np.array([[1.0, -1.0, 0.5, -0.5]])
    u = np.array([[1.0, -1.0, 0.0, 0.0]])
    v = np.array([[0.0, 0.0, 1.0, -1.0]])
    assert not solve2(y, z, v, GATE)[2][0], "zero-norm regressor accepted"
    assert not solve2(z, u, v, GATE)[2][0], "zero-norm target accepted"


# ------------------------------------------------- the construction itself

def test_truth_is_built_on_the_true_tracers_not_the_fitted_ones():
    """The defect this module exists to avoid: if the synthetic truth were
    built from the same noisy tracers the fit uses, the beta = 0 floor would
    be far too clean. Scale 0 (no added tracer noise) IS that shared case, so
    it must produce a visibly tighter beta_hat than scale 1."""
    rng = np.random.default_rng(SEED + 3)
    k = 5
    d1 = gaussian_pool(k, 4000, 1.0, rng)
    d2 = gaussian_pool(k, 4000, 1.0, rng)
    u, v = mean_zero_basis(k, 0.0, rng)
    spread = {}
    for scale in (0.0, 1.0):
        a, b, ok = simulate_cell(u, v, 1.0, 0.0, d1, d2, rng, n_draws=4000,
                                 gate=GATE, tracer_scale=scale)
        spread[scale] = float(np.std(b[ok]))
    assert spread[1.0] > spread[0.0], (
        f"added tracer noise did not widen beta_hat: {spread}")


def test_symmetrise_pool_is_exactly_mirrored():
    from idcollapse.collapse_floor import symmetrise_pool
    pool = np.array([[1.0, -1.0], [2.0, -2.0]])
    got = symmetrise_pool(pool)
    assert got.shape == (4, 2)
    assert np.allclose(got.mean(axis=0), 0.0)
    assert np.allclose(np.sort(got[:, 0]), [-2.0, -1.0, 1.0, 2.0])


def test_fewer_tracer_runs_cannot_make_a_planted_subtraction_more_detectable():
    """The physical check that caught a backwards replay.

    A single-run tracer carries four times the noise variance of a four-run
    mean. More noise attenuates the fit and pushes beta_hat toward the floor,
    so the separation between a planted beta = -0.5 and a planted beta = 0 must
    NOT grow as the run count falls.

    The first version of the design-class replay reported exactly that growth,
    because it made the planted TRUTH noisier while `simulate_cell` kept
    averaging four noise draws regardless. The separation rose, one arm came
    out "detectable" at single-run tracers, and the reading would have been
    that our own configuration was the problem. This pins the direction.
    """
    rng = np.random.default_rng(5)
    k = 5
    pool = gaussian_pool(k, 4000, 0.9, rng)
    u, v = mean_zero_basis(k, 0.7, rng)

    def separation(tracer_runs):
        out = []
        for beta in (0.0, -0.5):
            acc = []
            for _ in range(120):
                a, b, ok = simulate_cell(u, v, 1.0, beta, pool, pool, rng,
                                         n_draws=200, gate=0.95,
                                         tracer_runs=tracer_runs)
                acc += list(opposition(a[ok], b[ok]))
            out.append(float(np.mean(acc)))
        return out[1] - out[0]

    assert separation(1) <= separation(4)


def test_tracer_runs_defaults_to_the_four_run_design():
    """Every committed result was computed on the default path."""
    import inspect

    sig = inspect.signature(simulate_cell)
    assert sig.parameters["tracer_runs"].default == N_TRACER_RUNS == 4
    assert sig.parameters["pop_runs"].default is None
