"""Block F1's debiased distance and contrasts, on synthetic cells with a known answer.

1. **The debiased distance is unbiased.** Over many noisy draws of known p and q, the
   mean of d(p^, q^) is ||p - q||^2 within Monte Carlo error, under multinomial
   (survey) and Gaussian run-mean (model) noise, and for (iii)'s sum of three run
   means. The uncorrected squared distance is not, so the test has power.
2. **The contrasts have the right sign.** A model whose AB equals its own A, where the
   survey's AB is additive, gives (i) > 0, (ii) = 0, (iii) > 0 and reads as a dropped
   feature; a model that adds its singles and matches the survey gives (ii) < 0,
   (iii) = 0 and reads as saturation open.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))

from run_shift_accuracy import (cell_contrasts, debiased_d, reading, survey_var,
                                survey_var_plugin, synthetic_check)

SEED = 20260916


def test_synthetic_check_passes_and_raw_distance_is_biased():
    got = synthetic_check(np.random.default_rng(SEED), draws=100_000)
    assert got["passed"]
    for name, case in got.items():
        if not isinstance(case, dict):
            continue
        assert abs(case["z"]) < 4.0, name
        # Without the correction the mean is off by many Monte Carlo SEs.
        assert (case["mean_raw"] - case["truth"]) / case["mc_se"] > 20.0, name


def test_multinomial_small_n_needs_n_minus_one():
    """At n = 10 the plug-in p^(1-p^)/n leaves a bias the (n-1) estimate removes."""
    rng = np.random.default_rng(SEED + 1)
    p = np.array([0.5, 0.3, 0.2])
    q = np.array([0.4, 0.4, 0.2])
    n, draws = 10, 400_000
    x = rng.multinomial(n, p, size=draws) / n
    y = rng.multinomial(n, q, size=draws) / n
    raw = ((x - y) ** 2).sum(axis=1)
    truth = float((p - q) @ (p - q))
    unb = raw - (x * (1 - x)).sum(1) / (n - 1) - (y * (1 - y)).sum(1) / (n - 1)
    plug = raw - (x * (1 - x)).sum(1) / n - (y * (1 - y)).sum(1) / n
    se = unb.std(ddof=1) / np.sqrt(draws)
    assert abs(unb.mean() - truth) < 4 * se
    assert (plug.mean() - truth) > 10 * se
    np.testing.assert_allclose(survey_var(x[0], n).sum(),
                               (x[0] * (1 - x[0])).sum() / (n - 1))
    np.testing.assert_allclose(survey_var_plugin(x[0], n).sum(),
                               (x[0] * (1 - x[0])).sum() / n)


def test_debiased_d_noise_free_is_squared_distance():
    p, q = np.array([0.6, 0.3, 0.1]), np.array([0.2, 0.5, 0.3])
    z = np.zeros(3)
    assert debiased_d(p, q, z, z) == pytest.approx(float((p - q) @ (p - q)))


def _cell(p0, pA, pB, pAB_model, hA, hB, hAB):
    z = np.zeros(len(p0))
    return cell_contrasts((p0, z), (pA, z), (pB, z), (pAB_model, z),
                          (hA, z), (hB, z), (hAB, z))


P0 = np.array([0.40, 0.30, 0.20, 0.10])
SA = np.array([0.10, -0.05, -0.03, -0.02])
SB = np.array([-0.04, 0.08, -0.02, -0.02])


def test_model_ab_equals_its_a_reads_dropped():
    """Model singles match the survey's; model AB copies A; survey AB is additive."""
    pA, pB = P0 + SA, P0 + SB
    c1, c2, c3, clipped = _cell(P0, pA, pB, pA, pA, pB, P0 + SA + SB)
    assert not clipped
    assert c1 > 0          # intersection less accurate than the singles
    assert c2 == pytest.approx(0.0)   # no better than answering with A
    assert c3 > 0          # worse than adding its own singles
    ci = {"ci": [c2 - 1e-3, c2 + 1e-3]}
    assert reading(ci, {"ci": [c3 - 1e-3, c3 + 1e-3]}).startswith("dropped_feature")


def test_model_adds_its_singles_reads_saturation_open():
    pA, pB = P0 + SA, P0 + SB
    c1, c2, c3, _ = _cell(P0, pA, pB, P0 + SA + SB, pA, pB, P0 + SA + SB)
    assert c1 == pytest.approx(0.0)
    assert c2 < 0
    assert c3 == pytest.approx(0.0)
    r = reading({"ci": [c2 - 1e-4, c2 / 2]}, {"ci": [-1e-4, 1e-4]})
    assert r.startswith("saturation_open")


def test_exaggerated_singles_are_less_accurate_than_the_intersection():
    """Model singles at 1.8x the survey's, AB at the survey's: (i) < 0 and (iii) < 0."""
    pA, pB = P0 + 1.8 * SA, P0 + 1.8 * SB
    hAB = P0 + SA + SB
    c1, c2, c3, _ = _cell(P0, pA, pB, hAB, P0 + SA, P0 + SB, hAB)
    assert c1 < 0 and c2 < 0 and c3 < 0


def test_ii_takes_the_single_nearer_to_the_model_ab():
    """Model AB copies B: (ii) compares against B, not A, so it is exactly zero."""
    pA, pB = P0 + SA, P0 + SB
    _c1, c2, _c3, _ = _cell(P0, pA, pB, pB, pA, pB, P0 + SA + SB)
    assert c2 == pytest.approx(0.0)


def test_reading_gap_is_named_as_such():
    r = reading({"ci": [-0.02, -0.01]}, {"ci": [0.001, 0.01]})
    assert r.startswith("not_named_by_preregistration")
