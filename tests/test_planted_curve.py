"""run_planted_curve's shrinkage and plant fits, on input whose answer is known."""
from __future__ import annotations

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import run_planted_curve as pc  # noqa: E402
from planted_replay import ArmReplay  # noqa: E402

PM = np.array([0.40, 0.30, 0.20, 0.10])
VA = np.array([0.50, 0.20, 0.20, 0.10])   # sA = [.1, -.1, 0, 0]
VB = np.array([0.40, 0.30, 0.10, 0.20])   # sB = [0, 0, -.1, .1], orthogonal


def _arm(pair, var=0.0, runs=4):
    """A one-cell ArmReplay with zero-delta noise pools: every draw is exact.

    `var` is the per-option run variance of every mean, which only the shift
    hook reads; the pools stay zero, so the replay itself adds no noise.
    """
    arm = object.__new__(ArmReplay)
    arm.cgate = 0.95
    arm.cells = [("a=x|b=y", "Q1", "Q1", 4, 0.0, 0.0)]
    v = np.full(4, var)
    arm.pop0 = {"Q1": (PM, v, runs)}
    arm.d1 = {("a=x", "Q1"): (VA, v, runs), ("b=y", "Q1"): (VB, v, runs)}
    arm.d2 = {("a=x|b=y", "Q1"): (pair, v, runs)}
    arm.pool0 = arm.pool1 = arm.pool2 = {4: np.zeros((1, 4))}
    arm.sides = ["model"]
    return arm


def test_shrink_formula_exact():
    s = np.array([0.3, -0.1, -0.2])            # ||s||^2 = 0.14
    np.testing.assert_allclose(pc.shrink(s, 0.035), s * 0.75)
    np.testing.assert_allclose(pc.shrink(s, 0.14), 0.0)
    np.testing.assert_allclose(pc.shrink(s, 0.5), 0.0)   # clipped, not flipped
    np.testing.assert_allclose(pc.shrink(s, 0.0), s)


def test_shrink_removes_known_noise_from_the_squared_norm():
    # s_hat = s + e with Var(e) = V: E||s_hat||^2 = ||s||^2 + tr V, and the
    # shrunk vector satisfies <s~, s_hat> = ||s_hat||^2 - tr V, unbiased for
    # ||s||^2 while the shrinkage does not clip.
    rng = np.random.default_rng(3)
    s = np.array([0.20, -0.15, -0.05, 0.0])
    V = np.array([1e-3, 2e-3, 1e-3, 5e-4])
    hats = s + rng.normal(size=(200_000, 4)) * np.sqrt(V)
    raw = np.mean(np.sum(hats ** 2, axis=1))
    got = np.mean([pc.shrink(h, V.sum()) @ h for h in hats[:20_000]])
    assert abs(raw - (s @ s + V.sum())) < 2e-4
    assert abs(got - s @ s) < 5e-4


def test_shift_hook_uses_profile_plus_baseline_variance():
    sA = np.array([0.1, -0.1, 0.0, 0.0])        # ||sA||^2 = 0.02
    v = np.full(4, 0.0025)                       # tr = 0.01 per mean
    a, b = pc.shrink_shifts(sA, sA, v, 2 * v, v)
    np.testing.assert_allclose(a, 0.0, atol=1e-12)   # 1 - 0.02/0.02
    np.testing.assert_allclose(b, 0.0)            # clipped at zero
    a, _ = pc.shrink_shifts(sA, sA, v / 4, v, v / 4)
    np.testing.assert_allclose(a, sA * 0.75)     # 1 - 0.005/0.02


def test_noise_free_plants_read_their_budget_with_r2_one():
    arm = _arm(PM + (VA - PM) + (VB - PM))
    for plant, budget in (((1.0, 0.0), 1.0), ((0.0, 1.0), 1.0),
                          ((0.5, 0.5), 1.0), ((1.0, 0.5), 1.5),
                          ((1.0, 1.0), 2.0)):
        g = pc.leg(arm, "model", plant, np.random.default_rng(0), 3)
        assert g["n_fits"] == 3
        np.testing.assert_allclose(g["alpha"], plant[0], atol=1e-12)
        np.testing.assert_allclose(g["beta"], plant[1], atol=1e-12)
        np.testing.assert_allclose(g["alpha"] + g["beta"], budget, atol=1e-12)
        np.testing.assert_allclose(g["r2"], 1.0, atol=1e-12)


def test_noise_free_zero_plant_has_no_regressand():
    # (0, 0) without noise is t = 0: decompose reads (0, 0), and the residual
    # fit returns no fit because R^2 of a zero vector is undefined.
    from idcollapse.geometry import decompose
    assert decompose(np.zeros(4), VA - PM, VB - PM) == (0.0, 0.0)
    g = pc.leg(_arm(PM), "model", (0.0, 0.0), np.random.default_rng(0), 2)
    assert g["n_attempts"] == 2 and g["n_ok"] == 2 and g["n_fits"] == 0
    # counted as decompose reads them, they are budget 0
    np.testing.assert_allclose(g["budget0"], [0.0, 0.0], atol=1e-12)
    assert g["stems0"] == ["Q1", "Q1"]


def test_noise_free_shrunk_plant_reads_its_planted_budget():
    # ||sA||^2 = ||sB||^2 = 0.02; run variance 0.004 per option over 4 runs is
    # tr V = 0.004 per mean, so every shift shrinks by 1 - 0.008/0.02 = 0.6.
    # Truth and regressors both move to the shrunk singles, so a noise-free
    # fit reads the planted (a, b) exactly, not the shrink factor.
    arm = _arm(PM, var=0.004, runs=4)
    for plant in ((1.0, 0.0), (1.0, 1.0)):
        g = pc.leg(arm, "model", plant, np.random.default_rng(0), 2,
                   shift=pc.shrink_shifts)
        np.testing.assert_allclose(g["alpha"], plant[0], atol=1e-12)
        np.testing.assert_allclose(g["beta"], plant[1], atol=1e-12)
        np.testing.assert_allclose(g["r2"], 1.0, atol=1e-12)


def _gauss_arm(singles, var_single, seed, k=4, runs=4, pool_sd=0.02):
    """Many one-pair cells, Gaussian mean-zero replay deltas at `pool_sd`."""
    pm = np.array([0.40, 0.30, 0.20, 0.10])
    arm = object.__new__(ArmReplay)
    arm.cgate = 0.95
    arm.cells, arm.pop0, arm.d1, arm.d2 = [], {}, {}, {}
    for i, (a, b) in enumerate(singles):
        item = f"Q{i}"
        arm.cells.append(("a=x|b=y", item, item, k, 0.0, 0.0))
        arm.pop0[item] = (pm, np.zeros(k), runs)
        arm.d1[("a=x", item)] = (a, np.full(k, var_single), runs)
        arm.d1[("b=y", item)] = (b, np.full(k, var_single), runs)
        arm.d2[("a=x|b=y", item)] = (pm, np.zeros(k), runs)
    z = np.random.default_rng(seed).normal(size=(5000, k)) * pool_sd
    arm.pool0 = arm.pool1 = arm.pool2 = {k: z - z.mean(axis=1, keepdims=True)}
    return arm, pm


def _measured_singles(n=300, k=4, sd_s=0.06, sd_e=0.02, seed=1):
    """(true singles, measured singles): measured = true + mean-zero noise,
    tr Cov(noise) = (k - 1) sd_e^2. Kept inside the simplex, as measured
    singles are, so pm + s~ is a convex combination and needs no clipping."""
    rng = np.random.default_rng(seed)
    pm = np.array([0.40, 0.30, 0.20, 0.10])
    truth, meas = [], []
    while len(truth) < n:
        s = rng.normal(size=(2, k)) * sd_s
        e = rng.normal(size=(2, k)) * sd_e
        s -= s.mean(axis=1, keepdims=True)
        e -= e.mean(axis=1, keepdims=True)
        if np.any(pm + s <= 0) or np.any(pm + s + e <= 0):
            continue
        truth.append((pm + s[0], pm + s[1]))
        meas.append((pm + s[0] + e[0], pm + s[1] + e[1]))
    return truth, meas


def test_shrunk_plant_is_a_standard_plant_on_the_shrunk_singles():
    # With replay noise, the hook must be exactly a standard plant whose
    # singles ARE Pi(pm + s~): regressors centred on the shrunk singles, the
    # same draws, so the same numbers. Centring them on the measured singles
    # (the first version) adds the measured singles' error a second time.
    k, runs, sd_e = 4, 4, 0.02
    var_single = (k - 1) * sd_e ** 2 * runs / k   # tr V_profile = (k-1) sd_e^2
    _truth, meas = _measured_singles(n=40)
    arm, pm = _gauss_arm(meas, var_single, seed=9)
    tr = k * var_single / runs
    shrunk = [(pm + pc.shrink(a - pm, tr), pm + pc.shrink(b - pm, tr))
              for a, b in meas]
    ref, _ = _gauss_arm(shrunk, var_single, seed=9)
    for plant in ((1.0, 0.0), (1.0, 1.0)):
        got = pc.leg(arm, "model", plant, np.random.default_rng(5), 5,
                     shift=pc.shrink_shifts)
        want = pc.leg(ref, "model", plant, np.random.default_rng(5), 5)
        assert got["n_fits"] == want["n_fits"] > 0
        np.testing.assert_allclose(got["alpha"], want["alpha"], atol=1e-10)
        np.testing.assert_allclose(got["beta"], want["beta"], atol=1e-10)


def test_shrunk_squared_norm_falls_short_by_the_noise_trace():
    # What the registered s~ does and does not undo: <s~, s_hat> is unbiased
    # for ||s||^2, but ||s~||^2 = (||s_hat||^2 - tr V)^2 / ||s_hat||^2 lies
    # between ||s||^2 - tr V and ||s||^2. A shrunk plant is a slightly weaker
    # truth than the true s, and reads somewhat below a plant built from it.
    truth, meas = _measured_singles(n=4000)
    pm = np.array([0.40, 0.30, 0.20, 0.10])
    tr = 3 * 0.02 ** 2
    true2 = np.mean([np.sum((a - pm) ** 2) for a, _ in truth])
    shr2 = np.mean([np.sum(pc.shrink(a - pm, tr) ** 2) for a, _ in meas])
    raw2 = np.mean([np.sum((a - pm) ** 2) for a, _ in meas])
    assert abs(raw2 - (true2 + tr)) < 0.1 * tr
    assert true2 - tr < shr2 < true2


def test_observed_fits_on_an_additive_cell():
    arm = _arm(PM + (VA - PM) + (VB - PM))
    st, al, be, r2, _csv = pc.observed_fits(arm, "model")
    assert st == ["Q1"]
    np.testing.assert_allclose([al[0], be[0], r2[0]], [1.0, 1.0, 1.0])


def test_linearity_recovers_a_known_line():
    got = pc.linearity([0.1 + 0.8 * x for x in pc.CURVE_X])
    assert abs(got["slope"] - 0.8) < 1e-12 and abs(got["intercept"] - 0.1) < 1e-12
    assert abs(got["r2"] - 1.0) < 1e-12
