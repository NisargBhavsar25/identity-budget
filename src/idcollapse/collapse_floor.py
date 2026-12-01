"""The collapse-truth floor: what a beta = 0 world produces through this
estimator, this basis and this noise.

WHY THIS MODULE EXISTS

The opposition rate was compared against a floor built with BOTH coefficients
forced positive (`scripts/run_dominant_share_floor.py`). That is an additive-
style null, and the established model-side result is collapse. Under pure
collapse the true non-dominant coefficient is ZERO, its estimate has mean near
zero, and its sign is close to a coin flip -- so the reference is near 0.5, not
near 0.37. This module builds the beta = 0 reference properly.

TWO THINGS IT DOES THAT THE OLD FLOOR DID NOT

1. NO SHARING between construction and scoring. The old floor built the
   synthetic truth out of the very tracers it then refitted on, which is the
   same defect this project found in its own endpoint replay and in the
   original's released code. Here the truth is built on `u_true, v_true` and
   the fit is on independently re-noised copies of them.

2. ERRORS-IN-VARIABLES IS THE POINT, NOT A NUISANCE. Under beta = 0 the floor
   does NOT sit at 0.5 by symmetry. The tracers are noisy REGRESSORS, so the
   dominant tracer is attenuated and the shortfall loads onto the non-dominant
   tracer through their correlation. The leakage takes the sign of
   cos(u, v): positive cos biases beta_hat positive (floor below 0.5),
   negative cos biases it negative (floor above 0.5). `planted_block` exists to
   test exactly that, on synthetic cells where the answer is known.

Everything here is pure: arrays in, arrays out, an explicit rng. No file IO.
"""

from __future__ import annotations

import numpy as np

from idcollapse.geometry import EPS

# Matches the four-repeat tracer design: depth-0 and depth-1 means average 4
# runs, so a simulated tracer averages 4 independent single-run noise draws.
N_TRACER_RUNS = 4


# --------------------------------------------------------------------------
# pools
# --------------------------------------------------------------------------

def symmetrise_pool(pool) -> np.ndarray:
    """{+d} union {-d}.

    `run_endpoints.build` records each repeat pair once, as
    (run_i - run_j)/sqrt(2) with i < j. Which of two stochastic repeats is
    called i is arbitrary, so the sign of a delta is a loop bound rather than a
    measurement, and an unsymmetrised pool is asymmetric only by accident. A
    floor that moves when this is applied was reading that accident.
    """
    arr = np.asarray(pool, float)
    if arr.size == 0:
        return arr.reshape(0, 0)
    return np.concatenate([arr, -arr], axis=0)


def as_pool(pool) -> np.ndarray:
    arr = np.asarray(pool, float)
    return arr if arr.size else arr.reshape(0, 0)


# --------------------------------------------------------------------------
# the solver
# --------------------------------------------------------------------------

def solve2(Y: np.ndarray, U: np.ndarray, V: np.ndarray, gate: float):
    """Vectorised `t ~ alpha*u + beta*v`, one least-squares fit per row.

    Y, U, V are (n, k). Returns (alpha, beta, ok), each length n. `ok` is False
    exactly where `geometry.decompose_with_residual` returns None: a zero-norm
    regressor, |cos(u, v)| above the gate, or a zero-norm target.

    Closed form rather than lstsq because this is called millions of times. The
    2x2 normal-equations determinant is ||u||^2 ||v||^2 (1 - cos^2), and the
    gate holds cos^2 <= 0.9025, so it is never near-singular where `ok` is True.
    `tests/test_collapse_floor.py` pins the agreement at 1e-9.
    """
    Y, U, V = np.atleast_2d(Y), np.atleast_2d(U), np.atleast_2d(V)
    uu = np.einsum("ij,ij->i", U, U)
    vv = np.einsum("ij,ij->i", V, V)
    uv = np.einsum("ij,ij->i", U, V)
    uy = np.einsum("ij,ij->i", U, Y)
    vy = np.einsum("ij,ij->i", V, Y)
    yy = np.einsum("ij,ij->i", Y, Y)

    nu, nv = np.sqrt(uu), np.sqrt(vv)
    with np.errstate(divide="ignore", invalid="ignore"):
        cos = np.where((nu < EPS) | (nv < EPS), np.nan, uv / (nu * nv))
        det = uu * vv - uv * uv
        alpha = (vv * uy - uv * vy) / det
        beta = (uu * vy - uv * uy) / det

    ok = (np.isfinite(cos) & (np.abs(cos) <= gate) & (yy > EPS)
          & np.isfinite(alpha) & np.isfinite(beta))
    return alpha, beta, ok


def opposition(alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """1 where the two coefficients carry opposite signs. Independent of which
    one is called dominant."""
    return (np.asarray(alpha) * np.asarray(beta) < 0).astype(float)


def non_dominant(alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """The coefficient with the SMALLER absolute value.

    The same rule is applied to observed fits and to simulated draws, so both
    sides carry the identical selection-on-magnitude and the comparison stays
    like-for-like.
    """
    alpha, beta = np.asarray(alpha, float), np.asarray(beta, float)
    return np.where(np.abs(alpha) <= np.abs(beta), alpha, beta)


def picked_wrong_dominant(alpha: np.ndarray, beta: np.ndarray) -> np.ndarray:
    """1 where |beta_hat| >= |alpha_hat|, i.e. the selection rule would name the
    TRUE non-dominant tracer as dominant. Only meaningful when the truth put
    the signal on `alpha`."""
    return (np.abs(np.asarray(beta)) >= np.abs(np.asarray(alpha))).astype(float)


# --------------------------------------------------------------------------
# the simulator
# --------------------------------------------------------------------------

def _mean_draws(pool: np.ndarray, rng, n_draws: int, n_avg: int) -> np.ndarray:
    """(n_draws, k): each row the mean of `n_avg` independent pool draws."""
    idx = rng.integers(len(pool), size=(n_draws, n_avg))
    return pool[idx].mean(axis=1)


def simulate_cell(u_true, v_true, alpha, beta, d1pool, d2pool, rng,
                  n_draws: int, gate: float, tracer_scale: float = 1.0,
                  pop_pool=None, tracer_runs: int = N_TRACER_RUNS,
                  pop_runs: int | None = None):
    """One cell's simulated draws under a KNOWN truth. Returns (a, b, ok).

    u_true, v_true : the cell's true single-feature vectors (plug-in: its
                     observed tracers).
    alpha, beta    : the planted truth. Collapse is beta = 0.
    d1pool         : single-run depth-1 noise, K-matched. A simulated tracer is
                     `truth + sqrt(tracer_scale) * mean(N_TRACER_RUNS draws)`,
                     mirroring the 4-run tracer mean. Drawn independently for
                     u and for v.
    d2pool         : single-run depth-2 noise, K-matched. The realised pair is
                     ONE generation, so it takes exactly one draw.
    tracer_scale   : VARIANCE multiplier on the added tracer noise. 0 removes
                     the errors-in-variables bias entirely -- and reinstates the
                     construction/scoring sharing -- so it is a bound, not an
                     answer.
    tracer_runs    : how many depth-1 runs the simulated tracer averages.
                     Defaults to N_TRACER_RUNS = 4, which is our design and
                     what every committed result used. Set it to 1 to simulate
                     a design whose tracers are SINGLE-RUN.

                     This is a parameter because it was briefly not one. A
                     replay of the original's single-run configuration changed
                     which runs the OBSERVED tracers averaged and left this at
                     4, so the planted truth got noisier while the noise it was
                     measured against did not -- and single-run tracers came
                     out MORE detectable than four-run ones, which cannot
                     happen. If a change of run count does not move this
                     argument, it is not changing the experiment.
    pop_runs       : the same for the shared depth-0 baseline; defaults to
                     `tracer_runs`, because a design with single-run tracers
                     has a single-run baseline too.
    pop_pool       : if given, one common `mean(N_TRACER_RUNS draws)` is
                     SUBTRACTED from both tracers and from the pair, mirroring
                     the shared depth-0 baseline of the real data. Not scaled by
                     `tracer_scale`: it is a separate measured component.

    THE TRUTH IS BUILT ON u_true, v_true AND THE FIT IS ON THE NOISY COPIES.
    Nothing is shared between the two. That is the whole point of the module.
    """
    u_true = np.asarray(u_true, float)
    v_true = np.asarray(v_true, float)
    k = u_true.shape[0]

    y = np.repeat((alpha * u_true + beta * v_true)[None, :], n_draws, axis=0)
    y = y + d2pool[rng.integers(len(d2pool), size=n_draws)]

    U = np.repeat(u_true[None, :], n_draws, axis=0)
    V = np.repeat(v_true[None, :], n_draws, axis=0)
    if tracer_scale > 0:
        s = np.sqrt(tracer_scale)
        U = U + s * _mean_draws(d1pool, rng, n_draws, tracer_runs)
        V = V + s * _mean_draws(d1pool, rng, n_draws, tracer_runs)

    if pop_pool is not None and len(pop_pool):
        shared = _mean_draws(pop_pool, rng, n_draws,
                             tracer_runs if pop_runs is None else pop_runs)
        U, V, y = U - shared, V - shared, y - shared

    assert U.shape[1] == k and y.shape[1] == k
    return solve2(y, U, V, gate)


def simulate_human_cell(p_pop, u_true, v_true, alpha, beta,
                        n_eff_a, n_eff_b, n_eff_pair, rng, n_draws, gate,
                        resample_tracers: bool = True):
    """The same construction with the noise humans actually have.

    Model noise is run-to-run; human noise is multinomial sampling at each
    cell's own Kish effective n. Truth is `p_pop + alpha*u + beta*v`, clipped
    and renormalised to a distribution; every simulated quantity is an
    independent multinomial draw at its OWN cell's n_eff, so construction and
    scoring again share nothing.

    resample_tracers=False is the human analogue of tracer_scale = 0: the fit
    uses the observed tracers, which removes the errors-in-variables bias and
    reinstates the sharing. A bound, not an answer.
    """
    p_pop = np.asarray(p_pop, float)
    u_true, v_true = np.asarray(u_true, float), np.asarray(v_true, float)

    def draw(p, n):
        p = np.clip(p, 1e-12, None)
        p = p / p.sum()
        n = max(int(round(n)), 1)
        return rng.multinomial(n, p, size=n_draws) / n

    y = draw(p_pop + alpha * u_true + beta * v_true, n_eff_pair) - p_pop
    if resample_tracers:
        U = draw(p_pop + u_true, n_eff_a) - p_pop
        V = draw(p_pop + v_true, n_eff_b) - p_pop
    else:
        U = np.repeat(u_true[None, :], n_draws, axis=0)
        V = np.repeat(v_true[None, :], n_draws, axis=0)
    return solve2(y, U, V, gate)


# --------------------------------------------------------------------------
# synthetic cells where the answer is known by construction
# --------------------------------------------------------------------------

def mean_zero_basis(k: int, cos_target: float, rng) -> tuple[np.ndarray, np.ndarray]:
    """Two unit, mean-zero vectors in R^k with exactly the requested cosine.

    Mean-zero because every difference vector in this project is: a steering
    vector is a difference of two distributions and sums to zero.
    """
    def unit_mean_zero():
        x = rng.normal(size=k)
        x -= x.mean()
        return x / np.linalg.norm(x)

    u = unit_mean_zero()
    w = unit_mean_zero()
    w = w - (w @ u) * u
    w = w / np.linalg.norm(w)
    v = cos_target * u + np.sqrt(max(1.0 - cos_target ** 2, 0.0)) * w
    return u, v / np.linalg.norm(v)


def gaussian_pool(k: int, n: int, norm: float, rng) -> np.ndarray:
    """A symmetric mean-zero noise pool whose draws have RMS norm `norm`.

    Mean-zero projected, to match real difference-vector noise, and rescaled to
    hit the requested norm exactly so the SNR of a synthetic block is what it
    says it is rather than approximately so.
    """
    x = rng.normal(size=(n, k))
    x -= x.mean(axis=1, keepdims=True)
    rms = float(np.sqrt((x ** 2).sum(axis=1).mean()))
    return x * (norm / rms)


def planted_block(cos_target: float, beta: float, snr: float, rng,
                  k: int = 5, n_cells: int = 400, n_draws: int = 200,
                  gate: float = 0.95, alpha: float = 1.0,
                  n_pool: int = 4000) -> dict:
    """Run the simulator on synthetic cells where the truth is known.

    `snr` is defined on the TRACER as it is actually used in the fit:
    ||u_true|| divided by the norm of the 4-run-mean noise added to it. So
    snr = 2 means the tracer's noise is half its signal. The real arms sit at
    roughly 1.8-5.0 in steering space.

    Returns the measured opposition rate, the median fitted non-dominant
    coefficient (the BIAS the errors-in-variables account predicts), a
    bootstrap CI on each, and how often the larger-|coef| rule names the wrong
    tracer as dominant.
    """
    # A 4-run mean of pool draws has norm ~ pool_norm / 2, and ||u_true|| = 1.
    pool_norm = 2.0 / snr
    d1 = gaussian_pool(k, n_pool, pool_norm, rng)
    d2 = gaussian_pool(k, n_pool, pool_norm, rng)

    a_all, b_all = [], []
    for _ in range(n_cells):
        u, v = mean_zero_basis(k, cos_target, rng)
        a, b, ok = simulate_cell(u, v, alpha, beta, d1, d2, rng,
                                 n_draws=n_draws, gate=gate)
        a_all.append(a[ok])
        b_all.append(b[ok])
    a = np.concatenate(a_all)
    b = np.concatenate(b_all)

    opp = opposition(a, b)
    boot_opp = _boot(opp, rng)
    boot_beta = _boot(b, rng, stat=np.median)
    return {
        "cos": cos_target, "beta_planted": beta, "alpha_planted": alpha,
        "snr": snr, "k": k, "n_fits": int(a.size),
        "opposition": float(opp.mean()),
        "opposition_ci": boot_opp,
        "median_beta_hat": float(np.median(b)),
        "median_beta_hat_ci": boot_beta,
        "median_alpha_hat": float(np.median(a)),
        "wrong_dominant_rate": float(picked_wrong_dominant(a, b).mean()),
    }


def _boot(values, rng, n: int = 2000, stat=np.mean) -> list:
    values = np.asarray(values, float)
    idx = rng.integers(len(values), size=(n, len(values)))
    draws = stat(values[idx], axis=1)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return [float(lo), float(hi)]


def mechanism_split(cos_target: float, snr: float, rng, k: int = 5,
                    n_cells: int = 250, n_draws: int = 300,
                    gate: float = 0.95) -> dict:
    """Separate the TWO mechanisms that move a beta = 0 floor off 0.5.

    They push in OPPOSITE directions, which is why the floor's direction is not
    a function of sign(cos) alone:

    'tracer_only'  noisy regressors, near-silent pair. Errors-in-variables:
                   the dominant tracer is attenuated and the shortfall leaks
                   onto the non-dominant one with the sign of cos. This BIASES
                   beta_hat, and it is the mechanism PILOT.md describes.
    'y_only'       exact regressors, noisy pair. Ordinary least squares makes
                   alpha_hat and beta_hat correlate with sign -cos. That does
                   NOT bias beta_hat -- it stays symmetric about zero -- but
                   once alpha_hat itself flips sign often enough, the
                   correlation shows up in the opposition rate, with the
                   OPPOSITE sign to the leakage.
    'both'         the real construction, and the sum of the two.

    Which one wins depends on the noise level, so the floor crosses 0.5 at an
    SNR that has to be measured rather than assumed.
    """
    out = {}
    for name, tracer, ypool_norm in (("tracer_only", True, 1e-9),
                                     ("y_only", False, 2.0 / snr),
                                     ("both", True, 2.0 / snr)):
        d1 = gaussian_pool(k, 4000, 2.0 / snr, rng)
        d2 = gaussian_pool(k, 4000, ypool_norm, rng)
        A, B = [], []
        for _ in range(n_cells):
            u, v = mean_zero_basis(k, cos_target, rng)
            a, b, ok = simulate_cell(u, v, 1.0, 0.0, d1, d2, rng,
                                     n_draws=n_draws, gate=gate,
                                     tracer_scale=1.0 if tracer else 0.0)
            A.append(a[ok])
            B.append(b[ok])
        a, b = np.concatenate(A), np.concatenate(B)
        out[name] = {
            "opposition": float(opposition(a, b).mean()),
            "median_beta_hat": float(np.median(b)),
            "median_alpha_hat": float(np.median(a)),
            "p_alpha_hat_negative": float(np.mean(a < 0)),
            "corr_alpha_beta": float(np.corrcoef(a, b)[0, 1]),
        }
    out["cos"] = cos_target
    out["snr"] = snr
    return out
