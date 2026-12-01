"""Ground-truth sampling noise. An active confound, not a footnote.

A cell of n respondents yields an empirical p_hat, not the true p, so even a
perfect simulator scores nonzero TV against it. Uncorrected, this makes small
cells look artificially hard AND confounds every cross-depth comparison, since
deeper intersections have systematically smaller n.

The original shows this manufactures a spurious "counter-stereotypical penalty"
if left uncorrected -- their own raw data showed it before correction.

All accuracy statistics are referenced to a per-cell floor, never to zero.
"""

from __future__ import annotations

import numpy as np


def analytic_tv_floor(p: np.ndarray, n: int) -> float:
    """Expected TV of an n-sample empirical estimate from true p.

    TV is a sum of coordinatewise absolute deviations; each empirical frequency
    is a multinomial proportion, p_hat_i - p_i ~ N(0, p_i(1-p_i)/n); and
    E|Z| = sigma*sqrt(2/pi). Linearity of expectation -- no independence across
    options required -- gives:

        E[TV] ~= 0.5 * sqrt(2/(pi*n)) * sum_i sqrt(p_i(1-p_i))

    Scale check: a perfect simulator scores TV ~= 0.15 against an n=20 cell on
    a uniform four-option item, ~0.07 at n=100.

    Verified in the original against real split-halves (observed 1.01-1.02x
    predicted) and against multinomial simulation down to n=20 (within 0-4%,
    erring conservative -- where it's off it OVERSTATES the floor, so excess
    error is understated).
    """
    p = np.asarray(p, float)
    if n <= 0:
        raise ValueError("n must be positive")
    return 0.5 * np.sqrt(2.0 / (np.pi * n)) * float(np.sqrt(p * (1 - p)).sum())


def analytic_split_half_floor(p: np.ndarray, n: int) -> float:
    """Expected TV between two random halves of the same cell.

    Twice the single-estimate floor at full n: one sqrt(2) because each half has
    half the respondents, one because two noisy estimates are compared rather
    than one against truth.
    """
    return 2.0 * analytic_tv_floor(p, n)


def empirical_split_half(responses: np.ndarray,
                         weights: np.ndarray | None,
                         n_options: int,
                         rng: np.random.Generator,
                         n_repeats: int = 2) -> float:
    """Measure the floor directly by splitting respondents in half.

    Both halves estimate the same p, so their TV is pure sampling noise. This
    automatically absorbs weighting and panel-design effects that the closed
    form cannot see.

    Requires n >= 40 so each half clears the n >= 20 gate. That is exactly why
    the analytic form is also needed: it reaches the small cells where the
    empirical check cannot.
    """
    from .geometry import tv

    responses = np.asarray(responses)
    n = len(responses)
    if n < 40:
        raise ValueError(f"need n>=40 for split-half, got {n}")

    w = np.ones(n) if weights is None else np.asarray(weights, float)
    out = []
    for _ in range(n_repeats):
        idx = rng.permutation(n)
        a, b = idx[: n // 2], idx[n // 2:]
        pa = np.bincount(responses[a], weights=w[a], minlength=n_options)
        pb = np.bincount(responses[b], weights=w[b], minlength=n_options)
        out.append(tv(pa / pa.sum(), pb / pb.sum()))
    return float(np.mean(out))


def excess_error(observed_tv: float, floor: float) -> float:
    """Model error above what a perfect simulator would score on that cell.

    Absolute values do not decompose (E|a + noise| != |a| + E|noise|), so this
    subtraction is first-order and OVER-corrects where true error dominates the
    noise. Excess errors are therefore, if anything, understated. Say so in the
    paper.
    """
    return observed_tv - floor


def unbiased_sq_distinctiveness(p_group: np.ndarray, n_group: int,
                                p_pop: np.ndarray, n_pop: int) -> float:
    """Noise-corrected squared distance from the population.

    Use this rather than TV for any claim COMPARING DEPTHS, because cells shrink
    systematically with depth and residual noise would masquerade as growing
    distinctiveness. Squared Euclidean distance has an exactly decomposable
    expectation, so subtracting plug-in variance sums yields an estimator
    unbiased at every depth.

    Original finds real human subgroups go 0.0082 -> 0.0147 -> 0.0204 across
    depths 1-3: a 2.5x increase. Models show no such growth.
    """
    p_group, p_pop = np.asarray(p_group, float), np.asarray(p_pop, float)
    raw = float(np.sum((p_group - p_pop) ** 2))
    var_g = float(np.sum(p_group * (1 - p_group)) / n_group)
    var_p = float(np.sum(p_pop * (1 - p_pop)) / n_pop)
    return raw - var_g - var_p
