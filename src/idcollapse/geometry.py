"""Difference vectors and distances in per-question response space.

Every operation here lives inside ONE question's response simplex. A question
with K options defines a K-dimensional space; no comparison ever crosses
questions. Difference vectors sum to zero, so they live in the (K-1)-dim
mean-zero subspace.

Two kinds of difference vector, following Rennard & Xypolopoulos:

    steering  s_g = p_g - p_pop      (how identity moves a distribution)
    bias      e_g = p_hat_g - p_g    (how far simulation sits from reality)

Composition is a claim about DIRECTION -> scored by cosine.
Attenuation is a claim about MAGNITUDE -> scored by norm ratios.
Keep them separate.
"""

from __future__ import annotations

import numpy as np

EPS = 1e-12


def normalise(counts: np.ndarray) -> np.ndarray:
    """Counts -> distribution. Raises on all-zero input rather than guessing."""
    counts = np.asarray(counts, dtype=float)
    total = counts.sum()
    if total <= 0:
        raise ValueError("cannot normalise all-zero or negative counts")
    return counts / total


def tv(p: np.ndarray, q: np.ndarray) -> float:
    """Total variation distance: share of respondents who'd have to change."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    if p.shape != q.shape:
        raise ValueError(f"shape mismatch: {p.shape} vs {q.shape}")
    return 0.5 * float(np.abs(p - q).sum())


def steering(p_group: np.ndarray, p_pop: np.ndarray) -> np.ndarray:
    return np.asarray(p_group, float) - np.asarray(p_pop, float)


def bias(p_sim: np.ndarray, p_real: np.ndarray) -> np.ndarray:
    return np.asarray(p_sim, float) - np.asarray(p_real, float)


def cosine(u: np.ndarray, v: np.ndarray) -> float:
    """Cosine similarity. Returns nan for a zero vector rather than 0.0 --
    a zero vector has no direction and must not silently win a contest."""
    u, v = np.asarray(u, float), np.asarray(v, float)
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu < EPS or nv < EPS:
        return float("nan")
    return float(np.dot(u, v) / (nu * nv))


def is_degenerate(k: int) -> bool:
    """With K=2 every difference vector lies on a single line and cosines are
    +/-1, so the contest is uninformative. Flag, don't silently include."""
    return k <= 2


def decompose(t: np.ndarray, u: np.ndarray, v: np.ndarray,
              collinearity_gate: float = 0.95) -> tuple[float, float] | None:
    """Least-squares t ~ alpha*u + beta*v.

    Perfect composition is (1, 1). Pure collapse is (1, 0) or (0, 1).
    The 'identity budget' is alpha + beta: humans ~1.83, models ~1.0.

    Returns None when the basis is near-collinear and coefficients are
    unidentifiable. Do NOT silently return a fit in that regime.
    """
    u, v, t = np.asarray(u, float), np.asarray(v, float), np.asarray(t, float)
    c = cosine(u, v)
    if not np.isfinite(c) or abs(c) > collinearity_gate:
        return None
    A = np.column_stack([u, v])
    coef, *_ = np.linalg.lstsq(A, t, rcond=None)
    return float(coef[0]), float(coef[1])


def dominant_share(alpha: float, beta: float) -> float:
    """max(a,b)/(a+b). Distinguishes lopsided collapse from even attenuation.
    Original reports median 0.88 for models -- mass near the collapse endpoints,
    not midway."""
    denom = alpha + beta
    if abs(denom) < EPS:
        return float("nan")
    return max(abs(alpha), abs(beta)) / abs(denom)


def projection_coefficient(t: np.ndarray, basis: np.ndarray) -> float:
    """c = <t, basis> / ||basis||^2.

    How much of `basis` the vector `t` contains, in units of `basis` itself.
    Pure collapse onto that basis vector gives c = 1; c well below 1 means the
    realised vector is a SHRUNKEN copy, not a noisy one.

    Distinct from cosine, which normalises away exactly the magnitude this is
    asking about. Report both or neither.
    """
    t, basis = np.asarray(t, float), np.asarray(basis, float)
    nb = float(basis @ basis)
    return float(t @ basis) / nb if nb > EPS else float("nan")


def perpendicular_fraction(d: np.ndarray, s: np.ndarray) -> float:
    """Share of d's length lying perpendicular to the direction of s.

    Cosine responds only to the perpendicular component, so this is the
    quantity that decides whether noise pushes a contest off its tracer. Returns
    nan when either vector has no direction -- two runs that agreed exactly
    produce a zero delta, and scoring that as "fully parallel" would be a lie.
    """
    d, s = np.asarray(d, float), np.asarray(s, float)
    nd, ns = float(np.linalg.norm(d)), float(np.linalg.norm(s))
    if nd < EPS or ns < EPS:
        return float("nan")
    par = float(d @ s) / ns
    return float(np.sqrt(max(nd ** 2 - par ** 2, 0.0)) / nd)


def decompose_with_residual(t: np.ndarray, u: np.ndarray, v: np.ndarray,
                            collinearity_gate: float = 0.95):
    """decompose(), plus the share of ||t||^2 the fit fails to explain.

    Returns (alpha, beta, residual_fraction), or None on a near-collinear basis.

    CAUTION, and it is not a footnote: difference vectors are mean-zero, so they
    live in a (K-1)-dimensional subspace. At K=3 that subspace is
    2-dimensional and TWO regressors span it exactly -- the residual is
    identically zero however the model behaves. The residual fraction carries
    information only for K >= 4.
    """
    coef = decompose(t, u, v, collinearity_gate=collinearity_gate)
    if coef is None:
        return None
    a, b = coef
    t, u, v = np.asarray(t, float), np.asarray(u, float), np.asarray(v, float)
    nt2 = float(t @ t)
    if nt2 <= EPS:
        return None
    r = t - (a * u + b * v)
    return a, b, float(r @ r) / nt2
