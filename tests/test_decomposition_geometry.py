"""The decomposition's geometry helpers, on inputs where the answer is known."""

from __future__ import annotations

import numpy as np
import pytest

from idcollapse.geometry import (
    decompose_with_residual,
    perpendicular_fraction,
    projection_coefficient,
)


def _mean_zero(rng, k):
    v = rng.normal(size=k)
    return v - v.mean()


def test_projection_coefficient_reads_shrinkage_not_angle():
    """The distinction the whole off-continuum question turned on: a HALVED
    copy of a vector is perfectly aligned with it (cosine 1) but has c = 0.5."""
    s = np.array([0.6, -0.2, -0.2, -0.2])
    assert projection_coefficient(s, s) == pytest.approx(1.0)
    assert projection_coefficient(0.5 * s, s) == pytest.approx(0.5)
    assert projection_coefficient(2.0 * s, s) == pytest.approx(2.0)


def test_projection_coefficient_undefined_on_zero_basis():
    assert np.isnan(projection_coefficient(np.ones(3), np.zeros(3)))


def test_perpendicular_fraction_endpoints():
    s = np.array([1.0, -1.0, 0.0])
    assert perpendicular_fraction(3.0 * s, s) == pytest.approx(0.0)
    assert perpendicular_fraction(np.array([1.0, 1.0, -2.0]), s) == pytest.approx(1.0)


def test_perpendicular_fraction_is_nan_for_a_zero_delta():
    """Two runs that agreed exactly have no direction. Scoring that as fully
    parallel would silently bias the depth-2 anisotropy comparison."""
    assert np.isnan(perpendicular_fraction(np.zeros(4), np.ones(4)))
    assert np.isnan(perpendicular_fraction(np.ones(4), np.zeros(4)))


def test_residual_is_identically_zero_at_k3():
    """THE trap. Mean-zero vectors at K=3 live in a 2-dimensional subspace, so
    two regressors span it exactly and the residual is zero whatever the model
    did. Any residual-fraction claim at K=3 is a claim about arithmetic."""
    rng = np.random.default_rng(0)
    for _ in range(25):
        u, v, t = (_mean_zero(rng, 3) for _ in range(3))
        got = decompose_with_residual(t, u, v)
        if got is None:
            continue
        assert got[2] == pytest.approx(0.0, abs=1e-12)


def test_residual_is_informative_at_k5():
    """At K >= 4 the two regressors no longer span the subspace, so a vector
    off their plane leaves a real residual."""
    rng = np.random.default_rng(1)
    u, v = _mean_zero(rng, 5), _mean_zero(rng, 5)
    off = _mean_zero(rng, 5)
    # Remove the in-plane part so `off` is genuinely orthogonal to span(u, v).
    A = np.column_stack([u, v])
    off = off - A @ np.linalg.lstsq(A, off, rcond=None)[0]
    a, b, rf = decompose_with_residual(u + v + off, u, v)
    assert a == pytest.approx(1.0, abs=1e-8)
    assert b == pytest.approx(1.0, abs=1e-8)
    expected = float(off @ off) / float((u + v + off) @ (u + v + off))
    assert rf == pytest.approx(expected, rel=1e-6)


def test_residual_zero_for_an_exact_combination():
    rng = np.random.default_rng(2)
    u, v = _mean_zero(rng, 6), _mean_zero(rng, 6)
    a, b, rf = decompose_with_residual(0.3 * u - 0.7 * v, u, v)
    assert (a, b) == pytest.approx((0.3, -0.7), abs=1e-8)
    assert rf == pytest.approx(0.0, abs=1e-12)


def test_collinear_basis_returns_none():
    rng = np.random.default_rng(3)
    u = _mean_zero(rng, 5)
    assert decompose_with_residual(u, u, u * 1.0001) is None
