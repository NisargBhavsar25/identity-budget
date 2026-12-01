"""The t-based companion interval, on inputs whose answer is known."""
from __future__ import annotations

import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))

from run_interval_checks import t_interval  # noqa: E402


def test_t_interval_uses_clusters_minus_one_degrees_of_freedom():
    # t(0.975, 21) = 2.079614 (tables), so 22 stems and SE 0.1 give +/- 0.2079614
    lo, hi = t_interval(1.0, 0.1, 22)
    assert np.isclose(hi - 1.0, 0.2079614, atol=1e-6)
    assert np.isclose(1.0 - lo, hi - 1.0)


def test_t_interval_tends_to_normal_with_many_clusters():
    lo, hi = t_interval(0.0, 1.0, 100_000)
    assert np.isclose(hi, 1.959964, atol=1e-4) and np.isclose(lo, -hi)
