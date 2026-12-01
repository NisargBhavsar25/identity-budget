"""run_density_calibration's run-subset means, on input whose answer is known."""
from __future__ import annotations

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import run_density_calibration as dc  # noqa: E402


def _tables():
    # Run i of every cell is the one-hot-ish vector [i, 0, 0] (not normalised:
    # the test reads which runs were averaged, not a distribution).
    def runs(n):
        return np.array([[float(i), 0.0, 0.0] for i in range(n)])
    return {(0, "_pop", "Q1"): runs(6), (1, "a=x", "Q1"): runs(6),
            (1, "b=y", "Q1"): runs(3), (2, "a=x|b=y", "Q1"): runs(4)}


def test_subset_is_without_replacement_and_distinct_per_cell():
    groups = dc.group(_tables(), (0, 1))
    seen = set()
    for i in range(50):
        got = dc.subset_means(groups, 3, np.random.default_rng(i))
        assert set(got) == {(0, "_pop", "Q1"), (1, "a=x", "Q1"),
                            (1, "b=y", "Q1")}
        # three distinct runs of 0..2 can only average to 1
        assert got[(1, "b=y", "Q1")][0] == 1.0
        # three distinct runs of 0..5 average to between 1 and 4, in thirds
        v = got[(1, "a=x", "Q1")][0] * 3
        assert 3 <= v <= 12 and abs(v - round(v)) < 1e-12
        seen.add((got[(0, "_pop", "Q1")][0], got[(1, "a=x", "Q1")][0]))
    # cells draw independently: the two 6-run cells do not always agree
    assert any(a != b for a, b in seen)


def test_cell_with_too_few_runs_is_dropped():
    groups = dc.group(_tables(), (1,))
    got = dc.subset_means(groups, 4, np.random.default_rng(0))
    assert set(got) == {(1, "a=x", "Q1")}


def test_full_subset_is_the_mean():
    groups = dc.group(_tables(), (2,))
    got = dc.subset_means(groups, 4, np.random.default_rng(0))
    assert got[(2, "a=x|b=y", "Q1")][0] == 1.5


def test_split_shapes_match_build():
    pop, sing, pairs = dc.split({(0, "_pop", "Q1"): 1, (1, "a=x", "Q1"): 2,
                                 (2, "a=x|b=y", "Q1"): 3})
    assert pop == {"Q1": 1} and sing == {("a=x", "Q1"): 2}
    assert pairs == {("a=x|b=y", "Q1"): 3}
