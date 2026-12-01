"""Section D: TV to the human cell as a function of R.

The two tests that make the result mean anything are the two readings, fed
data where the answer is known by construction: runs that are unbiased noise
around the human distribution must come back CONVERGES, and runs that sit at a
fixed offset from it must come back PRECISION WITHOUT ACCURACY with B equal to
that offset. A test that cannot distinguish those cannot support either verdict.

The rest are guards on the join and on the blocking. Every join, filter and
gate in this project needs a test that makes it fail, because the failure mode
is silence rather than an error: five separate guards here have fired on a key
that was not the key they meant.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import run_convergence_target as rct
from run_convergence import N_RUNS, disjoint_blocks

from idcollapse.geometry import tv


def build(human_p, run_fn, n_cells=60, n_stems=12, seed=0):
    """Synthetic matched cells. `run_fn(rng) -> one run's distribution.`"""
    rng = np.random.default_rng(seed)
    cells = {}
    for i in range(n_cells):
        stem = f"S{i % n_stems}"
        cells[(f"religion=L{i}", f"Q{i}")] = {
            "stem": stem,
            "runs": [run_fn(rng) for _ in range(N_RUNS)],
            "human": np.asarray(human_p, float),
            "n_eff": 200.0,
        }
    return cells


def multinomial_runs(p, n):
    def f(rng):
        return rng.multinomial(n, p).astype(float) / n
    return f


# --------------------------------------------------------------- the blocking

def test_blocks_partition_every_run_without_overlap():
    order = list(range(N_RUNS))
    for R in (1, 2, 3, 4, 6, 8, 12):
        blocks = disjoint_blocks(order, R)
        assert len(blocks) == N_RUNS // R
        assert all(len(b) == R for b in blocks)
        flat = [i for b in blocks for i in b]
        assert sorted(flat) == order, f"R={R} did not use all 24 runs exactly once"


def test_R1_is_exactly_the_mean_over_all_24_runs():
    """The strongest check that no run is silently dropped at any R.

    disjoint_PAIRS -- the model-vs-model helper -- drops the odd block, so at
    R=8 it would use 16 of 24 runs. This analysis must use all of them.
    """
    p = np.array([0.5, 0.3, 0.2])
    cells = build(p, multinomial_runs(p, 100), n_cells=5)
    tvs, _s, _f = rct.tv_to_human_at_R(cells, 1, np.random.default_rng(3))
    expected = [float(np.mean([tv(r, v["human"]) for r in v["runs"]]))
                for v in cells.values()]
    assert tvs == pytest.approx(expected)
    assert len(disjoint_blocks(list(range(N_RUNS)), 8)) == 3
    assert len(disjoint_blocks(list(range(N_RUNS)), 12)) == 2


# ------------------------------------------------------------- the 2 readings

def test_unbiased_runs_around_the_human_cell_come_back_CONVERGES():
    p = np.array([0.45, 0.35, 0.20])
    cells = build(p, multinomial_runs(p, 60), seed=1)
    res = rct.analyse(cells, 11, "unbiased")
    assert res["verdict"] == "CONVERGES"
    means = [v["mean_tv_to_human"] for v in res["by_R"].values()]
    assert means[-1] < means[0]
    # noise only, so the floor must be indistinguishable from zero
    assert res["B"] < 0.3 * means[0]
    # and the curve must fall at roughly the rate averaging buys
    assert -0.75 < res["slope_log_tv_on_log_R"] < -0.3


def test_fixed_offset_from_the_human_cell_comes_back_PRECISION_WITHOUT_ACCURACY():
    """Averaging cannot remove a constant, so TV must be flat and B must equal
    the planted offset. This is the reading the review predicts."""
    human = np.array([0.45, 0.35, 0.20])
    model = np.array([0.20, 0.30, 0.50])
    offset = tv(model, human)
    cells = build(human, multinomial_runs(model, 4000), seed=2)
    res = rct.analyse(cells, 12, "biased")
    assert res["verdict"] == "PRECISION WITHOUT ACCURACY"
    assert res["B"] == pytest.approx(offset, abs=0.02)
    assert res["B_ci"][0] <= offset <= res["B_ci"][1]
    assert abs(res["slope_log_tv_on_log_R"]) < 0.05


def test_a_completely_fixed_bias_still_reads_CONVERGES_so_B_is_what_carries_it():
    """The reason the pre-registered dichotomy needs a measured null.

    These runs sit at a FIXED TV = 0.25 from the human cell -- averaging cannot
    move that by construction. TV is convex and noise inflates it, so TV-to-
    human falls with R anyway, and with enough cells the fall clears the MDE and
    the pre-registered criterion says CONVERGES. Nothing converged. B recovers
    the offset, and the removable fraction is small: that is the pair the
    verdict has to be read as, and this test exists so nobody quotes the word
    CONVERGES on its own."""
    human = np.array([0.45, 0.35, 0.20])
    model = np.array([0.25, 0.30, 0.45])
    offset = tv(model, human)
    cells = build(human, multinomial_runs(model, 60), n_cells=120, seed=5)
    res = rct.analyse(cells, 13, "fixed bias, ordinary noise")
    assert res["verdict"] == "CONVERGES"
    assert res["delta_R1_minus_R12"] > res["mde"]
    assert res["B"] == pytest.approx(offset, abs=0.02)
    assert res["removable_fraction"] < 0.05


def test_B_below_the_human_floor_reads_REACHES_THE_TARGET():
    """The reading that can fail, in the direction that supports item 9.

    The runs average onto the human cell exactly, so B must land at or below
    what a sample of that size would itself score."""
    p = np.array([0.45, 0.35, 0.20])
    cells = build(p, multinomial_runs(p, 60), n_cells=120, seed=6)
    res = rct.analyse(cells, 15, "unbiased")
    assert res["target_verdict"].startswith("REACHES THE TARGET")
    assert res["B"] < res["mean_human_floor"] + res["B_minus_floor_mde"]


def test_B_above_the_human_floor_reads_DOES_NOT_REACH_THE_TARGET():
    """The same cells, the same noise, the same CONVERGES verdict -- but the
    run-mean sits at a fixed offset from the human cell. This is the pair that
    the section turns on: CONVERGES and DOES NOT REACH THE TARGET at once."""
    human = np.array([0.45, 0.35, 0.20])
    model = np.array([0.25, 0.30, 0.45])
    cells = build(human, multinomial_runs(model, 60), n_cells=120, seed=5)
    res = rct.analyse(cells, 13, "fixed bias")
    assert res["verdict"] == "CONVERGES"
    assert res["target_verdict"].startswith("DOES NOT REACH THE TARGET")
    assert res["B_minus_floor"] > res["B_minus_floor_mde"]


def test_the_floor_is_averaged_over_the_same_cells_as_the_TVs():
    """If the floor were a constant computed once over all cells, the bootstrap
    CI on B - floor would be the CI on B alone, and a cell set dominated by
    small human cells would be compared against the wrong benchmark."""
    human = np.array([0.45, 0.35, 0.20])
    cells = build(human, multinomial_runs(human, 60), n_cells=40, seed=7)
    # half the cells have a much smaller human sample, so the floor must move
    for i, v in enumerate(cells.values()):
        v["n_eff"] = 25.0 if i % 2 else 400.0
    tvs, stems, floors = rct.tv_to_human_at_R(cells, 1, np.random.default_rng(1))
    assert len(floors) == len(tvs) == len(stems)
    assert floors.min() < floors.max() / 2
    res = rct.analyse(cells, 17, "mixed n_eff")
    assert res["mean_human_floor"] == pytest.approx(float(floors.mean()))


# ---------------------------------------------------------------- the join

def test_match_refuses_a_collapsed_join():
    """If the human key format stops matching profile_key the join is empty,
    and an empty join must stop the script rather than produce a result on
    whatever survived."""
    p = np.array([0.5, 0.5])
    model = {("religion=Hindu", "Q1"): {"stem": "Q1", "runs": [p] * N_RUNS}}
    human = {("religion:Hindu", "Q1"): (p, 100.0)}     # colon, not equals
    with pytest.raises(AssertionError, match="key formats have diverged"):
        rct.match(model, human)


def test_match_refuses_a_partial_join_missing_dimensions(monkeypatch):
    """A join that keeps only some dimensions is the failure that has actually
    happened here five times, and it is silent. 300 religion-only cells pass
    the count guard and must still be rejected."""
    monkeypatch.setattr(rct, "MIN_MATCHED_CELLS", 10)
    p = np.array([0.5, 0.5])
    model = {(f"religion=L{i}", f"Q{i}"): {"stem": "S", "runs": [p] * N_RUNS}
             for i in range(20)}
    human = {k: (p, 100.0) for k in model}
    with pytest.raises(AssertionError, match="expected 6"):
        rct.match(model, human)


def test_match_drops_option_count_mismatches_instead_of_reshaping(monkeypatch):
    monkeypatch.setattr(rct, "MIN_MATCHED_CELLS", 1)
    monkeypatch.setattr(rct, "N_DIMENSIONS", 6)
    dims = ["religion", "caste_category", "zone", "education", "income", "gender"]
    p3 = np.array([0.4, 0.4, 0.2])
    model = {(f"{d}=L", "Q1"): {"stem": "Q1", "runs": [p3] * N_RUNS}
             for d in dims}
    model[("religion=L", "Q2")] = {"stem": "Q2", "runs": [p3] * N_RUNS}
    human = {k: (p3, 100.0) for k in model}
    human[("religion=L", "Q2")] = (np.array([0.5, 0.5]), 100.0)   # K mismatch
    cells, diag = rct.match(model, human)
    assert diag["dropped_k_mismatch"] == 1
    assert ("religion=L", "Q2") not in cells
    assert diag["matched"] == 6


def test_reproducibility_honours_the_drop_so_the_slope_ratio_is_like_for_like():
    """The paper divides the precision slope by the accuracy slope. The first
    version of `reproducibility` took no drop, so that ratio compared 780 cells
    against 702 and nobody would have seen it in the PDF."""
    p = np.array([0.45, 0.35, 0.20])
    cells = build(p, multinomial_runs(p, 60), n_cells=30, seed=9)
    keys = list(cells)
    dropped = tuple(k[1] for k in keys[:10])
    full = rct.reproducibility(cells, 21)
    l3 = rct.reproducibility(cells, 21, drop=dropped)
    assert full["n_cells"] == 30
    assert l3["n_cells"] == 20
