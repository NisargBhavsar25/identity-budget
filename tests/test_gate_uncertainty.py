"""Intervals on the two gate statistics across the generation grid.

THE ONE CLAIM THIS FILE EXISTS FOR. `run_gate_uncertainty` says the separation's
two planted legs are bootstrapped on ONE shared stem resample, so their
correlation is carried rather than assumed away. That is a property of the code,
not of its docstring, and a reimplementation that drew a fresh resample per leg
would still return a plausible number -- a slightly different SE on a margin of
+0.003, which is exactly the size of thing nobody would notice by reading the
output. So it is driven: a recorded resample is injected and both legs are
checked to have seen the identical index set, and separately two identical legs
are required to return an interval of exactly zero width, which only a shared
resample can produce.

The rest is the usual: every pure function on input whose answer is known by
construction, the degenerate cluster count refused rather than reported as
infinite precision, and the committed artefact held against the two artefacts it
reconciles with so it cannot go stale in place.
"""
from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import run_gate_uncertainty as gu  # noqa: E402

ARTEFACT = ROOT / "results" / "pilot" / "gate_uncertainty.json"
FACTORIAL = ROOT / "results" / "pilot" / "generation_factorial.json"
GATE_INTERVALS = ROOT / "results" / "pilot" / "gate_intervals.json"


# --------------------------------------------------------------------------
# the shared resample: the claim the separation interval rests on
# --------------------------------------------------------------------------

def test_both_separation_legs_see_the_identical_stem_resample():
    """Inject one recorded resample; both legs must average over exactly it.

    The legs carry deliberately unrelated values, so a leg that had drawn its own
    index set would return a mean this test's hand arithmetic does not predict.
    """
    stems = ["A", "A", "B", "C"]
    leg_a = np.array([1.0, 2.0, 3.0, 4.0])
    leg_b = np.array([10.0, 20.0, 30.0, 40.0])
    # Two replicates, deliberately different: stem A twice then B, and C twice
    # then A. Both are legal cluster draws over ("A", "B", "C").
    injected = [np.array([0, 1, 0, 1, 2]), np.array([3, 3, 0, 1])]
    record: list = []
    got = gu.paired_leg_boot(stems, leg_a, leg_b, resamples=injected,
                             record=record)

    assert len(record) == 2, "each replicate must consume exactly one resample"
    for entry, want_sel in zip(record, injected, strict=True):
        sel = entry["sel"]
        np.testing.assert_array_equal(sel, want_sel)
        # The multiset each leg saw, read off the one index set they were given.
        assert entry["leg_a"] == pytest.approx(float(leg_a[want_sel].mean()))
        assert entry["leg_b"] == pytest.approx(float(leg_b[want_sel].mean()))
    # The expected per-replicate differences, by hand off those index sets.
    want_diffs = [np.mean([9.0, 18.0, 9.0, 18.0, 27.0]),
                  np.mean([36.0, 36.0, 9.0, 18.0])]
    assert got["point"] == pytest.approx(float((leg_b - leg_a).mean()))
    assert got["se"] == pytest.approx(float(np.std(want_diffs, ddof=1)))
    want_lo, want_hi = np.percentile(want_diffs, [2.5, 97.5])
    assert got["ci"] == pytest.approx([float(want_lo), float(want_hi)])
    # Difference-of-leg-means equals mean-of-differences ONLY on a shared
    # resample. Checked per replicate, which is where a per-leg draw would show.
    for entry, want in zip(record, want_diffs, strict=True):
        assert entry["leg_b"] - entry["leg_a"] == pytest.approx(want)


def test_identical_legs_give_a_zero_width_interval_only_a_shared_resample_can():
    """Two legs that are the same vector have a difference of exactly zero.

    On a shared resample every replicate's difference is 0, so the SE is 0 and
    the interval is [0, 0]. Under independent resampling the two leg means would
    differ in essentially every replicate and the SE would be positive -- so this
    is the same claim as the test above, asserted statistically rather than by
    injection, on 500 real draws.
    """
    rng = np.random.default_rng(0)
    stems = ["A"] * 7 + ["B"] * 5 + ["C"] * 9 + ["D"] * 3
    leg = list(np.random.default_rng(1).normal(size=len(stems)))
    got = gu.paired_leg_boot(stems, leg, leg, rng, n_boot=500)
    assert got["se"] == 0.0
    assert got["ci"] == [0.0, 0.0]
    assert got["point"] == 0.0
    assert got["n_stems"] == 4
    # The legs themselves are NOT degenerate -- each has real bootstrap spread,
    # so the zero width is the pairing and not an absence of variation.
    assert got["legs"]["beta_0"]["se"] > 0
    assert got["legs"]["beta_minus_half"]["se"] > 0
    assert got["correlation_between_legs"] == pytest.approx(1.0)
    assert got["se_if_legs_independent"] > 0
    assert got["_quadrature_is_optimistic"] is False


def test_leg_correlation_and_the_quadrature_it_replaces_are_both_reported():
    """Anti-correlated legs: the paired SE must EXCEED quadrature, and say so.

    This is the direction that matters. Quadrature on two leg SEs is the
    arithmetic the commissioning brief used, and it is only conservative when the
    legs are positively correlated. Built negatively correlated here, by
    construction, so the reported flag has to fire.
    """
    stems = [f"S{i}" for i in range(12)]
    base = np.linspace(-1.0, 1.0, 12)
    got = gu.paired_leg_boot(stems, base, -base, np.random.default_rng(3),
                             n_boot=2000)
    assert got["correlation_between_legs"] == pytest.approx(-1.0, abs=1e-9)
    assert got["se"] > got["se_if_legs_independent"]
    assert got["_quadrature_is_optimistic"] is True
    assert got["se_naive_over_se_paired"] < 1.0
    assert got["mde"] == pytest.approx(gu.MDE_MULTIPLIER * got["se"])


def test_a_single_stem_is_refused_not_returned_as_a_zero_width_interval():
    """One cluster resamples itself every replicate. That is not precision."""
    got = gu.paired_leg_boot(["A", "A", "A"], [1.0, 2.0, 3.0], [2.0, 4.0, 9.0],
                             np.random.default_rng(0), n_boot=100)
    assert got["degenerate_single_cluster"] is True
    assert got["ci"] is None
    assert got["se"] is None
    assert got["mde"] is None
    assert got["n_stems"] == 1
    assert "zero width" in got["_why"]
    # The point estimate is still correct -- what is withheld is the interval.
    assert got["point"] == pytest.approx(np.mean([1.0, 2.0, 6.0]))


def test_misaligned_legs_raise_rather_than_broadcast():
    with pytest.raises(ValueError):
        gu.paired_leg_boot(["A", "B"], [1.0, 2.0], [1.0, 2.0, 3.0],
                           np.random.default_rng(0), n_boot=10)


def test_paired_leg_boot_needs_an_rng_when_no_resample_is_injected():
    with pytest.raises(ValueError):
        gu.paired_leg_boot(["A", "B"], [1.0, 2.0], [3.0, 4.0], n_boot=10)


# --------------------------------------------------------------------------
# the cluster bootstrap resamples CLUSTERS
# --------------------------------------------------------------------------

def test_stem_resamples_draws_whole_clusters():
    """Rule 4: a stem's cells enter or leave together, never one by one.

    Three clusters are always drawn, so the row count is the sum of the three
    drawn clusters' sizes -- which varies, because they are drawn WITH
    replacement. What cannot vary is that each stem appears a whole number of
    times over, and that is the property being pinned.
    """
    stems = ["A", "A", "A", "B", "C", "C"]
    counts = {"A": 3, "B": 1, "C": 2}
    uniq, sel = gu.stem_resamples(stems, np.random.default_rng(7), 200)
    np.testing.assert_array_equal(uniq, np.array(["A", "B", "C"]))
    seen_lengths = set()
    for s in sel:
        got = np.asarray(stems)[s]
        drawn = 0
        for stem, size in counts.items():
            n = int((got == stem).sum())
            assert n % size == 0, (f"stem {stem} appeared {n} times, not a "
                                   f"multiple of its {size} cells")
            drawn += n // size
        assert drawn == 3, "exactly as many clusters are drawn as exist"
        assert len(s) == int(sum((got == st).sum() for st in counts))
        seen_lengths.add(len(s))
    assert len(seen_lengths) > 1, ("with replacement the row count must vary; a "
                                   "fixed length would mean rows, not clusters")


def test_stem_resamples_is_reproducible_from_a_seed():
    a = gu.stem_resamples(["A", "B", "C"], np.random.default_rng(11), 5)[1]
    b = gu.stem_resamples(["A", "B", "C"], np.random.default_rng(11), 5)[1]
    for x, y in zip(a, b, strict=True):
        np.testing.assert_array_equal(x, y)


# --------------------------------------------------------------------------
# the pooled pair SNR, and the floor it is built on
# --------------------------------------------------------------------------

def test_pooled_snr_point_on_an_input_whose_answer_is_arithmetic():
    # mean signal 4, mean noise 2 -> sqrt(4)/sqrt(2)
    assert gu.pooled_snr_point([3.0, 5.0], [1.0, 3.0]) == pytest.approx(
        2.0 / np.sqrt(2.0))


def test_pooled_snr_point_floors_the_pooled_mean_and_not_the_cells():
    """`run_depth2_snr.snr` floors the POOLED mean. Both halves pinned here."""
    # Pooled mean +1 although one cell is -3: a per-cell floor would give
    # sqrt(mean(0, 5))/sqrt(1) = 1.581, not sqrt(1) = 1.0.
    assert gu.pooled_snr_point([-3.0, 5.0], [1.0, 1.0]) == pytest.approx(1.0)
    # Pooled mean negative: floored to zero, so the statistic is zero.
    assert gu.pooled_snr_point([-3.0, 1.0], [1.0, 1.0]) == 0.0
    assert np.isnan(gu.pooled_snr_point([], []))


def test_pair_snr_cells_at_reproduces_the_pooled_statistic_it_decomposes():
    """Built so the per-cell values are hand-checkable, then pooled.

    g - pm = (0.2, -0.2) at K=2, so s @ s = 0.08; the noise term is
    vg/rg + vp/rp summed over options.
    """
    pair_in = {("A|B", "Q1"): (np.array([0.6, 0.4]),
                               np.array([0.04, 0.04]), 4)}
    pop_in = {"Q1": (np.array([0.4, 0.6]), np.array([0.02, 0.02]), 2)}
    keys, sig, noi = gu.pair_snr_cells_at(pair_in, pop_in)
    noise = 0.04 / 4 + 0.04 / 4 + 0.02 / 2 + 0.02 / 2
    assert keys == [("A|B", "Q1")]
    assert noi == [pytest.approx(noise)]
    assert sig == [pytest.approx(0.08 - noise)]
    assert gu.pooled_snr_point(sig, noi) == pytest.approx(
        np.sqrt(0.08 - noise) / np.sqrt(noise))


def test_pair_snr_cells_at_drops_cells_the_pooled_loop_would_drop():
    """No population baseline, or a length mismatch, is a dropped cell."""
    pair_in = {("A|B", "Q1"): (np.array([0.5, 0.5]), np.array([0.0, 0.0]), 1),
               ("A|B", "QX"): (np.array([0.5, 0.5]), np.array([0.0, 0.0]), 1),
               ("C|D", "Q1"): (np.array([0.3, 0.3, 0.4]),
                               np.array([0.0, 0.0, 0.0]), 1)}
    pop_in = {"Q1": (np.array([0.5, 0.5]), np.array([0.0, 0.0]), 1)}
    keys, _sig, _noi = gu.pair_snr_cells_at(pair_in, pop_in)
    assert keys == [("A|B", "Q1")], "QX has no baseline; C|D has the wrong K"


def test_pooled_floor_rate_counts_the_floor_when_the_floor_is_reachable():
    """Two clusters, one with a large negative signal: some resamples floor.

    The all-negative resample has probability 1/4 per replicate, so on 2000
    draws the rate must be near a quarter and the interval must be declared
    NOT well defined.
    """
    stems = ["A", "B"]
    got = gu.pooled_floor_rate(stems, [-5.0, 6.0], np.random.default_rng(5),
                               2000)
    assert got["floor_hits"] > 0
    assert got["interval_well_defined"] is False
    assert got["floor_rate"] == pytest.approx(0.25, abs=0.05)


def test_pooled_floor_rate_is_zero_when_every_cell_is_positive():
    got = gu.pooled_floor_rate(["A", "B", "C"], [1.0, 2.0, 3.0],
                               np.random.default_rng(5), 500)
    assert got == {**got, "floor_hits": 0, "floor_rate": 0.0,
                   "interval_well_defined": True}


def test_pooled_floor_rate_consumes_the_rng_exactly_as_the_interval_does():
    """The floor count must describe THAT interval's draws, not similar ones."""
    from run_gate_intervals import _stem_boot_pooled
    stems = ["A", "A", "B", "C", "C", "D"]
    sig = [0.4, -0.1, 0.9, -0.3, 0.5, 0.2]
    noi = [0.1, 0.1, 0.2, 0.1, 0.1, 0.3]
    b = _stem_boot_pooled(stems, sig, noi, np.random.default_rng(42), 300)
    # Same seed, same n: the resample sequence must be the one the CI came from.
    _u, sel_mine = gu.stem_resamples(stems, np.random.default_rng(42), 300)
    vals = [float(np.sqrt(max(float(np.asarray(sig)[s].mean()), 0.0))
                  / np.sqrt(float(np.asarray(noi)[s].mean())))
            for s in sel_mine]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    assert b["ci"][0] == pytest.approx(lo)
    assert b["ci"][1] == pytest.approx(hi)


# --------------------------------------------------------------------------
# margins, gate sides and the column list
# --------------------------------------------------------------------------

def test_gate_row_margin_and_side_on_known_intervals():
    clears = gu.gate_row(1.9, [1.6, 2.2], 1.5, se=0.15)
    assert clears["margin"] == pytest.approx(0.4)
    assert clears["label"] == "CLEARS"
    assert clears["side"] == "above"
    assert clears["interval_wholly_one_side"] is True
    assert clears["margin_established"] is True
    assert clears["mde"] == pytest.approx(gu.MDE_MULTIPLIER * 0.15)
    assert clears["margin_over_se"] == pytest.approx(0.4 / 0.15)

    fails = gu.gate_row(0.8, [0.6, 1.0], 1.5, se=0.1)
    assert fails["label"] == "FAILS"
    assert fails["side"] == "below"
    assert fails["interval_wholly_one_side"] is True

    border = gu.gate_row(1.5628, [1.2430, 1.8631], 1.5, se=0.1576)
    assert border["margin"] == pytest.approx(0.0628, abs=1e-9)
    assert border["label"] == "BORDERLINE"
    assert border["side"] is None
    assert border["interval_wholly_one_side"] is False
    assert border["margin_established"] is False


def test_gate_row_distinguishes_not_established_from_not_measured():
    """A missing interval is None, never False: they are different states."""
    none = gu.gate_row(1.5628, None, 1.5)
    assert none["margin_established"] is None
    assert none["interval_wholly_one_side"] is None
    assert none["side"] is None
    assert none["label"] is None
    assert none["ci"] is None
    assert none["mde"] is None


def test_gate_row_touching_the_gate_is_borderline_not_clearing():
    """An endpoint exactly on the threshold is not wholly on one side."""
    assert gu.gate_row(0.12, [0.10, 0.14], 0.10)["label"] == "BORDERLINE"
    assert gu.gate_row(0.12, [0.08, 0.10], 0.10)["label"] == "BORDERLINE"


def test_resolve_columns_fills_the_none_depth2_slot_with_the_committed_count():
    cols, keys = gu.resolve_columns(((1, 1), (1, None), (4, None), (24, None)),
                                    4)
    assert cols == [(1, 1), (1, 4), (4, 4), (24, 4)]
    assert keys == ["R=1,Rp=1", "R=1,Rp=4", "R=4,Rp=4", "R=24,Rp=4"]
    # A different committed count moves only the None slots.
    cols12, _k = gu.resolve_columns(((1, 1), (1, None)), 12)
    assert cols12 == [(1, 1), (1, 12)]


def test_the_column_list_is_the_paper_tables_one_and_not_a_second_copy():
    """Read from GRID_COLUMNS, as the brief requires. Pinned both ways."""
    from build_paper_tables import GENERATION_ARM, GRID_COLUMNS
    raw, arm, how = gu.read_grid_columns()
    assert raw == [tuple(c) for c in GRID_COLUMNS]
    assert arm == GENERATION_ARM
    assert how == "imported"
    src = (ROOT / "scripts" / "build_paper_tables.py").read_text()
    assert "GRID_COLUMNS" in src


def test_cheapest_established_orders_by_total_generations():
    cols = {
        "R=4,Rp=4": {"r_depth01": 4, "r_depth2": 4,
                     "pair_snr": {"side": "above"},
                     "separation": {"side": "above"}},
        "R=24,Rp=4": {"r_depth01": 24, "r_depth2": 4,
                      "pair_snr": {"side": "above"},
                      "separation": {"side": "above"}},
        "R=1,Rp=1": {"r_depth01": 1, "r_depth2": 1,
                     "pair_snr": {"side": "above"},
                     "separation": {"side": None}},
    }
    assert gu.cheapest_established(cols)["cell"] == "R=4,Rp=4"
    # One statistic short of clearing is not a clearing cell.
    one_short = {k: v for k, v in cols.items() if k == "R=1,Rp=1"}
    assert gu.cheapest_established(one_short)["cell"] is None
    # A withheld interval (None side) never counts as clearing.
    withheld = {"R=1,Rp=1": {"r_depth01": 1, "r_depth2": 1,
                             "pair_snr": {"side": None},
                             "separation": {"side": "above"}}}
    assert gu.cheapest_established(withheld)["cell"] is None


# --------------------------------------------------------------------------
# the committed artefact, held against the two it reconciles with
# --------------------------------------------------------------------------

@pytest.mark.skipif(not ARTEFACT.exists(), reason="artefact not yet written")
def test_the_artefact_covers_exactly_the_paper_tables_columns():
    doc = json.loads(ARTEFACT.read_text())
    raw, arm, _how = gu.read_grid_columns()
    fac = json.loads(FACTORIAL.read_text())["arms"][arm]
    _cols, keys = gu.resolve_columns(raw, int(fac["_run_basis"]["depth2"]))
    assert list(doc["columns"]) == keys
    assert doc["_column_source"]["keys"] == keys
    assert doc["_arm_key"] == arm


@pytest.mark.skipif(not ARTEFACT.exists(), reason="artefact not yet written")
def test_every_artefact_point_is_the_committed_grid_point():
    """Requirement 1, as a guard and not as a run-time print.

    If the factorial is ever regenerated and a point moves, these intervals are
    intervals on a statistic the paper no longer reports, and that has to fail
    here rather than be noticed by reading.
    """
    doc = json.loads(ARTEFACT.read_text())
    grid = json.loads(FACTORIAL.read_text())["arms"][doc["_arm_key"]]["grid"]
    for tag, col in doc["columns"].items():
        want = grid[tag]
        assert col["r_depth01"] == want["r_depth01"]
        assert col["r_depth2"] == want["r_depth2"]
        assert col["pair_snr"]["point"] == pytest.approx(
            want["pair_snr"]["snr"], abs=1e-12)
        assert col["separation"]["point"] == pytest.approx(
            want["separation"]["separation"], abs=1e-12)
        assert col["committed_gate_verdict"] == want["gate_verdict"]


@pytest.mark.skipif(not ARTEFACT.exists(), reason="artefact not yet written")
def test_the_committed_column_reproduces_gate_intervals_exactly():
    """The free correctness check, recorded rather than claimed.

    The top grid column IS this arm's committed basis, so gate_intervals.json
    already holds both of its intervals. If they are not reproduced, no cheaper
    column's interval can be compared with a committed value.
    """
    doc = json.loads(ARTEFACT.read_text())
    check = doc["committed_basis_check"]
    assert check["reproduces_committed_intervals"] is True
    gi = json.loads(GATE_INTERVALS.read_text())
    top = doc["columns"][check["_top_column"]]
    for name in ("pair_snr", "separation"):
        assert check[name]["max_abs_delta"] < 1e-12
        assert top[name]["point"] == pytest.approx(float(gi[name]["point"]),
                                                   abs=1e-12)
        assert top[name]["se"] == pytest.approx(float(gi[name]["se"]),
                                                abs=1e-12)
        assert top[name]["label"] == gi[name]["label"]


@pytest.mark.skipif(not ARTEFACT.exists(), reason="artefact not yet written")
def test_every_interval_carries_an_mde_and_a_side_of_gate_verdict():
    """Rule 7 beside every null, and the boolean the paper's claim turns on."""
    doc = json.loads(ARTEFACT.read_text())
    for tag, col in doc["columns"].items():
        for name in ("pair_snr", "separation"):
            row = col[name]
            assert row["gate"] == doc["_gates"][name]
            assert row["margin"] == pytest.approx(row["point"] - row["gate"])
            assert "interval_wholly_one_side" in row
            if row["ci"] is None:
                assert row["margin_established"] is None
                assert "_withheld" in row or "_why" in row
            else:
                assert row["mde"] == pytest.approx(
                    doc["_mde_multiplier"] * row["se"])
                assert row["margin_established"] == (
                    row["ci"][0] > row["gate"] or row["ci"][1] < row["gate"])
        assert col["gate_decision_established"] == bool(
            col["pair_snr"]["interval_wholly_one_side"]
            and col["separation"]["interval_wholly_one_side"])
        assert tag in doc["minimum_detectable_effect"]["by_column"]


@pytest.mark.skipif(not ARTEFACT.exists(), reason="artefact not yet written")
def test_the_separation_leg_correlation_is_reported_against_quadrature():
    """The arithmetic the brief used, and the measurement that replaces it."""
    doc = json.loads(ARTEFACT.read_text())
    grid = json.loads(FACTORIAL.read_text())["arms"][doc["_arm_key"]]["grid"]
    for tag, col in doc["columns"].items():
        sep = col["separation"]
        assert -1.0 <= sep["correlation_between_legs"] <= 1.0
        assert sep["se_paired"] == pytest.approx(sep["se"])
        # The quadrature figure must be the one a reader would compute from the
        # committed leg SEs, so the comparison is against the published numbers.
        want = np.hypot(grid[tag]["separation"]["beta_0"]["se"],
                        grid[tag]["separation"]["beta_minus_half"]["se"])
        assert sep["se_quadrature_of_committed_leg_ses"] == pytest.approx(want)
        for leg in ("beta_0", "beta_minus_half"):
            assert sep["legs"][leg]["point"] == pytest.approx(
                grid[tag]["separation"][leg]["point"], abs=1e-12)


@pytest.mark.skipif(not ARTEFACT.exists(), reason="artefact not yet written")
def test_the_artefact_does_not_re_decide_the_gate():
    """It discloses precision. The pre-registered cheapest cell is untouched."""
    doc = json.loads(ARTEFACT.read_text())
    fac = json.loads(FACTORIAL.read_text())["arms"][doc["_arm_key"]]
    assert doc["committed_cheapest_gate_clearing_cell"] == fac[
        "cheapest_gate_clearing_cell"]
    assert "DISCLOSE PRECISION" in doc["_not_a_new_gate"]
    assert doc["cheapest_cell_with_both_intervals_clearing"]["cell"] in (
        None, *doc["columns"])
