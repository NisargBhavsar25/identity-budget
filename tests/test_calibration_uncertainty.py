"""Unit tests for the propagated de-attenuated intervals (requested change 10).

The calibration machinery is exactly the kind of code that silently returns
plausible wrong numbers, so every piece that carries a number is tested on
synthetic input where the answer is known by construction. Four of these are
load-bearing:

  * `test_noise_free_calibration_reproduces_the_fixed_line_exactly` -- with the
    calibration held noise-free, the propagated arm must return the fixed-line
    arm BIT-FOR-BIT. If it does not, the difference between the two arms is an
    artefact of the machinery rather than the line's error, and the whole run
    means nothing.
  * `test_a_noisy_slope_strictly_widens_every_interval` -- the other direction,
    with a deliberately noisy slope.
  * `test_fixed_arm_is_the_committed_stem_boot` -- the fixed arm is not merely
    similar to `run_collapse_floor.stem_boot`, it is the same draws and the same
    numbers, so the comparison is against the estimator the paper reports.
  * `test_one_stem_draw_serves_both_legs_in_every_replicate` -- the design claim,
    recomputed by hand against a parallel generator rather than asserted.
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

from run_calibration_uncertainty import (MULTIPLE_ALERTS, SIDES,
                                         SLOPE_DANGER_FRACTION, STATISTICS,
                                         anchor_partials, boot_rng,
                                         deattenuated_median, delta_method_se,
                                         in_mdes, invert, joint_bootstrap,
                                         line_from_anchors, median_over, select,
                                         stem_index, summarise, tail_behaviour,
                                         width_ratio)
from run_collapse_floor import MDE_MULTIPLIER, stem_boot
from run_deattenuated_gap import BASIS, PLANTED
from run_deattenuated_gap import DEFAULT_OUT as PAIRED
from run_planted_additive import two_point_calibration

ARTEFACT = ROOT / "results/pilot/calibration_uncertainty.json"


# --------------------------------------------------------------------------
# the pure pieces, on input whose answer is known by construction
# --------------------------------------------------------------------------

def test_invert_undoes_the_line_it_was_given():
    """recovered = slope * truth + intercept, so invert(recovered) is truth."""
    slope, intercept = 0.8641, 0.0559
    truth = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0])
    assert invert(slope * truth + intercept, slope, intercept) == pytest.approx(truth)


def test_invert_commutes_with_row_selection_bit_for_bit():
    """Inverting then indexing gives the IDENTICAL doubles as indexing then
    inverting.

    `run_deattenuated_gap` inverts cell by cell and then bootstraps the median;
    the fixed arm here inverts the drawn rows instead. The two are the same
    estimator only if this holds exactly, and `pytest.approx` would not be enough
    to justify claiming a bit-for-bit reproduction downstream.
    """
    rng = np.random.default_rng(0)
    v = rng.normal(1.0, 0.5, 500)
    sel = rng.integers(0, 500, 700)
    assert np.array_equal(invert(v, 0.8641, 0.0559)[sel],
                          invert(v[sel], 0.8641, 0.0559))


def test_line_from_anchors_is_the_committed_two_point_arithmetic():
    """A perfectly unattenuated pipeline has slope 1 and intercept 0."""
    assert line_from_anchors(1.0, 2.0) == pytest.approx((1.0, 0.0))
    for col, add in ((0.92, 1.784), (0.5, 0.75), (-0.1, 0.4)):
        line = two_point_calibration(col, add)
        assert line_from_anchors(col, add) == (line["slope"], line["intercept"])


def test_line_passes_through_both_planted_anchors():
    """slope * 1 + intercept is the collapse anchor, and * 2 the additive one."""
    col, add = 0.9199801073619768, 1.7840447101912391
    slope, intercept = line_from_anchors(col, add)
    assert slope * 1.0 + intercept == pytest.approx(col)
    assert slope * 2.0 + intercept == pytest.approx(add)


def test_committed_line_is_exactly_what_the_committed_anchors_give():
    """The line this script resamples IS the line the paper inverts.

    Reads both committed artefacts and refits. Not a tolerance: the committed
    `_calibration` block was produced by this same arithmetic on these same two
    anchors, so any difference at all means one of them has moved.
    """
    planted = json.loads(PLANTED.read_text())["results"][BASIS]
    cal = json.loads(pathlib.Path(PAIRED).read_text())["_calibration"]
    for side in SIDES:
        slope, intercept = line_from_anchors(planted["collapse"][side]["point"],
                                             planted["additive"][side]["point"])
        assert slope == cal[side]["slope"]
        assert intercept == cal[side]["intercept"]


def test_stem_index_clusters_exactly_as_stem_boot_does():
    stems = np.array(["b", "a", "b", "c", "a", "b"])
    uniq, idx = stem_index(stems)
    assert list(uniq) == ["a", "b", "c"]          # np.unique ordering
    assert list(idx["a"]) == [1, 4]
    assert list(idx["b"]) == [0, 2, 5]
    assert list(idx["c"]) == [3]


def test_select_concatenates_in_drawn_order_with_repeats():
    _uniq, idx = stem_index(np.array(["a", "a", "b"]))
    assert list(select(idx, ["b", "a", "b"])) == [2, 0, 1, 2]


def test_median_over_is_the_median_of_the_drawn_rows():
    stems = np.array(["a", "a", "b", "b"])
    values = np.array([1.0, 3.0, 10.0, 30.0])
    _uniq, idx = stem_index(stems)
    assert median_over(values, idx, ["a"]) == 2.0
    assert median_over(values, idx, ["a", "a"]) == 2.0
    assert median_over(values, idx, ["a", "b"]) == 6.5


def test_deattenuated_median_on_one_cell_is_the_closed_form():
    """true = (v - intercept)/slope with slope = add - col, intercept = 2col - add."""
    col, add, v = 0.92, 1.784, 0.9212
    assert deattenuated_median(np.array([v]), col, add) == pytest.approx(
        (v - (2 * col - add)) / (add - col))


def test_summarise_is_the_papers_own_interval_basis():
    samples = np.arange(0.0, 1000.0)
    got = summarise(samples, point=500.0)
    lo, hi = np.percentile(samples, [2.5, 97.5])
    assert got["ci"] == [float(lo), float(hi)]
    assert got["se"] == pytest.approx(float(np.std(samples, ddof=1)))
    assert got["mde"] == pytest.approx(MDE_MULTIPLIER * got["se"])
    assert got["width"] == pytest.approx(hi - lo)
    assert got["point"] == 500.0                 # not re-centred on the bootstrap
    assert got["boot_median"] == pytest.approx(499.5)
    assert got["boot_bias"] == pytest.approx(-0.5)
    assert got["n_boot"] == 1000
    assert got["excludes_zero"] is True          # 2.5th percentile is 24.975


def test_summarise_flags_an_interval_that_excludes_zero_either_way():
    assert summarise(np.linspace(1.0, 2.0, 100), 1.5)["excludes_zero"] is True
    assert summarise(np.linspace(-2.0, -1.0, 100), -1.5)["excludes_zero"] is True
    assert summarise(np.linspace(-1.0, 1.0, 100), 0.0)["excludes_zero"] is False


def test_summarise_on_a_degenerate_sample_returns_a_zero_width_interval():
    """A constant bootstrap sample must report width 0, not a quiet interval.

    This is the shape a single-stem input takes: every resample is the same
    resample, so the interval is a point. Reporting it as zero-width is what
    makes it visible rather than plausible.
    """
    got = summarise(np.full(50, 1.25), 1.25)
    assert got["ci"] == [1.25, 1.25]
    assert got["width"] == 0.0
    # np.std over a constant array cancels to a few times 1e-16 rather than
    # to a clean zero, so the claim is "no resolution", not "the bit 0.0".
    assert got["se"] == pytest.approx(0.0, abs=1e-12)
    assert got["mde"] == pytest.approx(0.0, abs=1e-12)


def test_in_mdes_and_width_ratio_are_the_quoted_arithmetic():
    assert in_mdes(0.9858, 0.2717) == pytest.approx(0.9858 / 0.2717)
    assert in_mdes(-0.5, 0.25) == pytest.approx(2.0)
    assert in_mdes(1.0, 0.0) is None
    assert width_ratio({"width": 0.2}, {"width": 0.3}) == pytest.approx(1.5)
    assert width_ratio({"width": 0.0}, {"width": 0.3}) is None


def test_delta_method_se_is_quadrature_over_the_anchors():
    partials = {"d_collapse": -2.0, "d_additive": 0.5}
    ses = {"d_collapse": 0.01, "d_additive": 0.04}
    assert delta_method_se(0.05, partials, ses) == pytest.approx(
        np.sqrt(0.05 ** 2 + (2.0 * 0.01) ** 2 + (0.5 * 0.04) ** 2))
    assert delta_method_se(0.05, {"d_collapse": 0.0}, {"d_collapse": 1.0}) == \
        pytest.approx(0.05)


def test_anchor_partials_match_the_analytic_derivatives():
    """Finite differences of the one-cell closed form, against calculus."""
    col, add, v = 0.92, 1.784, 0.9212
    measured = {"model": np.array([v])}
    got = anchor_partials(measured, {"model": (col, add)})["model"]
    denom = (add - col) ** 2
    num = v - 2 * col + add
    assert got["d_collapse"] == pytest.approx(
        (-2 * (add - col) + num) / denom, rel=1e-5)
    assert got["d_additive"] == pytest.approx(
        ((add - col) - num) / denom, rel=1e-5, abs=1e-8)


def test_anchor_partials_vanish_on_the_anchor_the_measurement_sits_on():
    """A measured budget equal to the collapse anchor is blind to the additive
    one, and vice versa.

    Known by construction: at v = col the de-attenuated value is exactly 1, for
    ANY additive anchor, so the additive partial is zero there. This is why the
    artefact reports the two anchors separately instead of one pooled
    calibration error.
    """
    col, add = 0.92, 1.784
    at_collapse = anchor_partials({"s": np.array([col])}, {"s": (col, add)})["s"]
    at_additive = anchor_partials({"s": np.array([add])}, {"s": (col, add)})["s"]
    assert at_collapse["d_additive"] == pytest.approx(0.0, abs=1e-6)
    assert abs(at_collapse["d_collapse"]) > 1.0
    assert at_additive["d_collapse"] == pytest.approx(0.0, abs=1e-6)
    assert abs(at_additive["d_additive"]) > 1.0


def test_tail_behaviour_reports_a_slope_that_reaches_zero():
    """A slope distribution straddling zero must be flagged, not trimmed."""
    slopes = np.linspace(-0.2, 1.0, 1001)
    got = tail_behaviour(slopes, fitted_slope=0.4)
    assert got["n_nonpositive"] > 0
    assert got["n_below_danger_threshold"] > 0
    assert got["danger_threshold"] == pytest.approx(SLOPE_DANGER_FRACTION * 0.4)
    assert got["min"] == pytest.approx(-0.2)
    assert got["min_abs"] == pytest.approx(0.0, abs=1e-3)
    assert abs(got["sds_from_zero"]) < 3.0


def test_tail_behaviour_clears_a_slope_far_from_zero():
    rng = np.random.default_rng(7)
    slopes = 0.864 + 0.026 * rng.standard_normal(5000)
    got = tail_behaviour(slopes, fitted_slope=0.864)
    assert got["n_nonpositive"] == 0
    assert got["n_below_danger_threshold"] == 0
    assert got["sds_from_zero"] > 20.0


def test_boot_rng_is_derived_from_the_config_seed_not_equal_to_it():
    """The joint bootstrap must not share a stream with the reproduction legs."""
    a = boot_rng(20260916).integers(0, 2 ** 32, 5)
    b = boot_rng(20260916).integers(0, 2 ** 32, 5)
    direct = np.random.default_rng(20260916).integers(0, 2 ** 32, 5)
    assert np.array_equal(a, b)                        # deterministic
    assert not np.array_equal(a, direct)               # and derived, not reused
    assert not np.array_equal(a, boot_rng(20260917).integers(0, 2 ** 32, 5))


def test_no_seed_literal_is_inlined_in_the_script():
    """Seeds live in configs/, never inline (CLAUDE.md working conventions)."""
    cfg_seed = "20260916"
    src = (ROOT / "scripts/run_calibration_uncertainty.py").read_text()
    assert cfg_seed not in src


def test_reported_statistics_and_sides_are_the_three_the_review_asked_for():
    assert STATISTICS == ("model_budget", "human_budget", "gap")
    assert SIDES == ("model", "human")
    assert MULTIPLE_ALERTS == (3.0, 2.0)


# --------------------------------------------------------------------------
# the joint bootstrap, on synthetic worlds
# --------------------------------------------------------------------------

N_STEMS, PER_STEM = 10, 6


def _world(anchor_spread=0.0, collapse_spread=None, seed=11):
    """A synthetic instrument with a known calibration.

    Every stem gets `PER_STEM` cells. The replay gives stem i a collapse anchor
    of 0.9 + collapse_spread * c_i and an additive anchor of
    1.8 + anchor_spread * a_i, with c and a swept in OPPOSITE directions so the
    resampled slope moves rather than translating. `anchor_spread=0` is a
    noise-free calibration -- the median anchors are 0.9 and 1.8 under EVERY stem
    resample, the refitted line is the fixed line exactly, and the propagated arm
    has nothing to add.

    The measured budgets sit AWAY from both anchors on purpose. A measurement
    sitting on top of one anchor is insensitive to the other (see
    `test_anchor_partials_vanish_on_the_anchor_the_measurement_sits_on`), so a
    world built that way would be a weak test of widening -- which is exactly
    what the real data turns out to look like, and why the artefact reports the
    two anchors' contributions separately.
    """
    rng = np.random.default_rng(seed)
    stems = np.array([f"S{i:02d}" for i in range(N_STEMS)
                      for _ in range(PER_STEM)])
    measured = {"model": 1.35 + 0.10 * rng.standard_normal(stems.size),
                "human": 1.50 + 0.12 * rng.standard_normal(stems.size)}

    if collapse_spread is None:
        collapse_spread = anchor_spread
    off_c = np.linspace(-1.0, 1.0, N_STEMS)
    off_a = -off_c

    def per_cell(base, spread, off):
        return np.array([base + spread * off[i]
                         for i in range(N_STEMS) for _ in range(PER_STEM)])

    replay, anchors = {}, {}
    for side in SIDES:
        replay[("collapse", side)] = (stems.copy(),
                                      per_cell(0.9, collapse_spread, off_c))
        replay[("additive", side)] = (stems.copy(),
                                      per_cell(1.8, anchor_spread, off_a))
        anchors[side] = (0.9, 1.8)
    lines = {side: line_from_anchors(*anchors[side]) for side in SIDES}
    return stems, measured, replay, lines


def test_noise_free_calibration_reproduces_the_fixed_line_exactly():
    """THE load-bearing test. A calibration with no stem-to-stem variation must
    leave the propagated arm BIT-IDENTICAL to the fixed arm.

    Both arms are computed inside the same replicate from the same stem draw, so
    when the refitted line equals the fixed line the two arms are the same
    arithmetic on the same rows. Anything less than exact equality here means the
    widening this run reports is partly machinery and not the line's error.
    """
    stems, measured, replay, lines = _world(anchor_spread=0.0)
    seed = 4242
    fixed = joint_bootstrap(stems, measured, replay, lines,
                            np.random.default_rng(seed), 300, propagate=False)
    prop = joint_bootstrap(stems, measured, replay, lines,
                           np.random.default_rng(seed), 300, propagate=True)
    for stat in STATISTICS:
        assert np.array_equal(fixed[stat], prop[stat]), stat
        f, p = summarise(fixed[stat], 0.0), summarise(prop[stat], 0.0)
        assert f["ci"] == p["ci"]
        assert f["se"] == p["se"]
        assert f["width"] == p["width"]
    for side in SIDES:
        assert np.all(prop[f"slope_{side}"] == lines[side][0])
        assert np.all(prop[f"intercept_{side}"] == lines[side][1])


def test_a_noisy_slope_strictly_widens_every_interval():
    """The other direction: a calibration whose additive anchor swings by stem
    must widen all three intervals, strictly.
    """
    stems, measured, replay, lines = _world(anchor_spread=0.30)
    seed = 909
    fixed = joint_bootstrap(stems, measured, replay, lines,
                            np.random.default_rng(seed), 4000, propagate=False)
    prop = joint_bootstrap(stems, measured, replay, lines,
                           np.random.default_rng(seed), 4000, propagate=True)
    for stat in STATISTICS:
        f = summarise(fixed[stat], 0.0)
        p = summarise(prop[stat], 0.0)
        assert p["width"] > f["width"], stat
        assert p["se"] > f["se"], stat
    for side in SIDES:
        assert np.std(prop[f"slope_{side}"], ddof=1) > 0.0
        # ptp, not std: a constant array's std cancels to ~1e-16, while its
        # range is exactly zero, which is the claim -- the fixed arm never
        # moves the line.
        assert np.ptp(fixed[f"slope_{side}"]) == 0.0


def test_fixed_arm_does_not_depend_on_the_replay_at_all():
    """Holding the line fixed must make the replay values irrelevant.

    The fixed arm still re-medians the anchors, so that the artefact can record
    what the committed intervals assume; this pins that the recording cannot leak
    into the three statistics.
    """
    stems, measured, replay, lines = _world(anchor_spread=0.0)
    other = {k: (s, v + 5.0) for k, (s, v) in replay.items()}
    seed = 31337
    a = joint_bootstrap(stems, measured, replay, lines,
                        np.random.default_rng(seed), 200, propagate=False)
    b = joint_bootstrap(stems, measured, other, lines,
                        np.random.default_rng(seed), 200, propagate=False)
    for stat in STATISTICS:
        assert np.array_equal(a[stat], b[stat]), stat


def test_fixed_arm_is_the_committed_stem_boot():
    """The fixed arm is `run_collapse_floor.stem_boot` -- same draws, same numbers.

    stem_boot is what every interval in the paper is computed with, including the
    committed de-attenuated ones. Its only rng use per replicate is one
    `rng.choice(uniq, size=len(uniq), replace=True)`, and so is the joint
    bootstrap's, so the same seed gives the same clusters and the same statistic.
    """
    stems, measured, replay, lines = _world(anchor_spread=0.0)
    n, seed = 500, 2718
    arm = joint_bootstrap(stems, measured, replay, lines,
                          np.random.default_rng(seed), n, propagate=False)
    true = {side: invert(measured[side], *lines[side]) for side in SIDES}
    want = {
        "model_budget": stem_boot(stems, true["model"],
                                  np.random.default_rng(seed), n=n,
                                  stat=np.median),
        "human_budget": stem_boot(stems, true["human"],
                                  np.random.default_rng(seed), n=n,
                                  stat=np.median),
        "gap": stem_boot(stems, true["human"] - true["model"],
                         np.random.default_rng(seed), n=n, stat=np.median),
    }
    for stat in STATISTICS:
        got = summarise(arm[stat], want[stat]["point"])
        assert got["ci"] == want[stat]["ci"], stat
        assert got["se"] == want[stat]["se"], stat
        assert got["mde"] == want[stat]["mde"], stat


def test_one_stem_draw_serves_both_legs_in_every_replicate():
    """The design claim, recomputed by hand against a parallel generator.

    Replicate by replicate: draw the stems the bootstrap would have drawn, refit
    the line on THOSE stems, invert THOSE cells, and require the bootstrap's own
    value. If the two legs used separate draws the anchors and the cells would
    not line up and this would fail.
    """
    stems, measured, replay, lines = _world(anchor_spread=0.3,
                                            collapse_spread=0.2)
    n, seed = 120, 55
    arm = joint_bootstrap(stems, measured, replay, lines,
                          np.random.default_rng(seed), n, propagate=True)

    uniq, cell_idx = stem_index(stems)
    ridx = {k: stem_index(s)[1] for k, (s, _v) in replay.items()}
    rng = np.random.default_rng(seed)
    for b in range(n):
        drawn = rng.choice(uniq, size=len(uniq), replace=True)
        sel = select(cell_idx, drawn)
        true = {}
        for side in SIDES:
            col = median_over(replay[("collapse", side)][1],
                              ridx[("collapse", side)], drawn)
            add = median_over(replay[("additive", side)][1],
                              ridx[("additive", side)], drawn)
            slope, intercept = line_from_anchors(col, add)
            assert arm[f"slope_{side}"][b] == slope
            assert arm[f"intercept_{side}"][b] == intercept
            assert arm[f"collapse_anchor_{side}"][b] == col
            assert arm[f"additive_anchor_{side}"][b] == add
            true[side] = invert(measured[side][sel], slope, intercept)
        assert arm["model_budget"][b] == np.median(true["model"])
        assert arm["human_budget"][b] == np.median(true["human"])
        assert arm["gap"][b] == np.median(true["human"] - true["model"])


def test_a_single_stem_world_gives_a_zero_width_interval_not_a_quiet_one():
    """One cluster means every resample is the same resample."""
    stems = np.array(["only"] * 12)
    measured = {"model": np.linspace(0.8, 1.0, 12),
                "human": np.linspace(1.6, 1.9, 12)}
    replay = {(t, s): (stems.copy(), np.full(12, 0.9 if t == "collapse" else 1.8))
              for t in ("collapse", "additive") for s in SIDES}
    lines = {s: line_from_anchors(0.9, 1.8) for s in SIDES}
    arm = joint_bootstrap(stems, measured, replay, lines,
                          np.random.default_rng(1), 50, propagate=True)
    for stat in STATISTICS:
        got = summarise(arm[stat], arm[stat][0])
        assert got["width"] == 0.0, stat
        assert got["se"] == pytest.approx(0.0, abs=1e-12), stat


def test_propagated_slope_distribution_is_the_resampled_anchor_difference():
    """Known by construction: with a constant collapse anchor, the resampled
    slope is just the resampled additive median minus that constant."""
    stems, measured, replay, lines = _world(anchor_spread=0.6,
                                            collapse_spread=0.0)
    n, seed = 300, 86
    arm = joint_bootstrap(stems, measured, replay, lines,
                          np.random.default_rng(seed), n, propagate=True)
    for side in SIDES:
        assert np.all(arm[f"collapse_anchor_{side}"] == 0.9)
        assert np.allclose(arm[f"slope_{side}"],
                           arm[f"additive_anchor_{side}"] - 0.9)
        assert np.allclose(arm[f"intercept_{side}"],
                           0.9 - arm[f"slope_{side}"])


# --------------------------------------------------------------------------
# the committed artefact, once it exists
# --------------------------------------------------------------------------

@pytest.mark.skipif(not ARTEFACT.exists(), reason="artefact not generated yet")
def test_committed_artefact_carries_the_named_boolean_and_its_provenance():
    doc = json.loads(ARTEFACT.read_text())
    assert isinstance(doc["gap_propagated_excludes_zero"], bool)
    assert doc["reproduction"]["fixed_line_exact"] is True
    for key in ("_defect", "_not_covered", "_quantile_basis", "_design",
                "_run_basis", "_seed", "_seed_derivation"):
        assert doc[key], key
    for stat in STATISTICS:
        for arm in ("fixed_line", "propagated"):
            assert set(doc["budgets"][stat][arm]) >= {"point", "ci", "se", "mde",
                                                      "width", "excludes_zero"}
        assert doc["comparison"][stat]["width_ratio"] > 0.0


@pytest.mark.skipif(not ARTEFACT.exists(), reason="artefact not generated yet")
def test_committed_artefact_reproduces_the_committed_deattenuated_values():
    """The fixed-line arm of the artefact is the committed artefact, exactly."""
    doc = json.loads(ARTEFACT.read_text())
    committed = json.loads(pathlib.Path(PAIRED).read_text())
    for stat in STATISTICS:
        got = doc["reproduction"]["fixed_line"][f"{stat}_deattenuated"]
        assert got["exact"] is True, stat
        assert got["max_abs_diff"] == 0.0, stat
        assert got["reproduced"]["point"] == committed[stat]["deattenuated"]["point"]
    for name, entry in doc["reproduction"]["plant_anchors"].items():
        assert entry["abs_diff"] == 0.0, name


@pytest.mark.skipif(not ARTEFACT.exists(), reason="artefact not generated yet")
def test_committed_artefact_propagated_interval_is_not_narrower():
    """Propagation can only add a variance component, never remove one."""
    doc = json.loads(ARTEFACT.read_text())
    for stat in STATISTICS:
        c = doc["comparison"][stat]
        assert c["width_propagated"] >= c["width_fixed_line"], stat
        assert c["se_propagated"] >= c["se_fixed_line"], stat
        assert c["in_mdes_propagated"] <= c["in_mdes_fixed_line"], stat
