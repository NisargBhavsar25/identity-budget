"""The calibration slope's interval at each column of the generation grid.

THE TWO CLAIMS THIS FILE EXISTS FOR.

First, that the two-point fit is the committed arithmetic. The slope is a
difference of two resampled medians, which is exactly the kind of expression that
returns a plausible wrong number in silence -- off by a sign, off by the wrong
anchor, off by a factor of the planted distance -- and every one of those
mistakes still produces a curve that rises. So the fit is driven on anchors
chosen so the answer is arithmetic done by hand, and the bootstrap is driven on
an INJECTED draw list whose per-replicate medians are also computed by hand.

Second, that a degenerate column is refused rather than dressed. Coinciding
anchors give a zero slope: the line does not invert, de-attenuation divides by
zero, and a percentile interval around it would have zero width and read as
infinite precision. That is the single most dangerous output this script could
produce, because it looks like the best cell in the table. It is driven, not
asserted in a docstring.

The rest is the usual: the shared draw list checked to be shared, the paired
column difference checked to carry the correlation it claims, `reference_row`'s
three-way position checked on hand-placed intervals, "not measured" checked to
return None and never False, and the committed artefact held against
generation_factorial.json so it cannot go stale in place.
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

import run_calibration_curve as cc  # noqa: E402

ARTEFACT = ROOT / "results" / "pilot" / "calibration_curve.json"
FACTORIAL = ROOT / "results" / "pilot" / "generation_factorial.json"
UNCERTAINTY = ROOT / "results" / "pilot" / "calibration_uncertainty.json"


# --------------------------------------------------------------------------
# the two-point fit, by hand
# --------------------------------------------------------------------------

def test_two_point_fit_through_chosen_anchors_is_the_hand_arithmetic():
    """Anchors 0.4 and 0.9 at planted truths 1 and 2 -> slope 0.5, intercept -0.1.

    By hand: the line runs through (1, 0.4) and (2, 0.9), so its slope is
    0.9 - 0.4 = 0.5 and its intercept is 0.4 - 0.5 * 1 = -0.1. Inverting a
    measured 0.65 must return the midpoint truth 1.5, because (0.65 + 0.1) / 0.5
    = 1.5 -- which is the arithmetic the de-attenuation performs and the reason
    the slope is the quantity the curve reports.
    """
    slope, intercept = cc.line_from_anchors(0.4, 0.9)
    assert slope == pytest.approx(0.5)
    assert intercept == pytest.approx(-0.1)
    assert (0.65 - intercept) / slope == pytest.approx(1.5)


def test_a_replay_that_recovers_both_plants_has_the_full_recovery_slope():
    """Anchors AT their planted truths must give exactly FULL_RECOVERY_SLOPE.

    This is the reference the bracket is read against, so it has to be the slope
    a perfect replay produces and not a number that resembles one. Planted
    truths 1 and 2 recovered as 1 and 2 give slope 1 and intercept 0, so the
    inversion is the identity: a measured 1.7 comes back as 1.7.
    """
    slope, intercept = cc.line_from_anchors(cc.COLLAPSE_TRUTH,
                                            cc.ADDITIVE_TRUTH)
    assert slope == pytest.approx(cc.FULL_RECOVERY_SLOPE)
    assert slope == pytest.approx(cc.full_recovery_slope())
    assert intercept == pytest.approx(0.0)
    assert (1.7 - intercept) / slope == pytest.approx(1.7)


def test_full_recovery_slope_tracks_the_truths_it_is_derived_from():
    """Move the plants and the reference moves. It is a difference, not a 1."""
    assert cc.full_recovery_slope(3.0, 1.0) == pytest.approx(2.0)
    assert cc.full_recovery_slope(2.0, 1.5) == pytest.approx(0.5)


def test_the_slope_is_signed_so_an_inverted_replay_is_not_hidden():
    """A replay where the ADDITIVE plant comes back lower gives a negative slope.

    It must not be reported as a small positive one. An absolute value anywhere
    in the fit would turn a line that cannot be inverted at all into a line that
    merely attenuates a lot, which is the difference between "nothing is
    estimable here" and "this column is cheap".
    """
    slope, _i = cc.line_from_anchors(0.9, 0.4)
    assert slope < 0


# --------------------------------------------------------------------------
# the bootstrap, on an injected draw list
# --------------------------------------------------------------------------

def _hand_anchors():
    """Two anchors over three stems whose per-stem values are trivial to median.

    Stem A holds two rows, B and C one each, and the two anchors deliberately
    carry unrelated values so a draw applied to one and not the other would
    return a number the hand arithmetic below does not predict.
    """
    stems = np.array(["A", "A", "B", "C"])
    collapse = np.array([1.0, 3.0, 10.0, 20.0])   # stem medians 2, 10, 20
    additive = np.array([2.0, 4.0, 30.0, 40.0])   # stem medians 3, 30, 40
    return {"collapse": (stems, collapse), "additive": (stems, additive)}


def test_bootstrap_line_refits_on_the_injected_draw_and_shares_it():
    """Two hand-chosen draws; both anchors must be re-medianed over the same one.

    Draw 1 is (A, A, B): rows [0, 1, 0, 1, 2]. Collapse values there are
    [1, 3, 1, 3, 10] with median 3; additive [2, 4, 2, 4, 30] with median 4. So
    slope 1 and intercept 3 - 1 = 2.

    Draw 2 is (C, C, A): rows [3, 3, 0, 1]. Collapse [20, 20, 1, 3] with median
    11.5; additive [40, 40, 2, 4] with median 22. So slope 10.5 and intercept
    11.5 - 10.5 = 1.

    Neither is a plausible number for the wrong draw, which is the point of
    choosing them this way.
    """
    anchors = _hand_anchors()
    draws = [np.array(["A", "A", "B"]), np.array(["C", "C", "A"])]
    got = cc.bootstrap_line(anchors, draws)

    np.testing.assert_allclose(got["collapse_anchor"], [3.0, 11.5])
    np.testing.assert_allclose(got["additive_anchor"], [4.0, 22.0])
    np.testing.assert_allclose(got["slope"], [1.0, 10.5])
    np.testing.assert_allclose(got["intercept"], [2.0, 1.0])
    # The line through the two resampled anchors, recomputed from them: the
    # bootstrap must not be carrying a slope from some other pair.
    for b in range(2):
        s, i = cc.line_from_anchors(got["collapse_anchor"][b],
                                    got["additive_anchor"][b])
        assert got["slope"][b] == pytest.approx(s)
        assert got["intercept"][b] == pytest.approx(i)


def test_bootstrap_line_refuses_anchors_over_different_stems():
    """A drawn stem missing from one anchor is two draws, not one shared draw."""
    anchors = _hand_anchors()
    _stems, vals = anchors["additive"]
    anchors["additive"] = (np.array(["A", "A", "B", "D"]), vals)
    with pytest.raises(ValueError, match="different stems"):
        cc.bootstrap_line(anchors, [np.array(["A", "B", "C"])])


def test_shared_draws_are_legal_cluster_draws_and_are_reused_verbatim():
    """`len(uniq)` clusters with replacement, and the SAME list at every column.

    "Shared" is the property the paired column differences rest on, so it is
    driven: one list is drawn and handed to two different anchor sets, and the
    replicate-by-replicate medians are checked to have come from the identical
    draw in both.
    """
    uniq = ["A", "B", "C"]
    draws = cc.shared_draws(uniq, np.random.default_rng(7), 50)
    assert len(draws) == 50
    for d in draws:
        assert len(d) == len(uniq)
        assert set(np.unique(d)) <= set(uniq)

    anchors = _hand_anchors()
    other = {"collapse": (anchors["collapse"][0], anchors["collapse"][1] * 2.0),
             "additive": (anchors["additive"][0], anchors["additive"][1] * 2.0)}
    a = cc.bootstrap_line(anchors, draws)
    b = cc.bootstrap_line(other, draws)
    # Doubling both anchors doubles the slope replicate by replicate, which can
    # only hold if both columns saw the identical draw at every replicate.
    np.testing.assert_allclose(b["slope"], 2.0 * a["slope"])


# --------------------------------------------------------------------------
# the degenerate column, which is the dangerous output
# --------------------------------------------------------------------------

def test_coinciding_anchors_are_refused_not_reported_as_precise():
    """A zero-width or infinite result must not come back as an ordinary one.

    Both anchors carry the identical values, so every resampled slope is exactly
    zero, the line does not invert, and `summarise` on its own would hand back a
    percentile interval of [0, 0] with se 0 and mde 0 -- the narrowest interval
    in the table and a complete absence of information. The refusal is checked
    for all three ways it could leak: a non-None interval, a zero width
    presented as a width, and a non-finite number anywhere.
    """
    stems = np.array(["A", "A", "B", "C"])
    vals = np.array([1.0, 3.0, 10.0, 20.0])
    anchors = {"collapse": (stems, vals), "additive": (stems, vals.copy())}
    draws = cc.shared_draws(["A", "B", "C"], np.random.default_rng(3), 200)
    boot = cc.bootstrap_line(anchors, draws)
    assert np.all(boot["slope"] == 0.0)

    cal = cc.calibration(float(np.median(vals)), float(np.median(vals)))
    assert cal["invertible"] is False
    assert cal["slope"] == pytest.approx(0.0)

    got = cc.guarded_summary(boot["slope"], cal["slope"],
                             invertible=cal["invertible"], what="slope")
    assert got["ci"] is None
    assert got["se"] is None and got["mde"] is None and got["width"] is None
    assert got["interval_well_defined"] is False
    assert got["degenerate"] == "line not invertible"
    assert got["_why"]
    for value in got.values():
        if isinstance(value, float):
            assert np.isfinite(value), f"a non-finite number leaked: {got}"


def test_a_zero_width_interval_on_an_invertible_line_is_still_refused():
    """One stem: every draw is the same multiset, so every replicate is equal.

    A cluster bootstrap on a single cluster resamples the identical multiset
    every time. The slope is invertible, so the first guard does not fire, and
    the interval is nonetheless zero-width by construction. It must be flagged,
    because an unflagged zero width is the most precise row in the table.
    """
    stems = np.array(["A", "A"])
    anchors = {"collapse": (stems, np.array([1.0, 1.0])),
               "additive": (stems, np.array([2.0, 2.0]))}
    draws = cc.shared_draws(["A"], np.random.default_rng(11), 100)
    boot = cc.bootstrap_line(anchors, draws)
    got = cc.guarded_summary(boot["slope"], 1.0, invertible=True, what="slope")
    assert got["width"] == 0.0
    assert got["interval_well_defined"] is False
    assert got["degenerate"] == "zero-width interval"


def test_non_finite_replicates_are_refused_rather_than_percentiled():
    """A nan anywhere in the sample makes every percentile of it meaningless."""
    samples = np.array([0.5, 0.6, np.nan, 0.7])
    got = cc.guarded_summary(samples, 0.6, invertible=True, what="slope")
    assert got["ci"] is None
    assert got["n_nonfinite"] == 1
    assert got["interval_well_defined"] is False


def test_a_well_behaved_interval_is_reported_as_ordinary():
    """The guards must not fire on a normal column, or they are useless."""
    rng = np.random.default_rng(5)
    samples = 0.4 + 0.05 * rng.standard_normal(2000)
    got = cc.guarded_summary(samples, 0.4, invertible=True, what="slope")
    assert got["ci"] is not None and got["width"] > 0
    assert got["interval_well_defined"] is True
    assert "degenerate" not in got
    assert got["mde"] == pytest.approx(cc.MDE_MULTIPLIER * got["se"])


# --------------------------------------------------------------------------
# the reference comparison, rule 7
# --------------------------------------------------------------------------

def test_reference_row_places_hand_built_intervals_on_the_right_side():
    """ABOVE, BELOW and CONTAINS on three intervals placed around a reference."""
    above = {"point": 0.8, "ci": [0.6, 0.9], "se": 0.07, "mde": 0.2}
    below = {"point": 0.3, "ci": [0.2, 0.45], "se": 0.06, "mde": 0.17}
    straddle = {"point": 0.95, "ci": [0.8, 1.1], "se": 0.08, "mde": 0.22}

    r = cc.reference_row(above, 0.5, "x")
    assert (r["label"], r["side"], r["resolved"]) == ("ABOVE", "above", True)
    assert r["margin"] == pytest.approx(0.3)

    r = cc.reference_row(below, 0.5, "x")
    assert (r["label"], r["side"], r["resolved"]) == ("BELOW", "below", True)
    assert r["margin"] == pytest.approx(-0.2)

    r = cc.reference_row(straddle, 1.0, "x")
    assert (r["label"], r["side"], r["resolved"]) == ("CONTAINS", None, False)
    assert r["margin_over_mde"] == pytest.approx(0.05 / 0.22)


def test_an_unmeasured_column_returns_none_and_never_false():
    """"Not resolved" and "not measured" are different states.

    Collapsing the second into the first would make a column with no interval
    read as a column whose slope failed to resolve, which is a result where
    there is none.
    """
    r = cc.reference_row({"point": 0.4, "ci": None, "se": None, "mde": None},
                         0.0, "x")
    assert r["resolved"] is None
    assert r["side"] is None and r["label"] is None
    assert r["mde"] is None
    assert r["_why"]


def test_the_mde_is_carried_even_when_the_comparison_resolves():
    """Rule 7 asks for an MDE beside a null; carrying it always is cheaper."""
    r = cc.reference_row({"point": 0.9, "ci": [0.8, 1.0], "se": 0.05,
                          "mde": 0.14}, 0.0, "x")
    assert r["resolved"] is True
    assert r["mde"] == pytest.approx(0.14)
    assert r["margin_over_mde"] == pytest.approx(0.9 / 0.14)


# --------------------------------------------------------------------------
# paired column differences and interval overlap
# --------------------------------------------------------------------------

def test_paired_delta_differences_the_replicates_and_not_the_intervals():
    """Two perfectly correlated columns must give a zero-width difference.

    Identical replicate series differ by exactly zero at every replicate, so the
    paired interval is [0, 0] -- which only a shared draw can produce, and which
    quadrature on the two separate SEs would report as a wide interval instead.
    """
    rng = np.random.default_rng(13)
    a = 0.4 + 0.05 * rng.standard_normal(500)
    got = cc.paired_delta(a, a, 0.4, 0.4, what="x")
    assert got["point"] == pytest.approx(0.0)
    assert got["interval_well_defined"] is False     # zero width, flagged
    assert got["se_if_columns_independent"] > 0, (
        "quadrature on two identical columns must be nonzero, which is the "
        "error the pairing avoids")
    assert got["correlation_between_columns"] == pytest.approx(1.0)


def test_paired_delta_point_is_the_difference_of_the_full_sample_points():
    """Not the mean of the replicate differences, which is a bootstrap median."""
    rng = np.random.default_rng(17)
    a = 0.30 + 0.02 * rng.standard_normal(400)
    b = 0.55 + 0.02 * rng.standard_normal(400)
    got = cc.paired_delta(a, b, 0.3, 0.6, what="x")
    assert got["point"] == pytest.approx(0.3)


def test_paired_delta_refuses_columns_that_do_not_share_their_draws():
    with pytest.raises(ValueError, match="share their draws"):
        cc.paired_delta(np.zeros(10), np.zeros(11), 0.0, 0.0, what="x")


def test_intervals_overlap_is_a_closed_comparison_and_none_when_unmeasured():
    assert cc.intervals_overlap([0.0, 0.5], [0.4, 0.9]) is True
    assert cc.intervals_overlap([0.0, 0.5], [0.5, 0.9]) is True   # touching
    assert cc.intervals_overlap([0.0, 0.5], [0.6, 0.9]) is False
    assert cc.intervals_overlap(None, [0.0, 1.0]) is None
    assert cc.intervals_overlap([0.0, 1.0], None) is None


# --------------------------------------------------------------------------
# the bracket reading
# --------------------------------------------------------------------------

def _row(label):
    return {"label": label}


def test_the_reviewers_bracket_is_recognised_when_the_data_shows_it():
    """Cheap end BELOW, purchase CONTAINS, every middle CONTAINS -> holds."""
    got = cc.bracket_pattern(_row("BELOW"), _row("CONTAINS"),
                             [_row("CONTAINS")])
    assert got["holds"] is True
    assert got["pattern"].startswith("BRACKET")
    assert got["cheap_end_fails_below_full_recovery"] is True
    assert got["purchase_recovers_the_plants"] is True


def test_a_purchase_that_also_fails_is_labelled_as_such_and_does_not_hold():
    """The case this repository's own data turns out to be in."""
    got = cc.bracket_pattern(_row("BELOW"), _row("BELOW"),
                             [_row("BELOW"), _row("BELOW")])
    assert got["holds"] is False
    assert got["pattern"] == ("NO COLUMN RECOVERS THE PLANTS, INCLUDING THE "
                              "PURCHASE")
    assert got["purchase_recovers_the_plants"] is False


def test_every_column_recovering_is_its_own_label_and_not_a_bracket():
    got = cc.bracket_pattern(_row("CONTAINS"), _row("CONTAINS"),
                             [_row("CONTAINS")])
    assert got["holds"] is False
    assert got["pattern"].startswith("EVERY COLUMN")


def test_a_resolved_middle_breaks_the_bracket_even_with_both_ends_right():
    """"The middle unresolved at this stem count" is part of the condition."""
    got = cc.bracket_pattern(_row("BELOW"), _row("CONTAINS"),
                             [_row("BELOW"), _row("CONTAINS")])
    assert got["cheap_end_fails_below_full_recovery"] is True
    assert got["purchase_recovers_the_plants"] is True
    assert got["middle_unresolved_against_the_working_end"] is False
    assert got["holds"] is False


def test_an_unmeasured_end_does_not_make_the_bracket_hold():
    got = cc.bracket_pattern(None, _row("CONTAINS"), [_row("CONTAINS")])
    assert got["cheap_end_fails_below_full_recovery"] is None
    assert got["holds"] is False
    assert got["pattern"] == "MIXED OR UNDETERMINED"


# --------------------------------------------------------------------------
# the seed derivation and the column resolution
# --------------------------------------------------------------------------

def test_the_shared_draw_seed_is_derived_from_the_config_seed_only():
    """Same config seed, same draws; different config seed, different draws."""
    a = cc.shared_draws(["A", "B", "C"], cc.draw_rng(20260916), 20)
    b = cc.shared_draws(["A", "B", "C"], cc.draw_rng(20260916), 20)
    c = cc.shared_draws(["A", "B", "C"], cc.draw_rng(20260917), 20)
    for x, y in zip(a, b, strict=True):
        np.testing.assert_array_equal(x, y)
    assert any(list(x) != list(y) for x, y in zip(a, c, strict=True))


def test_the_columns_are_the_paper_tables_columns_with_rp_filled_in():
    """GRID_COLUMNS is read, not restated, and its None slot is the arm's own."""
    raw, arm, _how = cc.read_grid_columns()
    cols, keys = cc.resolve_columns(raw, 4)
    assert arm in cc.ARMS
    assert keys[0] == "R=1,Rp=1"
    assert all(rp == 4 for r, rp in cols[1:])
    assert len(keys) == len(set(keys)) == len(raw)


# --------------------------------------------------------------------------
# the committed artefact, held against the artefacts it is a curve through
# --------------------------------------------------------------------------

@pytest.mark.skipif(not ARTEFACT.exists(), reason="curve not yet computed")
def test_every_committed_point_line_is_the_factorials_own():
    """The artefact's whole claim: these are intervals on the paper's slopes.

    Checked against generation_factorial.json rather than against a number
    copied in here, so the test fails if either artefact is regenerated and they
    stop agreeing -- which is the only way this file could go quietly wrong.
    """
    got = json.loads(ARTEFACT.read_text())
    fac = json.loads(FACTORIAL.read_text())
    arm = fac["arms"][got["_arm_key"]]
    assert got["columns"], "no column was computed"
    for tag, col in got["columns"].items():
        committed = arm["grid"][tag]["calibration"]
        for variant, v in col["variants"].items():
            for field in ("slope", "intercept", "collapse_recovered",
                          "additive_recovered"):
                assert v["calibration"][field] == committed[variant][field], (
                    f"{tag}/{variant}/{field} is not the committed figure")
            assert v["reproduction"]["exact"] is True
            assert v["reproduction"]["max_abs_diff"] == 0.0
            assert (v["measured_within_calibrated_range"]["recomputed"]
                    == arm["grid"][tag]["budget_deattenuated"][variant][
                        "measured_within_calibrated_range"])


@pytest.mark.skipif(not ARTEFACT.exists(), reason="curve not yet computed")
def test_every_column_carries_both_variants_both_anchors_and_an_mde():
    """Items 1 to 4 of the brief, as a shape check on the artefact."""
    got = json.loads(ARTEFACT.read_text())
    assert set(got["_variants"]) == {"exact", "shared"}
    for tag, col in got["columns"].items():
        assert set(col["variants"]) == set(got["_variants"]), tag
        for variant, v in col["variants"].items():
            for field in ("slope", "intercept", "collapse_anchor",
                          "additive_anchor"):
                s = v[field]
                assert s["ci"] is not None, f"{tag}/{variant}/{field}"
                assert s["ci"][0] <= s["point"] <= s["ci"][1]
                assert s["mde"] == pytest.approx(
                    got["_references"]["mde_multiplier"] * s["se"])
            assert v["resolved_away_from_zero"] in (True, False)
            for ref in ("slope_vs_no_information", "slope_vs_full_recovery"):
                assert v[ref]["mde"] is not None, (
                    "rule 7: an MDE beside every reference comparison")
            assert "measured_within_calibrated_range" in v


@pytest.mark.skipif(not ARTEFACT.exists(), reason="curve not yet computed")
def test_the_references_are_the_plants_and_not_typed_numbers():
    got = json.loads(ARTEFACT.read_text())
    refs = got["_references"]
    assert refs["full_recovery_slope"] == pytest.approx(
        refs["additive_truth"] - refs["collapse_truth"])
    assert refs["no_information_slope"] == 0.0
    assert refs["mde_multiplier"] == pytest.approx(cc.MDE_MULTIPLIER)


@pytest.mark.skipif(not ARTEFACT.exists(), reason="curve not yet computed")
def test_the_artefact_declares_the_run_basis_it_was_computed_on():
    """Without it, nothing can notice that new generations arrived."""
    got = json.loads(ARTEFACT.read_text())
    assert got["_run_basis"], "an artefact other analyses read needs a basis"
    for slug, basis in got["_run_basis"].items():
        assert slug == got["_arm"]
        assert set(basis) >= {"depth0", "depth1", "depth2"}
        assert all(isinstance(v, int) and v > 0 for v in basis.values())


@pytest.mark.skipif(not (ARTEFACT.exists() and UNCERTAINTY.exists()),
                    reason="curve or committed-basis interval not present")
def test_the_committed_basis_column_is_consistent_with_the_committed_interval():
    """Two estimates of one slope, on different bases: mutual containment.

    Not equality. That run replays the full headline cell set at 25 replications
    on one sequential generator; this column restricts the replay to the cells
    the measurement retained and runs 20 replications from a generator taken
    fresh per truth. An equality assert would fail for a reason that is not an
    error, so what is checked is that each point lies inside the other's
    interval -- and that the artefact reports the difference rather than
    asserting agreement.
    """
    got = json.loads(ARTEFACT.read_text())
    cross = got["committed_basis_cross_check"]
    assert cross["available"] is True
    assert cross["consistent"] is True, (
        f"the curve's committed-basis slope {cross['mine']} is not mutually "
        f"consistent with calibration_uncertainty.json's {cross['theirs']}")
    assert cross["abs_diff_point"] is not None
    assert cross["abs_diff_se"] is not None


@pytest.mark.skipif(not ARTEFACT.exists(), reason="curve not yet computed")
def test_the_paired_differences_are_better_resolved_than_interval_overlap():
    """The reason the curve pairs its columns, as a property of the artefact.

    Every paired difference must have an SE no larger than quadrature on the two
    columns' separate SEs, because the columns share their stems and the
    correlation is positive. A paired SE that exceeded quadrature would mean the
    pairing had been lost somewhere between the draw list and the difference.
    """
    got = json.loads(ARTEFACT.read_text())
    for variant, per_tag in got["paired_differences"].items():
        for tag, row in per_tag.items():
            for base, d in row.items():
                if d["se"] is None:
                    continue
                assert d["se"] <= d["se_if_columns_independent"] + 1e-12, (
                    f"{variant}/{tag}/{base}: paired SE {d['se']} exceeds "
                    f"quadrature {d['se_if_columns_independent']}")
                assert d["correlation_between_columns"] > 0


@pytest.mark.skipif(not ARTEFACT.exists(), reason="curve not yet computed")
def test_the_reading_answers_both_amendments_and_agrees_with_its_own_columns():
    """The reading's booleans must be derivable from the columns beside them.

    A summary block that can drift from the rows it summarises is the defect this
    repository keeps re-finding, so the two are checked against each other rather
    than both being trusted.
    """
    got = json.loads(ARTEFACT.read_text())
    for variant, rd in got["reading"].items():
        per_col = {t: got["columns"][t]["variants"][variant] for t in
                   got["columns"]}
        assert rd["cheap_end"] in per_col and rd["purchased_end"] in per_col
        for tag, resolved in rd["resolved_away_from_zero"].items():
            assert resolved == per_col[tag]["resolved_away_from_zero"]
        assert rd["resolved_away_from_zero_at_every_column"] == all(
            v is True for v in rd["resolved_away_from_zero"].values())
        assert (rd["licence_discriminates_between_columns"]
                is not rd["resolved_away_from_zero_at_every_column"])
        for tag, lab in rd["position_against_full_recovery"].items():
            assert lab == per_col[tag]["slope_vs_full_recovery"]["label"]
        assert rd["bracket"]["pattern"]
        assert rd["bracket"]["holds"] in (True, False)
        assert rd["curve_is_flat"] is not any(
            v is True for v in rd["slope_resolved_above_the_cheap_end"].values())
