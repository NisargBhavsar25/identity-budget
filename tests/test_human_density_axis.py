"""The human density axis: can it see stability, and can it see its absence?

THE FIVE CLAIMS THIS FILE EXISTS FOR, none of which needs data/raw/.

First, THE SUBSAMPLE. The ladder is the only thing in the run that touches
respondents, and two of its properties are silent if wrong. A draw WITH
replacement would duplicate respondents, shrink the realised effective n and
attenuate the budget further -- and the artefact would look fine. A ladder that
redrew per fraction instead of nesting would make the per-replicate adjacent
difference an unpaired quantity while it is reported as paired. Both are driven
here, together with determinism under a fixed seed, which is the only reason the
subsample need never be serialised: it is regenerable from the config seed, which
is what keeps respondent-level records out of the artefact.

Second, THE COMMON CELL SET IS THE INTERSECTION AND NOTHING ELSE. The three
plausible wrong answers -- the union, the largest column's set, the dearest
column's set -- all produce a table that looks right, and on this axis the
dearest column IS the full sample, so "the full sample's cells" would be the
easiest wrong answer to write and the hardest to notice. They are driven apart
on hand-built key sets where the four candidate answers differ by construction.

Third, THE TOLERANCE CLASSIFIER, on intervals whose answer is known by hand. All
three registered outcomes, the four corners of the rule, and the one case the
registration leaves ambiguous: an interval that excludes zero while lying inside
the tolerance satisfies outcomes 1 and 2 at once. The script resolves it to
MOVED, the conservative reading, and that resolution is pinned here so it cannot
drift silently in either direction.

Fourth, THE ONSET RULE. "No adjacent pair resolves" is not the rule; the rule is
"every adjacent pair is stable at the tolerance", and an INCONCLUSIVE pair
disqualifies an onset exactly as a MOVED pair does. A rule that accepted
unresolved pairs would return an onset from a ladder that shows nothing, so the
inconclusive case is driven, and so is the all-unstable case that must return
None rather than the dearest fraction.

Fifth, THE PAIRED BOOTSTRAP CARRIES THE CORRELATION. Driven on synthetic columns
with a correlation known by construction: two columns offset by a constant must
difference to exactly that constant on every replicate, so the paired interval
has zero width while quadrature on the two separate SEs is strictly positive --
which is the error the design exists to avoid, and the one a second independent
bootstrap would make invisibly.

Plus the usual: the tolerance is the planted truths' own separation rather than a
number, the constants are held against the pre-registration's own words, and the
written artefact is held against the keys a table builder reads so it cannot go
stale in place.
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

import run_calibration_uncertainty as cu  # noqa: E402
import run_collapse_floor as cf  # noqa: E402
import run_human_density_axis as hda  # noqa: E402
import run_planted_additive as pa  # noqa: E402

ARTEFACT = ROOT / "results" / "pilot" / "human_density_axis.json"
PILOT = ROOT / "docs" / "PILOT.md"


# --------------------------------------------------------------------------
# 1. the subsample
# --------------------------------------------------------------------------

def test_ladder_is_deterministic_under_a_fixed_seed():
    """The same derived generator returns the identical rows, twice.

    This is what makes "the subsample itself is never serialised" honest rather
    than convenient: the draw is recoverable from the config seed alone, so
    nothing respondent-level has to be written down to reproduce the run.
    """
    a = hda.ladder_indices(1000, (0.25, 1.0), hda.derive_rng(7, "x"))
    b = hda.ladder_indices(1000, (0.25, 1.0), hda.derive_rng(7, "x"))
    for f in (0.25, 1.0):
        assert np.array_equal(a[f], b[f])
    c = hda.ladder_indices(1000, (0.25, 1.0), hda.derive_rng(7, "y"))
    assert not np.array_equal(a[0.25], c[0.25]), \
        "a different purpose label must give a different draw"


def test_ladder_draws_without_replacement():
    """No respondent appears twice, and the prefix has exactly round(f N) rows.

    Sampling with replacement would duplicate respondents, which lowers the Kish
    effective n of every cell at fixed raw n and so attenuates the budget by a
    route the artefact does not report. The registration says "without
    replacement"; this is that, driven.
    """
    got = hda.ladder_indices(997, (1 / 32, 1 / 8, 1 / 2, 1.0),
                             hda.derive_rng(11, "nr"))
    for f, rows in got.items():
        assert len(set(rows.tolist())) == len(rows), f"duplicates at f={f}"
        assert len(rows) == int(round(f * 997))
        assert rows.min() >= 0 and rows.max() < 997
        assert np.array_equal(rows, np.sort(rows)), "rows must be sorted"


def test_ladder_is_nested_within_a_replicate():
    """Each rung is a subset of every dearer rung, and f = 1 is the whole frame.

    Nesting is what makes the per-replicate adjacent difference paired on
    respondents as well as on stems. It is also forced at the top: f = 1 IS the
    full frame, so a non-nested ladder would still be nested in its own top rung
    while pretending otherwise at every other pair.
    """
    fracs = (1 / 32, 1 / 8, 1 / 2, 1.0)
    got = hda.ladder_indices(2048, fracs, hda.derive_rng(3, "nest"))
    for small, large in zip(fracs[:-1], fracs[1:], strict=True):
        assert set(got[small].tolist()) <= set(got[large].tolist())
    assert np.array_equal(got[1.0], np.arange(2048))


def test_ladder_refuses_a_degenerate_request():
    with pytest.raises(ValueError):
        hda.ladder_indices(0, (0.5,), hda.derive_rng(1, "z"))
    with pytest.raises(ValueError):
        hda.ladder_indices(100, (0.0,), hda.derive_rng(1, "z"))
    with pytest.raises(ValueError):
        hda.ladder_indices(100, (1.5,), hda.derive_rng(1, "z"))
    with pytest.raises(ValueError):
        # 1/1000 of 100 respondents rounds to nobody
        hda.ladder_indices(100, (0.001,), hda.derive_rng(1, "z"))


# --------------------------------------------------------------------------
# 2. the common cell set
# --------------------------------------------------------------------------

def test_common_cells_is_the_intersection_and_not_any_near_miss():
    """Four candidate answers, driven apart on hand-built sets.

    The columns are built so that the intersection, the union, the largest set
    and the dearest (last) column's set are four DIFFERENT answers, which is the
    only configuration in which this assertion has content.
    """
    cheap = {("a", "Q1"), ("b", "Q1")}
    middle = {("a", "Q1"), ("b", "Q1"), ("c", "Q1")}
    dear = {("a", "Q1"), ("c", "Q1"), ("d", "Q1"), ("e", "Q1")}
    got = hda.common_cells([cheap, middle, dear])

    assert got == [("a", "Q1")]
    assert got != sorted(cheap | middle | dear), "that is the union"
    assert got != sorted(dear), "that is the dearest column's set"
    assert got != sorted(max((cheap, middle, dear), key=len)), \
        "that is the largest column's set"
    assert got != sorted(min((cheap, middle, dear), key=len)), \
        "that is the cheapest column's set"


def test_common_cells_of_one_column_is_that_column():
    assert hda.common_cells([{("a", "Q")}]) == [("a", "Q")]


def test_common_cells_refuses_no_columns():
    with pytest.raises(ValueError):
        hda.common_cells([])


def test_common_cells_can_be_empty_without_raising():
    """Disjoint columns intersect to nothing, and that is a result, not an error.

    The script aborts on it by its own check; the helper must report it rather
    than raise, so the abort message can say what happened.
    """
    assert hda.common_cells([{("a", "Q")}, {("b", "Q")}]) == []


# --------------------------------------------------------------------------
# 3. the tolerance classifier
# --------------------------------------------------------------------------

def _summary(lo, hi):
    """The minimum a classifier reads: an interval and a well-defined flag."""
    return {"ci": [lo, hi], "interval_well_defined": True,
            "point": 0.5 * (lo + hi)}


def test_classify_moved_when_the_interval_excludes_zero():
    got = hda.classify_pair(_summary(0.8, 1.2), tau=0.5)
    assert got["label"] == "MOVED"
    assert got["excludes_zero"] is True
    assert got["interval_within_tolerance"] is False


def test_classify_stable_when_the_interval_sits_inside_the_tolerance():
    got = hda.classify_pair(_summary(-0.2, 0.3), tau=0.5)
    assert got["label"] == "STABLE_AT_TOLERANCE"
    assert got["excludes_zero"] is False
    assert got["interval_within_tolerance"] is True


def test_classify_inconclusive_when_it_contains_zero_and_overruns_the_tolerance():
    """The case the registration insists must not be counted as stability."""
    got = hda.classify_pair(_summary(-0.9, 0.7), tau=0.5)
    assert got["label"] == "INCONCLUSIVE"
    assert got["excludes_zero"] is False
    assert got["interval_within_tolerance"] is False


def test_classify_is_exact_at_the_tolerance_boundary():
    """An interval touching +/- tau is inside it; a hair past is not."""
    assert hda.classify_pair(_summary(-0.5, 0.5), tau=0.5)["label"] \
        == "STABLE_AT_TOLERANCE"
    assert hda.classify_pair(_summary(-0.5, 0.5000001), tau=0.5)["label"] \
        == "INCONCLUSIVE"


def test_classify_resolves_the_registration_ambiguity_to_moved():
    """An interval excluding zero AND inside the tolerance satisfies both
    outcome 1 and outcome 2 as the registration words them.

    The script calls it MOVED, which is the order the outcomes are listed and
    the conservative reading -- it can only make an onset harder to claim. Both
    primitives come back so the other reading is visible in the artefact rather
    than lost. Pinned here because a silent flip either way would move an onset.
    """
    got = hda.classify_pair(_summary(0.05, 0.2), tau=0.5)
    assert got["label"] == "MOVED"
    assert got["excludes_zero"] is True
    assert got["interval_within_tolerance"] is True
    assert "_rule_ambiguity" in got


def test_classify_reports_not_measured_rather_than_false():
    """"Not measured" and "not resolved" are different states."""
    for bad in (None, {"ci": None, "interval_well_defined": False},
                {"ci": [0.0, 0.1], "interval_well_defined": False,
                 "degenerate": "zero-width interval"}):
        got = hda.classify_pair(bad, tau=0.5)
        assert got["label"] == "NOT_MEASURED"
        assert got["excludes_zero"] is None
        assert got["interval_within_tolerance"] is None


# --------------------------------------------------------------------------
# 4. the onset rule
# --------------------------------------------------------------------------

FRACS = (1 / 32, 1 / 8, 1 / 2, 1.0)
S, M, I = "STABLE_AT_TOLERANCE", "MOVED", "INCONCLUSIVE"


def test_onset_is_the_cheapest_fraction_with_everything_above_it_stable():
    assert hda.onset_fraction([S, S, S], FRACS) == FRACS[0]
    assert hda.onset_fraction([M, S, S], FRACS) == FRACS[1]
    assert hda.onset_fraction([M, M, S], FRACS) == FRACS[2]


def test_an_inconclusive_pair_disqualifies_an_onset_like_a_moved_one():
    """The whole point of the amendment: non-rejection is not invariance.

    A rule written as "no adjacent pair resolves away from zero" would return
    the cheapest fraction for both of these, which is the defect the tolerance
    was registered to fix.
    """
    assert hda.onset_fraction([I, S, S], FRACS) == FRACS[1]
    assert hda.onset_fraction([S, I, S], FRACS) == FRACS[2]
    assert hda.onset_fraction([S, S, I], FRACS) is None


def test_no_onset_returns_none_and_never_the_dearest_fraction():
    """The dearest rung has nothing above it, so it is not a candidate.

    None is the registration's outcome 2 -- the series settles nowhere in this
    ladder and the stability claim is model-only -- and returning the top
    fraction instead would read as stability at the full sample.
    """
    assert hda.onset_fraction([M, M, M], FRACS) is None
    assert hda.onset_fraction([S, S, M], FRACS) is None
    assert hda.onset_fraction([I, I, I], FRACS) is None
    assert hda.onset_fraction(["NOT_MEASURED", S, S], FRACS) == FRACS[1]


def test_onset_refuses_a_mismatched_label_count():
    with pytest.raises(ValueError):
        hda.onset_fraction([S, S], FRACS)


# --------------------------------------------------------------------------
# 5. the paired bootstrap
# --------------------------------------------------------------------------

def _draw_list(stems, n, seed=5):
    uniq, idx = cu.stem_index(np.asarray(stems))
    rng = np.random.default_rng(seed)
    return idx, [rng.choice(uniq, size=len(uniq), replace=True)
                 for _ in range(n)]


def test_paired_bootstrap_on_a_constant_offset_has_zero_width():
    """Correlation 1 by construction: b = a + 0.3 cell for cell.

    Every replicate must then difference to exactly 0.3, so the paired interval
    has zero width while quadrature on the two separate SEs is strictly
    positive. That gap IS the error a second, independent bootstrap would make,
    and `se_if_columns_independent` is reported so its size is visible.
    """
    stems = ["Q1"] * 5 + ["Q2"] * 5 + ["Q3"] * 5
    a = np.linspace(0.5, 2.0, 15)
    b = a + 0.3
    idx, draws = _draw_list(stems, 400)
    got = hda.paired_columns_delta(idx, a, b, draws, what="offset")

    assert got["point"] == pytest.approx(0.3)
    assert got["se"] == pytest.approx(0.0, abs=1e-12)
    assert got["correlation_between_columns"] == pytest.approx(1.0)
    assert got["se_if_columns_independent"] > 0.0
    # Width is zero to floating point, not exactly: the two columns' medians are
    # computed independently, so they differ by the last bit. The exactly-zero
    # case is driven in test_paired_bootstrap_uses_one_draw_for_both_columns.
    assert got["width"] == pytest.approx(0.0, abs=1e-12)


def test_paired_bootstrap_beats_quadrature_on_co_moving_columns():
    """Two columns that move together: the paired SE must be the smaller.

    This is the only reason the design is paired. A column pair with a real
    positive correlation has a difference SE below quadrature on its two
    marginal SEs, and reporting the quadrature value would overstate the
    interval in a direction nothing else in the artefact would reveal.
    """
    rng = np.random.default_rng(0)
    stems = np.repeat([f"Q{i}" for i in range(12)], 6)
    shared = rng.normal(size=stems.size)
    a = shared + 0.2 * rng.normal(size=stems.size)
    b = shared + 0.2 * rng.normal(size=stems.size) + 0.4
    idx, draws = _draw_list(stems, 2000, seed=1)
    got = hda.paired_columns_delta(idx, a, b, draws, what="co-moving")

    assert got["correlation_between_columns"] > 0.8
    assert got["se"] < got["se_if_columns_independent"]
    assert got["point"] == pytest.approx(float(np.median(b))
                                         - float(np.median(a)))


def test_paired_bootstrap_on_independent_columns_matches_quadrature():
    """The negative control: with no correlation the two SEs must agree.

    Without this the previous test could pass on a function that always returns
    a smaller number, for instance by dividing by two.
    """
    rng = np.random.default_rng(2)
    stems = np.repeat([f"Q{i}" for i in range(20)], 8)
    a = rng.normal(size=stems.size)
    b = rng.normal(size=stems.size)
    idx, draws = _draw_list(stems, 4000, seed=3)
    got = hda.paired_columns_delta(idx, a, b, draws, what="independent")

    assert abs(got["correlation_between_columns"]) < 0.2
    assert got["se"] == pytest.approx(got["se_if_columns_independent"],
                                      rel=0.15)


def test_paired_bootstrap_refuses_columns_on_different_rows():
    idx, draws = _draw_list(["Q1", "Q1", "Q2", "Q2"], 10)
    with pytest.raises(ValueError):
        hda.paired_columns_delta(idx, np.zeros(4), np.zeros(3), draws,
                                 what="mismatched")


def test_paired_bootstrap_uses_one_draw_for_both_columns():
    """Driven, not asserted: identical columns must difference to exactly zero.

    On a shared draw list the difference is zero on every replicate whatever the
    draw is. On two different draw lists it cannot be, which is the negative
    control that stops this passing vacuously.
    """
    stems = np.repeat(["Q1", "Q2", "Q3"], 7)
    v = np.random.default_rng(4).normal(size=stems.size)
    idx, draws = _draw_list(stems, 500, seed=6)
    shared = hda.paired_columns_delta(idx, v, v.copy(), draws, what="identical")
    assert shared["se"] == pytest.approx(0.0, abs=1e-12)

    _idx2, other = _draw_list(stems, 500, seed=7)
    sa = np.array([cu.median_over(v, idx, d) for d in draws])
    sb = np.array([cu.median_over(v, idx, d) for d in other])
    assert float(np.std(sb - sa, ddof=1)) > 0.0


# --------------------------------------------------------------------------
# the across-draw spread, which the bootstrap cannot see
# --------------------------------------------------------------------------

def test_spread_reports_zero_for_a_degenerate_draw_set():
    """f = 1 has one realisation, so its raw column's spread is exactly zero.

    Zero here is a measurement and not a missing value, which is why it must not
    come back as None.
    """
    got = hda.spread([1.5] * 20)
    assert got["n_draws"] == 20
    assert got["sd"] == 0.0
    assert got["range"] == 0.0


def test_spread_ignores_missing_draws_rather_than_poisoning_the_sd():
    got = hda.spread([1.0, 2.0, None, float("nan"), 3.0])
    assert got["n_draws"] == 3
    assert got["mean"] == pytest.approx(2.0)


def test_spread_of_nothing_is_not_a_number():
    got = hda.spread([None, float("nan")])
    assert got["n_draws"] == 0
    assert got["sd"] is None


# --------------------------------------------------------------------------
# the constants are derived, not chosen
# --------------------------------------------------------------------------

def test_tau_is_half_the_separation_of_the_planted_truths():
    """Derived from the plants, with nothing from the result set in it."""
    assert hda.TAU == pytest.approx(0.5 * (pa.ADDITIVE_TRUTH
                                           - pa.COLLAPSE_TRUTH))
    assert hda.TAU == pytest.approx(0.5)


def test_the_mde_multiplier_is_the_repository_s_own():
    """Imported, not typed, so rule 7's multiplier cannot drift in one file."""
    assert cf.MDE_MULTIPLIER == 2.80
    assert hda.MDE_MULTIPLIER is cf.MDE_MULTIPLIER


def test_the_ladder_and_the_draw_count_are_the_registered_ones():
    """Held against the pre-registration's own words, not against a memory.

    A constant that drifted from docs/PILOT.md would make the run unregistered
    while still looking pre-registered, which is the one failure mode a
    pre-registration cannot survive.
    """
    text = PILOT.read_text()
    head = "## PRE-REGISTERED: a density axis for the human side"
    assert head in text, "the pre-registration section is missing"
    section = text.split(head, 1)[1].split("\n## ", 1)[0]
    assert "f = 1/32, 1/8, 1/2, 1" in section
    assert "Twenty independent draws per fraction" in section
    assert hda.DRAWS == 20
    assert [hda.FRACTION_LABELS[f] for f in hda.FRACTIONS] == \
        ["1/32", "1/8", "1/2", "1"]
    # a 32-fold span in respondents, which is what the section claims
    assert max(hda.FRACTIONS) / min(hda.FRACTIONS) == pytest.approx(32.0)


def test_the_model_regressor_counts_are_read_from_the_committed_grid():
    """Not typed here: the comparison must span the paper's own grid."""
    if not (ROOT / "results" / "pilot" / "correction_invariance.json").exists():
        pytest.skip("correction_invariance.json absent")
    assert hda.model_regressor_counts() == (1, 4, 24)


# --------------------------------------------------------------------------
# the answer block a table builder reads
# --------------------------------------------------------------------------

def _fake_inputs():
    """A whole run's worth of blocks, hand-built, with a known answer.

    The cheap pair moves, the two dearer pairs are stable, so the onset is the
    middle fraction and the registered outcome is 1.
    """
    fracs = list(hda.FRACTIONS)
    order = ["1/32 -> 1/8", "1/8 -> 1/2", "1/2 -> 1"]
    pairs = {"_order": order}
    for variant in hda.VARIANTS:
        pairs[variant] = {
            order[0]: {"classification": {"label": M}},
            order[1]: {"classification": {"label": S}},
            order[2]: {"classification": {"label": S}}}
    per_fraction = {}
    for f in fracs:
        per_fraction[f] = {}
        for variant in hda.VARIANTS:
            per_fraction[f][variant] = {
                "corrected_common": {"point": 1.95,
                                     "across_draws": {"sd": 0.01}},
                "corrected_own": {"point": 1.99,
                                  "across_draws": {"sd": 0.02}},
                "corrected_common_vs_collapse": {"resolved": True},
                "corrected_common_vs_additive": {"label": "CONTAINS"},
                "spread_the_prose_must_quote": "within_draw",
                "spread_the_prose_must_quote_own_cells": "across_draw",
                "cell_set_shift": {"common_minus_own": -0.04},
                "calibrated_range": {
                    "measured_within_calibrated_range": f >= 0.5,
                    "share_of_draws_in_range_common": 1.0 if f >= 0.5 else 0.0}}
    reliability = {
        "human": {hda.FRACTION_LABELS[f]: {"point": 0.3 + 0.2 * i}
                  for i, f in enumerate(fracs)},
        "model": {"range": [0.25, 0.89]},
        "human_span_covers_model_span": True}
    raw_insensitive = {"insensitive": False, "point": -0.11}
    return per_fraction, pairs, reliability, raw_insensitive


def test_build_answer_returns_the_fields_a_table_builder_reads():
    per_fraction, pairs, reliability, raw = _fake_inputs()
    onsets = {v: hda.FRACTIONS[1] for v in hda.VARIANTS}
    got = hda.build_answer(per_fraction, pairs, onsets, reliability, raw)

    for variant in hda.VARIANTS:
        block = got[variant]
        assert block["human_correction_has_an_onset"] is True
        assert block["onset_fraction_label"] == "1/8"
        assert block["any_adjacent_pair_moved"] is True
        assert block["every_adjacent_pair_stable"] is False
        assert block["corrected_at_full_sample_common_cells"] == 1.95
        assert block["registered_outcome"].startswith("1 --")
    assert got["raw_budget_insensitive_to_density"] is False
    assert set(got["human_reliability_by_fraction"]) == {"1/32", "1/8", "1/2",
                                                         "1"}
    assert got["model_reliability_range"] == [0.25, 0.89]
    # the verdict is per LEG, because the two legs can disagree and quoting
    # only one of them would hide the disagreement
    for variant in hda.VARIANTS:
        leg = got["across_draw_spread_exceeds_within_draw_interval"]["1/2"][
            variant]
        assert leg["common_cells"] is False
        assert leg["own_cells"] is True
    assert got["cell_set_shift_common_minus_own"]["1/2"][hda.VARIANTS[0]] \
        == pytest.approx(-0.04)
    # the extrapolation caveat: the cheapest fraction whose MEASURED budget
    # still sits between its own two recovered plant points
    for variant in hda.VARIANTS:
        rng_ = got[variant]["measured_within_calibrated_range"]
        assert rng_ == {"1/32": False, "1/8": False, "1/2": True, "1": True}
        assert got[variant][
            "cheapest_fraction_inside_its_own_calibrated_range"] == "1/2"


def test_build_answer_names_outcome_two_when_there_is_no_onset():
    """The absence of an onset is a finding with its own registered wording."""
    per_fraction, pairs, reliability, raw = _fake_inputs()
    for variant in hda.VARIANTS:
        pairs[variant]["1/2 -> 1"]["classification"]["label"] = I
    onsets = {v: None for v in hda.VARIANTS}
    got = hda.build_answer(per_fraction, pairs, onsets, reliability, raw)
    for variant in hda.VARIANTS:
        assert got[variant]["human_correction_has_an_onset"] is False
        assert got[variant]["onset_fraction"] is None
        assert got[variant]["registered_outcome"].startswith("2 --")
        assert "MODEL-ONLY" in got[variant]["registered_outcome"]


# --------------------------------------------------------------------------
# the written artefact, so it cannot go stale in place
# --------------------------------------------------------------------------

def test_the_artefact_carries_the_house_fields_and_the_answer_block():
    if not ARTEFACT.exists():
        pytest.skip(f"{ARTEFACT} not written yet; run "
                    "scripts/run_human_density_axis.py")
    got = json.loads(ARTEFACT.read_text())
    for key in ("_what", "_prompted_by", "_seed", "_seed_derivation", "_design",
                "_clustering", "_mde", "_preregistration", "_not_covered",
                "_tolerance", "reproduction", "cell_sets", "fractions",
                "adjacent_pairs", "onset", "reliability", "answer"):
        assert key in got, f"missing house field {key}"

    answer = got["answer"]
    for variant in hda.VARIANTS:
        block = answer[variant]
        for key in ("human_correction_has_an_onset", "onset_fraction",
                    "onset_fraction_label", "adjacent_classifications",
                    "every_adjacent_pair_stable", "any_adjacent_pair_moved",
                    "any_adjacent_pair_inconclusive",
                    "corrected_at_full_sample_common_cells",
                    "registered_outcome"):
            assert key in block, f"missing answer field {variant}/{key}"
        assert isinstance(block["human_correction_has_an_onset"], bool)
    for key in ("raw_budget_insensitive_to_density",
                "across_draw_spread_exceeds_within_draw_interval",
                "human_reliability_by_fraction", "model_reliability_range"):
        assert key in answer, f"missing answer field {key}"


def test_the_artefact_s_reproduction_preconditions_passed():
    """The top rung reproduces the committed measurement, or the run is void."""
    if not ARTEFACT.exists():
        pytest.skip(f"{ARTEFACT} not written yet")
    repro = json.loads(ARTEFACT.read_text())["reproduction"]
    assert repro["raw_column_at_f1"]["ok"] is True
    assert repro["raw_column_at_f1"]["worst_abs_diff_per_cell"] == 0.0
    assert repro["committed_human_calibration"]["ok"] is True
    assert repro["committed_human_calibration"][
        "fits_by_cell_is_the_committed_loop"] is True
    # the corrected column at f = 1 is the committed figure plus one draw of
    # replay Monte-Carlo noise, and the artefact must price that rather than
    # claim an exactness the derived seeds do not give it
    mc = repro["corrected_at_f1_against_committed"]
    assert mc["across_draw_sd_at_f1"] > 0.0
    assert mc["difference_in_across_draw_sds"] < 3.0, \
        "the f = 1 corrected column is further from the committed figure than " \
        "the replay's own noise explains"


def test_the_artefact_s_onset_agrees_with_its_own_classifications():
    """The answer block must not disagree with the table it summarises."""
    if not ARTEFACT.exists():
        pytest.skip(f"{ARTEFACT} not written yet")
    got = json.loads(ARTEFACT.read_text())
    order = got["adjacent_pairs"]["_order"]
    for variant in hda.VARIANTS:
        labels = [got["adjacent_pairs"][variant][k]["classification"]["label"]
                  for k in order]
        assert labels == got["onset"][variant]["labels"]
        want = hda.onset_fraction(labels, list(hda.FRACTIONS))
        assert got["onset"][variant]["fraction"] == want
        assert got["answer"][variant]["onset_fraction"] == want


def test_the_artefact_holds_no_respondent_level_record():
    """CLAUDE.md: nothing respondent-level may be committed.

    A subsample is 937 to 29,999 integers; the artefact's longest numeric list
    is a per-draw slope series at twenty entries. Anything respondent-length
    would be visible as a long list of integers, so that is what is checked
    rather than merely asserted in prose.
    """
    if not ARTEFACT.exists():
        pytest.skip(f"{ARTEFACT} not written yet")
    got = json.loads(ARTEFACT.read_text())
    offenders = []

    def walk(node, path):
        if isinstance(node, dict):
            for k, v in node.items():
                walk(v, f"{path}/{k}")
        elif isinstance(node, list):
            if len(node) > 200:
                offenders.append((path, len(node)))
            for i, v in enumerate(node[:5]):
                walk(v, f"{path}[{i}]")

    walk(got, "")
    assert not offenders, f"suspiciously long lists: {offenders}"
