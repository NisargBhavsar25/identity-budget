"""The DERIVED macros that assert an invariant, checked by breaking it.

WHY THIS FILE EXISTS

Some macros in `scripts/build_paper_numbers.py` do not read a field; they assert
something about more than one field and call `_die()` when the assertion stops
holding. The point of that construction is that a sentence which speaks for two
quantities fails the build rather than printing one of them in silence.

An untested `_die()` is the same thing it was built to prevent. If the `else`
branch is unreachable, or the comparison is between the wrong two fields, the
macro still prints the right number today and still says nothing when the
invariant breaks. So each one below is exercised twice: once on the artefact as
committed, where it must return the value, and once on a MUTATED copy where it
must raise.

The mutation is applied to an in-memory copy. `results/**` is append-only and
nothing here writes to it.
"""

from __future__ import annotations

import copy
import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import build_paper_numbers as bpn  # noqa: E402


def derived(name: str):
    """The (name, lambda, formatter, description) entry for one DERIVED macro."""
    matches = [e for e in bpn.DERIVED if e[0] == name]
    assert len(matches) == 1, f"{name}: {len(matches)} entries in DERIVED"
    return matches[0]


def artefacts(*stems: str) -> dict:
    """The committed artefacts a lambda reads, keyed the way the builder keys them."""
    out = {}
    for stem in stems:
        path = ROOT / "results" / "pilot" / f"{stem}.json"
        out[stem] = json.loads(path.read_text())
    return out


# ------------------------------------------------- the observed-asymmetry name

# planted_blend.json holds the primary arm's observed per-cell asymmetry in two
# places, and until 2026-10-22 the paper printed one under each of two names, in
# the same \paragraph block, at the identical raw value.
# scripts/check_figure_collisions.py found it. The repair was one name plus this
# assertion, so a real divergence between the two fields becomes a build failure
# instead of a silent re-convergence on whichever field the prose reached for.
VERDICT_FIELD = ("verdict", "exact", "model", "observed_absdiff")
OBSERVED_FIELD = ("observed", "model", "absdiff", "point")


def _at(doc: dict, field: tuple[str, ...]):
    for key in field:
        doc = doc[key]
    return doc


def _set(doc: dict, field: tuple[str, ...], value) -> None:
    for key in field[:-1]:
        doc = doc[key]
    doc[field[-1]] = value


def test_the_two_absdiff_fields_do_agree_in_the_committed_artefact():
    J = artefacts("planted_blend")
    assert _at(J["planted_blend"], VERDICT_FIELD) == _at(J["planted_blend"], OBSERVED_FIELD)


def test_observed_absdiff_returns_the_observed_field_as_committed():
    _, fn, _, _ = derived("ObservedAbsdiff")
    J = artefacts("planted_blend")
    assert fn(J) == _at(J["planted_blend"], OBSERVED_FIELD)


@pytest.mark.parametrize("field", [VERDICT_FIELD, OBSERVED_FIELD])
def test_observed_absdiff_dies_when_the_two_fields_diverge(field):
    """Either side moving must fail the build, not just the one we read."""
    _, fn, _, _ = derived("ObservedAbsdiff")
    J = copy.deepcopy(artefacts("planted_blend"))
    _set(J["planted_blend"], field, _at(J["planted_blend"], field) + 0.5)
    with pytest.raises(SystemExit) as caught:
        fn(J)
    assert "observed_absdiff" in str(caught.value)


def test_the_retired_duplicate_names_are_gone_from_the_registry():
    """One source field under two names is what this repair removed.

    \\CollapseAnchorModel and \\AdditiveAnchorModel read the same two fields as
    \\PlantedCollapseModel and \\PlantedAdditiveModel, and \\BlendObservedAbsdiff
    read the second absdiff field. A later edit that reintroduces any of them
    would restore the defect without failing anything else.
    """
    names = {e[0] for e in bpn.FIGURES} | {e[0] for e in bpn.DERIVED}
    for gone in ("CollapseAnchorModel", "AdditiveAnchorModel", "BlendObservedAbsdiff"):
        assert gone not in names, (
            f"{gone} is back in the registry; it duplicates a field another "
            f"macro already reads, which scripts/check_figure_collisions.py "
            f"reports as a duplicate macro rather than a collision")


# ---------------------------------------------- the split-half relation claim

# \MistralBHalfRelation asserts in words that Mistral B's two split halves'
# model-budget intervals EXCLUDE each other, which is the rule 5 disclosure in
# Limitations. If they ever agree, the disclosure may be withdrawable, and that
# is a sentence somebody has to write by hand rather than a macro that quietly
# changes a word.
HALF = ("arms", "mistral_b", "split_half", "agreement", "all_items", "model_budget")


def test_mistral_b_half_relation_reads_mutually_exclusive_as_committed():
    _, fn, _, _ = derived("MistralBHalfRelation")
    J = artefacts("common_item_basis_4arms")
    assert fn(J) == "mutually exclusive"


@pytest.mark.parametrize("key,value", [("agree", True),
                                       ("a_inside_b_ci", True),
                                       ("b_inside_a_ci", True)])
def test_mistral_b_half_relation_dies_when_the_halves_stop_excluding(key, value):
    _, fn, _, _ = derived("MistralBHalfRelation")
    J = copy.deepcopy(artefacts("common_item_basis_4arms"))
    _set(J["common_item_basis_4arms"], HALF + (key,), value)
    with pytest.raises(SystemExit) as caught:
        fn(J)
    assert "EXCLUDE" in str(caught.value)


# -------------------------------------------- the human side's one-sided claim

# 2026-10-23. The reviewer's answer to Q1 says the human limb's statement must
# be one-sided: the measured budget is indistinguishable from, or exceeds, what
# the pipeline returns for a planted two. Two macros carry that.
#
# \HumanBudgetClassical divides a measured budget by a measured reliability
# ratio, and those come from two different artefacts. The division is only
# meaningful while both are on one basis, which nothing else in the build
# checks, so the macro checks it.
#
# \HumanRouteLowest is the relation itself. It returns the lowest of the three
# corrected routes and refuses to return anything if that route has drifted
# further below two than the standard error on the anchor the inversion
# interpolates toward.
BUDGET_STEMS = ("matched", "UNFILTERED, leave-3-out", "human_budget", "n_stems")
RELIABILITY_STEMS = ("headline", "reliability_ratio_human", "n_stems")

HUMAN_SOURCES = ("depth2_snr_pop24_cal", "attenuation_unification",
                 "planted_additive_paired", "stacked_eiv", "planted_additive")


def test_the_closed_form_route_is_on_the_same_stems_as_committed():
    J = artefacts("depth2_snr_pop24_cal", "attenuation_unification")
    assert (_at(J["depth2_snr_pop24_cal"], BUDGET_STEMS)
            == _at(J["attenuation_unification"], RELIABILITY_STEMS))


def test_the_closed_form_route_divides_the_two_committed_fields():
    _, fn, _, _ = derived("HumanBudgetClassical")
    J = artefacts("depth2_snr_pop24_cal", "attenuation_unification")
    expected = (J["depth2_snr_pop24_cal"]["matched"]["UNFILTERED, leave-3-out"]
                 ["human_budget"]["point"]
                / J["attenuation_unification"]["headline"]
                   ["reliability_ratio_human"]["point"])
    assert fn(J) == expected
    assert 2.0 < fn(J) < 2.1


@pytest.mark.parametrize("stem,field", [
    ("depth2_snr_pop24_cal", BUDGET_STEMS),
    ("attenuation_unification", RELIABILITY_STEMS),
])
def test_the_closed_form_route_dies_when_the_bases_part(stem, field):
    """Either side's stem count moving must fail the build, not just one."""
    _, fn, _, _ = derived("HumanBudgetClassical")
    J = copy.deepcopy(artefacts("depth2_snr_pop24_cal", "attenuation_unification"))
    _set(J[stem], field, _at(J[stem], field) + 1)
    with pytest.raises(SystemExit) as caught:
        fn(J)
    assert "same number of stems" in str(caught.value)


# THE FOUR TESTS THAT WERE HERE ARE GONE, 2026-10-23, with the guard they
# covered. \HumanRouteLowest's first version required every corrected route to
# sit within the additive anchor's own standard error of two, which is the
# one-sided reading the answer to Q1 asked for. The nested refit landed the same
# day, its route sits 0.17 below two, and the sentence those tests defended is
# not in the paper any more. The replacement guard and its tests are at the end
# of this file, under "the four routes, and the floor". A guard whose claim has
# been withdrawn is deleted with the claim; keeping it green would have meant
# weakening it until it passed.


# ------------------------------------------------- the ladder's other cell set

# The question we sent said the two cell sets disagree about whether the human
# inversion interpolates or extrapolates, and that we could not find a
# principled reason to prefer one. The answer is that the disagreement runs
# toward the LARGER human figure.
#
# THE GUARD CHANGED ON 2026-10-23 NIGHT, when the ladder's own plant was refit
# and the old guard fired. The old one asserted the mechanism: that the ladder's
# measurement sits above its own additive anchor, so the inversion there returns
# more than two. The refit raised every anchor, the measurement now sits BELOW
# the anchor at full sample on the inherited plant, and the corrected value no
# longer brackets two from above. What survives is the sentence: the ladder's
# point still exceeds the headline plant's, on both variants, because the
# ladder's line is shallower. Four tests defended the old mechanism and are
# gone with it, and the two facts that replaced them are pinned below. A guard
# whose claim has been withdrawn is deleted with the claim; this one's claim was
# not withdrawn, so it is the guard that moved, and the macro's comment carries
# the reason.
LADDER = "human_density_axis_nested"
LADDER_COLLAPSE = ("corrected_common_vs_collapse", "label")
LADDER_SOURCES = (LADDER, "planted_additive_paired_nested")


def _full_sample(J: dict) -> dict:
    f = J[LADDER]["fractions"]
    return f[max(f, key=lambda k: f[k]["fraction"])]


def _headline(J: dict) -> float:
    return (J["planted_additive_paired_nested"]["human_budget"]
             ["deattenuated"]["point"])


def test_the_ladder_basis_returns_the_full_sample_common_cell_value():
    _, fn, _, _ = derived("HumanLadderCorrected")
    J = artefacts(*LADDER_SOURCES)
    assert fn(J) == _full_sample(J)["exact"]["corrected_common"]["point"]
    assert fn(J) > _headline(J), "the sentence says this basis is the larger one"


@pytest.mark.parametrize("plant", ["exact", "shared"])
def test_the_ladder_basis_dies_when_either_plant_stops_clearing_the_headline(plant):
    """Both variants are load-bearing: the sentence speaks for the cell set."""
    _, fn, _, _ = derived("HumanLadderCorrected")
    J = copy.deepcopy(artefacts(*LADDER_SOURCES))
    _set(_full_sample(J)[plant], ("corrected_common", "point"), 1.0)
    with pytest.raises(SystemExit) as caught:
        fn(J)
    assert "no longer returns MORE than the headline" in str(caught.value)


@pytest.mark.parametrize("plant", ["exact", "shared"])
def test_the_ladder_basis_dies_when_a_plant_stops_clearing_collapse(plant):
    _, fn, _, _ = derived("HumanLadderCorrected")
    J = copy.deepcopy(artefacts(*LADDER_SOURCES))
    _set(_full_sample(J)[plant], LADDER_COLLAPSE, "CONTAINS")
    with pytest.raises(SystemExit) as caught:
        fn(J)
    assert "no longer returns MORE than the headline" in str(caught.value)


def test_the_headline_figure_is_the_comparison_and_not_the_literal_two():
    """Raising the headline above the ladder has to fire the guard.

    Without this the guard could still be comparing against two, which is what
    it used to do through the additive label, and it would be green today.
    """
    _, fn, _, _ = derived("HumanLadderCorrected")
    J = copy.deepcopy(artefacts(*LADDER_SOURCES))
    _set(J["planted_additive_paired_nested"],
         ("human_budget", "deattenuated", "point"), 2.5)
    with pytest.raises(SystemExit) as caught:
        fn(J)
    assert "2.5000" in str(caught.value)


def test_the_measurement_now_sits_below_the_refitted_anchor():
    """The fact that retired the old guard, pinned where a reader will see it.

    On the inherited plant at full sample the ladder's raw budget is BELOW its
    own refitted additive anchor, which is why the old mechanism claim could not
    be reworded into the new guard.
    """
    J = artefacts(LADDER)
    rng = _full_sample(J)["exact"]["calibrated_range"]
    assert rng["measured_raw_budget"] < rng["additive_anchor_mean"]


def test_the_full_sample_is_now_inside_its_calibrated_range():
    """And the consequence: the refitted plant brackets the measurement there.

    No rung of the ladder was inside its own calibrated range on the superseded
    plant. The macro prints this, and it is the one place the refit turned the
    ladder's extrapolation into an interpolation.
    """
    _, fn, _, _ = derived("HumanDensityFullSampleInRange")
    J = artefacts(LADDER)
    assert fn(J) is True
    assert (_full_sample(J)["exact"]["calibrated_range"]
            ["measured_within_calibrated_range"]) is True


def test_the_thinned_rungs_are_still_all_outside():
    r"""\HumanDensityInRange speaks for the THINNED rungs only, since the full
    sample stopped agreeing with them."""
    _, fn, _, _ = derived("HumanDensityInRange")
    J = artefacts(LADDER)
    assert fn(J) is False
    inside = J[LADDER]["answer"]["exact"]["measured_within_calibrated_range"]
    thinned = [v for label, v in inside.items()
               if J[LADDER]["fractions"][label]["fraction"] < 1.0]
    assert thinned and not any(thinned)


def test_the_ladder_basis_takes_the_largest_fraction_and_not_a_named_key():
    """A change to the registered ladder must move this macro, not break it.

    Written the other way round first, by deleting the full-sample rung, and
    that mutation made the macro DIE rather than fall back. The fraction
    selection is tested by adding a rung instead.
    """
    J = copy.deepcopy(artefacts(*LADDER_SOURCES))
    rungs = J[LADDER]["fractions"]
    added = copy.deepcopy(rungs["1"])
    added["fraction"] = 2.0
    added["exact"]["corrected_common"]["point"] = 2.5
    added["shared"]["corrected_common"]["point"] = 2.5
    rungs["doubled"] = added
    _, fn, _, _ = derived("HumanLadderCorrected")
    assert fn(J) == 2.5


# ------------------------------- the cheap column's interval against its span

# \CheapIntervalOverSpan is the ratio two sections lean on in words: at one
# generation per profile the measurement's own interval is WIDER than the whole
# distance between the two planted truths, so a raw reading cannot tell them
# apart. That sentence is what licenses the conditional claim about the source
# study's reported budget, and the ratio is the only thing standing behind it.
CHEAP = ("arms", "gemma_c", "grid", "R=1,Rp=1")
CHEAP_CI = CHEAP + ("budget_naive", "ci")
CHEAP_SLOPE = CHEAP + ("calibration", "shared", "slope")


def test_the_cheap_ratio_exceeds_one_as_committed():
    _, fn, _, _ = derived("CheapIntervalOverSpan")
    J = artefacts("generation_factorial")
    assert fn(J) > 1.0


def test_the_cheap_ratio_dies_when_the_interval_narrows_inside_the_span():
    """A narrower interval is good news and a different paper."""
    _, fn, _, _ = derived("CheapIntervalOverSpan")
    J = copy.deepcopy(artefacts("generation_factorial"))
    lo = _at(J["generation_factorial"], CHEAP_CI)[0]
    _set(J["generation_factorial"], CHEAP_CI, [lo, lo + 0.05])
    with pytest.raises(SystemExit) as caught:
        fn(J)
    assert "cannot tell the truths apart" in str(caught.value)


def test_the_cheap_ratio_dies_when_the_plant_separates_the_truths():
    """The other way for the sentence to go false: a steeper calibration."""
    _, fn, _, _ = derived("CheapIntervalOverSpan")
    J = copy.deepcopy(artefacts("generation_factorial"))
    _set(J["generation_factorial"], CHEAP_SLOPE, 0.9)
    with pytest.raises(SystemExit) as caught:
        fn(J)
    assert "cannot tell the truths apart" in str(caught.value)


def test_the_cheap_ratio_reads_the_shared_plant_and_not_the_classical_one():
    """On the classical plant the measurement DOES discriminate, and 4.1 says so.

    The exact plant's span at that column is 0.367 against the shared plant's
    0.149, so reading the wrong variant here would more than halve the ratio and
    the sentence would be describing the plant the paper says omits a term.
    """
    _, fn, _, _ = derived("CheapIntervalOverSpan")
    J = artefacts("generation_factorial")
    shared = _at(J["generation_factorial"], CHEAP_SLOPE)
    exact = _at(J["generation_factorial"], CHEAP + ("calibration", "exact", "slope"))
    assert shared < exact
    ci = _at(J["generation_factorial"], CHEAP_CI)
    assert fn(J) == pytest.approx((ci[1] - ci[0]) / shared)


# ------------------------------------------------- the nested plant's refit

# 2026-10-23. The refit's paragraph asserts a pair: the nested plant recovers a
# planted two HIGHER than the independent one, and the ceiling therefore falls.
# \HumanCeilingMove carries both. The guard it replaced carried neither: the
# first version of the four-route macro required every route to sit within the
# anchor's standard error of two, which the refit falsified the same day, and a
# guard that excluded the refitted route would have gone on passing while the
# repository held the artefact that made the sentence false.
NESTED_SOURCES = ("planted_additive_nested", "planted_additive_paired_nested")
NESTED_ADD = ("legs", "nested", "additive", "point")
INDEP_ADD = ("legs", "independent", "additive", "point")


def test_the_move_is_downward_and_its_anchor_is_higher_as_committed():
    _, fn, _, _ = derived("HumanCeilingMove")
    J = artefacts(*NESTED_SOURCES)
    assert fn(J) < 0
    assert (_at(J["planted_additive_nested"], NESTED_ADD)
            > _at(J["planted_additive_nested"], INDEP_ADD))


def test_the_move_dies_when_the_nested_anchor_stops_being_higher():
    _, fn, _, _ = derived("HumanCeilingMove")
    J = copy.deepcopy(artefacts(*NESTED_SOURCES))
    _set(J["planted_additive_nested"], NESTED_ADD, 1.0)
    with pytest.raises(SystemExit) as caught:
        fn(J)
    assert "above the independent plant" in str(caught.value)


@pytest.mark.parametrize("field,value", [
    (("human_nested", "human_movement"), 0.2),
    (("human_nested", "direction_as_predicted"), False),
])
def test_the_move_dies_when_the_ceiling_stops_falling(field, value):
    _, fn, _, _ = derived("HumanCeilingMove")
    J = copy.deepcopy(artefacts(*NESTED_SOURCES))
    _set(J["planted_additive_paired_nested"], field, value)
    with pytest.raises(SystemExit) as caught:
        fn(J)
    assert "rewritten rather than reprinted" in str(caught.value)


# ----------------------------------------------- the four routes, and the floor

ROUTE_SOURCES = ("planted_additive_paired_nested", "planted_additive_paired",
                 "stacked_eiv", "depth2_snr_pop24_cal",
                 "attenuation_unification", "invariance_tolerance")


def test_the_three_routes_bracket_two_as_committed():
    """Three since the switch of 2026-10-23: the plant that draws its cells
    independently was the fourth, and once the refitted plant became the
    headline it stopped being a route to anything. It is the superseded basis."""
    import build_paper_numbers as b
    J = artefacts(*ROUTE_SOURCES)
    routes = b._human_routes(J)
    assert len(routes) == 3
    assert min(routes) < 2.0 < max(routes)
    assert (J["planted_additive_paired"]["human_budget"]["deattenuated"]["point"]
            not in routes), "the superseded plant is not one of the routes"


def test_the_margin_is_measured_from_the_refitted_plant():
    """The lowest route IS the refitted plant, and the margin is read off it."""
    import build_paper_numbers as b
    _, fn, _, _ = derived("HumanRouteFloorMargin")
    J = artefacts(*ROUTE_SOURCES)
    lowest = min(b._human_routes(J))
    assert lowest == (J["planted_additive_paired_nested"]["human_budget"]
                       ["deattenuated"]["point"])
    tau = J["invariance_tolerance"]["answer"]["tolerance"]
    assert fn(J) == pytest.approx(lowest - 1.0 - tau)


def test_the_floor_is_the_imported_tolerance_and_not_a_literal():
    """Half the planted separation, from the artefact that imports and halves it."""
    _, fn, _, _ = derived("HumanRouteFloorMargin")
    J = copy.deepcopy(artefacts(*ROUTE_SOURCES))
    _set(J["invariance_tolerance"], ("answer", "tolerance"), 0.9)
    with pytest.raises(SystemExit) as caught:
        fn(J)
    assert "about two rather than about one" in str(caught.value)


@pytest.mark.parametrize("stem,field", [
    ("planted_additive_paired_nested", ("human_budget", "deattenuated", "point")),
    ("stacked_eiv", ("estimates", "shared_baseline", "human_budget", "point")),
])
def test_any_route_collapsing_toward_one_fails_the_build(stem, field):
    _, fn, _, _ = derived("HumanRouteFloorMargin")
    J = copy.deepcopy(artefacts(*ROUTE_SOURCES))
    _set(J[stem], field, 1.2)
    with pytest.raises(SystemExit) as caught:
        fn(J)
    assert "about two rather than about one" in str(caught.value)


def test_the_correction_moves_the_gap_less_than_its_own_mde_as_committed():
    """The most favourable thing the refit says, so the one most worth guarding.

    On the plant that models the survey's nesting, de-attenuating both sides
    moves the gap by less than a hundredth, well inside the measured gap's own
    minimum detectable effect. 4.4 reads that as the result barely depending on
    the correction, which is a comparison and not a number.
    """
    _, fn, _, _ = derived("GapCorrectionMovesBy")
    J = artefacts("planted_additive_paired_nested", "depth2_snr_pop24_cal")
    g = J["planted_additive_paired_nested"]["gap"]
    assert fn(J) == g["deattenuated"]["point"] - g["measured"]["point"]
    # Against the MDE the prose prints, which is the gate artefact's.
    printed = (J["depth2_snr_pop24_cal"]["matched"]["UNFILTERED, leave-3-out"]
                ["gap_human_minus_model"]["mde"])
    assert abs(fn(J)) < printed / 10
    assert printed != g["measured"]["mde"], (
        "the two bootstraps agree to the third decimal and the guard has to "
        "name which one the sentence shows")


@pytest.mark.parametrize("field", [("deattenuated", "point"),
                                   ("measured", "point")])
def test_that_macro_dies_when_the_correction_starts_to_matter(field):
    _, fn, _, _ = derived("GapCorrectionMovesBy")
    J = copy.deepcopy(artefacts("planted_additive_paired_nested",
                                "depth2_snr_pop24_cal"))
    _set(J["planted_additive_paired_nested"]["gap"], field, 2.0)
    with pytest.raises(SystemExit) as caught:
        fn(J)
    assert "barely depends on the correction" in str(caught.value)


# ------------------------------------- the four plants, one construction
#
# \HumanTrueAcrossPlants prints the spread of the de-attenuated human budget
# over the four plants refit on 2026-10-23, and the sentence it carries reads
# that spread as agreement. A spread is only agreement while nothing is an
# outlier, so the macro dies unless every plant sits inside the headline
# plant's own interval.

PLANT_SOURCES = ("planted_additive_nested", "planted_additive_paired_nested",
                 "planted_blend_nested", "planted_blend_nested_gemma_b",
                 "planted_blend_nested_mistral_b")
BLEND_PATH = ("calibration", "nested", "exact", "human", "deattenuated")


def test_the_four_plants_agree_as_committed():
    _, fn, _, _ = derived("HumanTrueAcrossPlants")
    J = artefacts(*PLANT_SOURCES)
    got = fn(J)
    lo, hi = (J["planted_additive_paired_nested"]["human_budget"]
               ["deattenuated"]["ci"])
    assert 0.0 < got < hi - lo, "a spread wider than the interval is not agreement"


@pytest.mark.parametrize("stem", ["planted_blend_nested",
                                  "planted_blend_nested_gemma_b",
                                  "planted_blend_nested_mistral_b"])
def test_a_plant_outside_the_headline_interval_fails_the_build(stem):
    _, fn, _, _ = derived("HumanTrueAcrossPlants")
    J = copy.deepcopy(artefacts(*PLANT_SOURCES))
    _set(J[stem], BLEND_PATH, 2.4)
    with pytest.raises(SystemExit) as caught:
        fn(J)
    assert "no longer agree" in str(caught.value)


def test_the_headline_plant_itself_is_one_of_the_four():
    """Not four blend plants: the paired plant the paper's own figure comes from
    has to be in the comparison, or the spread is between three siblings and
    says nothing about the figure the paper prints."""
    _, fn, _, _ = derived("HumanTrueAcrossPlants")
    J = copy.deepcopy(artefacts(*PLANT_SOURCES))
    _set(J["planted_additive_nested"],
         ("legs", "nested", "deattenuated", "point"), 2.6)
    with pytest.raises(SystemExit) as caught:
        fn(J)
    assert "no longer agree" in str(caught.value)


def test_the_guard_reads_the_refitted_plants_own_interval():
    """Which interval the guard uses, pinned by widening it until an outlier passes.

    Without this the guard could be reading any interval in the repository and
    would still be green today. Widening the REFITTED plant's own interval to
    admit a 2.4 is what makes the macro return, so that interval is the one.
    """
    _, fn, _, _ = derived("HumanTrueAcrossPlants")
    J = copy.deepcopy(artefacts(*PLANT_SOURCES))
    _set(J["planted_blend_nested"], BLEND_PATH, 2.4)
    _set(J["planted_additive_paired_nested"],
         ("human_budget", "deattenuated", "ci"), [0.0, 3.0])
    assert fn(J) == pytest.approx(2.4 - min(
        J["planted_blend_nested_gemma_b"]["calibration"]["nested"]["exact"]
         ["human"]["deattenuated"],
        J["planted_blend_nested_mistral_b"]["calibration"]["nested"]["exact"]
         ["human"]["deattenuated"],
        J["planted_additive_nested"]["legs"]["nested"]["deattenuated"]["point"]))


# --------------------------- which plants reproduce the human stacked statistic
#
# Appendix B said "exactly one planted truth" and the artefact it cited said
# two, on the committed file as well as on the refitted one. The claim the
# artefacts do support is narrower and is now the macro: every plant that
# reproduces the statistic is an item-varying collapse.

TWOBYTWO = "estimator_2x2_nested"
HOLDING = ("legs", "nested", "containment", "shared", "stacked", "by_plant")


def test_two_item_varying_plants_hold_it_as_committed():
    _, fn, _, _ = derived("HumanStackedContainingPlantsWord")
    J = artefacts(TWOBYTWO)
    assert fn(J) == 2
    holding = [p for p, v in _at(J[TWOBYTWO], HOLDING).items()
               if v.get("contains_observed")]
    assert sorted(holding) == ["item_varying_coin", "item_varying_observed"]


def test_a_fixed_plant_holding_it_fails_the_build():
    """The whole reading rests on NO fixed plant reproducing it, so that is the
    mutation: hand `blend` the containment flag and the macro must refuse."""
    _, fn, _, _ = derived("HumanStackedContainingPlantsWord")
    J = copy.deepcopy(artefacts(TWOBYTWO))
    _set(J[TWOBYTWO], HOLDING + ("blend", "contains_observed"), True)
    with pytest.raises(SystemExit) as caught:
        fn(J)
    assert "not an item-varying collapse" in str(caught.value)
    assert "blend" in str(caught.value)


def test_the_count_follows_the_artefact_rather_than_a_literal():
    """Drop one item-varying plant's containment and the word has to follow."""
    _, fn, _, _ = derived("HumanStackedContainingPlantsWord")
    J = copy.deepcopy(artefacts(TWOBYTWO))
    _set(J[TWOBYTWO], HOLDING + ("item_varying_coin", "contains_observed"),
         False)
    assert fn(J) == 1


# ------------------------------------- the round-3 relation macros (2026-10-23)
#
# The rewrite states each of these relations in one plain sentence beside its
# figures. Each macro renders the word the sentence needs; the three whose
# sentence admits only one value die on the other.

def test_cheap_shared_vs_one_reads_above_as_committed():
    _, fn, _, _ = derived("CheapSharedVsOne")
    assert fn(artefacts("correction_invariance")) == "above"


def test_cheap_shared_vs_one_moves_with_the_interval():
    _, fn, _, _ = derived("CheapSharedVsOne")
    J = copy.deepcopy(artefacts("correction_invariance"))
    cell = J["correction_invariance"]["columns"]["R=1,Rp=1"]["plants"]["shared"]
    cell["common_cell_set"]["corrected"]["propagated_line"]["ci"] = [0.5, 0.9]
    assert fn(J) == "below"
    cell["common_cell_set"]["corrected"]["propagated_line"]["ci"] = [0.5, 1.5]
    assert fn(J) == "contains"


def test_repair_shared_contains_one_and_excludes_two_as_committed():
    J = artefacts("correction_invariance")
    assert derived("RepairSharedVsOne")[1](J) is True
    assert derived("RepairSharedVsTwo")[1](J) is False
    J = copy.deepcopy(J)
    J["correction_invariance"]["repairability"]["reading"]["corrected"]["shared"][
        "propagated_ci"] = [1.5, 2.5]
    assert derived("RepairSharedVsOne")[1](J) is False
    assert derived("RepairSharedVsTwo")[1](J) is True


def test_purchase_slope_vs_one_reads_below_and_moves():
    _, fn, _, _ = derived("PurchaseSlopeVsOne")
    J = artefacts("calibration_curve")
    assert fn(J) == "below"
    J = copy.deepcopy(J)
    J["calibration_curve"]["columns"]["R=24,Rp=4"]["variants"]["exact"]["slope"][
        "ci"] = [0.9, 1.1]
    assert fn(J) == "contains"


def test_one_generation_gate_intervals_die_when_one_reaches_its_gate():
    _, fn, _, _ = derived("OneGenGateIntervalsVsGates")
    J = artefacts("gate_uncertainty", "depth2_snr_pop24_cal")
    assert fn(J) == "wholly below"
    J = copy.deepcopy(J)
    J["gate_uncertainty"]["columns"]["R=1,Rp=1"]["pair_snr"]["ci"][1] = 1.6
    with pytest.raises(SystemExit) as caught:
        fn(J)
    assert "wholly below" in str(caught.value)


def test_post_stratified_gap_is_inside_the_pooled_interval_and_can_leave():
    _, fn, _, _ = derived("GapPostStratifiedVsCI")
    J = artefacts("depth2_snr_pop24_cal", "stratified_gap")
    assert fn(J) is True
    J = copy.deepcopy(J)
    J["stratified_gap"]["by_dimension"]["religion"]["post_stratified"]["point"] = 0.1
    assert fn(J) is False


def test_least_retained_religion_is_muslim_and_dies_otherwise():
    _, fn, _, _ = derived("MatchingLeastRetainedReligion")
    J = artefacts("cell_funnel")
    assert fn(J) == "Muslim"
    J = copy.deepcopy(J)
    J["cell_funnel"]["cumulative_religion_retention"]["covered_to_matched"][
        "Sikh"]["retention"] = 0.01
    with pytest.raises(SystemExit) as caught:
        fn(J)
    assert "Sikh" in str(caught.value)


def test_stacked_budget_relations_read_as_committed_and_move():
    J = artefacts("stacked_eiv", "planted_additive_paired_nested")
    assert derived("StackedModelVsPerCell")[1](J) == "above"
    assert derived("StackedHumanVsTwo")[1](J) == "above"
    J = copy.deepcopy(J)
    J["stacked_eiv"]["estimates"]["shared_baseline"]["model_budget"]["point"] = 0.5
    J["stacked_eiv"]["estimates"]["shared_baseline"]["human_budget"]["ci"] = [1.5, 1.9]
    assert derived("StackedModelVsPerCell")[1](J) == "below"
    assert derived("StackedHumanVsTwo")[1](J) == "below"


def test_human_routes_land_above_the_headline_and_die_otherwise():
    _, fn, _, _ = derived("HumanRoutesVsHeadline")
    stems = ("planted_additive_paired_nested", "stacked_eiv",
             "depth2_snr_pop24_cal", "attenuation_unification")
    J = artefacts(*stems)
    assert fn(J) == "above"
    J = copy.deepcopy(J)
    J["stacked_eiv"]["estimates"]["shared_baseline"]["human_budget"]["point"] = 1.0
    with pytest.raises(SystemExit) as caught:
        fn(J)
    assert "above" in str(caught.value)


def test_model_budget_lies_inside_the_cited_range_and_can_leave():
    _, fn, _, _ = derived("ModelBudgetVsOriginalRange")
    J = artefacts("depth2_snr_pop24_cal")
    assert fn(J) is True
    J = copy.deepcopy(J)
    J["depth2_snr_pop24_cal"]["matched"]["UNFILTERED, leave-3-out"]["model_budget"][
        "point"] = 1.5
    assert fn(J) is False


# ------------------------------------------------- the attainment difference

# Section 4.3's footnote says Indian intersections attain \AttainmentGap{} LESS
# of their additive ceiling than US ones, so the sign is a claim the prose makes
# in words. Since 2026-10-24 the macro dies when the difference is not positive
# instead of printing a negative number under "less".

def test_the_attainment_gap_is_positive_as_committed():
    _, fn, _, _ = derived("AttainmentGap")
    J = artefacts("rennard_comparison", "us_attainment")
    assert fn(J) > 0


def test_the_attainment_gap_reads_our_us_recomputation_not_the_communicated_figure():
    """Since 2026-10-24 the US side is our own recomputation on public ATP data
    (registered outcome 1). The communicated figure stays in the artefact as
    corroboration and must not be what the gap is built on."""
    _, fn, _, _ = derived("AttainmentGap")
    J = copy.deepcopy(artefacts("rennard_comparison", "us_attainment"))
    ours = J["us_attainment"]["attainment"]["his14"]["100"]["attainment"]
    india = J["rennard_comparison"]["attainment"]["100"]["attainment"]
    assert fn(J) == pytest.approx(ours - india)
    J["rennard_comparison"]["attainment"]["100"]["atp_attainment"] = 0.0
    assert fn(J) == pytest.approx(ours - india)


def test_the_attainment_gap_dies_when_india_stops_attaining_less():
    _, fn, _, _ = derived("AttainmentGap")
    J = copy.deepcopy(artefacts("rennard_comparison", "us_attainment"))
    india = J["rennard_comparison"]["attainment"]["100"]["attainment"]
    J["us_attainment"]["attainment"]["his14"]["100"]["attainment"] = india - 0.01
    with pytest.raises(SystemExit) as caught:
        fn(J)
    assert "attain LESS" in str(caught.value)


# ----------------------------------------------- the strict-gate shortfall

# The footnote says our US figure at the strict gate is BELOW the communicated
# one. The macro is the size of that shortfall and dies if the sign turns.

def test_the_strict_shortfall_is_the_published_minus_ours_in_points():
    _, fn, _, _ = derived("ATPStrictShortfall")
    J = artefacts("us_attainment_published")
    block = J["us_attainment_published"]["comparison"]["per_gate"]["200"]
    assert fn(J) == pytest.approx(-block["difference_points"] / 100.0)
    assert fn(J) > 0


def test_the_strict_shortfall_dies_when_ours_is_no_longer_below():
    _, fn, _, _ = derived("ATPStrictShortfall")
    J = copy.deepcopy(artefacts("us_attainment_published"))
    J["us_attainment_published"]["comparison"]["per_gate"]["200"]["difference_points"] = 0.5
    with pytest.raises(SystemExit) as caught:
        fn(J)
    assert "BELOW" in str(caught.value)


def test_the_published_strict_figure_is_outside_our_interval_and_dies_inside():
    _, fn, _, _ = derived("ATPStrictOutsideOurs")
    J = copy.deepcopy(artefacts("us_attainment_published"))
    assert fn(J) == "outside"
    J["us_attainment_published"]["comparison"]["per_gate"]["200"]["published_inside_our_interval"] = True
    with pytest.raises(SystemExit):
        fn(J)


# ------------------------------------------- S1: the two plants at the headline

# Section 4.4 says the two plant constructions agree at the headline density, so
# the onset disagreement is a property of that density and not of the model. The
# macro is the size of the disagreement at the headline density and dies if it
# reaches the invariance tolerance, because then "agree" is false.

def _grid_top(J):
    return J["generation_factorial"]["arms"]["gemma_c"]["grid"]["R=24,Rp=4"]


def test_the_plants_agree_at_the_headline_density_as_committed():
    _, fn, _, _ = derived("PlantAgreementAtHeadline")
    J = artefacts("generation_factorial", "invariance_tolerance")
    top = _grid_top(J)["budget_deattenuated"]
    assert fn(J) == pytest.approx(abs(top["exact"]["point"] - top["shared"]["point"]))
    assert fn(J) < J["invariance_tolerance"]["answer"]["tolerance"]


def test_the_plant_agreement_dies_at_the_tolerance():
    _, fn, _, _ = derived("PlantAgreementAtHeadline")
    J = copy.deepcopy(artefacts("generation_factorial", "invariance_tolerance"))
    top = _grid_top(J)["budget_deattenuated"]
    top["shared"]["point"] = (top["exact"]["point"]
                              - J["invariance_tolerance"]["answer"]["tolerance"])
    with pytest.raises(SystemExit) as caught:
        fn(J)
    assert "no longer agree" in str(caught.value)


# The registration fixed a threshold on how far the shared plant could move the
# additive recovery before the headline calibration moved onto the shared line.
# The paper says the line stayed, so the macro dies when the shift crosses.

def test_the_recovery_shift_is_below_the_registered_threshold_as_committed():
    _, fn, _, _ = derived("SharedRecoveryShift")
    J = artefacts("generation_factorial", "planted_additive")
    cal = _grid_top(J)["calibration"]
    assert fn(J) == pytest.approx(cal["exact"]["additive_recovered"]
                                  - cal["shared"]["additive_recovered"])
    assert fn(J) <= J["planted_additive"]["_tolerances"]["tight"]


def test_the_recovery_shift_dies_when_the_registration_would_move_the_line():
    _, fn, _, _ = derived("SharedRecoveryShift")
    J = copy.deepcopy(artefacts("generation_factorial", "planted_additive"))
    cal = _grid_top(J)["calibration"]
    cal["shared"]["additive_recovered"] = (
        cal["exact"]["additive_recovered"]
        - J["planted_additive"]["_tolerances"]["tight"] - 0.01)
    with pytest.raises(SystemExit) as caught:
        fn(J)
    assert "REQUIRES" in str(caught.value)


# ------------------------------- weakness 10: a sum of medians is not a median

def test_the_human_split_sum_differs_from_the_budget_by_less_than_its_mde():
    _, fn, _, _ = derived("HumanSplitSumVsBudget")
    J = artefacts("asymmetry_grid_nested", "planted_additive_paired_nested")
    v = J["asymmetry_grid_nested"]["legs"]["nested"]["shared"]["verdict"]
    budget = J["planted_additive_paired_nested"]["human_budget"]["deattenuated"]
    assert fn(J) == pytest.approx(abs(v["alpha"] + v["beta"] - budget["point"]))
    assert fn(J) <= budget["mde"]


def test_the_human_split_sum_dies_past_the_budgets_mde():
    _, fn, _, _ = derived("HumanSplitSumVsBudget")
    J = copy.deepcopy(artefacts("asymmetry_grid_nested",
                                "planted_additive_paired_nested"))
    budget = J["planted_additive_paired_nested"]["human_budget"]["deattenuated"]
    budget["mde"] = 0.0
    with pytest.raises(SystemExit) as caught:
        fn(J)
    assert "no longer licensed" in str(caught.value)
