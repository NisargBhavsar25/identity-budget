"""The DERIVED lambdas' VALUES, not just their paths.

WHY THIS FILE EXISTS

tests/test_paper_numbers.py calls its end-to-end test "the whole spec, end to
end", and it is not: it counts macros and resolves paths. An outside reader
found that it still passes with every formatter replaced by `lambda x: "X"`, and
that nothing anywhere tests what a DERIVED lambda COMPUTES. DERIVED is where the
arithmetic of the paper lives -- counts of arms passing a gate, maxima over
arms, shares, ratios -- and a lambda that divides by the wrong denominator,
drops a restriction, or reads a sibling arm's artefact produces a plausible
number with every guard in this repository green. That is the class of defect
this file is for, and it is the class the ledger in docs/defects.yaml is mostly
made of.

HOW THE COVERED MACROS WERE CHOSEN

Not all of them, and the proportion is deliberately not stated here: DERIVED
grows, so a count in this docstring would be the same kind of stale figure the
generator exists to prevent. Three criteria, in order:

1. The macro carries a claim a reader checks: how many arms report a budget, how
   many clear a threshold, which arm is largest or smallest, what share of cells
   survive a filter, how many times one quantity exceeds another. Every macro
   whose description says "the largest", "the smallest", "worst arm", "over the
   arms" or "of the reported arms" is here.
2. An INDEPENDENT route to the value exists. Transcribing a lambda's own JSON
   path into a test proves only that the test and the lambda were typed by the
   same hand. So the recomputations below prefer a different route: a share is
   recomputed from the counts it divides (`n_after / n_before` rather than the
   stored `retention`), a count of reported arms is recomputed from a DIFFERENT
   artefact (ceiling_check's per-arm `gate_verdict`) than the one the lambda
   reads, a ratio is recomputed from the raw values of the two macros the paper
   prints either side of it, and a per-arm figure is located by the artefact's
   own `_arm` field rather than by its filename.
3. The sibling families, because a per-arm family is where copy-paste puts a
   number: a macro named ...MistralB reading the Gemma B artefact is both
   invisible in the PDF and exactly as wrong as a number can be. The three
   crosswiring tests at the bottom are not a sample -- they sweep every figure
   in the spec, derived or not.

WHAT IS NOT HERE: the FIGURES entries, except where one is a part of a ratio
that is checked (they resolve a path, which test_paper_numbers covers); the
defect-ledger counts and the pre-registration summary, which read docs/*.yaml
and are already covered, by test_paper_numbers.py and test_prereg_ledger.py
respectively; and the 2x2 estimator block added on 2026-10-10, which was still
being written while this file was.

Values are pinned as literals only where a literal is a fact about the DESIGN
(a gate threshold, the arms a registry declares, an item set's option bound) and
each such line says why. Everything else is an invariant, because a frozen count
in this repository has gone stale and then been "fixed" by updating the number.
"""

from __future__ import annotations

import collections
import inspect
import itertools
import json
import math
import os
import pathlib
import re
import sys
import types

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))

import build_paper_numbers as bpn

ROOT = pathlib.Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/pilot"


# ----------------------------------------------------------------- harness


@pytest.fixture(scope="module")
def built():
    """The real build, in-process.

    The build is read from bpn.build() and NOT from the committed
    paper/generated/numbers.trace.json: the committed trace can lag the
    generator between a code change and `make numbers`, and a test that reads it
    would check yesterday's arithmetic. build() resolves its inputs relative to
    the working directory, so the chdir is part of calling it.
    """
    cwd = os.getcwd()
    os.chdir(ROOT)
    try:
        return bpn.build()
    except SystemExit as e:
        # build() exits rather than raising when an input is missing or a field
        # has been renamed. Every test in this file is downstream of it, so say
        # which failure this is instead of showing thirty-odd fixture errors
        # with the generator's message buried in each.
        pytest.fail(f"build_paper_numbers.build() refused to run, so none of "
                    f"the figures below could be checked: {e}")
    finally:
        os.chdir(cwd)


@pytest.fixture(scope="module")
def trace(built):
    return built[1]


def _load(stem: str):
    """One results artefact, read directly. Deliberately not bpn.Results."""
    return json.loads((RESULTS / f"{stem}.json").read_text())


def _entry(trace, macro: str) -> dict:
    """The trace row for a macro, failing loudly when the macro is gone.

    A renamed or deleted macro must fail this suite rather than silently skip
    it: a test that quietly covers nothing is the state these tests exist to
    end.
    """
    figs = trace["figures"]
    assert macro in figs, (
        f"\\{macro} no longer exists. This file covers it on purpose; if it was "
        f"renamed or retired, move the coverage rather than dropping it.")
    return figs[macro]


def _raw(trace, macro):
    return _entry(trace, macro)["raw"]


def _rendered(trace, macro) -> str:
    return _entry(trace, macro)["rendered"]


def _derived_fns() -> dict:
    return {m: fn for m, fn, _fmt, _why in bpn.DERIVED}


def _formatters() -> dict:
    """macro -> the formatter callable, over every list the spec has."""
    out = {}
    for macro, _stem, _path, fmt in bpn.FIGURES:
        out[macro] = fmt
    for macro, _fn, fmt, _why in bpn.DERIVED:
        out[macro] = fmt
    for macro, _value, fmt, _src in bpn.CITED:
        out[macro] = fmt
    for macro, _path, fmt in bpn.CONFIG_FIGURES:
        out[macro] = fmt
    return out


def _factory_of(fmt) -> str:
    """Which formatter factory produced this closure, from its qualname.

    `num(2)` is a closure whose __qualname__ is "num.<locals>.f", so the factory
    is recoverable without re-reading the source. A bare `lambda x: "X"` has the
    qualname "<lambda>" and no factory, which is what
    test_every_formatter_is_a_closure_from_a_named_factory turns into a failure.
    """
    return fmt.__qualname__.split(".")[0]


def _places(fmt):
    """The decimal places a formatter closed over, or None if it takes none."""
    return inspect.getclosurevars(fmt).nonlocals.get("places")


def _report(bad, what: str):
    assert not bad, f"{what}:\n" + "\n".join(f"  {b}" for b in bad)


# The arms, by the letter the paper names them with. Pinned because these are
# the design's arms: the slug is how results/gen and every artefact's `_arm`
# field spell them, and the letter is how the prose does. Not a fact about
# today's data -- a fact about which six arms were generated.
ARM_SLUG = {
    "GemmaA": "google_gemma-2-9b",
    "GemmaB": "google_gemma-2-9b-it__completionprompt",
    "GemmaC": "google_gemma-2-9b-it",
    "MistralA": "mistralai_Mistral-7B-v0.3",
    "MistralB": "mistralai_Mistral-7B-Instruct-v0.3__completionprompt",
    "MistralC": "mistralai_Mistral-7B-Instruct-v0.3",
    # The prose's name for Mistral B in the sentences that call it "the third
    # reported arm". Same arm, so the same slug.
    "ThirdArm": "mistralai_Mistral-7B-Instruct-v0.3__completionprompt",
    # The two names the prose uses instead of a letter. "Primary" is Gemma C and
    # "Second" is the replication arm, which is Gemma B -- the pair the abstract
    # calls "the two arms of the primary checkpoint".
    "Primary": "google_gemma-2-9b-it",
    "Second": "google_gemma-2-9b-it__completionprompt",
}

# The same arms as the keys a MULTI-arm artefact files them under. An artefact
# that carries every arm cannot have one `_arm`, so the arm is a key or a path
# segment, and these are the spellings the analysis scripts use.
ARM_KEY = {"GemmaA": "gemma_a", "GemmaB": "gemma_b", "GemmaC": "gemma_c",
           "MistralA": "mistral_a", "MistralB": "mistral_b",
           "MistralC": "mistral_c", "ThirdArm": "mistral_b",
           "Primary": "gemma_c", "Second": "gemma_b"}
KEY_OF_SLUG = {ARM_SLUG[t]: ARM_KEY[t] for t in ARM_SLUG}

# English for the counts these macros actually carry. A local table, not
# bpn._spell: checking a generated word against the generator's own speller
# would pass whatever that speller did.
_WORDS = {0: "zero", 1: "one", 2: "two", 3: "three", 4: "four", 5: "five",
          6: "six", 7: "seven", 8: "eight", 9: "nine", 10: "ten",
          11: "eleven", 12: "twelve", 13: "thirteen", 14: "fourteen",
          15: "fifteen", 16: "sixteen", 17: "seventeen", 18: "eighteen",
          19: "nineteen", 20: "twenty", 24: "twenty-four", 26: "twenty-six",
          30: "thirty", 32: "thirty-two"}


# =======================================================================
# 1. INDEPENDENT RECOMPUTATION
# =======================================================================


def test_the_reported_arm_count_is_recomputed_from_a_different_artefact(trace):
    """\\ReportedArms is the count the whole paper is scoped by, and it has been
    wrong twice: hardcoded as a tuple of two slugs until 2026-10-01, and then
    stuck at two because _reported_slugs used dict.get() on a lazy dict, which
    does not call __missing__ and so read every unloaded gate artefact as
    unevaluated.

    The lambda counts gate artefacts whose own verdict is not NOT ESTIMABLE.
    This recomputes it from ceiling_check, a different artefact written by a
    different script, which records a `gate_verdict` per arm. Two routes, one
    number. If they disagree, one of the two is reading a stale file.
    """
    ceiling = _load(bpn.CEILING_SOURCE)["arms"]
    estimable = {s for s, a in ceiling.items() if a.get("gate_verdict") == "ESTIMABLE"}
    assert _raw(trace, "ReportedArms") == len(estimable), (
        f"the gate artefacts say {_raw(trace, 'ReportedArms')} arms report a "
        f"budget; {bpn.CEILING_SOURCE}.json says {sorted(estimable)}")

    # And the arms are the SAME arms, not just the same number of them.
    assert set(bpn._reported_slugs(bpn.Results())) == estimable

    # The registry the lambda reads must cover exactly the arms that have been
    # evaluated anywhere, or an arm can clear a gate without being counted --
    # which is the 2026-10-01 defect in its other direction.
    evaluated = {s for s, a in ceiling.items() if a.get("gate_verdict")}
    assert set(bpn.GATE_STEMS) == evaluated, (
        "GATE_STEMS and the ceiling check disagree about which arms have a gate "
        "verdict; one of them is stale")


def test_every_gate_artefact_is_the_arm_it_is_registered_under(trace):
    """GATE_STEMS maps a slug to the file holding that slug's verdict, and
    nothing else checks the mapping. Each artefact declares its own `_arm`, so a
    crosswired entry -- Mistral B's slug pointing at Mistral C's file -- is
    detectable, and would otherwise move \\ReportedArms silently.
    """
    for slug, stem in bpn.GATE_STEMS.items():
        assert _load(stem)["_arm"] == slug, (
            f"GATE_STEMS[{slug!r}] = {stem!r}, but that artefact says it is "
            f"{_load(stem)['_arm']!r}")


def test_the_arm_counts_partition_the_design(trace):
    """Six arms, each either reporting a budget or not. The counts in Method,
    Limitations and Table 1 are separate macros, so they can disagree -- and
    related.tex kept saying "four of our arms" after this became three.

    An invariant rather than three pinned numbers: reported + unreported is the
    number of arms generated, whatever the gate does next.
    """
    reported = _raw(trace, "ReportedArms")
    unreported = _raw(trace, "UnreportedArms")
    n_arms = _raw(trace, "NArmsWord")
    assert reported + unreported == n_arms
    assert n_arms == len(_load(bpn.COST_SOURCE_NUMBERS)["results"])
    # Evaluated-at-a-gate is a subset of generated, and reporting is a subset of
    # evaluated: an arm cannot report a budget without having been gated.
    assert _raw(trace, "GatedArmsWord") == len(bpn.GATE_STEMS)
    assert reported <= _raw(trace, "GatedArmsWord") <= n_arms
    # Uncostable and cost-falsified arms are both drawn from the unreported ones,
    # and \RemainingGPUHours excludes both, so together they cannot exceed them.
    assert (_raw(trace, "UncostableArms")
            + _raw(trace, "CostModelFalsifiedWord")) <= unreported
    # Arms this paper reports NOTHING for are the arms never brought to the gate,
    # which stopped equalling the arms that FAILED the gate on 2026-10-10 when a
    # gate-failed arm was promoted to the main text. Limitations said "one is
    # unreported because we did pay and the gate failed anyway" about an arm whose
    # budget is now in Section 4.4, so the two counts are pinned apart here.
    assert _raw(trace, "NoBudgetArmsWord") == n_arms - _raw(trace, "GatedArmsWord")
    assert _raw(trace, "NoBudgetArmsWord") < unreported, (
        "no gate-failed arm is reported, so the distinction this asserts has "
        "collapsed and the Limitations wording needs re-reading")


def test_the_cost_model_check_counts_add_up_and_name_real_verdicts(trace):
    """"Three corroborated, one falsified" is a subtraction across two fields of
    one artefact, and the paper prints all three counts. The subtraction is the
    kind of arithmetic that survives a wrong input, so it is recomputed, and the
    falsified arm is required to be an arm that actually has a verdict -- a slug
    typo in `cost_model_falsified_on` would otherwise just lower a count.
    """
    ceiling = _load(bpn.CEILING_SOURCE)
    verdicts = {s: a.get("gate_verdict") for s, a in ceiling["arms"].items()}
    checked = sum(1 for v in verdicts.values() if v)
    falsified = ceiling.get("cost_model_falsified_on", [])

    assert _raw(trace, "CostModelChecksWord") == checked
    assert _raw(trace, "CostModelFalsifiedWord") == len(falsified)
    assert _raw(trace, "CostModelCorroboratedWord") == checked - len(falsified)
    assert (_raw(trace, "CostModelCorroboratedWord")
            == _raw(trace, "CostModelCorroboratedWordCap"))
    for slug in falsified:
        assert verdicts.get(slug), f"{slug} is falsified but has no gate verdict"
        assert verdicts[slug] != "ESTIMABLE", (
            f"{slug} is listed as cost-falsified and its gate verdict is "
            f"ESTIMABLE; the two readings contradict each other")


def test_shares_equal_the_counts_they_divide(trace):
    """Every one of these is a stored `retention` field the lambda reads, and
    every artefact that stores it also stores the two counts. Recomputing the
    division is the only way to catch a retention computed against the wrong
    denominator -- the cell funnel's own defect, where the matching loss was
    attributed to a step that removes nothing.
    """
    bad = []
    attrition = _load("cell_attrition")["steps"]
    by_name = {s["step"]: s for s in attrition}
    cases = [
        ("MatchingRetention", by_name["matched to a human budget"]),
        ("CollinearityStepRetention", by_name["collinearity gate"]),
        ("FilterRetention", _load("depth2_snr_pop24_cal")["filter_audits"][0]),
    ]
    for macro, blk in cases:
        want = blk["n_after"] / blk["n_before"]
        if _raw(trace, macro) != pytest.approx(want):
            bad.append(f"{macro}: {_raw(trace, macro)} against {want}")
    _report(bad, "a share does not equal the counts it divides")

    # And the step the macros read is the step that does the attrition, not one
    # of the three that remove nothing. Asserted as a relation, not a number:
    # the matching step must be the one with the lowest retention in the chain.
    worst = min(attrition, key=lambda s: s["retention"])
    assert worst["step"] == "matched to a human budget", (
        "the matching step is no longer the heaviest filter in the chain; "
        "\\MatchingRetention is quoted in Limitations as though it is")


def test_extrema_are_the_extremum_of_the_set_the_description_names(trace):
    """"The largest", "the smallest", "worst arm" -- a max() over the wrong
    dict, or over a dict that has gained a key, returns a number that is
    perfectly plausible. Each case below recomputes the extremum from the
    candidate set, so a lambda that returns an average, a bound or a
    neighbouring arm's figure fails.

    Each case also asserts that the candidates are not all the same value. An
    extremum over a flat set agrees with every wrong answer, so without that the
    check could pass while testing nothing -- the same reason the tracer test
    below asserts its K restriction is live.
    """
    bad = []

    def check(macro, candidates, how):
        got = _raw(trace, macro)
        want = max(candidates) if how == "max" else min(candidates)
        if got != pytest.approx(want):
            bad.append(f"{macro}: {got} is not the {how} of {sorted(candidates)}")
        if len({round(float(c), 12) for c in candidates}) < 2:
            bad.append(f"{macro}: every candidate is {want}, so taking the {how} "
                       f"cannot distinguish a right answer from a wrong one")

    stacked = [_load(s)["split_comparison"]["stacked_beta"]
               for s in ("stacked_eiv", "stacked_eiv_gemma_b",
                         "stacked_eiv_mistral_b")]
    check("StackedBetaMin", stacked, "min")

    mdes = [v["mde"] for v in
            _load("stratified_gap_gemma_c_rerun")["by_dimension"]["religion"]["levels"].values()]
    check("LevelMDEMin", mdes, "min")
    check("LevelMDEMax", mdes, "max")

    pairs = [v for s in bpn.DIMENSION_STEMS
             for v in _load(s)["n_pairs_per_dimension"].values()]
    check("DimensionPairsMin", pairs, "min")
    check("DimensionPairsMax", pairs, "max")

    sizes = _load("interval_coverage")["stem_sizes"]
    check("SmallestStemCellsWord", sizes, "min")
    check("LargestStemCellsWord", sizes, "max")

    cov = [v["stacked_folded"]["coverage_of_own_expectation"] for v in
           _load("estimator_tiebreak")["item7_coverage"]["by_plant"].values()]
    check("StackedFoldedWorstCoverage", cov, "min")

    resid = [r["residual"] for r in _load("asymmetry_grid_extended")["grid"]
             ["shared"]["model"]["five_point_extrapolation"]["beyond"]]
    check("FivePointResidual", resid, "max")

    seps = [a["separation"]["point"] for a in _load(bpn.THRESHOLD_SWEEP_STEM)["arms"]]
    check("ThresholdSweepNearestSepMargin", seps, "min")

    looks = [a["n_looks"] for a in _load("stopping_audit")
             ["item8_looks_and_false_pass"]["by_arm"].values()]
    check("MaxLooks", looks, "max")

    inflation = [b["inflation_from_extra_looks"]
                 for a in _load("stopping_audit")["item8_looks_and_false_pass"]
                 ["by_arm"].values()
                 for b in a.get("false_pass", {}).values()]
    check("FalsePassInflation", inflation, "max")

    shares = [_load(s)["plants"]["additive"]["spread"] / _load(s)["point"]["spread_model"]
              for s in bpn.DIMENSION_STEMS]
    check("AdditivePlantShareOfObserved", shares, "max")

    ks = [e["k"] for e in _load("question_set")["items"]]
    check("MaxOptionsWord", ks, "max")

    _report(bad, "an extremum is not the extremum of its own set")


def test_the_widest_item_and_the_free_dimensions_move_together(trace):
    """\\MaxFreeDimensionsWord is K-1 and \\MaxOptionsWord is K, from the same
    item set. Two macros, one fact; the subtraction has to hold or one of them
    is reading a different item set.
    """
    assert _raw(trace, "MaxFreeDimensionsWord") == _raw(trace, "MaxOptionsWord") - 1


def test_the_tracer_maxima_are_restricted_to_the_decomposable_items(trace):
    """The decomposition needs K >= 4, so every pooled tracer figure excludes
    K = 3. That restriction is the whole content of these macros: K = 3 sits
    ABOVE the K >= 4 maximum on the primary arm, and above the design-class
    threshold, so a lambda that dropped the filter would print a number that
    contradicts the paper's own claim about what it misses.

    The test therefore does two things: recompute the restricted maximum, and
    assert the restriction is LIVE on today's artefact. If the second assertion
    ever fails, the first has become vacuous and this test is decoration.
    """
    dc = _load(bpn.DESIGN_CLASS_STEM)["tracer_snr"]
    cases = [("TracerSNRBest", bpn.PRIMARY_SLUG, "snr_4run"),
             ("TracerSNROneRunBest", bpn.PRIMARY_SLUG, "snr_1run"),
             ("TracerSNRActualBest", bpn.PRIMARY_SLUG, "snr_actual"),
             ("TracerSNRMistralCActual", ARM_SLUG["MistralC"], "snr_actual"),
             ("ThirdArmTracerDesignClass", ARM_SLUG["MistralB"], "snr_actual")]
    bad = []
    for macro, slug, field in cases:
        by_k = dc[slug][field]
        kept = [v for k, v in by_k.items()
                if int(k) >= bpn.MIN_K_FOR_DECOMPOSITION]
        if _raw(trace, macro) != pytest.approx(max(kept)):
            bad.append(f"{macro}: {_raw(trace, macro)} against {max(kept)}")
        if max(by_k.values()) == pytest.approx(max(kept)):
            bad.append(f"{macro}: no K < {bpn.MIN_K_FOR_DECOMPOSITION} exceeds the "
                       f"restricted maximum, so the restriction is untested here")
    _report(bad, "a tracer maximum is not the K >= 4 maximum")


def test_counts_of_arms_meeting_a_criterion_are_recomputed_per_arm(trace):
    """Each of these is "how many arms do X", read from the arms' own verdicts.
    The paper said "each reported arm discards" while that was true of two of
    three, and \\StackedArmsWithNegativeBeta is the figure that WITHDRAWS the
    mechanism claim -- a count that drifts one either way changes what the paper
    concludes. Recomputed arm by arm so a dropped or doubled arm fails.
    """
    bad = []

    def check(macro, want, members):
        got = _raw(trace, macro)
        if got != want:
            bad.append(f"{macro}: {got} against {want} (from {members})")
        if not 0 <= want <= len(members):
            bad.append(f"{macro}: {want} is outside 0..{len(members)}")

    stems = ("stacked_eiv", "stacked_eiv_gemma_b", "stacked_eiv_mistral_b",
             "stacked_eiv_gemma27_c")
    betas = {s: _load(s)["split_comparison"]["stacked_beta"] for s in stems}
    check("StackedArmsWithNegativeBeta",
          sum(1 for v in betas.values() if v <= 0.0), betas)

    mech = ("asymmetry_grid_extended", "asymmetry_grid_gemma_b_extended",
            "asymmetry_grid_mistral_b_extended", "asymmetry_grid_gemma27_c_extended")
    names = {s: _load(s)["verdict"]["shared"]["model"]["name"] for s in mech}
    check("MechanismArmsWord",
          sum(1 for v in names.values() if v == "COLLAPSE EARNED"), names)

    iv = ("iv_crosscheck", "iv_crosscheck_gemma_b", "iv_crosscheck_mistral_b",
          "iv_crosscheck_gemma27_c")
    ivn = {s: _load(s)["verdict"]["name"] for s in iv}
    check("IVCorroboratedArms",
          sum(1 for v in ivn.values()
              if v == "CORROBORATED WITHOUT SUBTRACTION"), ivn)

    sel = ("selection_sweep", "selection_sweep_gemma_b", "selection_sweep_mistral_b",
           "selection_sweep_mistral_c", "selection_sweep_gemma27_c")
    seln = {s: _load(s)["item4_model_side_selection"]["verdict"] for s in sel}
    check("SelectionConfinedArms",
          sum(1 for v in seln.values() if v == "CONFINED TO THE HUMAN SIDE"), seln)

    strat = ("stratified_gap", "stratified_gap_gemma_b", "stratified_gap_mistral_b",
             "stratified_gap_mistral_c", "stratified_gap_gemma27_c")
    stratn = {s: _load(s)["verdict"]["religion"]["name"] for s in strat}
    check("PostStratifiedGovernsArms",
          sum(1 for v in stratn.values() if v == "POST-STRATIFIED GOVERNS"), stratn)

    dims = {s: _load(s)["verdict"] for s in bpn.DIMENSION_STEMS}
    check("DimensionOrderedArms",
          sum(1 for v in dims.values()
              if v["weakest_interval_excludes_strongest_point"]), dims)
    check("DimensionControlOneArms",
          sum(1 for v in dims.values() if not v["control_1_estimator_artefact"]),
          dims)
    check("DimensionControlThreeArms",
          sum(1 for v in dims.values() if v["control_3_permutation_clears"]), dims)
    check("DimensionSlotFailArms",
          sum(1 for v in dims.values() if not v["control_2_feature_tracking"]), dims)

    # The figure that costs the project its own hypothesis: on how many arms is
    # the gap smallest on an ascriptive dimension? Recomputed over the dict's
    # ITEMS, where the lambda takes a min over its keys with a key function --
    # the idiom most likely to return a key where a value was meant.
    asc = 0
    for s in bpn.DIMENSION_STEMS:
        gaps = _load(s)["point"]["gap_human_minus_model"]
        smallest = min(gaps.items(), key=lambda kv: kv[1])[0]
        asc += smallest in ("caste_category", "religion")
    check("GapSmallestOnAscriptiveArms", asc, bpn.DIMENSION_STEMS)

    mult = _load("dimension_paraphrase")["multiplicity"]
    clears = {k: v for k, v in mult.items() if isinstance(v, dict)}
    check("DimensionBonferroniArmsWord",
          sum(1 for v in clears.values() if v.get("clears")), clears)

    _report(bad, "a count of arms meeting a criterion is wrong")


def test_the_threshold_count_is_recomputed_from_the_other_artefact(trace):
    """\\ArmsAboveThreshold was the ninth defect: design_class_pop24_actual.json
    recorded Mistral C at four depth-1 repeats when disk held 68, and the count
    was 2 in the PDF where the data said 3 -- in Results, in Figure 1's caption
    and in the introduction's first contribution bullet.

    The lambda recomputes it from the design-class artefact's per-K tracer
    table. ceiling_check records the same count under `arms_above_threshold`,
    computed by a different script, and the two must agree. Also pinned: the
    threshold itself has to be ONE value across the two artefacts, because the
    count is meaningless without it.
    """
    dc = _load(bpn.DESIGN_CLASS_STEM)
    ceiling = _load(bpn.CEILING_SOURCE)
    threshold = dc["snr_threshold_for_separation"]
    assert ceiling["arms_above_threshold"]["threshold"] == pytest.approx(threshold)

    want = sum(1 for v in dc["tracer_snr"].values()
               if max(x for k, x in v["snr_actual"].items()
                      if int(k) >= bpn.MIN_K_FOR_DECOMPOSITION) >= threshold)
    assert _raw(trace, "ArmsAboveThreshold") == want
    assert _raw(trace, "ArmsAboveThreshold") == ceiling["arms_above_threshold"][
        "at_current_runs"]
    assert _raw(trace, "ArmsAboveThresholdWord") == _raw(trace, "ArmsAboveThreshold")

    # Deliberately NOT asserted: that the arms above the threshold include the
    # arms that report a budget. Clearing the idealised tracer threshold is a
    # necessary condition and not a sufficient one, the two counts differ today,
    # and build_paper_numbers carries a comment about a draft that asserted they
    # coincide. The only relation that holds is the trivial one.
    assert _raw(trace, "ArmsAboveThreshold") <= _raw(trace, "NArmsWord")


def test_the_two_routes_to_mistral_cs_shortfall_agree(trace):
    """The failed purchase's headline: the pair SNR missed the gate by 0.0029.
    The paper reaches that number twice -- \\MistralCGateShortfall from the
    interval artefact and \\PairSNRShortfall from the gate artefact -- and
    Section 4.4 prints them in the same breath. If the two artefacts ever hold
    different pair SNRs for the same arm, the paper states one shortfall as
    though it were the other.
    """
    gate = _load("gate_intervals")["pair_snr"]["gate"]
    interval = _load("gate_intervals_mistral_c")["pair_snr"]["point"]
    gated = _load("depth2_snr_mistral_c_tranche2")["pair_snr_now"]["snr"]
    assert interval == pytest.approx(gated), (
        "gate_intervals_mistral_c and depth2_snr_mistral_c_tranche2 disagree "
        "about Mistral C's pair SNR")
    assert _raw(trace, "MistralCGateShortfall") == pytest.approx(gate - interval)
    assert _raw(trace, "PairSNRShortfall") == pytest.approx(gate - gated)
    # The shortfall is a MISS: positive, and smaller than the gate's own width.
    assert 0 < _raw(trace, "PairSNRShortfall") < gate


def test_the_two_mistral_arms_are_compared_on_the_same_statistic(trace):
    """\\MistralArmsSNRDifference subtracts two arms' pair SNRs from two files,
    one reported and one not, and the sentence it serves says the difference is
    small against the interval. Recomputed from the two arms' GATE artefacts
    instead of their interval artefacts: a difference built across two different
    estimators would be the Method 2.4 failure -- two bases presented as one
    quantity.
    """
    b = _load("depth2_snr_mistral_b")["pair_snr_now"]["snr"]
    c = _load("depth2_snr_mistral_c_tranche2")["pair_snr_now"]["snr"]
    assert _raw(trace, "MistralArmsSNRDifference") == pytest.approx(b - c)
    assert _raw(trace, "MistralBGatePairSNR") == pytest.approx(b)
    assert _raw(trace, "MistralCGatePairSNR") == pytest.approx(c)

    lo, hi = _load("gate_intervals_mistral_b")["pair_snr"]["ci"]
    assert _raw(trace, "MistralBSNRIntervalWidth") == pytest.approx(hi - lo)
    assert lo <= b <= hi, "the point estimate is outside its own interval"
    # The sentence's point: the gap between the arms is smaller than the width of
    # the interval on either of them. An invariant of the claim, not of the data.
    assert abs(b - c) < hi - lo


def test_differences_and_ratios_equal_the_parts_the_paper_prints(trace):
    """A ratio typed into a sentence is a figure nobody can check, which is why
    these are macros. But a macro can divide the wrong pair: the convergence
    target's first version compared a slope on 780 cells with one on 702.

    So each ratio here is recomputed from the RAW VALUES OF THE MACROS the paper
    prints beside it, not from the JSON. If a numerator is ever repointed at
    another artefact, the quotient and its parts stop agreeing here.
    """
    bad = []

    def check(macro, want):
        got = _raw(trace, macro)
        if got != pytest.approx(want):
            bad.append(f"{macro}: {got} against {want}")

    check("GapInMDEs", _raw(trace, "GapPoint") / _raw(trace, "GapMDE"))
    check("BudgetRatio", _raw(trace, "HumanBudget") / _raw(trace, "ModelBudget"))
    check("StemsForCoverageFactorWord",
          round(_raw(trace, "StemsForCoverage") / _raw(trace, "CoverageStems")))
    check("StemsForNominalFactorWord",
          round(_raw(trace, "StemsForNominal") / _raw(trace, "CoverageStems")))
    check("CoverageShortfallWord",
          round((_raw(trace, "CoverageNominal") - _raw(trace, "CoverageGap")) * 100))
    check("GapOverDifferentialWord",
          round(_raw(trace, "GapTrue") / _raw(trace, "DifferentialAttenuation")))
    check("SecondVsPrimaryPairRunsWord",
          round(_raw(trace, "SecondRunsPair") / _raw(trace, "PrimaryRunsPair")))
    check("FloorNEffOverGate",
          round(_load("convergence_target_v2")["human_floor"]["mean_human_n_eff"]
                / _raw(trace, "KishGate")))
    # The cross-national gap, against the two attainments the same table
    # prints. Like-for-like is the whole claim: both figures come from the same
    # cell gate, so the subtraction has to be of those two and no others.
    check("AttainmentGap",
          _raw(trace, "ATPAttainment") - _raw(trace, "HumanAttainment"))

    ct = _load("convergence_target_v2")
    check("FloorInMDEs", ct["leave_3_out"]["B_minus_floor"]
          / ct["leave_3_out"]["B_minus_floor_mde"])
    check("SlopeRatio", ct["reproducibility_leave_3_out"]["slope"]
          / ct["leave_3_out"]["slope_log_tv_on_log_R"])

    _report(bad, "a ratio does not equal the parts it is built from")

    # The like-for-like precondition the build already enforces for SlopeRatio,
    # asserted here too because the ratio is only interpretable under it.
    assert (ct["leave_3_out"]["by_R"]["1"]["n_cells"]
            == ct["reproducibility_leave_3_out"]["n_cells"])

    # The attainment gap is checked under every cell gate the artefact holds,
    # and the count of them is a macro. A gate added without a macro would let
    # the prose keep saying three.
    assert _raw(trace, "NAttainmentGatesWord") == len(
        _load("rennard_comparison")["attainment"])


def test_the_headline_gap_is_paired_and_not_a_difference_of_medians(trace):
    """The fourteenth defect: the gate-failed arm's gap was published as a
    difference of two pooled medians while every other arm's is a paired median
    of per-cell differences. The two are close and NOT equal, so a lambda that
    computed the wrong one renders a plausible number.

    This is the guard that distinguishes them: \\GapPoint must equal the
    artefact's paired field and must NOT equal the difference of the two medians
    the paper prints beside it.
    """
    blk = _load("depth2_snr_gemma_c_rerun")["matched"]["UNFILTERED, leave-3-out"]
    assert _raw(trace, "GapPoint") == pytest.approx(
        blk["gap_human_minus_model"]["point"])
    unpaired = blk["human_budget"]["point"] - blk["model_budget"]["point"]
    assert _raw(trace, "GapPoint") != pytest.approx(unpaired, abs=1e-6), (
        "the headline gap equals the difference of the two pooled medians; "
        "either the artefact stopped pairing per cell, or the macro is reading "
        "a difference of medians, which Method forbids")
    # Close, though: they describe the same comparison, so a macro that is out
    # by more than a tenth is reading something else entirely.
    assert abs(_raw(trace, "GapPoint") - unpaired) < 0.1

    # The same construction on the third reported arm, which is the arm the
    # defect was found on.
    mb = _load("depth2_snr_mistral_b")["matched"]["UNFILTERED"]
    assert _raw(trace, "GapPointMistralB") == pytest.approx(
        mb["gap_human_minus_model"]["point"])
    assert _raw(trace, "GapPointMistralB") != pytest.approx(
        mb["human_budget"]["point"] - mb["model_budget"]["point"], abs=1e-6)


def test_variance_ratios_and_their_inflation_factors_agree(trace):
    """Phase D's numbers: a variance ratio, and the standard-error inflation
    that ratio implies. The inflation is sqrt(1 + ratio), and the clustered one
    divides by a DIFFERENT denominator -- decoder plus stem, because stem
    clustering already resamples that component. Two formulas one character
    apart, printed in adjacent sentences, both load-bearing for whether the
    paper's intervals are honest.
    """
    b = _load("paraphrase_variance")["components"]["budget"]
    assert _raw(trace, "ParaphraseOverStemBudget") == pytest.approx(
        b["paraphrase"] / b["stem"])
    assert _raw(trace, "ParaphraseOverDecoderBudget") == pytest.approx(
        b["paraphrase"] / b["decoder"])
    assert _raw(trace, "ParaphraseSEInflation") == pytest.approx(
        math.sqrt(1.0 + b["paraphrase"] / b["decoder"]))
    assert _raw(trace, "ParaphraseSEInflationClustered") == pytest.approx(
        math.sqrt(1.0 + b["paraphrase"] / (b["decoder"] + b["stem"])))
    # The clustered inflation omits only the paraphrase component, so it must be
    # the SMALLER of the two. An invariant of the derivation, independent of data.
    assert (_raw(trace, "ParaphraseSEInflationClustered")
            < _raw(trace, "ParaphraseSEInflation"))
    # Both are inflations: an interval cannot be understated by less than 1.
    assert _raw(trace, "ParaphraseSEInflationClustered") >= 1.0

    # The design's own counts, cross-checked against the variance block that was
    # computed from them: items and wordings are counted from the paraphrase
    # file, and the components carry n_stems and n_variants independently.
    assert _raw(trace, "ParaphraseItemsWord") == b["n_stems"]
    assert _raw(trace, "ParaphraseStemDFWord") == b["n_stems"] - 1
    assert _raw(trace, "ParaphraseVariantsWord") == b["n_variants"]
    assert (_raw(trace, "ParaphraseNewWordingsWord")
            == _raw(trace, "ParaphraseVariantsWord") - 1)


def test_signed_differences_keep_the_direction_the_prose_claims(trace):
    """These are subtractions whose SIGN is the finding: the correction adds to
    the budget, restricting to inside-simplex cells WIDENS the gap, the
    five-point extrapolation under-predicts. A reversed subtraction renders a
    number of the same size with the opposite meaning, and signed() prints the
    sign, so the PDF would assert the opposite of the data.
    """
    sd = _load("stacked_diagnostics")["diagnostic_2_lambda"]["real_model"]
    assert _raw(trace, "CorrectionSizePrimary") == pytest.approx(
        sd["current"]["budget"] - sd["ols"]["budget"])
    sdb = _load("stacked_diagnostics_mistral_b")["diagnostic_2_lambda"]["real_model"]
    assert _raw(trace, "CorrectionSizeMistralB") == pytest.approx(
        sdb["current"]["budget"] - sdb["ols"]["budget"])
    assert _raw(trace, "CorrectionSizePrimary") > 0, (
        "Section 4.4 says the correction ADDS to the stacked budget")

    sat = _load(bpn.SATURATION_STEM)["arms"]["gemma_c"]["budget_on_inside_simplex"]
    inside = (sat["human"]["inside_simplex"]["point"]
              - sat["model"]["inside_simplex"]["point"])
    full = sat["human"]["full"]["point"] - sat["model"]["full"]["point"]
    assert _raw(trace, "SaturationGapInside") == pytest.approx(inside)
    assert _raw(trace, "SaturationGapWidening") == pytest.approx(inside - full)
    assert _raw(trace, "SaturationGapWidening") > 0, (
        "the confound section says restricting to inside-simplex cells widens "
        "the gap; the macro now says it narrows it, so the sentence is false")

    ag = _load("asymmetry_grid_extended")
    assert _raw(trace, "BetaLocal") == pytest.approx(
        (ag["verdict"]["shared"]["model"]["budget_deattenuated"]
         - ag["grid"]["shared"]["model"]["local_interpolation"]["asymmetry"]) / 2.0)
    assert _raw(trace, "AsymmetryLocal") == pytest.approx(
        ag["grid"]["shared"]["model"]["local_interpolation"]["asymmetry"])

    mx = _load("mixture_baseline")["attrition_audit"]
    assert _raw(trace, "MixtureDropped") == mx["n_before"] - mx["n_after"]
    assert _raw(trace, "MixtureDropped") > 0

    gf = _load("generation_factorial")["arms"]["gemma_c"]["grid"]
    assert _raw(trace, "CheapBudgetDrift") == pytest.approx(abs(
        gf["R=1,Rp=1"]["budget_deattenuated"]["exact"]["point"]
        - gf["R=24,Rp=4"]["budget_deattenuated"]["exact"]["point"]))
    assert _raw(trace, "CheapNaiveDrift") == pytest.approx(abs(
        gf["R=1,Rp=1"]["budget_naive"]["point"]
        - gf["R=24,Rp=4"]["budget_naive"]["point"]))
    # The finding is that the naive estimate barely moves and the de-attenuated
    # one does. If that ordering ever reverses the paragraph is wrong, not stale.
    assert _raw(trace, "CheapNaiveDrift") < _raw(trace, "CheapBudgetDrift")
    assert _raw(trace, "CheapestGateClearingRuns") == min(
        int(k.split(",")[0].removeprefix("R="))
        for k, v in gf.items() if v["gate_verdict"] == "ESTIMABLE")


def test_the_attrition_chain_is_counted_and_named_from_the_chain(trace):
    """The table this replaced reported three filters as one row, so the
    7,020-to-4,288 drop was invisible and the step doing all the attrition was
    unnamed. The counts are now read from the chain -- and came back EIGHT where
    the pre-registration had written nine, because that document counted the
    starting population as a step.

    Recomputed, plus the invariant that makes the chain a chain: each step's
    n_before is the previous step's n_after, so a step inserted in the wrong
    place fails here rather than in a figure.
    """
    steps = _load("cell_attrition")["steps"]
    assert _raw(trace, "AttritionStepsWord") == len(steps)
    assert _raw(trace, "StepsRemovingNothingWord") == sum(
        1 for s in steps if s["removed"] == 0)
    assert _raw(trace, "NFlaggedStepsWord") == sum(
        1 for s in steps if s.get("flagged"))
    # The artefact records the flagged steps twice: as a per-step key and as a
    # top-level map. They must agree, or the count is drawn from whichever the
    # lambda happened to reach.
    assert _raw(trace, "NFlaggedStepsWord") == len(
        _load("cell_attrition")["flagged_steps"])
    for prev, nxt in itertools.pairwise(steps):
        assert prev["n_after"] == nxt["n_before"], (
            f"the chain breaks between {prev['step']!r} and {nxt['step']!r}")
        assert prev["removed"] == prev["n_before"] - prev["n_after"]
    assert _raw(trace, "CellsBeforeMatching") == next(
        s["n_before"] for s in steps if s["step"] == bpn.MATCHING_STEP)


def test_the_sweep_macros_read_where_the_arm_set_changes(trace):
    """The threshold sweep exists because a gate chosen after the fact is a
    forking path, so what matters is where the arm set CHANGES. Every one of
    these is derived from the sweep rather than from the grid constants.

    Recomputed from the sweep's rows, and cross-checked against the artefact's
    own `sensitivity` block, which the lambdas for the SET counts read but the
    ARM counts do not -- two routes through one artefact.
    """
    sweep = _load(bpn.THRESHOLD_SWEEP_STEM)
    snr = sweep["pair_snr_sweep"]
    sep = sweep["separation_sweep"]
    sens = sweep["sensitivity"]

    assert _raw(trace, "ThresholdSweepArmsLoose") == max(
        r["n_passing"] for r in snr)
    assert _raw(trace, "ThresholdSweepArmsTight") == min(
        r["n_passing"] for r in snr)
    # The same two numbers, from the block the sensitivity summary records.
    assert _raw(trace, "ThresholdSweepArmsLoose") == max(
        sens["pair_snr"]["arm_counts_seen"])
    assert _raw(trace, "ThresholdSweepArmsTight") == min(
        sens["pair_snr"]["arm_counts_seen"])

    assert _raw(trace, "ThresholdSweepSNRSets") == len(
        {tuple(r["passing"]) for r in snr})
    assert _raw(trace, "ThresholdSweepSepSets") == len(
        {tuple(r["passing"]) for r in sep})

    # The loosest gate at which EVERY gated arm passes, and the tightest at
    # which fewer pass than at the committed one. Recomputed, then checked for
    # the property that makes each quotable: monotonicity in the threshold.
    everyone = max(r["threshold"] for r in snr
                   if r["n_passing"] == len(sweep["arms"]))
    assert _raw(trace, "ThresholdSweepSNRLoose") == pytest.approx(everyone)
    committed = [r for r in snr if r["is_committed"]]
    assert len(committed) == 1, "the sweep must name exactly one committed gate"
    tighter = min(r["threshold"] for r in snr
                  if r["n_passing"] < committed[0]["n_passing"])
    assert _raw(trace, "ThresholdSweepSNRTight") == pytest.approx(tighter)
    assert everyone <= committed[0]["threshold"] <= tighter, (
        "the committed gate does not sit between the loosest gate everyone "
        "clears and the tightest gate that costs an arm; the sweep's framing "
        "assumes it does")

    # The committed gate in the sweep is the gate the gate artefacts apply.
    assert committed[0]["threshold"] == pytest.approx(
        _load("gate_intervals")["pair_snr"]["gate"])


def test_the_baseline_purchase_figures_are_internally_consistent(trace):
    """The baseline result -- "a target the paper called unreachable costs eight
    cents" -- rests on three macros per arm: the baseline needed, the extra calls
    to get there, and what they cost. The calls are the baseline shortfall times
    one repeat's call count and the cost is the calls times the per-call rate, so
    both are recomputable, and a cost quoted at another arm's rate or another
    depth's call count would otherwise just read as a different price.
    """
    # REPOINTED 2026-10-22 at the rebased siblings, because the cost macros are.
    # The call counts and the shortfalls are denominator-free and still come from
    # the originals; only the RATE and the money moved. Reading the rate from the
    # same artefact the macro reads is the point of this test, so pointing one at
    # the rebase and the other at its predecessor would make it vacuous.
    ceiling = _load(bpn.CEILING_SOURCE)
    ceiling_priced = _load(bpn.CEILING_SOURCE_REBASED)
    design = _load(bpn.COST_SOURCE_NUMBERS)["_design"]
    rate = _load(bpn.COST_SOURCE_REBASED)["_cost_per_call_usd"]
    per_repeat = design["calls_per_depth0_repeat"]

    for letter, needed, calls, cost in (
            ("GemmaA", "BaselineForGemmaA", "BaselineCallsGemmaA",
             "BaselineCostGemmaA"),
            ("MistralA", "BaselineForMistralA", "BaselineCallsMistralA",
             "BaselineCostMistralA")):
        arm = ceiling["arms"][ARM_SLUG[letter]]
        owned = arm["runs"]["0"]
        assert _raw(trace, needed) == arm["baseline_needed_both"]
        # "both" means both ceilings, so it is the later of the two.
        assert _raw(trace, needed) == max(arm["baseline_needed_tracer"],
                                          arm["baseline_needed_pair"])
        assert _raw(trace, calls) == (_raw(trace, needed) - owned) * per_repeat
        assert _raw(trace, cost) == pytest.approx(_raw(trace, calls) * rate)
        # And the macro really is reading the rebased artefact, not a stale copy
        # that happens to agree: 26413c5 moved every money figure, so a cost still
        # equal to its predecessor's would mean the repoint silently did nothing.
        assert _raw(trace, cost) == pytest.approx(
            ceiling_priced["arms"][ARM_SLUG[letter]]["extra_usd"])
        assert _raw(trace, cost) != pytest.approx(arm["extra_usd"])

    assert _raw(trace, "BaselineOwnedGemmaA") == ceiling["arms"][
        ARM_SLUG["GemmaA"]]["runs"]["0"]
    assert _raw(trace, "BaselineOwnedMistralA") == ceiling["arms"][
        ARM_SLUG["MistralA"]]["runs"]["0"]
    assert _raw(trace, "BaselineRunsNow") == ceiling["arms"][
        bpn.PRIMARY_SLUG]["runs"]["0"]

    # Each base arm cleared exactly ONE of its two ceilings, and the macro names
    # which. A sentence naming the wrong one is invisible in the PDF.
    for letter, macro in (("GemmaA", "BaselineClearedGemmaA"),
                          ("MistralA", "BaselineClearedMistralA")):
        arm = ceiling["arms"][ARM_SLUG[letter]]
        cleared = {"tracer": arm["tracer_clears_at_current_baseline"],
                   "pair": arm["pair_clears_at_current_baseline"]}
        assert sum(cleared.values()) == 1, (
            f"{letter} clears {cleared}; the prose says each base checkpoint "
            f"cleared exactly one of its two ceilings")
        which = "tracer" if cleared["tracer"] else "pair"
        assert _raw(trace, macro) == f"its {which} ceiling"

    # One baseline repeat is one profile times the item set. The lambda reads
    # n_items; the artefact also records the product, which is the quantity the
    # description names. The two coincide only while the design has exactly one
    # population profile, so that condition is asserted rather than assumed --
    # a second baseline profile would halve this figure and nothing else would
    # notice.
    assert design["n_depth0_profiles"] == 1, (
        "\\CallsPerBaselineRepeat is the item count, which is the calls in one "
        "baseline repeat only while there is one population profile")
    assert _raw(trace, "CallsPerBaselineRepeat") == per_repeat
    assert _raw(trace, "CallsPerSingleRepeat") == design["calls_per_depth1_repeat"]
    assert _raw(trace, "CallsPerPairRepeat") == design["calls_per_depth2_repeat"]
    # The baseline is the cheapest unit in the design, which is the whole point
    # of the paragraph these three serve.
    assert (_raw(trace, "CallsPerBaselineRepeat")
            < _raw(trace, "CallsPerSingleRepeat")
            < _raw(trace, "CallsPerPairRepeat"))


def test_the_reported_arm_descriptors_are_over_the_reported_arms(trace):
    """"Of the reported arms" is a basis, and the basis is the hazard.
    \\NPromptStylesWord is documented as the styles the REPORTED arms differ by
    and was wired to a function ranging over all six, including the two base
    checkpoints and the gate-failed one. Right number, wrong basis: the figure
    would have gone on reading two if a base arm had been run under a third
    style, while the sentence it supports became unsupported.

    The value cannot catch that, because the two bases coincide at two today. So
    this checks the value AND the basis, the latter through the artefacts the
    lambda touched: a figure over the reported arms must read the gate
    artefacts, and must not be computed from the cost artefact that carries
    every arm.
    """
    reported = set(bpn._reported_slugs(bpn.Results()))
    styles = {"completion" if "__completionprompt" in s else "chat"
              for s in reported}
    assert _raw(trace, "NPromptStylesWord") == len(styles)
    assert _raw(trace, "ReportedCheckpointsWord") == len(
        {s.split("__")[0] for s in reported})
    assert _raw(trace, "PrimaryCheckpointArmsWord") == sum(
        1 for s in reported if s.split("__")[0] == bpn.PRIMARY_SLUG)

    for macro in ("NPromptStylesWord", "ReportedCheckpointsWord",
                  "PrimaryCheckpointArmsWord", "ReportedArms", "ReportedArmsWord"):
        stems = set(_entry(trace, macro)["stems"])
        assert stems == set(bpn.GATE_STEMS.values()), (
            f"\\{macro} is described as a figure over the reported arms but "
            f"reads {sorted(stems)}; the reported set is defined by the gate "
            f"artefacts alone")
        assert bpn.COST_SOURCE_NUMBERS not in stems

    # Each descriptor is a partition or a sub-count of the reported arms.
    for macro in ("NPromptStylesWord", "ReportedCheckpointsWord",
                  "PrimaryCheckpointArmsWord"):
        assert 1 <= _raw(trace, macro) <= _raw(trace, "ReportedArms")


def test_a_count_read_from_a_list_matches_the_list_the_paper_names(trace):
    """Counts of flagged dimensions. Rule 8 is discharged on these, so a count
    that drifts low understates a selection effect on the study's own dimension
    -- the direction every defect in the ledger but two runs in.

    Recomputed against the list itself, and bounded by the dimension set: a
    count above the number of dimensions means the lambda is counting something
    else.
    """
    n_dims = _raw(trace, "NDimensionsWord")
    flagged = _load("depth2_snr_mistral_b")["rule8_permutation"]["flagged"]
    assert _raw(trace, "MistralBRuleEightFlaggedWord") == len(flagged)
    assert len(set(flagged)) == len(flagged), "a dimension is flagged twice"
    assert _raw(trace, "MistralBRuleEightFlaggedWord") <= n_dims

    parse = _load(bpn.PARSE_SOURCE)["our_format"]
    arm = next(a for a in parse if a["slug"] == ARM_SLUG["MistralB"])
    by_dim = arm["depths"]["2"]["by_dimension"]
    assert _raw(trace, "ThirdArmFlaggedWord") == sum(
        1 for v in by_dim.values() if v["flagged"])
    assert _raw(trace, "ThirdArmFlaggedWord") <= n_dims

    # The worst spread is the worst among the FLAGGED dimensions, not among all
    # six: an unflagged spread is not evidence of anything. Pinned as the
    # relation, which is what the docstring in _parse claims.
    flagged_spreads = [v["observed_spread"] for v in by_dim.values() if v["flagged"]]
    assert _raw(trace, "ThirdArmWorstSpread") == pytest.approx(max(flagged_spreads))
    assert _raw(trace, "ThirdArmParseRate") == pytest.approx(
        arm["depths"]["2"]["parse_rate"])

    # The human benchmark spans FEWER dimensions than the model side, which is
    # why the model-side selection check holds dimension coverage fixed.
    assert _raw(trace, "BenchmarkDimensionsWord") == len(
        _load("selection_sweep")["item4_model_side_selection"]["_matched_dimensions"])
    assert _raw(trace, "BenchmarkDimensionsWord") < n_dims


def test_the_kish_gate_sweep_brackets_the_committed_gate(trace):
    """\\GateSweepCommitted is quoted as the gate the sweep brackets. "Brackets"
    is an ordering claim about three macros, and it is the claim that makes the
    sweep a robustness check rather than a table.
    """
    sweep = _load("selection_sweep")
    assert _raw(trace, "GateSweepLow") == min(sweep["_gates_swept"])
    assert _raw(trace, "GateSweepHigh") == max(sweep["_gates_swept"])
    assert _raw(trace, "GateSweepCommitted") == sweep["_committed_gate"]
    assert (_raw(trace, "GateSweepLow") < _raw(trace, "GateSweepCommitted")
            < _raw(trace, "GateSweepHigh"))
    # The committed gate is also the gate every other figure is computed under.
    assert _raw(trace, "GateSweepCommitted") == _raw(trace, "KishGate")


def test_the_filter_spreads_are_a_range_over_one_dimensions_levels(trace):
    """Reported because a natural-seeming filter that selects on the study's own
    dimension is a finding about the estimator. A max-minus-min over the wrong
    dimension's levels would read as a smaller selection effect, which is the
    direction that flatters the design.
    """
    rates = _load("depth2_snr_pop24_cal")["filter_audits"][0]["rates"]
    for macro, dim in (("FilterEducationSpread", "education"),
                       ("FilterReligionSpread", "religion")):
        vals = list(rates[dim].values())
        assert _raw(trace, macro) == pytest.approx(max(vals) - min(vals))
        assert len(vals) > 1, f"{dim} has one level; a spread over it is zero"
        assert 0 <= _raw(trace, macro) <= 1
    # The artefact names the worst dimension itself; neither macro may exceed it.
    worst = _load("depth2_snr_pop24_cal")["filter_audits"][0]["worst_spread"]
    for macro in ("FilterEducationSpread", "FilterReligionSpread"):
        assert _raw(trace, macro) <= worst + 1e-12


def test_the_generation_counts_are_the_runs_actually_on_the_arm(trace):
    """These are load-bearing under the paper's framing: the decomposition
    becomes estimable only at a sampling density far above the one generation
    per profile prior work spends. The eighth defect was one macro describing
    two arms -- the prose said both reported arms reached the gate at
    \\PrimaryRunsPair, and the replication arm took three times that at depth 2.
    """
    primary = _load("depth2_snr_pop24_cal")["runs"]
    second = _load("depth2_snr_gemma_b_pop24_cal")["runs"]
    assert _raw(trace, "PrimaryRunsPop") == max(primary["depth0"])
    assert _raw(trace, "PrimaryRunsSingle") == max(primary["depth1"])
    assert _raw(trace, "PrimaryRunsPair") == max(primary["depth2"])
    assert _raw(trace, "SecondRunsPair") == max(second["depth2"])
    # The defect itself: the two arms' depth-2 counts are DIFFERENT, so one
    # macro cannot stand for both.
    assert _raw(trace, "SecondRunsPair") != _raw(trace, "PrimaryRunsPair")
    assert _raw(trace, "MistralBPairRuns") == _load(
        bpn.COST_SOURCE_NUMBERS)["results"][ARM_SLUG["MistralB"]][
            "current_repeats"]["depth2"]
    assert _raw(trace, "MistralCPairRuns") == _load(
        bpn.CEILING_SOURCE)["arms"][ARM_SLUG["MistralC"]]["runs"]["2"]
    assert _raw(trace, "RunsNeeded") == math.ceil(
        _load("convergence_basis")["R_implied_by_measured_slope"])


def test_the_third_arms_three_tracer_bases_stay_three_quantities(trace):
    """The paper prints THREE tracer SNRs for the third reported arm, from three
    estimators: the design-class per-option table, the cost model's
    floor-corrected pooled median, and the gate artefact's own pooled figure.
    build_paper_numbers names the first two together, on the ground that the
    count of arms above the threshold depends on which is read.

    So each is recomputed from its own artefact, and the three are required to
    stay DISTINCT. If one is ever repointed at another's field the paper prints
    one number where its prose names two estimators, which is the failure
    Method 2.4 is about and the one the comment in the generator records.
    """
    slug = ARM_SLUG["MistralB"]
    dc = _load(bpn.DESIGN_CLASS_STEM)
    per_option = max(v for k, v in dc["tracer_snr"][slug]["snr_actual"].items()
                     if int(k) >= bpn.MIN_K_FOR_DECOMPOSITION)
    corrected = _load(bpn.COST_SOURCE_NUMBERS)["results"][slug][
        "tracer_snr_corrected_median"]
    gate = _load("depth2_snr_mistral_b")["tracer_snr"]["snr"]

    assert _raw(trace, "ThirdArmTracerDesignClass") == pytest.approx(per_option)
    assert _raw(trace, "ThirdArmTracerCorrected") == pytest.approx(corrected)
    assert _raw(trace, "MistralBTracerSNR") == pytest.approx(gate)
    assert len({round(v, 6) for v in (per_option, corrected, gate)}) == 3, (
        "two of the third arm's three tracer bases now agree; the prose names "
        "them as different estimators and quotes them against each other")

    # The disclosure the two named macros exist for: the per-option figure puts
    # the arm above the design-class threshold and the corrected one puts it
    # below, so the count of arms above the threshold is basis-dependent.
    threshold = dc["snr_threshold_for_separation"]
    assert per_option >= threshold > corrected, (
        "the third arm no longer straddles the design-class threshold, so the "
        "sentence disclosing that the count depends on the basis is now making "
        "a claim the data does not support")


def test_the_arm_labels_name_distinct_arms(trace):
    """\\MistralBArm and \\MistralCArm are the same weights under different
    prompt styles, so \\OtherCheckpoint prints an identical string for both and a
    sentence contrasting them would name one model twice. These two macros exist
    to keep them apart, which they only do while they are different strings
    drawn from different artefacts.
    """
    assert _raw(trace, "MistralBArm") != _raw(trace, "MistralCArm")
    for macro, letter, stem in (("MistralBArm", "MistralB", "gate_intervals_mistral_b"),
                                ("MistralCArm", "MistralC", "gate_intervals_mistral_c")):
        art = _load(stem)
        assert art["_arm"] == ARM_SLUG[letter]
        assert _raw(trace, macro) == " ".join(art["_arm_label"].split()[:2])
    assert _raw(trace, "PrimaryCheckpoint") == _load(
        "depth2_snr_pop24_cal")["_arm"].replace("_", "/", 1)
    assert _raw(trace, "OtherCheckpoint") != _raw(trace, "PrimaryCheckpoint")
    # ModelsList is the checkpoints, not the arms: six arms over four
    # checkpoints, so the list must be shorter than the arm count.
    models = _raw(trace, "ModelsList").split(", ")
    assert len(models) == len(set(models))
    assert len(models) < _raw(trace, "NArmsWord")


# =======================================================================
# 2. THE FORMATTERS
# =======================================================================
#
# Shapes, by the factory that produced the closure. The places a formatter
# closed over are read back out of the closure, so num(3) is required to print
# three decimals and not merely some decimals.

def _shape(factory: str, fmt) -> str | None:
    """The shape a factory's output must match, or None if none is declared.

    contains() and inrange() render a BOOLEAN as the word the sentence needs,
    and they are the clearest case for shape checking: a renderer that stopped
    rendering would print "True", which reads as a value rather than as a claim
    and would not look wrong to anyone.
    """
    p = _places(fmt)
    dec = rf"\.\d{{{p}}}" if p else ""
    cap = inspect.getclosurevars(fmt).nonlocals.get("cap", False)
    word = r"[A-Z][a-z]+(-[a-z]+)?" if cap else r"[a-z]+(-[a-z]+)?"
    return {
        "num": rf"-?\d+{dec}",
        "signed": rf"[+-]\d+{dec}",
        "ci": rf"\[-?\d+{dec}, -?\d+{dec}\]",
        "signed_ci": rf"\[[+-]\d+{dec}, [+-]\d+{dec}\]",
        "pct": rf"-?\d+{dec}\\%",
        "pct_ci": rf"\[-?\d+{dec}\\%, -?\d+{dec}\\%\]",
        "points": rf"[+-]?\d+{dec} percentage points",
        "usd": rf"\\\$-?\d{{1,3}}(,\d{{3}})*{dec}",
        "count": r"-?\d{1,3}(,\d{3})*",
        "word": word,
        "ordinal": r"[a-z]+(-[a-z]+)?",
        "contains": r"contains|excludes",
        "inrange": r"inside|outside",
        "plantname": r"[a-z]+( [a-z]+)*",
        # M5: a movement below its MDE reads "less than" the MDE at two or three
        # places; at or above it, the signed point at the same precision.
        "movement": r"less than \d\.\d{2,3}|[+-]\d\.\d{2,3}",
    }.get(factory)


# One macro per formatter, so the sweep below cannot pass by covering nothing.
# These are pins on the SHAPE, not on the value: a decimal place, a sign, a
# percent sign, interval brackets, an English word. Each is chosen because the
# paper's sentence depends on that shape -- a gap with no sign reads as a
# magnitude, an interval with no brackets reads as a pair of numbers, and a bare
# `%` starts a LaTeX comment that eats the rest of the sentence.
PINNED = {
    "num": "GapInMDEs",
    "signed": "StackedBetaMin",
    "ci": "ModelBudgetCIMistralB",
    "signed_ci": "GapCI",
    "pct": "MatchingRetention",
    "pct_ci": "CoverageGapCI",
    "points": "AttainmentGap",
    "count": "ReportedArms",
    "word": "ReportedArmsWord",
    "words": "DimensionsList",
    "verdict": "MistralCGateVerdict",
    "usd": "BaselineCostGemmaA",
}


# Where the DECIMAL PLACES are themselves load-bearing. The shape sweep reads
# the places back out of the closure, so it checks that a formatter was applied
# and not which precision was chosen; these three are the places where the
# choice carries the claim, and each is a fact about the quantity rather than
# about today's value.
PINNED_PLACES = {
    # The failed purchase missed the pair SNR gate by 0.0029. At two places the
    # shortfall renders 0.00 and the sentence reports a miss of nothing.
    "PairSNRShortfall": 4,
    "MistralCGateShortfall": 4,
    # 1.497 against a gate of 1.5. At two places the arm that FAILED the gate
    # prints as sitting exactly on it, which is the opposite of the finding.
    "MistralCGatePairSNR": 3,
}


def test_the_precision_the_claim_needs_is_the_precision_pinned(trace):
    """A formatter can keep formatting and still destroy the claim, by rounding
    it away. These three figures are differences against a gate, small by
    construction: the whole content of "the purchase missed by 0.0029" is in the
    fourth decimal place.
    """
    fmts = _formatters()
    for macro, places in PINNED_PLACES.items():
        assert macro in fmts, f"\\{macro} is pinned for its precision"
        assert _places(fmts[macro]) == places, (
            f"\\{macro} renders at {_places(fmts[macro])} places; the claim it "
            f"carries needs {places}")
        # And the rounding is not already eating the figure.
        assert float(_rendered(trace, macro)) != 0.0, (
            f"\\{macro} renders as zero at {places} places")


def test_every_formatter_is_a_closure_from_a_named_factory(trace):
    """The mutation this file was asked to notice: replace a formatter with
    `lambda x: "X"` and the existing end-to-end test still passes, because it
    counts macros and resolves paths.

    A formatter in this spec is always a closure returned by one of the
    factories at the top of build_paper_numbers, so its __qualname__ names that
    factory. An inline lambda has the qualname "<lambda>" and no factory, and
    fails here -- whatever it returns.
    """
    bad = []
    for macro, fmt in _formatters().items():
        factory = _factory_of(fmt)
        target = getattr(bpn, factory, None)
        if factory == "<lambda>" or not callable(target) or fmt.__name__ != "f":
            bad.append(f"\\{macro} is formatted by {fmt!r}, not by a named "
                       f"formatter factory")
    _report(bad, "a figure is rendered by something other than a formatter")


def test_each_formatter_has_a_pinned_macro_whose_shape_is_checked(trace):
    """A shape sweep is only worth what it covers. This pins one macro per
    formatter the paper uses and checks it renders in that formatter's shape, so
    swapping signed(3) for anything that does not print a sign and three
    decimals breaks a named test rather than nothing.
    """
    fmts = _formatters()
    bad = []
    for factory, macro in PINNED.items():
        if macro not in fmts:
            bad.append(f"{factory}: \\{macro} no longer exists")
            continue
        if _factory_of(fmts[macro]) != factory:
            bad.append(f"{factory}: \\{macro} is now formatted by "
                       f"{_factory_of(fmts[macro])}")
            continue
        rendered = _rendered(trace, macro)
        if factory == "words":
            # words() escapes rather than shapes. What it guarantees is that no
            # LaTeX special arrives bare, which is the defect it exists for.
            if re.search(r"(?<!\\)[%&#_$]", rendered) or not rendered:
                bad.append(f"words: \\{macro} renders {rendered!r} with an "
                           f"unescaped LaTeX special")
            continue
        if factory == "verdict":
            # verdict() lowercases a label and escapes it; sentence case is the
            # whole transformation, so an upper-case letter means it stopped.
            if rendered != rendered.lower() or not rendered:
                bad.append(f"verdict: \\{macro} renders {rendered!r}, which is "
                           f"not the lower case the body reads as prose")
            continue
        pattern = _shape(factory, fmts[macro])
        if pattern is None or not re.fullmatch(pattern, rendered):
            bad.append(f"{factory}: \\{macro} renders {rendered!r}, which is "
                       f"not {pattern!r}")
    _report(bad, "a pinned macro does not render in its formatter's shape")


def test_the_shape_check_rejects_a_formatter_that_stopped_formatting(trace):
    """The guard above, turned on itself. A shape test that happens to accept
    "X", or an empty string, would pass for every mutation; this asserts it does
    not, so the previous test cannot be decoration.
    """
    fmts = _formatters()
    for factory, macro in PINNED.items():
        if factory in ("words", "verdict"):
            # Neither is a shape: words() escapes and verdict() lowercases, and
            # the stand-ins for those two are checked just below.
            continue
        pattern = _shape(factory, fmts[macro])
        for stub in ("X", "", "TODO", "None"):
            assert not re.fullmatch(pattern, stub), (
                f"{factory}'s shape accepts {stub!r}, so a formatter replaced by "
                f"a constant would pass the test above")

    # The two formatters checked by behaviour rather than by shape are checked
    # for being LIVE on the macro they are pinned on, which is the equivalent
    # non-vacuity statement: verdict() must have something to lower-case, and
    # words() must have something to escape. If either transformation is already
    # a no-op on its pinned macro, the check above it proves nothing.
    label = _raw(trace, PINNED["verdict"])
    assert label != label.lower(), (
        f"\\{PINNED['verdict']} reads {label!r}, which is already lower case, so "
        f"the verdict() check cannot tell sentence case from the raw label")
    assert re.search(r"(?<!\\)[%&#_$]", "a 100% check"), "the escape detector"
    specials = [m for m, f in _formatters().items()
                if _factory_of(f) == "words"
                and re.search(r"[%&#_$]", str(_raw(trace, m)))]
    assert specials, (
        "no words() figure carries a LaTeX special any more, so nothing in this "
        "file would notice if the escaping stopped")
    for macro in specials:
        assert not re.search(r"(?<!\\)[%&#_$]", _rendered(trace, macro)), macro


def test_every_macro_renders_in_the_shape_of_its_own_formatter(trace):
    """The sweep. Every figure in the paper, not just the pinned ones: a value
    that renders outside its formatter's shape means the formatter was not
    applied, or was applied to something it was not written for -- a list where
    a scalar was meant, a string where a number was.

    Formatters this file does not know a shape for are reported rather than
    skipped silently, because a new renderer is exactly where an unchecked shape
    would enter.
    """
    bad, unknown = [], set()
    for macro, fmt in _formatters().items():
        factory = _factory_of(fmt)
        if factory in ("words", "verdict", "<lambda>"):
            continue
        pattern = _shape(factory, fmt)
        if pattern is None:
            unknown.add(factory)
            continue
        if not re.fullmatch(pattern, _rendered(trace, macro)):
            bad.append(f"\\{macro} ({factory}): "
                       f"{_rendered(trace, macro)!r} is not {pattern!r}")
    _report(bad, "a figure does not render in its formatter's shape")
    assert not unknown - set(PINNED), (
        f"formatter factories with no shape declared here: {sorted(unknown)}. "
        f"Add one to _shape(), or a figure's rendering is unchecked.")


def test_a_word_and_its_digit_sibling_are_the_same_number(trace):
    """Several counts appear twice, once as a digit and once spelled, because a
    sentence may not open on a digit. They are separate macros over separate
    lambdas, so they can drift -- and the spelled one is the dangerous half: a
    word carries no digits, so the typed-literal guard is blind to it, and
    "Eight defects" sat in the paper for a day after the ninth was committed.

    Checked against a local table rather than against the generator's own
    speller, which would pass whatever that speller did.
    """
    pairs = [("ReportedArms", "ReportedArmsWord"),
             ("NoBudgetArms", "NoBudgetArmsWord"),
             ("NDefectItems", "NDefectItemsWord"),
             ("PrimaryRunsPop", "PrimaryRunsPopWord"),
             ("ArmsAboveThreshold", "ArmsAboveThresholdWord")]
    bad = []
    for digit, spelled in pairs:
        n = int(_raw(trace, digit))
        if _raw(trace, spelled) != n:
            bad.append(f"\\{digit} is {n} and \\{spelled} is "
                       f"{_raw(trace, spelled)}")
        elif n in _WORDS and _rendered(trace, spelled) != _WORDS[n]:
            bad.append(f"\\{spelled} renders {_rendered(trace, spelled)!r} for "
                       f"{n}, not {_WORDS[n]!r}")
        if _rendered(trace, digit) != f"{n:,}":
            bad.append(f"\\{digit} renders {_rendered(trace, digit)!r} for {n}")
    # The capitalised siblings open sentences; same number, leading capital.
    # The \UnreportedArmsWord pair was deleted on 2026-10-10 with the sentences
    # that used it. Both members went, so there is no pair left to check here.
    for lower, upper in (
                         ("MechanismArmsWord", "MechanismArmsWordCap"),
                         ("CostModelFalsifiedWord", "CostModelFalsifiedWordCap"),
                         ("CostModelCorroboratedWord", "CostModelCorroboratedWordCap")):
        if _raw(trace, lower) != _raw(trace, upper):
            bad.append(f"\\{lower} and \\{upper} are different numbers")
        if _rendered(trace, upper) != _rendered(trace, lower).capitalize():
            bad.append(f"\\{upper} is not \\{lower} capitalised")
    _report(bad, "a spelled count and its digit disagree")


# =======================================================================
# 3. ARM CROSSWIRING
# =======================================================================
#
# A per-arm macro family is a bare name for the primary arm plus siblings
# suffixed GemmaB, MistralB, MistralC and so on. Copy-paste is how those get
# written, and a sibling left pointing at the arm above it is invisible in the
# PDF. The trace carries each DERIVED figure's `stems` -- the artefacts the
# lambda actually touched, recorded by Results.watching as it evaluated -- so
# the artefact side needs no reimplementation here. The ARM KEY inside a
# multi-arm artefact is not in the trace, so for those the lambda's own code
# object is read: which globals and which string constants it names.


SUFFIXES = ("GemmaA", "GemmaB", "GemmaC", "MistralA", "MistralB", "MistralC",
            "ThirdArm", "Primary", "Full", "B")


def _normalised_code(code):
    """A code object's content, with line numbers factored out.

    Two textually identical lambdas on different lines produce code objects that
    compare unequal, because a nested comprehension's code object carries its
    own co_firstlineno. Comparing on content is what makes a copy-paste
    detectable at all.
    """
    if isinstance(code, types.CodeType):
        return (code.co_name, code.co_argcount, code.co_code,
                tuple(_normalised_code(c) for c in code.co_consts),
                code.co_names, code.co_varnames, code.co_freevars)
    return code


def _identity(trace, macro, fns):
    """What a figure reads, as a comparable key.

    For a FIGURE it is the artefact and the field. For a DERIVED figure it is
    the artefacts touched plus the lambda's own content, which is what
    distinguishes two siblings reading different arm keys out of ONE artefact.
    """
    e = _entry(trace, macro)
    if e["source"] == "DERIVED":
        return ("derived", tuple(e["stems"]),
                _normalised_code(fns[macro].__code__))
    return ("field", e["source"], e["path"])


def _families(trace):
    """base name -> the macros in its per-arm family, the bare name included.

    A family does NOT need a bare member. \\BaselineOwnedGemmaA and
    \\BaselineOwnedMistralA are a family with no \\BaselineOwned, and requiring
    the base to exist as a macro was how the first version of this test missed a
    crosswired pair of exactly that shape.
    """
    out = collections.defaultdict(list)
    for macro in trace["figures"]:
        for suffix in SUFFIXES:
            if macro.endswith(suffix) and macro != suffix:
                out[macro[: -len(suffix)]].append(macro)
                break
    for base in list(out):
        if base in trace["figures"]:
            out[base].append(base)
        elif len(out[base]) < 2:
            # One suffixed macro and no sibling: nothing to crosswire.
            del out[base]
    return out


def test_the_per_arm_families_each_read_a_different_source(trace):
    """The copy-paste defect, directly. \\MatchingSpread, ...GemmaB and
    ...MistralB are one sentence repeated per arm; a sibling that still names
    the previous arm's artefact renders a number that is right for some arm and
    wrong for the one the sentence is about.

    No guard in this repository could see that: the path resolves, the value is
    plausible, the audit passes. Two members of a family sharing an identity --
    the same artefacts AND the same computation -- is the failure.
    """
    fams = _families(trace)
    assert len(fams) > 20, (
        f"only {len(fams)} per-arm families found; the suffix list has probably "
        f"fallen behind the macro names and this test now covers little")
    bad = []
    for base, members in sorted(fams.items()):
        seen = {}
        for macro in members:
            key = _identity(trace, macro, _derived_fns())
            if key in seen:
                bad.append(f"\\{macro} reads exactly what \\{seen[key]} reads "
                           f"({_entry(trace, macro)['source']}), but they are "
                           f"different arms of the same family")
            seen[key] = macro
    _report(bad, "a per-arm family has two members on one source")


# Macros whose name declares an arm but which read other arms' artefacts on
# purpose. Two entries, and each has to be a reason rather than a convenience:
#
# \MistralCDepthOneFactorWord is a ratio ACROSS arms -- Mistral C's depth-1
# count over the four depth-2 repeats every arm started with, which is the
# primary arm's figure by construction.
#
# \PrimaryCheckpointArmsWord is not a figure about the primary arm at all. It
# counts how many of the REPORTED arms are the primary checkpoint, for the
# sentence that calls them "the two arms of the primary checkpoint", so it has
# to read every gate artefact to answer.
CROSS_ARM = {"MistralCDepthOneFactorWord", "PrimaryCheckpointArmsWord"}


def _single_arm_artefacts() -> dict:
    """stem -> slug, for the artefacts that are about ONE arm.

    An artefact carrying an `arms` block is about several, whatever its `_arm`
    says, so it is excluded: there the arm is a key, not the file.
    """
    out = {}
    for path in sorted(RESULTS.glob("*.json")):
        doc = json.loads(path.read_text())
        if (isinstance(doc, dict) and isinstance(doc.get("_arm"), str)
                and "arms" not in doc):
            out[path.stem] = doc["_arm"]
    return out


def _declared_arm(macro: str) -> str | None:
    """The arm a macro's NAME claims, or None.

    A suffix token counts only at a word boundary -- end of name, or followed by
    an upper-case letter. Without that, \\MistralArmsSNRDifference reads as a
    Mistral A figure, which it is not.
    """
    hits = set()
    for token, slug in ARM_SLUG.items():
        i = macro.find(token)
        while i >= 0:
            end = i + len(token)
            if end == len(macro) or macro[end].isupper():
                hits.add(slug)
            i = macro.find(token, i + 1)
    return hits.pop() if len(hits) == 1 else None


def test_a_macro_that_names_an_arm_reads_that_arms_artefact(trace):
    """The sharper form of the crosswiring check, and the one that would have
    caught a sibling repointed at a neighbour even if its arithmetic changed
    too: every per-arm artefact declares its own `_arm`, so the name on the
    macro and the arm in the file can be compared directly.

    Independent of the filename. `depth2_snr_gemma_b_pop24_cal` is a convention,
    not a guarantee; `_arm` is what the script that wrote the file recorded.

    A `_arm` field only identifies the whole file when the file is about one
    arm. dimension_paraphrase.json declares `_arm: google_gemma-2-9b-it` AND
    carries an `arms` block for two arms, so for artefacts like that the arm is
    the path segment instead.
    """
    arm_of = _single_arm_artefacts()
    assert len(arm_of) > 30, "too few per-arm artefacts found to test anything"

    bad, covered = [], 0
    for macro, e in trace["figures"].items():
        slug = _declared_arm(macro)
        if slug is None or macro in CROSS_ARM:
            continue
        stems = (list(e["stems"]) if e["source"] == "DERIVED"
                 else [e["source"][:-5]] if e["source"].endswith(".json") else [])
        single = [s for s in stems if s in arm_of]
        if single:
            covered += 1
            for stem in single:
                if arm_of[stem] != slug:
                    bad.append(f"\\{macro} names {slug} and reads {stem}.json, "
                               f"which is {arm_of[stem]}")
        elif e["source"] != "DERIVED":
            # A field read out of a multi-arm artefact: the arm is a path
            # segment, so compare that.
            named = {k for k in ARM_KEY.values()
                     if re.search(rf"(^|/){k}(/|$)", e["path"])}
            if not named:
                continue
            covered += 1
            if named != {KEY_OF_SLUG[slug]}:
                bad.append(f"\\{macro} names {slug} and reads the "
                           f"{sorted(named)} block of {e['source']}")
    _report(bad, "a macro reads another arm's artefact")
    assert covered > 25, (
        f"only {covered} arm-named figures resolved to one arm; ARM_SLUG or the "
        f"naming convention has moved")


def test_a_macro_on_a_shared_artefact_names_its_own_arm_key(trace):
    """The other half. remedy_cost, ceiling_check and design_class each carry
    every arm, so the arm is a KEY and the trace cannot see it: two siblings
    reading one file look identical from the outside.

    So for a figure whose sources are all multi-arm, the lambda is required to
    name its arm -- as a slug constant, or as the artefact's own per-arm label.
    A sibling copied without changing the key names the wrong arm and fails
    here.
    """
    arm_json = _single_arm_artefacts()
    fns = _derived_fns()
    bad, covered = [], 0
    for macro, e in trace["figures"].items():
        if e["source"] != "DERIVED" or macro in CROSS_ARM:
            continue
        slug = _declared_arm(macro)
        if slug is None or any(s in arm_json for s in e["stems"]):
            continue
        code = fns[macro].__code__
        consts = {c for c in code.co_consts if isinstance(c, str)}
        globals_named = {getattr(bpn, n, None) for n in code.co_names}
        key = KEY_OF_SLUG[slug]
        covered += 1
        if not (slug in consts or slug in globals_named
                or any(slug in c for c in consts)
                or any(re.search(rf"(^|/|_){key}(/|$)", c) for c in consts)):
            bad.append(f"\\{macro} names {slug} but its lambda mentions no key "
                       f"for it: consts={sorted(consts)[:6]}, "
                       f"globals={sorted(n for n in code.co_names)[:6]}")
    _report(bad, "a figure on a shared artefact does not name its arm")
    assert covered > 10, (
        f"only {covered} arm-named figures read shared artefacts; this test is "
        f"covering less than it was written for")


# EMPTY, and it was emptied by the defect it was recording. The pair was
# ArmsCostFalsifiedWord, quoted in Limitations as "unreported arms whose
# remaining cost is a lower bound", and CostModelFalsifiedWord, quoted in Figure
# 1's caption as "arms where the projected requirement was met and the gate still
# failed". Those are different sets, the lambda was the second for both, and they
# coincided only while no reported arm had had its projection falsified.
# Promoting the gate-failed arm to the main text on 2026-10-10 broke that
# coincidence and made the first description false, so the alias was deleted and
# one lambda now has one name. The declaration stays empty rather than being
# removed, because the test below needs somewhere to put the next one and an
# allowlist that has to be re-invented is an allowlist that gets skipped.
KNOWN_TWINS: set[tuple[str, str]] = set()


def test_two_macros_with_one_computation_differ_in_what_they_render(trace):
    """A pair of DERIVED entries that compute the same thing the same way is
    either a word/digit pair, which is deliberate, or a duplicate nobody
    noticed, which is how a macro ends up quoted for a quantity it does not
    measure.

    This finds them by content -- identical sources and identical lambda -- and
    requires each group to differ in its RENDERING, so the deliberate pairs pass
    and an accidental alias has to be declared.
    """
    fns = _derived_fns()
    fmts = _formatters()
    groups = collections.defaultdict(list)
    for macro in fns:
        e = _entry(trace, macro)
        groups[(tuple(e["stems"]),
                _normalised_code(fns[macro].__code__))].append(macro)

    bad = []
    for members in groups.values():
        if len(members) < 2:
            continue
        # Same computation, so the same number. That part is required.
        for macro in members[1:]:
            if _raw(trace, macro) != _raw(trace, members[0]):
                bad.append(f"\\{macro} and \\{members[0]} share a computation "
                           f"and return different values")
        seen = {}
        for macro in members:
            key = (_factory_of(fmts[macro]),
                   inspect.getclosurevars(fmts[macro]).nonlocals.get("cap"))
            if key in seen and tuple(sorted((seen[key], macro))) not in {
                    tuple(sorted(t)) for t in KNOWN_TWINS}:
                bad.append(f"\\{macro} is an undeclared alias of \\{seen[key]}: "
                           f"same sources, same lambda, same formatter")
            seen[key] = macro
    _report(bad, "an undeclared duplicate macro")


def test_the_declared_twins_still_hold_the_same_value(trace):
    """The allowlist above is a statement about today's data, so it has to be
    checked rather than trusted: if the two counts ever diverge, the pair is no
    longer an alias and one of the two sentences has become false.
    """
    for a, b in KNOWN_TWINS:
        assert _raw(trace, a) == _raw(trace, b), (
            f"\\{a} and \\{b} have diverged; they are described as different "
            f"sets and computed identically, so the descriptions now matter")
