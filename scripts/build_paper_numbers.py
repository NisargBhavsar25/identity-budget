#!/usr/bin/env python
"""Generate paper/generated/numbers.tex from the committed result JSONs.

Run:  python scripts/build_paper_numbers.py        (no tokens, CPU only)

WHY THIS EXISTS

No number is ever typed into the paper. Every figure in the prose is a LaTeX
macro defined here and traced back to the field of the JSON that produced it.

This is not a style preference. `audit_email_draft3.py` exists because
hand-transcribing 38 figures into an email had already produced two mismatches
and three imprecisions, and the analysis scripts themselves have had five
separate wrong-key defects, every one of which was SILENT -- it returned a
plausible number rather than an error. A paper carries several hundred figures
and three of its headline claims have already been withdrawn or restated.
Auditing makes a mismatch detectable; generating makes it impossible.

The consequence to keep in mind: when a JSON changes, the PDF changes. The
Makefile regenerates and runs `git diff --exit-code`, so a stale figure is a
failed build rather than a wrong sentence.

HOW TO ADD A FIGURE

Append to FIGURES a (macro, json stem, slash path, formatter). The macro name
must be letters only -- LaTeX \\newcommand accepts no digits or underscores --
so `GapPoint`, never `gap_point` or `GapR12`. Spell numbers out: `GapRTwelve`.

For anything computed from more than one field, append to DERIVED instead, so
the arithmetic lives here next to its inputs rather than in the prose. "4.8x its
MDE" is a division, and a division typed into a sentence is a figure nobody can
check.
"""

from __future__ import annotations

import json
import math
import pathlib
import re
import subprocess
import sys

import yaml

RESULTS = pathlib.Path("results/pilot")


def _committed_result_artefacts() -> int:
    """How many result JSONs the REPOSITORY holds, not how many are on disk.

    This was `len(list(RESULTS.glob("*.json")))` until 2026-10-12, under a
    docstring and a sentence in Method that both say "committed". A glob counts
    whatever is sitting in the working tree, so an uncommitted artefact inflated
    it, and the paper would have told a reader the repository holds files that
    it does not. The defect was invisible while the tree happened to be clean,
    which is the condition this project's own Method warns about: a quantity
    computed on one basis and read as though it came from another.

    `git ls-files` counts tracked files, including ones staged but not yet
    committed. That is the right answer at the moment a build is committed, and
    it is never larger than the truth by more than the index the author is about
    to write.

    DIRECT CHILDREN ONLY, which the first version of this fix got wrong. The
    glob it replaced was `*.json`, so it never descended; `git ls-files` does,
    and results/pilot/depth2_samples holds six per-arm sample dumps that are not
    analyses. Counting them took the figure from 152 to 158 and would have
    overstated the sentence in the other direction.
    """
    out = subprocess.run(["git", "ls-files", "-z", "--", str(RESULTS)],
                         capture_output=True, text=True, check=True).stdout
    here = {str(RESULTS)}
    return sum(1 for p in out.split("\0")
               if p.endswith(".json") and str(pathlib.PurePath(p).parent) in here)
OUT = pathlib.Path("paper/generated/numbers.tex")
TRACE = pathlib.Path("paper/generated/numbers.trace.json")

MACRO_RE = re.compile(r"^[A-Za-z]+$")


def _die(msg: str):
    """Fail the build from inside a DERIVED lambda.

    A lambda cannot hold a statement, so an invariant it needs to assert has
    nowhere to go but a call. Used where a macro's own description asserts
    something about more than the field it reads -- "on both plants" -- so that
    the claim fails the build if it stops being true, instead of printing one
    plant's value under a sentence that speaks for two.
    """
    raise SystemExit(f"build_paper_numbers: {msg}")

# The arm the budget gap is established on.
PRIMARY_SLUG = "google_gemma-2-9b-it"
# The replication arm: the SAME checkpoint under the base prompt, estimable since
# the population purchase. Both are reported, so neither counts toward the arms
# for which no budget is given.
SECOND_SLUG = "google_gemma-2-9b-it__completionprompt"
# The arm the ceiling was discovered on, named so the macros cannot drift to
# a different one if the reported set changes.
MISTRAL_C_SLUG = "mistralai_Mistral-7B-Instruct-v0.3"
# The two base checkpoints. These are the arms whose tracer ceiling falls below
# the design-class threshold at the baseline we own, and the two the paper names
# when it prices baseline generation. Named rather than selected by predicate so
# that a prose sentence saying "the base checkpoints" cannot come to mean
# something else without this line changing.
# The artefact that carries every arm, reported or not, and so defines how many
# arms the design has. build_paper_tables.COST_SOURCE is the same file.
#
# Repointed 2026-10-01 from remedy_cost_ceiling.json, which carried two cost
# defects: it priced a depth-2 repeat at the full dimension enumeration (272
# profiles) when generation only produces the 234 with a human benchmark, and it
# computed what remained to buy from RUN FILES, so the four unreported arms were
# credited with two complete depth-2 repeats when they carry 1.14 to 1.20. The two
# run in opposite directions. See run_remedy_cost.profiles_per_depth() and
# records_per_depth(), and defects 10 and 11 in docs/defects.yaml.
# Repointed 2026-10-24 at the seven-arm chain (`_gemma27` stems): the 27B
# checkpoint entered run_endpoints.ARMS and the five cost-chain artefacts were
# re-run from the SNR calibration down. Every one of the six existing arms is
# leaf-identical to the six-arm file it supersedes; what moved is the cross-arm
# summary ranges, the arm counts and the multiplicity correction in the parse
# audit (72 -> 84 tests). The six-arm files are KNOWN STALE in check_run_basis.
COST_SOURCE_NUMBERS = "remedy_cost_gemma27"
# The rule-8 parse audit. Repointed 2026-10-06: the pop24 file it replaced was
# computed before the third reported arm's intersection generations were bought, so
# it described that arm at one generation per cell and the audit stood discharged on
# two of three reported arms. The refreshed file declares a run basis; pop24 did not.
PARSE_SOURCE = "parse_selection_gemma27"
CEILING_SOURCE = "ceiling_check_gemma27"

# THE REBASED SIBLINGS, 2026-10-22. The pilot's two cost constants divided $7.88
# and 5.15 GPU-hours by 68,963 records when the invoice window holds 79,103: the
# 10,140-call quarantined arm in results/gen/_invalid/ was generated on Modal on
# 2026-09-16 and BILLED, and only the denominator excluded it. So every published
# money figure fell 12.617% and every GPU-hour figure 13.193% when the rate was
# corrected. Those two moves differ, and neither is the 14.70% denominator ratio,
# because the committed constants were roundings of the old ratio that went
# opposite ways: 0.000114 rounded DOWN from 0.00011426, 0.27 rounded UP from
# 0.26884. Do not quote one percentage for both.
#
# THESE ARE NOT DROP-IN REPLACEMENTS and must not be substituted for the constants
# above. The rebased artefacts carry the RATE-DERIVED fields only, so a macro
# pointed at them for an SNR, a repeat count or a family size raises KeyError
# rather than reading a stale number out of a file that looks fresh. That is
# deliberate: ten lambdas move, nothing else. Their predecessors stay in REQUIRED
# and stay the paper's source for every denominator-free figure in them, which is
# also why neither is marked KNOWN STALE -- that marker is whole-file and would
# switch off the run-basis check on files the paper still leans on.
COST_SOURCE_REBASED = "remedy_cost_gemma27_rebased"
CEILING_SOURCE_REBASED = "ceiling_check_gemma27_rebased"
# The repair price and the hardware-and-pricing basis, from the same seven-arm
# chain. The cost basis carries the H100 bill the 27B arm was billed on, read
# from `modal billing report` on the day, beside the pilot bill.
REPAIR_PRICE_STEM = "correction_invariance_price_gemma27_rebased"
COST_BASIS_STEM = "cost_basis_gemma27"
GEMMA_A_SLUG = "google_gemma-2-9b"
MISTRAL_A_SLUG = "mistralai_Mistral-7B-v0.3"
MISTRAL_B_SLUG = "mistralai_Mistral-7B-Instruct-v0.3__completionprompt"
# The fourth checkpoint, bought 2026-10-24 (docs/PILOT.md, "RESULT: the 27B arm
# is ESTIMABLE at four repeats"). EVALUATED, and not yet in GATE_STEMS: the arm
# enters the reported set when its per-arm artefact set is complete and wired
# (work order round 5, M9), not when its gate artefact lands on disk.
GEMMA27_SLUG = "google_gemma-2-27b-it"
# Slug -> the gate artefact that holds its VERDICT. An arm with no entry here has
# not been evaluated, which is a different thing from having failed.
GATE_STEMS = {
    # 2026-11-26: both Gemma chat arms are rerun and stand in (docs/PILOT.md,
    # RESULT G), so each gate verdict is read from its rerun's artefact.
    PRIMARY_SLUG: "depth2_snr_gemma_c_rerun",
    SECOND_SLUG: "depth2_snr_gemma_b_pop24_cal",
    MISTRAL_C_SLUG: "depth2_snr_mistral_c_tranche2",
    MISTRAL_B_SLUG: "depth2_snr_mistral_b",
    # The 27B checkpoint, bought to 24/24/4 on 2026-10-24 and ESTIMABLE at the
    # four-repeat purchase (docs/PILOT.md, "RESULT: the 27B arm"). Its per-arm
    # artefacts carry the suffix _gemma27_c and its macros the suffix GemmaLargeC
    # (a macro name takes letters only).
    GEMMA27_SLUG: "depth2_snr_gemma27_c_r4",
}
# The common-item basis artefact, FOUR arms since 2026-10-24. The three-arm
# file it supersedes reproduces inside it exactly.
COMMON_ITEM_BASIS = "common_item_basis_4arms"


def _reported_slugs(J) -> tuple[str, ...]:
    """Arms reporting a budget, READ FROM EACH GATE ARTEFACT'S OWN VERDICT.

    This was the hardcoded tuple `(PRIMARY_SLUG, SECOND_SLUG)` until 2026-10-01,
    which is a MEASURED fact typed as a constant -- the same class of error as
    deriving Table 1's budget-reported column from whether an arm had been
    measured. It was correct for as long as the two Gemma arms were the only ones
    evaluated, and it went wrong the moment Mistral B cleared both gates: every
    macro below would have kept saying two, counted the new arm among the
    unreported, and priced GPU-hours to bring it to a gate it had already passed.
    Nothing here infers a verdict; it reads one.
    """
    # J[stem], NEVER J.get(stem). Results is a lazy dict that loads on
    # __missing__, and dict.get() does not call __missing__ -- so .get() returns
    # None for every stem not already loaded and each arm reads as unevaluated.
    # Written that way first on 2026-10-01: ReportedArms stayed at 2 with a
    # cleared gate artefact sitting on disk, silently, which is the failure this
    # function exists to prevent. A missing file must raise, and it does.
    return tuple(s for s, stem in GATE_STEMS.items()
                 if J[stem].get("verdict") not in (None, "NOT ESTIMABLE"))
# The decomposition needs K >= 4, so every pooled figure in the paper excludes
# K = 3 and a "best tracer SNR" that includes it is comparable with nothing else.
MIN_K_FOR_DECOMPOSITION = 4

# The design-class artefact, named once because five macros and one figure read
# it. The 2026-09-28 file it supersedes was computed when Mistral C had 4 depth-1
# repeats; disk has 68, and refreshing it moved \ArmsAboveThreshold (2 at the time,
# 4 now -- the point is that this artefact moves it, not the particular value). It carried no `_run_basis`, so check_run_basis.py could not see it go
# stale. This one does, and it is in that script's REQUIRED list.
DESIGN_CLASS_STEM = "design_class_gemma27"
# The two controls re-run with the 27B arm appended last, 2026-10-24: every
# existing arm's block is bit-identical to the committed file it supersedes and
# only the cross-arm counts and the enumerating summary string move.
THRESHOLD_SWEEP_STEM = "threshold_sweep_gemma27"
SATURATION_STEM = "saturation_gemma27"

# --------------------------------------------------------------- formatters

def num(places: int):
    def f(v):
        return f"{float(v):.{places}f}"
    return f


def signed(places: int):
    def f(v):
        return f"{float(v):+.{places}f}"
    return f


def ci(places: int):
    """A 2-element bootstrap interval, rendered once, the same way everywhere."""
    def f(v):
        lo, hi = float(v[0]), float(v[1])
        return f"[{lo:.{places}f}, {hi:.{places}f}]"
    return f


def signed_ci(places: int):
    def f(v):
        lo, hi = float(v[0]), float(v[1])
        return f"[{lo:+.{places}f}, {hi:+.{places}f}]"
    return f


def pct(places: int):
    def f(v):
        return f"{float(v) * 100:.{places}f}\\%"
    return f


def points(places: int):
    r"""A DIFFERENCE of two percentages, which is percentage points and not a
    percent. \AttainmentGap{} rendered as "12.7\%", which reads as a relative
    change of 12.7% rather than the 70.1-against-82.8 gap it is."""
    def f(v):
        return f"{float(v) * 100:.{places}f} percentage points"
    return f


def pct_ci(places: int):
    def f(v):
        lo, hi = float(v[0]) * 100, float(v[1]) * 100
        return f"[{lo:.{places}f}\\%, {hi:.{places}f}\\%]"
    return f


def count():
    def f(v):
        return f"{int(v):,}"
    return f


# --- numbers as English words ---------------------------------------------
#
# WHY THESE EXIST
#
# The paper said "Eight defects of exactly this shape" and "All eight ran in the
# same direction" for a day after the ninth was found, written up and committed.
# Four guards were green throughout. A spelled-out number is invisible to the
# typed-literal check, which looks for digits, and `make check` can only compare
# a generated file against its source -- and this count had no source.
#
# So a count that reads as a word in the prose still comes from a file, and these
# render it. The prose keeps its voice; the figure keeps its provenance.

_ONES = ("zero", "one", "two", "three", "four", "five", "six", "seven", "eight",
         "nine", "ten", "eleven", "twelve", "thirteen", "fourteen", "fifteen",
         "sixteen", "seventeen", "eighteen", "nineteen")
_TENS = ("", "", "twenty", "thirty", "forty", "fifty", "sixty", "seventy",
         "eighty", "ninety")
_ORDINALS = ("zeroth", "first", "second", "third", "fourth", "fifth", "sixth",
             "seventh", "eighth", "ninth", "tenth", "eleventh", "twelfth",
             "thirteenth", "fourteenth", "fifteenth", "sixteenth",
             "seventeenth", "eighteenth", "nineteenth")


def _spell(n: int) -> str:
    """0-99 in words. Above that a paper should print the digits anyway."""
    if not 0 <= n < 100:
        raise SystemExit(
            f"{n} is outside the range these formatters spell (0-99). Print the "
            f"digits with count() instead of inventing a word for it.")
    if n < 20:
        return _ONES[n]
    tens, ones = divmod(n, 10)
    return _TENS[tens] + (f"-{_ONES[ones]}" if ones else "")


def word(cap: bool = False):
    """An integer as an English word: 9 -> "nine", or "Nine" when cap.

    For a count the prose spells out. "All \\NDefectsWord{} ran in the same
    direction" reads as English and cannot drift from the ledger.

    `cap` exists because a spelled count can begin a sentence, and a macro that
    renders lower case there is a typo the generator produced. The alternative --
    rewriting the sentence so the number never leads -- bends the prose around the
    tooling, which is how generated figures start getting typed in by hand again.
    """
    def f(v):
        s = _spell(int(v))
        return s[0].upper() + s[1:] if cap else s
    return f


def ordinal():
    """An integer as an English ordinal: 8 -> "eighth".

    The Conclusion names WHICH defect an outside reader found, so the ordinal is
    a figure too. It moved when the ninth was added and nothing noticed.
    """
    def f(v):
        n = int(v)
        if n < 20:
            return _ORDINALS[n]
        tens, ones = divmod(n, 10)
        if not 2 <= tens <= 9:
            raise SystemExit(f"{n} is outside the range ordinal() spells (0-99)")
        # "twentieth", not "twentyth": a round ten drops the y and takes -ieth.
        if not ones:
            return _TENS[tens][:-1] + "ieth"
        return f"{_TENS[tens]}-{_ORDINALS[ones]}"
    return f


def usd(places: int):
    """A price, with the dollar sign escaped for LaTeX.

    Prices are quoted beside GPU-hours because the two answer different
    questions -- what it costs and what it takes -- and the baseline result turns
    on the first: a target the paper called unreachable costs eight cents.
    """
    def f(v):
        return f"\\${float(v):,.{places}f}"
    return f


def words():
    """A verdict string, LaTeX-escaped. Verdicts are quoted, never paraphrased."""
    def f(v):
        s = str(v)
        for a, b in (("\\", "\\textbackslash{}"), ("&", "\\&"), ("%", "\\%"),
                     ("_", "\\_"), ("#", "\\#"), ("$", "\\$")):
            s = s.replace(a, b)
        return s
    return f


def inrange():
    r"""A boolean about the de-attenuation's calibrated range, as the prose says it.

    True renders "inside", False "outside". Added 2026-10-10. The two-point
    calibration is a line through a collapse anchor and an additive anchor, so
    inverting a measured value is interpolation between them and extrapolation
    beyond them, and the artefacts have recorded which all along in a field no
    macro read. A paper that quotes an extrapolated budget without saying it
    extrapolated is making a stronger claim than its calibration supports.
    """
    def f(v):
        if not isinstance(v, bool):
            raise SystemExit(
                f"inrange() renders a boolean and got {type(v).__name__} "
                f"({v!r}); a truthiness test here would read a missing field as "
                f"'outside' and a zero as 'outside' too.")
        return "inside" if v else "outside"
    return f


def contains():
    r"""A boolean about an interval, as the word the prose needs.

    True renders "contains" and False "excludes". Added 2026-10-10 for the 2x2's
    containment reading, where whether a plant's interval covers the observed
    statistic is the result and not a detail. It is a macro rather than a typed
    word for the usual reason: a boolean can flip when an artefact is regenerated,
    and a typed word cannot, so a typed one would sit outside the narrative gate
    while asserting the thing most likely to have changed.
    """
    def f(v):
        if not isinstance(v, bool):
            raise SystemExit(
                f"contains() renders a boolean and got {type(v).__name__} "
                f"({v!r}). A truthiness test here would turn 0.0 into "
                f"'excludes' and 0.5 into 'contains', which is a coin flip "
                f"dressed as a result.")
        return "contains" if v else "excludes"
    return f


def plantname():
    r"""A planted-truth key as the prose can say it: underscores become spaces.

    The keys are `additive`, `collapse`, `blend`, `item_varying_coin` and
    `item_varying_observed`. Printed raw they arrive LaTeX-escaped as
    item\_varying\_observed, which is a variable name in the middle of a sentence.
    Only the separator changes, so the plant a figure names is still the plant the
    artefact named.
    """
    base = words()

    def f(v):
        return base(str(v).replace("_", " "))
    return f


def verdict():
    r"""A verdict string in sentence case, so the body reads as prose.

    Added 2026-10-10. These labels were printed in the capitals the
    pre-registration wrote them in, which made the results read as a list of
    awards to a reader who did not already know the scheme. Two outside readers
    said so independently, and the capitals were the single largest contributor.

    THE MACRO IS KEPT RATHER THAN THE WORD BEING TYPED. A verdict is not a number
    but it is still a value that can move, and a typed one would sit outside every
    guard in this file: check_number_narrative.py gates the SENTENCE around a
    figure whose VALUE changed, and a label spelled into the prose can never
    change, so it can never be gated. Lowercasing is the whole transformation,
    with no paraphrase, so the artefact's own wording is still what prints.
    """
    base = words()

    def f(v):
        return base(v).lower()
    return f


# ------------------------------------------------------------------ the spec
#
# Grouped by the claim each figure belongs to, so a reader of this file can see
# what the paper asserts without opening the paper.

FIGURES = [
    # --- ITEM 19, paraphrase variance propagated to the dimension result. Phase
    # --- D measured paraphrase variance at 1.77 times between-stem variance on
    # --- the budget, and the dimension intervals were stem-clustered only.
    ("DimensionRhoSource", "dimension_paraphrase", "rho/source", verdict()),
    ("DimensionSEInflation", "dimension_paraphrase",
     "rho/inflation_factor", num(2)),
    ("DimensionParaphraseVerdict", "dimension_paraphrase",
     "verdict/name", verdict()),
    ("ZoneCoefficientCIInflated", "dimension_paraphrase",
     "arms/gemma_c/dimensions/zone/ci_inflated", signed_ci(3)),
    ("ZoneContrast", "dimension_paraphrase",
     "arms/gemma_c/contrast/point", signed(3)),
    ("ZoneContrastCI", "dimension_paraphrase",
     "arms/gemma_c/contrast/ci_stem_clustered", signed_ci(3)),
    ("ZoneContrastCIInflated", "dimension_paraphrase",
     "arms/gemma_c/contrast/ci_inflated", signed_ci(3)),
    ("ZoneContrastCIMistralB", "dimension_paraphrase",
     "arms/mistral_b/contrast/ci_stem_clustered", signed_ci(3)),
    ("ZoneContrastBreakEvenRho", "dimension_paraphrase",
     "verdict/break_even_rho", num(2)),
    ("DimensionBonferroniThreshold", "dimension_paraphrase",
     "multiplicity/gemma_c/threshold", num(4)),
    ("DimensionBonferroniFamilyWord", "dimension_paraphrase",
     "multiplicity/gemma_c/family_size", word()),
    # --- ITEM 18, simplex saturation. The reviewer's confound: if model
    # --- single-feature shifts are exaggerated, the additive prediction leaves
    # --- the simplex, projection pulls it back, and a budget near one follows
    # --- with nothing discarded. The model clip rate was built in 2026-09 and
    # --- printed nowhere, while the human one WAS printed, which reads in
    # --- exactly the wrong direction.
    ("SaturationVerdict", SATURATION_STEM, "verdict/per_arm/gemma_c", verdict()),
    ("SaturationClipModel", SATURATION_STEM,
     "arms/gemma_c/off_simplex/model/rate", pct(2)),
    ("SaturationHumanOverModelClip", SATURATION_STEM,
     "arms/gemma_c/clipping_falsification/human_clip_over_model", num(1)),
    ("SaturationModelDeficit", SATURATION_STEM,
     "arms/gemma_c/clipping_falsification/model_growth_deficit_pooled_l2",
     signed(3)),
    ("SaturationHumanDeficit", SATURATION_STEM,
     "arms/gemma_c/clipping_falsification/human_growth_deficit_pooled_l2",
     signed(3)),
    ("SaturationDeficitShare", SATURATION_STEM,
     "arms/gemma_c/growth/model/l2/deficit_share_explained_by_clipping", pct(1)),

    # --- ITEM 21, the calibration's two untested assumptions.
    # THE FIVE-POINT GRID ON THE REFITTED HUMAN PLANT, 2026-10-23. The verdict
    # asks whether the five-point slope interval contains the two-point slope
    # the paper inverts through, so the grid and that slope have to be on one
    # plant. Run against the superseded slope it returned NONLINEAR, which is a
    # plant mismatch and not a curvature finding, and is why the flag reads the
    # refitted line.
    ("LinearityVerdict", "calibration_linearity_nested",
     "verdict/overall/name", verdict()),
    ("LinearityModelRSq", "calibration_linearity_nested",
     "fit/model/five_point/r2", num(4)),
    ("LinearityGapMovement", "calibration_linearity_nested",
     "five_point_deattenuation/gap_movement", signed(3)),
    ("IndepHalfVerdict", "planted_additive_paired_indep",
     "independent_half/verdict", verdict()),
    ("IndepHalfGapMovement", "planted_additive_paired_indep",
     "independent_half/gap_movement", signed(3)),
    ("IndepHalfGap", "planted_additive_paired_indep",
     "gap/deattenuated/point", num(3)),
    ("IndepHalfGapCI", "planted_additive_paired_indep",
     "gap/deattenuated/ci", ci(3)),
    ("IndepHalfGapInMDEs", "planted_additive_paired_indep",
     "gap_in_mdes_deattenuated", num(1)),
    ("IndepHalfGapGate", "planted_additive_paired_indep",
     "independent_half/gate", num(2)),

    # --- ITEM 20, the cell funnel. The paper attributed the matching loss to
    # --- the Kish gate, which removes zero cells at that step.
    ("FunnelVerdict", "cell_funnel", "verdict", verdict()),
    ("FunnelCoverageShare", "cell_funnel", "coverage_share_sequential", pct(1)),
    ("FunnelCoverageShapley", "cell_funnel", "coverage_share_shapley", pct(1)),
    ("FunnelKishRemoved", "cell_funnel", "funnel/1/removed", count()),
    ("FunnelStart", "cell_funnel", "n_start", count()),
    ("FunnelMatched", "cell_funnel", "n_matched", count()),
    ("CoveredRetentionMuslim", "cell_funnel_gemma_c_rerun",
     "cumulative_religion_retention/covered_to_matched/Muslim/retention", pct(1)),
    ("CoveredRetentionJain", "cell_funnel_gemma_c_rerun",
     "cumulative_religion_retention/covered_to_matched/Jain/retention", pct(1)),
    ("KishProfilesPossible", "cell_funnel",
     "upstream_kish_gate/n_pair_profiles_possible", count()),
    ("KishProfilesRetained", "cell_funnel",
     "upstream_kish_gate/n_pair_profiles_retained", count()),
    ("KishProfileRetentionJain", "cell_funnel",
     "upstream_kish_gate/religion_pilot_dimensions_only/Jain/retention", pct(1)),
    ("KishProfileRetentionHindu", "cell_funnel",
     "upstream_kish_gate/religion_pilot_dimensions_only/Hindu/retention", pct(1)),
    # --- ITEM 17, the one-generation budget. The review asked for it because the
    # --- paper claimed the budget was not estimable cheaply and never said what
    # --- its own pipeline returns cheaply. "R=1,Rp=1" is one generation at every
    # --- depth, the cheapest cell of the pre-registered factorial.
    ("OneGenNaiveBudget", "generation_factorial",
     "arms/gemma_c/grid/R=1,Rp=1/budget_naive/point", num(3)),
    ("OneGenNaiveBudgetCI", "generation_factorial",
     "arms/gemma_c/grid/R=1,Rp=1/budget_naive/ci", ci(3)),
    ("OneGenTrueBudget", "generation_factorial",
     "arms/gemma_c/grid/R=1,Rp=1/budget_deattenuated/exact/point", num(3)),
    ("OneGenTrueBudgetCI", "generation_factorial",
     "arms/gemma_c/grid/R=1,Rp=1/budget_deattenuated/exact/ci", ci(3)),
    ("OneGenPlantRecovered", "generation_factorial",
     "arms/gemma_c/grid/R=1,Rp=1/calibration/exact/additive_recovered", num(3)),
    ("OneGenIdentifiedShare", "generation_factorial",
     "arms/gemma_c/grid/R=1,Rp=1/attrition/identified_share", pct(1)),
    ("OneGenLostCells", "generation_factorial",
     "arms/gemma_c/grid/R=1,Rp=1/attrition/unidentified", count()),
    ("OneGenCells", "generation_factorial",
     "arms/gemma_c/n_headline_cells", count()),
    # --- THE CALIBRATION LINE THE DE-ATTENUATION DIVIDES BY. Added 2026-10-12,
    # --- because the fourth review asked for it and it was nowhere: the paper
    # --- printed \OneGenTrueBudget without the line that produced it, so a
    # --- reader could not tell a large correction from a division by a
    # --- near-zero slope. It is the former, and the anchors say so. The line is
    # --- fitted through two planted truths -- a collapse plant at a budget of
    # --- one and an additive plant at two -- so the span between the anchors IS
    # --- the slope, and the slope is how much of a unit of real budget survives
    # --- to be measured.
    ("OneGenPlantRecoveredCollapse", "generation_factorial",
     "arms/gemma_c/grid/R=1,Rp=1/calibration/exact/collapse_recovered", num(3)),
    ("OneGenCalibrationSlope", "generation_factorial",
     "arms/gemma_c/grid/R=1,Rp=1/calibration/exact/slope", num(3)),
    # --- THE SAME LINE WITH THE BASELINE SHARED, which is the one comparison in
    # --- the grid that isolates baseline sharing with NO composition change:
    # --- same cells, same draws, same plants, and the only difference is
    # --- whether the regressand and both regressors are referred to one noisy
    # --- baseline or to the un-noised population mean. It is the reviewer's
    # --- proposed mechanism for the non-monotone measured budget, and it is
    # --- large. Do NOT argue the mechanism from the (1,1)-to-(1,4) column move
    # --- instead: that move changes the identified cell set from
    # --- \OneGenCells to \PairOnlyCells, so composition is confounded with it.
    ("OneGenSharedSlope", "generation_factorial",
     "arms/gemma_c/grid/R=1,Rp=1/calibration/shared/slope", num(3)),
    ("OneGenSharedTrueBudget", "generation_factorial",
     "arms/gemma_c/grid/R=1,Rp=1/budget_deattenuated/shared/point", num(3)),
    # --- THE INSENSITIVITY FIGURE. On the plant that carries the term we know
    # --- is present at one generation, an ADDITIVE composer is measured at
    # --- essentially the value we measure, so a raw reading of about one there
    # --- is what the instrument returns whatever the truth. Printed beside
    # --- \OneGenSharedSlope, which IS the whole distance between the two
    # --- planted truths in measured units, because the truths are one apart.
    ("OneGenSharedAdditive", "generation_factorial",
     "arms/gemma_c/grid/R=1,Rp=1/calibration/shared/additive_recovered",
     num(3)),
    # --- THE MIDDLE COLUMN, which buys depth-2 repeats alone. Its measured
    # --- budget FALLS while spend rises, which is the non-monotonicity the
    # --- review asks us to explain.
    ("PairOnlyNaiveBudget", "generation_factorial",
     "arms/gemma_c/grid/R=1,Rp=4/budget_naive/point", num(3)),
    ("PairOnlyCells", "generation_factorial",
     "arms/gemma_c/grid/R=1,Rp=4/attrition/identified", count()),
    # --- CLAIM 2, the headline. Leave-3-out is PRIMARY (the review asked for
    # --- the defective items dropped from the main analysis; the gate says it
    # --- changes nothing, so the paper pays the 8.2% and removes the question).
    ("GapPoint", "depth2_snr_gemma_c_rerun",
     "matched/UNFILTERED, leave-3-out/gap_human_minus_model/point", signed(3)),
    ("GapCI", "depth2_snr_gemma_c_rerun",
     "matched/UNFILTERED, leave-3-out/gap_human_minus_model/ci", signed_ci(3)),
    ("GapMDE", "depth2_snr_gemma_c_rerun",
     "matched/UNFILTERED, leave-3-out/gap_human_minus_model/mde", num(3)),
    # THE INSTRUMENT THE BUDGET ACTUALLY RESTS ON, added 2026-10-12. The paper
    # prints \NItems selected items and then reports every budget figure on the
    # subset that survives matching and identification, and the two counts were
    # never adjacent, so the fourth review read the wider one as the basis. This
    # is the stem count the headline interval is clustered on, from the same
    # block the headline budget is read from, so it cannot drift from it.
    ("BudgetStems", "depth2_snr_gemma_c_rerun",
     "matched/UNFILTERED, leave-3-out/model_budget/n_stems", count()),
    ("GapCells", "depth2_snr_gemma_c_rerun",
     "matched/UNFILTERED, leave-3-out/n_cells", count()),
    ("ModelBudget", "depth2_snr_gemma_c_rerun",
     "matched/UNFILTERED, leave-3-out/model_budget/point", num(3)),
    ("ModelBudgetCI", "depth2_snr_gemma_c_rerun",
     "matched/UNFILTERED, leave-3-out/model_budget/ci", ci(3)),
    ("HumanBudget", "depth2_snr_gemma_c_rerun",
     "matched/UNFILTERED, leave-3-out/human_budget/point", num(3)),
    ("HumanBudgetCI", "depth2_snr_gemma_c_rerun",
     "matched/UNFILTERED, leave-3-out/human_budget/ci", ci(3)),
    # the full-item column, reported beside it
    ("GapPointFull", "depth2_snr_pop24_cal",
     "matched/UNFILTERED/gap_human_minus_model/point", signed(3)),
    ("GapCIFull", "depth2_snr_pop24_cal",
     "matched/UNFILTERED/gap_human_minus_model/ci", signed_ci(3)),
    ("GapCellsFull", "depth2_snr_pop24_cal", "matched/UNFILTERED/n_cells", count()),
    ("LeaveThreeGateVerdict", "depth2_snr_pop24_cal",
     "leave3_gate_on_headline/verdict", words()),

    # --- COVERAGE of the intervals every other figure here is quoted with.
    #
    # Pre-registered before the check existed, and the reading is read off the
    # WORST of the three statistics rather than the most favourable, which was
    # also fixed in advance. The gap is both the headline and the worst.
    #
    # The permuted-stem diagnostic is the one to keep: destroying dependence
    # WITHIN stems while holding the cluster count at 22 does not restore
    # coverage, so the shortfall is a small-cluster-count phenomenon and not a
    # failure to model dependence. No better handling of within-stem correlation
    # would fix it. More stems would.
    ("CoverageGap", "interval_coverage",
     "coverage/gap_human_minus_model/coverage", pct(1)),
    ("CoverageGapCI", "interval_coverage",
     "coverage/gap_human_minus_model/coverage_ci", pct_ci(1)),
    ("CoverageModelBudget", "interval_coverage",
     "coverage/model_budget/coverage", pct(1)),
    ("CoverageHumanBudget", "interval_coverage",
     "coverage/human_budget/coverage", pct(1)),
    ("CoveragePermutedGap", "interval_coverage",
     "diagnostic_permuted_stems/gap_human_minus_model/coverage", pct(1)),
    ("CoverageVerdict", "interval_coverage", "verdict", verdict()),
    ("CoverageNominal", "interval_coverage", "nominal", pct(0)),
    ("CoverageReplicates", "interval_coverage", "n_replicates", count()),
    ("CoverageStems", "interval_coverage", "n_stems", count()),

    # --- How many stems an instrument like ours would need. A design
    # recommendation rather than a claim about our data, and the grid is coarse
    # on purpose: 1,000 replicates give a Monte Carlo SE near 1.5 points, enough
    # to locate a threshold and not enough to rank adjacent grid points. The
    # prose must say "around", never "sufficient".
    ("StemsForCoverage", "stem_sweep", "smallest_S_reaching/0.94", count()),
    ("StemsForNominal", "stem_sweep", "smallest_S_reaching/0.95", count()),
    ("SweepWidthAtOurs", "stem_sweep",
     "by_stem_count/22/gap_human_minus_model/median_ci_width", num(3)),
    ("SweepWidthAtNominal", "stem_sweep",
     "by_stem_count/110/gap_human_minus_model/median_ci_width", num(3)),

    # --- CLAIM 3, the human contest, reported in its CALIBRATED form.
    #
    # A raw win rate from this contest has no intrinsic chance level: the "best
    # single" is a post-hoc maximum, so singles win well over half of
    # near-parallel cells even under perfect composition. Rule 1 of CLAUDE.md
    # forbids quoting the raw share. Every figure below is therefore referenced
    # to a ceiling measured by replaying the identical contest on cells where
    # truth is additive BY CONSTRUCTION, with multinomial noise at each cell's
    # own effective n.
    #
    # THE CONSTRUCTION IS THE LIKE-FOR-LIKE ONE AND THAT MATTERS. An earlier
    # figure of "72.9% against 90.1%" compared our win rate to the source
    # study's PAIR-ONLY ceiling on raw n, against an ATP attainment derived from
    # their published ceiling. Both halves were the wrong construction. These
    # come from the Kish + nested construction at the source study's own gate,
    # which is the comparison its first author endorsed as like-for-like.
    ("HumanAttainment", "rennard_comparison", "attainment/100/attainment", pct(1)),
    ("HumanAttainmentCI", "rennard_comparison", "attainment/100/ci", pct_ci(1)),
    ("HumanAttainmentCells", "rennard_comparison", "attainment/100/n_cells", count()),
    ("HumanWinRate", "rennard_comparison", "attainment/100/real_share", pct(1)),
    ("AttainableCeiling", "rennard_comparison",
     "attainment/100/ceiling_kish_nested", pct(1)),
    # THE US FIGURE IS OURS SINCE 2026-10-24: recomputed on the public OpinionQA
    # release with this repository's contest and ceiling, on the source study's
    # cells and gates (docs/PILOT.md, "US ATTAINMENT RESULT"; registered outcome
    # 1). The personal-communication figure it replaces is kept beside it as
    # corroboration, read from the same artefact's `communicated` block. Primary
    # basis his14, the fourteen waves the source study's own contest used.
    ("ATPAttainment", "us_attainment", "attainment/his14/100/attainment", pct(1)),
    ("ATPAttainmentCI", "us_attainment", "attainment/his14/100/ci_wave_cluster",
     pct_ci(1)),
    ("ATPAttainmentStrict", "us_attainment", "attainment/his14/200/attainment",
     pct(1)),
    ("ATPAttainmentStrictCI", "us_attainment",
     "attainment/his14/200/ci_wave_cluster", pct_ci(1)),
    # SUPERSEDED IN THE PROSE 2026-10-24 (evening): the source author corrected
    # the communicated figures and published them (scripts/
    # run_us_attainment_published.py). Kept built, retired from print, because
    # they are what the registered comparison was judged against.
    ("ATPCommunicated", "us_attainment", "communicated/100/attainment", pct(1)),
    ("ATPCommunicatedStrict", "us_attainment", "communicated/200/attainment",
     pct(1)),
    # The PUBLISHED figures, read from the source study's verification note at
    # a pinned commit (results/pilot/us_attainment_published.json records the
    # URL and the SHA-256 of what was read).
    ("ATPPublished", "us_attainment_published",
     "comparison/per_gate/100/published_attainment", pct(1)),
    ("ATPPublishedStrict", "us_attainment_published",
     "comparison/per_gate/200/published_attainment", pct(1)),
    ("ATPWavesWord", "us_attainment", "attainment/his14/100/n_waves", word()),
    ("ATPCellsLoose", "us_attainment", "attainment/his14/100/n_cells", count()),
    ("ATPCellsStrict", "us_attainment", "attainment/his14/200/n_cells", count()),
    # Our own gate, quoted because three gates agreeing is what makes the
    # comparison robust to the gate rather than an artefact of one.
    ("HumanAttainmentOurGate", "rennard_comparison",
     "attainment/kish20/attainment", pct(1)),
    ("HumanAttainmentStrictGate", "rennard_comparison",
     "attainment/200/attainment", pct(1)),

    # --- CLAIM 2's estimability gates
    ("PairSNR", "depth2_snr_pop24_cal", "pair_snr_now/snr", num(3)),
    ("PairSNROneRun", "depth2_snr_pop24_cal", "pair_snr_at_one_run/snr", num(3)),
    ("PairSNRGate", "depth2_snr_pop24_cal", "pair_snr_gate", num(1)),
    ("Separation", "depth2_snr_pop24_cal", "separation", num(3)),
    ("SeparationGate", "depth2_snr_pop24_cal", "separation_gate", num(2)),
    ("EstimabilityVerdict", "depth2_snr_pop24_cal", "verdict", verdict()),

    # --- CLAIM 2 REPLICATED on the second arm. Gemma B is the same checkpoint
    # --- under the base prompt, estimable since the population purchase took
    # --- every arm's depth-0 baseline from 4 runs to 24. It is a replication,
    # --- not a withheld arm, and it is the answer to "one arm only".
    ("GapPointB", "depth2_snr_gemma_b_pop24_cal",
     "matched/UNFILTERED, leave-3-out/gap_human_minus_model/point", signed(3)),
    ("GapCIB", "depth2_snr_gemma_b_pop24_cal",
     "matched/UNFILTERED, leave-3-out/gap_human_minus_model/ci", signed_ci(3)),
    ("GapMDEB", "depth2_snr_gemma_b_pop24_cal",
     "matched/UNFILTERED, leave-3-out/gap_human_minus_model/mde", num(3)),
    ("GapCellsB", "depth2_snr_gemma_b_pop24_cal",
     "matched/UNFILTERED, leave-3-out/n_cells", count()),
    ("ModelBudgetB", "depth2_snr_gemma_b_pop24_cal",
     "matched/UNFILTERED, leave-3-out/model_budget/point", num(3)),
    ("ModelBudgetCIB", "depth2_snr_gemma_b_pop24_cal",
     "matched/UNFILTERED, leave-3-out/model_budget/ci", ci(3)),
    ("PairSNRB", "depth2_snr_gemma_b_pop24_cal", "pair_snr_now/snr", num(3)),
    ("SeparationB", "depth2_snr_gemma_b_pop24_cal", "separation", num(3)),
    ("EstimabilityVerdictB", "depth2_snr_gemma_b_pop24_cal", "verdict", verdict()),
    # --- THE FOURTH REPORTED ARM, the 27B checkpoint under the chat prompt, on
    # --- the same leave-3-out basis as the two Gemma 9B arms.
    ("GapPointGemmaLargeC", "depth2_snr_gemma27_c_r4",
     "matched/UNFILTERED, leave-3-out/gap_human_minus_model/point", signed(3)),
    ("GapCIGemmaLargeC", "depth2_snr_gemma27_c_r4",
     "matched/UNFILTERED, leave-3-out/gap_human_minus_model/ci", signed_ci(3)),
    ("GapMDEGemmaLargeC", "depth2_snr_gemma27_c_r4",
     "matched/UNFILTERED, leave-3-out/gap_human_minus_model/mde", num(3)),
    ("GapCellsGemmaLargeC", "depth2_snr_gemma27_c_r4",
     "matched/UNFILTERED, leave-3-out/n_cells", count()),
    ("ModelBudgetGemmaLargeC", "depth2_snr_gemma27_c_r4",
     "matched/UNFILTERED, leave-3-out/model_budget/point", num(3)),
    ("ModelBudgetCIGemmaLargeC", "depth2_snr_gemma27_c_r4",
     "matched/UNFILTERED, leave-3-out/model_budget/ci", ci(3)),
    ("HumanBudgetGemmaLargeC", "depth2_snr_gemma27_c_r4",
     "matched/UNFILTERED, leave-3-out/human_budget/point", num(3)),
    ("HumanBudgetCIGemmaLargeC", "depth2_snr_gemma27_c_r4",
     "matched/UNFILTERED, leave-3-out/human_budget/ci", ci(3)),
    # The unfiltered basis the stop rule read (docs/PILOT.md bolds it): beside
    # the leave-3-out headline so the two readings are both on the page.
    ("ModelBudgetUnfilteredGemmaLargeC", "depth2_snr_gemma27_c_r4",
     "matched/UNFILTERED/model_budget/point", num(3)),
    ("ModelBudgetUnfilteredCIGemmaLargeC", "depth2_snr_gemma27_c_r4",
     "matched/UNFILTERED/model_budget/ci", ci(3)),
    ("PairSNRGemmaLargeC", "depth2_snr_gemma27_c_r4", "pair_snr_now/snr", num(3)),
    ("SeparationGemmaLargeC", "depth2_snr_gemma27_c_r4", "separation", num(3)),
    ("EstimabilityVerdictGemmaLargeC", "depth2_snr_gemma27_c_r4", "verdict",
     verdict()),

    # --- CLAIM 3, human near-additivity, and item 8's depth growth
    ("HumanAlpha", "leave3_claims", "leave3/median_alpha/point", num(3)),
    ("HumanAlphaCI", "leave3_claims", "leave3/median_alpha/ci", ci(3)),
    ("HumanBeta", "leave3_claims", "leave3/median_beta/point", num(3)),
    ("HumanBetaCI", "leave3_claims", "leave3/median_beta/ci", ci(3)),
    ("HumanBudgetAll", "leave3_claims", "leave3/median_budget/point", num(3)),
    ("HumanBudgetAllCI", "leave3_claims", "leave3/median_budget/ci", ci(3)),

    # --- DESIGN PARAMETERS taken from the results rather than restated
    # ================= THE THREE CHECKS THE EXTERNAL REVIEW DEMANDED =======
    # docs/reviews/2026-09-30-triage.md step 2. Pre-registrations and results in
    # docs/PILOT.md (2026-09-30).

    # --- Concern 2: does a planted additive truth come back as 2? The gate
    # plants beta = -0.5 and reads a SIGN disagreement, which is not the
    # estimand the headline uses. These are the recovery figures, and the
    # de-attenuated budgets they license. depth0 is the headline basis.
    ("PlantedAdditiveModel", "planted_additive",
     "results/depth0/additive/model/point", num(3)),
    ("PlantedAdditiveModelCI", "planted_additive",
     "results/depth0/additive/model/ci", ci(3)),
    # THE HUMAN LIMB IS THE REFITTED PLANT, 2026-10-23, the pre-registered
    # outcome 2 of the nested refit. The committed plant drew an intersection
    # and the single-feature cells it decomposes onto as INDEPENDENT samples;
    # the survey's singles CONTAIN the intersection. Every human figure on the
    # de-attenuated scale moves together, because a gap from one plant beside a
    # verdict from another is the mixed-basis defect common_item_basis.json's
    # own _move_rule forbids. What was superseded prints beside what replaced
    # it, through the *Indep macros here and in Appendix app:density.
    ("PlantedAdditiveHuman", "planted_additive_nested",
     "legs/nested/additive/point", num(3)),
    ("PlantedAdditiveHumanCI", "planted_additive_nested",
     "legs/nested/additive/ci", ci(3)),
    ("PlantedAdditiveHumanIndep", "planted_additive",
     "results/depth0/additive/human/point", num(3)),
    ("PlantedCollapseModel", "planted_additive",
     "results/depth0/collapse/model/point", num(3)),
    ("PlantedCollapseHuman", "planted_additive_nested",
     "legs/nested/collapse/point", num(3)),
    ("DifferentialAttenuationIndep", "planted_additive",
     "results/depth0/verdict/differential_attenuation", num(3)),
    ("RecoveryVerdict", "planted_additive", "results/depth0/verdict/name",
     verdict()),
    ("HumanPlantClipRate", "planted_additive_nested",
     "legs/nested/additive/clip_rate", pct(1)),
    # --- THE HUMAN PLANT REFIT WITH NESTED DRAWS, 2026-10-23. Pre-registered in
    # --- docs/PILOT.md on the reviewer's answer to Q2, and reported rather than
    # --- made the headline basis: every other artefact carrying a de-attenuated
    # --- figure inherits the independent plant, and the state block enumerates
    # --- what moving the headline takes. These macros exist so the correction is
    # --- in the paper at its measured size and not only in the log.
    # NestedAdditiveAnchor, NestedCollapseAnchor, HumanCeilingNested, its CI,
    # GapTrueNested and its CI were retired on 2026-10-23, when the refitted
    # plant BECAME the headline and each of them turned into one raw value under
    # two names -- which check_figure_collisions.py reports as a duplicate macro
    # rather than as a collision. What the switch still needs is the other end
    # of each move, which is these two.
    ("NestedShareMedian", "planted_additive_nested", "weights/median", num(3)),
    ("HumanCeilingIndependent", "planted_additive_paired",
     "human_budget/deattenuated/point", num(3)),
    ("GapTrueIndependent", "planted_additive_paired",
     "gap/deattenuated/point", signed(3)),
    # --- WHY THE HUMAN PLANT COMES BACK SHORT, added 2026-10-12 for the fourth
    # --- review's critical item 4. \PlantedAdditiveHuman recovers well under the
    # --- two it was planted at, and Related Work explained that on BOTH sides by
    # --- finite generations, which cannot apply to a survey. The ablation crosses
    # --- simplex projection against regressor noise at four corners per side.
    # ---
    # --- THREE THINGS THE PROSE MUST RESPECT, each of which an editor got wrong
    # --- on a first pass:
    # --- 1. The two components are NOT a partition. They are marginals of
    # ---    non-orthogonal factors and they sum past the total, which is why
    # ---    \AblationHumanInteraction is built and must be printed beside them.
    # ---    "Projection explains a tenth and regressor noise the rest" is wrong.
    # --- 2. Projection's interval EXCLUDES zero. The verdict that it does not
    # ---    explain the shortfall is a statement about a pre-set share gate,
    # ---    \AblationProjectionGate, and never about significance.
    # --- 3. Every mechanism figure is a MEDIAN over tracers, and effective n runs
    # ---    over two orders of magnitude, so no single n characterises the limb.
    # ---    Say "median" in the sentence or the claim is one the artefact did not
    # ---    make.
    ("AblationHumanShortfall", "attenuation_ablation",
     "decomposition/human/total_shortfall", num(3)),
    ("AblationHumanProjection", "attenuation_ablation",
     "decomposition/human/projection", num(3)),
    ("AblationHumanRegressor", "attenuation_ablation",
     "decomposition/human/regressor_noise", num(3)),
    ("AblationHumanInteraction", "attenuation_ablation",
     "decomposition/human/interaction", signed(3)),
    ("AblationHumanResidual", "attenuation_ablation",
     "decomposition/human/residual_unexplained", signed(3)),
    ("AblationProjectionGate", "attenuation_ablation",
     "verdict/partly_gate", pct(0)),
    # --- THE MECHANISM, closed form and with no replay in it, which is what
    # --- makes it corroboration rather than a restatement. The reviewer inferred
    # --- from the sample size alone that regressor noise must be negligible; the
    # --- step they missed is that the human steering vectors are tiny, so the
    # --- residual error stays an appreciable share of them.
    ("HumanSteeringNorm", "attenuation_ablation",
     "regressor_noise_mechanism/human/median_steering_norm", num(3)),
    ("HumanRegressorSNR", "attenuation_ablation",
     "regressor_noise_mechanism/human/regressor_snr", num(2)),
    ("HumanEffectiveNMedian", "attenuation_ablation",
     "regressor_noise_mechanism/human/effective_n/median", count()),
    ("HumanImpliedBudget", "attenuation_ablation",
     "regressor_noise_mechanism/human/implied_budget_first_order", num(3)),
    # --- THE DIFFERENTIAL, which is what the paired comparison rests on. It does
    # --- NOT "survive" the ablation: it never excluded zero, and with both
    # --- nuisances removed it changes sign and narrows about sevenfold. The
    # --- claim the paper can make is that no differential is detectable once
    # --- both are removed, which is stronger than persistence.
    ("AblationDifferentialClean", "attenuation_ablation",
     "decomposition/differential/at_unclipped_exact", signed(3)),
    # The de-attenuated budgets. These are the paper's HEADLINE figures: the
    # measured values are attenuated by about 0.22 on both sides, and inverting
    # the two-point calibration is what the pre-registered ATTENUATED reading
    # requires. They land on 1.00 and 1.99, which is the first time this paper
    # can say "one dimension against two" as a measurement.
    # From planted_additive_paired.json, NOT from the calibration block of
    # planted_additive.json. That block differences two de-attenuated medians;
    # this paper computes the gap per cell and then aggregates, everywhere, and
    # a calibration is no excuse to break the rule the headline follows.
    # ON THE REFITTED PLANT since 2026-10-23. The model limb in that artefact IS
    # the committed model limb: its run asserts the three measured figures and
    # the model's de-attenuated value equal the committed ones to the last
    # decimal, because generations are not nested and the model plant was not
    # refit. So these six come from ONE artefact rather than a human limb from
    # one plant and a model limb from another.
    ("ModelBudgetTrue", "planted_additive_paired_nested",
     "model_budget/deattenuated/point", num(3)),
    ("ModelBudgetTrueCI", "planted_additive_paired_nested",
     "model_budget/deattenuated/ci", ci(3)),
    ("HumanBudgetTrue", "planted_additive_paired_nested",
     "human_budget/deattenuated/point", num(3)),
    ("HumanBudgetTrueCI", "planted_additive_paired_nested",
     "human_budget/deattenuated/ci", ci(3)),
    ("GapTrue", "planted_additive_paired_nested", "gap/deattenuated/point",
     signed(3)),
    ("GapTrueCI", "planted_additive_paired_nested", "gap/deattenuated/ci",
     signed_ci(3)),
    # The cells the de-attenuated gap is actually computed on, named because the
    # summary sentence used to attribute this PRIMARY-ARM figure to every reported
    # arm. The artefact reads depth2_budget_cells_pop24_cal.csv, which is one arm.
    ("DeattenuatedCells", "planted_additive_paired_nested", "_n_cells",
     count()),
    # THE MDE THAT \GapTrueInMDEs IS A MULTIPLE OF, added 2026-10-12. It was
    # printed nowhere, so the fourth review back-computed it from the ratio, got
    # 0.27, found 0.209 in the gate sweep and read the two as a contradiction.
    # They are two scales: this is the DE-ATTENUATED gap's MDE, \GapMDE is the
    # measured one, and \GateSweepMDE is the gate sweep's. Printing this one
    # makes the ratio checkable, which is what stops the next reader guessing.
    ("GapTrueMDE", "planted_additive_paired_nested", "gap/deattenuated/mde",
     num(3)),
    ("GapTrueInMDEs", "planted_additive_paired_nested",
     "gap_in_mdes_deattenuated", num(1)),

    # --- Concern 1: is the budget an artefact of the no-profile baseline?
    ("OffsetRatio", "mixture_baseline", "offset/ratio", pct(0)),
    ("AdditiveComposerAtOffset", "mixture_baseline",
     "offset/additive_composer_budget_at_ratio", num(2)),
    ("MixtureModelBudget", "mixture_baseline", "model_budget/mixture/point",
     num(3)),
    ("MixtureModelBudgetCI", "mixture_baseline", "model_budget/mixture/ci",
     ci(3)),
    ("MixtureGap", "mixture_baseline_gemma_c_rerun", "gap/mixture/point", signed(3)),
    ("MixtureGapCI", "mixture_baseline", "gap/mixture/ci", signed_ci(3)),
    ("MixtureDepthZeroGap", "mixture_baseline", "gap/depth0/point", signed(3)),
    ("MixtureCells", "mixture_baseline", "_n_cells", count()),

    ("MixtureRetention", "mixture_baseline", "attrition_audit/retention",
     pct(1)),
    ("MixtureWorstDim", "mixture_baseline", "attrition_audit/worst_dimension",
     words()),
    ("MixtureWorstSpread", "mixture_baseline", "attrition_audit/worst_spread",
     pct(1)),
    ("MixturePairSNR", "mixture_baseline", "pair_snr/mixture/snr", num(3)),
    ("MixtureVerdict", "mixture_baseline", "verdict/name", verdict()),
    ("MixturePlantedModel", "planted_additive",
     "results/mixture/additive/model/point", num(3)),
    ("MixtureDifferential", "planted_additive",
     "results/mixture/verdict/differential_attenuation", num(3)),

    # --- Concern 5: is the per-cell order effect bigger than same-order noise?
    # OrderPerCellIQR, OrderPerCellMedianAbs and OrderPerCellExceeds were the
    # withdrawn per-cell order figures (1.72 and friends). They are DELETED, not
    # left unused: a macro that still renders is a macro someone puts back, and
    # what they measured was resampling noise. The replacement pair is below.
    ("SameOrderIQR", "order_noise_baseline", "same_order/iqr", num(2)),
    ("CrossOrderIQR", "order_noise_baseline", "cross_order/iqr", num(2)),
    ("OrderNoiseRatio", "order_noise_baseline", "ratio_same_over_cross",
     num(3)),
    ("OrderNoiseVerdict", "order_noise_baseline", "verdict/name", verdict()),

    ("NItems", "steering_magnitude", "human_meta/n_items", count()),
    ("KishGate", "steering_magnitude", "human_meta/gate_kish_n", count()),
    ("HumanDepthOne", "steering_magnitude",
     "R1_human_growth/n_cells_depth1", count()),
    ("HumanDepthTwo", "steering_magnitude",
     "R1_human_growth/n_cells_depth2", count()),
    ("MDEMultiplier", "convergence_target_v2", "mde_multiplier", num(2)),

    # --- Limitations: the gradient's cause. Both accounts fit the attainment
    # ordering; only one is significant on its own, and it is not the one an
    # earlier version of this work claimed.
    ("RsqBoth", "dependence_confound", "models/both/r2", num(3)),
    ("RsqDependence", "dependence_confound",
     "models/dependence only/r2", num(3)),
    ("RsqAscriptiveness", "dependence_confound",
     "models/ascriptiveness only/r2", num(3)),
    ("CollinearityVIF", "dependence_confound", "models/_collinearity/vif",
     num(2)),

    # --- The DEPTH-GROWTH RATIO, which is the quantity that lands on the
    # --- original's published value. NOT the budget.
    #
    # The original reports 0.0147/0.0082 = 1.7927 for the growth in mean
    # squared steering magnitude from depth 1 to depth 2 on US respondents.
    # Our human budget happens to be near 1.71 as well, and an early draft of
    # this section claimed the BUDGET landed on their figure. It does not; they
    # are different statistics that coincide in magnitude. Kept as a named pair
    # of macros so the two can never be swapped in the prose again.
    ("HumanGrowth", "steering_magnitude",
     "leave3_out/R1_human_growth/ratio_depth2_over_depth1/value", num(3)),
    ("HumanGrowthCI", "steering_magnitude",
     "leave3_out/R1_human_growth/ratio_depth2_over_depth1/ci95", ci(3)),
    ("OriginalGrowth", "steering_magnitude",
     "leave3_out/R1_human_growth/original_growth_target/value", num(3)),

    # --- SECTION D, which fixes how item 9 may be phrased
    ("AccuracySlope", "convergence_target_v2",
     "leave_3_out/slope_log_tv_on_log_R", signed(3)),
    ("AccuracySlopeCI", "convergence_target_v2",
     "leave_3_out/slope_ci", signed_ci(3)),
    ("PrecisionSlope", "convergence_target_v2",
     "reproducibility_leave_3_out/slope", signed(3)),
    ("PrecisionSlopeCI", "convergence_target_v2",
     "reproducibility_leave_3_out/slope_ci", signed_ci(3)),
    ("FloorB", "convergence_target_v2", "leave_3_out/B", num(3)),
    ("FloorBCI", "convergence_target_v2", "leave_3_out/B_ci", ci(3)),
    # WHICH CELLS THE FLOOR IS ON, which the external review of 2026-09-30 asked
    # for and was right to. A total-variation floor of 0.014 does look implausible
    # for cells gated at an effective n of \KishGate -- and these are not those
    # cells. Section 4.5 runs on depth-1 SINGLE-FEATURE cells, whose groups are
    # large in a survey of this size: mean Kish effective n 3,432. At that n the
    # analytic floor is sqrt(K / 2 pi n), about 0.014 for K = 4, so the figure is
    # what the arithmetic requires rather than a surprise. The depth-2 gate of
    # \KishGate belongs to the budget comparison, a different analysis on
    # different cells.
    ("HumanFloorNEff", "convergence_target_v2",
     "human_floor/mean_human_n_eff", count()),
    ("HumanFloorMedian", "convergence_target_v2", "human_floor/median", num(3)),

    ("HumanSamplingFloor", "convergence_target_v2",
     "human_floor/mean_analytic_human_floor", num(3)),
    ("FloorAboveHuman", "convergence_target_v2",
     "leave_3_out/B_minus_floor", signed(3)),
    ("FloorAboveHumanCI", "convergence_target_v2",
     "leave_3_out/B_minus_floor_ci", signed_ci(3)),
    ("FloorAboveHumanMDE", "convergence_target_v2",
     "leave_3_out/B_minus_floor_mde", num(3)),
    ("RemovableFraction", "convergence_target_v2",
     "leave_3_out/removable_fraction", pct(1)),
    ("RemovableFractionCI", "convergence_target_v2",
     "leave_3_out/removable_fraction_ci", pct_ci(1)),
    ("TargetVerdict", "convergence_target_v2", "leave_3_out/target_verdict",
     words()),
    ("TVToHumanROne", "convergence_target_v2",
     "leave_3_out/by_R/1/mean_tv_to_human", num(3)),
    ("TVToHumanRTwelve", "convergence_target_v2",
     "leave_3_out/by_R/12/mean_tv_to_human", num(3)),
    ("TVRunToRunROne", "convergence_target_v2",
     "reproducibility_leave_3_out/mean_tv_by_R/1", num(3)),
    ("TVRunToRunRTwelve", "convergence_target_v2",
     "reproducibility_leave_3_out/mean_tv_by_R/12", num(3)),

    # --- ITEM 9, run-to-run instability. The methods result that made claim 2
    # --- measurable, and the one section D restricts to reproducibility.
    ("RatioTV", "instability_basebought",
     "results/Gemma C instruct+chat/full/n1000/ratio_tv", num(1)),
    ("RatioTVCI", "instability_basebought",
     "results/Gemma C instruct+chat/full/n1000/ratio_tv_ci", ci(1)),
    ("RatioVar", "instability_basebought",
     "results/Gemma C instruct+chat/full/n1000/ratio_var", num(1)),
    ("RunsDerivedNaively", "convergence_basis", "R_derived_by_item9", count()),
    ("RunsImplied", "convergence_basis", "R_implied_by_measured_slope", num(1)),
    ("ConvergenceSlope", "convergence_basis", "full/slope", signed(3)),
    ("ConvergenceSlopeCI", "convergence_basis", "full/slope_ci", signed_ci(3)),

    # --- RULE 9, the feature-order control. Primary variant is leave-3-out,
    # --- matching every other gated quantity in the paper.
    ("OrderEffect", "feature_order_gemma_c_rerun",
     "order_effect/leave-3-out/paired_difference/point", signed(3)),
    ("OrderEffectCI", "feature_order_gemma_c_rerun",
     "order_effect/leave-3-out/paired_difference/ci", signed_ci(3)),
    ("OrderEffectBound", "feature_order_gemma_c_rerun",
     "order_effect/leave-3-out/canonical_budget/mde", num(3)),
    ("OrderAveragedBudget", "feature_order",
     "order_effect/leave-3-out/order_averaged_budget/point", num(3)),
    ("OrderAveragedBudgetCI", "feature_order",
     "order_effect/leave-3-out/order_averaged_budget/ci", ci(3)),
    ("OrderCells", "feature_order", "order_effect/leave-3-out/n_cells", count()),
    ("OrderVerdict", "feature_order", "order_effect/leave-3-out/verdict", verdict()),
    ("ReversedPairSNR", "feature_order", "reversed_pair_snr/snr", num(3)),
    ("ReversedSeparation", "feature_order", "reversed_separation", num(3)),
    # The per-cell spread, which is the part a reader must not miss: the median
    # is invariant because wide symmetric differences cancel, not because the
    # differences are small.

    # --- DESIGN CLASS. Single-run tracers cannot detect it either, which is
    # --- what keeps the estimability result from reading as our own failure.
    ("DesignClassThreshold", DESIGN_CLASS_STEM,
     "snr_threshold_for_separation", num(1)),

    # ====================================================================
    # THE 2026-10-06 REVISION. Four analyses prompted by the external review:
    # the blend plant (concern 1), the asymmetry inversion, the cell accounting
    # (concern 5) and the gate intervals (concern 3). Every figure below is new
    # to the paper; none of it restates something already here.
    # ====================================================================

    # --- CONCERN 1. A budget of one is produced equally by collapse (1, 0) and
    # --- by an equal blend (0.5, 0.5). The blend had never been planted. These
    # --- are the shared-baseline variant, which is the faithful replay.
    ("BlendPlantAbsdiff", "planted_blend_gemma_c_rerun",
     "plants/shared/blend/model/absdiff/point", num(3)),
    ("BlendPlantAbsdiffCI", "planted_blend",
     "plants/shared/blend/model/absdiff/ci", ci(3)),
    ("CollapsePlantAbsdiff", "planted_blend",
     "plants/shared/collapse/model/absdiff/point", num(3)),
    ("CollapsePlantAbsdiffCI", "planted_blend",
     "plants/shared/collapse/model/absdiff/ci", ci(3)),
    # A SYMMETRIC truth at budget two returns more apparent asymmetry than a
    # symmetric truth at budget one, which is why every comparison in the paper
    # is to a plant at the same budget. Without this figure that sentence has
    # nothing behind it.
    ("AdditivePlantAbsdiff", "planted_blend",
     "plants/shared/additive/model/absdiff/point", num(3)),
    # \ObservedAbsdiff is DERIVED now, further down, because it asserts that a
    # second field of this artefact still holds the same value.
    ("ObservedAbsdiffCI", "planted_blend", "observed/model/absdiff/ci", ci(3)),
    ("BlendSeparation", "planted_blend",
     "verdict/shared/model/gate_a/gap", signed(3)),
    ("BlendSeparationGate", "planted_blend", "_gates/separation", num(2)),
    # THE FALSIFICATION NUMBER, and the one that governs how the mechanism may be
    # worded anywhere in the paper: the share of cells of a TRUE equal blend whose
    # recovered asymmetry reaches what we observe. The median separates; a cell
    # does not.
    ("PBlend", "planted_blend",
     "verdict/shared/model/p_blend_reaches_observed", pct(0)),
    ("PBlendGemmaB", "planted_blend_gemma_b",
     "verdict/shared/model/p_blend_reaches_observed", pct(0)),
    ("PBlendGemmaLargeC", "planted_blend_gemma27_c",
     "verdict/shared/model/p_blend_reaches_observed", pct(0)),
    ("PBlendMistralB", "planted_blend_mistral_b",
     "verdict/shared/model/p_blend_reaches_observed", pct(0)),
    # Two statistics the gate does not use, which agree with it.
    ("NegCoefObserved", "planted_blend",
     "verdict/shared/model/negative_coefficient_share/observed", pct(1)),
    ("NegCoefCollapsePlant", "planted_blend",
     "verdict/shared/model/negative_coefficient_share/collapse_plant", pct(1)),
    ("NegCoefBlendPlant", "planted_blend",
     "verdict/shared/model/negative_coefficient_share/blend_plant", pct(1)),

    # --- THE DE-ATTENUATED SPLIT. From the EXTENDED grid, not the five-point one:
    # --- the five-point grid's answer lies outside its own planted range, and the
    # --- extension measured that extrapolation's error at +0.08 to +0.31 in the
    # --- direction that flattered the collapse reading. The extended grid
    # --- interpolates. See PILOT.md, "EXTENDED GRID RESULT".
    ("AsymmetryTrue", "asymmetry_grid_extended",
     "verdict/shared/model/asymmetry", num(3)),
    ("AsymmetryTrueCI", "asymmetry_grid_extended",
     "verdict/shared/model/ci", ci(3)),
    ("AlphaTrue", "asymmetry_grid_extended", "verdict/shared/model/alpha", num(3)),
    ("BetaTrue", "asymmetry_grid_extended", "verdict/shared/model/beta", signed(3)),
    ("MechanismVerdict", "asymmetry_grid_extended",
     "verdict/shared/model/name", verdict()),
    ("AlphaTrueGemmaB", "asymmetry_grid_gemma_b_extended",
     "verdict/shared/model/alpha", num(3)),
    ("BetaTrueGemmaB", "asymmetry_grid_gemma_b_extended",
     "verdict/shared/model/beta", signed(3)),
    ("AsymmetryTrueGemmaB", "asymmetry_grid_gemma_b_extended",
     "verdict/shared/model/asymmetry", num(3)),
    ("AsymmetryTrueCIGemmaB", "asymmetry_grid_gemma_b_extended",
     "verdict/shared/model/ci", ci(3)),
    ("MechanismVerdictGemmaB", "asymmetry_grid_gemma_b_extended",
     "verdict/shared/model/name", verdict()),
    ("AlphaTrueGemmaLargeC", "asymmetry_grid_gemma27_c_extended",
     "verdict/shared/model/alpha", num(3)),
    ("BetaTrueGemmaLargeC", "asymmetry_grid_gemma27_c_extended",
     "verdict/shared/model/beta", signed(3)),
    ("AsymmetryTrueGemmaLargeC", "asymmetry_grid_gemma27_c_extended",
     "verdict/shared/model/asymmetry", num(3)),
    ("AsymmetryTrueCIGemmaLargeC", "asymmetry_grid_gemma27_c_extended",
     "verdict/shared/model/ci", ci(3)),
    ("MechanismVerdictGemmaLargeC", "asymmetry_grid_gemma27_c_extended",
     "verdict/shared/model/name", verdict()),
    ("AlphaTrueMistralB", "asymmetry_grid_mistral_b_extended",
     "verdict/shared/model/alpha", num(3)),
    ("BetaTrueMistralB", "asymmetry_grid_mistral_b_extended",
     "verdict/shared/model/beta", signed(3)),
    ("AsymmetryTrueMistralB", "asymmetry_grid_mistral_b_extended",
     "verdict/shared/model/asymmetry", num(3)),
    ("AsymmetryTrueCIMistralB", "asymmetry_grid_mistral_b_extended",
     "verdict/shared/model/ci", ci(3)),
    ("MechanismVerdictMistralB", "asymmetry_grid_mistral_b_extended",
     "verdict/shared/model/name", verdict()),
    ("CollapseFraction", "asymmetry_grid_extended", "_collapse_fraction", num(2)),
    # The HUMAN split, from the five-point grid at budget two -- the budget nearest
    # the population's own, and the one its answer interpolates inside. The
    # attenuated human coefficients elsewhere in the paper are a different scale
    # and the two must not be set side by side.
    #
    # ON THE REFITTED PLANT SINCE 2026-10-23 NIGHT. The committed grid's human
    # limb drew an intersection and its single-feature cells independently, the
    # construction the headline plant replaced that morning, so these five read
    # the nested leg of asymmetry_grid_nested.json. The MODEL limb of that grid
    # is not refit and cannot be -- generations are not nested -- so every
    # model-side macro above still reads the committed artefact, and the two
    # artefacts are not two versions of one thing.
    ("HumanAlphaTrue", "asymmetry_grid_nested",
     "legs/nested/shared/verdict/alpha", num(3)),
    ("HumanBetaTrue", "asymmetry_grid_nested",
     "legs/nested/shared/verdict/beta", num(3)),
    ("HumanAsymmetryTrue", "asymmetry_grid_nested",
     "legs/nested/shared/verdict/asymmetry", num(3)),
    ("HumanAsymmetryTrueCI", "asymmetry_grid_nested",
     "legs/nested/shared/verdict/ci", ci(3)),
    ("HumanMechanismVerdict", "asymmetry_grid_nested",
     "legs/nested/shared/verdict/name", verdict()),
    # What the superseded plant returned, for the appendix paragraph that
    # reports the refit as the measured cost of a defect rather than as an
    # estimate beside the others.
    #
    # FROM THE COMMITTED ARTEFACT, not from the refit's own independent leg, and
    # the distinction matters by 0.009 here. The convention these follow is
    # \HumanCeilingIndependent and \GapTrueIndependent: an Indep macro is what
    # the paper PRINTED on the superseded plant, so it reads the file that
    # printed it. The refit's independent leg is the right basis for the SIZE of
    # the move, because it shares a draw stream with the nested leg, and it is
    # reported in that artefact's own answer block rather than printed here.
    ("HumanAsymmetryTrueIndep", "asymmetry_grid",
     "verdict/shared/human/asymmetry", num(3)),
    # THE SPURIOUS ASYMMETRY A TRUE BLEND RETURNS, under each plant: the first
    # grid point, where the planted asymmetry is zero and everything recovered
    # is noise. This pair is the whole mechanism of the move, and it is the
    # number the appendix needs rather than the inverted figures alone.
    #
    # PAIRED, and NOT on the Indep convention above, because this pair was never
    # printed. The Indep convention exists to quote what the paper used to say;
    # a mechanism contrast has no such obligation and does have the opposite
    # one, to hold the draw stream fixed so that the difference is the
    # construction. The committed artefact's value for this point is 0.806
    # against this leg's 0.820, and that 0.014 is stream and not plant.
    ("BlendPlantSpuriousAsymmetryIndep", "asymmetry_grid_nested",
     "legs/independent/shared/points/0/recovered_absdiff_median", num(3)),
    ("BlendPlantSpuriousAsymmetry", "asymmetry_grid_nested",
     "legs/nested/shared/points/0/recovered_absdiff_median", num(3)),

    # --- CONCERN 5. The collinearity gate, which the paper used and never defined.
    ("CollinearityGateValue", "cell_attrition_gemma_c_rerun", "_collinearity_gate",
     num(2)),
    ("AbsCosineMedian", "cell_attrition", "abs_cosine_singles/median", num(3)),
    ("AbsCosinePNinety", "cell_attrition", "abs_cosine_singles/p90", num(3)),
    ("CollinearityDropped", "cell_attrition",
     "abs_cosine_singles/share_above_gate", pct(1)),

    # --- CONCERN 3. Intervals on both gate statistics, on all four arms. The two
    # --- Mistral arms are the point: one is reported and one is not, and the
    # --- intervals overlap over nearly their whole range.
    ("PairSNRCI", "gate_intervals", "pair_snr/ci", ci(3)),
    ("SeparationCI", "gate_intervals", "separation/ci", signed_ci(3)),
    ("PairSNRCIGemmaB", "gate_intervals_gemma_b", "pair_snr/ci", ci(3)),
    ("SeparationCIGemmaB", "gate_intervals_gemma_b", "separation/ci", signed_ci(3)),
    ("PairSNRCIMistralC", "gate_intervals_mistral_c", "pair_snr/ci", ci(3)),
    ("SeparationCIMistralC", "gate_intervals_mistral_c", "separation/ci",
     signed_ci(3)),
    # "GemmaLargeC" and not "Gemma27C": a macro name takes letters only.
    ("PairSNRCIGemmaLargeC", "gate_intervals_gemma27_c", "pair_snr/ci", ci(3)),
    ("SeparationCIGemmaLargeC", "gate_intervals_gemma27_c", "separation/ci",
     signed_ci(3)),
    # THE DEPENDENCE BOUND ON THE HUMAN BUDGET, round 6 (2026-10-24; docs/PILOT.md,
    # "PRE-REGISTERED: the dependence bound on the human budget", written before
    # scripts/run_dependence_bound.py existed). Two populations planted on the
    # survey's own joint distribution and read through the pipeline's marginal
    # steering vectors: additive in the conditional sense, and one-feature. The
    # measured human budget is read against both; the verdict decided the
    # title's first clause.
    ("DependenceVerdict", "dependence_bound", "verdict", verdict()),
    ("BudgetAdditiveJoint", "dependence_bound", "plants/additive/point", num(3)),
    ("BudgetAdditiveJointCI", "dependence_bound", "plants/additive/ci", ci(3)),
    ("BudgetAdditiveJointMDE", "dependence_bound", "plants/additive/mde", num(3)),
    ("BudgetCollapseJoint", "dependence_bound", "plants/collapse/point", num(3)),
    ("BudgetCollapseJointCI", "dependence_bound", "plants/collapse/ci", ci(3)),
    ("BudgetCollapseJointMDE", "dependence_bound", "plants/collapse/mde", num(3)),
    ("PlantSeparationHumanCI", "dependence_bound", "separation/ci", signed_ci(3)),
    ("HumanDistanceToAdditive", "dependence_bound",
     "attribution/distance_to_additive", num(3)),
    ("HumanBudgetHalfWidth", "dependence_bound", "attribution/H_half_width", num(3)),
    ("HumanBudgetWeakDependence", "dependence_bound", "fallback/own_cells/point",
     num(3)),
    ("HumanBudgetWeakDependenceCI", "dependence_bound", "fallback/own_cells/ci",
     ci(3)),
    ("HumanBudgetWeakDependenceExt", "dependence_bound",
     "fallback/extended_cells/point", num(3)),
    ("HumanBudgetWeakDependenceExtCI", "dependence_bound",
     "fallback/extended_cells/ci", ci(3)),
    ("NoiseFreeAdditiveJoint", "dependence_bound", "plants/noise_free/additive",
     num(3)),
    ("NoiseFreeCollapseJoint", "dependence_bound", "plants/noise_free/collapse",
     num(3)),
    ("CollapseKeepsZoneShare", "dependence_bound",
     "effects/collapse_kept_weight_share/zone", pct(1)),
    ("PairSNRCIMistralB", "gate_intervals_mistral_b", "pair_snr/ci", ci(3)),
    ("SeparationCIMistralB", "gate_intervals_mistral_b", "separation/ci",
     signed_ci(3)),
    ("GateLabelMistralB", "gate_intervals_mistral_b", "arm_label", verdict()),

    # --- WORK ORDER 2.3. The same two statistics, with intervals, at every
    # --- column of the generation grid rather than only at each arm's committed
    # --- basis. The grid's cheapest clearing cell clears on POINTS by 0.063 and
    # --- 0.003; these are what the paper needs in order to say whether either
    # --- margin is a margin. As with gate_intervals, this discloses precision
    # --- and re-decides nothing: the purchases were sized against the point
    # --- estimate, under a registration that said so.
    ("FourGenPairSNRCI", "gate_uncertainty",
     "columns/R=4,Rp=4/pair_snr/ci", ci(3)),
    ("FourGenSeparationCI", "gate_uncertainty",
     "columns/R=4,Rp=4/separation/ci", signed_ci(3)),
    ("FourGenPairSNRMDE", "gate_uncertainty",
     "columns/R=4,Rp=4/pair_snr/mde", num(2)),
    ("FourGenSeparationMDE", "gate_uncertainty",
     "columns/R=4,Rp=4/separation/mde", num(3)),
    ("OneGenPairSNRCI", "gate_uncertainty",
     "columns/R=1,Rp=1/pair_snr/ci", ci(3)),
    ("OneGenSeparationCI", "gate_uncertainty",
     "columns/R=1,Rp=1/separation/ci", signed_ci(3)),

    # --- WORK ORDER 8.2. The one confirmatory element, and it failed. The pair
    # --- leg is the interesting pair of numbers: the held-out stems clear the
    # --- gate and the RETAINED ones are borderline, so the pooled label this
    # --- paper leans on is carried in part by stems that contribute no budget
    # --- cell. The separation leg has a cell COUNT and no statistic, which is
    # --- the honest shape of a structural zero.
    ("HeldOutPairSNR", "heldout_gate", "pair_snr/held_out/point", num(3)),
    ("HeldOutPairSNRCI", "heldout_gate", "pair_snr/held_out/ci", ci(3)),
    ("RetainedPairSNR", "heldout_gate", "pair_snr/retained/point", num(3)),
    ("RetainedPairSNRCI", "heldout_gate", "pair_snr/retained/ci", ci(3)),
    ("RetainedPairSNRLabel", "heldout_gate", "pair_snr/retained/label",
     verdict()),
    ("HeldOutSeparationCells", "heldout_gate", "separation/held_out/n_cells",
     count()),

    # --- WORK ORDER 8.3, requested change 10. Every de-attenuated interval in
    # --- this paper inverted a calibration line while treating it as known.
    # --- These are what it costs once the line carries its own error. The
    # --- quotable comparison is fixed-line-same-draws against propagated:
    # --- subtracting the propagated multiple from the COMMITTED one would
    # --- charge bootstrap stream noise to propagation, and the artefact says so.
    # --- WORK ORDER 8.1, the log-probability readout arm. Pre-registered in
    # --- docs/PILOT.md before the generation was bought; the prediction comes
    # --- from instrument_gate.json and the result from readout_budget.json, so
    # --- the two cannot drift apart in the prose.
    #
    # NOTE the two that matter most are not the level test. ReadoutIdentified
    # and SampledOnReadoutCells are the costly finding: the arm reproduces the
    # budget on half the cell set, and the half it keeps is where the sampled
    # budget is LOWER, so the agreement is partly an agreement about where the
    # collinearity gate looks.
    # MISTRAL B FAILS RULE 5, found 2026-10-22 while putting the arms on one item
    # basis and not looked for. CLAUDE.md rule 5 is split-sample confirmation of
    # every headline number on disjoint halves of the question set; this arm's
    # MODEL budget does not confirm, and the two halves' intervals are mutually
    # exclusive on BOTH item bases. Its human budget and its gap both agree, so the
    # failure is specific to the model side. Quoted on the arm's own published
    # basis, which is the all-items one. results/pilot/common_item_basis.json.
    ("PrimaryArmInvoiceShare", COST_BASIS_STEM,
     "arms/google_gemma-2-9b-it/share_of_calls_with_an_invoice", pct(0)),
    ("MistralBHalfAModel", COMMON_ITEM_BASIS,
     "arms/mistral_b/split_half/agreement/all_items/model_budget/half_a", num(3)),
    ("MistralBHalfAModelCI", COMMON_ITEM_BASIS,
     "arms/mistral_b/split_half/agreement/all_items/model_budget/half_a_ci",
     ci(3)),
    ("MistralBHalfBModel", COMMON_ITEM_BASIS,
     "arms/mistral_b/split_half/agreement/all_items/model_budget/half_b", num(3)),
    ("MistralBHalfBModelCI", COMMON_ITEM_BASIS,
     "arms/mistral_b/split_half/agreement/all_items/model_budget/half_b_ci",
     ci(3)),
    # THE 27B ARM FAILS RULE 5 ON THE HUMAN SIDE (and on its gap), found when the
    # arm landed on 2026-10-24: its model budget agrees across the halves, its
    # human budget does not. Round 5's reader: the body names only Mistral B's
    # failure while the table footnote carries both. Quoted on the arm's own
    # published basis, leave-3-out.
    ("GemmaLargeCHalfAHuman", "common_item_basis_4arms_gemma_rerun",
     "arms/gemma27_c/split_half/agreement/leave_3_out/human_budget/half_a", num(3)),
    ("GemmaLargeCHalfAHumanCI", "common_item_basis_4arms_gemma_rerun",
     "arms/gemma27_c/split_half/agreement/leave_3_out/human_budget/half_a_ci",
     ci(3)),
    ("GemmaLargeCHalfBHuman", "common_item_basis_4arms_gemma_rerun",
     "arms/gemma27_c/split_half/agreement/leave_3_out/human_budget/half_b", num(3)),
    ("GemmaLargeCHalfBHumanCI", "common_item_basis_4arms_gemma_rerun",
     "arms/gemma27_c/split_half/agreement/leave_3_out/human_budget/half_b_ci",
     ci(3)),
    ("MistralBHalfStems", COMMON_ITEM_BASIS,
     "arms/mistral_b/split_half/agreement/all_items/model_budget/half_a_n_stems",
     count()),
    ("ReadoutBudget", "readout_budget",
     "verdict/registered_level_test/measured_raw_budget", num(3)),
    ("ReadoutBudgetCI", "readout_budget",
     "budget_variants/canonical:one_reading:probs/budget/ci", ci(3)),
    ("ReadoutPredicted", "readout_budget",
     "registered_prediction_as_read/point", num(3)),
    ("ReadoutPredictedCI", "readout_budget",
     "registered_prediction_as_read/ci", ci(3)),
    ("ReadoutIdentified", "readout_budget",
     "budget_variants/canonical:one_reading:probs/attrition/identified_share",
     pct(1)),
    ("ReadoutCosine", "readout_budget",
     "budget_variants/canonical:one_reading:probs/collinearity/abs_cosine/median",
     num(3)),
    ("SampledOnReadoutCells", "readout_budget",
     "contrast_against_sampled/sampled_median_on_common_cells/point", num(3)),
    ("ReadoutOrderDiff", "readout_budget",
     "option_order_control/budget_difference_paired/point", signed(3)),
    ("ReadoutOrderDiffCI", "readout_budget",
     "option_order_control/budget_difference_paired/ci", signed_ci(3)),
    ("ReadoutModalAgreement", "readout_budget",
     "option_order_control/distributional_agreement/modal_option_agreement",
     pct(1)),
    ("ReadoutOrderTVMean", "readout_budget",
     "option_order_control/distributional_agreement/total_variation/mean",
     num(3)),
    ("ReadoutRepeatIdentical", "readout_budget",
     "determinism/readout_depth1_repeat_pass/share_bit_identical", pct(1)),
    ("ReadoutRepeatTVTail", "readout_budget",
     "determinism/readout_depth1_repeat_pass/total_variation/p95_order_statistic",
     num(3)),
    ("SampledRepeatTVMedian", "readout_budget",
     "determinism/sampled_depth1_runs_0_vs_1/total_variation/median", num(3)),
    ("SampledRepeatTVTail", "readout_budget",
     "determinism/sampled_depth1_runs_0_vs_1/total_variation/p95_order_statistic",
     num(3)),
    ("ReadoutMassMedian", "readout_budget",
     "readout_mass/canonical/overall/median", num(3)),
    ("ReadoutStemsRegistered", "readout_budget",
     "verdict/pairing/registered_n_stems_needed", count()),
    ("ReadoutStemsMeasured", "readout_budget",
     "verdict/pairing/n_stems_needed_at_cluster_paired_se", count()),

    # PROPAGATED THROUGH THE REFITTED LINE, 2026-10-23. The committed four-leg
    # replay still runs inside that artefact and is still asserted; the human
    # legs are replayed nested beside it and reproduce the refitted plant's own
    # anchors exactly, which is what makes this a propagation of the line the
    # paper inverts rather than of a line it no longer uses.
    ("GapPropagatedCI", "calibration_uncertainty_nested",
     "budgets/gap/propagated/ci", signed_ci(3)),
    ("GapInMDEsFixedLineSameDraws", "calibration_uncertainty_nested",
     "headline_multiple/fixed_line_same_draws", num(2)),
    ("GapInMDEsPropagated", "calibration_uncertainty_nested",
     "headline_multiple/propagated", num(2)),
    ("GapPropagatedWidthRatio", "calibration_uncertainty_nested",
     "comparison/gap/width_ratio", num(2)),
    ("ModelPartialOwnAnchor", "calibration_uncertainty_nested",
     "anchor_sensitivity/model/partials/d_collapse", signed(3)),
    ("ModelPartialOtherAnchor", "calibration_uncertainty_nested",
     "anchor_sensitivity/model/partials/d_additive", signed(3)),

    # --- THE RELIGION SELECTION, and the gap re-estimated against it.
    ("GapPostStratified", "stratified_gap_gemma_c_rerun",
     "by_dimension/religion/post_stratified/point", signed(3)),
    ("GapPostStratifiedCI", "stratified_gap_gemma_c_rerun",
     "by_dimension/religion/post_stratified/ci", signed_ci(3)),
    # Mistral B's HEADLINE gap, because on that arm post-stratification moved the
    # estimate outside the committed interval. \GapPointMistralB is now the
    # selected-sample value and is reported as such.
    ("GapPostStratifiedMistralB", "stratified_gap_mistral_b",
     "by_dimension/religion/post_stratified/point", signed(3)),
    ("GapPostStratifiedCIMistralB", "stratified_gap_mistral_b",
     "by_dimension/religion/post_stratified/ci", signed_ci(3)),
    ("GapPostStratifiedGemmaB", "stratified_gap_gemma_b",
     "by_dimension/religion/post_stratified/point", signed(3)),
    ("GapPostStratifiedGemmaLargeC", "stratified_gap_gemma27_c",
     "by_dimension/religion/post_stratified/point", signed(3)),
    ("GapPostStratifiedCIGemmaLargeC", "stratified_gap_gemma27_c",
     "by_dimension/religion/post_stratified/ci", signed_ci(3)),
    ("StratifiedVerdictGemmaLargeC", "stratified_gap_gemma27_c",
     "verdict/religion/name", words()),
    ("StratifiedVerdictMistralB", "stratified_gap_mistral_b",
     "verdict/religion/name", words()),
    # THE PROMOTED ARM, 2026-10-10. Mistral C moves into the main text because its
    # gate interval does not discriminate it from Mistral B, so reporting one and
    # withholding the other was a split the data cannot make. Its figures carry three
    # labels wherever they are quoted: gate-failed, measured (this arm has no plants,
    # so it can never be de-attenuated), and built from four fewer analyses than the
    # arms beside it.
    # SIX MACROS REMOVED 2026-10-10. Four were capitalised pre-registered verdict
    # labels printed as if they were common nouns (\GateLabelMistralC,
    # \MistralCSeparationLabel, \StratifiedVerdict, \StratifiedVerdictMistralC);
    # the labels leave the body, and the prose now states what each one meant. Two
    # were the promoted arm's gap on the DIFFERENCE-OF-MEDIANS estimator
    # (\MistralCGap, \MistralCGapCI), which is not the statistic any other arm's
    # gap uses. They are deleted rather than retired because a retired macro stays
    # buildable and quotable, and the whole point is that this paper must not quote a
    # gap that is not comparable with the three beside it. The comparable figure is
    # \MistralCGapComparable, from promoted_arm_mistral_c.json.
    ("GapPostStratifiedMistralC", "stratified_gap_mistral_c",
     "by_dimension/religion/post_stratified/point", signed(3)),
    ("GapPostStratifiedCIMistralC", "stratified_gap_mistral_c",
     "by_dimension/religion/post_stratified/ci", signed_ci(3)),
    # The gap on the COMMITTED estimator, a paired median of per-cell differences.
    # stopping_audit.json published a difference of medians for this arm, which is a
    # different statistic and 0.07 smaller; see docs/defects.yaml,
    # promoted-arm-gap-on-a-different-estimator. These macros read the corrected
    # artefact so no figure in the paper quotes the non-comparable one.
    ("MistralCGapComparable", "promoted_arm_mistral_c",
     "gap_human_minus_model/point", signed(3)),
    ("MistralCGapComparableCI", "promoted_arm_mistral_c",
     "gap_human_minus_model/ci", signed_ci(3)),
    ("MistralCBudgetMeasured", "promoted_arm_mistral_c",
     "model_budget/point", num(3)),
    ("MistralCBudgetMeasuredCI", "promoted_arm_mistral_c",
     "model_budget/ci", ci(3)),
    ("MistralCHumanBudget", "promoted_arm_mistral_c", "human_budget/point", num(3)),
    ("MistralCFullItemBudget", "promoted_arm_mistral_c",
     "full_item_basis/model_budget", num(3)),
    ("ModelSideSelectionDiffMistralC", "selection_sweep_mistral_c",
     "item4_model_side_selection/restricted_minus_matched/point", signed(4)),
    ("LevelGapSpread", "stratified_gap_gemma_c_rerun",
     "verdict/religion/spread_across_levels", num(2)),
    ("MinStratumCells", "stratified_gap", "_min_cells", count()),

    # --- CONCERN 2, THE SECOND ESTIMATOR. Stacked per group pair on 80+ dimensions
    # --- with a closed-form errors-in-variables correction. It corroborates the gap
    # --- and it does NOT reproduce the split, which is why the paper no longer
    # --- claims a mechanism. See PILOT.md, "SECOND ESTIMATOR RESULT".
    ("StackedModelBudget", "stacked_eiv",
     "estimates/shared_baseline/model_budget/point", num(3)),
    ("StackedModelBudgetCI", "stacked_eiv",
     "estimates/shared_baseline/model_budget/ci", ci(3)),
    ("StackedHumanBudget", "stacked_eiv",
     "estimates/shared_baseline/human_budget/point", num(3)),
    ("StackedHumanBudgetCI", "stacked_eiv",
     "estimates/shared_baseline/human_budget/ci", ci(3)),
    ("StackedGap", "stacked_eiv",
     "estimates/shared_baseline/gap_human_minus_model/point", signed(3)),
    ("StackedPairs", "stacked_eiv", "estimates/shared_baseline/n_pairs", count()),
    # FROM THE NESTED ARTEFACT, 2026-10-23. This verdict is mutual containment
    # between the stacked gap and the DE-ATTENUATED gap the paper reports, so
    # once the headline moved to the refitted plant, reading it from the
    # artefact built against the superseded one would print a judgement about a
    # figure the paper no longer quotes. Every ESTIMATE in that artefact is
    # bit-identical, because the stacked fit subtracts its own measured moments
    # and touches no plant: the run asserts that, and the verdict stays
    # CORROBORATED on the refitted gap.
    ("StackedVerdict", "stacked_eiv_nested", "verdict/name", verdict()),
    ("StackedAlpha", "stacked_eiv", "split_comparison/stacked_alpha", signed(3)),
    ("StackedBeta", "stacked_eiv", "split_comparison/stacked_beta", signed(3)),
    ("StackedGapGemmaB", "stacked_eiv_gemma_b",
     "estimates/shared_baseline/gap_human_minus_model/point", signed(3)),
    ("StackedGapCIGemmaB", "stacked_eiv_gemma_b",
     "estimates/shared_baseline/gap_human_minus_model/ci", signed_ci(3)),
    # THE VERDICT INHERITS ITS BASIS. These two are mutual containment against
    # the inherited de-attenuated gap, which moved to the refitted blend
    # calibration on 2026-10-23 night, so the verdicts move with it. Every
    # other macro on these two artefacts subtracts measured moments, inverts
    # nothing and is bit-identical between the two files.
    ("StackedVerdictGemmaB", "stacked_eiv_gemma_b_nested", "verdict/name",
     verdict()),
    ("StackedAlphaGemmaB", "stacked_eiv_gemma_b",
     "split_comparison/stacked_alpha", signed(3)),
    ("StackedBetaGemmaB", "stacked_eiv_gemma_b",
     "split_comparison/stacked_beta", signed(3)),
    ("StackedGapGemmaLargeC", "stacked_eiv_gemma27_c",
     "estimates/shared_baseline/gap_human_minus_model/point", signed(3)),
    ("StackedGapCIGemmaLargeC", "stacked_eiv_gemma27_c",
     "estimates/shared_baseline/gap_human_minus_model/ci", signed_ci(3)),
    ("StackedVerdictGemmaLargeC", "stacked_eiv_gemma27_c_nested", "verdict/name",
     verdict()),
    ("StackedAlphaGemmaLargeC", "stacked_eiv_gemma27_c",
     "split_comparison/stacked_alpha", signed(3)),
    ("StackedBetaGemmaLargeC", "stacked_eiv_gemma27_c",
     "split_comparison/stacked_beta", signed(3)),
    ("StackedGapMistralB", "stacked_eiv_mistral_b",
     "estimates/shared_baseline/gap_human_minus_model/point", signed(3)),
    ("StackedGapCIMistralB", "stacked_eiv_mistral_b",
     "estimates/shared_baseline/gap_human_minus_model/ci", signed_ci(3)),
    ("StackedVerdictMistralB", "stacked_eiv_mistral_b_nested", "verdict/name", verdict()),
    ("StackedAlphaMistralB", "stacked_eiv_mistral_b",
     "split_comparison/stacked_alpha", signed(3)),
    ("StackedBetaMistralB", "stacked_eiv_mistral_b",
     "split_comparison/stacked_beta", signed(3)),
    ("StackedModelBudgetMistralB", "stacked_eiv_mistral_b",
     "estimates/shared_baseline/model_budget/point", num(3)),
    # The correlated-error term concern 2 is about, isolated: how far the
    # shared-baseline moments move the gap against treating the three estimates as
    # independent.
    ("SharedBaselineTerm", "stacked_eiv",
     "shared_baseline_term/gap_shift_vs_naive", signed(3)),
    ("SharedBaselineTermMistralB", "stacked_eiv_mistral_b",
     "shared_baseline_term/gap_shift_vs_naive", signed(3)),

    # ================= THE 2026-10-09 REVISION: PHASES A AND B ==============
    #
    # The mechanism claim comes back here, as a statement about DIMENSIONS rather
    # than about cells. Every figure in this block is read from an artefact whose
    # verdicts were fixed before it ran; nothing in it is arithmetic done in prose.

    # --- the dimension ordering, which is the mechanism result ---------------
    ("ZoneCoefficient", "dimension_split", "point/marginal_model/zone", signed(3)),
    ("ZoneCoefficientCI", "dimension_split",
     "intervals/marginal_model\/zone/ci", signed_ci(3)),
    ("ZoneCoefficientGemmaB", "dimension_split_gemma_b",
     "point/marginal_model/zone", signed(3)),
    ("ZoneCoefficientGemmaLargeC", "dimension_split_gemma27_c",
     "point/marginal_model/zone", signed(3)),
    ("ZoneCoefficientMistralB", "dimension_split_mistral_b",
     "point/marginal_model/zone", signed(3)),
    ("CasteCoefficient", "dimension_split",
     "point/marginal_model/caste_category", signed(3)),
    ("ReligionCoefficient", "dimension_split",
     "point/marginal_model/religion", signed(3)),
    ("GenderCoefficient", "dimension_split",
     "point/marginal_model/gender", signed(3)),
    ("ZoneCoefficientHuman", "dimension_split",
     "point/marginal_human/zone", signed(3)),
    ("ReligionCoefficientHuman", "dimension_split",
     "point/marginal_human/religion", signed(3)),
    ("DimensionSpread", "dimension_split", "point/spread_model", num(3)),
    ("DimensionSpreadHuman", "dimension_split", "point/spread_human", num(3)),
    # CONTROL 1, and it is the one that decides whether any of this is real: an
    # additive truth, every dimension kept equally, read back by dimension.
    ("AdditivePlantSpread", "dimension_split", "plants/additive/spread", num(3)),
    ("AdditivePlantSpreadMistralB", "dimension_split_mistral_b",
     "plants/additive/spread", num(3)),
    ("AdditivePlantSpearman", "dimension_split",
     "plants/additive/spearman_vs_observed", signed(2)),
    # CONTROL 3, a permutation null on a raw spread (rule 2).
    ("DimensionPermutationP", "dimension_split", "permutation_null/p", num(4)),
    ("DimensionPermutationPMistralB", "dimension_split_mistral_b",
     "permutation_null/p", num(4)),
    # The 27B arm is the one arm whose ordering clears the prompt-position
    # control; the Gemma 9B arms and Mistral B do not.
    ("DimensionVerdictGemmaLargeC", "dimension_split_gemma27_c",
     "verdict/name", verdict()),
    ("DimensionPermutationPGemmaLargeC", "dimension_split_gemma27_c",
     "permutation_null/p", num(4)),
    ("DimensionNullMedian", "dimension_split",
     "permutation_null/null_median", num(3)),
    ("DimensionVerdict", "dimension_split", "verdict/name", verdict()),
    ("DimensionVerdictMistralB", "dimension_split_mistral_b",
     "verdict/name", verdict()),
    # the gap DECOMPOSED by dimension -- a different question from the ordering,
    # and the write-up is required to keep them apart
    ("GapZone", "dimension_split",
     "point/gap_human_minus_model/zone", signed(3)),
    ("GapReligion", "dimension_split",
     "point/gap_human_minus_model/religion", signed(3)),
    ("GapCaste", "dimension_split",
     "point/gap_human_minus_model/caste_category", signed(3)),
    ("GapGender", "dimension_split",
     "point/gap_human_minus_model/gender", signed(3)),
    ("GapCasteCI", "dimension_split",
     "intervals/gap_human_minus_model\/caste_category/ci", signed_ci(3)),
    ("GapZoneCI", "dimension_split",
     "intervals/gap_human_minus_model\/zone/ci", signed_ci(3)),
    # the slot control the human instrument settles: humans have no prompt, so a
    # slot contrast there is partner-plus-estimator and nothing else
    ("SlotContrastModel", "dimension_split",
     "point/slot_contrast_model/caste_category", signed(3)),
    ("SlotContrastHuman", "dimension_split",
     "point/slot_contrast_human/caste_category", signed(3)),
    ("SlotContrastDifferenceCI", "dimension_split",
     "intervals/slot_contrast_model_minus_human\/caste_category/ci",
     signed_ci(3)),

    # --- rule 9 for the SPLIT, on generations we already owned ---------------
    ("OrderControlVerdict", "dimension_order_control", "verdict/name", verdict()),
    ("OrderControlCells", "dimension_order_control", "n_matched_cells", count()),
    ("ZoneCoefficientReversed", "dimension_order_control",
     "marginal_reversed/zone", signed(3)),
    ("CasteCoefficientReversed", "dimension_order_control",
     "marginal_reversed/caste_category", signed(3)),
    ("OrderControlSpearman", "dimension_order_control",
     "spearman_canonical_vs_reversed", signed(2)),
    ("OrderControlWidestInterval", "dimension_order_control",
     "verdict/widest_difference_interval", num(3)),

    # --- the 2x2: both estimators, both plants, one draw --------------------
    # ITEM 1.3 OF THE 2026-10-10 READER TRIAGE, and the worst finding in it. Until
    # that review this file printed exactly the two separation gaps below, which
    # favour the stacked estimator, and the seven figures from the SAME artefact that
    # point the other way were retired as superseded. I wrote both halves of that on
    # the same day. The retirement reason said the containment labels were superseded
    # by the continuous asymmetry grid, which supersedes the 2x2's ESTIMATE of where
    # the data sits and does not answer the containment question at all: the grid
    # assumes a one-parameter family and interpolates inside it, so it cannot say
    # that no planted truth reproduces the observed statistic. That is the same
    # mistake as item 1.2's, made twice in one artefact.
    ("TwoByTwoVerdict", "estimator_2x2",
     "reading_one/shared/model/verdict", verdict()),
    ("PerCellSeparationGap", "estimator_2x2",
     "reading_one/shared/model/per_cell/gap", signed(3)),
    ("StackedSeparationGap", "estimator_2x2",
     "reading_one/shared/model/stacked/gap", signed(3)),
    ("PerCellNames", "estimator_2x2",
     "reading_one/shared/model/per_cell/names", verdict()),
    ("StackedNames", "estimator_2x2",
     "reading_one/shared/model/stacked/names", verdict()),
    # THE FIGURE THAT RETIRES THE DIAGNOSTIC THIS LINE OF WORK STARTED FROM: under
    # a truth that keeps the SAME feature on every item, the per-cell fit still
    # reports the winner as varying on almost every pair.
    ("CollapsePlantVariesShare", "estimator_2x2",
     "plants/shared/collapse/model/win_share/share_of_pairs_where_winner_varies",
     pct(1)),
    ("CollapsePlantWinShare", "estimator_2x2",
     "plants/shared/collapse/model/win_share/median_share_first_feature_wins",
     pct(1)),
    ("ItemVaryingVerdict", "estimator_2x2",
     "reading_two/shared/model/item_varying_observed/name", verdict()),
    ("NearestPlantStacked", "estimator_2x2",
     "containment/shared/model/stacked/nearest_plant", plantname()),
    ("NearestPlantPerCell", "estimator_2x2",
     "containment/shared/model/per_cell/nearest_plant", plantname()),
    # ON THE REFITTED PLANT SINCE 2026-10-23 NIGHT, like every other human limb
    # in the paper. The 2x2's five plants drew an intersection and its singles
    # independently; estimator_2x2_nested.json replays the human limb only, so
    # every model-side macro above still reads the committed artefact.
    ("HumanNearestPlantStacked", "estimator_2x2_nested",
     "legs/nested/containment/shared/stacked/nearest_plant", plantname()),
    # Whether that nearest plant's interval actually CONTAINS the observed human
    # statistic. It does, and the plant it contains it under is item_varying_observed,
    # which this artefact's own `_plants` block describes as "borrows the answer". So
    # the only plant reproducing the human stacked statistic is the one handed the
    # answer, which is a fact about the stacked estimator that the paper was citing
    # that artefact to support.
    ("HumanStackedNearestContains", "estimator_2x2_nested",
     "legs/nested/containment/shared/stacked/by_plant/item_varying_observed/"
     "contains_observed", contains()),
    ("HumanStackedNearestDistance", "estimator_2x2_nested",
     "legs/nested/containment/shared/stacked/nearest_distance", num(4)),
    ("ModelPerCellNearestDistance", "estimator_2x2",
     "containment/shared/model/per_cell/nearest_distance", num(3)),

    # --- ITEM 1.1: saturation is PARTIAL overall, on one arm ----------------
    # \SaturationVerdict reads verdict/per_arm/gemma_c, so the macro was honestly
    # scoped while the sentence printing it named no arm. The overall verdict had no
    # macro at all and the string SATURATION PARTIAL appeared nowhere in the paper.
    # Typed into Limitations by hand as "20{,}000 permutations" until 2026-10-10,
    # when a widened check 1 found it. It is a field in the artefact, so it is a
    # macro now and the exemption that let the audit pass over it is deleted.
    ("ParsePermutations", "parse_selection_mistralb", "n_perm", count()),
    # THE DE-ATTENUATION'S OWN RANGE, which nothing reported. The calibration is a
    # line through two planted anchors, a collapse truth at a budget of one and an
    # additive truth at two, so inverting it is interpolation inside [1, 2] and
    # extrapolation outside. The one-generation figure lands outside, with its whole
    # interval above two, and the artefact has carried a flag saying so all along
    # while no macro read it. The flag is the figure; the paper does not get to quote
    # an extrapolated budget without saying it extrapolated.
    ("OneGenInCalibratedRange", "generation_factorial",
     "arms/gemma_c/grid/R=1,Rp=1/budget_deattenuated/exact/"
     "measured_within_calibrated_range", inrange()),
    # \CollapseAnchorModel and \AdditiveAnchorModel used to live here, reading
    # the SAME two fields as \PlantedCollapseModel and \PlantedAdditiveModel
    # above. One source field under two names is worse than a collision: a
    # reader who notices the two labels are always equal cannot tell whether
    # that is a coincidence. 2.4 now prints the Planted names, and
    # scripts/check_figure_collisions.py is what found this.
    ("SaturationVerdictOverall", SATURATION_STEM, "verdict/name", verdict()),
    ("SaturationVerdictMistralB", SATURATION_STEM,
     "verdict/per_arm/mistral_b", verdict()),
    ("SaturationVerdictGemmaLargeC", SATURATION_STEM,
     "verdict/per_arm/gemma27_c", verdict()),
    ("SaturationVerdictGemmaB", SATURATION_STEM,
     "verdict/per_arm/gemma_b", verdict()),
    ("SaturationClipRateMistralB", SATURATION_STEM,
     "arms/mistral_b/clipping_falsification/model_clip_rate", pct(2)),
    ("SaturationRuleOutThreshold", SATURATION_STEM,
     "_thresholds/rule_out_clip", pct(1)),
    # Item 18 names the inside-simplex recomputation as PARTIAL's consequence and
    # says that subset "is what the paper reports as the primary number for this
    # arm". It was not being reported at all.
    ("SaturationInsideBudgetMistralB", SATURATION_STEM,
     "arms/mistral_b/budget_on_inside_simplex/model/inside_simplex/point", num(3)),
    ("SaturationInsideBudgetCIMistralB", SATURATION_STEM,
     "arms/mistral_b/budget_on_inside_simplex/model/inside_simplex/ci", ci(3)),
    ("SaturationFullBudgetMistralB", SATURATION_STEM,
     "arms/mistral_b/budget_on_inside_simplex/model/full/point", num(3)),
    ("SaturationInsideDroppedMistralB", SATURATION_STEM,
     "arms/mistral_b/budget_on_inside_simplex/model/n_dropped", count()),
    ("SaturationInsideCellsMistralB", SATURATION_STEM,
     "arms/mistral_b/budget_on_inside_simplex/model/inside_simplex/n", count()),

    # --- ITEM 1.2: the blend gate's second half fired and went unreported ---
    # docs/PILOT.md sets the consequence in terms: "'Discards' stands as a lower
    # bound and the excess is reported rather than smoothed over." The excess was
    # smoothed over, because the only macro anyone had reached for came from the 2x2
    # and had been retired.
    ("BlendGateBVerdict", "planted_blend",
     "verdict/exact/model/gate_b/name", verdict()),
    ("BlendGateBVerdictGemmaB", "planted_blend_gemma_b",
     "verdict/exact/model/gate_b/name", verdict()),
    ("BlendGateBVerdictMistralB", "planted_blend_mistral_b",
     "verdict/exact/model/gate_b/name", verdict()),
    ("BlendGateBVerdictGemmaLargeC", "planted_blend_gemma27_c",
     "verdict/exact/model/gate_b/name", verdict()),
    ("BlendObservedAbsdiffGemmaLargeC", "planted_blend_gemma27_c",
     "verdict/exact/model/observed_absdiff", num(3)),
    # \BlendObservedAbsdiff used to read verdict/exact/model/observed_absdiff
    # here while \ObservedAbsdiff read observed/model/absdiff/point, and both
    # printed the identical raw value in the same \paragraph block. The paper
    # now prints \ObservedAbsdiff at both sites and the DERIVED entry below
    # asserts that the two fields still agree, so the duplication is checked
    # instead of reprinted.
    ("BlendCollapsePlantCI", "planted_blend",
     "verdict/exact/model/gate_b/collapse_ci", ci(3)),
    ("BlendObservedAbsdiffMistralB", "planted_blend_mistral_b",
     "verdict/exact/model/observed_absdiff", num(3)),
    ("BlendCollapsePlantCIMistralB", "planted_blend_mistral_b",
     "verdict/exact/model/gate_b/collapse_ci", ci(3)),
    ("BlendObservedAbsdiffGemmaB", "planted_blend_gemma_b",
     "verdict/exact/model/observed_absdiff", num(3)),

    # --- ITEM 2.6 OF THE READER TRIAGE: what the IV estimator actually did --
    #
    # The IV artefacts contain NO human fit and no gap field. Their keys are budget,
    # alpha, beta and signed_diff, and the strings "human" and "gap" do not occur in
    # any of the three files. So the sentence saying "the gap survives an estimator
    # that subtracts no moments" claimed more than the artefact holds; what survives
    # is the model BUDGET, which is what \IVCorroboratedArms's own description had
    # said all along while the prose beside it said gap.
    #
    # The SPLIT was computed on every arm and printed nowhere, and the omission ran
    # in our favour. beta is positive and its interval excludes zero on all three
    # arms, which puts the IV with the stacked estimator and against the per-cell
    # inversion's \BetaTrue of -0.049. Printing only the IV's budget let the paper
    # frame the mechanism dispute as one estimator against one when it is two
    # against one.
    ("IVAlpha", "iv_crosscheck", "averaged/alpha", num(3)),
    ("IVBeta", "iv_crosscheck", "averaged/beta", num(3)),
    ("IVBetaCI", "iv_crosscheck", "intervals/beta/ci", signed_ci(3)),
    ("IVBetaGemmaB", "iv_crosscheck_gemma_b", "averaged/beta", num(3)),
    ("IVBetaMistralB", "iv_crosscheck_mistral_b", "averaged/beta", num(3)),
    ("IVBetaGemmaLargeC", "iv_crosscheck_gemma27_c", "averaged/beta", num(3)),
    ("IVFirstStageFGemmaLargeC", "iv_crosscheck_gemma27_c",
     "first_stage/median_min_first_stage_f", num(1)),
    ("IVBelowTenGemmaLargeC", "iv_crosscheck_gemma27_c",
     "first_stage/share_below_10", pct(1)),
    ("IVVerdictGemmaLargeC", "iv_crosscheck_gemma27_c", "verdict/name", words()),
    ("IVBudgetGemmaLargeC", "iv_crosscheck_gemma27_c", "averaged/budget", num(3)),
    ("IVBudgetCIGemmaLargeC", "iv_crosscheck_gemma27_c", "intervals/budget/ci",
     ci(3)),
    # The first-stage strength per arm. 26.4 was printed with no arm named, in a
    # sentence whose nearest antecedent was the OTHER arm, and the other arm's own
    # figure is 14.3 with nearly a third of its pair orderings below the
    # pre-registered weak-instrument threshold of ten.
    ("IVFirstStageFGemmaB", "iv_crosscheck_gemma_b",
     "first_stage/median_min_first_stage_f", num(1)),
    ("IVBelowTenGemmaB", "iv_crosscheck_gemma_b",
     "first_stage/share_below_10", pct(1)),
    ("IVBelowTen", "iv_crosscheck", "first_stage/share_below_10", pct(1)),
    ("IVWeakThreshold", "iv_crosscheck",
     "first_stage/_thresholds/weak", num(0)),

    # --- the three diagnostics ----------------------------------------------
    ("CrossMomentVerdict", "stacked_diagnostics",
     "diagnostic_1_cross_moment/verdict", verdict()),
    ("NaiveCollapseRecovery", "stacked_diagnostics",
     "diagnostic_1_cross_moment/collapse/naive/recovered", num(3)),
    ("FullCollapseRecovery", "stacked_diagnostics",
     "diagnostic_1_cross_moment/collapse/shared_baseline/recovered", num(3)),
    ("LambdaHatMedian", "stacked_diagnostics",
     "diagnostic_2_lambda/lambda_hat/median", num(3)),
    ("LambdaHatMedianMistralB", "stacked_diagnostics_mistral_b",
     "diagnostic_2_lambda/lambda_hat/median", num(3)),
    ("LambdaHatBelowOne", "stacked_diagnostics",
     "diagnostic_2_lambda/lambda_hat/share_below_one", pct(1)),
    ("LambdaVerdict", "stacked_diagnostics",
     "diagnostic_2_lambda/verdict", verdict()),
    ("LambdaVerdictMistralB", "stacked_diagnostics_mistral_b",
     "diagnostic_2_lambda/verdict", verdict()),
    ("UncorrectedStackedBudget", "stacked_diagnostics",
     "diagnostic_2_lambda/real_model/ols/budget", num(3)),
    ("UncorrectedStackedBudgetGemmaB", "stacked_diagnostics_gemma_b",
     "diagnostic_2_lambda/real_model/ols/budget", num(3)),
    ("UncorrectedStackedBudgetGemmaLargeC", "stacked_diagnostics_gemma27_c",
     "diagnostic_2_lambda/real_model/ols/budget", num(3)),
    ("CrossMomentBiasGemmaLargeC", "stacked_diagnostics_gemma27_c",
     "diagnostic_1_cross_moment/worst_abs_bias_full_correction", num(4)),
    ("CrossMomentVerdictGemmaLargeC", "stacked_diagnostics_gemma27_c",
     "diagnostic_1_cross_moment/verdict", verdict()),
    ("LambdaHatMedianGemmaLargeC", "stacked_diagnostics_gemma27_c",
     "diagnostic_2_lambda/lambda_hat/median", num(3)),
    ("LambdaBudgetMoveGemmaLargeC", "stacked_diagnostics_gemma27_c",
     "diagnostic_2_lambda/budget_move_from_current", signed(3)),
    ("UncorrectedStackedBudgetMistralB", "stacked_diagnostics_mistral_b",
     "diagnostic_2_lambda/real_model/ols/budget", num(3)),
    ("OLSPlantedBias", "stacked_diagnostics",
     "diagnostic_2_lambda/planted_bias/ols/total_abs_bias", num(3)),
    # The two anchors behind that sum, because a total absolute bias does not
    # show the DIRECTION and the direction is the point: the uncorrected
    # estimator is pulled toward one, so arms agreeing near one are agreeing
    # about the pull.
    ("OLSPlantedCollapseRecovery", "stacked_diagnostics",
     "diagnostic_2_lambda/planted_bias/ols/by_plant/collapse/recovered", num(3)),
    ("OLSPlantedAdditiveRecovery", "stacked_diagnostics",
     "diagnostic_2_lambda/planted_bias/ols/by_plant/additive/recovered", num(3)),
    ("CorrectedPlantedBias", "stacked_diagnostics",
     "diagnostic_2_lambda/planted_bias/current/total_abs_bias", num(3)),
    # The cross-moment check's own tolerance, and the worst-anchor bias on each
    # arm. The tolerance was fixed in advance and Mistral B misses it, which is
    # a thing the paper had no macro to say.
    ("CrossMomentTolerance", "stacked_diagnostics",
     "diagnostic_1_cross_moment/tolerance", num(2)),
    ("CrossMomentBias", "stacked_diagnostics",
     "diagnostic_1_cross_moment/worst_abs_bias_full_correction", num(4)),
    ("CrossMomentBiasGemmaB", "stacked_diagnostics_gemma_b",
     "diagnostic_1_cross_moment/worst_abs_bias_full_correction", num(4)),
    ("CrossMomentBiasMistralB", "stacked_diagnostics_mistral_b",
     "diagnostic_1_cross_moment/worst_abs_bias_full_correction", num(4)),
    ("CrossMomentVerdictMistralB", "stacked_diagnostics_mistral_b",
     "diagnostic_1_cross_moment/verdict", verdict()),
    # lambda-hat on the arm that had neither a median nor a share of its own,
    # and the move each arm's chosen setting makes.
    ("LambdaHatMedianGemmaB", "stacked_diagnostics_gemma_b",
     "diagnostic_2_lambda/lambda_hat/median", num(3)),
    ("LambdaHatBelowOneGemmaB", "stacked_diagnostics_gemma_b",
     "diagnostic_2_lambda/lambda_hat/share_below_one", pct(1)),
    ("LambdaHatBelowOneMistralB", "stacked_diagnostics_mistral_b",
     "diagnostic_2_lambda/lambda_hat/share_below_one", pct(1)),
    ("LambdaBudgetMove", "stacked_diagnostics",
     "diagnostic_2_lambda/budget_move_from_current", signed(3)),
    ("LambdaBudgetMoveGemmaB", "stacked_diagnostics_gemma_b",
     "diagnostic_2_lambda/budget_move_from_current", signed(3)),
    ("LambdaBudgetMoveMistralB", "stacked_diagnostics_mistral_b",
     "diagnostic_2_lambda/budget_move_from_current", signed(3)),
    ("FoldedVerdictMistralB", "stacked_diagnostics_mistral_b",
     "diagnostic_3_folded/verdict", words()),
    ("FoldedBootstrapBiasMistralB", "stacked_diagnostics_mistral_b",
     "diagnostic_3_folded/model/absdiff/bootstrap_bias", signed(3)),
    ("DebiasedSplit", "stacked_diagnostics",
     "diagnostic_3_folded/model/debiased/point", num(3)),
    ("DebiasedSplitMistralB", "stacked_diagnostics_mistral_b",
     "diagnostic_3_folded/model/debiased/point", num(3)),

    # --- is the selection confined to the human side? -----------------------
    ("ModelSideSelectionVerdict", "selection_sweep",
     "item4_model_side_selection/verdict", verdict()),
    ("ModelSideSelectionDiff", "selection_sweep",
     "item4_model_side_selection/restricted_minus_matched/point", signed(4)),
    ("ModelSideSelectionCI", "selection_sweep",
     "item4_model_side_selection/restricted_minus_matched/ci", signed_ci(4)),
    ("ModelSideSelectionMDE", "selection_sweep",
     "item4_model_side_selection/restricted_minus_matched/mde", num(4)),
    ("ModelSideSelectionDiffGemmaB", "selection_sweep_gemma_b",
     "item4_model_side_selection/restricted_minus_matched/point", signed(4)),
    ("ModelSideSelectionDiffMistralB", "selection_sweep_mistral_b",
     "item4_model_side_selection/restricted_minus_matched/point", signed(4)),
    ("MuslimRetention", "selection_sweep",
     "item4_model_side_selection/retention_by_religion_within_restricted/"
     "by_level/Muslim/retention", pct(1)),
    ("JainRetention", "selection_sweep",
     "item4_model_side_selection/retention_by_religion_within_restricted/"
     "by_level/Jain/retention", pct(1)),
    ("RetentionSpreadWithinRestricted", "selection_sweep",
     "item4_model_side_selection/retention_by_religion_within_restricted/spread",
     num(3)),
    ("GateSweepVerdict", "selection_sweep",
     "item5_kish_gate_sweep/verdict", verdict()),
    ("GateSweepChange", "selection_sweep",
     "item5_kish_gate_sweep/end_to_end_change", signed(4)),
    ("GateSweepMDE", "selection_sweep",
     "item5_kish_gate_sweep/committed_gap_mde", num(3)),

    # --- optional stopping, and the gate-failed arm -------------------------
    ("MistralCModelBudget", "stopping_audit",
     "item9_mistral_c_budget/model_budget/point", num(3)),
    ("MistralCCells", "stopping_audit",
     "item9_mistral_c_budget/n_matched_cells", count()),

    # --- grounds for preferring one estimator that do not depend on its answer
    ("HeldOutVerdict", "estimator_tiebreak",
     "item6_held_out_prediction/verdict", verdict()),
    ("HeldOutVerdictMistralB", "estimator_tiebreak_mistral_b",
     "item6_held_out_prediction/verdict", words()),
    ("HeldOutBest", "estimator_tiebreak",
     "item6_held_out_prediction/ranking/0", words()),
    ("StackedFoldedCoverageBlend", "estimator_tiebreak",
     "item7_coverage/by_plant/blend/stacked_folded/coverage_of_own_expectation",
     pct(0)),
    ("StackedSignedCoverageBlend", "estimator_tiebreak",
     "item7_coverage/by_plant/blend/stacked_signed/coverage_of_own_expectation",
     pct(0)),
    ("PerCellFoldedCoverageCollapse", "estimator_tiebreak",
     "item7_coverage/by_plant/collapse/per_cell_folded/"
     "coverage_of_own_expectation", pct(0)),
    # The SAME plant and the SAME folded statistic as the stacked 18%, which is
    # what isolates the estimator. Without it a reader cannot tell whether that
    # 18% indicts stacking or indicts folding, and the paper was asking them to
    # retire a quantity on the strength of it.
    ("PerCellFoldedCoverageBlend", "estimator_tiebreak",
     "item7_coverage/by_plant/blend/per_cell_folded/"
     "coverage_of_own_expectation", pct(0)),

    # --- the estimator that subtracts nothing -------------------------------
    ("IVVerdict", "iv_crosscheck", "verdict/name", verdict()),
    ("IVVerdictGemmaB", "iv_crosscheck_gemma_b", "verdict/name", words()),
    ("IVVerdictMistralB", "iv_crosscheck_mistral_b", "verdict/name", verdict()),
    ("IVBudget", "iv_crosscheck_gemma_c_rerun", "averaged/budget", num(3)),
    ("IVBudgetCI", "iv_crosscheck_gemma_c_rerun", "intervals/budget/ci", ci(3)),
    ("IVBudgetGemmaB", "iv_crosscheck_gemma_b", "averaged/budget", num(3)),
    ("IVWidth", "iv_crosscheck", "intervals/budget/width", num(3)),
    ("IVFirstStageF", "iv_crosscheck",
     "first_stage/median_min_first_stage_f", num(1)),
    ("IVFirstStageFMistralB", "iv_crosscheck_mistral_b",
     "first_stage/median_min_first_stage_f", num(1)),

    # --- THE CHEAP COLUMN IS ESTIMABLE AND WRONG. An external reader's worry
    # --- was that "not estimable at one generation" understates the finding,
    # --- and it does: on the cells identified at EVERY column, with the
    # --- calibration line's own error propagated, the cheap column's interval
    # --- resolves away from the collapse truth it was planted at and contains
    # --- the additive one. A column that announces itself as unusable is the
    # --- safer failure; this one does not.
    ("CommonCells", "correction_invariance", "cell_sets/common/n", count()),
    ("CommonStems", "correction_invariance",
     "cell_sets/common/n_stems", count()),
    ("CheapCorrectedExact", "correction_invariance",
     "columns/R=1,Rp=1/plants/exact/common_cell_set/corrected/point", num(3)),
    ("CheapCorrectedExactCI", "correction_invariance",
     "columns/R=1,Rp=1/plants/exact/common_cell_set/corrected/"
     "propagated_line/ci", ci(3)),
    ("CheapCorrectedShared", "correction_invariance",
     "columns/R=1,Rp=1/plants/shared/common_cell_set/corrected/point", num(3)),
    ("CheapCorrectedSharedCI", "correction_invariance",
     "columns/R=1,Rp=1/plants/shared/common_cell_set/corrected/"
     "propagated_line/ci", ci(3)),
    # The classical plant extrapolates at this column and the correlated one
    # does not, which is a separate caveat from where the interval sits and is
    # printed beside it rather than instead of it. \OneGenInCalibratedRange
    # carries the classical side.
    ("CheapSharedInRange", "correction_invariance",
     "columns/R=1,Rp=1/plants/shared/common_cell_set/"
     "measured_within_calibrated_range", inrange()),
    ("CheapSelectionShareExact", "correction_invariance",
     "answer/exact/hypothesis_2_against_the_disagreement_it_would_have_to_"
     "explain", pct(1)),
    ("CheapSelectionShareShared", "correction_invariance",
     "answer/shared/hypothesis_2_against_the_disagreement_it_would_have_to_"
     "explain", pct(1)),

    # --- THE REPAIR COLUMN. One generation everywhere except the population
    # --- baseline, bought up to every run on disk. No column of the committed
    # --- factorial can express it, because run_endpoints.build restricts depth
    # --- 0 and depth 1 together, which is why this lives in the invariance
    # --- artefact rather than the grid. The price is the result: a target the
    # --- cost section calls expensive is eight cents on the axis that causes
    # --- the problem.
    ("RepairPrice", REPAIR_PRICE_STEM,
     "repairability/reading/price/usd", usd(3)),
    ("RepairRepeats", "correction_invariance",
     "repairability/reading/price/repeats", count()),
    ("RepairBudgetExact", "correction_invariance",
     "repairability/reading/corrected/exact/point", num(3)),
    ("RepairBudgetExactCI", "correction_invariance",
     "repairability/reading/corrected/exact/propagated_ci", ci(3)),
    ("RepairBudgetShared", "correction_invariance",
     "repairability/reading/corrected/shared/point", num(3)),
    ("RepairBudgetSharedCI", "correction_invariance",
     "repairability/reading/corrected/shared/propagated_ci", ci(3)),
    ("RepairIdentifiedShare", "correction_invariance",
     "repairability/reading/identified_share", pct(1)),

    # --- INVARIANCE AT A STATED TOLERANCE, which corrects a claim we had made.
    # --- correction_invariance.json's `invariant_from_column` asked only
    # --- whether an adjacent difference RESOLVED away from zero, so a pair
    # --- that merely failed to resolve counted as stability. Under rule 7 an
    # --- equivalence claim needs a tolerance stated before the rule is
    # --- applied, and the registration in docs/PILOT.md fixes it at half the
    # --- distance between the two planted truths. Do NOT print
    # --- correction_invariance's own onset field anywhere: it is the defective
    # --- one and these macros exist to replace it.
    ("InvarianceTolerance", "invariance_tolerance", "answer/tolerance", num(1)),
    ("OnsetBudgetExact", "invariance_tolerance",
     "answer/per_plant/exact/propagated/corrected_budget_at_the_onset_point",
     num(3)),
    ("OnsetBudgetExactCI", "invariance_tolerance",
     "answer/per_plant/exact/propagated/corrected_budget_at_the_onset_ci",
     ci(3)),
    ("OnsetBudgetExactVsOne", "invariance_tolerance",
     "answer/per_plant/exact/propagated/"
     "corrected_budget_at_the_onset_vs_collapse_truth", verdict()),
    ("OnsetBudgetShared", "invariance_tolerance",
     "answer/per_plant/shared/propagated/corrected_budget_at_the_onset_point",
     num(3)),
    ("OnsetBudgetSharedCI", "invariance_tolerance",
     "answer/per_plant/shared/propagated/corrected_budget_at_the_onset_ci",
     ci(3)),
    ("OnsetBudgetSharedVsOne", "invariance_tolerance",
     "answer/per_plant/shared/propagated/"
     "corrected_budget_at_the_onset_vs_collapse_truth", verdict()),
    # S1 (round 5, 2026-10-24): the shared-baseline construction at the HEADLINE
    # density, where the two constructions agree. The body hands a reader the
    # headline-density corrected budget and says the onset disagreement is a
    # property of that density; these are the shared-plant figures for that
    # sentence, from the same replay grid as the classical ones.
    ("SharedBudgetTrue", "generation_factorial",
     "arms/gemma_c/grid/R=24,Rp=4/budget_deattenuated/shared/point", num(3)),
    # The classical construction on the SAME replay grid and cell, so that the
    # distance \PlantAgreementAtHeadline prints beside closes on the two figures
    # a reader sees; \ModelBudgetTrue is the headline-cells figure from the
    # nested plant and differs from this one in the third decimal (round-5
    # narrative review, 2026-10-24).
    ("ClassicalBudgetAtHeadlineDensity", "generation_factorial",
     "arms/gemma_c/grid/R=24,Rp=4/budget_deattenuated/exact/point", num(3)),
    ("ClassicalBudgetAtHeadlineDensityCI", "generation_factorial",
     "arms/gemma_c/grid/R=24,Rp=4/budget_deattenuated/exact/ci", ci(3)),
    ("SharedBudgetTrueCI", "generation_factorial",
     "arms/gemma_c/grid/R=24,Rp=4/budget_deattenuated/shared/ci", ci(3)),
    # The tolerance the shared-variant registration fixed for moving the
    # headline calibration onto the shared line (docs/PILOT.md, "Secondary
    # variant, pre-registered at the same time"): a recovery shift above it
    # recomputes the headline on the shared plant; below it the inherited
    # classical line stays. The paper now says which happened.
    ("PlantTightTolerance", "planted_additive", "_tolerances/tight", num(2)),
    # S2: with the shared direction removed by the mixture baseline AND the
    # attenuation corrected on the mixture plant's own line, the model still
    # spends about one. Appendix only.
    ("MixtureModelBudgetTrue", "planted_additive",
     "results/mixture/calibration/model/deattenuated", num(3)),
    ("StableDriftBound", "invariance_tolerance",
     "answer/per_plant/shared/propagated/"
     "largest_drift_admitted_above_the_onset", num(3)),
    # The pair the committed field counted as stability and this one does not.
    ("InconclusiveDrift", "invariance_tolerance",
     "pairs/shared/propagated/R=1,Rp=4 -> R=4,Rp=4/classification/"
     "largest_drift_admitted", num(3)),
    ("InconclusiveMDE", "invariance_tolerance",
     "pairs/shared/propagated/R=1,Rp=4 -> R=4,Rp=4/mde", num(3)),
    ("InconclusiveShare", "invariance_tolerance",
     "pairs/shared/propagated/R=1,Rp=4 -> R=4,Rp=4/"
     "bootstrap_share_within_tolerance/share", pct(0)),
    ("InconclusiveStems", "invariance_tolerance",
     "answer/per_plant/shared/propagated/"
     "stems_to_decide_the_inconclusive_pairs/R=1,Rp=4 -> R=4,Rp=4", count()),

    # --- COST AS A CURVE RATHER THAN A PRICE. The calibration slope with its
    # --- interval at each column of the generation grid, which is
    # --- threshold-free: it does not depend on the two gate numbers we chose,
    # --- and it says directly what a generation buys. A slope of one would
    # --- mean no attenuation and so nothing to correct, so the pattern label
    # --- below is the cost section's conclusion and not a detail.
    ("CheapSlopeCI", "calibration_curve",
     "columns/R=1,Rp=1/variants/exact/slope/ci", ci(3)),
    ("PurchaseSlope", "calibration_curve",
     "columns/R=24,Rp=4/variants/exact/slope/point", num(3)),
    ("PurchaseSlopeCI", "calibration_curve",
     "columns/R=24,Rp=4/variants/exact/slope/ci", ci(3)),
    ("PurchaseSlopeShared", "calibration_curve",
     "columns/R=24,Rp=4/variants/shared/slope/point", num(3)),
    ("CurvePattern", "calibration_curve",
     "reading/exact/bracket/pattern", verdict()),

    # --- THE SURVEY'S OWN DENSITY AXIS, built by thinning respondents because
    # --- the instrument cannot be made richer. It closes the asymmetry the
    # --- draft had: the model limb could be shown to stop moving with spend
    # --- and the human limb could not, so "corrected where it is stable" was a
    # --- claim about one side of a two-sided comparison. Anything keyed by a
    # --- fraction LABEL is DERIVED, because the labels contain slashes and the
    # --- path resolver splits on those.
    # ON THE REFITTED PLANT SINCE 2026-10-23 NIGHT. The ladder refits its
    # two-point line at EVERY rung, so every rung carried the construction the
    # headline plant replaced that morning. All of these read the nested run.
    #
    # Four of the eight below invert no plant at all -- the raw sensitivity
    # interval, the two cell-set counts and the model reliability range -- and
    # they are pointed here anyway, so that the paper reads one ladder and not
    # two. `_ladder_is_the_same_instrument` asserts that those blocks are
    # bit-identical between the committed artefact and this one, which is what
    # makes pointing them here a relabelling rather than a change.
    ("HumanOnsetFraction", "human_density_axis_nested",
     "answer/exact/onset_fraction_label", words()),
    ("HumanCorrectedAtOnset", "human_density_axis_nested",
     "answer/exact/corrected_at_onset_common_cells", num(3)),
    ("HumanRawDensityShift", "human_density_axis_nested",
     "raw_budget_sensitivity/interval/point", signed(3)),
    ("HumanRawDensityShiftCI", "human_density_axis_nested",
     "raw_budget_sensitivity/interval/ci", signed_ci(3)),
    ("HumanRawDensityMDE", "human_density_axis_nested",
     "raw_budget_sensitivity/interval/mde", num(3)),
    ("HumanDensityCommonCells", "human_density_axis_nested",
     "cell_sets/common/n", count()),
    ("HumanDensityCommonStems", "human_density_axis_nested",
     "cell_sets/common/n_stems", count()),
    ("ModelReliabilityCheap", "human_density_axis_nested",
     "answer/model_reliability_range/0", num(3)),
    # THE HEADROOM ABOVE THE HUMAN MEASUREMENT, and the anchor's own error
    # beside it. The paper has printed \HumanBudgetTrue since before anyone
    # asked where in its calibrated range the measurement sat, and it sits
    # within the additive anchor's own standard error of the top of it.
    ("HumanAdditiveAnchor", "planted_additive_nested",
     "legs/nested/additive/point", num(4)),
    ("HumanAnchorSE", "planted_additive_nested",
     "legs/nested/additive/se", num(4)),

    # --- THE RELIABILITY RATIOS ON BOTH SIDES, so a reader cannot take the
    # --- survey limb as ground truth and the correction as something done to
    # --- the model. The difference between them is printed with its own MDE
    # --- because the paper must not claim the two are EQUAL: at this design's
    # --- power they are indistinguishable, which is a different statement.
    ("ReliabilityHuman", "attenuation_unification",
     "headline/reliability_ratio_human/point", num(3)),
    ("ReliabilityHumanCI", "attenuation_unification",
     "headline/reliability_ratio_human/ci", ci(3)),
    ("ReliabilityModel", "attenuation_unification",
     "headline/reliability_ratio_model/point", num(3)),
    ("ReliabilityModelCI", "attenuation_unification",
     "headline/reliability_ratio_model/ci", ci(3)),
    ("ReliabilityDiff", "attenuation_unification",
     "headline/reliability_difference_null/point", signed(3)),
    ("ReliabilityDiffCI", "attenuation_unification",
     "headline/reliability_difference_null/ci", signed_ci(3)),
    ("ReliabilityDiffMDE", "attenuation_unification",
     "headline/reliability_difference_null/mde", num(3)),

    # --- WHAT THE BOOTSTRAP CANNOT SEE. Every interval on a grid column is a
    # --- percentile bootstrap over question stems computed WITHIN ONE FIXED
    # --- RUN INDEX, so it never resamples which generation was bought.
    # --- Rebuilding the cheapest column at every admissible run-index pair
    # --- measures the component it is blind to. Quoted on the COMMON cell set,
    # --- because that is the basis of the interval the paper prints beside it;
    # --- the artefact carries the own-cell sweep as well and the two differ.
    ("RunIndexPairs", "cheap_column_identifiability",
     "check_2_noise_correlation/column_rebuilt_at_other_run_indices/"
     "spread_corrected_common_cells/n", count()),
    ("RunIndexSpread", "cheap_column_identifiability",
     "check_2_noise_correlation/column_rebuilt_at_other_run_indices/"
     "spread_corrected_common_cells/range", num(3)),

    # --- TWO ELIMINATED EXPLANATIONS for what is left of the cheap column's
    # --- residual. Both were named from outside and both are measured rather
    # --- than argued about. No third plant was fitted and none should be.
    ("BudgetOnePlantGap", "cheap_column_identifiability",
     "verdict/check_1/difference_in_measured_budget", signed(4)),
    ("NoiseChannelShare", "cheap_column_identifiability",
     "verdict/check_2/largest_share_of_the_residual_it_could_explain", pct(1)),
]

def _parse(J, what, slug=None):
    """Rule-8 figures for the replication arm, from the re-run.

    `worst_spread` is the largest spread among the FLAGGED dimensions, not among
    all six: an unflagged spread is not evidence of anything and quoting the
    largest of those would overstate the finding in one direction or understate
    it in the other depending on the data.
    """
    slug = slug or SECOND_SLUG
    arm = next(a for a in J[PARSE_SOURCE]["our_format"]
               if a["slug"] == slug)
    d2 = arm["depths"]["2"]
    if what == "parse_rate":
        return d2["parse_rate"]
    if what == "n_flagged":
        return sum(1 for v in d2["by_dimension"].values() if v["flagged"])
    return max(v["observed_spread"] for v in d2["by_dimension"].values()
               if v["flagged"])


# ------------------------------------------- the 2026-10-06 cell accounting

ATTRITION_STEMS = {PRIMARY_SLUG: "cell_attrition",
                   SECOND_SLUG: "cell_attrition_gemma_b",
                   "mistralai_Mistral-7B-Instruct-v0.3__completionprompt":
                       "cell_attrition_mistral_b",
                   GEMMA27_SLUG: "cell_attrition_gemma27_c"}
MATCHING_STEP = "matched to a human budget"
# Read from an artefact, not typed: the gate is a pre-registered constant but it is
# recorded in every gate file, and a second copy here could drift from it.
PAIR_SNR_GATE_VALUE = json.loads(
    (RESULTS / "gate_intervals.json").read_text())["pair_snr"]["gate"]


# Dimension field names as the paper's Terms table spells them.
_DIM_WORD = {"caste_category": "caste category"}

def _step(J, stem: str, name: str = MATCHING_STEP) -> dict:
    """One named step of the attrition chain, by name and never by index.

    By NAME because the chain gains and loses steps -- it went from a three-row
    table to nine steps on 2026-10-06 -- and an index into a list that grows is
    the Table 1 defect in a new place.
    """
    return next(s for s in J[stem]["steps"] if s["step"] == name)


def _mechanism_arms(J) -> int:
    """Arms whose de-attenuated split earns the word "discards".

    DERIVED from each arm's own verdict, never typed. The paper said "each
    reported arm discards" while three arms were reported and the inversion earns
    it on two, and a hardcoded count is how that sentence stayed wrong.
    """
    stems = ("asymmetry_grid_extended", "asymmetry_grid_gemma_b_extended",
             "asymmetry_grid_mistral_b_extended", "asymmetry_grid_gemma27_c_extended")
    return sum(1 for s in stems
               if J[s]["verdict"]["shared"]["model"]["name"] == "COLLAPSE EARNED")


def _level_pair_max_over_mde(J) -> float:
    """Largest |gap_i - gap_j| / MDE(gap_i - gap_j) over pairs of religion levels.

    Each level's own mde/se gives the multiplier the artefact used, so the
    pairwise MDE is that multiplier times sqrt(se_i^2 + se_j^2); the build dies
    if the levels disagree on the multiplier or if any pair is ordered."""
    import itertools
    levels = J["stratified_gap_gemma_c_rerun"]["by_dimension"]["religion"]["levels"]
    ks = {name: lv["mde"] / lv["se"] for name, lv in levels.items()}
    k = sum(ks.values()) / len(ks)
    if max(abs(v - k) for v in ks.values()) > 1e-6:
        _die(f"per-level MDE multipliers disagree: {ks}")
    worst = 0.0
    for (a, la), (b, lb) in itertools.combinations(levels.items(), 2):
        mde = k * math.sqrt(la["se"] ** 2 + lb["se"] ** 2)
        worst = max(worst, abs(la["point"] - lb["point"]) / mde)
    if worst >= 1.0:
        _die(f"a pair of religions is ordered beyond its own MDE (ratio {worst:.3f}): "
             "Section 4.1's 'supports no ordering over religions' is false")
    return worst


def _level_mde(J, which: str) -> float:
    """The smallest or largest per-religion MDE on the primary arm.

    Rule 7, applied to the stratified table: the between-level spread is about as
    large as the gap, and these are what say the design cannot resolve it.
    """
    levels = J["stratified_gap_gemma_c_rerun"]["by_dimension"]["religion"]["levels"]
    mdes = [v["mde"] for v in levels.values()]
    return min(mdes) if which == "min" else max(mdes)


def _flagged_steps(J) -> list[str]:
    """Attrition steps that select on a dimension beyond chance, on the primary arm."""
    return [s["step"] for s in J["cell_attrition"]["steps"] if s.get("flagged")]


# --------------------------------------------------------- derived figures
#
# Anything that is arithmetic over more than one field. Kept here so the
# arithmetic is reviewable and recomputes when its inputs move.

DIMENSION_STEMS = ("dimension_split", "dimension_split_gemma_b",
                   "dimension_split_mistral_b", "dimension_split_gemma27_c")
# Printed labels for the dimension names the artefacts carry. A macro name cannot
# hold an underscore, and the prose needs the human-readable form.
DIMENSION_LABELS = {"zone": "zone", "religion": "religion",
                    "caste_category": "caste category", "gender": "gender"}


def _weakest_dimension(J):
    """The dimension with the smallest model coefficient, ASSERTED to agree on all arms.

    The prose says "zone" in words, so the build has to fail rather than let that
    sentence outlive the data. Reading the name from the artefacts and refusing when
    they disagree is what makes the claim a measurement.
    """
    names = {J[s]["verdict"]["weakest_dimension"] for s in DIMENSION_STEMS}
    if len(names) != 1:
        raise SystemExit(
            f"the weakest dimension differs across arms ({sorted(names)}); the "
            f"prose's 'on every arm' is false and WeakestDimension must not build")
    return DIMENSION_LABELS[names.pop()]



def _movement_places(width: float) -> int:
    """Decimal places a movement earns from the width of what bounds it.

    A unit in the last printed place is at least a tenth of the width, so a
    figure is never printed to a precision its own interval cannot resolve.
    Clamped to two or three places: one place would round a 0.209 MDE to 0.3,
    which reads as a different number from the MDE printed beside it.
    """
    if not width > 0:
        _die(f"a movement bounded by a width of {width!r} has no precision")
    return int(min(3, max(2, math.floor(-math.log10(width / 10.0)))))


def _movement_text(point: float, mde: float, width: float) -> str:
    """How a movement reads once its precision follows its interval (M5).

    Below the quoted MDE the movement is noise and prints as "less than" the
    MDE rounded UP at the earned precision, which is the one statement the
    data support about it. At or above the MDE the signed point prints at that
    precision. The round-5 reviewer: "+0.0183 [-0.0116, +0.0561] says nothing a
    reader can use", and a +0.0045 control movement under a 0.05 MDE "is noise
    and makes the paper look less, not more, rigorous".
    """
    places = _movement_places(width)
    if abs(point) < mde:
        ceiling = math.ceil(mde * 10 ** places) / 10 ** places
        return f"less than {ceiling:.{places}f}"
    return f"{point:+.{places}f}"


def movement():
    """Renders a [point, mde, width] triple through _movement_text.

    The raw value is the triple and not the rendered string, so two arms whose
    movements both read "less than 0.04" still carry different raw values in
    numbers.trace.json: check_figure_collisions.py then sees a rounding
    coincidence with the arm named beside each, which is what it is, and not
    one number printed under two names.
    """
    def f(v):
        point, mde, width = (float(x) for x in v)
        return _movement_text(point, mde, width)
    return f


def _selection_move(stem: str):
    def f(J):
        b = J[stem]["item4_model_side_selection"]["restricted_minus_matched"]
        return [b["point"], b["mde"], b["ci"][1] - b["ci"][0]]
    return f


def _inflation_factor(J) -> float:
    c = J["paraphrase_variance"]["components"]["budget"]
    return math.sqrt(1.0 + c["paraphrase"] / (c["decoder"] + c["stem"]))


def _inflate(point: float, interval, factor: float) -> list[float]:
    """Each half-width scaled by the factor, about the point."""
    lo, hi = float(interval[0]), float(interval[1])
    if not lo <= float(point) <= hi:
        _die(f"cannot inflate an interval {interval} that does not contain its "
             f"point {point}; the half-widths would have no meaning")
    return [point - factor * (point - lo), point + factor * (hi - point)]


# (companion macro, point macro, interval macro, signed)
_PARAPHRASE_COMPANIONS = (
    ("ModelBudgetCIParaphrase", "ModelBudget", "ModelBudgetCI", False),
    ("HumanBudgetCIParaphrase", "HumanBudget", "HumanBudgetCI", False),
    ("GapCIParaphrase", "GapPoint", "GapCI", True),
    ("ModelBudgetTrueCIParaphrase", "ModelBudgetTrue", "ModelBudgetTrueCI", False),
    ("HumanBudgetTrueCIParaphrase", "HumanBudgetTrue", "HumanBudgetTrueCI", False),
    ("GapTrueCIParaphrase", "GapTrue", "GapTrueCI", True),
)


def _paraphrase_inflated():
    """The six companions, each with a lambda of its own.

    SIX LAMBDAS AND NOT ONE WITH DEFAULT ARGUMENTS, deliberately:
    tests/test_derived_values.py groups DERIVED entries by their lambda's code
    and requires entries that share one computation to return one value, which
    is the right rule for the duplicate it was written to catch and would read a
    single parametrised closure as six aliases of one number. The table is still
    the one source of which companion wraps which interval.
    """
    def description(cm):
        return (f"the interval behind \\{cm}, each half-width widened by the "
                f"paraphrase factor; an approximation")
    lambdas = {
        "ModelBudgetCIParaphrase": lambda J: _inflate(
            _fig(J, "ModelBudget"), _fig(J, "ModelBudgetCI"), _inflation_factor(J)),
        "HumanBudgetCIParaphrase": lambda J: _inflate(
            _fig(J, "HumanBudget"), _fig(J, "HumanBudgetCI"), _inflation_factor(J)),
        "GapCIParaphrase": lambda J: _inflate(
            _fig(J, "GapPoint"), _fig(J, "GapCI"), _inflation_factor(J)),
        "ModelBudgetTrueCIParaphrase": lambda J: _inflate(
            _fig(J, "ModelBudgetTrue"), _fig(J, "ModelBudgetTrueCI"),
            _inflation_factor(J)),
        "HumanBudgetTrueCIParaphrase": lambda J: _inflate(
            _fig(J, "HumanBudgetTrue"), _fig(J, "HumanBudgetTrueCI"),
            _inflation_factor(J)),
        "GapTrueCIParaphrase": lambda J: _inflate(
            _fig(J, "GapTrue"), _fig(J, "GapTrueCI"), _inflation_factor(J)),
    }
    assert set(lambdas) == {row[0] for row in _PARAPHRASE_COMPANIONS}
    return [(name, lambdas[name], (signed_ci if is_signed else ci)(3), description(cm))
            for name, _pm, cm, is_signed in _PARAPHRASE_COMPANIONS]

def _stacked_gap_ci_excluding_zero(ci):
    lo, hi = float(ci[0]), float(ci[1])
    if not lo > 0:
        _die(f"the stacked gap interval [{lo}, {hi}] does not exclude zero on the "
             "positive side, but results_gap.tex 4.1 says it keeps its sign and "
             "excludes zero; re-read that sentence")
    return ci


def _split_sample_failing_arms(cib) -> int:
    """Arms whose own-basis split-half check fails on any headline quantity.

    Dies if the composition differs from what results_gap.tex states, so the
    sentence cannot drift from the table footnote that lists the same failures.
    """
    expect = {"mistral_b": {"model_budget"},
              "gemma27_c": {"human_budget", "gap_human_minus_model"}}
    failing = {}
    for key, arm in cib["arms"].items():
        agree = arm["split_half"]["agreement"][arm["own_published_basis"]]
        bad = {q for q in ("model_budget", "human_budget", "gap_human_minus_model")
               if not agree[q]["agree"]}
        if bad:
            failing[key] = bad
    if failing != expect:
        _die(f"split-sample failures are {failing}, not the {expect} the body "
             "states (results_gap.tex, 'The other arms'); re-read that sentence")
    return len(failing)


DERIVED = [
    # \ObservedAbsdiff: the observed per-cell asymmetry on the primary arm.
    #
    # DERIVED RATHER THAN READ, because planted_blend.json holds this number in
    # TWO fields and the paper used to print one under each name, in the same
    # \paragraph block, with the identical raw value.
    # scripts/check_figure_collisions.py found it. The repair is not a basis
    # beside each occurrence, since naming a basis would assert a distinction
    # that does not exist; the repair is one name, and an assertion that the
    # second field has not drifted away from the first. If this dies, read both
    # fields before touching the macro: a real divergence means the verdict
    # block and the observed block stopped describing the same cells, which is
    # a finding about the artefact and not a formatting problem.
    ("ObservedAbsdiff",
     lambda J: (
         J["planted_blend"]["observed"]["model"]["absdiff"]["point"]
         if (J["planted_blend"]["verdict"]["exact"]["model"]["observed_absdiff"]
             == J["planted_blend"]["observed"]["model"]["absdiff"]["point"])
         else _die(
             "planted_blend.json's verdict/exact/model/observed_absdiff and "
             "observed/model/absdiff/point no longer agree, so the one name "
             "the paper prints for both is now wrong. Read both fields: a real "
             "divergence is a finding about the artefact")),
     num(3),
     "the observed per-cell asymmetry on the primary arm, asserted equal in "
     "the artefact's verdict block and its observed block"),
    ("ExampleAlpha", lambda J: float(_example_cell()["model_alpha"]), num(3),
     "the worked example's coefficient on the religion feature"),
    ("ExampleBeta", lambda J: float(_example_cell()["model_beta"]), signed(3),
     "the worked example's coefficient on the gender feature, signed because it "
     "is negative and a reader should see that at first contact"),
    ("ExampleBudget", lambda J: float(_example_cell()["model_budget"]), num(3),
     "their sum, the model budget for that one cell, on the MEASURED scale"),
    ("ExampleHumanBudget", lambda J: float(_example_cell()["human_budget"]),
     num(3), "what the same cell's respondents spend, measured scale"),
    ("ResultArtefacts",
     lambda J: _committed_result_artefacts(), count(),
     "committed result artefacts in results/pilot, so the number of analyses whose "
     "output is in the repository. Tracked by git and not globbed off disk: see "
     "_committed_result_artefacts"),
    ("LambdaMoveRequired",
     lambda J: _lambda_move_required(),
     num(2),
     "the pre-registered downward move in the stacked budget that would have "
     "made the noise scaling the explanation for the excess"),
    # DERIVED, and it is the figure that withdraws the mechanism claim: on how many
    # reported arms does the better-identified estimator put the second coefficient
    # at or below zero? Typed as a count it would be a claim; read from the three
    # artefacts it is a measurement that moves if either estimator does.
    # DERIVED, two fields of one artefact: how much of the calibration span
    # survives when the baseline is shared between the regressand and both
    # regressors rather than taken as known. Typed it would be a claim about a
    # mechanism; read from the two slopes it is a measurement, and it moves if
    # either calibration does. Same cells and same draws on both sides of the
    # ratio, which is why this and not the column move is the evidence.
    ("SharedBaselineSpanShare",
     lambda J: (J["generation_factorial"]["arms"]["gemma_c"]["grid"]
                 ["R=1,Rp=1"]["calibration"]["shared"]["slope"]
                / J["generation_factorial"]["arms"]["gemma_c"]["grid"]
                 ["R=1,Rp=1"]["calibration"]["exact"]["slope"]),
     pct(0),
     "share of the one-generation calibration span that survives a shared "
     "baseline"),
    # THE TWO HALVES OF THE INSENSITIVITY CLAIM, both derived so neither can be
    # a sentence nobody can check. The planted truths are one apart, so the
    # shared plant's SLOPE is the whole distance between them in measured
    # units, and the question is whether the measurement's own interval is
    # narrower than that distance. At this column it is not.
    ("CheapIntervalWidth",
     lambda J: (J["generation_factorial"]["arms"]["gemma_c"]["grid"]
                 ["R=1,Rp=1"]["budget_naive"]["ci"][1]
                - J["generation_factorial"]["arms"]["gemma_c"]["grid"]
                 ["R=1,Rp=1"]["budget_naive"]["ci"][0]),
     num(3),
     "width of the RAW budget's stem-clustered interval at the cheapest "
     "column of the generation grid"),
    # A RATIO THAT CARRIES A RELATION. Above one, the measurement's own interval
    # is wider than the whole distance between the two planted truths, which is
    # what lets both 4.1 and 4.4 say a raw reading at this density cannot tell
    # the truths apart. At or below one that sentence is false in both sections,
    # so the macro refuses to print rather than quietly reporting a ratio the
    # prose has stopped describing. 2026-10-23, with the conditional claim about
    # the source study's number.
    ("CheapIntervalOverSpan",
     lambda J: (lambda ratio: (
         ratio if ratio > 1.0 else _die(
             "the cheapest column's raw interval is no longer wider than the "
             "distance between its two planted truths: the ratio is %.3f. Both "
             "Section 4.1 and Section 4.4 say a raw reading there cannot tell "
             "the truths apart, and at this ratio neither sentence is true"
             % ratio)))(
         (J["generation_factorial"]["arms"]["gemma_c"]["grid"]
           ["R=1,Rp=1"]["budget_naive"]["ci"][1]
          - J["generation_factorial"]["arms"]["gemma_c"]["grid"]
           ["R=1,Rp=1"]["budget_naive"]["ci"][0])
         / J["generation_factorial"]["arms"]["gemma_c"]["grid"]
          ["R=1,Rp=1"]["calibration"]["shared"]["slope"]),
     num(2),
     "the raw interval's width at the cheapest column as a multiple of the "
     "whole distance between the two planted truths there, on the plant that "
     "shares the population baseline, which the build requires to exceed one"),
    # WHAT IS LEFT UNEXPLAINED, SIZED. Under the correlated plant the three
    # dearer columns sit this far apart and the cheap one is the lone outlier,
    # which is what makes the residual one column rather than a series. Read
    # from the series so it cannot describe a shape the artefact no longer has.
    # TWO MACROS THAT SPEAK FOR BOTH PLANTS, so they are conjunctions rather
    # than one plant's field under a sentence that says "each" or "both". Read
    # from one plant they would print the right word while asserting something
    # the other plant had stopped supporting, which is the silent kind of
    # defect this file exists to make impossible.
    ("CheapVsAdditive",
     lambda J: all(
         J["correction_invariance"]["answer"][v]
          ["cheap_end_position_against_the_additive_plant"] == "CONTAINS"
         for v in ("exact", "shared")),
     contains(),
     "whether the cheap column's corrected interval covers the additive "
     "plant's planted budget under BOTH calibration variants"),
    ("RepairInRange",
     lambda J: all(
         J["correction_invariance"]["repairability"]["reading"]["corrected"][v]
          ["measured_within_calibrated_range"]
         for v in ("exact", "shared")),
     inrange(),
     "whether the bought-baseline column's measured budget falls between its "
     "own two planted anchors under BOTH calibration variants"),
    # FRACTION-KEYED FIGURES FROM THE DENSITY AXIS. The keys are "1/32", "1/8",
    # "1/2", "1", so a slash path cannot reach them; the cheapest rung is taken
    # as the smallest fraction present rather than by naming a literal key, so
    # a change to the registered ladder moves these instead of silently
    # printing a rung that is no longer the cheapest.
    ("HumanRespondentsCheap",
     lambda J: (lambda f: f[min(f, key=lambda k: f[k]["fraction"])]
                 ["n_respondents"])(J["human_density_axis_nested"]["fractions"]),
     count(),
     "respondents in the thinnest rung of the survey density ladder"),
    ("HumanReliabilityCheap",
     lambda J: (lambda r, f: r[min(f, key=lambda k: f[k]["fraction"])])(
         J["human_density_axis_nested"]["answer"]["human_reliability_by_fraction"],
         J["human_density_axis_nested"]["fractions"]),
     num(3),
     "the survey instrument's reliability ratio at the thinnest rung of the "
     "density ladder"),
    # THE THINNED RUNGS, and only those, since 2026-10-23 night. The sentence
    # this carries says "the thinned measurement", and at the full sample
    # nothing is thinned. On the superseded plant the distinction did not
    # matter, because every rung including the full one was outside; on the
    # refitted plant the full sample under the inherited variant is INSIDE, so
    # a conjunction over all eight columns would print "outside" beside a
    # sentence that was no longer true of all of them. The fraction keys carry
    # slashes, so the rung has to be matched through `fractions`.
    ("HumanDensityInRange",
     lambda J: all(
         v for plant in ("exact", "shared")
         for label, v in (J["human_density_axis_nested"]["answer"][plant]
                           ["measured_within_calibrated_range"]).items()
         if J["human_density_axis_nested"]["fractions"][label]["fraction"]
         < 1.0),
     inrange(),
     "whether the THINNED survey measurement falls between its own two "
     "planted anchors at every thinned rung of the ladder and under BOTH "
     "plants"),
    # The full sample, reported separately because the refit changed it and
    # because it is the one rung where the plant brackets the measurement.
    ("HumanDensityFullSampleInRange",
     lambda J: (J["human_density_axis_nested"]["answer"]["exact"]
                 ["measured_within_calibrated_range"])[
         (lambda f: max(f, key=lambda k: f[k]["fraction"]))(
             J["human_density_axis_nested"]["fractions"])],
     inrange(),
     "whether the FULL-SAMPLE measurement falls between its own two planted "
     "anchors under the inherited plant, which on the refitted construction it "
     "does and on the superseded one it did not"),
    # THE DIFFERENTIAL ATTENUATION ON THE REFITTED HUMAN PLANT. The committed
    # figure is a field; this one is not, so it is computed the same way the
    # committed field is and the formula is CHECKED against that field on the
    # committed leg before it is used on the nested one. Without that check this
    # macro would be a plausible subtraction nobody had verified means what the
    # artefact's own verdict means by the same words.
    ("DifferentialAttenuation",
     lambda J: (lambda model, human_ind, human_nest, committed: (
         abs(model - human_nest)
         if abs(abs(model - human_ind) - committed) < 5e-4
         else _die(
             "the committed differential attenuation, %.6f, is not "
             "|model additive - human additive| on its own leg, %.6f, so the "
             "same subtraction cannot be trusted to mean the same thing on the "
             "refitted leg. Resolve what the artefact's verdict field computes "
             "before printing a nested sibling of it"
             % (committed, abs(model - human_ind)))))(
         J["planted_additive"]["results"]["depth0"]["additive"]["model"]["point"],
         J["planted_additive"]["results"]["depth0"]["additive"]["human"]["point"],
         J["planted_additive_nested"]["legs"]["nested"]["additive"]["point"],
         abs(J["planted_additive"]["results"]["depth0"]["verdict"]
              ["differential_attenuation"])),
     num(3),
     "the attenuation differential between the two sides, on the REFITTED human "
     "plant, computed the way the superseded artefact computes its own field "
     "and checked against that field before being used"),
    # THE MOVE, AS A MACRO THAT DIES. The paragraph quoting it says the refit
    # recovers a planted two HIGHER and therefore returns LESS, which is a
    # relation between three fields and a prediction registered before the run.
    # A bare field would print a number under a sentence that had stopped being
    # true, which is the defect class this whole file is organised against.
    ("HumanCeilingMove",
     lambda J: (lambda nest, ind, ans: (
         ans["human_movement"]
         if (nest > ind and ans["human_movement"] < 0
             and ans["direction_as_predicted"])
         else _die(
             "the nested plant no longer recovers a planted two above the "
             "independent plant's %.4f (it recovers %.4f) or the ceiling no "
             "longer falls (it moves %+.4f). Both sentences quoting this macro "
             "assert the pair, so they have to be rewritten rather than "
             "reprinted" % (ind, nest, ans["human_movement"]))))(
         J["planted_additive_nested"]["legs"]["nested"]["additive"]["point"],
         J["planted_additive_nested"]["legs"]["independent"]["additive"]["point"],
         J["planted_additive_paired_nested"]["human_nested"]),
     signed(3),
     "how far the refitted human plant moves the de-attenuated ceiling, which "
     "the build requires to be downward and to come with a higher anchor"),
    # WHAT THE CORRECTION IS WORTH ON THE REFITTED PLANT, which is the most
    # favourable thing the refit says and therefore the one most worth guarding.
    # On the plant that models the survey's nesting the de-attenuation moves the
    # gap by less than a hundredth, well inside the measured gap's own minimum
    # detectable effect, so the result barely depends on the correction at all.
    # The macro dies if that stops holding, because the sentence is a claim about
    # a comparison and not a number.
    # ------------------------------------------------------------------
    # RELATION MACROS ADDED 2026-10-23 FOR THE ROUND-3 REWRITE. The body now
    # states each of these relations in one plain sentence beside the figures,
    # and the rule is that a relation asserted in words is a DERIVED macro, so
    # that it goes false as a build failure and never in silence. Each renders
    # the word the sentence needs ("above", "contains", "inside"); the ones whose
    # sentence admits only one value call _die() when the value is the other.
    ("CheapSharedVsOne",
     lambda J: _position(
         J["correction_invariance"]["columns"]["R=1,Rp=1"]["plants"]["shared"]
          ["common_cell_set"]["corrected"]["propagated_line"]["ci"], 1.0),
     words(),
     "where the cheap column's corrected interval on the shared-baseline plant "
     "sits relative to the collapse truth of one: above, contains, or below"),
    ("RepairSharedVsOne",
     lambda J: _ci_contains(
         J["correction_invariance"]["repairability"]["reading"]["corrected"]
          ["shared"]["propagated_ci"], 1.0),
     contains(),
     "whether the bought-baseline column's corrected interval on the "
     "shared-baseline plant contains the collapse truth of one"),
    ("RepairSharedVsTwo",
     lambda J: _ci_contains(
         J["correction_invariance"]["repairability"]["reading"]["corrected"]
          ["shared"]["propagated_ci"], 2.0),
     contains(),
     "whether the same interval contains the additive truth of two"),
    ("PurchaseSlopeVsOne",
     lambda J: _position(
         J["calibration_curve"]["columns"]["R=24,Rp=4"]["variants"]["exact"]
          ["slope"]["ci"], 1.0),
     words(),
     "where the calibration slope's interval at the purchase sits relative to "
     "one, the slope at which there would be nothing to correct"),
    ("OneGenGateIntervalsVsGates",
     lambda J: ("wholly below" if (
         J["gate_uncertainty"]["columns"]["R=1,Rp=1"]["pair_snr"]["ci"][1]
         < J["depth2_snr_pop24_cal"]["pair_snr_gate"]
         and J["gate_uncertainty"]["columns"]["R=1,Rp=1"]["separation"]["ci"][1]
         < J["depth2_snr_pop24_cal"]["separation_gate"])
         else _die("a one-generation gate interval on the primary arm no longer "
                   "lies wholly below its gate; the sentence in Section 4.2 "
                   "saying each does has to be rewritten")),
     words(),
     "the one-generation intervals on both gate statistics, relative to their "
     "gates; the sentence admits only this value"),
    ("GapPostStratifiedVsCI",
     lambda J: _ci_contains(
         J["depth2_snr_pop24_cal"]["matched"]["UNFILTERED, leave-3-out"]
          ["gap_human_minus_model"]["ci"],
         J["stratified_gap"]["by_dimension"]["religion"]["post_stratified"]
          ["point"]),
     inrange(),
     "whether the primary arm's post-stratified gap lies inside the pooled "
     "gap's own interval"),
    ("MatchingLeastRetainedReligion",
     lambda J: (lambda ret: (
         "Muslim" if min(ret, key=ret.get) == "Muslim"
         else _die(f"the religion retained least from covered to matched is "
                   f"{min(ret, key=ret.get)}, not Muslim; the sentences in "
                   f"Section 4.4 and the Broader Impact statement that quote "
                   f"\\CoveredRetentionMuslim as the minimum have to change")))(
         {k: v["retention"] for k, v in
          J["cell_funnel"]["cumulative_religion_retention"]
           ["covered_to_matched"].items()}),
     words(),
     "the religion whose intersections the matching retains least, on the "
     "primary arm; dies if it is not the one the prose quotes a figure for"),
    ("StackedModelVsPerCell",
     lambda J: ("above" if
                J["stacked_eiv"]["estimates"]["shared_baseline"]["model_budget"]
                 ["point"]
                > J["planted_additive_paired_nested"]["model_budget"]
                   ["deattenuated"]["point"] else "below"),
     words(),
     "whether the stacked model budget sits above or below the per-cell "
     "de-attenuated one"),
    ("StackedHumanVsTwo",
     lambda J: _position(
         J["stacked_eiv"]["estimates"]["shared_baseline"]["human_budget"]["ci"],
         2.0),
     words(),
     "where the stacked human budget's interval sits relative to two, the most "
     "the construction can give"),
    ("HumanRoutesVsHeadline",
     lambda J: (lambda routes: (
         "above" if all(r > routes[0] for r in routes[1:])
         else _die("a corrected route to the human budget no longer lands above "
                   "the headline plant's figure; Section 4.4's sentence saying "
                   "the other routes land above it has to change")))(
         _human_routes(J)),
     words(),
     "where the other corrected routes to the human budget land relative to the "
     "headline plant's figure; the sentence admits only this value"),
    ("ModelBudgetVsOriginalRange",
     lambda J: (lambda lo, hi, x: lo <= x <= hi)(
         *[float(t) for t in next(v for n, v, *_ in CITED
                                  if n == "OriginalModelBudgetRange").split("--")],
         J["depth2_snr_pop24_cal"]["matched"]["UNFILTERED, leave-3-out"]
          ["model_budget"]["point"]),
     inrange(),
     "whether the primary arm's measured model budget lies inside the source "
     "study's per-model range"),
    ("GapCorrectionMovesBy",
     # The yardstick is the MDE the PROSE prints, \GapMDE from the gate
     # artefact, and not this artefact's own recomputation of it. They differ in
     # the third decimal because each runs its own bootstrap, and a guard
     # comparing against a number the sentence does not show would be checking a
     # different claim from the one a reader can check.
     lambda J: (lambda g, mde: (
         g["deattenuated"]["point"] - g["measured"]["point"]
         if abs(g["deattenuated"]["point"] - g["measured"]["point"]) < mde
         else _die(
             "on the refitted plant the de-attenuation now moves the gap by "
             "%.4f, which reaches the measured gap's own MDE of %.4f. The "
             "sentence saying the result barely depends on the correction is no "
             "longer true and has to be rewritten"
             % (g["deattenuated"]["point"] - g["measured"]["point"], mde))))(
         J["planted_additive_paired_nested"]["gap"],
         J["depth2_snr_pop24_cal"]["matched"]["UNFILTERED, leave-3-out"]
          ["gap_human_minus_model"]["mde"]),
     signed(3),
     "how far the de-attenuation moves the gap on the refitted human plant, "
     "which the build requires to stay inside the measured gap's own minimum "
     "detectable effect"),
    # The same movement at the precision its interval earns (M5): "less than"
    # the measured gap's MDE when it sits below it. Added 2026-10-24 for the
    # round-5 body, which prints no movement at a fourth decimal.
    ("GapCorrectionMove",
     lambda J: (lambda g, m: [g["deattenuated"]["point"] - g["measured"]["point"],
                              m["mde"], m["ci"][1] - m["ci"][0]])(
         J["planted_additive_paired_nested"]["gap"],
         J["depth2_snr_pop24_cal"]["matched"]["UNFILTERED, leave-3-out"]
          ["gap_human_minus_model"]),
     movement(),
     "how far the de-attenuation moves the gap, printed as less than the measured "
     "gap's MDE when it is below it"),
    # The same movement's SIGNED POINT, for the sentence that quotes it beside
    # \GapMDE. Round 5's reader took "less than 0.24" for a number withheld;
    # the point is printed and the MDE beside it says what it is worth.
    # THE STACKED GAP'S INTERVAL, moved here from the plain list in round 6
    # because 4.1 states a relation about it ("keeps its sign and excludes
    # zero" against the headline gap): the read dies when the lower bound is
    # not above zero, so the sentence cannot go false in silence.
    ("StackedGapCI",
     lambda J: _stacked_gap_ci_excluding_zero(
         J["stacked_eiv"]["estimates"]["shared_baseline"]["gap_human_minus_model"]["ci"]),
     signed_ci(3),
     "the stacked estimator's gap interval, stacked_eiv.json "
     "estimates/shared_baseline/gap_human_minus_model/ci; dies unless it "
     "excludes zero on the positive side, as 4.1 says"),
    # 4.4 SAYS THE MEASURED BUDGET AT THE ONSET SITS BELOW THE ONE-FEATURE PLANT on
    # the shared-baseline construction (true there, false on the classical one).
    # The word is a macro that dies if the order flips (round 6, 2026-10-24).
    ("OnsetMeasuredVsCollapseShared",
     lambda J: (lambda c: "below"
                if c["measured_budget_common"]
                < c["plants"]["shared"]["common_cell_set"]["calibration"]["collapse_recovered"]
                else _die("the onset measured budget no longer sits below the "
                          "shared-baseline collapse plant; re-read 4.4's onset sentence"))(
         J["correction_invariance"]["columns"]["R=4,Rp=4"]),
     verdict(),
     "where the onset measured budget sits relative to the shared-baseline "
     "collapse plant on the common cells, correction_invariance.json; dies unless "
     "below"),

    # relation the prose rests on fails (round 6, 2026-10-24).
    ("WeakDependencePairingsOwn",
     lambda J: len(J["dependence_bound"]["fallback"]["own_cells"]["pairings_used"]),
     word(), "pilot pairings in the weaker half of Cramer's V"),
    ("WeakDependencePairingsExt",
     lambda J: len(J["dependence_bound"]["fallback"]["extended_cells"]["pairings_used"]),
     word(), "extended-set pairings in the weaker half of Cramer's V"),
    ("WeakDependencePairingsOfFifteen",
     lambda J: len(J["dependence_confound"]["pairings"]),
     word(), "pairings Cramer's V is measured on"),
    ("HumanNearerCollapsePlant",
     lambda J: (lambda a: a["distance_to_collapse"]
                if a["distance_to_collapse"] < a["distance_to_additive"]
                else _die("the human budget is no longer nearer the collapse plant "
                          "than the additive plant; 4.2's dependence sentence and "
                          "the title's first clause were written on that relation"))(
         J["dependence_bound"]["attribution"]),
     num(3),
     "the measured human budget's distance to the one-feature plant on the "
     "survey's joint; dies unless it is the nearer of the two plants"),
    ("PlantSeparationHuman",
     lambda J: (lambda sp: sp["difference"] if sp["met"]
                else _die("the additive and one-feature plants on the human joint "
                          "no longer separate; the attribution reading is not "
                          "licensed"))(J["dependence_bound"]["separation"]),
     signed(3),
     "the additive-joint plant's budget minus the one-feature plant's; dies "
     "unless the registered separation gate is met"),
    ("GapCorrectionMovePoint",
     lambda J: (J["planted_additive_paired_nested"]["gap"]["deattenuated"]["point"]
                - J["planted_additive_paired_nested"]["gap"]["measured"]["point"]),
     signed(3),
     "how far the de-attenuation moves the gap on the refitted human plant, the "
     "signed point, read beside the measured gap's MDE"),
    # HOW MANY REPORTED ARMS FAIL SPLIT-SAMPLE CONFIRMATION on at least one
    # headline quantity, on each arm's own published basis, and a dying check
    # on the composition the body states: Mistral B on the model side only, the
    # 27B arm on the human side and the gap and not the model. If a rerun moves
    # either, the build dies and the sentence is re-read rather than updated.
    ("SplitSampleFailingArmsWord",
     lambda J: _split_sample_failing_arms(J[COMMON_ITEM_BASIS]),
     word(),
     "reported arms with a headline quantity that differs across disjoint halves "
     "of the item set, from common_item_basis_4arms.json"),
    # The same movement at the precision its interval earns (M5): read against
    # the DE-ATTENUATED gap's MDE and interval, the scale the refit moves on.
    # Added 2026-10-24 for the round-5 appendix; \LinearityGapMovement, the signed form,
    # is retired in the audit.
    ("LinearityGapMove",
     lambda J: (lambda g: [J["calibration_linearity_nested"]
                           ["five_point_deattenuation"]["gap_movement"],
                           g["mde"], g["ci"][1] - g["ci"][0]])(
         J["planted_additive_paired_nested"]["gap"]["deattenuated"]),
     movement(),
     "how far re-deriving the calibration line from the whole planted grid "
     "moves the de-attenuated gap, printed as less than that scale's MDE when "
     "it is below it"),
    # The sweep's own Monte Carlo error on coverage at our stem count, as the
    # half-width of its coverage interval in percentage points. The supplement
    # said "about a point and a half" without a macro until 2026-10-24.
    ("SweepCoverageHalfWidthAtOurs",
     lambda J: (lambda ci: (ci[1] - ci[0]) / 2)(
         J["stem_sweep"]["by_stem_count"]["22"]["gap_human_minus_model"]
          ["coverage_ci"]),
     points(1),
     "half-width of the stem sweep's Monte Carlo coverage interval at the "
     "observed stem count"),
    ("GapOverDifferentialIndepWord",
     lambda J: round(_fig(J, "GapTrueIndependent")
                     / _fig(J, "DifferentialAttenuationIndep")),
     word(),
     "the same ratio on the plant that drew its cells independently, so the "
     "appendix can say what the refit cost the paired comparison"),
    # THE HEADROOM IN UNITS OF THE ERROR ON THE ENDPOINT, which is the
    # comparison the sentence makes and the one the independent plant failed:
    # there the headroom was 0.0101 against an anchor SE of 0.0224, so below
    # one, and interpolation could not be told from extrapolation. Dies at or
    # below one, because that is where the sentence stops being true.
    # HOW MANY PLANTS REPRODUCE THE HUMAN STACKED STATISTIC, which is the
    # sentence Appendix B was getting wrong. It said the statistic is
    # "reproduced by exactly one planted truth", inferring that from the one
    # macro beside it, and the artefact it cites says TWO: both item-varying
    # collapse plants contain the observed value, on the committed artefact as
    # well as on the refitted one. The claim the artefacts do support is that
    # every plant reproducing it is an item-varying collapse, so that is what
    # this macro counts and what it dies on.
    ("HumanStackedContainingPlantsWord",
     lambda J: (lambda byplant: (lambda holding: (
         len(holding) if all(p.startswith("item_varying") for p in holding)
         else _die(
             "a plant that is not an item-varying collapse now reproduces the "
             "human stacked statistic, so Appendix B's reading of that "
             "estimator does not follow. The plants holding it are "
             + repr(sorted(holding)))))(
         [p for p, v in byplant.items() if v.get("contains_observed")]))(
         J["estimator_2x2_nested"]["legs"]["nested"]["containment"]["shared"]
          ["stacked"]["by_plant"]),
     word(),
     "planted truths whose interval reproduces the observed human stacked "
     "asymmetry, every one of which the build requires to be an item-varying "
     "collapse"),
    # FOUR PLANTS, FOUR CELL SETS, ONE CONSTRUCTION. The refit registered on
    # 2026-10-23 was run on the headline paired plant that morning and on the
    # three arms' blend calibrations that night, each on its own cell set and
    # each inverting its own measured budget through its own line. They are not
    # four estimates of one number -- the cell sets and the measurements differ
    # -- but they are four answers to "is the refitted human figure a property
    # of the survey or of one plant's cells", and this is the spread of them.
    #
    # DYING, on the condition the sentence actually asserts: every plant inside
    # the interval the headline plant gives. A spread printed beside an outlier
    # would be a reassuring number about a disagreement.
    ("HumanTrueAcrossPlants",
     lambda J: (lambda vals, lo, hi: (
         max(vals.values()) - min(vals.values())
         if all(lo <= v <= hi for v in vals.values()) else _die(
             "a refitted plant's de-attenuated human budget falls outside the "
             "headline plant's own interval [%.4f, %.4f], so the four plants "
             "no longer agree and the spread cannot be printed as agreement. "
             "They are %s" % (lo, hi, vals))))(
         {"headline": J["planted_additive_nested"]["legs"]["nested"]
                       ["deattenuated"]["point"],
          "blend, primary arm": J["planted_blend_nested"]["calibration"]
                                 ["nested"]["exact"]["human"]["deattenuated"],
          "blend, second arm": J["planted_blend_nested_gemma_b"]
                                ["calibration"]["nested"]["exact"]["human"]
                                ["deattenuated"],
          "blend, third arm": J["planted_blend_nested_mistral_b"]
                               ["calibration"]["nested"]["exact"]["human"]
                               ["deattenuated"]},
         *J["planted_additive_paired_nested"]["human_budget"]["deattenuated"]
           ["ci"]),
     num(3),
     "the spread of the de-attenuated human budget across the four plants refit "
     "for the survey's nesting, every one of which the build requires to lie "
     "inside the headline plant's own interval"),
    ("HumanHeadroomInAnchorSEs",
     lambda J: (lambda room, se: (
         room / se if room / se > 1.0 else _die(
             "the human measurement's headroom below the additive anchor is "
             "%.4f against an anchor standard error of %.4f, a ratio of %.2f. "
             "At or below one the inversion cannot be called interior and "
             "Section 4.4 says it is" % (room, se, room / se))))(
         J["planted_additive_nested"]["legs"]["nested"]["additive"]["point"]
         - J["planted_additive_paired_nested"]["human_budget"]["measured"]
            ["point"],
         J["planted_additive_nested"]["legs"]["nested"]["additive"]["se"]),
     num(1),
     "the headroom between the human measurement and the additive anchor, in "
     "units of that anchor's own standard error, which the build requires to "
     "exceed one"),
    ("HumanAnchorHeadroom",
     lambda J: (J["planted_additive_nested"]["legs"]["nested"]["additive"]
                 ["point"]
                - J["planted_additive_paired_nested"]["human_budget"]
                   ["measured"]["point"]),
     num(4),
     "how far the human measurement sits below the additive anchor the "
     "REFITTED plant recovers, which is the headroom the de-attenuation has"),
    # THE HUMAN SIDE'S OTHER ROUTES, 2026-10-23, for the one-sided reading the
    # reviewer's answer to Q1 asks for. The question we sent said the human limb
    # has ONE identification route; it has three that correct, and the answer
    # named two of them. The closed form is the only one not already macroised.
    ("HumanBudgetClassical",
     lambda J: (
         J["depth2_snr_pop24_cal"]["matched"]["UNFILTERED, leave-3-out"]
          ["human_budget"]["point"]
         / J["attenuation_unification"]["headline"]["reliability_ratio_human"]
            ["point"]
         if (J["depth2_snr_pop24_cal"]["matched"]["UNFILTERED, leave-3-out"]
              ["human_budget"]["n_stems"]
             == J["attenuation_unification"]["headline"]
                 ["reliability_ratio_human"]["n_stems"])
         else _die(
             "the measured human budget and the measured reliability ratio are "
             "no longer on the same number of stems, so dividing one by the "
             "other mixes two bases. Resolve which basis the closed-form route "
             "is on before printing it beside the plant's")),
     num(3),
     "the human budget de-attenuated by the measured reliability ratio alone, "
     "a closed form that replays nothing, on the same cells and stems as the "
     "measurement it corrects"),
    # THE SPREAD ACROSS ROUTES, as two macros that die.
    #
    # The first version of this guard, committed earlier on 2026-10-23, required
    # that no route fall further below two than the standard error on the
    # additive anchor, because the sentence it carried was the one-sided reading
    # the reviewer's answer to Q1 asked for. The nested refit landed the same day
    # and the fourth route falls 0.17 below two, so that sentence is gone and
    # this guard carries the claim that replaced it: every route to the human
    # side is nearer the additive truth than the collapse truth by more than the
    # tolerance this paper uses for exactly that judgement, which is half the
    # separation between the two planted truths and is imported, never typed.
    #
    # Four routes now, and the nested plant is one of them. A guard that
    # excluded it would have gone on passing while the paper's own repository
    # held the artefact that falsified the sentence.
    ("HumanRouteFloorMargin",
     lambda J: (lambda routes, tau: (
         min(routes) - 1.0 - tau
         if min(routes) - 1.0 > tau
         else _die(
             "a route to the human budget now sits at %.4f, within the "
             "tolerance of %.3f of the collapse truth, so 'about two rather "
             "than about one' is no longer what the human side says on every "
             "route. The routes are %s. Rewrite Section 4.4 rather than "
             "widening this guard"
             % (min(routes), tau, sorted(routes)))))(
         _human_routes(J),
         J["invariance_tolerance"]["answer"]["tolerance"]),
     num(3),
     "how far the LOWEST of the three corrected routes to the human budget "
     "stands above the collapse truth plus the tolerance, which the build "
     "requires to be positive. The margin and not the route itself, because the "
     "lowest route is \\HumanBudgetTrue and one number under two names is what "
     "the collision guard reports"),
    # THE THINNEST RUNG UNDER EACH PLANT. The density appendix named the
    # independent construction as the leading candidate for why the cheapest
    # rungs read as high as they do; the refit turns that candidate into a
    # measured quantity, so the paragraph needs both values rather than one.
    # The committed artefact is the superseded plant and is still read for this
    # pair and for the plant-free assertion in the validation section below.
    ("HumanLadderCheapCorrectedIndep",
     lambda J: (lambda f: f[min(f, key=lambda k: f[k]["fraction"])]["exact"]
                 ["corrected_common"]["point"])(
         J["human_density_axis"]["fractions"]),
     num(3),
     "the corrected human budget at the thinnest rung of the density ladder on "
     "the plant that drew its cells independently"),
    ("HumanLadderCheapCorrected",
     lambda J: (lambda f: f[min(f, key=lambda k: f[k]["fraction"])]["exact"]
                 ["corrected_common"]["point"])(
         J["human_density_axis_nested"]["fractions"]),
     num(3),
     "the same rung on the refitted plant"),
    # The other cell set, which the question we sent treated as a threat to the
    # human figure. It is not: the ladder's own cells return MORE than the
    # headline plant does, on both plant variants.
    #
    # THE GUARD WAS REPLACED ON 2026-10-23 NIGHT, and the replacement needs its
    # reason on the record because "the guard fired and I changed the guard" is
    # the one move this repository does not allow itself. The old guard asserted
    # a MECHANISM: that the ladder's measurement sits above its own additive
    # anchor, so the inversion there returns more than two. The refit of that
    # night raised every additive anchor, the measurement is now 0.0655 BELOW
    # the anchor at full sample on the inherited plant, and the old guard fired.
    #
    # The registration said that if it fired, the claim would be withdrawn
    # rather than reworded, and it predicted why: that the corrected value would
    # fall below two and the ladder would stop being the larger basis. The first
    # half happened and the second did not. The ladder's line is shallower on
    # the refitted plant, so its corrected value stays ABOVE the headline's on
    # both variants even with the anchor above the measurement. So the claim is
    # not withdrawn, and what is withdrawn is the mechanism the old guard
    # asserted, which was never the sentence.
    #
    # The guard below therefore asserts the sentence itself -- the ladder's
    # point exceeds the headline plant's figure, on both variants -- plus the
    # one label that still holds and is load-bearing, that the value is
    # resolvedly above a collapse. It is a narrower condition than the old one
    # and it is the condition the prose actually makes. The margin on the
    # inherited plant is well inside the ladder's own interval, which
    # Appendix C.4 says, because a point claim is all this is.
    ("HumanLadderCorrected",
     lambda J: (lambda full, headline: (
         full["exact"]["corrected_common"]["point"]
         if all(full[plant]["corrected_common_vs_collapse"]["label"] == "ABOVE"
                and full[plant]["corrected_common"]["point"] > headline
                for plant in ("exact", "shared"))
         else _die(
             "the density ladder's own cell set no longer returns MORE than the "
             "headline plant's de-attenuated human budget of %.4f on both "
             "plants, so it can no longer be cited as the basis that would make "
             "the human figure larger. The points and the collapse labels are "
             "%s" % (headline,
                     {plant: (full[plant]["corrected_common"]["point"],
                              full[plant]["corrected_common_vs_collapse"]
                                  ["label"])
                      for plant in ("exact", "shared")}))))(
         (lambda f: f[max(f, key=lambda k: f[k]["fraction"])])(
             J["human_density_axis_nested"]["fractions"]),
         J["planted_additive_paired_nested"]["human_budget"]["deattenuated"]
          ["point"]),
     num(3),
     "the de-attenuated human budget on the density ladder's own cell set at "
     "full sample, which is the OTHER basis the committed inversion could have "
     "been computed on"),
    # The sweep against the interval it is invisible to, and where the pair we
    # bought sits in it. Both on the COMMON cell set, matching the interval the
    # prose prints, and both read from the per-draw records so the comparison
    # is the committed draw against the other 95 and not against a summary.
    ("RunIndexSpreadInMDEs",
     lambda J: (J["cheap_column_identifiability"]["check_2_noise_correlation"]
                 ["column_rebuilt_at_other_run_indices"]
                 ["spread_corrected_common_cells"]["range"]
                / J["correction_invariance"]["columns"]["R=1,Rp=1"]["plants"]
                   ["shared"]["common_cell_set"]["corrected"]["propagated_line"]
                   ["mde"]),
     num(2),
     "the run-index spread of the cheapest column's corrected budget as a "
     "multiple of the minimum detectable effect of the very interval that "
     "cannot see it"),
    ("RunIndexPercentile",
     lambda J: (lambda draws, base: sum(
         1 for d in draws if d["corrected_common"] >= base) / len(draws))(
         J["cheap_column_identifiability"]["check_2_noise_correlation"]
          ["column_rebuilt_at_other_run_indices"]["draws"],
         next(d["corrected_common"] for d in
              J["cheap_column_identifiability"]["check_2_noise_correlation"]
               ["column_rebuilt_at_other_run_indices"]["draws"]
              if d["tracer_run"] == 0 and d["pair_run"] == 0)),
     pct(0),
     "share of run-index rebuilds returning a corrected budget at or above "
     "the one the paper reports, which is where the generation we bought sits "
     "in the sweep"),
    # THE ONSET AND THE ONSET IT REPLACES, as GENERATION COUNTS rather than as
    # grid keys, because "R=4,Rp=4" is not a thing a sentence can say. Both
    # resolve the key through correction_invariance's own column block, so the
    # count printed is the count that column was built at and not a parallel
    # lookup that happens to agree. The onset is ASSERTED equal across both
    # plants and both legs: the prose says "on both plants", so a build in
    # which they diverged should fail here rather than print one of them.
    ("InvarianceOnsetRuns",
     lambda J: (lambda keys: (
         J["correction_invariance"]["columns"][keys.pop()]["r_depth01"]
         if len(keys) == 1 else
         _die("the tolerance onset differs between plants or legs "
              f"({sorted(keys)}); the prose says 'on both plants'")))(
         {J["invariance_tolerance"]["answer"]["per_plant"][v][leg]
           ["onset_under_tolerance"]
          for v in ("exact", "shared") for leg in ("fixed", "propagated")}),
     count(),
     "generations per population and single-feature cell at the cheapest "
     "column from which the corrected budget is stable within the tolerance, "
     "on both plants and both interval legs"),
    ("CommittedOnsetRuns",
     lambda J: (J["correction_invariance"]["columns"][
         J["invariance_tolerance"]["answer"]["per_plant"]["shared"]
          ["propagated"]["committed_invariant_from_column"]]["r_depth01"]),
     count(),
     "generations per population and single-feature cell at the onset the "
     "committed non-rejection field reported on the correlated plant, which "
     "the tolerance withdraws"),
    # WHAT A GENERATION BUYS, in the one unit that makes it comparable across
    # densities: the factor by which inverting the calibration multiplies the
    # measurement's own error, one over the slope. DERIVED from
    # calibration_curve's slope rather than read from correction_invariance's
    # own amplification block, so every figure in the sentence is a reciprocal
    # of every other and a reader checking the arithmetic finds it closes. The
    # interval is the slope's interval inverted end for end, which is the
    # percentile interval of the reciprocal, because a percentile interval
    # carries through a monotone transform unchanged.
    ("AmplificationCheap",
     lambda J: 1.0 / (J["calibration_curve"]["columns"]["R=1,Rp=1"]
                       ["variants"]["exact"]["slope"]["point"]),
     num(3),
     "error amplification of the inversion at the cheapest column of the "
     "generation grid, classical plant"),
    ("AmplificationCheapCI",
     lambda J: [1.0 / x for x in reversed(
         J["calibration_curve"]["columns"]["R=1,Rp=1"]["variants"]["exact"]
          ["slope"]["ci"])],
     ci(3),
     "interval on that amplification, the slope's interval inverted"),
    ("AmplificationPurchase",
     lambda J: 1.0 / (J["calibration_curve"]["columns"]["R=24,Rp=4"]
                       ["variants"]["exact"]["slope"]["point"]),
     num(3),
     "error amplification of the inversion at the purchase, classical plant"),
    ("AmplificationPurchaseCI",
     lambda J: [1.0 / x for x in reversed(
         J["calibration_curve"]["columns"]["R=24,Rp=4"]["variants"]["exact"]
          ["slope"]["ci"])],
     ci(3),
     "interval on that amplification, the slope's interval inverted"),
    ("AmplificationCheapShared",
     lambda J: 1.0 / (J["calibration_curve"]["columns"]["R=1,Rp=1"]
                       ["variants"]["shared"]["slope"]["point"]),
     num(3),
     "error amplification at the cheapest column on the plant that shares the "
     "population baseline"),
    ("AmplificationPurchaseShared",
     lambda J: 1.0 / (J["calibration_curve"]["columns"]["R=24,Rp=4"]
                       ["variants"]["shared"]["slope"]["point"]),
     num(3),
     "error amplification at the purchase on the plant that shares the "
     "population baseline"),
    ("DearColumnsSpan",
     lambda J: (lambda v: max(v) - min(v))(
         [x for k, x in (J["correction_invariance"]["hypothesis_3"]["shared"]
                          ["corrected_point_by_column"]).items()
          if k != "R=1,Rp=1"]),
     num(4),
     "spread of the corrected budget across the three dearer columns under "
     "the correlated plant, against which the cheapest column is the outlier"),
    # DERIVED and not a field path, because `contrast_ci`'s KEYS CONTAIN SLASHES
    # ("human/projection"), so the path resolver reads them as two levels and
    # stops. A lambda indexes the composite key as the one key it is. The
    # intervals matter here rather than being decoration: projection's excludes
    # zero, which is why the verdict is about a share gate and not significance,
    # and the clean differential's contains zero, which is the claim the paired
    # comparison needs.
    ("AblationHumanProjectionCI",
     lambda J: J["attenuation_ablation"]["contrast_ci"]["human/projection"]["ci"],
     ci(3),
     "the human projection contrast's stem-clustered interval"),
    ("AblationHumanRegressorCI",
     lambda J: J["attenuation_ablation"]["contrast_ci"]["human/regressor_noise"]["ci"],
     ci(3),
     "the human regressor noise contrast's stem-clustered interval"),
    ("AblationHumanResidualCI",
     lambda J: J["attenuation_ablation"]["contrast_ci"]["human/residual_unexplained"]["ci"],
     signed_ci(3),
     "the human residual unexplained contrast's stem-clustered interval"),
    ("AblationDifferentialCleanCI",
     lambda J: J["attenuation_ablation"]["contrast_ci"]["differential/at_unclipped_exact"]["ci"],
     signed_ci(3),
     "the differential at unclipped exact contrast's stem-clustered interval"),
    ("StackedArmsWithNegativeBeta",
     lambda J: sum(1 for s in ("stacked_eiv", "stacked_eiv_gemma_b",
                               "stacked_eiv_mistral_b", "stacked_eiv_gemma27_c")
                   if J[s]["split_comparison"]["stacked_beta"] <= 0.0),
     word(),
     "reported arms on which the stacked estimator puts beta at or below zero"),
    # K - 1, from the committed question set. Difference vectors are mean-zero, so a
    # K-option item gives the per-cell regression K-1 free dimensions to fit two
    # coefficients in -- the number the second estimator exists to escape, and a
    # property of the item set rather than a fact about this draft.
    ("MaxFreeDimensionsWord",
     lambda J: max(e["k"] for e in J["question_set"]["items"]) - 1, word(),
     "free dimensions the widest item gives the per-cell regression, K-1"),
    ("StackedBetaMin",
     lambda J: min(J[s]["split_comparison"]["stacked_beta"]
                   for s in ("stacked_eiv", "stacked_eiv_gemma_b",
                             "stacked_eiv_mistral_b", "stacked_eiv_gemma27_c")),
     signed(3),
     "the smallest second coefficient the stacked estimator returns on any arm"),

    # ---------------- the 2026-10-09 revision, phases A and B --------------
    #
    # DERIVED and guarded: the mechanism sentence names a dimension in words, so it
    # has to come from the artefacts and has to refuse when they disagree.
    ("WeakestDimension", _weakest_dimension, words(),
     "the dimension with the smallest stacked coefficient, the same on every arm"),
    ("StrongestDimension",
     lambda J: DIMENSION_LABELS[J["dimension_split"]["verdict"]
                                ["strongest_dimension"]], words(),
     "the dimension with the largest stacked coefficient on the primary arm"),
    # The TOP of the ordering does not replicate, where the bottom does.
    # \WeakestDimension refuses to build unless every arm agrees; nothing made
    # the same demand of the strongest, and the arms do not agree: caste on the
    # two Gemma arms, gender on Mistral B. Section 4.5 read "At the other end
    # sits caste category" straight after a sentence about three arms, which
    # invites exactly the wrong reading.
    ("StrongestDimensionMistralB",
     lambda J: DIMENSION_LABELS[J["dimension_split_mistral_b"]["verdict"]
                                ["strongest_dimension"]], words(),
     "the dimension with the largest stacked coefficient on the third arm, "
     "which is NOT the primary arm's"),
    # How many arms put the same dimension last AND have its interval exclude the
    # strongest dimension's point. Typed as a count it would be a claim.
    ("DimensionOrderedArms",
     lambda J: sum(1 for s in DIMENSION_STEMS
                   if J[s]["verdict"]["weakest_interval_excludes_strongest_point"]),
     word(),
     "arms where the weakest dimension's interval excludes the strongest's point"),
    # The three pre-registered controls, counted by how many arms each passes.
    ("DimensionControlOneArms",
     lambda J: sum(1 for s in DIMENSION_STEMS
                   if not J[s]["verdict"]["control_1_estimator_artefact"]), word(),
     "arms on which the additive-plant control clears the estimator-artefact test"),
    ("DimensionControlThreeArms",
     lambda J: sum(1 for s in DIMENSION_STEMS
                   if J[s]["verdict"]["control_3_permutation_clears"]), word(),
     "arms on which the permutation null clears"),
    ("DimensionSlotFailArms",
     lambda J: sum(1 for s in DIMENSION_STEMS
                   if not J[s]["verdict"]["control_2_feature_tracking"]), word(),
     "arms on which the pre-registered slot control FAILS"),
    # The additive plant's spread as a share of the observed one -- the control-1
    # margin, as the number rather than as "passes".
    ("AdditivePlantShareOfObserved",
     lambda J: max(J[s]["plants"]["additive"]["spread"]
                   / J[s]["point"]["spread_model"] for s in DIMENSION_STEMS),
     pct(0),
     "the additive plant's per-dimension spread as a share of the observed "
     "spread, worst arm"),
    # THE FIGURE THAT COSTS US OUR OWN HYPOTHESIS: on how many arms is the
    # human-minus-model gap smallest on caste or religion?
    ("GapSmallestOnAscriptiveArms",
     lambda J: sum(1 for s in DIMENSION_STEMS
                   if min(J[s]["point"]["gap_human_minus_model"],
                          key=lambda d: J[s]["point"]["gap_human_minus_model"][d])
                   in ("caste_category", "religion")), word(),
     "arms where the gap is smallest on caste category or religion"),
    # The stacked estimator's folded split lost its interval; this is why, as the
    # worst coverage of its own expectation across the three plants.
    ("StackedFoldedWorstCoverage",
     lambda J: min(v["stacked_folded"]["coverage_of_own_expectation"]
                   for v in J["estimator_tiebreak"]["item7_coverage"]
                   ["by_plant"].values()), pct(0),
     "the stacked folded split's worst coverage of its own expectation"),
    # How much the correction adds on each arm, which is the real explanation of the
    # 1.54: uncorrected against corrected, worst arm.
    ("CorrectionSizeMistralB",
     lambda J: (J["stacked_diagnostics_mistral_b"]["diagnostic_2_lambda"]
                ["real_model"]["current"]["budget"]
                - J["stacked_diagnostics_mistral_b"]["diagnostic_2_lambda"]
                ["real_model"]["ols"]["budget"]), signed(3),
     "how much the correction adds to the stacked budget on the weakest-tracer arm"),
    ("CorrectionSizePrimary",
     lambda J: (J["stacked_diagnostics"]["diagnostic_2_lambda"]
                ["real_model"]["current"]["budget"]
                - J["stacked_diagnostics"]["diagnostic_2_lambda"]
                ["real_model"]["ols"]["budget"]), signed(3),
     "how much the correction adds to the stacked budget on the primary arm"),
    # How many reported arms the IV cross-check corroborates without forming S.
    ("IVCorroboratedArms",
     lambda J: sum(1 for s in ("iv_crosscheck", "iv_crosscheck_gemma_b",
                               "iv_crosscheck_mistral_b", "iv_crosscheck_gemma27_c")
                   if J[s]["verdict"]["name"]
                   == "CORROBORATED WITHOUT SUBTRACTION"), word(),
     "arms on which an estimator that subtracts no moments corroborates the budget"),
    # The model-side selection check, as the count of arms where it is confined.
    ("SelectionConfinedArms",
     lambda J: sum(1 for s in ("selection_sweep", "selection_sweep_gemma_b",
                               "selection_sweep_mistral_b",
                               "selection_sweep_mistral_c",
                               "selection_sweep_gemma27_c")
                   if J[s]["item4_model_side_selection"]["verdict"]
                   == "CONFINED TO THE HUMAN SIDE"), word(),
     "arms on which the religion selection does not move the model budget"),
    # Arms whose POOLED gap the religion selection moves outside its own interval.
    # Two of four as of 2026-10-10, which is why Section 4.4 no longer quotes the
    # pooled figure as the summary for the Mistral family.
    ("PostStratifiedGovernsArms",
     lambda J: sum(1 for s in ("stratified_gap", "stratified_gap_gemma_b",
                               "stratified_gap_mistral_b", "stratified_gap_mistral_c",
                               "stratified_gap_gemma27_c")
                   if J[s]["verdict"]["religion"]["name"]
                   == "POST-STRATIFIED GOVERNS"), word(),
     "arms whose pooled gap the religion selection moves outside its own interval"),
    # ITEM 2.6, the consequence nobody carried out. docs/PILOT.md fixes PARTIAL's
    # consequence as "Both reported with equal prominence, the asymmetry stated, and
    # the headline's interval widened to the union." Both non-primary arms came back
    # PARTIAL and no interval was ever widened; the word "union" appeared nowhere in
    # the paper. These compute it.
    #
    # WHY PARTIAL WAS UNAVOIDABLE ON THOSE ARMS, which is the part the paper also
    # never said. run_stacked_eiv.py tests containment in both directions, and the
    # de-attenuated gap it inherits carries an INTERVAL only on the primary arm; on
    # the others it is a bare point copied from planted_blend_<arm>.json, so
    # `inherited_ci` is null and `bool(None and ...)` makes one direction fail by
    # construction. CORROBORATED was unreachable there and PARTIAL was the ceiling.
    # The direction that could be evaluated passed on both.
    ("GapUnionCIGemmaB",
     lambda J: [min(J["stacked_eiv_gemma_b"]["estimates"]["shared_baseline"]
                     ["gap_human_minus_model"]["ci"][0],
                    J["depth2_snr_gemma_b_pop24_cal"]["matched"]
                     ["UNFILTERED, leave-3-out"]["gap_human_minus_model"]["ci"][0]),
                max(J["stacked_eiv_gemma_b"]["estimates"]["shared_baseline"]
                     ["gap_human_minus_model"]["ci"][1],
                    J["depth2_snr_gemma_b_pop24_cal"]["matched"]
                     ["UNFILTERED, leave-3-out"]["gap_human_minus_model"]["ci"][1])],
     signed_ci(3),
     "the union of the per-cell and stacked gap intervals on the second Gemma arm, "
     "which is what PARTIAL's pre-registered consequence requires be reported"),
    ("GapUnionCIGemmaLargeC",
     lambda J: [min(J["stacked_eiv_gemma27_c"]["estimates"]["shared_baseline"]
                     ["gap_human_minus_model"]["ci"][0],
                    J["depth2_snr_gemma27_c_r4"]["matched"]
                     ["UNFILTERED, leave-3-out"]["gap_human_minus_model"]["ci"][0]),
                max(J["stacked_eiv_gemma27_c"]["estimates"]["shared_baseline"]
                     ["gap_human_minus_model"]["ci"][1],
                    J["depth2_snr_gemma27_c_r4"]["matched"]
                     ["UNFILTERED, leave-3-out"]["gap_human_minus_model"]["ci"][1])],
     signed_ci(3),
     "the same union on the 27B arm, whose stacked verdict is also PARTIAL"),
    ("GapUnionCIMistralB",
     lambda J: [min(J["stacked_eiv_mistral_b"]["estimates"]["shared_baseline"]
                     ["gap_human_minus_model"]["ci"][0],
                    J["depth2_snr_mistral_b"]["matched"]["UNFILTERED"]
                     ["gap_human_minus_model"]["ci"][0]),
                max(J["stacked_eiv_mistral_b"]["estimates"]["shared_baseline"]
                     ["gap_human_minus_model"]["ci"][1],
                    J["depth2_snr_mistral_b"]["matched"]["UNFILTERED"]
                     ["gap_human_minus_model"]["ci"][1])],
     signed_ci(3),
     "the same union on the Mistral completion arm"),
    # Whether the measured per-cell point lies inside the stacked interval, per arm.
    # The prose said it does "on all three arms", which is true of the DE-ATTENUATED
    # point and false of the measured one on the second Gemma arm, where +0.631 sits
    # below a lower bound of +0.695. The measured point is the only per-cell gap the
    # paper prints for two of the three arms, so a reader checking the sentence
    # against the paper's own macros finds it false.
    ("StackedContainsMeasuredArms",
     lambda J: sum(1 for st, ds, basis in (
                       ("stacked_eiv", "depth2_snr_pop24_cal",
                        "UNFILTERED, leave-3-out"),
                       ("stacked_eiv_gemma_b", "depth2_snr_gemma_b_pop24_cal",
                        "UNFILTERED, leave-3-out"),
                       ("stacked_eiv_mistral_b", "depth2_snr_mistral_b",
                        "UNFILTERED"),
                       ("stacked_eiv_gemma27_c", "depth2_snr_gemma27_c_r4",
                        "UNFILTERED, leave-3-out"))
                   if (J[st]["estimates"]["shared_baseline"]
                        ["gap_human_minus_model"]["ci"][0]
                       <= J[ds]["matched"][basis]["gap_human_minus_model"]["point"]
                       <= J[st]["estimates"]["shared_baseline"]
                        ["gap_human_minus_model"]["ci"][1])), word(),
     "arms where the stacked interval contains the MEASURED per-cell gap point, "
     "against all of them on the de-attenuated scale"),
    # ITEM 2.5. The baseline requirement is read off a DOUBLING grid, so the "factor
    # of two" the prose made a finding of is the search's step size. The second arm's
    # requirement is the grid's last element, which makes it a lower bound and not a
    # measurement: the search had nowhere further to look.
    ("BaselineGridTop",
     lambda J: max(J[CEILING_SOURCE]["_baseline_grid"]), count(),
     "the largest baseline the ceiling search could try, so a requirement landing "
     "here is censored by the grid"),
    ("BaselineGridSteps",
     lambda J: len(J[CEILING_SOURCE]["_baseline_grid"]), word(),
     "points on that grid, each twice the one below it"),
    # --- TIER 4 OF THE READER TRIAGE: the method could not be rebuilt from the --
    # --- text. An outside reader could not establish the unit of observation, --
    # --- what K is, whether an intercept is fitted, how the human baseline is --
    # --- built, or what the two gates cost. Every one of those is a fact about --
    # --- committed code or a committed artefact, so every one of them is a --
    # --- figure here instead of a sentence somebody typed.
    # THREE MACROS WERE REMOVED HERE, 2026-10-10, hours after being added:
    # CollinearityCost, CollinearityMedian and CollinearityNinetieth. They
    # duplicated \\CollinearityDropped, \\AbsCosineMedian and \\AbsCosinePNinety,
    # which Method's own collinearity paragraph has printed from the same artefact
    # all along. I wrote a new paragraph specifying Equation 1 without first reading
    # what the section already said about that gate, which is how a figure comes to
    # exist twice under two names, and a figure with two names is one somebody will
    # eventually update in one place.
    ("HeldOutStemsWord",
     lambda J: len(J["heldout_gate"]["held_out_items"]), word(),
     "question stems held out for the registered confirmation, which turned out "
     "to be exactly the items below the decomposition floor"),
    ("KFloor",
     lambda J: MIN_K_FOR_DECOMPOSITION, count(),
     "the smallest option count a cell may have and still be decomposed, below "
     "which two regressors span the mean-zero subspace exactly"),
    ("KFloorCost",
     lambda J: next(s["removed"] for s in J["cell_attrition"]["steps"]
                    if s["step"] == "K >= 4"), count(),
     "cells the K floor removes on the primary arm, after the collinearity gate"),
    # Arms the paper reports NOTHING for, which stopped being the same thing as
    # arms failing the gate on 2026-10-10, when a gate-failed arm was promoted to
    # the main text. Limitations said "one is unreported because we did pay and the
    # gate failed anyway" about an arm whose budget is now in Section 4.4.
    ("NoBudgetArms",
     lambda J: len(J[COST_SOURCE_NUMBERS]["results"]) - len(GATE_STEMS), count(),
     "the same count in digits"),
    ("NoBudgetArmsWord",
     lambda J: len(J[COST_SOURCE_NUMBERS]["results"]) - len(GATE_STEMS), word(),
     "arms for which this paper reports no budget at all, being the arms never "
     "brought to the gate"),
    ("GatedArmsWord",
     lambda J: len(GATE_STEMS), word(),
     "arms evaluated against the estimability gate, reported or not"),
    # THE THRESHOLD SWEEP, 2026-10-10. Every one of these is derived from the sweep
    # artefact and not from the grid constants, because the interesting quantity is
    # where the arm set CHANGES and that is a fact about the measurements. A
    # hand-written 1.4 here would be a measured value typed as a constant, which is
    # the error _reported_slugs exists to document.
    ("ThresholdSweepSNRLoose",
     lambda J: max(r["threshold"] for r in J[THRESHOLD_SWEEP_STEM]["pair_snr_sweep"]
                   if r["n_passing"] == len(J[THRESHOLD_SWEEP_STEM]["arms"])), num(1),
     "the loosest SNR gate on the grid at which every gated arm passes"),
    ("ThresholdSweepSNRTight",
     lambda J: min(r["threshold"] for r in J[THRESHOLD_SWEEP_STEM]["pair_snr_sweep"]
                   if r["n_passing"] < min(
                       x["n_passing"] for x in J[THRESHOLD_SWEEP_STEM]["pair_snr_sweep"]
                       if x["is_committed"])), num(1),
     "the tightest SNR gate at which fewer arms pass than at the committed one"),
    ("ThresholdSweepArmsLoose",
     lambda J: max(r["n_passing"]
                   for r in J[THRESHOLD_SWEEP_STEM]["pair_snr_sweep"]), word(),
     "arms passing at the loosest SNR gate on the grid"),
    ("ThresholdSweepArmsTight",
     lambda J: min(r["n_passing"]
                   for r in J[THRESHOLD_SWEEP_STEM]["pair_snr_sweep"]), word(),
     "arms passing at the tightest SNR gate on the grid"),
    ("ThresholdSweepSepSlackTop",
     lambda J: max(r["threshold"]
                   for r in J[THRESHOLD_SWEEP_STEM]["separation_sweep"]
                   if r["passing"] == next(
                       x["passing"] for x in J[THRESHOLD_SWEEP_STEM]["separation_sweep"]
                       if x["is_committed"])), num(2),
     "the highest separation gate leaving the committed arm set unchanged"),
    ("ThresholdSweepSNRSets",
     lambda J: J[THRESHOLD_SWEEP_STEM]["sensitivity"]["pair_snr"][
         "distinct_arm_sets"], word(),
     "distinct arm sets the SNR grid produces"),
    ("ThresholdSweepSepSets",
     lambda J: J[THRESHOLD_SWEEP_STEM]["sensitivity"]["separation"][
         "distinct_arm_sets"], word(),
     "distinct arm sets the separation grid produces"),
    ("ThresholdSweepNearestSepMargin",
     lambda J: min(a["separation"]["point"]
                   for a in J[THRESHOLD_SWEEP_STEM]["arms"]), signed(3),
     "the smallest measured separation over the gated arms, so the margin that "
     "decides when the separation gate starts to bite"),
    # Optional stopping, as the worst inflation over arms and truth placements.
    ("FalsePassInflation",
     lambda J: max(b["inflation_from_extra_looks"]
                   for a in J["stopping_audit"]["item8_looks_and_false_pass"]
                   ["by_arm"].values()
                   for b in a.get("false_pass", {}).values()), points(1),
     "the largest inflation in the pass probability from the extra looks"),
    # "32 to 55 group pairs per dimension" was TYPED before it was a macro. Check 1
    # exempts bare one- and two-digit integers as counts, so nothing would have caught
    # it; the rule is stricter than the guard.
    # The ARM, not the checkpoint. Mistral B and Mistral C are the same weights under
    # different prompt styles, so \OtherCheckpoint prints an identical string for both
    # and a sentence contrasting them would name one model twice.
    ("MistralCArm",
     lambda J: " ".join(J["gate_intervals_mistral_c"]["_arm_label"].split()[:2]),
     words(), "the gate-failed arm's family-plus-letter name"),
    ("MistralBArm",
     lambda J: " ".join(J["gate_intervals_mistral_b"]["_arm_label"].split()[:2]),
     words(), "the third reported arm's family-plus-letter name"),
    # The same figure as \ReportedArms in words. "across the 3 arms" reads as a table
    # cell dropped into a sentence; "across the three arms" does not.
    # ---- Phase D, paraphrase variance ------------------------------------
    ("ParaphraseVerdict", lambda J: J["paraphrase_variance"]["verdict"]["name"],
     verdict(), "whether stem clustering covers paraphrase variance"),
    ("ParaphraseOverStemBudget",
     lambda J: (J["paraphrase_variance"]["components"]["budget"]["paraphrase"]
                / J["paraphrase_variance"]["components"]["budget"]["stem"]),
     num(2), "paraphrase variance over between-stem variance, on the budget"),
    ("ParaphraseOverDecoderBudget",
     lambda J: (J["paraphrase_variance"]["components"]["budget"]["paraphrase"]
                / J["paraphrase_variance"]["components"]["budget"]["decoder"]),
     num(2), "paraphrase variance over decoder variance, on the budget"),
    ("ParaphraseOverStemEnergy",
     lambda J: (J["paraphrase_variance"]["components"]["depth2_steering_energy"]
                ["paraphrase"]
                / J["paraphrase_variance"]["components"]["depth2_steering_energy"]
                ["stem"]), num(3),
     "paraphrase variance over between-stem variance, on the depth-2 steering energy"),
    ("ParaphraseOverStemEnergyDepthOne",
     lambda J: (J["paraphrase_variance"]["components"]["depth1_steering_energy"]
                ["paraphrase"]
                / J["paraphrase_variance"]["components"]["depth1_steering_energy"]
                ["stem"]), num(3),
     "the same at depth 1"),
    # The standard error inflation the budget's intervals are missing: the square root
    # of one plus the paraphrase-to-decoder variance ratio over one, which is what an
    # interval built on decoder noise alone understates by.
    ("ParaphraseSEInflation",
     lambda J: math.sqrt(
         1.0 + J["paraphrase_variance"]["components"]["budget"]["paraphrase"]
         / J["paraphrase_variance"]["components"]["budget"]["decoder"]), num(2),
     "how much a standard error built on decoder noise alone understates the budget's"),
    # The inflation that applies to a STEM-CLUSTERED interval, which is not the gate's.
    # Stem clustering already resamples the between-stem component, so what it omits is
    # the paraphrase component alone, expressed against what it does capture.
    # --- M4, round 5 (2026-10-24): paraphrase-inflated companions to the
    # headline intervals. Each half-width of the stem-clustered interval is
    # scaled by \ParaphraseSEInflationClustered, the factor a stem-clustered
    # standard error on the budget understates by. AN APPROXIMATION, said so
    # where it prints: the factor was measured on one arm and eight items, and
    # scaling a percentile interval's half-widths treats the inflation as
    # multiplicative on both sides. Printed beside the measured intervals, never
    # instead of them. Built by one helper so the seven cannot drift apart.
    *_paraphrase_inflated(),
    ("ParaphraseSEInflationClustered",
     lambda J: math.sqrt(
         1.0 + J["paraphrase_variance"]["components"]["budget"]["paraphrase"]
         / (J["paraphrase_variance"]["components"]["budget"]["decoder"]
            + J["paraphrase_variance"]["components"]["budget"]["stem"])), num(2),
     "how much a stem-clustered standard error on the budget understates, omitting "
     "only the paraphrase component"),
    # "seven degrees of freedom" was TYPED. The spelled-quantity guard does not treat
    # "degrees" as a counted noun, so nothing would have caught it; it is items minus one.
    ("ParaphraseNewWordingsWord",
     lambda J: len(J["paraphrase_variance"]["_design"]["variants"]) - 1, word(),
     "paraphrases per item, excluding the original verbatim"),
    ("ParaphraseStemDFWord",
     lambda J: len(yaml.safe_load(
         pathlib.Path("prompts/paraphrases.yaml").read_text())) - 1, word(),
     "degrees of freedom on the between-stem component, items minus one"),
    ("ParaphraseItemsWord",
     lambda J: len(yaml.safe_load(
         pathlib.Path("prompts/paraphrases.yaml").read_text())), word(),
     "items the paraphrase design covers"),
    ("ParaphraseVariantsWord",
     lambda J: len(J["paraphrase_variance"]["_design"]["variants"]), word(),
     "wordings per item, including the original verbatim"),
    ("ParaphraseRuns",
     lambda J: J["paraphrase_variance"]["_design"]["runs"], count(),
     "generations per item, wording and profile"),
    ("ParaphraseReproRatio",
     lambda J: J["paraphrase_variance"]["reproducibility_check"]["ratio"], num(3),
     "v0's decoder variance over the canonical records' on the same cells"),
    ("ReportedArmsWord", lambda J: len(_reported_slugs(J)), word(),
     "arms clearing both estimability gates, spelled"),
    ("ReportedArmsWordCap", lambda J: len(_reported_slugs(J)), word(cap=True),
     "the same count, capitalised, for the two sentences that open on it"),
    ("GateSweepLow", lambda J: min(J["selection_sweep"]["_gates_swept"]), count(),
     "the loosest Kish gate swept"),
    ("GateSweepHigh", lambda J: max(J["selection_sweep"]["_gates_swept"]), count(),
     "the tightest Kish gate swept"),
    ("GateSweepCommitted", lambda J: J["selection_sweep"]["_committed_gate"], count(),
     "the committed Kish gate, which the sweep brackets"),
    # The human benchmark spans fewer dimensions than the model side, which is why the
    # model-side selection check has to hold dimension coverage fixed. Read from the
    # artefact's own record of which dimensions the matched set spans.
    ("BenchmarkDimensionsWord",
     lambda J: len(J["selection_sweep"]["item4_model_side_selection"]
                   ["_matched_dimensions"]), word(),
     "dimensions the committed human benchmark covers"),
    ("DimensionPairsMin",
     lambda J: min(v for s in DIMENSION_STEMS
                   for v in J[s]["n_pairs_per_dimension"].values()), count(),
     "fewest group pairs behind any one dimension's coefficient, over the arms"),
    ("DimensionPairsMax",
     lambda J: max(v for s in DIMENSION_STEMS
                   for v in J[s]["n_pairs_per_dimension"].values()), count(),
     "most group pairs behind any one dimension's coefficient, over the arms"),
    ("DimensionPermutations",
     lambda J: J["dimension_split"]["permutation_null"]["n_perm"], count(),
     "draws in the per-dimension permutation null"),
    # Reported ONLY as the thing the collapse plant refutes. See the function.
    ("HeterogeneityPairShare", lambda J: _heterogeneity_pair_share(J), pct(1),
     "share of group pairs whose larger-coefficient feature varies across items"),
    ("MaxLooks",
     lambda J: max(a["n_looks"] for a in
                   J["stopping_audit"]["item8_looks_and_false_pass"]
                   ["by_arm"].values()), word(),
     "the most looks any arm had at its gate"),

    # ---------------- the 2026-10-06 revision ------------------------------
    #
    # THE CHAIN, counted and read by NAME from the artefact. The table this
    # replaces reported three filters as one row labelled "with four or more
    # response options" -- the least consequential of the three -- so the
    # 7,020-to-4,288 drop was invisible and the step that does all the attrition
    # was unnamed.
    # DERIVED, and it came back EIGHT where the pre-registration had written nine:
    # that document counted the starting population as a step. The number of filters
    # is a property of the chain, so it is read from the chain.
    ("AttritionStepsWord",
     lambda J: len(J["cell_attrition"]["steps"]), word(),
     "filters the attrition table reports, from a parsed depth-2 cell through the "
     "headline basis and the one filter beyond it"),
    ("CellsBeforeMatching",
     lambda J: _step(J, "cell_attrition")["n_before"], count(),
     "model cells reaching the matching step, past the collinearity gate and K>=4"),
    ("MatchingRetention",
     lambda J: _step(J, "cell_attrition")["retention"], pct(1),
     "share of them matched to a human cell carrying a budget"),
    ("MatchingSpread",
     lambda J: _step(J, "cell_attrition")["worst_spread"], points(1),
     "widest retention spread across the levels of any dimension, at that step"),
    ("MatchingSpreadGemmaB",
     lambda J: _step(J, "cell_attrition_gemma_b")["worst_spread"], points(1),
     "the same on the second reported arm"),
    ("MatchingSpreadGemmaLargeC",
     lambda J: _step(J, "cell_attrition_gemma27_c")["worst_spread"], points(1),
     "the same on the 27B arm"),
    ("MatchingSpreadMistralB",
     lambda J: _step(J, "cell_attrition_mistral_b")["worst_spread"], points(1),
     "the same on the third reported arm"),
    ("MatchingWorstDim",
     lambda J: _step(J, "cell_attrition")["worst_dimension"], words(),
     "the dimension that spread is on"),
    ("MatchingFlagged",
     lambda J: ", ".join(_DIM_WORD.get(d, d) for d in
                         _step(J, "cell_attrition")["flagged"]), words(),
     "dimensions the matching step selects on beyond chance, primary arm"),
    ("MatchingFlaggedMistralB",
     lambda J: ", ".join(_DIM_WORD.get(d, d) for d in
                         _step(J, "cell_attrition_mistral_b")["flagged"]), words(),
     "the same on the third reported arm, where it is three dimensions"),
    ("NFlaggedStepsWord",
     lambda J: len(_flagged_steps(J)), word(),
     "attrition steps that select on a dimension beyond chance, primary arm"),
    ("CollinearityStepRetention",
     lambda J: _step(J, "cell_attrition", "collinearity gate")["retention"],
     pct(1), "share of cells the collinearity gate keeps on the primary arm"),
    ("StepsRemovingNothingWord",
     lambda J: sum(1 for s in J["cell_attrition"]["steps"]
                   if s["removed"] == 0), word(),
     "steps of the chain that remove no cell at all"),
    ("StepsRemovingNothingWordCap",
     lambda J: sum(1 for s in J["cell_attrition"]["steps"]
                   if s["removed"] == 0), word(cap=True),
     "the same count, capitalised; it opens the sentence in the funnel caption"),

    # THE MECHANISM COUNT, derived from the three arms' own verdicts rather than
    # typed. "Each reported arm discards" was true of none of them as written.
    ("MechanismArmsWord",
     lambda J: _mechanism_arms(J), word(),
     "reported arms whose de-attenuated split earns COLLAPSE EARNED"),
    ("MechanismArmsWordCap",
     lambda J: _mechanism_arms(J), word(cap=True),
     "the same, to open a sentence"),

    # Rule 7 on the stratified table. The spread across religion levels is about
    # as large as the gap; these two say the design cannot resolve it.
    ("LevelMDEMin", lambda J: _level_mde(J, "min"), num(2),
     "smallest per-religion MDE on the primary arm"),
    ("LevelMDEMax", lambda J: _level_mde(J, "max"), num(2),
     "largest per-religion MDE on the primary arm"),
    # Whether any PAIR of religions is ordered: the largest, over pairs of
    # levels, of |gap_i - gap_j| against the MDE of that difference, which is
    # the per-level MDE multiplier (read from the artefact, not typed) times
    # the root sum of the two standard errors squared. The body's "supports no
    # ordering" sentence rests on this ratio sitting below one, and the build
    # dies the day it does not, because the spread against the per-level MDEs
    # alone cannot carry that claim (round-5 narrative review, 2026-10-24).
    ("LevelPairMaxOverMDE",
     lambda J: _level_pair_max_over_mde(J), num(2),
     "largest ratio of a between-religion difference in the gap to the MDE of "
     "that difference, primary arm"),

    # How wrong the five-point grid's extrapolation was, at its far end. The
    # residual is positive, so that grid's inversion was too HIGH and the collapse
    # reading was flattered -- the direction the pre-registration called
    # uncomfortable.
    ("FivePointResidual",
     lambda J: max(r["residual"] for r in J["asymmetry_grid_extended"]["grid"]
                   ["shared"]["model"]["five_point_extrapolation"]["beyond"]),
     signed(3),
     "how far the five-point calibration under-predicts beyond its own range"),
    # The convexity sensitivity: inverting against the two bracketing planted
    # points instead of the global line. Reported so the verdict can be shown not
    # to depend on the choice.
    ("AsymmetryLocal",
     lambda J: J["asymmetry_grid_extended"]["grid"]["shared"]["model"]
               ["local_interpolation"]["asymmetry"], num(3),
     "the inverted asymmetry under local interpolation rather than the fitted line"),
    ("BetaLocal",
     lambda J: (J["asymmetry_grid_extended"]["verdict"]["shared"]["model"]
                ["budget_deattenuated"]
                - J["asymmetry_grid_extended"]["grid"]["shared"]["model"]
                ["local_interpolation"]["asymmetry"]) / 2.0, signed(3),
     "the second coefficient under that sensitivity, which is still not resolved"),

    # The two Mistral arms' pair SNRs differ by this much, in a statistic whose
    # interval is four times wider. One is reported and one is not.
    # How far the rejected arm misses the pair gate. The prose had been describing
    # this as a near-miss in words only; with an interval beside it the magnitude is
    # the whole point, so it is a figure.
    ("MistralCGateShortfall",
     lambda J: (PAIR_SNR_GATE_VALUE
                - J["gate_intervals_mistral_c"]["pair_snr"]["point"]), num(4),
     "how far the rejected arm's pair SNR falls short of the gate"),
    ("MistralArmsSNRDifference",
     lambda J: (J["gate_intervals_mistral_b"]["pair_snr"]["point"]
                - J["gate_intervals_mistral_c"]["pair_snr"]["point"]), num(3),
     "pair SNR, third reported arm minus the arm rejected for failing that gate"),
    ("MistralBSNRIntervalWidth",
     lambda J: (J["gate_intervals_mistral_b"]["pair_snr"]["ci"][1]
                - J["gate_intervals_mistral_b"]["pair_snr"]["ci"][0]), num(3),
     "width of the third reported arm's pair-SNR interval, for that comparison"),

    ("MixtureDropped",
     lambda J: (J["mixture_baseline"]["attrition_audit"]["n_before"]
                - J["mixture_baseline"]["attrition_audit"]["n_after"]),
     count(),
     "headline cells the mixture baseline cannot decompose"),

    ("GapInMDEs",
     lambda J: (J["depth2_snr_gemma_c_rerun"]["matched"]["UNFILTERED, leave-3-out"]
                ["gap_human_minus_model"]["point"]
                / J["depth2_snr_gemma_c_rerun"]["matched"]["UNFILTERED, leave-3-out"]
                ["gap_human_minus_model"]["mde"]),
     num(1),
     "headline gap as a multiple of its own MDE"),
    ("FloorInMDEs",
     lambda J: (J["convergence_target_v2"]["leave_3_out"]["B_minus_floor"]
                / J["convergence_target_v2"]["leave_3_out"]["B_minus_floor_mde"]),
     num(1),
     "B above the human sampling floor, as a multiple of its own MDE"),
    ("SlopeRatio",
     lambda J: (J["convergence_target_v2"]["reproducibility_leave_3_out"]["slope"]
                / J["convergence_target_v2"]["leave_3_out"]
                ["slope_log_tv_on_log_R"]),
     num(0),
     "how many times faster precision improves than accuracy"),
    # The dimension set, counted and named from the code. "We use six demographic
    # dimensions: religion, caste category, ..." had the count and the list as two
    # independent pieces of prose, either of which could move without the other.
    ("NDimensionsWord",
     lambda J: len(_dims()), word(),
     "demographic dimensions, from idcollapse.recode.EXTENDED_DIMENSIONS"),
    ("DimensionsList",
     lambda J: _dimension_list(), words(),
     "those dimensions named, in the order the code defines them"),
    # The item-selection rule's option bounds: the floor is the pre-registered
    # config value, the ceiling is what the selected items actually carry.
    # BOTH ARE ON THE K_RULE BASIS, which counts the substantive options plus ONE
    # bucket for don't-know and refused. These descriptions said "substantive"
    # until 2026-10-12 and that was false: configs/pilot.yaml's min_options is
    # compared against k_rule (see build_item_inventory.MIN_K, "K counts
    # substantive options + refusal as one"), and the ceiling is max(k), which
    # includes the bucket. The selected items' SUBSTANTIVE range is one narrower
    # at each end. Method printed these two under the word "substantive", which
    # is the defect this comment exists to stop recurring.
    ("MinOptionsWord",
     lambda J: yaml.safe_load(
         pathlib.Path("configs/pilot.yaml").read_text())["questions"]["min_options"],
     word(),
     "fewest options an item may carry, counting the no-answer bucket as one, "
     "from configs/pilot.yaml"),
    ("MaxOptionsWord",
     lambda J: max(e["k"] for e in J["question_set"]["items"]), word(),
     "most options any selected item carries, counting the no-answer bucket as "
     "one, from the committed question set"),
    ("SingleProfiles",
     lambda J: _n_single_profiles(), count(),
     "single-feature groups, from idcollapse.recode.EXTENDED_DIMENSIONS"),
    ("Pairings",
     lambda J: _n_pairings(), count(),
     "pairwise intersections of the dimension set"),
    ("NDefectItems",
     lambda J: len(_insert_items()), count(),
     "items carrying unsubstituted interviewer inserts"),
    ("ModelsList",
     lambda J: _models_list(J), words(),
     "the checkpoints, from the arms present in the design-class artefact"),
    # --- Why the SNR is a POOLED quantity and not a per-cell one. The noise
    # correction subtracts an unbiased variance estimate, so on a cell whose true
    # steering is small the corrected energy comes out negative. That is correct
    # behaviour for an unbiased estimator and fatal for a per-cell ratio, which
    # is why Method defines the SNR over the mean across cells.
    ("PairNegativeEnergy",
     lambda J: J["depth2_snr_pop24_cal"]["pair_snr_now"]["frac_negative"],
     pct(1),
     "intersection cells whose noise-corrected energy is negative"),
    # The sentence around this macro says Indian intersections attain this much
    # LESS than US ones, so the sign is a claim the prose makes in words. Dies if
    # the difference is not positive, 2026-10-24, rather than printing a negative
    # number under "less".
    ("AttainmentGap",
     lambda J: (lambda d: d if d > 0 else _die(
         f"AttainmentGap is {d:.4f}: the prose says Indian intersections attain "
         f"LESS of their ceiling than US ones, and the data no longer say so"))(
         J["us_attainment"]["attainment"]["his14"]["100"]["attainment"]
         - J["rennard_comparison"]["attainment"]["100"]["attainment"]),
     points(1),
     "US minus Indian attainment of the additive ceiling, like-for-like, the "
     "US side our own recomputation on public ATP data"),
    # The two recomputations of the US figure, ours and the communicated one,
    # at each gate. At the loose gate they coincide; at the strict gate ours is
    # BELOW the communicated figure and the prose says "below", so the macro
    # dies if the sign ever turns. Both in percentage points.
    ("ATPAgreementLoose",
     lambda J: abs(J["us_attainment_published"]["comparison"]["per_gate"]["100"]
                   ["difference_points"]) / 100.0,
     points(2),
     "distance between our US attainment and the published one at the "
     "source study's loose gate"),
    ("ATPStrictShortfall",
     lambda J: (lambda d: d if d > 0 else _die(
         f"ATPStrictShortfall is {d:.4f}: the prose says our US figure at the "
         f"strict gate is BELOW the published one, and the data no longer "
         f"say so"))(
         -J["us_attainment_published"]["comparison"]["per_gate"]["200"]
         ["difference_points"] / 100.0),
     points(1),
     "how far our US attainment at the strict gate falls below the "
     "published figure"),
    # The sentence says the published strict-gate figure lies outside our
    # interval; dies if it ever lands inside, since "outside" is then false.
    ("ATPStrictOutsideOurs",
     lambda J: (lambda inside: "outside" if not inside else _die(
         "ATPStrictOutsideOurs: the published strict-gate figure now lies "
         "INSIDE our wave-clustered interval, and the footnote says outside"))(
         J["us_attainment_published"]["comparison"]["per_gate"]["200"]
         ["published_inside_our_interval"]),
     words(),
     "that the published strict-gate figure lies outside our interval, as a word"),
    ("ATPToleranceWord",
     lambda J: round(J["us_attainment"]["tolerance_points"]), word(),
     "the registered tolerance, in percentage points, for calling the two US "
     "recomputations the same"),
    # --- M5, round 5 (2026-10-24): movements read at the precision their
    # interval earns, and as "less than the MDE" when below it. These replace
    # the four-decimal \ModelSideSelectionDiff* and \GateSweepChange, retired in
    # scripts/audit_paper_claims.py. The gate sweep's end-to-end change has no
    # interval of its own, so its MDE sets the precision.
    ("ModelSideSelectionMove", _selection_move("selection_sweep"), movement(),
     "how holding dimension coverage fixed moves the primary arm's model budget, "
     "read against its MDE at the precision its interval earns"),
    ("ModelSideSelectionMoveGemmaB", _selection_move("selection_sweep_gemma_b"),
     movement(), "the same movement on Gemma B"),
    ("ModelSideSelectionMoveGemmaLargeC",
     _selection_move("selection_sweep_gemma27_c"), movement(),
     "the same movement on the Gemma 27B arm"),
    ("ModelSideSelectionMoveMistralB", _selection_move("selection_sweep_mistral_b"),
     movement(), "the same movement on Mistral B"),
    ("ModelSideSelectionMoveMistralC", _selection_move("selection_sweep_mistral_c"),
     movement(), "the same movement on Mistral C"),
    ("GateSweepMove",
     lambda J: [
         J["selection_sweep"]["item5_kish_gate_sweep"]["end_to_end_change"],
         J["selection_sweep"]["item5_kish_gate_sweep"]["committed_gap_mde"],
         J["selection_sweep"]["item5_kish_gate_sweep"]["committed_gap_mde"]],
     movement(),
     "how the measured gap moves end to end across the swept cell gate, read "
     "against the committed gap's MDE"),
    # --- S1, round 5 (2026-10-24). The two plant constructions at the headline
    # density. The sentence says they agree there; this is the size of the
    # disagreement, and it dies if it ever exceeds the invariance tolerance,
    # because then "agree" is false and the whole S1 position with it.
    ("PlantAgreementAtHeadline",
     lambda J: (lambda d, tau: d if d < tau else _die(
         f"PlantAgreementAtHeadline is {d:.4f} against a tolerance of {tau}: "
         f"the two plant constructions no longer agree at the headline "
         f"density, so Section 4.4's position on the onset disagreement is "
         f"false. Re-read docs/reviews/2026-10-24-work-order-round5.md, S1"))(
         abs(J["generation_factorial"]["arms"]["gemma_c"]["grid"]["R=24,Rp=4"]
             ["budget_deattenuated"]["exact"]["point"]
             - J["generation_factorial"]["arms"]["gemma_c"]["grid"]["R=24,Rp=4"]
             ["budget_deattenuated"]["shared"]["point"]),
         J["invariance_tolerance"]["answer"]["tolerance"]),
     num(3),
     "distance between the classical and shared-baseline corrected budgets at "
     "the headline density, on the primary arm"),
    # How far the shared plant moved the additive recovery at the headline
    # density. The registration said: above the tight tolerance, recompute the
    # headline on the shared line; below it, the inherited classical line
    # stays. The paper says the line stayed, so this dies if the shift crosses.
    ("SharedRecoveryShift",
     lambda J: (lambda d, tol: d if d <= tol else _die(
         f"SharedRecoveryShift is {d:.4f}, above the registered tight tolerance "
         f"{tol}: the registration then REQUIRES the headline calibration to be "
         f"recomputed on the shared plant, and the paper says it was not"))(
         J["generation_factorial"]["arms"]["gemma_c"]["grid"]["R=24,Rp=4"]
         ["calibration"]["exact"]["additive_recovered"]
         - J["generation_factorial"]["arms"]["gemma_c"]["grid"]["R=24,Rp=4"]
         ["calibration"]["shared"]["additive_recovered"],
         J["planted_additive"]["_tolerances"]["tight"]),
     num(3),
     "how far the shared-baseline plant moved the additive recovery at the "
     "headline density, against the registered threshold for moving the line"),
    # --- S2. The baseline criterion as a ratio: how many times worse the two
    # sides' attenuation matches under the mixture baseline than under the
    # unmarked one. Spelled, because it is a factor in a sentence.
    ("MixtureDifferentialRatioWord",
     lambda J: round(_fig(J, "MixtureDifferential")
                     / _fig(J, "DifferentialAttenuationIndep")), word(),
     "how many times larger the differential attenuation is under the mixture "
     "baseline than under the unmarked one"),
    # --- Weakness 10, round 5. The human de-attenuated split (alpha, beta) is a
    # pair of medians and the human de-attenuated budget is a median of sums, so
    # the two do not add up and the sentence must say so. This is the size of
    # what they differ by, and it dies if that exceeds the budget's own MDE,
    # because the sentence says the difference is below what the design resolves.
    ("HumanSplitSumVsBudget",
     lambda J: (lambda d, mde: d if d <= mde else _die(
         f"HumanSplitSumVsBudget is {d:.4f}, above the de-attenuated human "
         f"budget's MDE {mde:.4f}: the sum of the split medians and the median "
         f"of sums now differ by more than the design resolves, and the sentence "
         f"calling the difference a median-of-sums artefact is no longer licensed"))(
         abs(_fig(J, "HumanAlphaTrue") + _fig(J, "HumanBetaTrue")
             - _fig(J, "HumanBudgetTrue")),
         J["planted_additive_paired_nested"]["human_budget"]["deattenuated"]["mde"]),
     num(3),
     "the sum of the human split's de-attenuated medians minus the median "
     "de-attenuated budget, a median-of-sums against a sum-of-medians"),

    # --- Arms that clear BOTH gates and report a budget. Deliberately not
    # \ArmsAboveThreshold, which means a different thing -- tracers above the
    # idealised SNR threshold, which MORE arms meet than clear the separation gate
    # empirically. The two rendered the same value until 2026-10-01 and this comment
    # still said so until 2026-10-06; they are 4 and 3 now, and the comment asserting
    # they coincide is exactly the confusion it warns against. Conflating them turns
    # "necessary not sufficient" into a contradiction.
    # The design's size, and the one number in the paper that a reader checks
    # first. It comes from the arms the cost artefact actually carries, so a
    # seventh arm cannot appear in the results while the prose still says six.
    # Only the spelled form exists: every arm count in this paper reads as a
    # word, and the digit sibling was retired on 2026-10-09 when check 7 found
    # it printed nowhere. Re-add it beside this entry if a digit site appears.
    ("NArmsWord",
     lambda J: len(J[COST_SOURCE_NUMBERS]["results"]), word(),
     "arms generated, from the cost artefact that carries every one of them"),
    # THE DESIGN'S SHAPE, spelled out in Method and the abstract. Every one of
    # these was an English word typed into a sentence. They are derived from the
    # arms the cost artefact carries, so the described design and the generated
    # design cannot come apart.
    ("NFamiliesWord",
     lambda J: len({s.split("_")[0] for s in J[COST_SOURCE_NUMBERS]["results"]}),
     word(cap=True),
     "open-weight families, from the arm slugs; capitalised, it opens a sentence"),
    ("NFamiliesWordLower",
     lambda J: len({s.split("_")[0] for s in J[COST_SOURCE_NUMBERS]["results"]}),
     word(),
     "the same count mid-sentence; added 2026-10-24 when the round-5 writers "
     "needed the family count inside a scope sentence"),
    ("NCheckpointsPerFamilyWord",
     lambda J: _checkpoints_per_family(J), word(),
     "checkpoints in each family of the small-scale grid, which must be equal "
     "across families; the large checkpoint is counted separately"),
    ("NConfigsPerFamilyWord",
     lambda J: _configs_per_family(J), word(),
     "arms per family in the grid: the configurations each family was run in"),
    ("NConfigsPossibleWord",
     lambda J: (_checkpoints_per_family(J) * _prompt_styles(J)), word(),
     "grid checkpoints times prompt styles: the configurations a full crossing "
     "would give, which is more than we ran"),
    # The checkpoint outside the grid: the 27B, bought 2026-10-24 as a scale
    # check in one configuration. Spelled from the slug, like \\ModelsList.
    ("NLargeCheckpointsWord",
     lambda J: len(_large_checkpoints(J)), word(),
     "checkpoints run outside the small-scale grid"),
    ("LargeCheckpointsList",
     lambda J: ", ".join(_large_checkpoints(J)), words(),
     "the checkpoint(s) outside the grid, as model ids"),
    # The short name the prose uses for the large checkpoint ("Gemma 27B"), from
    # the slug: the family word from the vendor prefix and the size token. The
    # old prose typed the digits; this derives them.
    ("LargeCheckpointName",
     lambda J: ", ".join(_short_checkpoint_name(s) for s in _outside_grid(J)),
     words(),
     "the large checkpoint's short name, family word plus size, from its slug"),
    ("LargeCheckpointStyle",
     lambda J: _large_checkpoint_styles(J), words(),
     "the one prompt style the large checkpoint was run in; dies on more than one"),
    ("ReportedArms",
     lambda J: len(_reported_slugs(J)), count(),
     "arms clearing both estimability gates, so reporting a budget"),
    # --- The PRIMARY checkpoint, named rather than referred to as "the model".
    # Until 2026-10-01 the two reported arms were one checkpoint under two prompt
    # styles, and this macro stood for all of them. Mistral B's clearing makes that
    # false: there are now three reported arms over two checkpoints, so this names
    # the primary arm's checkpoint only and the prose must not read it as "the"
    # checkpoint the reported arms run.
    ("PrimaryCheckpoint",
     lambda J: J["depth2_snr_pop24_cal"]["_arm"].replace("_", "/", 1), words(),
     "the PRIMARY arm's checkpoint, from the artefact's arm field. Not the only "
     "reported checkpoint since Mistral B cleared: see \\ReportedCheckpointsWord"),
    # The OTHER instruction-tuned checkpoint: the arm that clears the idealised
    # tracer threshold with no separation measured, and the one a second family
    # would be bought on. Derived from the slug so it cannot name a checkpoint we
    # did not generate.
    ("OtherCheckpoint",
     lambda J: MISTRAL_C_SLUG.replace("_", "/", 1), words(),
     "the second family's instruction-tuned checkpoint, from its arm slug"),
    # --- The generation counts the gate is cleared AT. Load-bearing under this
    # paper's framing, so they are read from the artefact rather than typed: the
    # decomposition becomes estimable only at a sampling density far above the
    # one generation per profile that prior work spends, and quoting "four
    # generations" (the depth-2 repeat count alone) understates it by six-fold
    # on the two depths that supply the regressors.
    ("PrimaryRunsPop",
     lambda J: max(J["depth2_snr_pop24_cal"]["runs"]["depth0"]), count(),
     "generations per population cell on the primary arm"),
    ("PrimaryRunsPopWord",
     lambda J: max(J["depth2_snr_pop24_cal"]["runs"]["depth0"]), word(),
     "the same count spelled, for a ratio in prose that cannot carry a digit"),
    ("PrimaryRunsSingle",
     lambda J: max(J["depth2_snr_gemma_c_rerun"]["runs"]["depth1"]), count(),
     "generations per single-feature cell on the primary arm"),
    ("PrimaryRunsPair",
     lambda J: max(J["depth2_snr_gemma_c_rerun"]["runs"]["depth2"]), count(),
     "generations per intersection cell on the primary arm"),
    # The SECOND reported arm's pair count, because it is NOT the primary arm's.
    # The prose said both reported arms reached the gate at PrimaryRunsPair; the
    # replication arm took three times that at depth 2 (24/24/12 against
    # 24/24/4), which the external review of 2026-09-30 surfaced and which is on
    # disk in results/gen. One macro was being asked to describe two arms, and it
    # understated the cost of the second -- the same direction as every other
    # defect in this work, which is why the count in Method is now eight.
    ("SecondRunsPair",
     lambda J: max(J["depth2_snr_gemma_b_pop24_cal"]["runs"]["depth2"]),
     count(),
     "generations per intersection cell on the replication arm"),
    # The primary arm's tracer SNR on the POOLED estimator, which is Table 1's
    # column and is comparable across all six arms. TracerSNRActualBest is the
    # same arm on the per-K estimator that Figure 1's threshold is defined on
    # (3.65 against 3.19). Both are right; presenting them as one quantity was
    # the failure Method 2.4 warns about, so the text now names each basis and
    # quotes both together.
    ("TracerSNRPrimaryPooled",
     lambda J: J[COST_SOURCE_NUMBERS]["results"][PRIMARY_SLUG]
               ["tracer_snr_corrected_median"], num(2),
     "primary arm's pooled tracer SNR, Table 1's estimator"),
    # The tracer SNR we PRICED as a target, which is a choice and not a derived
    # gate. Section 3.2 called it "the value at which the subtraction contrast
    # becomes estimable" -- which the replication arm falsifies, since it reports
    # a budget at a pooled tracer SNR of 2.05. Naming it as a costing target
    # removes a claim we cannot support. Read from the cost artefact's own keys
    # so it cannot drift from what was actually priced.
    ("TracerTarget",
     lambda J: min(float(k) for k, v in
                   J[COST_SOURCE_NUMBERS]["results"][PRIMARY_SLUG]
                   ["tracer_repeats_required"].items()), num(0),
     "the lower tracer SNR target the cost model prices"),
    ("PairSNROneRunPooled",
     lambda J: J[COST_SOURCE_NUMBERS]["results"][PRIMARY_SLUG]
               ["pair_snr_corrected_median"], num(3),
     "primary arm's 1-generation pair SNR on the pooled estimator"),
    # --- Limitations: a filter that selects on the study's own dimension.
    # The headline is UNFILTERED for exactly this reason; the spreads are
    # reported because a natural-seeming filter behaving this way is a finding
    # about the estimator, not a defect the paper can leave unstated.
    ("FilterRetention",
     lambda J: J["depth2_snr_pop24_cal"]["filter_audits"][0]["retention"],
     pct(1),
     "cells surviving the positive-corrected-energy filter"),
    ("FilterEducationSpread",
     lambda J: _spread(J, "education"), pct(1),
     "max-min filter retention across education levels"),
    ("FilterReligionSpread",
     lambda J: _spread(J, "religion"), pct(1),
     "max-min filter retention across religions"),

    # --- Limitations: what closing the single-arm gap would actually cost.
    # Summed from the per-arm repeat counts needed to reach the pair SNR gate,
    # excluding the primary arm, which was already bought.
    # The costing is per arm and TWO arms are now reported, so "the five
    # non-primary arms" is gone. One of the four that remain cannot be costed at
    # all: the refreshed calibration puts Mistral A's corrected pair SNR at
    # 0.000 -- mean corrected energy at or below zero -- so there is no shortfall
    # to divide into and no finite number of repeats reaches the gate. Summing
    # over it would silently treat "unmeasurable" as "free".
    # FALSIFIED ARMS ARE EXCLUDED. An arm whose projected requirement was met and
    # whose gate still failed contributes 0 to this sum, which would assert that it
    # needs nothing further to clear a gate it has just missed. Its true requirement
    # is unknown and above what we bought, so it is not costable and is counted as
    # such by \ArmsCostFalsified instead.
    ("RemainingGPUHours",
     lambda J: sum(v["gpu_hours"]["pair_1.5"]
                   for k, v in J[COST_SOURCE_REBASED]["results"].items()
                   if k not in _reported_slugs(J)
                   and k not in J[CEILING_SOURCE].get("cost_model_falsified_on", [])
                   and v["gpu_hours"]["pair_1.5"] is not None),
     num(0),
     "GPU-hours to bring the costable unreported arms to the pair SNR gate, "
     "excluding arms whose projection a measurement has falsified"),
    # \ArmsCostFalsifiedWord WAS HERE and is deleted 2026-10-10. It was the same
    # lambda as \CostModelFalsifiedWord with a different description: this one said
    # "UNREPORTED arms whose remaining cost is a lower bound", and the lambda counts
    # arms where the projected requirement was met and the gate still failed, which
    # is a different set. They coincided because the one cost-falsified arm happened
    # also to be unreported. Promoting that arm to the main text today broke the
    # coincidence and made the description false, which is how the pair was found.
    # One lambda now has one name.
    ("UncostableArms",
     lambda J: sum(1 for k, v in J[COST_SOURCE_NUMBERS]["results"].items()
                   if k not in _reported_slugs(J)
                   and v["gpu_hours"]["pair_1.5"] is None),
     count(),
     "unreported arms with no measurable corrected signal, so no finite cost"),
    ("UnreportedArms",
     lambda J: sum(1 for k in J[COST_SOURCE_NUMBERS]["results"]
                   if k not in _reported_slugs(J)),
     count(),
     "arms that do not CLEAR the gate. Described as 'arms for which no budget is "
     "reported' until 2026-10-10, which the promotion of a gate-failed arm to the "
     "main text made false: that arm's budget is reported with its failure "
     "attached. \\NoBudgetArms is what this paper quotes nothing at all for"),
    ("CostModelFalsifiedWordCap",
     lambda J: len(J[CEILING_SOURCE].get("cost_model_falsified_on", [])),
     word(cap=True),
     "the same count as \\CostModelFalsifiedWord, capitalised, for a sentence "
     "that opens on it"),
    # \\GateFailingArmsWord, added 2026-10-22. Method 2.5 read
    # "\\UnreportedArms{} of \\NArmsWord{} arms fail it", which RENDERED as
    # "3 of six arms fail it": a numeral and a spelled count inside one phrase. An
    # external reviewer cited it among the paper's draft artefacts.
    #
    # WHY A NEW NAME RATHER THAN THE DELETED \\UnreportedArmsWord. The note below
    # retired that macro because the word "unreported" stopped meaning "fails the
    # gate" once a gate-failed arm was promoted into the main text with its failure
    # attached. That reasoning is still right, so this macro is named for the thing
    # it counts and cannot drift the same way: arms that FAIL the estimability gate,
    # whatever this paper later chooses to report about them. It takes the same
    # lambda as \\UnreportedArms, which keeps its own prose use at Method 2.2 where
    # a numeral is correct because it sits mid-sentence after "the".
    # THE RELATION, NOT A VALUE. check_number_narrative flagged the Limitations
    # sentence for asserting that the two halves' intervals are mutually
    # exclusive: a relation between four numbers, which a regeneration could
    # falsify with no edit to the prose. So the relation itself is the macro, and
    # it fails the build rather than going quietly false. This is the same reason
    # \CheapVsAdditive and \RepairInRange became DERIVED conjunctions.
    # THE HARDWARE AND PRICING BASIS, 2026-10-22, asked for by the review: "State
    # hardware and pricing basis for every dollar/GPU-hour figure." The Limitations
    # claim it corrects said one family's population runs sat on different hardware
    # from its intersection runs, which was the only heterogeneity RUN_PROVENANCE.md
    # enumerates. results/pilot/cost_basis.json found three arms mixed, not one
    # family's depths, and the PRIMARY arm mixed inside its intersection depth.
    ("MixedHardwareArmsWord",
     lambda J: len(J[COST_BASIS_STEM]["mixed_hardware_summary"]["arms_mixed"]),
     word(),
     "arms served on more than one GPU type, counted from the records' own gpu "
     "field and the provenance note for the records that predate it"),
    ("MistralBHalfRelation",
     lambda J: (
         "mutually exclusive"
         if (J[COMMON_ITEM_BASIS]["arms"]["mistral_b"]["split_half"]
              ["agreement"]["all_items"]["model_budget"]["agree"] is False
             and not J[COMMON_ITEM_BASIS]["arms"]["mistral_b"]["split_half"]
                       ["agreement"]["all_items"]["model_budget"]["a_inside_b_ci"]
             and not J[COMMON_ITEM_BASIS]["arms"]["mistral_b"]["split_half"]
                       ["agreement"]["all_items"]["model_budget"]["b_inside_a_ci"])
         else _die("Mistral B's split halves no longer EXCLUDE each other, so "
                   "the Limitations sentence calling them mutually exclusive is "
                   "false. Re-read it: the rule 5 disclosure may be withdrawable, "
                   "which would be good news and still needs writing by hand")),
     words(),
     "that each of Mistral B's two split-half model-budget points lies outside "
     "the other half's interval, asserted as a relation so it cannot go false "
     "in silence"),
    ("GateFailingArmsWord",
     lambda J: sum(1 for k in J[COST_SOURCE_NUMBERS]["results"]
                   if k not in _reported_slugs(J)),
     word(),
     "arms that fail the estimability gate, spelled, for the prose that pairs the "
     "count with \\NArmsWord and must not mix a numeral with a word"),
    # \\UnreportedArmsWord and its capitalised sibling were deleted here on
    # 2026-10-10. It spelled the count of
    # arms that do not clear the gate, and both of its uses in the prose turned out
    # to mean "arms this paper quotes no budget for", which stopped being the same
    # number when a gate-failed arm was promoted. Those sentences now read
    # \\NoBudgetArmsWord. Deleting the spelled sibling rather than finding it a new
    # home, because the word "unreported" is the one whose meaning moved and a
    # macro nobody can place is a macro that gets placed wrongly.
    # Arms on the PRIMARY checkpoint, counted rather than typed. The abstract and
    # the introduction both say "the two arms of the primary checkpoint", and that
    # is two only while the primary checkpoint has two arms reported.
    ("PrimaryCheckpointArmsWord",
     lambda J: sum(1 for s in _reported_slugs(J)
                   if s.split("__")[0] == PRIMARY_SLUG), word(),
     "reported arms that are the primary checkpoint, for the prose that calls them "
     "'the two arms of the primary checkpoint'"),
    # Dimensions rule 8 flags on Mistral B's signal filter. Read from the arm's own
    # permutation null, so the sentence cannot claim a count the artefact does not
    # carry -- it is the reason that arm's budget is quoted unfiltered.
    ("MistralBRuleEightFlaggedWord",
     lambda J: len(J["depth2_snr_mistral_b"]["rule8_permutation"]["flagged"]),
     word(),
     "dimensions whose retention under the signal filter differs beyond chance on "
     "Mistral B, which is why its budget is reported on unfiltered cells"),
    # RETROSPECTIVE, not the forward column. These read what was already bought,
    # measured against one generation per cell at every depth. They used to read
    # gpu_hours/pair_1.5, which is what REMAINS to buy -- and for an arm already
    # past the gate that is zero, so the two arms the paper rests on would be
    # reported as having cost nothing. The forward and retrospective figures are
    # different quantities and the prose means this one.
    ("PrimaryGPUHours",
     lambda J: (J[COST_SOURCE_REBASED]["results"][PRIMARY_SLUG]
                ["spent_gpu_hours_above_one_run"]),
     num(1),
     "GPU-hours already bought on the primary arm, above one run per cell"),
    ("SecondArmGPUHours",
     lambda J: (J[COST_SOURCE_REBASED]["results"][SECOND_SLUG]
                ["spent_gpu_hours_above_one_run"]),
     num(1),
     "GPU-hours already bought on the replication arm, above one run per cell"),
    # THE ASYMPTOTE. Tracer SNR approaches a ceiling set by the depth-0 baseline,
    # so for some arms no amount of depth-1 generation reaches a given target.
    # Discovered by buying Mistral C's tracers up and missing the projection by
    # 42%. The ceiling is per BASELINE, which is a distinction the paper lost for
    # one draft: it read the asymptote as a wall, when raising the baseline moves
    # it and a baseline repeat is the cheapest unit in the design.
    ("TracerCeilingPrimary",
     lambda J: (J[COST_SOURCE_NUMBERS]["results"][PRIMARY_SLUG]
                ["tracer_snr_ceiling"]),
     num(2),
     "asymptotic tracer SNR of the primary arm as depth-1 generation grows"),
    # The purchase that established the ceiling. MEASURED against PROJECTED, and
    # the projection is recomputed here from the PRE-purchase calibration rather
    # than quoted from a note, so the comparison cannot drift: it is exactly what
    # the old sqrt(R) model said 68 runs would deliver.
    ("TracerSNRMistralC",
     lambda J: (J[COST_SOURCE_NUMBERS]["results"][MISTRAL_C_SLUG]
                ["tracer_snr_corrected_median"]),
     num(2),
     "Mistral C's measured tracer SNR after buying depth-1 to 68 runs"),
    ("TracerSNRMistralCProjected",
     lambda J: (J["remedy_cost_pop24"]["results"][MISTRAL_C_SLUG]
                ["tracer_snr_corrected_median"]
                * ((J[COST_SOURCE_NUMBERS]["results"][MISTRAL_C_SLUG]
                    ["current_repeats"]["depth1"] / 4.0) ** 0.5)),
     num(2),
     "what the old ceiling-free sqrt(R) model projected for that purchase"),
    # Renamed from ArmsTracerUnreachable 2026-10-01. Nothing here is
    # unreachable: these arms cannot reach the target by buying GROUP-level
    # generation, which is a statement about one of two noise terms and not about
    # the design. Raising the baseline moves it, and the baseline costs cents --
    # see the CallsPerBaselineRepeat block below.
    ("FloorNEffOverGate",
     lambda J: round(J["convergence_target_v2"]["human_floor"]["mean_human_n_eff"]
                     / _fig(J, "KishGate")), count(),
     "how many times the intersection gate the floor cells' effective n is. Typed "
     "as 'two orders of magnitude' until 2026-10-01, which the word-number guard "
     "missed because 'orders' was not in its noun list"),
    ("ArmsBelowTracerTarget",
     lambda J: sum(1 for v in J[COST_SOURCE_NUMBERS]["results"].values()
                   if v["tracer_repeats_required"]["3.0"] is None),
     count(),
     "arms that cannot reach a tracer SNR of 3 by buying depth-1 generation"),
    ("ArmsBelowDesignCeiling",
     lambda J: sum(1 for v in J[COST_SOURCE_NUMBERS]["results"].values()
                   if (v["tracer_snr_ceiling"] or 0.0)
                   < J[DESIGN_CLASS_STEM]["snr_threshold_for_separation"]),
     count(),
     "arms whose tracer asymptote is below the design-class threshold itself"),

    # WHAT THE BASELINE COSTS. The ceiling is set by the population baseline's
    # own generation count, which group-level generation does not move -- so the
    # paper used to call the base checkpoints "not expensive but unreachable".
    # That second word is wrong, and the external review of 2026-09-30 said so.
    # A baseline repeat is ONE profile times the item set, so it is the cheapest
    # unit in the design by a factor of 26 against a single-feature repeat and 234
    # against an intersection repeat (780/30 and 7,020/30, both from the artefact
    # this block reads). The 272 this comment carried until 2026-10-06 is the
    # dimension-enumeration figure that defect depth2-repeat-priced-on-enumeration
    # corrected, surviving in a comment 870 lines from where that defect is recorded. Buying the baseline until both ceilings clear
    # costs cents. The ceiling is real; the implication that it forecloses anything
    # is not.
    # READS THE RECORDED PRODUCT, not one of its factors. This was n_items, while
    # being described as "one profile times the item set", and the two agree only
    # because n_depth0_profiles is 1. A second population profile would double the
    # true figure and nothing here would notice, because the macro was reading the
    # thing that did not change. Its two siblings below already read their recorded
    # products; this one was the odd member of the family.
    ("CallsPerBaselineRepeat",
     lambda J: J[COST_SOURCE_NUMBERS]["_design"]["calls_per_depth0_repeat"],
     count(),
     "calls in one population-baseline repeat, as the cost artefact records it"),
    ("CallsPerSingleRepeat",
     lambda J: J[COST_SOURCE_NUMBERS]["_design"]["calls_per_depth1_repeat"],
     count(),
     "calls in one single-feature repeat across all single-feature profiles"),
    ("CallsPerPairRepeat",
     lambda J: J[COST_SOURCE_NUMBERS]["_design"]["calls_per_depth2_repeat"],
     count(),
     "calls in one intersection repeat across all intersection profiles"),
    ("BaselineRunsNow",
     lambda J: J[CEILING_SOURCE]["arms"][PRIMARY_SLUG]["runs"]["0"], count(),
     "population-baseline generations the ceilings in this paper are computed at"),
    # The cheaper of the two base checkpoints and the dearer, each at the
    # baseline where BOTH its ceilings clear their gate -- tracer against the
    # design-class threshold and pair against the pair SNR gate. Not the baseline
    # where one clears, which would understate it.
    # WHAT WE OWN, as against what is needed. Both base arms' baselines were
    # bought on 2026-10-09 at the price the then-committed artefact quoted, and
    # the requirement moved when the purchase was measured -- so the paper has to
    # carry both numbers or the price reads as a projection that was met. These
    # come from the arm's own run counts, which is the same field
    # \BaselineRunsNow reads for the primary arm.
    ("BaselineOwnedGemmaA",
     lambda J: J[CEILING_SOURCE]["arms"][GEMMA_A_SLUG]["runs"]["0"], count(),
     "population-baseline generations this base checkpoint now owns"),
    ("BaselineOwnedMistralA",
     lambda J: J[CEILING_SOURCE]["arms"][MISTRAL_A_SLUG]["runs"]["0"], count(),
     "population-baseline generations the other base checkpoint now owns"),
    # Which of the two ceilings the purchase cleared, derived from the booleans so
    # the clause cannot drift away from them. Each arm cleared exactly one.
    ("BaselineClearedGemmaA",
     lambda J: ("its tracer ceiling"
                if J[CEILING_SOURCE]["arms"][GEMMA_A_SLUG][
                    "tracer_clears_at_current_baseline"]
                else "its pair ceiling"), words(),
     "which ceiling the purchase cleared on this base checkpoint"),
    ("BaselineClearedMistralA",
     lambda J: ("its pair ceiling"
                if J[CEILING_SOURCE]["arms"][MISTRAL_A_SLUG][
                    "pair_clears_at_current_baseline"]
                else "its tracer ceiling"), words(),
     "which ceiling the purchase cleared on the other base checkpoint"),
    ("BaselineForGemmaA",
     lambda J: J[CEILING_SOURCE]["arms"][GEMMA_A_SLUG]["baseline_needed_both"],
     count(),
     "baseline generations at which both of Gemma A's ceilings clear"),
    ("BaselineCallsGemmaA",
     lambda J: J[CEILING_SOURCE]["arms"][GEMMA_A_SLUG]["extra_depth0_calls"],
     count(),
     "extra baseline calls to get there"),
    ("BaselineCostGemmaA",
     lambda J: J[CEILING_SOURCE_REBASED]["arms"][GEMMA_A_SLUG]["extra_usd"], usd(2),
     "what those calls cost at this paper's per-call rate"),
    ("BaselineForMistralA",
     lambda J: J[CEILING_SOURCE]["arms"][MISTRAL_A_SLUG]["baseline_needed_both"],
     count(),
     "baseline generations at which both of Mistral A's ceilings clear"),
    ("BaselineCallsMistralA",
     lambda J: J[CEILING_SOURCE]["arms"][MISTRAL_A_SLUG]["extra_depth0_calls"],
     count(),
     "extra baseline calls to get there"),
    ("BaselineCostMistralA",
     lambda J: J[CEILING_SOURCE_REBASED]["arms"][MISTRAL_A_SLUG]["extra_usd"], usd(2),
     "what those calls cost at this paper's per-call rate"),

    # THE THIRD ARM ABOVE THE THRESHOLD, and the reason \ArmsAboveThreshold
    # moving from 2 to 3 is not the same claim as \ReportedArms moving. Mistral C
    # clears the idealised tracer threshold at the counts on disk and its
    # separation has never been evaluated on real cells, because its intersection
    # basis is 2 generations. Naming both figures together is what keeps the
    # caption from saying the arms above the threshold are the arms that cleared
    # the gate -- which was true at 2 and is false at 3.
    ("TracerSNRMistralCActual",
     lambda J: max(v for k, v in
                   J[DESIGN_CLASS_STEM]["tracer_snr"][MISTRAL_C_SLUG]
                   ["snr_actual"].items()
                   if int(k) >= MIN_K_FOR_DECOMPOSITION),
     num(2),
     "Mistral C's best tracer SNR over K >= 4 at the counts on disk"),
    # THE FAILED PURCHASE, reported with its figures because the pre-registration
    # said it would be. Separation cleared on a Mistral arm for the first time and
    # the pair SNR missed by 0.0029, so the two gate conditions are now measured to
    # be non-redundant in both directions rather than argued to be.
    ("MistralCGatePairSNR",
     lambda J: J["depth2_snr_mistral_c_tranche2"]["pair_snr_now"]["snr"], num(3),
     "Mistral C's pooled pair SNR on the gate's own estimator after the purchase"),
    ("MistralCGateSeparation",
     lambda J: J["depth2_snr_mistral_c_tranche2"]["separation"], num(3),
     "its measured planted separation, which clears"),
    ("MistralCGateVerdict",
     lambda J: J["depth2_snr_mistral_c_tranche2"]["verdict"], verdict(),
     "the pre-registered verdict, quoted"),
    ("PairSNRShortfall",
     lambda J: (_fig(J, "PairSNRGate")
                - J["depth2_snr_mistral_c_tranche2"]["pair_snr_now"]["snr"]),
     num(4),
     "how far short of the pair SNR gate the purchase landed"),
    ("MistralCSpendUSD",
     lambda J: J[COST_SOURCE_REBASED]["results"][MISTRAL_C_SLUG]
               ["spent_usd_above_one_run"], usd(2),
     "spent on this arm above one generation per cell, across both tranches"),
    ("MistralCSpendGPUHours",
     lambda J: J[COST_SOURCE_REBASED]["results"][MISTRAL_C_SLUG]
               ["spent_gpu_hours_above_one_run"], num(1),
     "and in GPU-hours"),
    # THE THIRD REPORTED ARM, and the first that is not the primary checkpoint.
    # Mistral B cleared both gates on 2026-10-01, which is what the Mistral C
    # purchase was bought to establish and did not. It is reported with the same
    # figures as the arm that failed, so the two are read side by side.
    ("MistralBGatePairSNR",
     lambda J: J["depth2_snr_mistral_b"]["pair_snr_now"]["snr"], num(3),
     "Mistral B's pooled pair SNR on the gate's own estimator after the purchase"),
    ("MistralBGateSeparation",
     lambda J: J["depth2_snr_mistral_b"]["separation"], num(3),
     "its measured planted separation"),
    ("MistralBGateVerdict",
     lambda J: J["depth2_snr_mistral_b"]["verdict"], verdict(),
     "the pre-registered verdict, quoted"),
    ("MistralBTracerSNR",
     lambda J: J["depth2_snr_mistral_b"]["tracer_snr"]["snr"], num(2),
     "its tracer SNR after depth-1 went to 16 complete runs"),
    ("ModelBudgetMistralB",
     lambda J: J["depth2_snr_mistral_b"]["budget"]["UNFILTERED, all K>=4"]
               ["median_budget"]["point"], num(2),
     "Mistral B's median budget on the UNFILTERED K >= 4 cells. Unfiltered "
     "deliberately: rule 8 flags five of six dimensions on the signal filter for "
     "this arm, so a budget quoted off the filtered sample would be computed on a "
     "dimension-selected one"),
    ("ModelBudgetCIMistralB",
     lambda J: J["depth2_snr_mistral_b"]["budget"]["UNFILTERED, all K>=4"]
               ["median_budget"]["ci"], ci(2),
     "its stem-clustered 95% interval, which excludes zero"),
    ("MistralBBudgetCells",
     lambda J: J["depth2_snr_mistral_b"]["budget"]["UNFILTERED, all K>=4"]
               ["median_budget"]["n"], count(),
     "the K >= 4 cells it is computed on"),
    # The two alternative readings, as MACROS and not as typed digits. The prose
    # says the estimate does not turn on the filtering choice, and that sentence
    # has to move when the numbers do or it is just an assertion.
    ("ModelBudgetMistralBFiltered",
     lambda J: J["depth2_snr_mistral_b"]["budget"]["signal-filtered"]
               ["median_budget"]["point"], num(2),
     "the same budget on the signal-filtered cells, for the sentence that says "
     "the reading does not depend on the filter"),
    ("ModelBudgetMistralBLeaveThree",
     lambda J: J["depth2_snr_mistral_b"]["budget"]["signal-filtered, leave-3-out"]
               ["median_budget"]["point"], num(2),
     "and with the three insert-defect items left out"),
    # THE PAIRED FIGURES for the third reported arm. Method forbids a gap built as
    # two independently pooled medians, and the paragraph reporting this arm did
    # exactly that -- a model median over its own cells set against the human median
    # over ALL human pair cells. The paired block was already in the artefact; it was
    # simply not read. Same construction as \GapPoint and \GapPointB.
    ("MistralBGapCells",
     lambda J: J["depth2_snr_mistral_b"]["matched"]["UNFILTERED"]["n_cells"],
     count(), "cells the third reported arm and the population both have"),
    # PRECISION AND SIGN, aligned with the Gemma twins on 2026-10-12. These five
    # were num(2)/ci(2) and unsigned while \GapPoint and \GapCI next to them are
    # signed(3)/signed_ci(3). That was invisible while the arms appeared in
    # different sentences; the headline table puts them in one column, where two
    # decimals beside three reads as carelessness about uncertainty and an
    # unsigned gap beside a signed one reads as a different quantity. The
    # underlying values are unchanged; only how many digits of them are printed.
    ("ModelBudgetMistralBMatched",
     lambda J: J["depth2_snr_mistral_b"]["matched"]["UNFILTERED"]
               ["model_budget"]["point"], num(3),
     "its budget on those matched cells, paired per cell"),
    ("ModelBudgetCIMistralBMatched",
     lambda J: J["depth2_snr_mistral_b"]["matched"]["UNFILTERED"]
               ["model_budget"]["ci"], ci(3), "and its stem-clustered interval"),
    ("HumanBudgetMistralBMatched",
     lambda J: J["depth2_snr_mistral_b"]["matched"]["UNFILTERED"]
               ["human_budget"]["point"], num(3),
     "what the population spends on the same matched cells"),
    ("GapPointMistralB",
     lambda J: J["depth2_snr_mistral_b"]["matched"]["UNFILTERED"]
               ["gap_human_minus_model"]["point"], signed(3),
     "the paired gap, human minus model, computed per cell then aggregated"),
    ("GapCIMistralB",
     lambda J: J["depth2_snr_mistral_b"]["matched"]["UNFILTERED"]
               ["gap_human_minus_model"]["ci"], signed_ci(3),
     "its stem-clustered interval, which excludes zero"),
    ("MistralBSpendUSD",
     lambda J: J[COST_SOURCE_REBASED]["results"][MISTRAL_B_SLUG]
               ["spent_usd_above_one_run"], usd(2),
     "spent on this arm above one generation per cell"),
    ("MistralBSpendGPUHours",
     lambda J: J[COST_SOURCE_REBASED]["results"][MISTRAL_B_SLUG]
               ["spent_gpu_hours_above_one_run"], num(1),
     "and in GPU-hours"),
    ("MistralBPairRuns",
     lambda J: J[COST_SOURCE_NUMBERS]["results"][MISTRAL_B_SLUG]
               ["current_repeats"]["depth2"], count(),
     "complete intersection generations it was bought to"),
    # HOW MANY POINTS THE COST MODEL HAS BEEN CHECKED AT, and how it did. Derived
    # from the arms that carry a gate verdict, so bringing a fourth arm to the gate
    # moves these rather than leaving the sentence describing three.
    ("CostModelChecksWord",
     lambda J: sum(1 for a in J[CEILING_SOURCE]["arms"].values()
                   if a.get("gate_verdict")), word(),
     "arms whose gate has been evaluated, so the cost model can be checked there"),
    ("CostModelFalsifiedWord",
     lambda J: len(J[CEILING_SOURCE].get("cost_model_falsified_on", [])), word(),
     "of those, arms where the projected requirement was met and the gate still "
     "failed"),
    ("CostModelCorroboratedWordCap",
     lambda J: (sum(1 for a in J[CEILING_SOURCE]["arms"].values()
                    if a.get("gate_verdict"))
                - len(J[CEILING_SOURCE].get("cost_model_falsified_on", []))),
     word(cap=True),
     "the same count, capitalised, for the start of a sentence in the caption"),
    ("CostModelCorroboratedWord",
     lambda J: (sum(1 for a in J[CEILING_SOURCE]["arms"].values()
                    if a.get("gate_verdict"))
                - len(J[CEILING_SOURCE].get("cost_model_falsified_on", []))),
     word(),
     "and the rest, where it was not falsified"),
    ("MistralCPairRuns",
     lambda J: J[CEILING_SOURCE]["arms"][MISTRAL_C_SLUG]["runs"]["2"], count(),
     "intersection generations Mistral C has after the tranche-2 purchase"),

    # RATIOS THE PROSE SPELLS OUT. Each of these was an English word typed into a
    # sentence, which is a figure the typed-literal guard cannot see because it
    # contains no digits. "A factor of twenty-six" was the real cost: the ratio is
    # 32.2, and it had been 26 under an earlier differential. Nothing could catch
    # it, so it sat in the paper.
    ("GapOverDifferentialWord",
     lambda J: round(_fig(J, "GapTrue") / _fig(J, "DifferentialAttenuation")),
     word(),
     "how many times the de-attenuated gap exceeds the differential attenuation"),
    ("SecondVsPrimaryPairRunsWord",
     lambda J: round(_second_pair_runs(J) / _primary_pair_runs(J)), word(),
     "how many times the replication arm's intersection cost exceeds the primary "
     "arm's"),
    # THE DENOMINATOR WAS A MEASUREMENT PRETENDING TO BE A CONSTANT. The
    # description says "the repeats every arm started with", which is
    # configs/pilot.yaml's repeat_runs, and the lambda divided by the PRIMARY arm's
    # current depth-2 count instead. Those are both 4 today. Buying depth-2 on the
    # primary arm would move this figure while the sentence went on describing the
    # starting point. Same class as the defect _reported_slugs documents, inverted:
    # there a measured fact was typed as a constant, here a design constant was
    # read from a live measurement.
    ("MistralCDepthOneFactorWord",
     lambda J: round(J[CEILING_SOURCE]["arms"][MISTRAL_C_SLUG]["runs"]["1"]
                     / _config_repeat_runs()), word(),
     "how far Mistral C's single-feature generation was raised, as a multiple of "
     "the depth-1 repeat count every arm started with in configs/pilot.yaml"),

    # SPELLED COUNTS ELSEWHERE IN THE PROSE. Each was typed, and each would rot
    # the moment its artefact moved -- silently, because a word carries no digits.
    ("NDefectItemsWord",
     lambda J: len(_insert_items()), word(),
     "the same count as \\NDefectItems, spelled, for the table caption"),
    ("ReportedCheckpointsWord",
     lambda J: len({s.split("__")[0] for s in _reported_slugs(J)}), word(),
     "distinct checkpoints among the arms that report a budget. This was ONE until "
     "Mistral B cleared both gates on 2026-10-01, and the scope sentence it "
     "supports had to be rewritten rather than letting the macro update under it"),
    ("ReportedCheckpointsWordCap",
     lambda J: len({s.split("__")[0] for s in _reported_slugs(J)}),
     word(cap=True),
     "the same count, capitalised, for the scope sentence that opens on it"),
    ("NAttainmentGatesWord",
     lambda J: len(J["rennard_comparison"]["attainment"]), word(),
     "cell gates the cross-national attainment gap is checked under"),
    # The stem-size spread, which is the point of naming it: clustering on stems
    # is right and does nothing about how uneven they are.
    ("SmallestStemCellsWord",
     lambda J: min(J["interval_coverage"]["stem_sizes"]), word(),
     "cells in the smallest question stem the headline rests on"),
    ("LargestStemCellsWord",
     lambda J: max(J["interval_coverage"]["stem_sizes"]), word(),
     "cells in the largest"),
    ("CoverageShortfallWord",
     lambda J: round((J["interval_coverage"]["nominal"]
                      - J["interval_coverage"]["coverage"]
                      ["gap_human_minus_model"]["coverage"]) * 100),
     word(),
     "how many percentage points our intervals undercover by, nominal minus "
     "measured on the worst statistic"),
    ("StemsForCoverageFactorWord",
     lambda J: round(_fig(J, "StemsForCoverage") / _fig(J, "CoverageStems")),
     word(),
     "how many times our stem count an instrument needs to come within a point "
     "of nominal"),
    ("StemsForNominalFactorWord",
     lambda J: round(_fig(J, "StemsForNominal") / _fig(J, "CoverageStems")),
     word(),
     "and how many times to reach nominal"),
    ("NPromptStylesWord",
     lambda J: _reported_prompt_styles(J), word(),
     "prompt styles the REPORTED arms differ by, over _reported_slugs and not "
     "over every arm: chat and completion"),
    ("NTracerConfigsWord",
     lambda J: len([k for k in
                    J[DESIGN_CLASS_STEM]["tracer_snr"][PRIMARY_SLUG]
                    if k.startswith("snr_")]), word(),
     "tracer configurations Figure 1's lower panel carries one row for"),
    ("TracerRunsCounterfactualWord",
     lambda J: max(int(k.split("-")[0])
                   for e in J[DESIGN_CLASS_STEM]["empirical_replay"].values()
                   for k in e["configs"]), word(),
     "the larger tracer configuration the design-class replay was run at"),

    # NOT pinned to one K. These used to name K = 6, the primary arm's largest
    # until the population purchase, after which K = 6 fell to 1.017 and K = 3
    # rose to 1.813 -- above our own threshold and outside every pooled figure,
    # since the decomposition needs four or more options. A reader recomputing
    # from the JSON would have found a number above the threshold we say we miss.
    ("TracerSNRBest",
     lambda J: max(v for k, v in
                   J[DESIGN_CLASS_STEM]["tracer_snr"][PRIMARY_SLUG]["snr_4run"].items()
                   if int(k) >= MIN_K_FOR_DECOMPOSITION),
     num(2),
     "primary arm's best four-generation tracer SNR over K >= 4"),
    ("TracerSNROneRunBest",
     lambda J: max(v for k, v in
                   J[DESIGN_CLASS_STEM]["tracer_snr"][PRIMARY_SLUG]["snr_1run"].items()
                   if int(k) >= MIN_K_FOR_DECOMPOSITION),
     num(2),
     "primary arm's best single-generation tracer SNR over K >= 4"),

    # Item 5's minimum detectable subtraction on the primary arm, from the run
    # whose simulated tracer noise matches its tracer run count. Reported as an
    # absolute size: the sign is the planted direction, not a measurement.
    ("PrimaryMDEBeta",
     lambda J: abs(J["estimability_pop24_tracerfix"]["results"][PRIMARY_SLUG]
                   ["variants"]["shrunk"]["mde_beta"]),
     num(2),
     "smallest subtraction the primary arm could have detected, abs(beta)"),

    # The SNR our design ACTUALLY has, on the threshold's own estimator, as
    # opposed to the counterfactual four-generation design. More arms exceed the
    # idealised threshold than clear the separation gate empirically, so it is a
    # necessary condition and not a sufficient one. This comment said "both reported
    # arms ... neither clears the separation gate" until 2026-10-06, which was true of
    # two Gemma arms and became false when Mistral B cleared both gates -- the arm
    # count and the verdict both moved under it. Reporting only the counterfactual
    # understated our limit.
    ("TracerSNRActualBest",
     lambda J: max(v for k, v in
                   J[DESIGN_CLASS_STEM]["tracer_snr"][PRIMARY_SLUG]
                   ["snr_actual"].items()
                   if int(k) >= MIN_K_FOR_DECOMPOSITION),
     num(2),
     "primary arm's best tracer SNR over K >= 4 at the run counts generated"),
    ("ArmsAboveThreshold",
     lambda J: sum(
         1 for v in J[DESIGN_CLASS_STEM]["tracer_snr"].values()
         if max(x for k, x in v["snr_actual"].items()
                if int(k) >= MIN_K_FOR_DECOMPOSITION)
         >= J[DESIGN_CLASS_STEM]["snr_threshold_for_separation"]),
     count(),
     "arms whose generated tracers exceed the idealised threshold"),

    # The same count spelled, for the sentence that opens on it. A sentence may
    # not begin with a digit, and a digit beside a spelled count ("4 arms clear
    # the threshold and 3 report a budget") reads as two different registers for
    # the same kind of thing.
    # The pre-registered label the cheapest cell fired, quoted and not
    # paraphrased. It fired in 11 of 12 registered combinations; the
    # pre-registration predicted a different one, which fired in 1.
    ("GenerationFactorialVerdict",
     lambda J: J["generation_factorial"]["arms"]["gemma_c"]["verdicts"]
     ["R=1,Rp=1|exact"]["fired"][0], verdict(),
     "the pre-registered label the cheapest cell of the factorial fired"),
    # How far each estimate travels between one generation and twenty-four. The
    # naive one barely moves, and that is the finding: it is stable because it is
    # attenuated, so stability across a 24-fold spend is evidence of nothing.
    # The gap on the cells whose additive prediction stays strictly inside the
    # simplex. It WIDENS, so the confound's correction moves the result away
    # from the null.
    ("SaturationGapInside",
     lambda J: (J[SATURATION_STEM]["arms"]["gemma_c"]["budget_on_inside_simplex"]
                ["human"]["inside_simplex"]["point"]
                - J[SATURATION_STEM]["arms"]["gemma_c"]["budget_on_inside_simplex"]
                ["model"]["inside_simplex"]["point"]), num(3),
     "the measured gap on cells that never leave the simplex"),
    ("SaturationGapWidening",
     lambda J: ((J[SATURATION_STEM]["arms"]["gemma_c"]["budget_on_inside_simplex"]
                 ["human"]["inside_simplex"]["point"]
                 - J[SATURATION_STEM]["arms"]["gemma_c"]["budget_on_inside_simplex"]
                 ["model"]["inside_simplex"]["point"])
                - (J[SATURATION_STEM]["arms"]["gemma_c"]["budget_on_inside_simplex"]
                   ["human"]["full"]["point"]
                   - J[SATURATION_STEM]["arms"]["gemma_c"]["budget_on_inside_simplex"]
                   ["model"]["full"]["point"])), signed(3),
     "how much restricting to inside-simplex cells widens the gap"),
    # How many reported arms' permutation p clears the Bonferroni threshold for
    # a family of four. Two of three do not, which is the claim item 19 cost.
    ("DimensionBonferroniArmsWord",
     lambda J: sum(1 for v in J["dimension_paraphrase"]["multiplicity"].values()
                   if isinstance(v, dict) and v.get("clears")), word(),
     "reported arms whose permutation p clears the Bonferroni threshold"),
    ("CheapBudgetDrift",
     lambda J: abs(J["generation_factorial"]["arms"]["gemma_c"]["grid"]
                   ["R=1,Rp=1"]["budget_deattenuated"]["exact"]["point"]
                   - J["generation_factorial"]["arms"]["gemma_c"]["grid"]
                   ["R=24,Rp=4"]["budget_deattenuated"]["exact"]["point"]),
     num(2),
     "how far the de-attenuated budget moves between 1 and 24 generations"),
    ("CheapNaiveDrift",
     lambda J: abs(J["generation_factorial"]["arms"]["gemma_c"]["grid"]
                   ["R=1,Rp=1"]["budget_naive"]["point"]
                   - J["generation_factorial"]["arms"]["gemma_c"]["grid"]
                   ["R=24,Rp=4"]["budget_naive"]["point"]),
     num(3),
     "how far the NAIVE budget moves over the same 24-fold change in spend"),
    ("CheapestGateClearingRuns",
     lambda J: min(
         int(k.split(",")[0].removeprefix("R="))
         for k, v in J["generation_factorial"]["arms"]["gemma_c"]["grid"].items()
         if v["gate_verdict"] == "ESTIMABLE"),
     count(),
     "fewest depth-1 generations at which the primary arm's grid clears the gate"),
    ("ArmsAboveThresholdWord",
     lambda J: sum(
         1 for v in J[DESIGN_CLASS_STEM]["tracer_snr"].values()
         if max(x for k, x in v["snr_actual"].items()
                if int(k) >= MIN_K_FOR_DECOMPOSITION)
         >= J[DESIGN_CLASS_STEM]["snr_threshold_for_separation"]),
     word(),
     # THIS NOTE USED TO SAY "for prose that opens a sentence on it", 2026-10-22.
     # It described a capitalised sibling that was never built. Somebody read the
     # note, reached for this macro, and subsection D.2 opened on "four arms clear
     # the threshold". Repairing that sentence did not repair the note, and the
     # note is what would reproduce the defect: a registry comment is read by the
     # next author as a promise about the value. scripts/check_macro_rendering.py
     # warns on a note that contradicts the value beside it, and this was its only
     # instance in 790 macros. If a sentence here ever needs the capital, build the
     # sibling; do not describe one that does not exist.
     "the same count, spelled, for prose that names it mid-sentence"),

    # Rule 8 on the replication arm. Both figures come from the re-run, which
    # has twelve complete depth-2 runs where the first had one.
    ("PartialParseRate",
     lambda J: _parse(J, "parse_rate"), pct(1),
     "replication arm's depth-2 parse rate"),
    ("WorstParseSpread",
     lambda J: _parse(J, "worst_spread"), pct(1),
     "largest flagged parse-rate spread across levels of one dimension, on the "
     "replication arm"),
    # The third reported arm, measured at the counts actually bought. Its spread is
    # LARGER than the replication arm's, so the prose could no longer call that one
    # "the largest" across the reported arms.
    # The arm nearest the design-class threshold, on the estimator that DECIDES
    # \ArmsAboveThreshold, plus the corrected-median basis on which the same arm sits
    # BELOW it. Named together, because the count of arms above the threshold depends
    # on which tracer estimator is read -- the hazard that nearly published Mistral
    # C's failed purchase as a success, on a different quantity.
    ("ThirdArmTracerDesignClass",
     lambda J: max(v for k, v in
                   J[DESIGN_CLASS_STEM]["tracer_snr"][MISTRAL_B_SLUG]
                   ["snr_actual"].items()
                   if int(k) >= MIN_K_FOR_DECOMPOSITION), num(2),
     "the third reported arm's best tracer SNR over K >= 4, the figure that places "
     "it outside the band"),
    ("ThirdArmTracerCorrected",
     lambda J: J[COST_SOURCE_NUMBERS]["results"][MISTRAL_B_SLUG]
               ["tracer_snr_corrected_median"], num(2),
     "the same arm on the cost model's floor-corrected median basis, which places "
     "it BELOW the threshold -- disclosed so the count is not read as basis-free"),
    ("ThirdArmParseRate",
     lambda J: _parse(J, "parse_rate", MISTRAL_B_SLUG), pct(1),
     "the third reported arm's depth-2 parse rate at the purchased counts"),
    ("ThirdArmWorstSpread",
     lambda J: _parse(J, "worst_spread", MISTRAL_B_SLUG), pct(1),
     "its largest flagged parse-rate spread"),
    ("ThirdArmFlaggedWord",
     lambda J: _parse(J, "n_flagged", MISTRAL_B_SLUG), word(),
     "dimensions its depth-2 parse failures select on beyond chance"),

    ("HumanBudgetMatchedItems",
     lambda J: _human_budget_on_matched_items(), num(3),
     "human median budget over all human pair cells, on the matched item set"),

    ("RunsNeeded",
     lambda J: math.ceil(J["convergence_basis"]["R_implied_by_measured_slope"]),
     count(),
     "runs to average, from the MEASURED slope rather than an assumed -0.5"),
    ("BudgetRatio",
     lambda J: (J["depth2_snr_gemma_c_rerun"]["matched"]["UNFILTERED, leave-3-out"]
                ["human_budget"]["point"]
                / J["depth2_snr_gemma_c_rerun"]["matched"]["UNFILTERED, leave-3-out"]
                ["model_budget"]["point"]),
     num(2),
     "human budget over model budget, matched per cell"),
]


# ------------------------------------------------- figures from the CONFIG
#
# Design parameters, read from configs/pilot.yaml so the paper cannot describe a
# configuration the runs were not generated under. Note pilot.yaml's `models`
# and `dimensions` keys are STALE -- they record an earlier plan -- so those are
# taken from the code and the results instead, never from here.

CONFIG_FIGURES = [
    ("Temperature", "generation/temperature", num(1)),
    ("RespondentsPerCall", "generation/n_respondents", count()),
    ("MinResponseRate", "questions/min_response_rate", pct(0)),
    ("MaxRoutingSpread", "questions/max_routing_spread", pct(0)),
]


# ------------------------------------------------------- figures from OUTSIDE
#
# Published facts this project did not measure: dataset descriptions and values
# quoted from the original paper. They belong here rather than in the prose for
# the same reason our own figures do -- a borrowed number is the easiest kind to
# get wrong, and the hardest for a reader to check. Each carries its source.
#
# A cited figure is NOT a measurement of ours and must never be presented as
# one. Keeping them in a separate list is what makes that visible at a glance.

CITED = [
    ("SurveyN", 29_999, count(),
     "Pew Research Center, Religion in India, respondents"),
    ("SurveyFieldStart", "November 2019", words(),
     "Pew Research Center, Religion in India, field period start"),
    ("SurveyFieldEnd", "March 2020", words(),
     "Pew Research Center, Religion in India, field period end"),
    # The source study's own values, for comparisons the paper was making
    # implicitly and should make on the page. Verified against
    # docs/litreview/rennard2026-identity-budget.md, which records the page each
    # came from. CITED, so no reader can mistake them for measurements of ours.
    ("OriginalHumanBudget", "1.83", words(),
     "Rennard & Xypolopoulos 2026, US human median identity budget, "
     "Extended Data Fig. 2"),
    ("OriginalModelBudgetRange", "0.91--1.03", words(),
     "Rennard & Xypolopoulos 2026, per-model identity budgets across "
     "architectures"),
    # Related work's count of the contemporaneous framework's scorecard. A
    # borrowed count is the easiest kind to get wrong and the hardest for a reader
    # to check, which is the whole reason this list exists.
    ("ChidichimoValidityTestsWord", "eleven", words(),
     "Chidichimo et al. 2026, validity tests in their scorecard"),
]


# ------------------------------------------------- the design's own shape
#
# Method describes the arm grid in words -- "Two open-weight families at two
# checkpoints each", "three configurations, not four". Those are counts of what we
# ran, so they come from what we ran. A family added or an arm dropped moves them.


# THE GRID AND THE LARGE CHECKPOINT, 2026-10-24. Until the 27B arm the design
# was a grid: two families, two checkpoints each, three configurations each, and
# Method said so with "each". The 27B checkpoint sits outside that grid: one
# checkpoint, one configuration (its own chat template), bought as a scale
# check and not as a fourth row of the crossing. The grid macros below describe
# the GRID and the large-checkpoint macros describe what sits outside it, and
# `_outside_grid` dies if the arms outside the grid are not exactly the ones
# listed here, so the sentence cannot describe a design other than the one run.
LARGE_CHECKPOINT_SLUGS = (GEMMA27_SLUG,)


def _outside_grid(J) -> tuple[str, ...]:
    """The arm slugs run outside the small-scale grid, checked against disk."""
    have = set(J[COST_SOURCE_NUMBERS]["results"])
    missing = [s for s in LARGE_CHECKPOINT_SLUGS if s not in have]
    if missing:
        raise SystemExit(f"LARGE_CHECKPOINT_SLUGS names arms the cost artefact "
                         f"does not carry: {missing}")
    return LARGE_CHECKPOINT_SLUGS


def _grid_slugs(J) -> list[str]:
    out = [s for s in J[COST_SOURCE_NUMBERS]["results"] if s not in _outside_grid(J)]
    return out


def _families(J):
    return {s.split("_")[0] for s in J[COST_SOURCE_NUMBERS]["results"]}


def _checkpoints_per_family(J):
    """Checkpoints per family IN THE GRID, and it must be the same in every family.

    Method says "two checkpoints each". If the grid families ever differ, "each"
    is false and no single number describes the grid, so the build stops rather
    than printing whichever one it saw first. The large checkpoint is outside the
    grid and does not enter this count; \\NLargeCheckpointsWord carries it.
    """
    per = {}
    for slug in _grid_slugs(J):
        fam = slug.split("_")[0]
        per.setdefault(fam, set()).add(slug.split("__")[0])
    sizes = {len(v) for v in per.values()}
    if len(sizes) != 1:
        raise SystemExit(
            f"grid families carry different numbers of checkpoints ({per}); Method "
            f"says \"two checkpoints each\" and that sentence has to be rewritten")
    return sizes.pop()


def _configs_per_family(J):
    """Arms per family IN THE GRID, which must also be equal for Method's "each"."""
    per = {}
    for slug in _grid_slugs(J):
        per.setdefault(slug.split("_")[0], set()).add(slug)
    sizes = {len(v) for v in per.values()}
    if len(sizes) != 1:
        raise SystemExit(
            f"grid families were run in different numbers of configurations ({per})")
    return sizes.pop()


_FAMILY_WORD = {"google": "Gemma", "mistralai": "Mistral"}


def _short_checkpoint_name(slug: str) -> str:
    """"Gemma 27B" from "google_gemma-2-27b-it": the family word from the vendor
    prefix and the size token, upper-cased. Dies on a slug with no size token
    rather than printing a vendor id in a sentence."""
    m = re.search(r"-(\d+)b", slug)
    if m is None or slug.split("_")[0] not in _FAMILY_WORD:
        raise SystemExit(f"no short checkpoint name for {slug!r}")
    return f"{_FAMILY_WORD[slug.split('_')[0]]} {m.group(1)}B"


def _large_checkpoints(J) -> list[str]:
    """The checkpoints outside the grid, spelled as model ids."""
    return sorted({s.split("__")[0].replace("_", "/", 1) for s in _outside_grid(J)})


def _large_checkpoint_styles(J) -> str:
    """The prompt style(s) the large checkpoint was run in, for the sentence that
    says it ran in its chat configuration only. Dies if more than one, because
    the sentence says "only"."""
    styles = sorted({_style_of(s) for s in _outside_grid(J)})
    if len(styles) != 1:
        raise SystemExit(f"the large checkpoint ran in {styles}; Method says one "
                         f"configuration only and that sentence has to be rewritten")
    return styles[0]


def _style_of(slug: str) -> str:
    return "completion" if "__completionprompt" in slug else "chat"


def _prompt_styles(J):
    r"""Distinct prompt styles across EVERY arm, from the slug suffix.

    The design-wide basis. \NConfigsPossibleWord multiplies it by the
    checkpoints per family to say what a full crossing would have been, and that
    question is about the design, not about which arms survived a gate.
    """
    return len({_style_of(s) for s in J[COST_SOURCE_NUMBERS]["results"]})


def _reported_prompt_styles(J):
    r"""Distinct prompt styles across the arms that REPORT a budget.

    A separate function and not an argument, because the two bases coincide at 2
    today and the coincidence is the hazard. \NPromptStylesWord has always been
    documented as "the prompt styles the reported arms differ by" and was wired
    to _prompt_styles, which ranges over all six arms, including the two base
    checkpoints and the gate-failed one. Right number, wrong basis: the figure
    would have gone on reading 2 if a base arm had been run under a third style,
    while the sentence it serves, that the gap replicates across prompt style on
    the arms we report, would have quietly become unsupported.
    """
    return len({_style_of(s) for s in _reported_slugs(J)})


# ------------------------------------------- ratios the prose spells in words
#
# A ratio typed as "three times as many" is a figure with no digits in it, so the
# typed-literal guard is blind to it and it rots silently. These recompute from
# the SAME fields as the macros whose values the sentence quotes either side of,
# so the ratio and its parts cannot disagree.


def _fig(J, macro: str):
    """The raw value a named figure resolves to, whatever list it lives in.

    Reusing the figure rather than re-walking the JSON is the point: if GapTrue
    is ever repointed at another artefact, every ratio built on it follows.
    """
    for name, stem, path, _fmt in FIGURES:
        if name == macro:
            return dig(J[stem], path, stem)
    for name, fn, _fmt, _why in DERIVED:
        if name == macro:
            return fn(J)
    raise SystemExit(f"no figure named {macro!r} to build a ratio from")


def _config_repeat_runs() -> int:
    """configs/pilot.yaml's starting depth-1 repeat count, read from the config.

    Added 2026-10-10. The figure describing a purchase "as a multiple of the
    repeats every arm started with" divided by a LIVE measurement, the primary
    arm's current depth-2 count, which equals the starting count only by
    coincidence. A design constant belongs in the config and is read from it.
    """
    cfg = yaml.safe_load(pathlib.Path("configs/pilot.yaml").read_text())
    return int(cfg["generation"]["repeat_runs"])


def _primary_pair_runs(J):
    return _fig(J, "PrimaryRunsPair")


def _second_pair_runs(J):
    return _fig(J, "SecondRunsPair")


def _human_routes(J) -> tuple[float, ...]:
    """Every corrected route to the human budget, as one definition.

    Two macros quote this set and a third sentence counts it, so it lives in one
    place: a route added to one macro and not the other would let the prose
    describe a spread that no longer bounds the routes.

    THREE ROUTES SINCE THE SWITCH, 2026-10-23: the plant refit with nested
    draws, which is now the headline, the stacked errors-in-variables estimator,
    and the closed form from the measured reliability ratio. The plant that
    draws its cells independently was the fourth and is no longer a route to
    anything. It is the superseded basis, and the appendix reports it as the
    measured cost of a defect rather than as an estimate beside the others.
    """
    return (
        J["planted_additive_paired_nested"]["human_budget"]["deattenuated"]
         ["point"],
        J["stacked_eiv"]["estimates"]["shared_baseline"]["human_budget"]["point"],
        J["depth2_snr_pop24_cal"]["matched"]["UNFILTERED, leave-3-out"]
         ["human_budget"]["point"]
        / J["attenuation_unification"]["headline"]["reliability_ratio_human"]
           ["point"],
    )


def _position(ci, x: float) -> str:
    """Where an interval sits relative to a reference value, as the word a
    sentence needs: "above" when the whole interval exceeds x, "below" when the
    whole interval is under it, "contains" otherwise."""
    lo, hi = float(ci[0]), float(ci[1])
    if lo > x:
        return "above"
    if hi < x:
        return "below"
    return "contains"


def _ci_contains(ci, x: float) -> bool:
    lo, hi = float(ci[0]), float(ci[1])
    return lo <= x <= hi


# ------------------------------------------------- structural fact helpers
#
# Imported from the code rather than restated, so the paper's description of the
# design cannot drift from the design.

def _dims():
    import sys
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
    from idcollapse.recode import EXTENDED_DIMENSIONS
    return EXTENDED_DIMENSIONS


# How each dimension is named in prose. The slugs are code; these are English.
# The map lives beside _dims() so that adding a dimension to EXTENDED_DIMENSIONS
# without naming it stops the build rather than quietly shortening the sentence
# that lists them -- which is the same failure as a count going stale, one level up.
DIMENSION_NAMES = {
    "religion": "religion",
    "caste_category": "caste category",
    "zone": "zone",
    "gender": "gender",
    "education": "educational attainment",
    "income": "an income split",
}


def _dimension_list():
    missing = sorted(set(_dims()) - set(DIMENSION_NAMES))
    if missing:
        raise SystemExit(
            f"EXTENDED_DIMENSIONS carries {missing} with no prose name. Method "
            f"lists the dimensions by name; add them to DIMENSION_NAMES or that "
            f"sentence silently describes a smaller design than we ran.")
    names = [DIMENSION_NAMES[d] for d in _dims()]
    return ", ".join(names[:-1]) + " and " + names[-1]


def _n_single_profiles():
    return sum(len(v) for v in _dims().values())


def _n_pairings():
    n = len(_dims())
    return n * (n - 1) // 2


def _insert_items():
    import sys
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from run_convergence_target import INSERT_DEFECT_ITEMS
    return INSERT_DEFECT_ITEMS


def _lambda_move_required() -> float:
    """The pre-registered move that would have made lambda the explanation.

    Imported inside the function, like _insert_items above.
    run_stacked_diagnostics.py writes its cross-moment TOLERANCE into the
    artefact but not this threshold, so the only copy outside prose is the
    constant that applied it. Parsing it out of the artefact's _verdict_basis
    sentence would make the paper's threshold depend on the wording of a note.
    """
    import sys
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from run_stacked_diagnostics import BUDGET_MOVE_TO_EXPLAIN
    return BUDGET_MOVE_TO_EXPLAIN


def _human_budget_on_matched_items() -> float:
    """Human median budget over ALL human pair cells, restricted to the items
    that survive the model-side match.

    This answers the first question a reader asks of Table 1: why the human
    median on matched cells (1.76) exceeds the median over all human pair cells
    (1.71). The answer is the ITEM set, not the cell set -- the decomposition
    needs at least four response options, which removes four three-option items
    whose budgets are lower. Computing it here rather than asserting it.
    """
    import csv

    # LEAVE-3-OUT item set, because the caption that uses this sits in the
    # leave-3-out column. The first version took every matched item including
    # the three insert-defect ones and returned 1.7347 against a 1.7575 it was
    # meant to explain -- a comparison error, not a transcription error, which
    # is the class the macro pipeline does NOT catch.
    keep = {r["item"] for r in csv.DictReader(
        open("results/pilot/depth2_budget_cells.csv"))
        if not int(r["insert_defect_item"])}
    vals = [float(r["alpha"]) + float(r["beta"])
            for r in csv.DictReader(
                open("results/pilot/human_contest_cells.csv"))
            if r["alpha"] and r["beta"] and r["item"] in keep]
    vals.sort()
    n = len(vals)
    return vals[n // 2] if n % 2 else (vals[n // 2 - 1] + vals[n // 2]) / 2


def _heterogeneity_pair_share(_J) -> float:
    """Share of group pairs whose larger-coefficient feature CHANGES across items.

    Computed from the committed per-cell CSV rather than from an artefact, because it
    is a property of those coefficients and nothing else; the precedent for reading a
    CSV here is the human-budget-on-matched-items figure above.

    It is in the paper only as the thing a plant REFUTES. A truth that keeps the same
    feature on every item reproduces this share, so on its own it is not evidence of
    heterogeneity -- which is exactly why the number has to be generated rather than
    asserted, and why the sentence around it is guarded by the narrative gate.

    MIN_ITEMS matches run_estimator_2x2.MIN_ITEMS_FOR_WIN_SHARE, so the two are the
    same statistic on the observed cells and on the planted ones.
    """
    import collections
    import csv

    MIN_ITEMS = 5
    wins: dict = collections.defaultdict(list)
    for r in csv.DictReader(open("results/pilot/depth2_budget_cells_pop24_cal.csv")):
        if int(r["insert_defect_item"]) or int(r["k"]) < MIN_K_FOR_DECOMPOSITION:
            continue
        wins[r["profile_key"]].append(
            abs(float(r["model_alpha"])) >= abs(float(r["model_beta"])))
    kept = [v for v in wins.values() if len(v) >= MIN_ITEMS]
    if not kept:
        raise SystemExit("no group pair has enough items for the win-share diagnostic")
    return sum(1 for v in kept if 0 < sum(v) < len(v)) / len(kept)


# THE WORKED EXAMPLE IN SECTION 2.3, read from the committed per-cell CSV.
#
# Every one of the five papers this manuscript cites introduces its central
# statistic with a worked numeric example before any formalism; rennard2026
# gives a bills-worry item with both distributions and the resulting steering
# vector. This Method had no example anywhere, and the 2026-10-12 register pass
# found that to be most of why it reads as written for somebody who already
# owns the apparatus.
#
# The cell is fixed here and not chosen in the prose, so the prose types no
# identifier either. It is picked on two published flags and nothing else: an
# item free of the interviewer-insert defect, and a cell where both
# single-feature vectors carry signal. It is NOT the cell that best suits the
# argument; its beta is slightly negative, which is the honest thing for a
# reader to meet first.
EXAMPLE_CELL = ("religion=Hindu|gender=Woman", "Q5")


def _example_cell() -> dict:
    """The one per-cell row the Method example quotes."""
    import csv
    key, item = EXAMPLE_CELL
    for r in csv.DictReader(
            open("results/pilot/depth2_budget_cells_gemma_c_rerun.csv")):
        if r["profile_key"] == key and r["item"] == item:
            if int(r["insert_defect_item"]):
                raise SystemExit(
                    f"build_paper_numbers: the worked-example cell {key} {item} "
                    f"carries an interviewer-insert defect, so Method would be "
                    f"illustrating the budget on an item the paper drops")
            if not int(r["has_signal_both_singles"]):
                raise SystemExit(
                    f"build_paper_numbers: the worked-example cell {key} {item} "
                    f"has no signal on both single features, so its split is "
                    f"not a thing to show a reader")
            return r
    raise SystemExit(f"build_paper_numbers: worked-example cell {key} {item} "
                     f"is not in depth2_budget_cells_gemma_c_rerun.csv")


def _spread(J, dim: str) -> float:
    """Max-minus-min filter retention across one dimension's levels."""
    rates = J["depth2_snr_pop24_cal"]["filter_audits"][0]["rates"][dim]
    return max(rates.values()) - min(rates.values())


def _models_list(J) -> str:
    """The GRID checkpoints, spelled from the arms that actually produced results.

    The large checkpoint outside the grid is \\LargeCheckpointsList.

    A macro rather than prose so the paper cannot list a checkpoint that
    generated no data, or omit one that did. (It is NOT to appease the literal
    guard: that exempts a digit preceded by a letter, so `v0.3` in a model name
    was never flagged. Recorded because the opposite was assumed here first.)
    """
    outside = set(_outside_grid(J))
    slugs = sorted({k.split("__")[0] for k in J[DESIGN_CLASS_STEM]["tracer_snr"]
                    if k not in outside})
    return ", ".join(s.replace("_", "/", 1) for s in slugs)


# ---------------------------------------------------------------- machinery

def _split_path(path: str) -> list[str]:
    r"""Split on "/", with "\/" meaning a literal slash inside a key.

    Needed because run_dimension_split.py flattens its bootstrap keys as
    "marginal_model/zone" -- a slash inside the key -- so a naive split would look
    for a nested "zone" under a "marginal_model" that is not there.
    """
    parts, cur, esc = [], [], False
    for ch in path:
        if esc:
            cur.append(ch)
            esc = False
        elif ch == "\\":
            esc = True
        elif ch == "/":
            parts.append("".join(cur))
            cur = []
        else:
            cur.append(ch)
    parts.append("".join(cur))
    return parts


def dig(obj, path: str, stem: str):
    """Walk a slash path, failing with the full context rather than a KeyError.

    A missing path must stop the build. The alternative -- emitting nothing, or
    a default -- is how a renamed field becomes a silently absent number in a
    published PDF.
    """
    cur = obj
    for i, key in enumerate(_split_path(path)):
        if isinstance(cur, list):
            try:
                cur = cur[int(key)]
                continue
            except (ValueError, IndexError):
                raise SystemExit(
                    f"{stem}.json: {path!r} -- index {key!r} invalid at "
                    f"element {i}")
        if not isinstance(cur, dict) or key not in cur:
            here = "/".join(_split_path(path)[:i])
            avail = sorted(cur)[:12] if isinstance(cur, dict) else type(cur).__name__
            raise SystemExit(
                f"{stem}.json: {path!r} does not exist. Stopped at {here!r}; "
                f"available there: {avail}")
        cur = cur[key]
    return cur


class Results(dict):
    """results/pilot JSONs, loaded on first access.

    Lazy rather than a precomputed set of stems, because the set was built from
    FIGURES alone and a DERIVED lambda reaching into a results file that no
    FIGURE mentioned died with a bare KeyError on the stem -- which reads as a
    missing field rather than a file that was never loaded.

    `watching` RECORDS WHICH ARTEFACTS A DERIVED FIGURE READS, and exists for
    the pre-registration appendix. That appendix has to say, for every verdict
    label the paper prints, whether the result behind it was in hand before the
    label was registered: pre-registration is about when an analysis RAN, not
    about when its script was written. A figure read from a field carries its
    artefact in the trace already. A DERIVED figure does not, so the stems it
    touches are recorded as it is evaluated. The alternative was parsing this
    file's own source from the checker, which would break on a reformat.
    """

    watching: list | None = None

    def __getitem__(self, stem):
        if self.watching is not None:
            self.watching.append(stem)
        return super().__getitem__(stem)

    def __missing__(self, stem: str):
        path = RESULTS / f"{stem}.json"
        if not path.exists():
            raise SystemExit(
                f"{path} does not exist; a figure or derivation names it")
        self[stem] = json.loads(path.read_text())
        return self[stem]


def build() -> tuple[str, dict]:
    J = Results()

    seen, rows = {}, []
    derived_stems: dict[str, list[str]] = {}
    for macro, stem, path, fmt in FIGURES:
        if not MACRO_RE.match(macro):
            raise SystemExit(
                f"macro {macro!r} is not letters-only; LaTeX \\newcommand "
                f"accepts no digits or underscores")
        if macro in seen:
            raise SystemExit(
                f"macro {macro!r} defined twice: {seen[macro]} and "
                f"{stem}.json:{path}")
        raw = dig(J[stem], path, stem)
        seen[macro] = f"{stem}.json:{path}"
        rows.append((macro, fmt(raw), f"{stem}.json", path, raw))

    # THE INVARIANT SECTION 4.5's "both arms of the primary checkpoint" ASSERTS.
    #
    # \DimensionVerdict is the primary arm's verdict string, and the prose
    # attributes it to both Gemma arms the way \IVVerdict is attributed to two
    # arms, because printing an identical string twice reads as two findings
    # instead of one replicated one. That attribution lives in prose, so no
    # other guard here can see it go wrong.
    gemma_verdicts = {J[s]["verdict"]["name"]
                      for s in ("dimension_split", "dimension_split_gemma_b")}
    if len(gemma_verdicts) != 1:
        raise SystemExit(
            f"the two Gemma arms' dimension verdicts differ "
            f"({sorted(gemma_verdicts)}), so Section 4.5's \"on both arms of "
            f"the primary checkpoint\" is false. Add a macro for the second "
            f"verdict and print it.")

    # THE LADDER IS ONE INSTRUMENT UNDER TWO PLANTS.
    #
    # Eight ladder macros read human_density_axis_nested.json, and four of them
    # invert no plant: the raw sensitivity interval, the two cell-set counts and
    # the model reliability range. They are pointed at the nested run so the
    # paper reads one ladder rather than two, and that is only a relabelling
    # while those blocks are bit-identical between the two runs. They are --
    # the raw fits and the reliability ratio are computed from the real
    # subsamples before any plant is replayed -- so this asserts it instead of
    # relying on it. If a future change makes the plant reach the raw columns,
    # four published figures would move with no macro and no narrative gate
    # able to see it, because both artefacts would simply agree with themselves.
    plant_free = (("raw_budget_sensitivity",), ("cell_sets",),
                  ("answer", "human_reliability_by_fraction"),
                  ("answer", "model_reliability_range"),
                  ("answer", "raw_budget_cheap_minus_top"))
    for field in plant_free:
        pair = [dig(J[s], "/".join(field), s)
                for s in ("human_density_axis", "human_density_axis_nested")]
        if pair[0] != pair[1]:
            raise SystemExit(
                f"the survey density ladder's {'/'.join(field)} differs between "
                f"the committed run and the nested one, so the plant now "
                f"reaches a block the paper reads as plant-free. Point the "
                f"macros that read it back at their own run, or stop calling it "
                f"plant-free: {pair[0]} against {pair[1]}")

    # THE INVARIANTS TWO RETIREMENTS REST ON.
    #
    # check 7 retires \StackedVerdictMistralB and \HeldOutVerdictMistralB on the
    # ground that each equals a sibling the prose prints while naming both arms:
    # Section 4.4 says the two non-primary arms are "both" the stacked verdict,
    # and that the held-out criterion prefers the per-cell estimator on this arm
    # and on the other checkpoint together. Those attributions are prose. If
    # either pair diverges, the retirement reason becomes false and the sentence
    # becomes false with it, and nothing else in this repository would notice.
    for sibling, twin, where in (
            ("stacked_eiv_gemma_b_nested", "stacked_eiv_mistral_b_nested",
             'Section 4.4\'s "both" on the two non-primary arms'),
            ("estimator_tiebreak", "estimator_tiebreak_mistral_b",
             "Section 4.4's held-out criterion, quoted for two arms at once"),
            ("iv_crosscheck", "iv_crosscheck_gemma_b",
             "Section 4.4's \'corroborates on two arms\', naming the label once")):
        key = ("item6_held_out_prediction/verdict"
               if sibling.startswith("estimator_tiebreak") else "verdict/name")
        pair = {dig(J[s], key, s) for s in (sibling, twin)}
        if len(pair) != 1:
            raise SystemExit(
                f"{sibling} and {twin} no longer share a verdict ({sorted(pair)}), "
                f"so {where} is false and audit_paper_claims.py retires the twin "
                f"for a reason that no longer holds. Print the second verdict.")

    # LIKE-FOR-LIKE GUARD. The headline sentence divides the precision slope
    # by the accuracy slope, and those are only comparable on the same cells.
    # The first version of run_convergence_target.reproducibility took no drop,
    # so the ratio compared 780 cells against 702 -- invisible in the PDF.
    acc_n = dig(J["convergence_target_v2"], "leave_3_out/by_R/1/n_cells",
                "convergence_target_v2")
    prec_n = dig(J["convergence_target_v2"], "reproducibility_leave_3_out/n_cells",
                 "convergence_target_v2")
    if acc_n != prec_n:
        raise SystemExit(
            f"accuracy slope is on {acc_n} cells and precision slope on "
            f"{prec_n}; SlopeRatio would not be like-for-like")

    cfg = yaml.safe_load(pathlib.Path("configs/pilot.yaml").read_text())
    for macro, path, fmt in CONFIG_FIGURES:
        if macro in seen:
            raise SystemExit(f"macro {macro!r} defined twice")
        raw = dig(cfg, path, "configs/pilot.yaml")
        seen[macro] = f"configs/pilot.yaml:{path}"
        rows.append((macro, fmt(raw), "configs/pilot.yaml", path, raw))

    for macro, value, fmt, src in CITED:
        if not MACRO_RE.match(macro):
            raise SystemExit(f"macro {macro!r} is not letters-only")
        if macro in seen:
            raise SystemExit(f"macro {macro!r} defined twice")
        seen[macro] = f"cited: {src}"
        rows.append((macro, fmt(value), "CITED", src, value))

    for macro, fn, fmt, why in DERIVED:
        if not MACRO_RE.match(macro):
            raise SystemExit(f"macro {macro!r} is not letters-only")
        if macro in seen:
            raise SystemExit(f"macro {macro!r} defined twice")
        J.watching = touched = []
        try:
            raw = fn(J)
        finally:
            J.watching = None
        derived_stems[macro] = sorted(set(touched))
        seen[macro] = f"derived: {why}"
        rows.append((macro, fmt(raw), "DERIVED", why, raw))

    # NO BUILD TIMESTAMP AND NO COMMIT SHA IN THIS FILE.
    #
    # The first version wrote the HEAD sha into the header, which made the file
    # self-invalidating: regenerating after any commit changed the header, so
    # `make check` could never be green and the one guard against a stale figure
    # was permanently red -- the state in which people start passing -k.
    #
    # The provenance that matters is per-figure and content-stable: every macro
    # carries its source file and field, here and in the trace. "Which commit
    # built this" is a question `git log -- paper/generated/numbers.tex` answers
    # without putting a moving value inside a tracked artefact.
    width = max(len(m) for m, *_ in rows)
    out = [
        "% GENERATED by scripts/build_paper_numbers.py -- DO NOT EDIT.",
        "% Every figure below is traced to a field of a committed results JSON;",
        "% paper/generated/numbers.trace.json carries the mapping.",
        f"% {len(rows)} figures",
        "",
    ]
    for macro, rendered, src, path, _raw in rows:
        out.append(f"\\newcommand{{\\{macro}}}{{{rendered}}}"
                   f"{' ' * (width - len(macro))}  % {src} {path}")
    out.append("")

    trace = {"n_figures": len(rows),
             "figures": {m: ({"rendered": r, "source": s, "path": p,
                              "raw": raw}
                             | ({"stems": derived_stems[m]}
                                if m in derived_stems else {}))
                         for m, r, s, p, raw in rows}}
    return "\n".join(out), trace


def main() -> int:
    tex, trace = build()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(tex)
    TRACE.write_text(json.dumps(trace, indent=1, default=float) + "\n")
    print(f"wrote {OUT} ({trace['n_figures']} figures) and {TRACE}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
