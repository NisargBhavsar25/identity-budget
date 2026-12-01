#!/usr/bin/env python
"""Is the HUMAN de-attenuation stable where it is quoted? A density axis built by
thinning respondents, because the human instrument cannot be split.

PRE-REGISTERED in docs/PILOT.md, "a density axis for the human side, by
subsampling respondents" (2026-10-14). Prompted by an external reader's third
reply: "corrected where it is stable" is currently shown for the MODEL only.

THE ASYMMETRY THIS EXISTS FOR
-----------------------------
`scripts/run_deattenuated_gap.py` states it in its own docstring: "the human
instrument is one sample of respondents and has no run index to split". The model
has a generation axis, so `run_correction_invariance.py` can show its correction
stopping as spend rises. The human limb has no such axis, so the "about two" in
"about one against about two" is as correction-dependent as the "about one" and
is untested. The instrument cannot be split, but it CAN be thinned, and thinning
is the only direction available.

WHAT IS COMPUTED
----------------
At each registered respondent fraction f in (1/32, 1/8, 1/2, 1), for each of 20
registered draws:

  1. The human contest cells are rebuilt from the subsampled frame through
     `idcollapse.groundtruth.build_cells` -- which applies the committed
     effective-n gate per cell through `idcollapse.recode.kish_effective_n` --
     and the per-cell budget is refitted through
     `idcollapse.geometry.decompose_with_residual` at the committed collinearity
     gate. Both gates and the survey weights are the committed ones. The weights
     are carried into the subsample, so EFFECTIVE n falls faster than raw n.

  2. The RAW human budget: the stem-clustered median of alpha + beta over the
     headline cell set, which is the aggregation `run_deattenuated_gap.py`
     performs on `human_budget` in depth2_budget_cells_pop24_cal.csv. Matched
     exactly, not reinvented -- `reproduce_raw_column` asserts all 1,223
     committed per-cell values and the pooled median come back to ZERO absolute
     difference before anything else runs.

  3. The CORRECTED human budget: the two-point calibration line REFIT at that
     density, under both plant variants, through `planted_replay.ArmReplay`. The
     human plant's regressor noise is an analytic multinomial at each cell's own
     effective n (`planted_replay._multinomial_var`, `_draw`), so it follows the
     subsample without being told to -- but the line is refit rather than
     borrowed, because a borrowed line would hand the thinned column a
     reliability it does not have.

CELLS HELD COMMON, as `run_correction_invariance.py` holds them across the model
grid. The common set is the cells identified at EVERY density -- here at every
one of the 80 (fraction, draw) pairs -- not the union and not the full sample's
set. At f = 1/32 roughly half the headline cells fall below the effective-n gate
before the collinearity gate applies at all, so corrections at different
densities would otherwise sit on different cells. Every column is reported twice,
on its own cell set and on the common set, exactly as that file reports its own.

THE TWO THINGS THE BOOTSTRAP CANNOT SEE, and why both are printed
-----------------------------------------------------------------
The interval is a plain 2.5/97.5 percentile of a bootstrap clustered on canonical
question stems (rule 4), paired across adjacent fractions with ONE stem multiset
serving both columns so the correlation between them is carried rather than
assumed away; `se_if_columns_independent` is printed beside it so the size of the
quadrature error is visible. That bootstrap resamples STEMS, not respondents, so
it cannot see which respondents were drawn -- exactly as the model side's
bootstrap cannot see which generation was bought (memory: "bootstrap cannot see
the purchase"). The spread of the corrected estimate ACROSS the twenty draws is
therefore reported beside the within-draw interval at every fraction, and
`spread_the_prose_must_quote` names whichever is larger.

THE CEILING SIMULATIONS ARE SKIPPED, and the budget does not want them. In
`scripts/run_human_contest.py` the coefficients come from `score_pair` at line
156 and the budget is `identified.alpha + identified.beta` at line 198; the four
`additive_ceiling*` calls at lines 162-177 feed only the `ceiling*` columns.
The headline budget this file reproduces does not pass through that script at
all: it is `decompose_with_residual` on the human vectors, which is what
`run_selection_sweep.human_rows` does and what reproduces the committed column to
zero. No Monte-Carlo additive ceiling is computed here. The win rate and the
percent-of-attainable are therefore NOT on this axis, and that is a scope
statement rather than a saving.

NOTHING IS RE-DECIDED. The tolerance is `run_planted_additive`'s two planted
truths, half their separation, imported rather than typed. The MDE multiplier is
`run_collapse_floor.MDE_MULTIPLIER`. No gate moves, no fraction is added after
the fact and no second ladder is tried. This run DISCLOSES.

Append-only: writes to --out, never mutates an existing artefact.
"""
from __future__ import annotations

import argparse
import collections
import csv
import hashlib
import json
import pathlib
import sys
import time

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from planted_replay import ARMS, ArmReplay, headline_cells
from run_attenuation_unification import (median_reliability, pool_energy,
                                         tracer_rows)
from run_calibration_curve import (VARIANTS, bootstrap_line, guarded_summary,
                                   intervals_overlap, paired_delta,
                                   reference_row, shared_draws)
from run_calibration_uncertainty import median_over, stem_index
from run_collapse_floor import MDE_MULTIPLIER, stem_boot
from run_generation_factorial import within_calibrated_range
from run_mixture_baseline import CONFIG, MIN_K_FOR_DECOMPOSITION
from run_planted_additive import (ADDITIVE_TRUTH, COLLAPSE_TRUTH,
                                  PLANTS_BY_TRUTH, PlantSetup,
                                  two_point_calibration)

from idcollapse.geometry import decompose_with_residual
from idcollapse.groundtruth import build_cells, option_codes
from idcollapse.provenance import bases_for
from idcollapse.recode import EXTENDED_DIMENSIONS, build_extended_dimensions

ARM_KEY = "gemma_c"
QUESTION_SET = pathlib.Path("results/pilot/question_set.json")
PLANTED = pathlib.Path("results/pilot/planted_additive.json")
PAIRED = pathlib.Path("results/pilot/planted_additive_paired.json")
# The headline plant's refit, pre-registered 2026-10-23. Read only under
# --human-nested, where its nested leg is the reproduction precondition: if the
# ladder's loop cannot rebuild the anchors that artefact published, the two
# loops have drifted and the ladder is nesting something else.
NESTED_HEADLINE = pathlib.Path("results/pilot/planted_additive_nested.json")
NESTED_PAIRED = pathlib.Path(
    "results/pilot/planted_additive_paired_nested.json")
UNIFICATION = pathlib.Path("results/pilot/attenuation_unification.json")
INVARIANCE = pathlib.Path("results/pilot/correction_invariance.json")
DEFAULT_OUT = pathlib.Path("results/pilot/human_density_axis.json")
NESTED_OUT = pathlib.Path("results/pilot/human_density_axis_nested.json")

# ---- the registered ladder, fixed in docs/PILOT.md before this file existed --
# "Respondent fractions f = 1/32, 1/8, 1/2, 1, drawn without replacement from the
# full sample" and "Twenty independent draws per fraction". Written as exact
# binary fractions so the 32-fold span is exact.
FRACTIONS = (1.0 / 32.0, 1.0 / 8.0, 1.0 / 2.0, 1.0)
DRAWS = 20

# The tolerance, DERIVED and not chosen: half the separation between the two
# planted truths, per the amendment in docs/PILOT.md ("the invariance licence
# needs a tolerance", 2026-10-14). Nothing in the answer enters it.
TAU = 0.5 * (ADDITIVE_TRUTH - COLLAPSE_TRUTH)

# Equality, not closeness, for the reproduction preconditions. The committed
# figures came out of these same functions on this same seed, so they reproduce
# bit for bit; a tolerance would let a near-copy pass.
REPRODUCE_TOL = 0.0

FRACTION_LABELS = {f: ("1" if f == 1.0 else f"1/{int(round(1.0 / f))}")
                   for f in FRACTIONS}


def model_regressor_counts():
    """The depth-0/1 run counts of the model grid's columns, read not typed.

    `correction_invariance.json` keys its committed series by the column labels
    `build_paper_tables.GRID_COLUMNS` prints -- "R=1,Rp=1", "R=1,Rp=4",
    "R=4,Rp=4", "R=24,Rp=4" -- so the regressor counts the model axis spans are
    the distinct R values in those keys. Parsed from the artefact rather than
    written here, so the reliability comparison cannot quietly span a different
    axis than the paper's table does.
    """
    keys = json.loads(INVARIANCE.read_text())[
        "_the_comparison_the_reviewer_read"]["committed_cell_count_by_column"]
    out = set()
    for k in keys:
        out.add(int(k.split(",")[0].split("=")[1]))
    return tuple(sorted(out))


# ---------------------------------------------------------------------------
# Pure helpers. Everything here is a function of its arguments and is driven by
# tests/test_human_density_axis.py on input whose answer is known by
# construction, with no access to data/raw/.
# ---------------------------------------------------------------------------

def derive_rng(seed, *parts) -> np.random.Generator:
    """One generator per labelled purpose, from the config seed only.

    The convention is `correction_invariance.json`'s `_seed_derivation`:
    sha256(config_seed : <script> : <label>). Seeds live in configs/, never
    inline, so the only entropy here is `seed`.
    """
    tag = ":".join(["human_density_axis", *(str(p) for p in parts)])
    h = hashlib.sha256(f"{seed}:{tag}".encode()).hexdigest()
    return np.random.default_rng(int(h[:16], 16))


def ladder_indices(n_total: int, fractions, rng) -> dict:
    """{fraction: sorted row positions}, NESTED, drawn without replacement.

    One permutation of the frame per replicate; fraction f takes its first
    round(f * n_total) positions. Three properties, each load-bearing:

      * WITHOUT REPLACEMENT, which the registration fixes. A permutation prefix
        contains no respondent twice, which `test_ladder_no_replacement` checks
        rather than trusting.
      * NESTED across the ladder within a replicate. This is a disclosed
        interpretation of the registration and not something it states. It is
        forced at the top rung anyway -- f = 1 IS the full frame, so every
        smaller draw is a subset of it whatever is done -- and it makes the
        per-replicate adjacent difference paired on respondents as well as on
        stems, which is the only way the across-draw spread OF A DIFFERENCE means
        anything. The twenty draws at any one fraction remain independent of each
        other, which is what "twenty independent draws per fraction" requires.
      * SORTED, so the subsample is a row selection and not a reordering: every
        downstream weighted distribution is order-invariant, and sorting makes
        that visible instead of merely true.
    """
    if n_total <= 0:
        raise ValueError(f"an empty frame has no ladder, got n_total={n_total}")
    order = rng.permutation(int(n_total))
    out = {}
    for f in fractions:
        if not 0.0 < f <= 1.0:
            raise ValueError(f"a respondent fraction must lie in (0, 1], got {f}")
        k = int(round(f * n_total))
        if k <= 0:
            raise ValueError(f"fraction {f} selects no respondents from "
                             f"{n_total}")
        out[f] = np.sort(order[:k])
    return out


def common_cells(keysets) -> list:
    """The cells identified at EVERY column, as a sorted list.

    Not the union, which would ask a thinned column for cells it never
    identified, and not the full sample's set, which is the largest and so would
    silently BE the union. `run_correction_invariance.py` holds its model columns
    common the same way and for the same reason.
    """
    sets = [set(k) for k in keysets]
    if not sets:
        raise ValueError("no columns: there is nothing to intersect")
    out = set(sets[0])
    for s in sets[1:]:
        out &= s
    return sorted(out)


def classify_pair(summary, tau: float = TAU) -> dict:
    """The registered three-outcome rule, applied to one paired interval.

    docs/PILOT.md, "the invariance licence needs a tolerance" (2026-10-14):

      1. MOVED                 -- the interval EXCLUDES zero.
      2. STABLE_AT_TOLERANCE   -- the interval lies ENTIRELY INSIDE [-tau, tau].
      3. INCONCLUSIVE          -- neither: it contains zero and also admits a
                                  drift beyond tau. Nothing is shown, and it must
                                  not be counted as stability.

    THE TWO OUTCOMES OVERLAP AND THE REGISTRATION DOES NOT SAY WHICH WINS. An
    interval that excludes zero and also lies inside [-tau, tau] satisfies both
    1 and 2. It is classified MOVED, in the order the registration lists its
    outcomes and because outcome 1 is described there as "what the committed
    field already detects" -- the resolved-difference test that already exists.
    That is the conservative reading: it can only make an onset harder to claim,
    never easier. `excludes_zero` and `interval_within_tolerance` are both
    returned as primitives so the ambiguity is visible in the artefact and a
    reader can see every pair it could bind on, and `_rule_ambiguity` says so in
    words. No rule is invented here and no threshold moves.
    """
    if summary is None:
        return {"label": "NOT_MEASURED", "excludes_zero": None,
                "interval_within_tolerance": None, "tau": float(tau),
                "_why": "no interval was computed for this pair"}
    ci = summary.get("ci")
    if ci is None or not summary.get("interval_well_defined", True):
        return {"label": "NOT_MEASURED", "excludes_zero": None,
                "interval_within_tolerance": None, "tau": float(tau),
                "_why": (summary.get("degenerate")
                         or "the interval is not well defined")}
    lo, hi = float(ci[0]), float(ci[1])
    excludes_zero = bool(lo > 0.0 or hi < 0.0)
    inside = bool(lo >= -tau and hi <= tau)
    if excludes_zero:
        label = "MOVED"
    elif inside:
        label = "STABLE_AT_TOLERANCE"
    else:
        label = "INCONCLUSIVE"
    return {"label": label, "excludes_zero": excludes_zero,
            "interval_within_tolerance": inside, "tau": float(tau),
            "_rule_ambiguity": (
                "MOVED and STABLE_AT_TOLERANCE are not disjoint as registered; "
                "an interval excluding zero while lying inside the tolerance is "
                "called MOVED here, which is the conservative reading. Both "
                "primitives are reported so the reading can be checked"),
            "_why": ("the interval excludes zero" if excludes_zero else
                     "the interval lies entirely inside the tolerance" if inside
                     else "the interval contains zero and admits a drift beyond "
                          "the tolerance")}


def onset_fraction(labels, fractions):
    """The cheapest fraction above which EVERY adjacent pair is stable.

    `labels` is one label per adjacent pair, in ladder order: labels[i] is the
    pair fractions[i] -> fractions[i+1]. The onset is the cheapest fractions[i]
    such that every label from i upward is STABLE_AT_TOLERANCE. An INCONCLUSIVE
    pair disqualifies an onset exactly as a MOVED pair does, per the
    registration, and the dearest fraction is not a candidate because it has
    nothing above it. None means the series does not settle anywhere in this
    ladder and the paper claims human-side stability nowhere -- which is the
    registration's outcome 2 and a finding, not a failure.
    """
    if len(labels) != len(fractions) - 1:
        raise ValueError(f"{len(labels)} adjacent labels against "
                         f"{len(fractions)} fractions")
    for i in range(len(labels)):
        if all(lab == "STABLE_AT_TOLERANCE" for lab in labels[i:]):
            return fractions[i]
    return None


def paired_columns_delta(idx, col_a, col_b, draws, *, what):
    """Paired stem-clustered interval on (median b - median a). Pure.

    `col_a` and `col_b` are two columns' per-cell values over the SAME cell rows
    in the same order, `idx` is that row index from `stem_index`, and `draws` is
    one shared list of stem multisets. Both columns are re-medianed on each drawn
    multiset, so the difference is bootstrapped whole and the correlation between
    the columns is carried; `run_calibration_curve.paired_delta` then reports the
    SE quadrature on independent columns would have given beside it.
    """
    a = np.asarray(col_a, float)
    b = np.asarray(col_b, float)
    if a.shape != b.shape:
        raise ValueError(f"paired columns must share their rows: {a.shape} "
                         f"against {b.shape}")
    sa = np.array([median_over(a, idx, d) for d in draws])
    sb = np.array([median_over(b, idx, d) for d in draws])
    got = paired_delta(sa, sb, float(np.median(a)), float(np.median(b)),
                       what=what)
    return got


def spread(values) -> dict:
    """The across-draw spread of a point estimate: sd, range and percentiles.

    Reported beside every within-draw interval. The bootstrap resamples stems,
    so it cannot see which respondents were drawn; this can see nothing else.
    """
    v = np.asarray([x for x in values if x is not None and np.isfinite(x)],
                   float)
    if v.size == 0:
        return {"n_draws": 0, "sd": None, "min": None, "max": None,
                "p2_5": None, "p97_5": None, "range": None, "mean": None,
                "median": None}
    lo, hi = (float(x) for x in np.percentile(v, [2.5, 97.5]))
    return {"n_draws": int(v.size),
            "sd": float(np.std(v, ddof=1)) if v.size > 1 else 0.0,
            "min": float(v.min()), "max": float(v.max()),
            "p2_5": lo, "p97_5": hi, "range": float(v.max() - v.min()),
            "mean": float(v.mean()), "median": float(np.median(v))}


def build_answer(per_fraction, pairs, onsets, reliability, raw_insensitive):
    """The flat block a table builder reads without re-deriving anything.

    Booleans and points only: every field here is lifted from a block computed
    above, never recomputed, so the table and the body cannot disagree.
    """
    out = {}
    for variant in VARIANTS:
        labs = [pairs[variant][k]["classification"]["label"] for k in pairs["_order"]]
        onset = onsets[variant]
        top = per_fraction[1.0][variant]
        out[variant] = {
            "human_correction_has_an_onset": onset is not None,
            "onset_fraction": onset,
            "onset_fraction_label": (None if onset is None
                                     else FRACTION_LABELS[onset]),
            "adjacent_classifications": dict(zip(pairs["_order"], labs,
                                                 strict=True)),
            "every_adjacent_pair_stable": all(l == "STABLE_AT_TOLERANCE"
                                              for l in labs),
            "any_adjacent_pair_moved": any(l == "MOVED" for l in labs),
            "any_adjacent_pair_inconclusive": any(l == "INCONCLUSIVE"
                                                  for l in labs),
            "corrected_at_full_sample_common_cells":
                top["corrected_common"]["point"],
            "corrected_at_full_sample_own_cells":
                top["corrected_own"]["point"],
            "corrected_at_full_sample_excludes_collapse_truth":
                top["corrected_common_vs_collapse"]["resolved"],
            "corrected_at_full_sample_contains_additive_truth":
                top["corrected_common_vs_additive"]["label"] == "CONTAINS",
            "corrected_at_onset_common_cells": (
                None if onset is None
                else per_fraction[onset][variant]["corrected_common"]["point"]),
            "corrected_at_onset_excludes_collapse_truth": (
                None if onset is None
                else per_fraction[onset][variant][
                    "corrected_common_vs_collapse"]["resolved"]),
            "measured_within_calibrated_range": {
                FRACTION_LABELS[f]: per_fraction[f][variant][
                    "calibrated_range"]["measured_within_calibrated_range"]
                for f in FRACTIONS},
            "cheapest_fraction_inside_its_own_calibrated_range": next(
                (FRACTION_LABELS[f] for f in FRACTIONS
                 if per_fraction[f][variant]["calibrated_range"][
                     "measured_within_calibrated_range"]), None),
            "registered_outcome": (
                "1 -- an onset at or below the full sample"
                if onset is not None else
                "2 -- no onset anywhere in the ladder; the stability claim is "
                "MODEL-ONLY and must be written in those words"),
        }
    out["raw_budget_insensitive_to_density"] = raw_insensitive["insensitive"]
    out["raw_budget_cheap_minus_top"] = raw_insensitive["point"]
    out["raw_budget_registered_outcome_3_applies"] = raw_insensitive["insensitive"]
    out["across_draw_spread_exceeds_within_draw_interval"] = {
        FRACTION_LABELS[f]: {
            v: {"common_cells": (per_fraction[f][v][
                    "spread_the_prose_must_quote"] == "across_draw"),
                "own_cells": (per_fraction[f][v][
                    "spread_the_prose_must_quote_own_cells"] == "across_draw")}
            for v in VARIANTS}
        for f in FRACTIONS}
    out["_across_draw_note"] = (
        "per leg, because the two disagree. The common leg carries 11 stems, so "
        "its within-draw interval is wide and usually dominates; the own-cell "
        "leg is on the paper's own 22-stem basis, and there the respondent draw "
        "is the larger term at the thinned end. Where either is true the prose "
        "must quote the across-draw spread for that leg")
    out["cell_set_shift_common_minus_own"] = {
        FRACTION_LABELS[f]: {v: per_fraction[f][v]["cell_set_shift"][
            "common_minus_own"] for v in VARIANTS}
        for f in FRACTIONS}
    out["human_reliability_by_fraction"] = {
        FRACTION_LABELS[f]: reliability["human"][FRACTION_LABELS[f]]["point"]
        for f in FRACTIONS}
    out["model_reliability_range"] = reliability["model"]["range"]
    out["human_range_spans_at_least_the_model_range"] = reliability[
        "human_span_covers_model_span"]
    out["_what_a_table_reads"] = (
        "one block per calibration plant variant, plus the three cross-cutting "
        "facts: whether the raw budget moves with density at all, whether the "
        "across-draw spread is the one to quote, and where the thinned "
        "instrument's reliability lands against the model axis's")
    return out


# ---------------------------------------------------------------------------
# The instrument, rebuilt at one density.
# ---------------------------------------------------------------------------

def load_frame(cfg):
    """(df, dims, items) for the full frame, read once.

    `items` is built on the FULL frame and held fixed down the ladder. That is
    deliberate and necessary: `option_codes` derives an item's response space
    from the codes OBSERVED in the frame it is given, so a thinned frame in which
    some option went unobserved would silently have a smaller K -- a different
    simplex, a different cosine and a cell the headline CSV's k would no longer
    match. Holding the response space at the full frame's keeps the subsample a
    sample of the same instrument.
    """
    import pyreadstat

    sav = pathlib.Path(cfg["data"]["pew_india_sav"])
    if not sav.exists():
        raise FileNotFoundError(f"{sav} not found. See docs/DATA.md.")
    df, meta = pyreadstat.read_sav(str(sav))
    dims = build_extended_dimensions(df)
    items = {}
    for e in json.loads(QUESTION_SET.read_text())["items"]:
        var = e["var"]
        labels = meta.value_labels.get(meta.variable_to_label.get(var, ""), {})
        observed = {c for c in labels if (df[var] == c).any()}
        substantive, index = option_codes(labels, observed)
        items[var] = (e["stem"], index, len(substantive) + 1)
    return df, dims, items


def profile_lists():
    """The single and pair profiles `run_planted_additive.human_side` builds."""
    names = list(EXTENDED_DIMENSIONS)
    singles = [((d, l),) for d in names for l in EXTENDED_DIMENSIONS[d]]
    pairs = [((a, la), (b, lb))
             for i, a in enumerate(names) for b in names[i + 1:]
             for la in EXTENDED_DIMENSIONS[a] for lb in EXTENDED_DIMENSIONS[b]]
    return singles, pairs


def human_side_at(df, dims, items, rows, gate, singles, pairs):
    """`run_planted_additive.human_side`, on a subsample of the frame.

    The same three `build_cells` calls, the same keys and the same committed gate
    -- the only difference is that the frame is a row selection. `build_cells`
    applies the effective-n gate through `recode.kish_effective_n` on the
    subsample's own weights, which is why effective n falls faster than raw n.
    Reads nothing and writes nothing; returns aggregate cell statistics only.
    """
    sdf, sdims = df.iloc[rows], dims.iloc[rows]
    pop = {c.item: (c.p, c.n_eff)
           for c in build_cells(sdf, sdims, items, [()], gate=gate)}
    s1 = {(c.key, c.item): (c.p, c.n_eff)
          for c in build_cells(sdf, sdims, items, singles, gate=gate)}
    s2 = {("|".join(sorted(c.key.split("|"))), c.item): (c.p, c.n_eff)
          for c in build_cells(sdf, sdims, items, pairs, gate=gate)}
    return pop, s1, s2


def raw_fits(cells, hpop, h1, h2, cgate):
    """{(profile_key, item): (stem, budget, n_eff)} over the headline cell set.

    The acceptance rules and the estimator are `run_selection_sweep.human_rows`'s
    and `run_planted_additive.plant_fits`'s human branch, in the headline cell
    order: a cell needs a population vector, a pair vector, both singles, a
    matching K, and a basis that clears the collinearity gate.
    """
    out = {}
    for key, item, stem, k in cells:
        parts = key.split("|")
        skey = "|".join(sorted(parts))
        if item not in hpop or (skey, item) not in h2:
            continue
        hA, hB = h1.get((parts[0], item)), h1.get((parts[1], item))
        if hA is None or hB is None:
            continue
        pm = hpop[item][0]
        if not (len(hA[0]) == len(hB[0]) == len(pm) == k):
            continue
        got = decompose_with_residual(h2[(skey, item)][0] - pm,
                                      hA[0] - pm, hB[0] - pm, cgate)
        if got is None:
            continue
        out[(key, item)] = (stem, float(got[0] + got[1]),
                            float(h2[(skey, item)][1]))
    return out


def prune(cells, hpop, h1, h2):
    """Drop every human cell no headline cell can reach.

    The full pair map is 7,020 cells over six dimensions; the headline set is
    1,223. Keeping only what the replay and the reliability can index holds 80
    densities in memory at once. No value is altered.
    """
    want_pop, want_1, want_2 = set(), set(), set()
    for key, item, _stem, _k in cells:
        parts = key.split("|")
        want_pop.add(item)
        want_2.add(("|".join(sorted(parts)), item))
        for p in parts:
            want_1.add((p, item))
    return ({i: v for i, v in hpop.items() if i in want_pop},
            {k: v for k, v in h1.items() if k in want_1},
            {k: v for k, v in h2.items() if k in want_2})


def fits_by_cell(replay, side, plant, variant, reps, rng, nested=False):
    """`planted_replay.ArmReplay.fits`, keeping each fit's CELL as well as its stem.

    The body is that method's, line for line, over the same `draws` generator in
    the same order; the only addition is the `(key, item)` the common-cell
    restriction needs. `main` asserts it returns bit-identically what `fits`
    returns on the same seed, so this cannot drift into a near-copy.

    `nested` goes straight through to `draws`, which documents it. It is the
    survey-side refit registered on 2026-10-23: each rung of this ladder carries
    its own two-point plant, so every rung inherited the construction the
    headline plant replaced, and this is the second of the two plants that
    registration names.
    """
    a_true, b_true = plant
    keys, stems, vals, clipped, n_try = [], [], [], 0, 0
    for d in replay.draws(side, (a_true, b_true), variant, reps, rng,
                          nested=nested):
        clipped += d.clipped
        n_try += 1
        if not d.ok:
            continue
        got = decompose_with_residual(d.t, d.u, d.v,
                                      collinearity_gate=replay.cgate)
        if got is None:
            continue
        keys.append((d.key, d.item))
        stems.append(d.stem)
        vals.append(got[0] + got[1])
    return keys, stems, np.asarray(vals, float), clipped / max(n_try, 1)


def reliability_at(cells4, hpop, h1, h2, cgate):
    """The human reliability ratio on one density's cells.

    `run_attenuation_unification.tracer_rows` with side="human" builds one row
    per (cell, feature) carrying (signal energy, own analytic multinomial error
    energy at that cell's effective n, baseline error energy), and
    `median_reliability` aggregates it the way the committed headline aggregates
    it -- median over tracers on the replay basis, which is
    `PRIMARY_AGGREGATION`. Both functions are imported, so this is the committed
    quantity at a different density and not a second definition of it.
    """
    setup = PlantSetup(d1=None, pool1=None, pool2=None, R1=1, R2=1,
                       cells=cells4, hpop=hpop, h1=h1, h2=h2, cgate=cgate)
    stems, rows = tracer_rows(setup, "human", None, {}, {}, r_own=1, r_shared=1)
    if rows.size == 0:
        return None, 0
    return float(median_reliability(rows)), int(rows.shape[0])


# ---------------------------------------------------------------------------
# The reproduction preconditions. Each aborts.
# ---------------------------------------------------------------------------

def reproduce_raw_column(fits, cells_path, committed_median, rng, n_boot):
    """The f = 1 raw column against the committed per-cell figures and median.

    A density axis whose top rung does not reproduce the committed measurement is
    measuring something else, so this is a precondition and not a diagnostic.
    Tolerance is ZERO: the committed `human_budget` column and this one are the
    same estimator on the same vectors, with no Monte Carlo anywhere between
    them, so they agree bit for bit or one of them is wrong.
    """
    worst, missing, n = 0.0, [], 0
    for r in csv.DictReader(open(cells_path)):
        if r["insert_defect_item"] != "0" or int(r["k"]) < MIN_K_FOR_DECOMPOSITION:
            continue
        n += 1
        got = fits.get((r["profile_key"], r["item"]))
        if got is None:
            missing.append((r["profile_key"], r["item"]))
            continue
        worst = max(worst, abs(got[1] - float(r["human_budget"])))
    stems = [v[0] for v in fits.values()]
    vals = [v[1] for v in fits.values()]
    med = stem_boot(stems, vals, rng, n=n_boot, stat=np.median)
    return {"n_committed_cells": n, "n_reproduced": len(fits),
            "n_missing": len(missing), "missing_first": missing[:5],
            "worst_abs_diff_per_cell": worst,
            "committed_pooled_median": committed_median,
            "rebuilt_pooled_median": med["point"],
            "abs_diff_pooled_median": abs(med["point"] - committed_median),
            "tolerance": REPRODUCE_TOL,
            "_source": ("per-cell: human_budget in "
                        f"{cells_path}; pooled: "
                        "planted_additive_paired.json human_budget/measured/"
                        "point, which run_planted_additive.py's MEASURED dict "
                        "quotes to four places as 1.7433"),
            "ok": bool(worst <= REPRODUCE_TOL and not missing
                       and abs(med["point"] - committed_median) <= REPRODUCE_TOL)}


def reproduce_nested_anchors(cfg, replay, reps, n_boot):
    """`planted_additive_nested.json`'s nested leg, rebuilt through this loop.

    The refit's own stream: one generator per leg from
    sha256(config_seed : "planted_additive_nested" : leg), consumed additive
    then collapse, each replay followed by a stem bootstrap. Reproducing those
    two anchors here is what proves `ArmReplay.draws(nested=True)` is the same
    construction `plant_fits(nested=True)` published, which is the one thing a
    port of a construction into a second loop has to establish. Tolerance is
    zero.

    It uses `plant_fits` for the rebuild and `fits_by_cell` for the identity
    probe, so both halves of the claim are checked: that the published numbers
    come back, and that the keyed loop this file uses is the loop that produced
    them.
    """
    from run_planted_additive import plant_fits
    from run_planted_additive_nested import derive_seed

    setup = PlantSetup(d1=replay.d1, pool1=replay.pool1, pool2=replay.pool2,
                       R1=max(max(v[2] for v in replay.d1.values()), 1),
                       R2=max(max(v[2] for v in replay.d2.values()), 1),
                       cells=[(c[0], c[1], c[2], c[3]) for c in replay.cells],
                       hpop=replay.hpop, h1=replay.h1, h2=replay.h2,
                       cgate=replay.cgate)
    rng = np.random.default_rng(
        derive_seed(int(cfg["seed"]), "planted_additive_nested", "nested"))
    got = {}
    for tname, truth in (("additive", ADDITIVE_TRUTH),
                         ("collapse", COLLAPSE_TRUTH)):
        stems, vals, _clip = plant_fits(setup, "human", None,
                                        PLANTS_BY_TRUTH[truth], reps, rng,
                                        nested=True)
        got[tname] = stem_boot(stems, vals, rng, n=n_boot,
                               stat=np.median)["point"]
    published = json.loads(NESTED_HEADLINE.read_text())["legs"]["nested"]
    want = {t: published[t]["point"] for t in ("additive", "collapse")}
    worst = max(abs(got[t] - want[t]) for t in want)

    probe = derive_rng(cfg["seed"], "fits_by_cell_identity_nested")
    _k1, s1, v1, c1 = fits_by_cell(replay, "human",
                                   PLANTS_BY_TRUTH[ADDITIVE_TRUTH], "exact", 2,
                                   probe, nested=True)
    probe2 = derive_rng(cfg["seed"], "fits_by_cell_identity_nested")
    s2, a2, b2, c2 = replay.fits("human", 1.0, 1.0, "exact", 2, probe2,
                                 nested=True)
    identical = bool(list(s1) == list(s2) and c1 == c2
                     and np.array_equal(v1, np.asarray(a2) + np.asarray(b2)))
    return {
        "published_anchors": want, "rebuilt_anchors": got,
        "worst_abs_diff_anchor": worst,
        "fits_by_cell_is_the_refits_loop": identical,
        "n_keyed_fits_probed": len(v1),
        "tolerance": REPRODUCE_TOL,
        "_source": f"{NESTED_HEADLINE}, legs/nested",
        "_stream": ('sha256(config_seed : "planted_additive_nested" : '
                    '"nested"), consumed additive then collapse with one '
                    "10,000-draw stem bootstrap after each replay"),
        "ok": bool(worst <= REPRODUCE_TOL and identical),
    }


def reproduce_committed_line(cfg, replay, pop0, reps, n_boot):
    """The committed human calibration anchors, by replaying the committed stream.

    `run_planted_additive.main` seeds one generator from the config seed and then
    consumes it in a fixed order -- depth0/additive/model, depth0/additive/human,
    depth0/collapse/model, depth0/collapse/human -- with a 10,000-draw
    `stem_boot` after each replay. Reproducing the human anchors therefore means
    reproducing that order INCLUDING the model replays and the bootstraps, which
    is what this does. Tolerance is zero.

    It also pins `fits_by_cell` against `ArmReplay.fits` on an independent seed,
    so the keyed loop this file uses everywhere else is the committed loop.
    """
    from run_planted_additive import plant_fits

    setup = PlantSetup(d1=replay.d1, pool1=replay.pool1, pool2=replay.pool2,
                       R1=max(max(v[2] for v in replay.d1.values()), 1),
                       R2=max(max(v[2] for v in replay.d2.values()), 1),
                       cells=[(c[0], c[1], c[2], c[3]) for c in replay.cells],
                       hpop=replay.hpop, h1=replay.h1, h2=replay.h2,
                       cgate=replay.cgate)
    rng = np.random.default_rng(cfg["seed"])
    got = {}
    for tname, truth in (("additive", ADDITIVE_TRUTH),
                         ("collapse", COLLAPSE_TRUTH)):
        for side in ("model", "human"):
            stems, vals, _clip = plant_fits(setup, side, pop0,
                                            PLANTS_BY_TRUTH[truth], reps, rng)
            g = stem_boot(stems, vals, rng, n=n_boot, stat=np.median)
            if side == "human":
                got[tname] = g["point"]

    committed = json.loads(PLANTED.read_text())["results"]["depth0"]
    want = {t: committed[t]["human"]["point"] for t in ("additive", "collapse")}
    line = two_point_calibration(got["collapse"], got["additive"])
    want_line = json.loads(PAIRED.read_text())["_calibration"]["human"]

    # fits_by_cell against the committed fits(), on a seed neither anchor uses.
    probe = derive_rng(cfg["seed"], "fits_by_cell_identity")
    k1, s1, v1, c1 = fits_by_cell(replay, "human", PLANTS_BY_TRUTH[ADDITIVE_TRUTH],
                                  "exact", 2, probe)
    probe2 = derive_rng(cfg["seed"], "fits_by_cell_identity")
    s2, a2, b2, c2 = replay.fits("human", 1.0, 1.0, "exact", 2, probe2)
    identical = bool(list(s1) == list(s2) and c1 == c2
                     and np.array_equal(v1, np.asarray(a2) + np.asarray(b2)))

    return {
        "committed_anchors": want, "rebuilt_anchors": got,
        "worst_abs_diff_anchor": max(abs(got[t] - want[t]) for t in want),
        "committed_line": {k: want_line[k] for k in ("slope", "intercept")},
        "rebuilt_line": {k: line[k] for k in ("slope", "intercept")},
        "worst_abs_diff_line": max(abs(line[k] - want_line[k])
                                   for k in ("slope", "intercept")),
        "fits_by_cell_is_the_committed_loop": identical,
        "n_keyed_fits_probed": len(v1),
        "tolerance": REPRODUCE_TOL,
        "_stream": ("run_planted_additive.main's order: depth0 x (additive, "
                    "collapse) x (model, human), one 10,000-draw stem_boot after "
                    "each replay, all on np.random.default_rng(cfg['seed'])"),
        "ok": bool(max(abs(got[t] - want[t]) for t in want) <= REPRODUCE_TOL
                   and max(abs(line[k] - want_line[k])
                           for k in ("slope", "intercept")) <= REPRODUCE_TOL
                   and identical),
    }


# ---------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--n-boot", type=int, default=None,
                    help="defaults to configs/pilot.yaml analysis.n_boot")
    ap.add_argument("--draws", type=int, default=DRAWS,
                    help="REGISTERED at 20; a smaller value is a timing probe "
                         "and is recorded in the artefact as such")
    ap.add_argument("--probe", action="store_true",
                    help="time one (fraction, draw) and extrapolate, write "
                         "nothing")
    ap.add_argument("--human-nested", action="store_true",
                    help="refit every rung's plant with nested survey draws, "
                         "pre-registered in docs/PILOT.md as 'the two plants "
                         "the first refit left standing' (2026-10-23). The "
                         "default path regenerates the committed artefact byte "
                         "for byte, which is the test that the flag moves only "
                         "the plant")
    args = ap.parse_args()

    if args.human_nested and args.out == str(DEFAULT_OUT):
        args.out = str(NESTED_OUT)
    out_path = pathlib.Path(args.out)
    if not args.probe and out_path.exists():
        print(f"  REFUSING to overwrite {out_path} -- results are append-only")
        return 1

    cfg = yaml.safe_load(CONFIG.read_text())
    seed = int(cfg["seed"])
    gate = float(cfg["data"]["min_cell_n"])
    cgate = float(cfg["analysis"]["collinearity_gate"])
    n_boot = int(args.n_boot or cfg["analysis"]["n_boot"])
    reps = int(json.loads(PLANTED.read_text())["_reps"])

    print("=" * 78)
    print("HUMAN DENSITY AXIS -- the correction refit as respondents are thinned")
    print("=" * 78)
    print(f"  ladder {[FRACTION_LABELS[f] for f in FRACTIONS]}   draws "
          f"{args.draws}   reps {reps}   tau {TAU:g}   n_boot {n_boot:,}")

    t_start = time.time()
    replay = ArmReplay(ARM_KEY, cfg, want_human=True, log=lambda *a: None)
    cells6 = replay.cells
    cells4 = [(c[0], c[1], c[2], c[3]) for c in cells6]
    pop0 = replay.pop0
    df, dims, items = load_frame(cfg)
    singles, pairs = profile_lists()
    n_total = len(df)
    print(f"  frame {n_total:,} respondents   headline cells {len(cells4):,}"
          f"   setup {time.time() - t_start:.1f}s")

    # ---- the ladder's row selections, one nested permutation per replicate ---
    ladders = [ladder_indices(n_total, FRACTIONS,
                              derive_rng(seed, f"respondents:replicate{r}"))
               for r in range(args.draws)]
    # f = 1 is the full frame, so every replicate selects the identical rows.
    # Asserted rather than assumed: a ladder whose top rung moved would make the
    # reproduction check below a check on one arbitrary draw.
    for lad in ladders:
        if not np.array_equal(lad[1.0], np.arange(n_total)):
            print("  REFUSING: the f = 1 rung is not the full frame")
            return 1

    if args.probe:
        # Cost control: time ONE (fraction, draw) end to end and extrapolate
        # before committing to 4 x 20. Writes nothing.
        f, r = FRACTIONS[2], 0
        t = time.time()
        hpop, h1, h2 = prune(cells4, *human_side_at(
            df, dims, items, ladders[r][f], gate, singles, pairs))
        t_build = time.time() - t
        t = time.time()
        fits = raw_fits(cells4, hpop, h1, h2, cgate)
        reliability_at(cells4, hpop, h1, h2, cgate)
        t_fits = time.time() - t
        replay.hpop, replay.h1, replay.h2 = hpop, h1, h2
        replay.cells = [c for c in cells6 if (c[0], c[1]) in fits]
        t = time.time()
        for variant in VARIANTS:
            for pname, truth in (("collapse", COLLAPSE_TRUTH),
                                 ("additive", ADDITIVE_TRUTH)):
                fits_by_cell(replay, "human", PLANTS_BY_TRUTH[truth], variant,
                             reps, derive_rng(seed, f"probe:{variant}:{pname}"),
                             nested=args.human_nested)
        t_replay = time.time() - t
        own_order = sorted(fits)
        own_vals = np.array([fits[c][1] for c in own_order])
        uniq_o, idx_o = stem_index(np.array([fits[c][0] for c in own_order]))
        drw = shared_draws(uniq_o, derive_rng(seed, "probe:boot"), n_boot)
        t = time.time()
        np.array([median_over(own_vals, idx_o, d) for d in drw])
        t_boot = time.time() - t
        per_draw = t_build + t_fits + t_replay + t_boot * 10
        total = per_draw * len(FRACTIONS) * DRAWS
        print(f"\n  PROBE at f = {FRACTION_LABELS[f]}, draw {r}: build "
              f"{t_build:.2f}s  fits+reliability {t_fits:.2f}s  replay "
              f"{t_replay:.2f}s  one bootstrap leg {t_boot:.2f}s")
        print(f"  per draw ~{per_draw:.1f}s (ten bootstrap legs) -> full "
              f"{len(FRACTIONS)} x {DRAWS} design ~{total / 60:.1f} min")
        print("  wrote nothing")
        return 0

    # ---- pass 1: rebuild the instrument at every density --------------------
    cell_fits: dict = {}
    rel_point: dict = {}
    neff_median: dict = {}
    hcache: dict = {}
    t0 = time.time()
    for f in FRACTIONS:
        built = None
        for r in range(args.draws):
            if f == 1.0 and built is not None:
                hpop, h1, h2 = built
            else:
                hpop, h1, h2 = prune(cells4, *human_side_at(
                    df, dims, items, ladders[r][f], gate, singles, pairs))
                built = (hpop, h1, h2)
            hcache[(f, r)] = (hpop, h1, h2)
            fits = raw_fits(cells4, hpop, h1, h2, cgate)
            cell_fits[(f, r)] = fits
            lam, n_rows = reliability_at(cells4, hpop, h1, h2, cgate)
            rel_point[(f, r)] = (lam, n_rows)
            neff_median[(f, r)] = (float(np.median([v[2] for v in fits.values()]))
                                   if fits else float("nan"))
        print(f"  f={FRACTION_LABELS[f]:>4}  n={len(ladders[0][f]):>6,}  "
              f"identified cells "
              f"{min(len(cell_fits[(f, r)]) for r in range(args.draws)):>5,}"
              f"-{max(len(cell_fits[(f, r)]) for r in range(args.draws)):<5,}"
              f"  median n_eff {np.median([neff_median[(f, r)] for r in range(args.draws)]):>8.1f}"
              f"  lambda {np.mean([rel_point[(f, r)][0] for r in range(args.draws)]):.4f}"
              f"   [{time.time() - t0:.0f}s]")

    # ---- reproduction preconditions, both abort ----------------------------
    committed_median = json.loads(
        PAIRED.read_text())["human_budget"]["measured"]["point"]
    repro_raw = reproduce_raw_column(
        cell_fits[(1.0, 0)], ARMS[ARM_KEY][2], committed_median,
        derive_rng(seed, "reproduce_raw"), n_boot)
    print(f"\n  reproduction, raw column at f = 1: "
          f"{repro_raw['n_reproduced']:,}/{repro_raw['n_committed_cells']:,} "
          f"cells, worst per-cell diff {repro_raw['worst_abs_diff_per_cell']:g}, "
          f"pooled median diff {repro_raw['abs_diff_pooled_median']:g} -> "
          f"{'OK' if repro_raw['ok'] else 'FAILED'}")
    if not repro_raw["ok"]:
        print("  ABORTING: the top rung does not reproduce the committed "
              "measurement, so this axis is measuring something else")
        return 1

    repro_line = reproduce_committed_line(cfg, replay, pop0, reps, n_boot)
    print(f"  reproduction, committed human calibration: anchors "
          f"{repro_line['rebuilt_anchors']['collapse']:.10f} / "
          f"{repro_line['rebuilt_anchors']['additive']:.10f}, worst diff "
          f"{repro_line['worst_abs_diff_anchor']:g}, line diff "
          f"{repro_line['worst_abs_diff_line']:g}, keyed loop identical "
          f"{repro_line['fits_by_cell_is_the_committed_loop']} -> "
          f"{'OK' if repro_line['ok'] else 'FAILED'}")
    if not repro_line["ok"]:
        print("  ABORTING: the committed human calibration does not reproduce")
        return 1

    # The nested precondition runs IN ADDITION, never instead. The committed
    # reproduction above is the test that this file's loop is the loop the
    # paper's figures came out of; the one below is the test that the ported
    # construction is the construction the headline refit published. A run that
    # nests without establishing both is replaying something nobody has seen.
    repro_nested = None
    if args.human_nested:
        repro_nested = reproduce_nested_anchors(cfg, replay, reps, n_boot)
        print(f"  reproduction, the refit's own nested anchors: "
              f"{repro_nested['rebuilt_anchors']['collapse']:.10f} / "
              f"{repro_nested['rebuilt_anchors']['additive']:.10f}, worst diff "
              f"{repro_nested['worst_abs_diff_anchor']:g}, keyed loop "
              f"identical {repro_nested['fits_by_cell_is_the_refits_loop']} -> "
              f"{'OK' if repro_nested['ok'] else 'FAILED'}")
        if not repro_nested["ok"]:
            print("  ABORTING: the nested construction in this loop does not "
                  "reproduce the one the headline refit published")
            return 1

    # ---- the common cell set, over every (fraction, draw) ------------------
    keysets = [set(cell_fits[(f, r)]) for f in FRACTIONS
               for r in range(args.draws)]
    common = common_cells(keysets)
    stem_of = {(k, i): s for k, i, s, _ in cells4}
    common_stems = sorted({stem_of[c] for c in common})
    all_stems = sorted({stem_of[c] for c in cell_fits[(1.0, 0)]})
    print(f"\n  common cells {len(common):,} of {len(cell_fits[(1.0, 0)]):,} "
          f"at f = 1 ({len(common) / max(len(cell_fits[(1.0, 0)]), 1):.1%}), "
          f"stems {len(common_stems)} of {len(all_stems)}")
    if not common:
        print("  ABORTING: no cell is identified at every density")
        return 1

    common_order = list(common)
    common_set = set(common)
    common_stem_vec = np.array([stem_of[c] for c in common_order])
    uniq_c, idx_c = stem_index(common_stem_vec)
    draws_c = shared_draws(uniq_c, derive_rng(seed, "boot:common"), n_boot)

    def typical(rows, key):
        """The across-draw mean of one field of the per-draw summaries."""
        vals = [row[key] for row in rows
                if row is not None and row.get(key) is not None]
        return float(np.mean(vals)) if vals else None

    def typical_ci(rows):
        """The across-draw mean of the per-draw interval endpoints."""
        cis = [row["ci"] for row in rows if row is not None and row.get("ci")]
        if not cis:
            return None
        arr = np.asarray(cis, float)
        return [float(arr[:, 0].mean()), float(arr[:, 1].mean())]

    # ---- pass 2: the line refit at every density, both variants -------------
    per_fraction: dict = {}
    t0 = time.time()
    for f in FRACTIONS:
        own_raw_pts, common_raw_pts = [], []
        raw_within_o, raw_within_c = [], []
        corrected = {v: {"own": [], "common": [], "slope_own": [],
                         "slope_common": [], "intercept_own": [],
                         "intercept_common": [], "within_own": [],
                         "within_common": [], "within_common_fixed": [],
                         "clip": [], "n_fits": [], "anchor_cover": [],
                         "in_range_own": [], "in_range_common": [],
                         "anchor_collapse_common": [],
                         "anchor_additive_common": []}
                     for v in VARIANTS}
        cell_corrected = {v: collections.defaultdict(list) for v in VARIANTS}
        for r in range(args.draws):
            hpop, h1, h2 = hcache[(f, r)]
            fits = cell_fits[(f, r)]
            own_order = sorted(fits)
            own_stem_vec = np.array([fits[c][0] for c in own_order])
            own_vals = np.array([fits[c][1] for c in own_order])
            uniq_o, idx_o = stem_index(own_stem_vec)
            draws_o = shared_draws(uniq_o, derive_rng(seed, f"boot:own:{f}:{r}"),
                                   n_boot)
            common_vals = np.array([fits[c][1] for c in common_order])
            own_raw_pts.append(float(np.median(own_vals)))
            common_raw_pts.append(float(np.median(common_vals)))
            raw_series_o = np.array([median_over(own_vals, idx_o, d)
                                     for d in draws_o])
            raw_series_c = np.array([median_over(common_vals, idx_c, d)
                                     for d in draws_c])
            raw_within_o.append(guarded_summary(
                raw_series_o, float(np.median(own_vals)), invertible=True,
                what="raw budget on the column's own cells"))
            raw_within_c.append(guarded_summary(
                raw_series_c, float(np.median(common_vals)), invertible=True,
                what="raw budget on common cells"))

            # the replay, at THIS density, over this column's own cells
            replay.hpop, replay.h1, replay.h2 = hpop, h1, h2
            replay.cells = [c for c in cells6 if (c[0], c[1]) in fits]
            for variant in VARIANTS:
                anchors_own, anchors_common = {}, {}
                clip = 0.0
                nf = 0
                for pname, truth in (("collapse", COLLAPSE_TRUTH),
                                     ("additive", ADDITIVE_TRUTH)):
                    rng = derive_rng(seed, f"replay:{f}:{r}:{variant}:{pname}")
                    keys, stems, vals, cr = fits_by_cell(
                        replay, "human", PLANTS_BY_TRUTH[truth], variant, reps,
                        rng, nested=args.human_nested)
                    clip = max(clip, cr)
                    nf += len(vals)
                    stems = np.asarray(stems)
                    anchors_own[pname] = (stems, vals)
                    keep = np.fromiter((k in common_set for k in keys), bool,
                                       count=len(keys))
                    anchors_common[pname] = (stems[keep], vals[keep])
                line_o = two_point_calibration(
                    float(np.median(anchors_own["collapse"][1])),
                    float(np.median(anchors_own["additive"][1])))
                line_c = two_point_calibration(
                    float(np.median(anchors_common["collapse"][1])),
                    float(np.median(anchors_common["additive"][1])))
                for nm, line, vals_, series, drw, anc, uq in (
                        ("own", line_o, own_vals, raw_series_o, draws_o,
                         anchors_own, uniq_o),
                        ("common", line_c, common_vals, raw_series_c, draws_c,
                         anchors_common, uniq_c)):
                    invertible = bool(line["slope"] > 1e-6)
                    measured = float(np.median(vals_))
                    pt = ((measured - line["intercept"]) / line["slope"]
                          if invertible else float("nan"))
                    # Outside the two recovered plant points the inversion
                    # extrapolates past an endpoint that was planted, so the
                    # returned truth is a value the calibration never saw. The
                    # committed function is imported rather than reimplemented.
                    col_rec = float(np.median(anc["collapse"][1]))
                    add_rec = float(np.median(anc["additive"][1]))
                    corrected[variant][f"in_range_{nm}"].append(
                        within_calibrated_range(
                            measured, {"collapse_recovered": col_rec,
                                       "additive_recovered": add_rec}))
                    if nm == "common":
                        corrected[variant]["anchor_collapse_common"].append(
                            col_rec)
                        corrected[variant]["anchor_additive_common"].append(
                            add_rec)
                    corrected[variant][nm].append(pt)
                    corrected[variant][f"slope_{nm}"].append(line["slope"])
                    corrected[variant][f"intercept_{nm}"].append(
                        line["intercept"])
                    cover = all(set(uq) == set(np.unique(anc[p][0]))
                                for p in ("collapse", "additive"))
                    if nm == "common":
                        corrected[variant]["anchor_cover"].append(bool(cover))
                    if not (cover and invertible):
                        corrected[variant][f"within_{nm}"].append(None)
                        if nm == "common":
                            corrected[variant]["within_common_fixed"].append(
                                None)
                        continue
                    lines = bootstrap_line(anc, drw)
                    prop = (series - lines["intercept"]) / lines["slope"]
                    corrected[variant][f"within_{nm}"].append(
                        guarded_summary(prop, pt, invertible=True,
                                        what=f"corrected budget ({nm} cells, "
                                             f"line propagated)"))
                    if nm == "common":
                        fixed = (series - line["intercept"]) / line["slope"]
                        corrected[variant]["within_common_fixed"].append(
                            guarded_summary(fixed, pt, invertible=True,
                                            what="corrected budget (common "
                                                 "cells, line held fixed)"))
                for c, v in zip(common_order,
                                (np.asarray(common_vals) - line_c["intercept"])
                                / line_c["slope"], strict=True):
                    cell_corrected[variant][c].append(float(v))
                corrected[variant]["clip"].append(clip)
                corrected[variant]["n_fits"].append(nf)
        replay.hpop, replay.h1, replay.h2 = None, None, None
        replay.cells = cells6

        entry = {
            "fraction": f, "fraction_label": FRACTION_LABELS[f],
            "n_respondents": int(len(ladders[0][f])),
            "n_identified_cells": {
                "min": min(len(cell_fits[(f, r)]) for r in range(args.draws)),
                "median": float(np.median([len(cell_fits[(f, r)])
                                           for r in range(args.draws)])),
                "max": max(len(cell_fits[(f, r)]) for r in range(args.draws))},
            "median_pair_effective_n": float(np.median(
                [neff_median[(f, r)] for r in range(args.draws)])),
            "raw_own": {"point": float(np.mean(own_raw_pts)),
                        "across_draws": spread(own_raw_pts),
                        "within_draw_interval_mean": typical_ci(raw_within_o),
                        "within_draw_se_mean": typical(raw_within_o, "se"),
                        "within_draw_mde_mean": typical(raw_within_o, "mde")},
            "raw_common": {"point": float(np.mean(common_raw_pts)),
                           "across_draws": spread(common_raw_pts),
                           "within_draw_interval_mean": typical_ci(raw_within_c),
                           "within_draw_se_mean": typical(raw_within_c, "se"),
                           "within_draw_mde_mean": typical(raw_within_c, "mde")},
        }
        for variant in VARIANTS:
            c = corrected[variant]
            live_o = [x for x in c["within_own"] if x is not None]
            live_c = [x for x in c["within_common"] if x is not None]
            sp_c = spread(c["common"])
            sp_o = spread(c["own"])
            within_se = typical(live_c, "se")
            within_se_o = typical(live_o, "se")

            def larger_of(sp, se):
                """Which spread the prose must quote on one leg."""
                if sp["sd"] is None or se is None:
                    return None
                return "across_draw" if sp["sd"] > se else "within_draw"

            def ratio(sp, se):
                return (sp["sd"] / se if sp["sd"] is not None and se else None)

            larger = larger_of(sp_c, within_se)
            own_summary = {
                "point": float(np.mean(c["own"])),
                "across_draws": sp_o,
                "within_draw_interval_mean": typical_ci(live_o),
                "within_draw_se_mean": within_se_o,
                "within_draw_mde_mean": typical(live_o, "mde"),
                "n_draws_with_interval": len(live_o)}
            common_summary = {
                "point": float(np.mean(c["common"])),
                "point_across_draw_median": float(np.median(c["common"])),
                "across_draws": sp_c,
                "within_draw_interval_mean": typical_ci(live_c),
                "within_draw_se_mean": within_se,
                "within_draw_mde_mean": typical(live_c, "mde"),
                "within_draw_interval_mean_line_fixed": typical_ci(
                    [x for x in c["within_common_fixed"] if x is not None]),
                "n_draws_with_interval": len(live_c)}
            ref = {"point": common_summary["point"],
                   "ci": common_summary["within_draw_interval_mean"],
                   "se": within_se,
                   "mde": common_summary["within_draw_mde_mean"]}
            entry[variant] = {
                "line": {
                    "slope_mean": float(np.mean(c["slope_common"])),
                    "intercept_mean": float(np.mean(c["intercept_common"])),
                    "slope_across_draws": spread(c["slope_common"]),
                    "error_amplification_mean": float(np.mean(
                        1.0 / np.asarray(c["slope_common"], float))),
                    "_what": ("the two-point line REFIT at this density on the "
                              "common cells; error amplification is 1/slope, "
                              "what the inversion multiplies the measured "
                              "error by")},
                "corrected_own": own_summary,
                "corrected_common": common_summary,
                "corrected_common_vs_collapse": reference_row(
                    ref, COLLAPSE_TRUTH, "collapse truth"),
                "corrected_common_vs_additive": reference_row(
                    ref, ADDITIVE_TRUTH, "additive truth"),
                "spread_the_prose_must_quote": larger,
                "spread_the_prose_must_quote_own_cells": larger_of(
                    sp_o, within_se_o),
                "across_draw_sd_over_within_draw_se": {
                    "common": ratio(sp_c, within_se),
                    "own": ratio(sp_o, within_se_o)},
                "_why_that_spread": (
                    "the bootstrap resamples stems, not respondents, so it "
                    "cannot see which respondents were drawn. Where the "
                    "across-draw spread is the larger it is the one the prose "
                    "must quote. REPORTED PER LEG, because the two legs can "
                    "disagree: the common leg has 11 stems and so a wide "
                    "within-draw interval that dominates, while the own-cell "
                    "leg is on the paper's own 22-stem basis and is where the "
                    "respondent draw can be the larger term. Quoting only the "
                    "common leg's verdict would hide that"),
                "calibrated_range": {
                    "collapse_anchor_mean": float(np.mean(
                        c["anchor_collapse_common"])),
                    "additive_anchor_mean": float(np.mean(
                        c["anchor_additive_common"])),
                    "measured_raw_budget": entry["raw_common"]["point"],
                    "share_of_draws_in_range_common": float(np.mean(
                        c["in_range_common"])),
                    "share_of_draws_in_range_own": float(np.mean(
                        c["in_range_own"])),
                    "measured_within_calibrated_range": bool(
                        all(c["in_range_common"])),
                    "_why_in_range_matters": (
                        "outside the two recovered plant points the inversion "
                        "extrapolates past an endpoint that was PLANTED, so the "
                        "returned truth is a value the calibration never saw. "
                        "That is a separate caveat from the interval's position "
                        "and is reported beside it, never instead of it -- the "
                        "stance run_correction_invariance.py takes on its own "
                        "cheap column. run_generation_factorial."
                        "within_calibrated_range is imported, not rewritten")},
                "cell_set_shift": {
                    "common_minus_own": (common_summary["point"]
                                         - own_summary["point"]),
                    "_what": ("hypothesis 2 of run_correction_invariance.py in "
                              "human form, measured: how much holding the cell "
                              "set common moves the corrected budget at this "
                              "density. It moves the LINE as well as the median, "
                              "because the line is refit on the same restricted "
                              "cells")},
                "max_clip_rate": float(np.max(c["clip"])),
                "mean_fits_per_draw": float(np.mean(c["n_fits"])),
                "anchor_stem_coverage_all_draws": bool(
                    all(c["anchor_cover"])),
            }
        entry["_cell_corrected_columns"] = {
            v: {"n_cells": len(cell_corrected[v]),
                "_what": "per common cell, the mean corrected value across draws"}
            for v in VARIANTS}
        per_fraction[f] = entry

        def _sd(v):
            s = entry[v]["corrected_common"]["across_draws"]["sd"]
            return "   n/a" if s is None else f"{s:.4f}"

        print(f"  f={FRACTION_LABELS[f]:>4}  raw {entry['raw_common']['point']:+.4f}"
              + "".join(f"   {v} {entry[v]['corrected_common']['point']:+.4f}"
                        f" (sd {_sd(v)}, in-range "
                        f"{entry[v]['calibrated_range']['share_of_draws_in_range_common']:.0%})"
                        for v in VARIANTS)
              + f"   [{time.time() - t0:.0f}s]")
        per_fraction[f]["_cells"] = cell_corrected

    # ---- adjacent paired differences, on common cells ----------------------
    order = [f"{FRACTION_LABELS[FRACTIONS[i]]} -> "
             f"{FRACTION_LABELS[FRACTIONS[i + 1]]}"
             for i in range(len(FRACTIONS) - 1)]
    pairs_out: dict = {"_order": order}
    onsets = {}
    print()
    for variant in VARIANTS:
        pairs_out[variant] = {}
        labels = []
        for i, name in enumerate(order):
            fa, fb = FRACTIONS[i], FRACTIONS[i + 1]
            col_a = np.array([np.mean(per_fraction[fa]["_cells"][variant][c])
                              for c in common_order])
            col_b = np.array([np.mean(per_fraction[fb]["_cells"][variant][c])
                              for c in common_order])
            got = paired_columns_delta(
                idx_c, col_a, col_b, draws_c,
                what=f"adjacent corrected difference {name}")
            got["cheaper"] = FRACTION_LABELS[fa]
            got["dearer"] = FRACTION_LABELS[fb]
            got["intervals_overlap"] = intervals_overlap(
                per_fraction[fa][variant]["corrected_common"][
                    "within_draw_interval_mean"],
                per_fraction[fb][variant]["corrected_common"][
                    "within_draw_interval_mean"])
            per_rep = [float(np.mean([per_fraction[fb]["_cells"][variant][c][r]
                                      for c in common_order]))
                       - float(np.mean([per_fraction[fa]["_cells"][variant][c][r]
                                        for c in common_order]))
                       for r in range(args.draws)]
            got["across_draw_spread_of_the_difference"] = spread(per_rep)
            got["_across_draw_note"] = (
                "the per-replicate difference, which the nested ladder makes "
                "paired on respondents as well as on stems. The stem bootstrap "
                "beside it cannot see the respondent draw at all")
            got["classification"] = classify_pair(got, TAU)
            labels.append(got["classification"]["label"])
            pairs_out[variant][name] = got
            print(f"  {variant:<6} {name:<12} {got['point']:+.4f} "
                  f"[{got['ci'][0]:+.4f}, {got['ci'][1]:+.4f}]  se "
                  f"{got['se']:.4f}  mde {got['mde']:.4f}  indep-se "
                  f"{got['se_if_columns_independent']:.4f}  -> "
                  f"{got['classification']['label']}")
        onsets[variant] = onset_fraction(labels, list(FRACTIONS))
        print(f"  {variant:<6} onset "
              f"{FRACTION_LABELS[onsets[variant]] if onsets[variant] else 'NONE'}")

    # ---- the raw budget's own sensitivity to density (registered outcome 3) --
    cheap_raw = np.array([np.mean([cell_fits[(FRACTIONS[0], r)][c][1]
                                   for r in range(args.draws)])
                          for c in common_order])
    top_raw = np.array([cell_fits[(1.0, 0)][c][1] for c in common_order])
    raw_delta = paired_columns_delta(
        idx_c, top_raw, cheap_raw, draws_c,
        what="raw budget, cheapest fraction minus the full sample")
    raw_delta["classification"] = classify_pair(raw_delta, TAU)
    raw_insensitive = {
        "point": raw_delta["point"],
        "insensitive": bool(raw_delta["classification"]["label"]
                            == "STABLE_AT_TOLERANCE"),
        "interval": raw_delta,
        "_what": ("the registration's outcome 3: an instrument whose raw answer "
                  "does not move with its own precision is not reporting its "
                  "precision. Classified by the same tolerance rule"),
    }
    print(f"\n  raw budget, {FRACTION_LABELS[FRACTIONS[0]]} minus 1: "
          f"{raw_delta['point']:+.4f} [{raw_delta['ci'][0]:+.4f}, "
          f"{raw_delta['ci'][1]:+.4f}] -> "
          f"{raw_delta['classification']['label']}")

    # ---- reliability, the only currency the two axes share ------------------
    e1 = pool_energy(replay.pool1, "median")
    model_setup = PlantSetup(d1=replay.d1, pool1=replay.pool1,
                             pool2=replay.pool2, R1=1, R2=1, cells=cells4,
                             hpop=None, h1=None, h2=None, cgate=replay.cgate)
    model_rel = {}
    for r_own in model_regressor_counts():
        _st, rows = tracer_rows(model_setup, "model", pop0, e1, e1,
                                r_own=r_own, r_shared=r_own)
        model_rel[f"R={r_own}"] = float(median_reliability(rows))
    committed_model = json.loads(UNIFICATION.read_text())[
        "reliability_ratio"]["model"]["replay"]["median_per_tracer"]["point"]
    committed_human = json.loads(UNIFICATION.read_text())[
        "reliability_ratio"]["human"]["replay"]["median_per_tracer"]["point"]
    m_lo, m_hi = min(model_rel.values()), max(model_rel.values())
    human_rel = {}
    for f in FRACTIONS:
        pts = [rel_point[(f, r)][0] for r in range(args.draws)]
        pt = float(np.mean(pts))
        human_rel[FRACTION_LABELS[f]] = {
            "point": pt, "across_draws": spread(pts),
            "n_tracers_median": float(np.median(
                [rel_point[(f, r)][1] for r in range(args.draws)])),
            "position_on_the_model_axis": (
                "below the model axis's cheapest column" if pt < m_lo else
                "above the model axis's dearest column" if pt > m_hi else
                "inside the model axis's range"),
            "nearest_model_column": min(model_rel,
                                        key=lambda k: abs(model_rel[k] - pt)),
            "share_of_the_model_range": ((pt - m_lo) / (m_hi - m_lo)
                                         if m_hi > m_lo else None),
        }
    h_lo = min(v["point"] for v in human_rel.values())
    h_hi = max(v["point"] for v in human_rel.values())
    reliability = {
        "human": human_rel,
        "model": {"by_column": model_rel, "range": [m_lo, m_hi],
                  "_basis": ("run_attenuation_unification.tracer_rows on the "
                             "model side with the depth-1 delta pool scaled to "
                             "r_own, aggregated by median_per_tracer on the "
                             "replay basis -- the committed PRIMARY_AGGREGATION"),
                  "committed_at_the_purchase": committed_model,
                  "reproduces_committed_at_R24": bool(
                      abs(model_rel["R=24"] - committed_model)
                      <= REPRODUCE_TOL)},
        "human_committed_at_full_sample": committed_human,
        "human_reproduces_committed_at_f1": bool(
            abs(human_rel["1"]["point"] - committed_human) <= REPRODUCE_TOL),
        "human_range": [h_lo, h_hi],
        "human_span_covers_model_span": bool((h_hi - h_lo) >= (m_hi - m_lo)),
        "_why_reliability": (
            "the registration forbids comparing the two axes in units of their "
            "physical noise sources -- fewer respondents raises multinomial "
            "error at fixed population truth, fewer generations raises decoder "
            "sampling error. Reliability is the quantity the attenuation "
            "depends on, so it is the only currency the comparison may use"),
    }
    print(f"\n  reliability: human {h_lo:.4f} to {h_hi:.4f} over the ladder; "
          f"model {m_lo:.4f} to {m_hi:.4f} over its generation grid")
    for f in FRACTIONS:
        v = human_rel[FRACTION_LABELS[f]]
        print(f"    f={FRACTION_LABELS[f]:>4}  lambda {v['point']:.4f}  "
              f"{v['position_on_the_model_axis']}  nearest "
              f"{v['nearest_model_column']}")
    if not reliability["human_reproduces_committed_at_f1"]:
        print("  ABORTING: the f = 1 reliability does not reproduce the "
              "committed human figure")
        return 1

    # ---- what the derived seeds cost at the top rung ------------------------
    # The axis seeds every replay from sha256(config_seed : ... : label), not
    # from the interleaved stream run_planted_additive.main consumed, so the
    # f = 1 corrected column is the committed figure plus one draw of the
    # replay's own Monte-Carlo noise. That is NOT asserted to zero -- the
    # anchors are, above, bit for bit -- and the twenty f = 1 draws measure the
    # noise directly, because at f = 1 nothing but the replay seed varies.
    # ON THE SAME PLANT, which is the whole point of the comparison: under
    # --human-nested the axis's own corrected column is the refitted plant's, so
    # the figure it is compared against has to be the refitted plant's too.
    # Reading the committed one here would make this diagnostic a measurement
    # of the refit rather than of the seed derivation, and it would read as a
    # failure of reproduction.
    paired_source = NESTED_PAIRED if args.human_nested else PAIRED
    committed_corrected = json.loads(
        paired_source.read_text())["human_budget"]["deattenuated"]["point"]
    top_own = per_fraction[1.0]["exact"]["corrected_own"]
    mc_sd = top_own["across_draws"]["sd"]
    mc_diff = top_own["point"] - committed_corrected
    repro_mc = {
        # NAMED ONLY ON THE NESTED PATH, like `_plant` above. Writing it
        # unconditionally is what made the default path stop reproducing the
        # committed artefact on the first full run after this flag was added:
        # results/** is append-only and that byte-identity is the test the flag
        # has to pass. The committed artefact's own source is PAIRED, which is
        # what the default path still reads.
        **({"_source": str(paired_source)} if args.human_nested else {}),
        "committed_deattenuated_point": committed_corrected,
        "axis_f1_own_cells_point": top_own["point"],
        "difference": mc_diff,
        "across_draw_sd_at_f1": mc_sd,
        "difference_in_across_draw_sds": (abs(mc_diff) / mc_sd
                                          if mc_sd else None),
        "_why_not_asserted_to_zero": (
            "the axis derives one replay seed per (fraction, draw, variant, "
            "plant), while the committed figure came from the single stream "
            "run_planted_additive.main consumes in the order depth0 x "
            "(additive, collapse) x (model, human). The anchors ARE asserted "
            "bit-identical under that stream in "
            "reproduction/committed_human_calibration; this field is the price "
            "of using independent seeds for the axis, measured rather than "
            "assumed. At f = 1 the respondent draw is constant, so the spread "
            "of the twenty f = 1 draws IS the replay's Monte-Carlo noise"),
        "within_one_across_draw_sd": bool(mc_sd and abs(mc_diff) <= mc_sd),
    }
    print(f"\n  f = 1 own-cell corrected {top_own['point']:.4f} against the "
          f"committed {committed_corrected:.4f}: {mc_diff:+.4f} = "
          f"{abs(mc_diff) / mc_sd:.2f} of the replay's own across-draw sd "
          f"({mc_sd:.4f})")

    # ---- the artefact -------------------------------------------------------
    for f in FRACTIONS:
        per_fraction[f].pop("_cells", None)
    answer = build_answer(per_fraction, pairs_out, onsets, reliability,
                          raw_insensitive)

    mdes = {v: {k: pairs_out[v][k]["mde"] for k in order} for v in VARIANTS}
    out = {
        "_what": (
            "the RAW and the CORRECTED human identity budget at four respondent "
            "densities, with the two-point calibration line refit at each "
            "density under both plant variants, on each density's own cells and "
            "on the cells identified at every density; the adjacent paired "
            "differences classified by the registered tolerance; the onset of "
            "stability or its absence; and the reliability ratio at each "
            "density against the model generation axis's own range"),
        "_prompted_by": (
            "an external reader's third reply: 'corrected where it is stable' "
            "is shown for the MODEL only, because the model has a generation "
            "axis and the human instrument has none, so the 'about two' is as "
            "correction-dependent as the 'about one' and is untested. Their "
            "suggestion was to build the missing axis by thinning respondents"),
        "_the_asymmetry": (
            "scripts/run_deattenuated_gap.py: 'the human instrument is one "
            "sample of respondents and has no run index to split'. It cannot be "
            "split but it can be thinned, and thinning is the only direction "
            "available -- so this axis runs DOWNWARD only and cannot show what "
            "more respondents would buy"),
        "_arm": ARMS[ARM_KEY][0], "_arm_label": ARMS[ARM_KEY][1],
        "_arm_key": ARM_KEY,
        # NAMED ONLY ON THE NESTED PATH. The committed artefact predates these
        # fields and results/** is append-only, so writing them unconditionally
        # would make the default path stop reproducing the file on disk, and
        # byte-identity of that path is the test that the flag changes nothing
        # but the plant.
        **({"_plant": "nested survey draws, at every rung",
            "_plant_registration": ("docs/PILOT.md, 'the two plants the first "
                                    "refit left standing' (2026-10-23, night)"),
            "_what_is_still_not_nested": (
                "the POPULATION BASELINE, as on the headline plant. The "
                "survey's population marginal contains every cell it is "
                "subtracted from, and that nesting runs the same way, so every "
                "refitted figure here is if anything still an overestimate")}
           if args.human_nested else {}),
        "_arm_note": (
            "the arm enters only through the HEADLINE CELL SET and the model "
            "reliability comparison. The human budget needs no model counterpart; "
            "the cell set is the matched one the paper's gap is computed on, so "
            "the collinearity gate behind it was applied on model-side geometry, "
            "which is a known and unfixed disclosure of the paper rather than of "
            "this run"),
        "_run_basis": bases_for("results/gen", [ARMS[ARM_KEY][0]]),
        "_artefacts_read": {
            "headline_cells": ARMS[ARM_KEY][2],
            "planted_additive": str(PLANTED),
            "planted_additive_paired": str(PAIRED),
            "attenuation_unification": str(UNIFICATION),
            "question_set": str(QUESTION_SET),
            "_note": "read, never written; this run is append-only to --out"},
        "_microdata": (
            "data/raw/ holds Pew respondent-level records and is gitignored "
            "because redistribution is not permitted. NOTHING respondent-level "
            "is in this artefact: every field is an aggregate over cells, and "
            "the subsamples themselves are never serialised -- they are "
            "regenerable from the config seed alone and are not written"),
        "_seed": seed,
        "_seed_derivation": (
            'sha256(config_seed : "human_density_axis" : label), the convention '
            "in correction_invariance.json's _seed_derivation. Labels: "
            '"respondents:replicate<r>" for the nested ladder, '
            '"replay:<f>:<r>:<variant>:<plant>" for each refit, "boot:common" '
            'for the one shared stem draw list over the common cells, '
            '"boot:own:<f>:<r>" for a column\'s own-cell draws. The '
            "reproduction of the committed calibration uses "
            "np.random.default_rng(config_seed) itself, because reproducing the "
            "committed anchors requires the stream that wrote them. No seed is "
            "inline and configs/pilot.yaml is the only source of entropy"),
        "_design": {
            "fractions": list(FRACTIONS),
            "fraction_labels": [FRACTION_LABELS[f] for f in FRACTIONS],
            "draws_per_fraction": args.draws,
            "draws_registered": DRAWS,
            "draws_as_registered": bool(args.draws == DRAWS),
            "replay_reps": reps,
            "reps_source": "results/pilot/planted_additive.json _reps",
            "variants": list(VARIANTS),
            "n_boot": n_boot,
            "effective_n_gate": gate,
            "collinearity_gate": cgate,
            "sampling": (
                "one permutation of the frame per replicate, seeded from the "
                "config seed; fraction f takes its first round(f * N) positions, "
                "without replacement. The ladder is NESTED within a replicate, "
                "which is forced at the top rung anyway because f = 1 IS the "
                "full frame, and which makes the per-replicate adjacent "
                "difference paired on respondents as well as on stems. The "
                "twenty draws at any one fraction are independent of each other"),
            "f1_is_degenerate_in_respondents": (
                "f = 1 has one realisation, so its twenty draws select the "
                "identical rows (asserted) and its raw column has an across-draw "
                "spread of exactly zero. Its CORRECTED column still varies, "
                "because the replay seed differs per draw -- which isolates the "
                "replay's own Monte-Carlo noise from respondent sampling noise"),
            "gates_untouched": (
                "the effective-n gate, the collinearity gate and the survey "
                "weights are the committed ones. The subsample inherits the "
                "weights, so effective n falls faster than raw n, and that is "
                "the point rather than a defect"),
            "response_space_held_fixed": (
                "option_codes is run on the FULL frame and the resulting K is "
                "held down the ladder. A thinned frame in which an option went "
                "unobserved would otherwise have a smaller simplex and would "
                "stop matching the headline cell's k"),
            "line_refit_not_borrowed": (
                "both plant variants are replayed at every density through "
                "planted_replay.ArmReplay, whose human branch draws the pair, "
                "both singles and (on the shared variant) the baseline as "
                "multinomials at each cell's OWN effective n. The noise "
                "therefore follows the subsample automatically; the line is "
                "nonetheless refit, because borrowing the full-sample line would "
                "hand the thinned column a reliability it does not have"),
            "common_cell_line": (
                "the line on the common cells is the SAME replay's fits "
                "restricted to those cells, not a second replay. Same estimator, "
                "same noise realisations, and the two lines are paired by "
                "construction"),
            "ceiling_simulations_skipped": (
                "the additive-ceiling Monte Carlo is not computed. The budget "
                "does not depend on it: in scripts/run_human_contest.py the "
                "coefficients come from score_pair (line 156) and the budget is "
                "alpha + beta (line 198), while the four additive_ceiling* calls "
                "(lines 162-177) feed only the ceiling columns. The headline "
                "budget reproduced here does not pass through that script at "
                "all. The consequence is a scope limit, not a saving: the win "
                "rate and the percent-of-attainable are NOT on this axis"),
        },
        "_clustering": (
            f"rule 4, on canonical question stems: {len(uniq_c)} clusters on the "
            f"common cell set against {len(all_stems)} on the full sample's "
            f"cells. Stems retained: {len(uniq_c)} of {len(all_stems)}. One "
            "shared list of stem draws serves every fraction and both variants "
            "on the common set, so adjacent columns are differenced on identical "
            "draws; a column's own-cell leg has its own stems and so its own "
            "draw list"),
        "_quantile_basis": (
            "plain 2.5/97.5 percentile of the stem-clustered bootstrap, through "
            "run_calibration_curve.guarded_summary and "
            "run_calibration_uncertainty.summarise, the same basis as "
            "run_collapse_floor.stem_boot and every other interval in this "
            "paper. Nothing trimmed, nothing winsorised. The corrected column's "
            "interval REFITS the line on the same drawn stems (propagated); the "
            "line-held-fixed version is reported beside it"),
        "_mde": (
            f"rule 7: MDE = {MDE_MULTIPLIER} x SE on "
            "run_collapse_floor.MDE_MULTIPLIER, carried by every adjacent "
            "difference and every reference comparison whether or not it "
            "resolved. Every stability claim here is a null"),
        "_mde_by_pair": mdes,
        "_tolerance": {
            "tau": TAU,
            "_derivation": ("0.5 * (ADDITIVE_TRUTH - COLLAPSE_TRUTH), imported "
                            "from run_planted_additive. Half the separation "
                            "between the two planted truths, so a drift smaller "
                            "than it cannot change which anchor a reader would "
                            "attribute the corrected estimate to"),
            "_rule": ("MOVED if the interval excludes zero; "
                      "STABLE_AT_TOLERANCE if it lies entirely inside "
                      "[-tau, tau]; INCONCLUSIVE otherwise. The onset is the "
                      "cheapest fraction above which EVERY adjacent pair is "
                      "STABLE_AT_TOLERANCE -- an inconclusive pair disqualifies "
                      "an onset exactly as a moved pair does"),
            "_ambiguity": ("the registration's outcomes 1 and 2 are not "
                           "disjoint: an interval can exclude zero and also lie "
                           "inside the tolerance. Such a pair is called MOVED "
                           "here, the order the registration lists and the "
                           "conservative reading. Both primitives are reported "
                           "per pair so the alternative reading is visible"),
        },
        "_preregistration": {
            "inherits": ("docs/PILOT.md, 'a density axis for the human side, by "
                         "subsampling respondents' (2026-10-14), which fixes the "
                         "ladder, the draw count, the tolerance, the decision "
                         "rule and what this cannot do; the tolerance itself is "
                         "the amendment 'the invariance licence needs a "
                         "tolerance' (2026-10-14)"),
            "new_entry": None,
            "_note": ("no new threshold and no new decision rule. This run "
                      "DISCLOSES. docs/ is not this run's to write"),
        },
        "_not_covered": (
            "IT RUNS DOWNWARD ONLY. It shows how the correction behaves as the "
            "instrument gets worse; it cannot show what more respondents would "
            "buy, and the claim in attenuation_unification.json that there is "
            "nothing to buy on the human side is a different claim and is "
            "untouched. THINNING IS NOT THE MODEL AXIS'S NOISE: fewer "
            "respondents raises multinomial error at fixed population truth, "
            "fewer generations raises decoder sampling error, and the two are "
            "comparable in reliability and not in their physical source. THE "
            "COMMON SET IS ITSELF RANDOM, because it is the intersection over 80 "
            "subsamples; a different seed would intersect to a different set of "
            "the same size. THE STEM COUNT FALLS on the common set, so the "
            "common-cell intervals are on fewer clusters than the paper's "
            "headline and are wider for that reason as well as for their cell "
            "count. NO CEILING, so no win rate and no percent-of-attainable. NO "
            "RESPONDENT-LEVEL RECORD is written anywhere in this artefact"),
        "_timing_seconds": None,
        "reproduction": {"raw_column_at_f1": repro_raw,
                         "committed_human_calibration": repro_line,
                         **({"refits_nested_anchors": repro_nested}
                            if repro_nested is not None else {}),
                         "corrected_at_f1_against_committed": repro_mc},
        "cell_sets": {
            "headline": {"n": len(cells4), "path": ARMS[ARM_KEY][2]},
            "identified_at_f1": len(cell_fits[(1.0, 0)]),
            "common": {"n": len(common), "n_stems": len(uniq_c),
                       "share_of_f1": len(common) / len(cell_fits[(1.0, 0)]),
                       "stems": [str(s) for s in uniq_c],
                       "stems_lost": sorted(set(all_stems) - set(uniq_c)),
                       "_definition": (
                           "the cells identified at EVERY one of the "
                           f"{len(FRACTIONS)} x {args.draws} (fraction, draw) "
                           "pairs. Not the union, which would ask a thinned "
                           "column for cells it never identified, and not the "
                           "full sample's set, which is the largest and so would "
                           "silently be the union")},
            "per_fraction_min_identified": {
                FRACTION_LABELS[f]: min(len(cell_fits[(f, r)])
                                        for r in range(args.draws))
                for f in FRACTIONS},
        },
        "fractions": {FRACTION_LABELS[f]: per_fraction[f] for f in FRACTIONS},
        "adjacent_pairs": pairs_out,
        "onset": {v: {"fraction": onsets[v],
                      "fraction_label": (FRACTION_LABELS[onsets[v]]
                                         if onsets[v] else None),
                      "labels": [pairs_out[v][k]["classification"]["label"]
                                 for k in order],
                      "_why": ("the cheapest fraction above which every adjacent "
                               "pair is STABLE_AT_TOLERANCE. None means the "
                               "series does not settle anywhere in this ladder, "
                               "which is the registration's outcome 2: the "
                               "stability claim is MODEL-ONLY, written in those "
                               "words, and the sentence is not softened into "
                               "implying otherwise")}
                  for v in VARIANTS},
        "raw_budget_sensitivity": raw_insensitive,
        "reliability": reliability,
        "answer": answer,
    }
    out["_timing_seconds"] = round(time.time() - t_start, 1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"\nwrote {out_path}  ({out['_timing_seconds']:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
