#!/usr/bin/env python
"""The calibration slope, with a stem-clustered interval, at every grid column.

Run:  python scripts/run_calibration_curve.py --out results/pilot/calibration_curve.json

WHAT WAS MISSING

`results/pilot/generation_factorial.json` already holds a two-point calibration
line at every column of the generation grid and for both variants -- per column,
`arms/gemma_c/grid/<cell>/calibration/{exact,shared}` carries `slope`,
`intercept`, `additive_recovered` and `collapse_recovered`. Not one of those
slopes carries an interval. That is the whole gap this run fills.

It matters because of what the paper currently does instead. It prices
measurability against a pair-SNR gate of 1.5 that it concedes is post hoc, and
`results/pilot/gate_uncertainty.json` has since shown that gate to be borderline
at our own purchase on the population the budget is computed from. Amendment 2 of
`docs/reviews/2026-10-13-framing-response.md` asks for the cost to be reported as
a CURVE instead: the calibration slope with its interval at each column, which is
threshold-free and says directly what a generation buys. Amendment 1 of the same
document would make "the calibration slope is resolved away from zero" the
licence for reporting a budget at all, in place of the gate. Both amendments need
an interval on that slope, per column, which is what this artefact is.

THE SLOPE IS THE RELIABILITY RATIO, which is why it can carry that weight. The
line is fitted through two planted truths -- the collapse plant at budget
COLLAPSE_TRUTH and the additive plant at ADDITIVE_TRUTH -- so its slope is
(additive_recovered - collapse_recovered) / (ADDITIVE_TRUTH - COLLAPSE_TRUTH).
A slope of zero means a planted difference of one whole budget unit comes back as
nothing: no measured value maps to a truth and nothing is estimable at that
column. A slope equal to `FULL_RECOVERY_SLOPE` means the two plants come back
exactly as far apart as they were planted -- "the purchase recovering the plants",
in the reviewer's words.

BOTH REFERENCE POINTS ARE STRUCTURAL AND NEITHER IS A NEW THRESHOLD. Zero is
where the line stops being invertible. Full recovery is the planted distance
itself, imported from `run_planted_additive` and not restated. Nothing here is
chosen after seeing an answer, and no decision is re-made: this file discloses
precision, exactly as `run_gate_uncertainty.py` says of its own intervals.

THE MACHINERY IS REUSED, NOT REIMPLEMENTED, and that is load-bearing rather than
tidy. `two_point_calibration` reaches this file through
`run_calibration_uncertainty.line_from_anchors`; the per-column point line comes
from `run_generation_factorial.calibration`, the function that wrote the committed
figures; the stem indexing, the cluster draw, the percentile summary and the MDE
multiplier are `run_calibration_uncertainty`'s and `run_collapse_floor`'s. A
second copy of any of it that differed in the fourth decimal would make this
curve incomparable with the slopes the paper already prints, and the point of a
curve is that the committed column is one of its points.

REPRODUCTION, which is how this is known to be right. Every point slope,
intercept and anchor here is asserted EQUAL to the committed per-column figure,
per column and per variant, and the script aborts if any one of them is not. So
is `measured_within_calibrated_range` and the measured budget it is computed
from. The only new numbers in the file are intervals.

ONE SHARED STEM DRAW ACROSS THE WHOLE GRID. The replay retains the same 22
canonical stems at every column and in both variants -- asserted, not assumed --
so the bootstrap draws its 22 clusters once per replicate and every column and
both variants are re-medianed over THAT draw. Two consequences, both wanted. The
columns are paired, so a difference between two columns can be bootstrapped as a
difference and not inferred from whether two intervals happen to overlap. And a
difference between columns is then the generation count and not the draw, which
is `run_generation_factorial`'s own common-random-numbers stance.

CLUSTERING, rule 4: on canonical question stems, 22 of them on the cell set the
budget is computed from. That is the resolution of every interval here, and it is
the reason the reviewer hedged their bracket with "at this stem count".

MINIMUM DETECTABLE EFFECT, rule 7. "The slope is not resolved away from X" is a
null, so every reference comparison carries MDE = 2.80 * SE on
`run_collapse_floor.MDE_MULTIPLIER`, and `mde` is reported beside every margin
whether or not the comparison resolved.

THE DEGENERATE COLUMN IS REFUSED, NOT REPORTED. If a column's two anchors
coincide the slope is zero, the line does not invert, and a percentile interval
around it would be a zero-width interval reading as infinite precision. Such a
column returns `ci: None` with `interval_well_defined: False` and a `_why`, and
`tests/test_calibration_curve.py` drives that case rather than trusting this
paragraph.

SEEDS. `configs/pilot.yaml` only. The shared stem draw comes from
sha256(config_seed : "calibration_curve" : "shared_stem_draw") per the project's
derivation convention, so it cannot depend on where in any other stream it is
called. The REPLAY at each column uses `run_generation_factorial._replay_rng`,
which is the config seed itself -- that is what makes the point slopes reproduce.

Append-only: writes to --out, never mutates an existing artefact.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from planted_replay import ARMS, ArmReplay, headline_cells
from run_calibration_uncertainty import (line_from_anchors, median_over,
                                         stem_index, summarise)
from run_collapse_floor import MDE_MULTIPLIER
from run_depth2_snr import means_and_vars
from run_endpoints import build
from run_gate_uncertainty import read_grid_columns, resolve_columns
from run_generation_factorial import (_replay_rng, calibration,
                                      headline_budgets, prefix,
                                      within_calibrated_range)
from run_mixture_baseline import CONFIG
from run_planted_additive import (ADDITIVE_TRUTH, COLLAPSE_TRUTH,
                                  PLANTS_BY_TRUTH)

from idcollapse.provenance import bases_for

GEN = pathlib.Path("results/gen")
FACTORIAL = pathlib.Path("results/pilot/generation_factorial.json")
UNCERTAINTY = pathlib.Path("results/pilot/calibration_uncertainty.json")
DEFAULT_OUT = pathlib.Path("results/pilot/calibration_curve.json")

# Both calibration variants, in the order run_generation_factorial reports them.
# "exact" is the pipeline the paper ran (the fit sees the un-noised population
# baseline); "shared" is the correlated-error plant (one baseline draw per cell,
# subtracted from the regressand and from both regressors). The paper's story
# turns on their difference, so neither is primary here.
VARIANTS = ("exact", "shared")

# The replay's plant replications. 20 is run_generation_factorial's own default
# and the count the committed per-column calibrations were written with; the
# point slopes do not reproduce at any other value, and the reproduction assert
# in `anchors_at` is what verifies that.
REPS = 20

# The two reference points the slope is read against. NEITHER IS A GATE.
#
# Zero is where the two-point line stops being invertible: a planted difference
# of one budget unit comes back as nothing, so no measured value maps to a truth.
# It is the reference Amendment 1 of the framing response proposes as the paper's
# licence.
#
# Full recovery is the planted distance itself -- what "the purchase recovering
# the plants" means -- and it is DERIVED from the two truths rather than typed,
# so it cannot disagree with the plants the line is fitted through.
NO_INFORMATION_SLOPE = 0.0
FULL_RECOVERY_SLOPE = ADDITIVE_TRUTH - COLLAPSE_TRUTH

# `run_generation_factorial.calibration`'s own invertibility bar, imported in
# spirit by being read off that function's output rather than restated as a
# comparison here. Kept as a constant only for the degenerate-column refusal
# message, which has to name the bar it applied.
INVERTIBLE_EPS = 1e-6

# Equality, not closeness. The committed per-column slopes came out of the same
# functions on the same seed, so they reproduce bit for bit; a tolerance here
# would let a near-copy pass. Reported as a max abs diff anyway, because
# "reproduced exactly" is a measurement and not a hope.
REPRODUCE_TOL = 0.0


# ---------------------------------------------------------------- pure parts
#
# Everything to `main()` is a function of its arguments.
# tests/test_calibration_curve.py drives each on input whose answer is known by
# construction, because a two-point fit through resampled medians is exactly the
# kind of arithmetic that returns a plausible wrong number in silence.

def full_recovery_slope(additive_truth: float = ADDITIVE_TRUTH,
                        collapse_truth: float = COLLAPSE_TRUTH) -> float:
    """The slope a replay that recovered both plants exactly would have.

    The line is fitted through (collapse_truth, collapse_recovered) and
    (additive_truth, additive_recovered), so a replay that returned each plant at
    its planted value has slope (additive_truth - collapse_truth) / the same
    difference -- which is 1 on this plant pair, and is written as the difference
    rather than as 1 so that a change to either truth propagates here.
    """
    return float(additive_truth - collapse_truth)


def shared_draws(uniq, rng, n_boot: int):
    """`n_boot` cluster draws over `uniq`, as a list of drawn-stem arrays.

    Factored out so the draw is an OBJECT that can be recorded, injected and
    shared. Every column and both variants are re-medianed over the SAME list, so
    column-to-column differences can be bootstrapped as differences; a function
    that drew its own inside each column could not be shown to have shared them,
    and this one can -- tests/test_calibration_curve.py injects a draw list and
    checks the hand-computed medians come back.

    The draw is `rng.choice(uniq, size=len(uniq), replace=True)`, which is what
    `run_collapse_floor.stem_boot` and `run_calibration_uncertainty`'s joint
    bootstrap both draw, so an interval built on this is on the same basis as
    every other interval in this paper.
    """
    uniq = np.asarray(uniq)
    return [rng.choice(uniq, size=len(uniq), replace=True)
            for _ in range(n_boot)]


def bootstrap_line(anchors, draws):
    """Refit the two-point line on each shared stem draw. Pure.

    `anchors` is {"collapse": (stems, values), "additive": (stems, values)} --
    the replay's per-fit recovered budgets, alpha + beta, one row per surviving
    (cell, repetition). Per draw each anchor is RE-MEDIANED over the rows
    belonging to the drawn stems and the line is refitted through the pair, which
    is `run_calibration_uncertainty`'s joint-bootstrap body with the measured-cell
    leg removed: here the line itself is the estimand.

    Returns {"slope", "intercept", "collapse_anchor", "additive_anchor"} as
    float arrays of length len(draws).

    Raises when the two anchors do not index the same stems. They are two replays
    of one cell set, so they should -- and if they stopped, a drawn stem would be
    present in one anchor and missing from the other, and re-medianing the pair
    over "that draw" would silently be two different draws.
    """
    idx, uniq = {}, {}
    for name in ("collapse", "additive"):
        stems, _vals = anchors[name]
        uniq[name], idx[name] = stem_index(stems)
    if list(uniq["collapse"]) != list(uniq["additive"]):
        raise ValueError(
            f"the two anchors index different stems -- collapse has "
            f"{len(uniq['collapse'])}, additive has {len(uniq['additive'])}; a "
            f"shared draw over one of them is not a shared draw over both")

    n = len(draws)
    out = {k: np.empty(n) for k in ("slope", "intercept", "collapse_anchor",
                                    "additive_anchor")}
    for b, drawn in enumerate(draws):
        col = median_over(anchors["collapse"][1], idx["collapse"], drawn)
        add = median_over(anchors["additive"][1], idx["additive"], drawn)
        slope, intercept = line_from_anchors(col, add)
        out["slope"][b] = slope
        out["intercept"][b] = intercept
        out["collapse_anchor"][b] = col
        out["additive_anchor"][b] = add
    return out


def guarded_summary(samples, point, *, invertible: bool, what: str):
    """`summarise`, with the two degenerate outcomes refused rather than dressed.

    An interval on a slope has two ways of being meaningless, and both have to be
    states of their own rather than numbers that happen to look small.

      * The line does not invert at all -- the two anchors coincide, so the slope
        is zero or below the invertibility bar. De-attenuation there divides by
        zero, so there is no estimand to put an interval on. `ci` is None.
      * Every replicate returned the identical slope, so the percentile interval
        has zero width. That reads as infinite precision and is in fact no
        information: it happens when the statistic does not depend on the draw.

    Neither returns an inf, a nan, or a zero-width interval presented as an
    ordinary one. `interval_well_defined` is the field a reader checks first.
    """
    samples = np.asarray(samples, float)
    n_nonfinite = int(np.sum(~np.isfinite(samples)))
    if not invertible:
        return {"point": float(point), "ci": None, "se": None, "mde": None,
                "width": None, "excludes_zero": None,
                "n_boot": int(samples.size), "n_nonfinite": n_nonfinite,
                "interval_well_defined": False,
                "degenerate": "line not invertible",
                "_why": (f"the two planted anchors coincide to within "
                         f"{INVERTIBLE_EPS:g}, so the {what} has no estimand: "
                         f"de-attenuation at this column divides by zero and an "
                         f"interval around it would describe nothing")}
    if n_nonfinite:
        return {"point": float(point), "ci": None, "se": None, "mde": None,
                "width": None, "excludes_zero": None,
                "n_boot": int(samples.size), "n_nonfinite": n_nonfinite,
                "interval_well_defined": False,
                "degenerate": "non-finite replicates",
                "_why": (f"{n_nonfinite} of {samples.size} replicates of the "
                         f"{what} are not finite, so no percentile of them is a "
                         f"quantile of a distribution")}
    got = summarise(samples, point)
    got["n_nonfinite"] = 0
    got["interval_well_defined"] = bool(got["width"] > 0.0)
    if not got["interval_well_defined"]:
        got["degenerate"] = "zero-width interval"
        got["_why"] = (f"every replicate returned the identical {what}, so the "
                       f"percentile interval has zero width by construction; "
                       f"that is no information, not perfect precision")
    return got


def reference_row(summary, reference: float, name: str) -> dict:
    """Where a slope interval sits relative to a reference, with its MDE.

    `resolved` is the field the reviewer's amendment turns on: a point that sits
    above a reference and an interval that straddles it are not the same finding,
    and only the boolean distinguishes them. A column with no interval returns
    None and never False -- "not resolved" and "not measured" are different
    states, and collapsing them would read as a result.

    `mde` is carried whether or not the comparison resolved, which is rule 7: an
    unresolved comparison is a null, and a null without the smallest effect it
    could have detected is not reportable.
    """
    margin = float(summary["point"]) - float(reference)
    out = {"reference_name": name, "reference": float(reference),
           "margin": margin,
           "se": summary["se"], "mde": summary["mde"],
           "margin_over_se": (abs(margin) / summary["se"]
                              if summary["se"] else None),
           "margin_over_mde": (abs(margin) / summary["mde"]
                               if summary["mde"] else None)}
    ci = summary["ci"]
    if ci is None:
        out.update({"resolved": None, "side": None, "label": None,
                    "_why": "no interval was computed at this column"})
        return out
    if ci[0] > reference:
        side, lab = "above", "ABOVE"
    elif ci[1] < reference:
        side, lab = "below", "BELOW"
    else:
        side, lab = None, "CONTAINS"
    out.update({"resolved": bool(lab != "CONTAINS"), "side": side,
                "label": lab})
    return out


def intervals_overlap(a, b) -> bool | None:
    """Do two percentile intervals share a point? None when either is missing.

    Reported beside the PAIRED difference and never instead of it. Two
    non-overlapping intervals imply a resolved difference, but two overlapping
    ones do not imply an unresolved one -- the columns share their stems, so the
    difference is far better resolved than the overlap suggests. The field is
    here because a reader will compute it by eye from the table otherwise.
    """
    if a is None or b is None:
        return None
    return bool(a[0] <= b[1] and b[0] <= a[1])


def paired_delta(series_a, series_b, point_a: float, point_b: float,
                 *, what: str) -> dict:
    """Interval on (b - a) from ONE shared stem draw per replicate.

    `series_a` and `series_b` are two columns' slope replicates, drawn in the same
    order from the same draw list, so differencing them replicate by replicate
    carries the correlation between the columns instead of assuming it away. The
    columns are two run-count restrictions of the SAME 22 stems, so that
    correlation is large and quadrature on the two separate SEs would be badly
    wrong in a direction nothing reports.

    The point is the difference of the two FULL-SAMPLE points, not the mean of
    the replicate differences.
    """
    a, b = np.asarray(series_a, float), np.asarray(series_b, float)
    if a.shape != b.shape:
        raise ValueError(f"paired columns must share their draws: {a.shape} "
                         f"against {b.shape}")
    got = guarded_summary(b - a, float(point_b) - float(point_a),
                          invertible=True, what=what)
    se_a, se_b = float(np.std(a, ddof=1)), float(np.std(b, ddof=1))
    got["se_if_columns_independent"] = float(np.hypot(se_a, se_b))
    got["correlation_between_columns"] = (
        float(np.corrcoef(a, b)[0, 1]) if se_a > 0 and se_b > 0 else None)
    got["_why_paired"] = (
        "both columns re-median the same 22 stems and differ only in how many "
        "generations were bought, so quadrature on their separate SEs prices a "
        "correlation that is there; this SE is the difference bootstrapped whole")
    return got


def bracket_pattern(cheap: dict, purchased: dict, middles: list[dict]) -> dict:
    """The reviewer's bracket, as fields, from the three columns it names.

    Their condition, verbatim from docs/reviews/2026-10-13-framing-response.md:
    a bracket "reads as a result ... only if both ends are resolved: one
    generation failing with intervals entirely below, the purchase recovering the
    plants, and the middle unresolved at this stem count".

    Each clause is one boolean on the slope's position relative to
    FULL_RECOVERY_SLOPE, so the pattern is read off the data rather than argued:

      * cheap end FAILS            -- its interval lies entirely below full recovery
      * purchase RECOVERS          -- its interval contains full recovery (or is above it)
      * middle UNRESOLVED          -- it contains full recovery while the cheap end does not,
                                      i.e. it cannot be told apart from the working end

    `pattern` is one of four labels and `holds` is the conjunction. A pattern
    other than the reviewer's is a finding about the amendment, not a failure of
    this function, and the label says which one it is.
    """
    def recovers(row):
        return None if row is None else bool(row["label"] in ("CONTAINS",
                                                              "ABOVE"))

    cheap_fails = None if cheap is None else bool(cheap["label"] == "BELOW")
    purchased_recovers = recovers(purchased)
    middles_recover = [recovers(m) for m in middles]
    middle_unresolved = bool(middles) and all(m is True for m in middles_recover)

    if cheap_fails and purchased_recovers:
        pattern = "BRACKET: CHEAP END FAILS, PURCHASE RECOVERS THE PLANTS"
    elif cheap_fails and purchased_recovers is False:
        pattern = "NO COLUMN RECOVERS THE PLANTS, INCLUDING THE PURCHASE"
    elif cheap_fails is False and purchased_recovers:
        pattern = "EVERY COLUMN IS CONSISTENT WITH RECOVERING THE PLANTS"
    else:
        pattern = "MIXED OR UNDETERMINED"
    return {
        "cheap_end_fails_below_full_recovery": cheap_fails,
        "purchase_recovers_the_plants": purchased_recovers,
        "middle_columns_consistent_with_full_recovery": middles_recover,
        "middle_unresolved_against_the_working_end": middle_unresolved,
        "pattern": pattern,
        "holds": bool(cheap_fails and purchased_recovers and middle_unresolved),
        "_condition": (
            "docs/reviews/2026-10-13-framing-response.md: a bracket reads as a "
            "result only if both ends are resolved -- one generation failing "
            "with intervals entirely below, the purchase recovering the plants, "
            "and the middle unresolved at this stem count"),
    }


def draw_rng(seed: int) -> np.random.Generator:
    """The shared stem draw's generator, derived from the config seed.

    sha256(config_seed : "calibration_curve" : "shared_stem_draw"), the
    per-record derivation convention in CLAUDE.md, so this draw list cannot
    depend on where in any other stream it is produced. The REPLAY at each column
    deliberately does not use it -- that is `_replay_rng`, the config seed
    itself, which is what makes the point slopes reproduce the committed ones.
    """
    h = hashlib.sha256(
        f"{seed}:calibration_curve:shared_stem_draw".encode()).hexdigest()
    return np.random.default_rng(int(h[:16], 16))


# ------------------------------------------------------------- the machinery

def anchors_at(replay, pop_full, d1_full, d2_full, cell_keys, r_tracer: int,
               r_pair: int, variant: str, reps: int, config_seed: int):
    """One column's two planted anchors, WITH their per-fit rows kept.

    `run_generation_factorial.calibrate_at` does this and returns only the two
    medians, which is all the committed artefact needed; a bootstrap needs the
    rows behind them. Everything else is that function's body unchanged -- the
    same three vector tables overridden with the column's run counts, the same
    cell restriction to the cells the MEASUREMENT retained, the same
    `_replay_rng(config_seed)` taken fresh per truth, and the same
    `run_generation_factorial.calibration` for the line.

    That is not a near-copy standing in for it: `main` asserts the line this
    returns is bit-identical to the committed column's, per column and per
    variant, and aborts otherwise. Which makes these rows THE committed anchors'
    own data rather than a second replay's.

    Returns (cal, anchors, detail) where `anchors` is
    {"collapse": (stems, values), "additive": (stems, values)}.
    """
    replay.pop0 = {i: (v[0], v[1], r_tracer) for i, v in pop_full.items()}
    replay.d1 = {k: (v[0], v[1], r_tracer) for k, v in d1_full.items()}
    replay.d2 = {k: (v[0], v[1], r_pair) for k, v in d2_full.items()}
    keep = set(cell_keys)
    replay.cells = [c for c in replay._all_cells if (c[0], c[1]) in keep]

    by_truth, points, detail = {}, {}, {}
    for truth, (a_true, b_true) in PLANTS_BY_TRUTH.items():
        stems, al, be, clip = replay.fits("model", a_true, b_true, variant,
                                          reps, _replay_rng(config_seed))
        if not al:
            raise SystemExit(
                f"  ABORT: the replay produced no fit at R={r_tracer},"
                f"Rp={r_pair} on the {variant} variant at planted truth "
                f"{truth}. The committed artefact has a line there, so this is "
                f"a disagreement with it and not a property of the data.")
        vals = np.asarray(al, float) + np.asarray(be, float)
        name = "additive" if truth == ADDITIVE_TRUTH else "collapse"
        by_truth[name] = (np.asarray(stems), vals)
        points[name] = float(np.median(vals))
        detail[name] = {"n_fits": int(vals.size), "clip_rate": float(clip),
                        "planted_truth": float(truth)}
    cal = calibration(points["additive"], points["collapse"])
    cal.update({"variant": variant, "n_cells_replayed": len(replay.cells)})
    return cal, by_truth, detail


def reproduce(cal, committed, measured_point, committed_cell, tag, variant):
    """Hold this column's point line against the committed one. Exact or abort.

    Four fields, because a slope that matched while an anchor did not would mean
    the two anchors had moved together -- which is a different replay returning
    the same line, and the curve would then be comparable with the committed
    figures by coincidence.
    """
    fields = ("slope", "intercept", "collapse_recovered", "additive_recovered")
    diffs = {f: abs(float(cal[f]) - float(committed[f])) for f in fields}
    want_measured = float(committed_cell["budget_naive"]["point"])
    diffs["measured_budget"] = abs(float(measured_point) - want_measured)
    worst = max(diffs.values())
    if worst > REPRODUCE_TOL:
        raise SystemExit(
            f"  ABORT: the point calibration recomputed at {tag}/{variant} is "
            f"not the committed one (worst field difference {worst:.3e}): "
            f"{ {k: v for k, v in diffs.items() if v > REPRODUCE_TOL} }. An "
            f"interval on a line the paper does not print is not a curve "
            f"through its figures. Recomputed {dict((f, cal[f]) for f in fields)}"
            f" against committed "
            f"{dict((f, committed[f]) for f in fields)}.")
    return {"diffs": diffs, "max_abs_diff": worst, "exact": True,
            "committed": {f: float(committed[f]) for f in fields},
            "recomputed": {f: float(cal[f]) for f in fields},
            "measured_budget": {"recomputed": float(measured_point),
                                "committed": want_measured}}


def compare_with_committed_basis(slope_summary, path=UNCERTAINTY):
    """This curve's committed-basis slope interval against the one already in the
    paper, which was computed on a different basis and a different stream.

    `results/pilot/calibration_uncertainty.json` stem-bootstraps the same two-point
    line at the arm's committed basis. It is NOT the same estimator as this
    curve's top column and the differences are known in advance rather than
    discovered: that run replays the FULL headline cell set at 25 replications
    and consumes one sequential generator across four plant replays, while the
    factorial restricts the replay to the cells the measurement retained at the
    column and runs 20 replications from a generator taken fresh per truth. So
    the two are two estimates of one quantity and the honest check is whether
    each point lies inside the other's interval, reported with the absolute
    differences -- not an equality assert, which would fail for a reason that is
    not an error.
    """
    if not path.exists():
        return {"available": False,
                "_why": f"{path} is not present; nothing to compare against"}
    other = json.loads(path.read_text())
    theirs = other["calibration_distribution"]["model"]["slope"]
    mine = slope_summary
    out = {
        "available": True, "artefact": str(path),
        "their_basis": other.get("_basis"), "their_reps": other.get("_reps"),
        "their_n_boot": other.get("_n_boot"),
        "their_quantile_basis": other.get("_quantile_basis"),
        "theirs": {k: theirs[k] for k in ("point", "ci", "se", "mde")},
        "mine": {k: mine[k] for k in ("point", "ci", "se", "mde")},
        "abs_diff_point": abs(float(mine["point"]) - float(theirs["point"])),
        "abs_diff_se": (abs(float(mine["se"]) - float(theirs["se"]))
                        if mine["se"] is not None else None),
    }
    if mine["ci"] is None:
        out.update({"intervals_overlap": None,
                    "their_point_within_my_interval": None,
                    "my_point_within_their_interval": None,
                    "consistent": None})
        return out
    out["abs_diff_ci"] = [abs(float(mine["ci"][i]) - float(theirs["ci"][i]))
                          for i in (0, 1)]
    out["intervals_overlap"] = intervals_overlap(mine["ci"], theirs["ci"])
    out["their_point_within_my_interval"] = bool(
        mine["ci"][0] <= theirs["point"] <= mine["ci"][1])
    out["my_point_within_their_interval"] = bool(
        theirs["ci"][0] <= mine["point"] <= theirs["ci"][1])
    out["consistent"] = bool(out["their_point_within_my_interval"]
                             and out["my_point_within_their_interval"])
    out["_why_not_asserted_equal"] = (
        "different basis, cell set, replication count and rng stream: that run "
        "replays the full headline cell set at 25 replications on one sequential "
        "generator, this column restricts the replay to the cells the "
        "measurement retained and runs 20 replications from a generator taken "
        "fresh per truth. Two estimates of one quantity, so the check is mutual "
        "containment and not equality")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None,
                    help="results are append-only; this path must not exist")
    ap.add_argument("--arm", default=None,
                    help="arm key; defaults to build_paper_tables.GENERATION_ARM")
    ap.add_argument("--n-boot", type=int, default=10_000,
                    help="shared stem-clustered draws, as every other interval "
                         "in this paper uses")
    ap.add_argument("--reps", type=int, default=REPS,
                    help="plant replications; the committed per-column "
                         "calibrations were written at the default and the "
                         "reproduction assert fails at any other value")
    args = ap.parse_args()

    out_path = pathlib.Path(args.out or DEFAULT_OUT)
    if out_path.exists():
        print(f"REFUSING to overwrite {out_path} (results are append-only). "
              f"Pass --out to write elsewhere.", file=sys.stderr)
        return 1

    raw_cols, table_arm, how = read_grid_columns()
    arm_key = args.arm or table_arm
    if arm_key not in ARMS:
        print(f"unknown arm {arm_key!r}; known: {', '.join(ARMS)}",
              file=sys.stderr)
        return 1
    slug, arm_label, cells_path = ARMS[arm_key]

    cfg = yaml.safe_load(CONFIG.read_text())
    seed = int(cfg["seed"])
    gate_cos = float(cfg["analysis"]["collinearity_gate"])

    fac = json.loads(FACTORIAL.read_text())
    if arm_key not in fac["arms"]:
        print(f"{FACTORIAL} holds no arm {arm_key!r}", file=sys.stderr)
        return 1
    farm = fac["arms"][arm_key]
    cols, keys = resolve_columns(raw_cols, int(farm["_run_basis"]["depth2"]))
    absent = [k for k in keys if k not in farm["grid"]]
    if absent:
        print(f"{FACTORIAL} holds no {absent} for {arm_key}: a slope interval "
              f"would name a column that was never computed", file=sys.stderr)
        return 1

    print("=" * 104)
    print(f"THE CALIBRATION CURVE -- slope with an interval per column, "
          f"{arm_label} ({slug})")
    print(f"  columns: GRID_COLUMNS from build_paper_tables ({how}) -> "
          f"{', '.join(keys)}")
    print(f"  variants: {', '.join(VARIANTS)}   plants: collapse "
          f"{COLLAPSE_TRUTH}, additive {ADDITIVE_TRUTH}")
    print(f"  references: no information {NO_INFORMATION_SLOPE}, full recovery "
          f"{FULL_RECOVERY_SLOPE} (= additive truth - collapse truth)")
    print(f"  MDE multiplier {MDE_MULTIPLIER}   bootstrap {args.n_boot:,} "
          f"shared stem draws   reps {args.reps}")
    print("  DISCLOSURE, NOT A NEW GATE: nothing is re-decided here and no "
          "threshold is introduced")
    print("=" * 104)

    # ---- the fixed, full-data objects every column reuses -----------------
    mv = means_and_vars(slug)
    pop_full = {i: v for (_k, i), v in mv[0].items()}
    d1_full, d2_full = mv[1], mv[2]
    replay = ArmReplay(arm_key, cfg, want_human=False, log=lambda *_a: None)
    replay._all_cells = list(replay.cells)
    headline = headline_cells(pathlib.Path(cells_path))
    print(f"\n  headline cell set: {len(headline):,}  ({cells_path})")

    # ---- pass 1: every column's anchors, and the canonical stem set -------
    print("\n  pass 1 of 2 -- replaying both plants at each column, and holding "
          "the point line against the committed one")
    per_column: dict = {}
    canonical = None
    for (r, rp), tag in zip(cols, keys, strict=True):
        pop, sing, pairs, _nz = build(slug, tracer_runs=prefix(r),
                                      pair_runs=prefix(rp))
        stems, budgets, cell_keys, att = headline_budgets(
            headline, pop, sing, pairs, gate_cos)
        if not len(budgets):
            print(f"  ABORT: no identified cell at {tag}", file=sys.stderr)
            return 1
        # stem_boot's `point` IS stat(values), so the committed `budget_naive`
        # point is the median of exactly these budgets. Taken directly: the
        # measured budget is needed as a POINT here (for
        # `measured_within_calibrated_range`) and re-bootstrapping it would be a
        # second copy of an interval the factorial already reports.
        measured_point = float(np.median(budgets))
        entry = {"r_depth01": r, "r_depth2": rp,
                 "n_cells_measured": int(len(budgets)),
                 "n_stems_measured": int(len(np.unique(stems))),
                 "identified_share": att["identified_share"],
                 "measured_budget_point": measured_point,
                 "variants": {}}
        for variant in VARIANTS:
            cal, anchors, detail = anchors_at(
                replay, pop_full, d1_full, d2_full, cell_keys, r, rp, variant,
                args.reps, seed)
            committed = farm["grid"][tag]["calibration"][variant]
            repro = reproduce(cal, committed, measured_point,
                              farm["grid"][tag], tag, variant)
            uniq, _idx = stem_index(anchors["collapse"][0])
            got_stems = [str(x) for x in uniq]
            if canonical is None:
                canonical = got_stems
            elif got_stems != canonical:
                print(f"  ABORT: {tag}/{variant} retains stems {got_stems}, "
                      f"not the canonical {canonical}. A draw list shared "
                      f"across columns is only shared if every column indexes "
                      f"the same clusters.", file=sys.stderr)
                return 1
            entry["variants"][variant] = {
                "calibration": cal, "reproduction": repro,
                "anchor_detail": detail,
                "n_stems_replayed": int(len(uniq)),
                "_anchors": anchors,
            }
            print(f"    {tag:<11} {variant:<7} slope {cal['slope']:.4f}  "
                  f"intercept {cal['intercept']:+.4f}  collapse "
                  f"{cal['collapse_recovered']:.4f}  additive "
                  f"{cal['additive_recovered']:.4f}  "
                  f"invertible {str(cal['invertible']):<5}  "
                  f"reproduced {'EXACT' if repro['exact'] else 'DIFFERS'}")
        per_column[tag] = entry
    print(f"  all {len(keys) * len(VARIANTS)} point lines reproduce the "
          f"committed ones exactly; canonical stem count {len(canonical)}")

    # ---- the shared draw list ---------------------------------------------
    draws = shared_draws(canonical, draw_rng(seed), args.n_boot)
    print(f"\n  pass 2 of 2 -- {args.n_boot:,} shared stem draws over "
          f"{len(canonical)} clusters, reused at every column and both variants")

    series: dict = {}
    for tag in keys:
        for variant in VARIANTS:
            v = per_column[tag]["variants"][variant]
            boot = bootstrap_line(v.pop("_anchors"), draws)
            series[(tag, variant)] = boot
            cal = v["calibration"]
            inv = bool(cal["invertible"])
            v["slope"] = guarded_summary(boot["slope"], cal["slope"],
                                         invertible=inv, what="slope")
            v["intercept"] = guarded_summary(boot["intercept"],
                                             cal["intercept"],
                                             invertible=inv, what="intercept")
            # The anchors are medians, not ratios: they have an estimand whether
            # or not the line inverts, so they are summarised unguarded-by-slope.
            v["collapse_anchor"] = guarded_summary(
                boot["collapse_anchor"], cal["collapse_recovered"],
                invertible=True, what="collapse anchor")
            v["additive_anchor"] = guarded_summary(
                boot["additive_anchor"], cal["additive_recovered"],
                invertible=True, what="additive anchor")
            v["slope_vs_no_information"] = reference_row(
                v["slope"], NO_INFORMATION_SLOPE, "no information (zero slope)")
            v["slope_vs_full_recovery"] = reference_row(
                v["slope"], FULL_RECOVERY_SLOPE,
                "full recovery (the planted distance)")
            v["resolved_away_from_zero"] = v["slope_vs_no_information"][
                "resolved"]
            # Item 4: the committed boolean, reproduced and reported beside the
            # interval. At R=1 it is False on `exact` and True on `shared`, and
            # that contrast is the point: the de-attenuated figure at the cheap
            # end extrapolates past an endpoint that was planted.
            got_within = within_calibrated_range(
                per_column[tag]["measured_budget_point"], cal)
            want_within = (farm["grid"][tag]["budget_deattenuated"][variant]
                           or {}).get("measured_within_calibrated_range")
            if want_within is not None and got_within != want_within:
                print(f"  ABORT: measured_within_calibrated_range recomputed "
                      f"{got_within} at {tag}/{variant}, committed "
                      f"{want_within}", file=sys.stderr)
                return 1
            v["measured_within_calibrated_range"] = {
                "recomputed": got_within, "committed": want_within,
                "reproduced": bool(want_within is not None
                                   and got_within == want_within),
                "measured_budget": per_column[tag]["measured_budget_point"],
                "calibrated_range": [min(cal["collapse_recovered"],
                                         cal["additive_recovered"]),
                                     max(cal["collapse_recovered"],
                                         cal["additive_recovered"])],
                "_why": ("outside the range, de-attenuation extrapolates past "
                         "an endpoint that was planted and the returned truth "
                         "is a value the calibration never saw")}

    # ---- the printed curve -------------------------------------------------
    for variant in VARIANTS:
        print(f"\n  {variant.upper()} variant")
        print(f"  {'column':<11} {'slope':>7} {'95% CI':>18} {'se':>7} "
              f"{'mde':>7} {'vs 0':>9} {'vs full':>9} {'in range':>9}")
        print("  " + "-" * 92)
        for tag in keys:
            v = per_column[tag]["variants"][variant]
            s = v["slope"]
            ci = ("     --            " if s["ci"] is None
                  else f"[{s['ci'][0]:>7.4f},{s['ci'][1]:>7.4f}]")
            print(f"  {tag:<11} {s['point']:>7.4f} {ci:>18} "
                  f"{(s['se'] or float('nan')):>7.4f} "
                  f"{(s['mde'] or float('nan')):>7.4f} "
                  f"{str(v['slope_vs_no_information']['label']):>9} "
                  f"{str(v['slope_vs_full_recovery']['label']):>9} "
                  f"{str(v['measured_within_calibrated_range']['recomputed']):>9}")

    # ---- paired column differences: what a generation buys -----------------
    #
    # The quantity the amendment is actually about. Two columns share their 22
    # stems and their draw list, so the difference between their slopes is
    # bootstrapped as a difference; interval overlap is reported beside it and
    # never instead of it.
    cheap, top = keys[0], keys[-1]
    deltas: dict = {}
    for variant in VARIANTS:
        per_variant = {}
        for i, tag in enumerate(keys):
            row = {}
            for base_name, base in (("cheap_end", cheap),
                                    ("previous_column",
                                     keys[i - 1] if i else None),
                                    ("purchased_end", top)):
                if base is None or base == tag:
                    continue
                a = series[(base, variant)]["slope"]
                b = series[(tag, variant)]["slope"]
                pa = per_column[base]["variants"][variant]["calibration"]["slope"]
                pb = per_column[tag]["variants"][variant]["calibration"]["slope"]
                d = paired_delta(a, b, pa, pb,
                                 what=f"slope difference {tag} - {base}")
                d["against"] = base
                d["resolved"] = (None if d["ci"] is None
                                 else bool(d["ci"][0] > 0 or d["ci"][1] < 0))
                d["intervals_overlap"] = intervals_overlap(
                    per_column[base]["variants"][variant]["slope"]["ci"],
                    per_column[tag]["variants"][variant]["slope"]["ci"])
                row[base_name] = d
            per_variant[tag] = row
        deltas[variant] = per_variant
        print(f"\n  {variant.upper()} -- paired slope difference against the "
              f"cheap end ({cheap})")
        for tag in keys[1:]:
            d = per_variant[tag]["cheap_end"]
            ci = ("        --                 " if d["ci"] is None
                  else f"[{d['ci'][0]:>+8.4f},{d['ci'][1]:>+8.4f}]")
            corr = d["correlation_between_columns"]
            print(f"    {tag:<11} {d['point']:>+8.4f} {ci}  se "
                  f"{(d['se'] if d['se'] is not None else float('nan')):.4f}  "
                  f"corr {(corr if corr is not None else float('nan')):+.3f}"
                  f"  resolved {d['resolved']}   intervals overlap "
                  f"{d['intervals_overlap']}")

    # ---- the bracket reading, as fields ------------------------------------
    reading: dict = {}
    for variant in VARIANTS:
        rows = {tag: per_column[tag]["variants"][variant] for tag in keys}
        zero_resolved = {t: rows[t]["slope_vs_no_information"]["resolved"]
                         for t in keys}
        full_label = {t: rows[t]["slope_vs_full_recovery"]["label"]
                      for t in keys}
        middles = keys[1:-1]
        pattern = bracket_pattern(
            rows[cheap]["slope_vs_full_recovery"],
            rows[top]["slope_vs_full_recovery"],
            [rows[m]["slope_vs_full_recovery"] for m in middles])
        rises = {t: deltas[variant][t]["cheap_end"]["resolved"]
                 for t in keys[1:]}
        reading[variant] = {
            "cheap_end": cheap, "purchased_end": top, "middle_columns": middles,
            "resolved_away_from_zero": zero_resolved,
            "resolved_away_from_zero_at_every_column": bool(
                all(v is True for v in zero_resolved.values())),
            "columns_not_resolved_away_from_zero": [
                t for t in keys if zero_resolved[t] is not True],
            "smallest_slope_the_cheap_end_could_resolve":
                rows[cheap]["slope"]["mde"],
            "position_against_full_recovery": full_label,
            "bracket": pattern,
            "slope_resolved_above_the_cheap_end": rises,
            "cheapest_column_resolved_above_the_cheap_end": next(
                (t for t in keys[1:] if rises[t] is True), None),
            "slope_rises_monotonically": bool(
                all(rows[keys[i]]["calibration"]["slope"]
                    <= rows[keys[i + 1]]["calibration"]["slope"]
                    for i in range(len(keys) - 1))),
            "curve_is_flat": bool(
                not any(v is True for v in rises.values())),
            "licence_discriminates_between_columns": bool(
                not all(v is True for v in zero_resolved.values())),
            "_licence_reading": (
                "Amendment 1 would make 'the calibration slope is resolved away "
                "from zero' the licence for reporting a budget. "
                "`resolved_away_from_zero_at_every_column` is whether that "
                "licence separates the columns of this grid at all: if it is "
                "true, the licence is satisfied at one generation per profile as "
                "well as at the purchase, and it cannot by itself price "
                "anything. `licence_discriminates_between_columns` is the "
                "negation, stated as its own field so a reader does not have to "
                "invert a boolean to find the answer"),
            "_bracket_reading": (
                "Amendment 2 asks for the cost as a curve and the framing "
                "response's bracket needs both ends resolved against FULL "
                "RECOVERY, not against zero. `bracket.pattern` says which of the "
                "four patterns this data shows, and `slope_resolved_above_the_"
                "cheap_end` is the separate and better-powered question of "
                "whether a generation buys a measurable increase in slope -- "
                "better powered because the columns share their stems, so that "
                "difference is bootstrapped as a difference"),
        }

    for variant in VARIANTS:
        rd = reading[variant]
        print(f"\n  READING [{variant}]")
        print(f"    resolved away from zero at every column: "
              f"{rd['resolved_away_from_zero_at_every_column']}  "
              f"-> the licence discriminates between columns: "
              f"{rd['licence_discriminates_between_columns']}")
        print(f"    against full recovery ({FULL_RECOVERY_SLOPE}): "
              + "  ".join(f"{t}={rd['position_against_full_recovery'][t]}"
                          for t in keys))
        print(f"    bracket pattern: {rd['bracket']['pattern']}   holds: "
              f"{rd['bracket']['holds']}")
        print(f"    slope rises monotonically: "
              f"{rd['slope_rises_monotonically']}   curve is flat: "
              f"{rd['curve_is_flat']}")

    # ---- the committed-basis cross-check -----------------------------------
    cross = compare_with_committed_basis(
        per_column[top]["variants"]["exact"]["slope"])
    if cross.get("available"):
        print(f"\n  CROSS-CHECK against {UNCERTAINTY} at the committed basis "
              f"({top}, exact)")
        print(f"    theirs {cross['theirs']['point']:.4f} "
              f"[{cross['theirs']['ci'][0]:.4f}, {cross['theirs']['ci'][1]:.4f}]"
              f"  se {cross['theirs']['se']:.4f}")
        print(f"    mine   {cross['mine']['point']:.4f} "
              f"[{cross['mine']['ci'][0]:.4f}, {cross['mine']['ci'][1]:.4f}]"
              f"  se {cross['mine']['se']:.4f}")
        print(f"    abs diff: point {cross['abs_diff_point']:.3e}  se "
              f"{cross['abs_diff_se']:.3e}  ci "
              f"[{cross['abs_diff_ci'][0]:.3e}, {cross['abs_diff_ci'][1]:.3e}]")
        print(f"    mutually consistent (each point inside the other's "
              f"interval): {cross['consistent']}")

    out = {
        "_what": (
            "the two-point calibration slope with a stem-clustered 95% interval "
            "at every column of the generation grid the paper's table prints, "
            "for both calibration variants, with both anchors' intervals, the "
            "paired column-to-column differences, and whether the slope is "
            "resolved away from zero and away from full recovery at each column"),
        "_prompted_by": (
            "docs/reviews/2026-10-13-framing-response.md, Amendment 2 -- report "
            "cost as a curve, not a price: the calibration slope with its "
            "interval at each column of the generation grid, which is "
            "threshold-free and shows directly what a generation buys. "
            "Amendment 1 of the same document would make 'the calibration slope "
            "is resolved away from zero' the licence for reporting a budget, in "
            "place of the pair-SNR gate"),
        "_gap_it_fills": (
            "generation_factorial.json already holds a calibration line at every "
            "column and for both variants -- the precondition the reviewer "
            "flagged -- but not one of those slopes carries an interval, so "
            "neither amendment was checkable"),
        "_not_a_new_threshold": (
            "stance inherited from scripts/run_gate_uncertainty.py: the "
            "purchases were sized and stopped against point estimates, as "
            "pre-registered on 2026-09-25, so re-deciding them against an "
            "interval nobody pre-registered would be choosing a decision rule "
            "after seeing the outcome. This file DISCLOSES PRECISION. The two "
            "reference points are structural rather than chosen -- zero is where "
            "the line stops inverting, and full recovery is the planted distance "
            "ADDITIVE_TRUTH - COLLAPSE_TRUTH, imported from run_planted_additive "
            "-- and the MDE multiplier is run_collapse_floor's"),
        "_preregistration": {
            "inherits": (
                "docs/PILOT.md item 17 via scripts/run_generation_factorial.py, "
                "whose per-column calibration block this puts intervals on, and "
                "the interval basis of scripts/run_calibration_uncertainty.py, "
                "whose stem-clustered refit of the same two-point line this "
                "reuses function for function"),
            "new_entry": None,
            "_note": (
                "no new threshold and no new decision rule, which is why this "
                "run does not need one: it re-decides nothing and adds nothing "
                "to and removes nothing from the reported set. docs/ is not this "
                "run's to write"),
        },
        "_arm": slug, "_arm_label": arm_label, "_arm_key": arm_key,
        "_grid_artefact": str(FACTORIAL),
        "_column_source": {
            "module": "scripts/build_paper_tables.py", "symbol": "GRID_COLUMNS",
            "how": how, "raw": [list(c) for c in raw_cols],
            "resolved": [list(c) for c in cols], "keys": keys,
            "generation_arm_symbol": table_arm,
            "_rp_none_resolution": (
                f"GRID_COLUMNS' None depth-2 slot is filled with this arm's "
                f"committed depth-2 count ({farm['_run_basis']['depth2']}) from "
                f"generation_factorial's _run_basis, by "
                f"run_gate_uncertainty.resolve_columns -- the same function and "
                f"the same rule build_paper_tables.generation_table applies, so "
                f"these are the columns the table prints and not a parallel set "
                f"that happens to coincide"),
        },
        "_run_basis": bases_for(GEN, [slug]),
        "_seed": seed,
        "_seed_derivation": (
            'shared stem draw: sha256(config_seed : "calibration_curve" : '
            '"shared_stem_draw"). The replay at each column uses '
            "run_generation_factorial._replay_rng, which is the config seed "
            "itself, because reproducing the committed per-column lines requires "
            "the stream that wrote them"),
        "_n_boot": args.n_boot,
        "_reps": args.reps,
        "_variants": list(VARIANTS),
        "_references": {
            "no_information_slope": NO_INFORMATION_SLOPE,
            "full_recovery_slope": FULL_RECOVERY_SLOPE,
            "collapse_truth": COLLAPSE_TRUTH,
            "additive_truth": ADDITIVE_TRUTH,
            "mde_multiplier": MDE_MULTIPLIER,
            "_why_these_two": (
                "the slope is the reliability ratio of the two-point line: zero "
                "means a planted difference of one whole budget unit comes back "
                "as nothing and nothing is estimable; full recovery is the "
                "planted distance itself, which is what 'the purchase recovering "
                "the plants' means. Both are properties of the plant, not "
                "thresholds chosen after seeing an answer"),
        },
        "_quantile_basis": (
            "plain 2.5/97.5 percentile of the stem-clustered bootstrap, the same "
            "basis as run_collapse_floor.stem_boot and every other interval in "
            "this paper. Nothing trimmed, nothing winsorised. The slope is a "
            "DIFFERENCE of two medians rather than a ratio, so it has no "
            "heavy-tail problem of its own -- unlike the de-attenuated budget "
            "that inverts it, whose tail behaviour "
            "calibration_uncertainty.json measures"),
        "_design": (
            f"ONE list of {args.n_boot:,} stem draws over the "
            f"{len(canonical)} canonical stems serves every column and both "
            f"variants. The replay retains the same stems everywhere (asserted, "
            f"not assumed), so the columns are paired: a column-to-column "
            f"difference is bootstrapped as a difference rather than inferred "
            f"from whether two intervals overlap, and a difference between "
            f"columns is the generation count and not the draw, which is "
            f"run_generation_factorial's own common-random-numbers stance"),
        "_clustering": (
            f"rule 4, on canonical question stems: {len(canonical)} clusters on "
            f"the cell set the budget is computed from. That is the resolution "
            f"of every interval here"),
        "_mde": (
            "rule 7: every reference comparison carries MDE = "
            f"{MDE_MULTIPLIER} * SE whether or not it resolved, because an "
            "unresolved comparison is a null and a null without the smallest "
            "effect it could have detected is not reportable"),
        "_reproduction": (
            "every point slope, intercept and anchor, the measured budget they "
            "are read against, and measured_within_calibrated_range are asserted "
            "EQUAL to generation_factorial.json's committed per-column figures, "
            "per column and per variant, and the script aborts otherwise. The "
            "only new numbers in this file are intervals"),
        "_n_columns": len(keys),
        "_canonical_stems": canonical,
        "columns": per_column,
        "paired_differences": deltas,
        "reading": reading,
        "committed_basis_cross_check": cross,
    }

    out_path.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
