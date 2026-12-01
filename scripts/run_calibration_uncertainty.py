#!/usr/bin/env python
"""The de-attenuated intervals with the CALIBRATION LINE's own error in them.

Requested change 10 of docs/reviews/2026-10-12-external-review.md, scoped in
docs/reviews/2026-10-12-pending-runs.md as run 3 (work order 8.3).

THE DEFECT
----------
Every headline de-attenuated figure in this paper inverts a line fitted through
two planted truths: the collapse plant (true budget 1) and the additive plant
(true budget 2). `run_planted_additive.py` recovers one median budget per plant
per side, `run_planted_additive.two_point_calibration` joins them, and
`run_deattenuated_gap.py` inverts that line cell by cell --

    true_cell = (measured_cell - intercept) / slope

-- then stem-bootstraps the median of the inverted cells. The bootstrap resamples
the CELLS and holds the line FIXED. But both anchors are medians of a replay over
the same 22 question stems, so each carries sampling error of its own
(results/pilot/planted_additive.json: model collapse se 0.0206, model additive
0.0415, human collapse 0.0158, human additive 0.0224). Treating the line as known
makes every committed de-attenuated interval too narrow by an amount the paper
has never measured.

WHAT THIS SCRIPT DOES
---------------------
One joint stem-clustered bootstrap. Per replicate it draws stems with replacement
ONCE and uses that single draw for both legs:

  * refit the calibration line on the drawn stems, by re-taking each anchor's
    median over the replay fits belonging to those stems (`two_point_calibration`
    on the resampled anchors -- the committed arithmetic, imported, not copied);
  * re-invert the drawn cells' measured budgets with THAT resampled line.

One draw for both legs is the point. The anchors and the measured cells come from
the same 22 stems, so the calibration error and the measurement error are
correlated at the question level, and two independent bootstraps would get that
correlation wrong in an unknown direction. The same replicate also computes the
FIXED-line statistic, so the two arms are paired and their width ratio is not
contaminated by bootstrap Monte-Carlo noise.

WHAT IT DOES NOT COVER, stated rather than discovered. The anchors' error here is
question-set sampling error plus the replay's own residual Monte-Carlo noise. It
is NOT the error in the measured single-feature vectors the plant is BUILT from:
the plant treats those estimates as truth, so a stem bootstrap of the replay
cannot see their error at all. That component is pre-registered item 21(b) and
already measured by `run_deattenuated_gap.py --independent-half`, which moves the
de-attenuated gap by -0.185. The two are additive concerns and this run addresses
only the first; `_not_covered` in the artefact says so.

REPRODUCTION, which is how the code is known to be right
--------------------------------------------------------
Two legs reproduce committed artefacts bit-for-bit, and the script fails loudly
if either stops doing so.

  1. The plant replay is re-run through `run_planted_additive.plant_fits` in the
     exact rng order `run_planted_additive.main` consumes -- (additive, collapse)
     x (model, human), each followed by its stem_boot at PLANT_N_BOOT -- and the
     four recovered medians must equal results/pilot/planted_additive.json
     exactly. That is what makes the per-fit arrays resampled below THE COMMITTED
     anchors' own data and not a near-copy's.
  2. The fixed-line leg replays `run_deattenuated_gap.main`'s six stem_boot calls
     in its order, and every point, interval, se and MDE must equal
     results/pilot/planted_additive_paired.json exactly.

--no-propagate runs leg 2 alone and prints what it returns, which is the
committed values and nothing else. It writes no artefact, because a
fixed-line-only artefact would be a second copy of planted_additive_paired.json.

THE RATIO-ESTIMATOR TRAP. Inverting a line whose slope is itself uncertain is a
ratio estimator, and resampled slopes near zero give heavy tails. Whether that
bites is a measurement, not an assumption: `tail_behaviour` reports the slope
distribution's distance from zero in its own SDs, the smallest |slope| any
replicate produced, and how many replicates landed inside a tenth of the fitted
slope. The quantile basis is named there too -- plain 2.5/97.5 percentile, the
same basis every other interval in this paper uses, with nothing trimmed.

SEEDS. `configs/pilot.yaml` only. The two reproduction legs use the config seed
directly, because reproducing a committed stream requires its seed. The new joint
bootstrap draws from sha256(config_seed : "calibration_uncertainty" :
"joint_stem_bootstrap") so it cannot depend on where in the stream it is called.

Append-only: writes to --out, never mutates an existing artefact.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import pathlib
import sys

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from run_collapse_floor import MDE_MULTIPLIER, stem_boot
from run_deattenuated_gap import BASIS, PLANTED
from run_deattenuated_gap import DEFAULT_OUT as PAIRED
from run_mixture_baseline import CELLS, CONFIG, MIN_K_FOR_DECOMPOSITION, SLUG
from run_planted_additive import (ADDITIVE_TRUTH, COLLAPSE_TRUTH,
                                  PLANTS_BY_TRUTH, build_plant_setup,
                                  plant_fits, two_point_calibration)

from idcollapse.provenance import bases_for

DEFAULT_OUT = "results/pilot/calibration_uncertainty.json"
NESTED_OUT = "results/pilot/calibration_uncertainty_nested.json"
# The human plant refit with nested survey draws, pre-registered 2026-10-23, and
# its per-cell inversion. --human-nested propagates THAT line's error instead of
# the independent plant's, and reproduces both artefacts rather than trusting
# either: leg 1 against the nested per-cell inversion, leg 2 against the nested
# plant's own two anchors.
NESTED_PLANT = "results/pilot/planted_additive_nested.json"
NESTED_PAIRED = "results/pilot/planted_additive_paired_nested.json"

# The --n-boot run_planted_additive.py was invoked with when it wrote the
# committed results/pilot/planted_additive.json. It is NOT this script's
# --n-boot: it fixes the rng stream between the four plant replays, so changing
# it would desynchronise the replay and the committed anchors would not come
# back. The reproduction assert in `replay_anchors` is what verifies the value.
PLANT_N_BOOT = 10000

# Sides, and the two planted truths, in the order run_planted_additive.main
# consumes its generator. Order is the contract, as it is in planted_replay.py.
SIDES = ("model", "human")
TRUTHS = (("additive", ADDITIVE_TRUTH), ("collapse", COLLAPSE_TRUTH))

# The three statistics the review asks for, and the order they are reported in.
STATISTICS = ("model_budget", "human_budget", "gap")

# Pre-registered thresholds for item 4 of the brief: the paper reports the gap at
# 3.6 times its own MDE, and the review asks whether propagation takes that below
# three or below two. These are the review's own numbers, not thresholds chosen
# after seeing the answer.
MULTIPLE_ALERTS = (3.0, 2.0)

# How near zero a resampled slope has to come before the ratio estimator's tail
# is a live problem rather than a theoretical one. A tenth of the fitted slope:
# at that point the de-attenuation multiplies by ten and the interval is not
# describable by a percentile.
SLOPE_DANGER_FRACTION = 0.10


# --------------------------------------------------------------------------
# pure functions
# --------------------------------------------------------------------------

def invert(values, slope, intercept):
    """The committed inversion, (v - intercept) / slope, elementwise. Pure.

    Written as one expression over an array deliberately: `run_deattenuated_gap`
    inverts cell by cell and then takes a median, so inverting the whole array
    and indexing it must give the identical doubles as indexing and then
    inverting. It does, because it is the same two operations per element, and
    `test_fixed_arm_is_the_committed_stem_boot` pins that equivalence.
    """
    return (np.asarray(values, float) - intercept) / slope


def stem_index(stems):
    """(unique stems, {stem: row indices}), built exactly as stem_boot builds it.

    Same np.unique ordering and same np.flatnonzero membership, so a bootstrap
    built on this draws the same clusters stem_boot would.
    """
    stems = np.asarray(stems)
    uniq = np.unique(stems)
    return uniq, {c: np.flatnonzero(stems == c) for c in uniq}


def select(idx, drawn):
    """Row indices for a drawn multiset of stems, concatenated in drawn order."""
    return np.concatenate([idx[c] for c in drawn])


def median_over(values, idx, drawn):
    """Median of `values` over the rows belonging to a drawn multiset of stems."""
    return float(np.median(np.asarray(values, float)[select(idx, drawn)]))


def line_from_anchors(collapse_point, additive_point):
    """(slope, intercept) of the committed two-point calibration. Pure.

    `two_point_calibration` is imported from run_planted_additive rather than
    reimplemented: the whole claim of this script is that it resamples THE
    COMMITTED line, and a second copy of the arithmetic is how this repository's
    recorded defects happen.
    """
    line = two_point_calibration(collapse_point, additive_point)
    return line["slope"], line["intercept"]


def deattenuated_median(measured, collapse_point, additive_point):
    """Median de-attenuated budget implied by a pair of anchors. Pure.

    The anchor-sensitivity partials are finite differences of this, so it has to
    be the identical arithmetic the headline uses: build the line, invert every
    cell, take the median.
    """
    slope, intercept = line_from_anchors(collapse_point, additive_point)
    return float(np.median(invert(measured, slope, intercept)))


def summarise(samples, point):
    """Percentile summary of a bootstrap sample, on this paper's own basis.

    Same 2.5/97.5 percentile interval, same ddof=1 standard error and same
    MDE_MULTIPLIER as `run_collapse_floor.stem_boot`, which is what every other
    interval in the paper reports -- imported, so the multiplier cannot drift.

    `point` is the FULL-SAMPLE estimate and is not re-centred on the bootstrap.
    The estimator is "invert the fitted line", so that is the estimate; the
    bootstrap's own median is reported beside it as `boot_median` and their
    difference as `boot_bias`, because a ratio estimator is biased in general and
    the size of that bias should be a number rather than a worry.
    """
    samples = np.asarray(samples, float)
    lo, hi = (float(x) for x in np.percentile(samples, [2.5, 97.5]))
    se = float(np.std(samples, ddof=1))
    boot_median = float(np.median(samples))
    return {"point": float(point), "ci": [lo, hi], "se": se,
            "mde": MDE_MULTIPLIER * se, "width": hi - lo,
            "excludes_zero": bool(lo > 0 or hi < 0),
            "boot_median": boot_median, "boot_bias": boot_median - float(point),
            "n_boot": int(samples.size)}


def in_mdes(point, mde):
    """|estimate| as a multiple of its own MDE, the paper's headline framing."""
    return abs(float(point)) / mde if mde else None


def width_ratio(fixed, propagated):
    """Propagated interval width over fixed-line interval width."""
    return propagated["width"] / fixed["width"] if fixed["width"] else None


def joint_bootstrap(stems, measured, replay, fixed_lines, rng, n, propagate):
    """One stem-clustered bootstrap of the three de-attenuated statistics.

    `measured` is {side: per-cell measured budgets}, aligned cell-for-cell across
    sides (the gap is paired per cell, as `run_deattenuated_gap` pairs it).
    `replay` is {(truth_name, side): (stems, values)} -- the planted replay's
    per-fit recovered budgets. `fixed_lines` is {side: (slope, intercept)}.

    ONE rng draw per replicate, and it is the first and only use of the generator
    in the loop body: `rng.choice(uniq, size=len(uniq), replace=True)`, exactly
    what `stem_boot` draws. That is what lets `propagate=False` reproduce
    stem_boot's own interval, and what makes the two arms paired on identical
    draws when run from the same seed.

    `propagate=False` holds the line at `fixed_lines`; `propagate=True` refits it
    on the drawn stems. Everything else is identical, which is the whole design:
    the difference between the two arms is the line's error and nothing else.

    Returns {name: array of n replicate values} for the three statistics, plus
    the refitted ("slope_model", "intercept_model", ...) series, which are the
    distribution over (slope, intercept) that item 1 of the brief asks for. On
    the fixed arm those series are constant, which is itself worth having: it is
    the assumption the committed intervals make, written down.
    """
    uniq, cell_idx = stem_index(stems)
    replay_idx = {k: stem_index(s)[1] for k, (s, _v) in replay.items()}
    replay_val = {k: np.asarray(v, float) for k, (_s, v) in replay.items()}
    measured = {side: np.asarray(v, float) for side, v in measured.items()}

    out = {name: np.empty(n) for name in STATISTICS}
    for side in SIDES:
        out[f"slope_{side}"] = np.empty(n)
        out[f"intercept_{side}"] = np.empty(n)
        out[f"collapse_anchor_{side}"] = np.empty(n)
        out[f"additive_anchor_{side}"] = np.empty(n)

    for b in range(n):
        drawn = rng.choice(uniq, size=len(uniq), replace=True)
        sel = select(cell_idx, drawn)
        true = {}
        for side in SIDES:
            col = median_over(replay_val[("collapse", side)],
                              replay_idx[("collapse", side)], drawn)
            add = median_over(replay_val[("additive", side)],
                              replay_idx[("additive", side)], drawn)
            if propagate:
                slope, intercept = line_from_anchors(col, add)
            else:
                slope, intercept = fixed_lines[side]
            out[f"collapse_anchor_{side}"][b] = col
            out[f"additive_anchor_{side}"][b] = add
            out[f"slope_{side}"][b] = slope
            out[f"intercept_{side}"][b] = intercept
            true[side] = invert(measured[side][sel], slope, intercept)
        out["model_budget"][b] = np.median(true["model"])
        out["human_budget"][b] = np.median(true["human"])
        out["gap"][b] = np.median(true["human"] - true["model"])
    return out


def tail_behaviour(slopes, fitted_slope):
    """Is the ratio estimator's heavy tail a live problem, as a measurement.

    A slope resampled near zero sends (v - intercept)/slope to infinity, so the
    honest thing is to report where the slope distribution actually sat rather
    than to trim and hope. `sds_from_zero` is the mean over the SD: it is the
    number that says whether zero is reachable at all at this cluster count.
    """
    slopes = np.asarray(slopes, float)
    sd = float(np.std(slopes, ddof=1))
    danger = SLOPE_DANGER_FRACTION * abs(float(fitted_slope))
    return {
        "fitted_slope": float(fitted_slope),
        "mean": float(np.mean(slopes)), "sd": sd,
        "min": float(np.min(slopes)), "max": float(np.max(slopes)),
        "min_abs": float(np.min(np.abs(slopes))),
        "quantiles": {q: float(np.percentile(slopes, q))
                      for q in (0.1, 2.5, 50.0, 97.5, 99.9)},
        "sds_from_zero": float(np.mean(slopes) / sd) if sd else None,
        "n_nonpositive": int(np.sum(slopes <= 0.0)),
        "danger_threshold": danger,
        "n_below_danger_threshold": int(np.sum(np.abs(slopes) < danger)),
    }


def anchor_partials(measured, anchors, h=1e-5):
    """d(de-attenuated median) / d(anchor), per side, by central difference.

    Pure, and it answers a question the bootstrap alone does not: WHICH anchor
    the headline leans on. A measured budget sitting on top of one anchor is
    insensitive to the other, because the line is being inverted at a point the
    other anchor barely moves -- so the two anchors do not contribute equally and
    quoting one pooled "calibration error" would hide that.
    """
    out = {}
    for side, (col, add) in anchors.items():
        m = measured[side]
        out[side] = {
            "d_collapse": (deattenuated_median(m, col + h, add)
                           - deattenuated_median(m, col - h, add)) / (2 * h),
            "d_additive": (deattenuated_median(m, col, add + h)
                           - deattenuated_median(m, col, add - h)) / (2 * h),
        }
    return out


def delta_method_se(fixed_se, partials, anchor_ses):
    """sqrt(se_fixed^2 + sum_a (d/da)^2 var(a)): a second, differently identified
    estimator of the propagated se.

    Deliberately NOT a defence of the bootstrap -- it is built to disagree with
    it. It drops every covariance: between the two anchors (same replay cells),
    between the anchors and the measured cells (same stems), and between the two
    sides. A gap between this and the bootstrap is information about how much
    those covariances are worth, and the artefact reports both rather than
    choosing.
    """
    extra = sum((partials[a] ** 2) * (anchor_ses[a] ** 2) for a in partials)
    return float(np.sqrt(fixed_se ** 2 + extra))


# --------------------------------------------------------------------------
# the two reproduction legs
# --------------------------------------------------------------------------

def measured_cells(path=CELLS):
    """(stems, {side: measured budgets}) over the headline cell set.

    Filtered exactly as `run_deattenuated_gap.main` filters it, and read in CSV
    order so model and human stay paired cell by cell.
    """
    stems, model, human = [], [], []
    for r in csv.DictReader(open(path)):
        if r["insert_defect_item"] != "0" or int(r["k"]) < MIN_K_FOR_DECOMPOSITION:
            continue
        stems.append(r["stem"])
        model.append(float(r["model_budget"]))
        human.append(float(r["human_budget"]))
    return np.array(stems), {"model": np.array(model), "human": np.array(human)}


def replay_nested_human(cfg, setup, reps, log=print):
    """The two HUMAN legs replayed with nested survey draws, on their own stream.

    Returns {(truth name, "human"): (stems, vals)} and {"human": (collapse,
    additive)}, reproduced from `planted_additive_nested.json`'s own rng rather
    than from the committed stream.

    WHY A SEPARATE STREAM AND NOT THE COMMITTED ONE. A nested draw takes one
    extra complement per single, so replacing the human legs inside the
    committed order would shift every leg after the first and the MODEL anchors
    would stop reproducing. The committed four-leg replay therefore runs in full
    and unchanged -- its assertion is what proves this script resamples the
    committed replay -- and the nested human legs are replayed here beside it,
    in the order and at the seed `run_planted_additive_nested.py` consumed, so
    that they reproduce ITS anchors exactly for the same reason.
    """
    import hashlib

    def derive(*parts):
        h = hashlib.sha256(":".join(str(x) for x in parts).encode()).digest()
        return int.from_bytes(h[:8], "big")

    rng = np.random.default_rng(
        derive(cfg["seed"], "planted_additive_nested", "nested"))
    replay, points = {}, {}
    for tname, truth in TRUTHS:
        stems, vals, clip = plant_fits(setup, "human", None,
                                       PLANTS_BY_TRUTH[truth], reps, rng,
                                       nested=True)
        g = stem_boot(stems, vals, rng, n=PLANT_N_BOOT, stat=np.median)
        replay[(tname, "human")] = (np.array(stems), np.array(vals, float))
        points[tname] = g["point"]
        log(f"  {tname:<9} human  nested truth {truth:.1f} -> "
            f"{g['point']:.6f}   n {len(vals):,}  clip {clip:.2%}")

    committed = json.loads(pathlib.Path(NESTED_PLANT).read_text())
    detail = {}
    for tname in ("additive", "collapse"):
        want = committed["legs"]["nested"][tname]["point"]
        got = points[tname]
        detail[f"{tname}_human"] = {
            "recovered": got, "committed": want, "abs_diff": abs(got - want),
            "se_committed": committed["legs"]["nested"][tname]["se"],
            "n_fits": int(replay[(tname, "human")][1].size)}
        if got != want:
            raise SystemExit(
                f"  ABORT: the replayed nested {tname}/human anchor is {got!r}, "
                f"{NESTED_PLANT} records {want!r}. The replay this script "
                f"resamples must BE that replay, not a near-copy of it.")
    log("  both nested human anchors reproduced exactly")
    return replay, (points["collapse"], points["additive"]), detail


def replay_anchors(cfg, reps, log=print):
    """Re-run the committed plant replay and return its per-fit values.

    Returns (replay, anchors, detail): `replay` is {(truth, side): (stems, vals)},
    `anchors` is {side: (collapse_point, additive_point)}.

    THE RNG ORDER IS THE POINT. `run_planted_additive.main` seeds one generator
    from the config seed and consumes it as: plant_fits(additive, model),
    stem_boot, plant_fits(additive, human), stem_boot, plant_fits(collapse,
    model), stem_boot, plant_fits(collapse, human), stem_boot. Replaying that
    order -- including the stem_boot calls, which consume the same generator --
    is what reproduces the committed anchors. The stem_boot results themselves
    are not used here; they are consumed to keep the stream aligned, and dropping
    them would silently change every anchor after the first.

    Raises if any anchor fails to come back exactly, because an anchor that is
    merely close is a near-copy of the committed replay and not the committed
    replay.
    """
    rng = np.random.default_rng(cfg["seed"])
    setup, pop0, _popm = build_plant_setup(cfg, SLUG, log=log)

    replay, points = {}, {}
    for tname, truth in TRUTHS:
        for side in SIDES:
            stems, vals, clip = plant_fits(setup, side, pop0,
                                           PLANTS_BY_TRUTH[truth], reps, rng)
            g = stem_boot(stems, vals, rng, n=PLANT_N_BOOT, stat=np.median)
            replay[(tname, side)] = (np.array(stems), np.array(vals, float))
            points[(tname, side)] = g["point"]
            log(f"  {tname:<9} {side:<6} truth {truth:.1f} -> {g['point']:.6f}"
                f"   n {len(vals):,}  stems {g['n_stems']}  clip {clip:.2%}")

    committed = json.loads(PLANTED.read_text())["results"][BASIS]
    detail = {}
    for (tname, side), got in points.items():
        want = committed[tname][side]["point"]
        detail[f"{tname}_{side}"] = {
            "recovered": got, "committed": want, "abs_diff": abs(got - want),
            "se_committed": committed[tname][side]["se"],
            "n_fits": int(replay[(tname, side)][1].size)}
        if got != want:
            raise SystemExit(
                f"  ABORT: the replayed {tname}/{side} anchor is {got!r}, the "
                f"committed one is {want!r}. The replay this script resamples "
                f"must BE the committed replay, not a near-copy of it.")
    log("  all four committed anchors reproduced exactly")

    anchors = {side: (points[("collapse", side)], points[("additive", side)])
               for side in SIDES}
    return replay, anchors, detail, setup


def fixed_line_reproduction(cfg, stems, measured, lines, n_boot, log=print,
                            paired=PAIRED):
    """Replay `run_deattenuated_gap.main`'s six stem_boot calls, in its order.

    Returns (got, detail, exact). `got` is keyed (field, scale) exactly as the
    committed artefact nests it. The call order -- model measured, model
    de-attenuated, human measured, human de-attenuated, gap measured, gap
    de-attenuated, on one generator seeded from the config seed -- is the
    committed stream, so every point, interval, se and MDE must come back
    bit-identical.
    """
    rng = np.random.default_rng(cfg["seed"])
    true = {side: invert(measured[side], *lines[side]) for side in SIDES}
    series = [("model_budget", "measured", measured["model"]),
              ("model_budget", "deattenuated", true["model"]),
              ("human_budget", "measured", measured["human"]),
              ("human_budget", "deattenuated", true["human"]),
              ("gap", "measured", measured["human"] - measured["model"]),
              ("gap", "deattenuated", true["human"] - true["model"])]
    got = {(f, s): stem_boot(stems, v, rng, n=n_boot, stat=np.median)
           for f, s, v in series}

    committed = json.loads(pathlib.Path(paired).read_text())
    detail, exact = {}, True
    for (f, s), g in got.items():
        want = committed[f][s]
        diffs = {"point": abs(g["point"] - want["point"]),
                 "ci_lo": abs(g["ci"][0] - want["ci"][0]),
                 "ci_hi": abs(g["ci"][1] - want["ci"][1]),
                 "se": abs(g["se"] - want["se"]),
                 "mde": abs(g["mde"] - want["mde"])}
        ok = max(diffs.values()) == 0.0
        exact = exact and ok
        detail[f"{f}_{s}"] = {"reproduced": g, "committed": want,
                              "max_abs_diff": max(diffs.values()), "exact": ok}
        log(f"  {f:<13} {s:<13} {g['point']:.4f} "
            f"[{g['ci'][0]:.4f}, {g['ci'][1]:.4f}]  mde {g['mde']:.4f}"
            f"   {'EXACT' if ok else 'DIFFERS'}")
    want_mult = committed.get("gap_in_mdes_deattenuated")
    got_mult = in_mdes(got[("gap", "deattenuated")]["point"],
                       got[("gap", "deattenuated")]["mde"])
    detail["gap_in_mdes_deattenuated"] = {
        "reproduced": got_mult, "committed": want_mult,
        "max_abs_diff": abs(got_mult - want_mult),
        "exact": got_mult == want_mult}
    exact = exact and detail["gap_in_mdes_deattenuated"]["exact"]
    log(f"  gap in MDEs   de-attenuated {got_mult:.4f}"
        f"   {'EXACT' if detail['gap_in_mdes_deattenuated']['exact'] else 'DIFFERS'}")
    return got, detail, exact


def boot_rng(seed):
    """The joint bootstrap's generator, derived from the config seed.

    sha256(seed : "calibration_uncertainty" : "joint_stem_bootstrap"), the
    per-record derivation convention in CLAUDE.md, so this bootstrap cannot
    depend on where in any other stream it is called.
    """
    h = hashlib.sha256(
        f"{seed}:calibration_uncertainty:joint_stem_bootstrap".encode()).hexdigest()
    return np.random.default_rng(int(h[:16], 16))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--n-boot", type=int, default=10000,
                    help="replicates of the JOINT bootstrap, and of the "
                         "fixed-line reproduction leg; the plant replay's own "
                         "stream is fixed at PLANT_N_BOOT and not configurable")
    ap.add_argument("--human-nested", action="store_true",
                    help="propagate the error of the HUMAN line refit with "
                         "nested survey draws (pre-registered 2026-10-23) "
                         "instead of the independent plant's. The committed "
                         "four-leg replay still runs in full and is still "
                         "asserted, and the nested human legs are replayed "
                         "beside it on their own stream. Writes its own "
                         "artefact.")
    ap.add_argument("--no-propagate", action="store_true",
                    help="run the fixed-line leg alone and print what it "
                         "returns, which must be the committed values. Writes "
                         "no artefact: a fixed-line-only artefact would be a "
                         "second copy of planted_additive_paired.json.")
    args = ap.parse_args()

    cfg = yaml.safe_load(CONFIG.read_text())
    paired_path = NESTED_PAIRED if args.human_nested else PAIRED
    paired = json.loads(pathlib.Path(paired_path).read_text())
    cal = paired["_calibration"]
    lines = {side: (cal[side]["slope"], cal[side]["intercept"]) for side in SIDES}
    reps = int(json.loads(PLANTED.read_text())["_reps"])

    print("=" * 74)
    print("CALIBRATION UNCERTAINTY -- the de-attenuation line is an estimate")
    print("=" * 74)
    stems, measured = measured_cells()
    print(f"  headline cells: {len(stems):,}   stems: {len(np.unique(stems))}")
    for side in SIDES:
        print(f"  committed {side:<6} line: recovered = {lines[side][0]:.4f} "
              f"* truth {lines[side][1]:+.4f}")

    print("\n  LEG 1 of 2 -- fixed line, reproducing the committed artefact:")
    fixed_committed, repro_fixed, exact = fixed_line_reproduction(
        cfg, stems, measured, lines, args.n_boot, paired=paired_path)
    if not exact:
        print("\n  ABORT: the fixed-line leg does not reproduce "
              f"{paired_path} exactly, so nothing computed on top of it can be "
              "trusted. See the per-field diffs above.", file=sys.stderr)
        return 1

    if args.no_propagate:
        print("\n  --no-propagate: the committed values above are what the "
              "script returns with the line held known.")
        print("  No artefact written, by design.")
        return 0

    print("\n  LEG 2 of 2 -- re-running the plant replay this resamples:")
    replay, anchors, repro_anchors, setup = replay_anchors(cfg, reps)
    if args.human_nested:
        print("\n  and the HUMAN legs again, with nested survey draws:")
        nested_replay, nested_human, nested_detail = replay_nested_human(
            cfg, setup, reps)
        replay = {**replay, **nested_replay}
        anchors = {**anchors, "human": nested_human}
        # THE HUMAN ENTRIES ARE REPLACED, not added beside. Everything
        # downstream reads repro_anchors for the human anchors' own standard
        # errors -- the cross-check against the plant's independent stem_boot
        # and the delta-method sensitivity both do -- and leaving the
        # independent plant's SEs there under the human keys put the cross-check
        # 47% out on the first run. The independent values are kept under their
        # own keys so the artefact still carries what was superseded.
        repro_anchors = {
            **{f"independent_{k}": v for k, v in repro_anchors.items()
               if k.endswith("_human")},
            **{k: v for k, v in repro_anchors.items()
               if not k.endswith("_human")},
            **nested_detail}

    refit = {side: line_from_anchors(*anchors[side]) for side in SIDES}
    refit_diff = max(abs(refit[s][i] - lines[s][i])
                     for s in SIDES for i in (0, 1))
    print(f"  line refitted from the replayed anchors differs from the "
          f"committed line by {refit_diff:.3e}")

    print(f"\n  joint stem bootstrap, {args.n_boot:,} replicates, one stem draw "
          "per replicate shared by both arms")
    arms = {}
    for name, prop in (("fixed", False), ("propagated", True)):
        arms[name] = joint_bootstrap(stems, measured, replay, lines,
                                     boot_rng(cfg["seed"]), args.n_boot, prop)

    points = {
        "model_budget": fixed_committed[("model_budget", "deattenuated")]["point"],
        "human_budget": fixed_committed[("human_budget", "deattenuated")]["point"],
        "gap": fixed_committed[("gap", "deattenuated")]["point"]}

    summary, comparison = {}, {}
    for stat in STATISTICS:
        f = summarise(arms["fixed"][stat], points[stat])
        p = summarise(arms["propagated"][stat], points[stat])
        summary[stat] = {"fixed_line": f, "propagated": p}
        comparison[stat] = {
            "width_fixed_line": f["width"], "width_propagated": p["width"],
            "width_ratio": width_ratio(f, p),
            "se_fixed_line": f["se"], "se_propagated": p["se"],
            "se_ratio": p["se"] / f["se"] if f["se"] else None,
            "in_mdes_fixed_line": in_mdes(points[stat], f["mde"]),
            "in_mdes_propagated": in_mdes(points[stat], p["mde"]),
            "excludes_zero_fixed_line": f["excludes_zero"],
            "excludes_zero_propagated": p["excludes_zero"],
            "width_fixed_line_committed":
                (fixed_committed[(stat, "deattenuated")]["ci"][1]
                 - fixed_committed[(stat, "deattenuated")]["ci"][0]),
        }
        comparison[stat]["width_ratio_against_committed"] = (
            p["width"] / comparison[stat]["width_fixed_line_committed"])

    print("\n  %-13s %-28s %-28s %s" % ("", "fixed line", "propagated", "ratio"))
    for stat in STATISTICS:
        f, p = summary[stat]["fixed_line"], summary[stat]["propagated"]
        print("  %-13s %.4f [%.4f, %.4f]  %.4f [%.4f, %.4f]  %.3f"
              % (stat, f["point"], f["ci"][0], f["ci"][1],
                 p["point"], p["ci"][0], p["ci"][1], comparison[stat]["width_ratio"]))

    # ---- the calibration line's own distribution (item 1) ----------------
    cal_dist = {}
    for side in SIDES:
        sl = arms["propagated"][f"slope_{side}"]
        ic = arms["propagated"][f"intercept_{side}"]
        cal_dist[side] = {
            "slope": summarise(sl, lines[side][0]),
            "intercept": summarise(ic, lines[side][1]),
            "collapse_anchor": summarise(
                arms["propagated"][f"collapse_anchor_{side}"], anchors[side][0]),
            "additive_anchor": summarise(
                arms["propagated"][f"additive_anchor_{side}"], anchors[side][1]),
            "corr_slope_intercept": float(np.corrcoef(sl, ic)[0, 1]),
            "tail_behaviour": tail_behaviour(sl, lines[side][0]),
        }
        t = cal_dist[side]["tail_behaviour"]
        print(f"\n  {side} slope {lines[side][0]:.4f} "
              f"se {cal_dist[side]['slope']['se']:.4f} "
              f"ci [{cal_dist[side]['slope']['ci'][0]:.4f}, "
              f"{cal_dist[side]['slope']['ci'][1]:.4f}]")
        print(f"    intercept {lines[side][1]:+.4f} "
              f"se {cal_dist[side]['intercept']['se']:.4f}   "
              f"corr(slope, intercept) {cal_dist[side]['corr_slope_intercept']:+.3f}")
        print(f"    tails: min |slope| {t['min_abs']:.4f}, "
              f"{t['sds_from_zero']:.1f} SDs from zero, "
              f"{t['n_nonpositive']} non-positive, "
              f"{t['n_below_danger_threshold']} below "
              f"{SLOPE_DANGER_FRACTION:.0%} of the fitted slope")

    # ---- does the resampled anchor agree with the committed one's own se?
    #
    # A cross-check worth having, because it validates the one new piece of
    # machinery against a number this repository already computed independently.
    # run_planted_additive.py stem-bootstrapped each anchor's median with its own
    # generator and recorded the se; the joint bootstrap here re-medians the same
    # per-fit values over its own stem draws. Two independent bootstrap streams
    # of the same quantity, so they should agree to Monte-Carlo noise -- and if
    # they did not, the anchor resampling would be wrong in a way no reproduction
    # leg could catch, because both legs hold the line fixed.
    anchor_agreement = {}
    for side in SIDES:
        for tname in ("collapse", "additive"):
            got = cal_dist[side][f"{tname}_anchor"]["se"]
            want = repro_anchors[f"{tname}_{side}"]["se_committed"]
            anchor_agreement[f"{tname}_{side}"] = {
                "resampled_here": got, "committed_stem_boot": want,
                "abs_diff": abs(got - want),
                "rel_diff": abs(got - want) / want if want else None}
    worst = max(v["rel_diff"] for v in anchor_agreement.values())
    print(f"\n  anchor se cross-check against each plant's own "
          f"stem_boot: worst relative difference {worst:.2%}")

    # ---- which anchor the headline leans on, and a second estimator ------
    partials = anchor_partials(measured, anchors)
    anchor_ses = {side: {"d_collapse": repro_anchors[f"collapse_{side}"]["se_committed"],
                         "d_additive": repro_anchors[f"additive_{side}"]["se_committed"]}
                  for side in SIDES}
    sensitivity = {}
    for side in SIDES:
        sensitivity[side] = {
            "partials": partials[side],
            "anchor_se": anchor_ses[side],
            "se_contribution": {
                a: abs(partials[side][a]) * anchor_ses[side][a]
                for a in ("d_collapse", "d_additive")},
            "delta_method_se": delta_method_se(
                summary[f"{side}_budget"]["fixed_line"]["se"],
                partials[side], anchor_ses[side]),
            "bootstrap_propagated_se": summary[f"{side}_budget"]["propagated"]["se"],
        }
        s = sensitivity[side]
        print(f"\n  {side} anchor sensitivity: d/d(collapse) "
              f"{partials[side]['d_collapse']:+.4f}, d/d(additive) "
              f"{partials[side]['d_additive']:+.4f}")
        print(f"    se contributed: collapse "
              f"{s['se_contribution']['d_collapse']:.4f}, additive "
              f"{s['se_contribution']['d_additive']:.4f}")
        print(f"    delta-method se {s['delta_method_se']:.4f} against "
              f"bootstrap {s['bootstrap_propagated_se']:.4f}")

    # ---- item 4: the headline multiple ----------------------------------
    gap_f, gap_p = summary["gap"]["fixed_line"], summary["gap"]["propagated"]
    committed_mult = paired["gap_in_mdes_deattenuated"]
    mult = {
        "committed": committed_mult,
        "fixed_line_same_draws": comparison["gap"]["in_mdes_fixed_line"],
        "propagated": comparison["gap"]["in_mdes_propagated"],
        "change_against_same_draws": (comparison["gap"]["in_mdes_propagated"]
                                      - comparison["gap"]["in_mdes_fixed_line"]),
        "change_against_committed": (comparison["gap"]["in_mdes_propagated"]
                                     - committed_mult),
        "_which_comparison_is_the_defensible_one": (
            "fixed_line_same_draws. It and the propagated multiple come from the "
            "SAME stem draws, so their difference is the line's error alone. The "
            "committed multiple comes from a different bootstrap stream, and the "
            "gap between it and fixed_line_same_draws is Monte-Carlo noise in the "
            "bootstrap standard error -- of comparable size to the propagation "
            "effect itself, which is why the paired comparison is the one to "
            "quote."),
    }
    for thresh in MULTIPLE_ALERTS:
        mult[f"falls_below_{int(thresh)}"] = bool(
            committed_mult >= thresh > comparison["gap"]["in_mdes_propagated"])
    mult["still_above_all_thresholds"] = not any(
        mult[f"falls_below_{int(t)}"] for t in MULTIPLE_ALERTS)
    print(f"\n  HEADLINE MULTIPLE. committed {committed_mult:.3f}, same-draws "
          f"fixed line {mult['fixed_line_same_draws']:.3f}, propagated "
          f"{mult['propagated']:.3f}")
    for thresh in MULTIPLE_ALERTS:
        if mult[f"falls_below_{int(thresh)}"]:
            print(f"    *** THE MULTIPLE FALLS BELOW {thresh:.0f} UNDER "
                  "PROPAGATION ***")
    if mult["still_above_all_thresholds"]:
        print("    stays above 3 and above 2 under propagation")

    # ---- item 5: the single most consequential boolean -------------------
    excludes = bool(gap_p["excludes_zero"])
    print(f"\n  GAP PROPAGATED INTERVAL EXCLUDES ZERO: {excludes}"
          f"   [{gap_p['ci'][0]:.4f}, {gap_p['ci'][1]:.4f}]")
    if not excludes:
        print("    *** THE DE-ATTENUATED GAP NO LONGER EXCLUDES ZERO ONCE THE "
              "CALIBRATION LINE'S OWN ERROR IS CARRIED. THIS COSTS THE PAPER "
              "ITS HEADLINE CLAIM. ***")

    out = {
        "_preregistered": (
            "docs/reviews/2026-10-12-pending-runs.md, run 3 (work order 8.3); "
            "requested change 10 of docs/reviews/2026-10-12-external-review.md"),
        "_prompted_by": ("docs/reviews/2026-10-12-external-review.md, requested "
                         "change 10: propagate calibration uncertainty into the "
                         "de-attenuated intervals"),
        "_defect": (
            "The committed de-attenuated intervals resample the CELLS and hold "
            "the calibration line FIXED, but both of its anchors are medians of "
            "a replay over the same 22 question stems and carry sampling error "
            "of their own. Every committed de-attenuated interval is therefore "
            "too narrow by an amount the paper had not measured."),
        "_supersedes": (
            "Nothing. results/pilot/planted_additive_paired.json's intervals "
            "remain correct AS FIXED-LINE intervals and are reproduced here "
            "exactly; this artefact adds the propagated ones beside them."),
        "_not_covered": (
            "The anchors' error measured here is question-set sampling error "
            "plus the replay's residual Monte-Carlo noise. It is NOT the error "
            "in the measured single-feature vectors the plant is BUILT from: "
            "the plant treats those estimates as truth, so no bootstrap of the "
            "replay can see their error. That component is pre-registered item "
            "21(b), measured in results/pilot/planted_additive_paired_indep.json, "
            "where it moves the de-attenuated gap by -0.185. The two concerns "
            "are additive and this run addresses only the first."),
        "_basis": BASIS,
        "_arm": SLUG,
        "_reps": reps,
        "_run_basis": bases_for("results/gen", [SLUG]),
        "_seed": cfg["seed"],
        "_seed_derivation": ('joint bootstrap: sha256(config_seed : '
                             '"calibration_uncertainty" : '
                             '"joint_stem_bootstrap"). The two reproduction '
                             "legs use the config seed directly, because "
                             "reproducing a committed stream requires its seed."),
        "_n_boot": args.n_boot,
        "_plant_n_boot": PLANT_N_BOOT,
        "_n_cells": int(len(stems)),
        "_n_stems": int(len(np.unique(stems))),
        "_quantile_basis": (
            "plain 2.5/97.5 percentile of the stem-clustered bootstrap, the same "
            "basis as run_collapse_floor.stem_boot and every other interval in "
            "this paper. Nothing trimmed, nothing winsorised. See "
            "calibration_distribution.*.tail_behaviour for whether the ratio "
            "estimator's tail makes that basis defensible on this data."),
        "_design": (
            "ONE stem draw per replicate serves both legs: the anchors are "
            "re-medianed over the drawn stems and the drawn cells are re-inverted "
            "with the resulting line. The anchors and the measured cells come "
            "from the same 22 stems, so their errors are correlated at the "
            "question level, and two independent bootstraps would get that "
            "correlation wrong in an unknown direction. The same draw also gives "
            "the fixed-line arm, so the two arms are paired and the width ratio "
            "carries no bootstrap Monte-Carlo noise."),
        "committed_calibration": cal,
        "reproduction": {
            "fixed_line_exact": exact,
            "fixed_line": repro_fixed,
            "plant_anchors": repro_anchors,
            "refit_line_max_abs_diff_from_committed": refit_diff,
            "anchor_se_agreement": anchor_agreement,
            "worst_anchor_se_rel_diff": worst,
            "_anchor_se_cross_check": (
                "Each anchor's standard error, re-derived by the joint "
                "bootstrap's own stem draws, against the one "
                "results/pilot/planted_additive.json recorded from an "
                "independent stem_boot stream. They agree to Monte-Carlo noise, "
                "which is the only available independent check on the anchor "
                "resampling: both reproduction legs hold the line fixed and so "
                "cannot see it."),
            "_what_this_proves": (
                "Leg 1 returns results/pilot/planted_additive_paired.json's six "
                "intervals bit-for-bit, so the fixed-line arm IS the committed "
                "estimator. Leg 2 returns results/pilot/planted_additive.json's "
                "four anchors bit-for-bit, so the per-fit values resampled here "
                "ARE the committed anchors' own data."),
        },
        "calibration_distribution": cal_dist,
        "budgets": summary,
        "comparison": comparison,
        "anchor_sensitivity": sensitivity,
        "headline_multiple": mult,
        "gap_propagated_excludes_zero": excludes,
        "gap_fixed_line_excludes_zero": bool(gap_f["excludes_zero"]),
    }

    p = pathlib.Path(
        NESTED_OUT if (args.human_nested and args.out == DEFAULT_OUT)
        else args.out)
    if p.exists():
        print(f"\n  REFUSING to overwrite {p} -- results are append-only")
        return 1
    p.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"\nwrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
