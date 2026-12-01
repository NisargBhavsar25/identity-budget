#!/usr/bin/env python
"""Section D: does averaging R runs converge on ANYTHING?

Run:  python scripts/run_convergence_target.py --arm gemma_c   (no tokens, CPU)

Pre-registered in PILOT.md, "PRE-REGISTERED: the response to the outside
review" (2026-09-25), section D, committed at 0a689a3 before this file existed.
The readings below are quoted from it so the verdict cannot drift.

THE QUESTION, and why it is the dangerous one

run_convergence.py established that averaging R runs shrinks the spread BETWEEN
two groups of runs at very nearly the rate item 9 assumes. That is a statement
about PRECISION and nothing else: it says two groups of R runs agree with each
other more closely as R grows. The outside review's sharpest line is that this
says nothing about whether they agree with anything real --

    averaging shrinks variance but does nothing about bias, so "average 16
    runs" may be a recipe for a precise estimate of an unknown quantity.

Item 9's prescription implicitly assumes the run-mean is the object of
interest. That has never been tested. It is testable for free: 24 depth-1 runs
exist on Gemma C and Gemma B, and the human cells they are meant to stand in
for are already built.

THE DESIGN

The 24 runs are partitioned into disjoint blocks of R (shared with
run_convergence.disjoint_blocks, so the two scripts cannot drift in what
"a group of R runs" means). Each block's per-cell mean is compared to the
HUMAN distribution for the same cell, and the per-block TVs are averaged.
Every R therefore uses all 24 runs, and no two blocks share a run.

Note what changes and what does not as R grows: the model side gets quieter,
the human target does not move. So the R-dependence isolates model run noise,
and everything that does not depend on R -- real disagreement, plus the human
cell's own sampling error -- lands in the intercept.

THE READINGS, fixed before the run

  CONVERGES   TV-to-human falls with R and the R=12 value is below the R=1
              value by more than the MDE. The prescription stands as accuracy.

  PRECISION WITHOUT ACCURACY
              TV-to-human is flat in R. Averaging then buys REPRODUCIBILITY,
              NOT ACCURACY, and item 9's prescription is reframed in those
              words, prominently, not as a caveat. The instability finding
              survives either way; what changes is what it licenses anyone
              to do.

  B           from the fit TV(R)^2 = A^2/R + B^2, reported in both cases as
              the floor no R crosses.

A third outcome is arithmetically possible and was NOT pre-registered: TV-to-
human RISING with R by more than the MDE. It is reported as UNREGISTERED if it
occurs rather than being folded into either reading.

WHY THE PRE-REGISTERED DICHOTOMY CANNOT DISCRIMINATE, AND WHAT REPLACES IT

Found in this file's own synthetic tests, BEFORE it was pointed at real data,
and recorded because it changes what the section can conclude.

TV-to-human at R has a hard limit: as R grows the R-block mean converges on the
model's run-mean, so TV converges on B = TV(run-mean, human p) and stops. The
fall from R = 1 down to B is therefore, by construction, the removal of model
run noise -- there is nothing else for averaging to do. And TV is convex, so
noise inflates it and the fall happens even when the disagreement is held
completely fixed: a planted offset of TV = 0.250 with n = 60 per run scores
0.2572 at R = 1 and 0.2501 at R = 12.

With 642 cells the MDE is small enough to detect a fall of that size. So the
pre-registered CONVERGES criterion is satisfiable by pure noise removal, on a
model converging on nothing. It is reported verbatim because it was
pre-registered, and it is not the reading that carries the section.

What carries it is B, which the pre-registration also fixed ("reported in both
cases as the floor no R crosses"), against the only benchmark that makes B
interpretable:

  REACHES THE TARGET      B is at or below the mean analytic human sampling
                          floor. The run-mean then sits as close to the human
                          cell as another human sample of the same size would,
                          and "average R runs" is accuracy.
  DOES NOT REACH IT       B is above that floor by more than the MDE.
                          Averaging buys REPRODUCIBILITY, NOT ACCURACY, and
                          item 9's prescription is reframed in those words,
                          prominently, not as a caveat.

`removable_fraction` = 1 - B / TV(R=1) says the same thing as a proportion: how
much of the R = 1 distance averaging can ever remove.

This substitution is NOT a pre-registered reading. It is recorded here, and in
PILOT.md, before the script was pointed at real data, and it reaches the same
two conclusions the pre-registration named -- the change is which statistic
decides between them, because the pre-registered one turned out unable to.

WHAT B IS NOT

B is not "the model's bias". It contains the human cell's own sampling error,
which no amount of model averaging can remove either. The mean analytic human
floor is reported beside it so B can be read against the only part of it that
is not disagreement. The quadrature subtraction is printed as descriptive and
carries no verdict -- TV is an L1 statistic and its components do not add in
quadrature exactly.
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import pathlib
import sys

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from run_convergence import ARMS, N_RUNS, R_VALUES, disjoint_blocks, load_runs

from idcollapse.geometry import tv
from idcollapse.groundtruth import build_cells, option_codes
from idcollapse.noise import analytic_tv_floor
from idcollapse.recode import EXTENDED_DIMENSIONS, build_extended_dimensions

CONFIG = pathlib.Path("configs/pilot.yaml")
QUESTION_SET = pathlib.Path("results/pilot/question_set.json")

N_BOOT = 2000
MDE_MULTIPLIER = 2.80
INSERT_DEFECT_ITEMS = ("Q29a", "Q30a", "Q37a")

# The join guard. 26 depth-1 profiles x 30 items = 780 candidate cells, 642 of
# which survive the 24-run intersection on Gemma C. If the human key format
# ever stops matching `profile_key`, the join collapses to zero and every
# statistic below would be computed on whatever happened to survive. Five
# separate guards in this project have fired on a key that was not the key they
# meant, silently, so this one is an assertion and not a warning.
MIN_MATCHED_CELLS = 300
N_DIMENSIONS = 6

OUT_BY_ARM = {
    "gemma_c": "results/pilot/convergence_target.json",
    "gemma_b": "results/pilot/convergence_target_gemma_b.json",
    "gemma27_c": "results/pilot/convergence_target_gemma27_c.json",
}


def load_human(cfg: dict) -> dict:
    """{(profile_key, item): (p, n_eff)} for every depth-1 human cell.

    Same construction as every other human-side reference in this project:
    weighted distributions over the extended dimension set, Kish effective n,
    dropped below the configured gate.
    """
    import pyreadstat

    gate = float(cfg["data"]["min_cell_n"])
    qs = json.loads(QUESTION_SET.read_text())
    df, meta = pyreadstat.read_sav(str(cfg["data"]["pew_india_sav"]))
    dims = build_extended_dimensions(df)

    items = {}
    for entry in qs["items"]:
        var = entry["var"]
        labels = meta.value_labels.get(meta.variable_to_label.get(var, ""), {})
        observed = {c for c in labels if (df[var] == c).any()}
        substantive, index = option_codes(labels, observed)
        items[var] = (entry["stem"], index, len(substantive) + 1)

    singles = [((d, lvl),) for d in EXTENDED_DIMENSIONS
               for lvl in EXTENDED_DIMENSIONS[d]]
    return {(c.key, c.item): (c.p, c.n_eff)
            for c in build_cells(df, dims, items, singles, gate=gate)}


def match(cells: dict, human: dict) -> tuple[dict, dict]:
    """Keep cells present on both sides with the same number of options.

    Returns (matched, diagnostics). A K mismatch means the model emitted a
    different option count than the human item has; those cells are dropped and
    counted rather than reshaped.
    """
    out, k_mismatch, model_only = {}, 0, 0
    for key, v in cells.items():
        if key not in human:
            model_only += 1
            continue
        p_h, n_eff = human[key]
        if len(p_h) != len(v["runs"][0]):
            k_mismatch += 1
            continue
        out[key] = {"stem": v["stem"], "runs": v["runs"],
                    "human": np.asarray(p_h, float), "n_eff": float(n_eff)}

    dims = {k[0].split("=", 1)[0] for k in out}
    diag = {"model_cells": len(cells), "human_cells": len(human),
            "matched": len(out), "dropped_model_only": model_only,
            "dropped_k_mismatch": k_mismatch,
            "dimensions_present": sorted(dims)}
    assert len(out) >= MIN_MATCHED_CELLS, (
        f"only {len(out)} cells joined model to human; the key formats have "
        f"diverged. model e.g. {next(iter(cells))!r}, human e.g. "
        f"{next(iter(human))!r}")
    assert len(dims) == N_DIMENSIONS, (
        f"joined cells cover {sorted(dims)}, expected {N_DIMENSIONS} "
        f"dimensions; a partial join would silently restrict the result")
    return out, diag


def tv_to_human_at_R(cells: dict, R: int, rng, drop: tuple = ()) -> tuple:
    """Per-cell mean TV between each disjoint R-block's mean and the human p.

    The run order is shuffled once per call, so R=12 is not always "first half
    of the session against the human" -- otherwise any drift across the 24 runs
    would be confounded with the quantity being measured.
    """
    order = list(rng.permutation(N_RUNS))
    blocks = disjoint_blocks(order, R)
    tvs, stems, floors = [], [], []
    for key, v in cells.items():
        if key[1] in drop:
            continue
        vals = [tv(np.mean([v["runs"][i] for i in b], axis=0), v["human"])
                for b in blocks]
        tvs.append(float(np.mean(vals)))
        stems.append(v["stem"])
        # carried alongside so the floor is averaged over exactly the cells the
        # TVs are averaged over, in every bootstrap draw
        floors.append(analytic_tv_floor(v["human"],
                                        max(int(round(v["n_eff"])), 1)))
    return np.asarray(tvs), np.asarray(stems), np.asarray(floors)


def fit_floor(means: np.ndarray) -> tuple[float, float]:
    """Least squares on TV(R)^2 = A^2/R + B^2. Returns (A^2, B^2)."""
    Rs = np.asarray(R_VALUES, float)
    a2, b2 = np.linalg.lstsq(np.c_[1 / Rs, np.ones_like(Rs)],
                             np.asarray(means, float) ** 2, rcond=None)[0]
    return float(a2), float(b2)


def analyse(cells: dict, seed: int, label: str, drop: tuple = ()) -> dict:
    """Every derived quantity from ONE stem-clustered bootstrap.

    The delta between R=1 and R=12 is the pre-registered comparison, and it is
    PAIRED: the same resampled stems produce both means in every draw. Two
    independent CIs would overstate the uncertainty on their difference,
    because the two ends of the curve share cells and share stems.
    """
    per_R = {R: tv_to_human_at_R(cells, R, np.random.default_rng(seed + R),
                                 drop=drop) for R in R_VALUES}
    stems = per_R[R_VALUES[0]][1]
    floors = per_R[R_VALUES[0]][2]
    assert all(np.array_equal(per_R[R][1], stems) for R in R_VALUES), \
        "cell ordering differs across R; the paired difference would be wrong"

    uniq = np.unique(stems)
    idx = {c: np.flatnonzero(stems == c) for c in uniq}
    logR = np.log(np.asarray(R_VALUES, float))

    def stats(sel: np.ndarray) -> dict:
        means = np.array([float(np.mean(per_R[R][0][sel])) for R in R_VALUES])
        a2, b2 = fit_floor(means)
        b = math.sqrt(b2) if b2 > 0 else 0.0
        fl = float(np.mean(floors[sel]))
        return {"means": means, "human_floor": fl,
                # THE READING THAT CAN FAIL. The floor is what a PERFECT
                # simulator scores against these cells, so B at or below it
                # means averaging reaches the target and B above it means it
                # does not, however many runs are averaged.
                "B_minus_floor": b - fl,
                "delta": float(means[0] - means[-1]),
                "slope": float(np.polyfit(logR, np.log(means), 1)[0]),
                "A": math.sqrt(max(a2, 0.0)),
                "B": b, "B_squared": b2,
                # how much of the R=1 distance averaging can ever remove. The
                # pre-registered verdict says only whether the fall is
                # detectable; this says whether it matters.
                "removable_fraction": float(1.0 - b / means[0])
                if means[0] > 0 else 0.0}

    point = stats(np.arange(len(stems)))
    rng = np.random.default_rng(seed)
    draws = collections.defaultdict(list)
    for _ in range(N_BOOT):
        drawn = rng.choice(uniq, size=len(uniq), replace=True)
        d = stats(np.concatenate([idx[c] for c in drawn]))
        for k in ("delta", "slope", "A", "B", "B_squared",
                  "removable_fraction", "human_floor", "B_minus_floor"):
            draws[k].append(d[k])
        draws["means"].append(d["means"])

    def ci(k):
        lo, hi = np.percentile(draws[k], [2.5, 97.5])
        return [float(lo), float(hi)], float(np.std(draws[k], ddof=1))

    mean_draws = np.asarray(draws["means"])
    by_R = {}
    for i, R in enumerate(R_VALUES):
        lo, hi = np.percentile(mean_draws[:, i], [2.5, 97.5])
        by_R[R] = {"n_blocks": len(disjoint_blocks(list(range(N_RUNS)), R)),
                   "n_cells": int(len(per_R[R][0])),
                   "mean_tv_to_human": float(point["means"][i]),
                   "ci": [float(lo), float(hi)],
                   "se": float(np.std(mean_draws[:, i], ddof=1))}

    delta_ci, delta_se = ci("delta")
    mde = MDE_MULTIPLIER * delta_se
    if point["delta"] > mde:
        verdict = "CONVERGES"
    elif point["delta"] < -mde:
        verdict = "UNREGISTERED: TV-to-human RISES with R"
    else:
        verdict = "PRECISION WITHOUT ACCURACY"

    slope_ci, slope_se = ci("slope")
    b_ci, b_se = ci("B")
    a_ci, _ = ci("A")
    rf_ci, _ = ci("removable_fraction")
    gap_ci, gap_se = ci("B_minus_floor")
    gap_mde = MDE_MULTIPLIER * gap_se
    if point["B_minus_floor"] > gap_mde:
        target = "DOES NOT REACH THE TARGET: averaging buys reproducibility, " \
                 "not accuracy"
    elif point["B_minus_floor"] < -gap_mde:
        target = "REACHES THE TARGET: B is BELOW the human sampling floor"
    else:
        target = "REACHES THE TARGET: B is indistinguishable from the human " \
                 "sampling floor"
    return {
        "label": label, "by_R": by_R,
        "delta_R1_minus_R12": point["delta"], "delta_ci": delta_ci,
        "delta_se": delta_se, "mde": mde,
        "delta_exceeds_mde": bool(abs(point["delta"]) > mde),
        "verdict": verdict,
        "slope_log_tv_on_log_R": point["slope"], "slope_ci": slope_ci,
        "A": point["A"], "A_ci": a_ci,
        "B": point["B"], "B_ci": b_ci, "B_se": b_se,
        "B_distinguishable_from_zero": bool(b_ci[0] > 0),
        "removable_fraction": point["removable_fraction"],
        "removable_fraction_ci": rf_ci,
        "mean_human_floor": point["human_floor"],
        "B_minus_floor": point["B_minus_floor"],
        "B_minus_floor_ci": gap_ci, "B_minus_floor_se": gap_se,
        "B_minus_floor_mde": gap_mde,
        "target_verdict": target,
    }


def reproducibility(cells: dict, seed: int, drop: tuple = ()) -> dict:
    """The model-against-model curve on the SAME cells, for contrast.

    Not a new result -- run_convergence.py already reports this arm's slope on
    its own cell set. It is recomputed here on the matched subset so the two
    halves of "reproducibility, not accuracy" are the same cells, the same
    blocks and the same bootstrap. If this comes back near -0.5 while
    TV-to-human is flat, the sentence writes itself; if BOTH are flat, the
    earlier convergence result is the thing to re-examine, not this one.
    """
    per_R = {}
    for R in R_VALUES:
        rng = np.random.default_rng(seed + 500 + R)
        order = list(rng.permutation(N_RUNS))
        blocks = disjoint_blocks(order, R)
        pairs = [(blocks[i], blocks[i + 1]) for i in range(0, len(blocks) - 1, 2)]
        vals, stems = [], []
        for key, v in cells.items():
            # MUST honour the same drop as analyse(). The paper's headline
            # sentence divides the precision slope by the accuracy slope, and
            # the first version of this function took no drop at all -- so that
            # ratio silently compared 780 cells against 702.
            if key[1] in drop:
                continue
            d = [tv(np.mean([v["runs"][i] for i in ga], axis=0),
                    np.mean([v["runs"][i] for i in gb], axis=0))
                 for ga, gb in pairs]
            vals.append(float(np.mean(d)))
            stems.append(v["stem"])
        per_R[R] = (np.asarray(vals), np.asarray(stems))

    stems = per_R[R_VALUES[0]][1]
    uniq = np.unique(stems)
    idx = {c: np.flatnonzero(stems == c) for c in uniq}
    logR = np.log(np.asarray(R_VALUES, float))

    def slope(sel):
        y = np.log([float(np.mean(per_R[R][0][sel])) for R in R_VALUES])
        return float(np.polyfit(logR, y, 1)[0])

    rng = np.random.default_rng(seed)
    draws = [slope(np.concatenate([idx[c] for c in
                                   rng.choice(uniq, size=len(uniq), replace=True)]))
             for _ in range(N_BOOT // 2)]
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"mean_tv_by_R": {R: float(np.mean(per_R[R][0])) for R in R_VALUES},
            "n_cells": int(len(per_R[R_VALUES[0]][0])),
            "slope": slope(np.arange(len(stems))),
            "slope_ci": [float(lo), float(hi)],
            "note": "model vs model, R=12 uses one pair only"}


def human_floor(cells: dict) -> dict:
    """How much of the intercept is the human cell's own sampling error.

    DESCRIPTIVE. analytic_tv_floor is the expected TV between an n_eff-sample
    estimate and the truth it estimates, so this is the TV a PERFECT simulator
    would still score against these cells.
    """
    fl = [analytic_tv_floor(v["human"], max(int(round(v["n_eff"])), 1))
          for v in cells.values()]
    return {"mean_analytic_human_floor": float(np.mean(fl)),
            "median": float(np.median(fl)),
            "mean_human_n_eff": float(np.mean([v["n_eff"] for v in cells.values()]))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=sorted(OUT_BY_ARM), default="gemma_c")
    ap.add_argument("--out", default=None,
                    help="write elsewhere; results files are append-only")
    args = ap.parse_args()
    arm = ARMS[args.arm]
    out_path = pathlib.Path(args.out or OUT_BY_ARM[args.arm])

    cfg = yaml.safe_load(CONFIG.read_text())
    seed = int(cfg["seed"])
    gen = pathlib.Path("results/gen") / arm["slug"] / "depth1"
    model, _per_run = load_runs(gen)
    human = load_human(cfg)
    cells, diag = match(model, human)

    print("=" * 100)
    print(f"SECTION D: DOES AVERAGING R RUNS CONVERGE ON ANYTHING? "
          f"{arm['label']}")
    print("-" * 100)
    print(f"  model cells parsed in all {N_RUNS} runs : {diag['model_cells']:,}")
    print(f"  human depth-1 cells clearing the gate  : {diag['human_cells']:,}")
    print(f"  MATCHED, analysed below                : {diag['matched']:,}")
    print(f"  dropped, no human cell                 : "
          f"{diag['dropped_model_only']:,}")
    print(f"  dropped, option-count mismatch         : "
          f"{diag['dropped_k_mismatch']:,}")
    print(f"  dimensions covered                     : "
          f"{', '.join(diag['dimensions_present'])}\n")

    full = analyse(cells, seed, "full 30 items")
    l3 = analyse(cells, seed, "leave-3-out", drop=INSERT_DEFECT_ITEMS)
    repro = reproducibility(cells, seed)
    repro_l3 = reproducibility(cells, seed, drop=INSERT_DEFECT_ITEMS)
    floor = human_floor(cells)
    # The accuracy and precision slopes are only comparable on the same cells.
    assert repro["n_cells"] == full["by_R"][R_VALUES[0]]["n_cells"], \
        "full-set precision and accuracy slopes are on different cell sets"
    assert repro_l3["n_cells"] == l3["by_R"][R_VALUES[0]]["n_cells"], \
        "leave-3-out precision and accuracy slopes are on different cell sets"

    print("-" * 100)
    print("TV TO THE HUMAN CELL, averaged over disjoint blocks of R runs")
    print(f"{'R':>3} {'blocks':>7} {'TV->human':>10} {'95% CI':>17} "
          f"{'TV run-vs-run':>14}")
    for R, v in full["by_R"].items():
        print(f"{R:>3} {v['n_blocks']:>7} {v['mean_tv_to_human']:>10.5f} "
              f"[{v['ci'][0]:.5f},{v['ci'][1]:.5f}] "
              f"{repro['mean_tv_by_R'][R]:>14.5f}")
    print()

    print("-" * 100)
    print("PRE-REGISTERED READING: is R=12 below R=1 by more than the MDE?")
    for d in (full, l3):
        print(f"  {d['label']:<14} delta {d['delta_R1_minus_R12']:+.5f}  "
              f"95% CI [{d['delta_ci'][0]:+.5f}, {d['delta_ci'][1]:+.5f}]  "
              f"MDE {d['mde']:.5f}  ->  {d['verdict']}")
    print()
    print(f"  accuracy slope  log(TV->human) on log(R) : "
          f"{full['slope_log_tv_on_log_R']:+.4f} "
          f"[{full['slope_ci'][0]:+.4f}, {full['slope_ci'][1]:+.4f}]")
    print(f"  precision slope log(TV run-vs-run) on log(R): "
          f"{repro['slope']:+.4f} "
          f"[{repro['slope_ci'][0]:+.4f}, {repro['slope_ci'][1]:+.4f}]")
    print(f"  precision slope, leave-3-out, SAME cells as the accuracy slope: "
          f"{repro_l3['slope']:+.4f} "
          f"[{repro_l3['slope_ci'][0]:+.4f}, {repro_l3['slope_ci'][1]:+.4f}]")
    print()

    print("-" * 100)
    print("B, THE FLOOR NO R CROSSES   (fit TV(R)^2 = A^2/R + B^2)")
    print(f"  A (the averageable part) : {full['A']:.5f} "
          f"[{full['A_ci'][0]:.5f}, {full['A_ci'][1]:.5f}]")
    print(f"  B (the floor)            : {full['B']:.5f} "
          f"[{full['B_ci'][0]:.5f}, {full['B_ci'][1]:.5f}]")
    print(f"  human sampling floor     : "
          f"{floor['mean_analytic_human_floor']:.5f}  "
          f"(mean n_eff {floor['mean_human_n_eff']:.0f}) -- a PERFECT "
          f"simulator scores this")
    resid = math.sqrt(max(full["B"] ** 2 -
                          floor["mean_analytic_human_floor"] ** 2, 0.0))
    print(f"  B less that, in quadrature: {resid:.5f}  "
          f"DESCRIPTIVE, no verdict (TV is L1)")
    print(f"  fraction of the R=1 distance averaging can EVER remove: "
          f"{full['removable_fraction']:.3f} "
          f"[{full['removable_fraction_ci'][0]:.3f}, "
          f"{full['removable_fraction_ci'][1]:.3f}]")
    print()
    print("-" * 100)
    print("DOES THE RUN-MEAN REACH THE HUMAN CELL AT ALL?  B against the floor")
    print("  a PERFECT simulator scores the floor, so B at or below it means")
    print("  averaging reaches the target and B above it means it never does")
    for d in (full, l3):
        print(f"  {d['label']:<14} B - floor {d['B_minus_floor']:+.5f}  "
              f"95% CI [{d['B_minus_floor_ci'][0]:+.5f}, "
              f"{d['B_minus_floor_ci'][1]:+.5f}]  "
              f"MDE {d['B_minus_floor_mde']:.5f}")
    print(f"  -> {full['target_verdict']}")
    print()

    result = {
        "_preregistered": "PILOT.md, response to the outside review, "
                          "section D, committed 0a689a3",
        "arm": args.arm, "slug": arm["slug"], "label": arm["label"],
        "seed": seed, "n_runs": N_RUNS, "r_values": list(R_VALUES),
        "n_boot": N_BOOT, "mde_multiplier": MDE_MULTIPLIER,
        "join": diag, "full": full, "leave_3_out": l3,
        "reproducibility_same_cells": repro,
        "reproducibility_leave_3_out": repro_l3,
        "human_floor": floor,
        "B_less_human_floor_quadrature_descriptive": resid,
        "verdict": full["verdict"],
        "verdict_agrees_leave_3_out": full["verdict"] == l3["verdict"],
        "target_verdict": full["target_verdict"],
        "target_verdict_agrees_leave_3_out":
            full["target_verdict"] == l3["target_verdict"],
        "_reading_note": (
            "the pre-registered CONVERGES/PRECISION criterion is satisfiable by "
            "noise removal alone -- see the module docstring. target_verdict is "
            "the reading that can fail, and it is NOT pre-registered."),
    }
    for d in (result["full"], result["leave_3_out"]):
        d["by_R"] = {str(k): v for k, v in d["by_R"].items()}
    for rk, rv in (("reproducibility_same_cells", repro),
                   ("reproducibility_leave_3_out", repro_l3)):
        result[rk]["mean_tv_by_R"] = {str(k): v
                                      for k, v in rv["mean_tv_by_R"].items()}

    if out_path.exists():
        print(f"REFUSING to overwrite {out_path} (results are append-only). "
              f"Pass --out to write elsewhere.")
        return 1
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {out_path}")
    print(f"\nPRE-REGISTERED VERDICT: {full['verdict']}"
          f"   (leave-3-out agrees: {result['verdict_agrees_leave_3_out']})")
    print(f"READ WITH IT, because the pre-registered criterion is satisfiable "
          f"by noise removal alone:")
    print(f"  {full['target_verdict']}")
    print(f"  B = {full['B']:.5f}, human sampling floor "
          f"{full['mean_human_floor']:.5f}, averaging can remove "
          f"{full['removable_fraction']:.1%} of the R=1 distance.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
