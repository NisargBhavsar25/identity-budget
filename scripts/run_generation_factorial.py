#!/usr/bin/env python
"""Item 17: what does this pipeline return at ONE generation per profile?

Run:  python scripts/run_generation_factorial.py --out results/pilot/generation_factorial.json

PRE-REGISTERED in docs/PILOT.md, "PRE-REGISTERED: items 17-23, the third
review's critical changes (2026-10-09)", item 17. Requested change 2 of
docs/reviews/2026-10-09-external-review.md.

THE CLAIM THIS EXISTS TO TEST, which is our own

The paper says the identity budget is not estimable cheaply, and then never
reports what its own pipeline returns cheaply. That is an assertion about a
measurement we never made. So: depth-0/1 run counts R in {1, 2, 4, 8, 24}
crossed with depth-2 run counts {1, 4}, on every reported arm at the counts each
has, and at every cell the five quantities the pre-registration names -- pair
SNR, planted separation, the gate verdict, the naive budget, and the
de-attenuated budget with a stem-clustered percentile interval.

RUN SUBSETS ARE LEADING PREFIXES, and that is pre-registered rather than
convenient. Run 0..R-1 at R is nested inside run 0..R at R+1, so a difference
between two rows is a difference in how many generations were bought and not in
which ones happened to land. `run_endpoints.build` DROPS a cell that does not
hold every requested run rather than averaging whatever it has, at depth 0/1 via
`tracer_runs` and -- added for this script -- at depth 2 via `pair_runs`.

WHAT VARIES AND WHAT DOES NOT, because getting this wrong inverts the answer

Three quantities here are MEASUREMENTS at R generations: the pair SNR, the
tracer SNR and the naive budget. Those read restricted means, so an R=1 row
really is the pipeline run on one generation per profile.

Two are REPLAYS against a known truth: the planted separation and the
de-attenuation calibration. Those hold the planted truth at the best available
estimate and scale only the injected noise, following `run_depth2_snr.snr`'s
own doctrine -- "the true steering does not depend on how many runs were bought,
only the precision of the estimate does". The first version of this script
planted the R-run OBSERVED tracers instead, and the separation then barely moved
across the grid (+0.1565 at R=1 against +0.1584 at R=24) because noise inflates
the observed tracer's energy by as much as the shrink factor removes. Planting a
noisier estimate of the truth is not the same experiment as measuring the same
truth with more noise, and only the second is what a generation count buys.

TWO CALIBRATION VARIANTS, BOTH REPORTED, and the difference is the finding

`planted_replay.ArmReplay` offers "exact" (the fit sees the un-noised population
baseline) and "shared" (one draw of the baseline per cell, subtracted from the
regressand and from BOTH regressors, as the real pipeline does). The committed
de-attenuation in `results/pilot/planted_additive_paired.json` is "exact", so
"exact" is primary here: the factorial has to be a statement about the pipeline
the paper actually ran.

But at one generation the shared baseline is the dominant term, and it is not a
second-order correction. With no steering at all, t = e_t - e_0, u = e_A - e_0,
v = e_B - e_0 at equal variances gives alpha = beta = 1/3 and a budget of 2/3
out of pure noise. "exact" cannot see that, "shared" can, and the two agree at
the committed basis (1.00 against 0.99) and diverge at R=1. Both are in every
row and the verdicts are emitted for both.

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
from run_collapse_floor import stem_boot
from run_depth2_snr import PAIR_SNR_GATE, SEPARATION_GATE, means_and_vars, snr
from run_endpoints import build
from run_estimability import plant, shrink_factors, zero_signal_singles
from run_planted_additive import (ADDITIVE_TRUTH, COLLAPSE_TRUTH,
                                  PLANTS_BY_TRUTH, two_point_calibration)
from run_zero_signal import stem_map

from idcollapse.geometry import decompose_with_residual
from idcollapse.provenance import bases_for, run_basis

CONFIG = pathlib.Path("configs/pilot.yaml")
QUESTION_SET = pathlib.Path("results/pilot/question_set.json")
GEN = pathlib.Path("results/gen")
DEFAULT_OUT = pathlib.Path("results/pilot/generation_factorial.json")
# --committed-basis writes here instead. See the flag's help, and the note in
# the verdict block about the two arms whose committed basis is off the grid.
COMMITTED_OUT = pathlib.Path(
    "results/pilot/generation_factorial_committed_basis.json")

PREREG = ("docs/PILOT.md, 'PRE-REGISTERED: items 17-23, the third review's "
          "critical changes (2026-10-09)', item 17")

# ---- the pre-registered grid and thresholds, transcribed and not chosen ----
R_GRID = (1, 2, 4, 8, 24)          # depth-0 and depth-1 run counts
RP_GRID = (1, 4)                   # depth-2 run counts
MATERIAL = 0.25                    # "materially different": the committed gap
                                   # interval's width, so the comparison is
                                   # against this paper's own resolution
SHARP = 0.50                       # "sharp": half the distance between the
                                   # degenerate and additive answers
#
# COLLAPSE_TRUTH (1.0), ADDITIVE_TRUTH (2.0) and PLANTS_BY_TRUTH -- the (alpha,
# beta) each truth is planted as -- are IMPORTED from run_planted_additive, not
# restated. A second copy of the two truths the de-attenuation line is built
# from is how the line here and the line in the committed artefact would come to
# disagree about what "additive" means.

MIN_K_FOR_DECOMPOSITION = 4
N_DRAWS = 40                       # run_depth2_snr's separation replay
VERDICT_LABELS = ("AGREEMENT UNINFORMATIVE", "GATE TOO STRICT",
                  "CHEAP ESTIMATE MISLEADING")

# The primary arm, whose reference cell IS the committed basis. Named so the
# reconciliation block below has something to reconcile against.
PRIMARY_ARM = "gemma_c"
# `pair_snr_at_one_run` lives in these, one per arm, and is the field the
# pre-registration asks this script to reconcile against.
# 2026-11-26: both Gemma chat arms are rerun and stand in (docs/PILOT.md,
# RESULT G); each reads its own rerun's artefact.
GATE_ARTEFACT = {
    "gemma_c": "results/pilot/depth2_snr_gemma_c_rerun.json",
    "gemma_b": "results/pilot/depth2_snr_gemma_b_pop24_cal.json",
    "mistral_b": "results/pilot/depth2_snr_mistral_b.json",
}


# ---------------------------------------------------------------- pure parts
#
# Everything from here to main() is a function of its arguments. The tests
# drive each one on input whose answer is known by construction, because the
# de-attenuation is exactly the kind of arithmetic that returns a plausible
# wrong number in silence.

def prefix(r: int) -> tuple[int, ...]:
    """The leading R run indices. The pre-registered subset rule, in one line."""
    if r < 1:
        raise ValueError(f"a run count must be at least 1, got {r}")
    return tuple(range(r))


def grid_for(depth01_runs: int, depth2_runs: int,
             r_grid=R_GRID, rp_grid=RP_GRID) -> list[tuple[int, int]]:
    """The cells of the factorial this arm's generations can actually fill.

    "On every reported arm at the counts each has": a grid point is dropped when
    the arm does not hold that many runs, rather than silently falling back to
    the largest it does hold -- which would put two different experiments in one
    column. `depth01_runs` is the MINIMUM of the arm's depth-0 and depth-1
    counts, because `tracer_runs` restricts both together and a prefix longer
    than either leaves no cell standing.
    """
    return [(r, rp) for r in r_grid if r <= depth01_runs
            for rp in rp_grid if rp <= depth2_runs]


def cell_seed(config_seed: int, tag: str) -> int:
    """sha256(config_seed : tag), per the project's seed-derivation convention.

    Used for the bootstraps, so each factorial cell's interval is drawn
    independently from one config seed. The REPLAYS deliberately do not use
    this -- see `_replay_rng`.
    """
    h = hashlib.sha256(f"{config_seed}:{tag}".encode()).digest()
    return int.from_bytes(h[:8], "big")


def snr_inputs(means: dict, variance_of: dict, n_runs: int) -> dict:
    """{key: (mean, per-option variance, run count)} in the shape `snr` reads.

    The MEAN is the restricted one -- what R generations actually gave. The
    VARIANCE is estimated on every run the cell has, because a variance is a
    property of the cell's generation process and one run cannot estimate it at
    all. The run count is R, so `snr` divides that variance by the number of
    generations the row is about. This is the realised estimate: both the signal
    and the noise move with R, and the signal moves because the estimate is
    noisier, not because the truth changed.
    """
    out = {}
    for key, mean in means.items():
        ref = variance_of.get(key)
        if ref is None or len(ref[0]) != len(mean):
            continue
        out[key] = (np.asarray(mean, float), ref[1], n_runs)
    return out


def observed_rows(pop: dict, singles: dict, pairs: dict, k_of: dict,
                  stem_of: dict, gate: float) -> list[dict]:
    """Every identified pair cell, decomposed. The shape `run_estimability.plant`
    consumes, built the same way `run_depth2_snr` builds it.

    A cell is here only if the pair, both singles and the population baseline
    all survived whatever run restriction produced these dicts, and only if the
    basis was identified at the committed collinearity gate.
    """
    rows = []
    for (pkey, item), p_pair in pairs.items():
        parts = pkey.split("|")
        if len(parts) != 2 or item not in pop:
            continue
        k = k_of.get(item)
        if k is None or len(p_pair) != k:
            continue
        a, b = singles.get((parts[0], item)), singles.get((parts[1], item))
        if a is None or b is None:
            continue
        pm = pop[item]
        if not (len(a) == len(b) == len(pm) == k):
            continue
        u, v = a - pm, b - pm
        got = decompose_with_residual(p_pair - pm, u, v, gate)
        if got is None:
            continue
        al, be = got[0], got[1]
        rows.append({"stem": stem_of.get(item, item), "k": k, "item": item,
                     "profile_key": pkey, "u": u, "v": v,
                     "alpha": al, "beta": be,
                     "alpha_dom": float(al if abs(al) >= abs(be) else be),
                     "dom_is_u": bool(abs(al) >= abs(be)),
                     "budget": float(al + be),
                     "opposition": float(al * be < 0)})
    return rows


def headline_budgets(cells, pop: dict, singles: dict, pairs: dict,
                     gate: float):
    """(stems, budgets, retained cell keys, attrition) on the arm's headline set.

    `cells` is `planted_replay.headline_cells`: the committed per-cell export,
    already filtered to K >= 4 and the insert defect dropped, so the median
    taken over `budgets` is comparable with the number the paper prints.

    The attrition counters are not decoration. At R = 1 on the primary arm 462
    of 1,223 headline cells return no fit at all, and every one of them is the
    collinearity gate rather than a missing generation: the single-run
    population baseline is subtracted from both tracers, so its noise is COMMON
    to them, and a common component drives |cos(u, v)| up. The cheap design does
    not merely estimate the budget badly, it fails to identify it on a third of
    the cells, and a count of that belongs beside every figure in the row.
    """
    stems, budgets, keys = [], [], []
    att = {"attempted": len(cells), "no_population": 0, "no_pair": 0,
           "no_single": 0, "wrong_k": 0, "unidentified": 0}
    for key, item, stem, k, _ma, _mb in cells:
        parts = key.split("|")
        if item not in pop:
            att["no_population"] += 1
            continue
        p_pair = pairs.get((key, item))
        if p_pair is None:
            att["no_pair"] += 1
            continue
        a, b = singles.get((parts[0], item)), singles.get((parts[1], item))
        if a is None or b is None:
            att["no_single"] += 1
            continue
        pm = pop[item]
        if not (len(a) == len(b) == len(pm) == k):
            att["wrong_k"] += 1
            continue
        got = decompose_with_residual(p_pair - pm, a - pm, b - pm, gate)
        if got is None:
            att["unidentified"] += 1
            continue
        stems.append(stem)
        budgets.append(float(got[0] + got[1]))
        keys.append((key, item))
    att["identified"] = len(budgets)
    att["identified_share"] = (len(budgets) / len(cells)) if cells else 0.0
    return stems, np.array(budgets, float), keys, att


def calibration(additive_point: float, collapse_point: float) -> dict:
    """The two-point de-attenuation line, from run_planted_additive's own line.

    `two_point_calibration` is imported rather than re-derived: it is the
    arithmetic the committed de-attenuation uses, and item 21 is currently
    adding a five-point alternative to the same file, so a local copy would be
    the one place this script could silently disagree with the paper.

    `invertible` is added here because the committed caller never had to ask.
    A slope at or below zero means more planted budget does not come back as
    more recovered budget, so no measured value maps to a truth at all -- which
    is not a numerical edge case at one generation per profile, it is a live
    possibility the factorial has to be able to report.
    """
    line = two_point_calibration(float(collapse_point), float(additive_point))
    return {"slope": float(line["slope"]), "intercept": float(line["intercept"]),
            "additive_recovered": float(additive_point),
            "collapse_recovered": float(collapse_point),
            "invertible": bool(line["slope"] > 1e-6)}


def deattenuate(values, cal: dict):
    """(v - intercept) / slope, per cell. None when the line cannot be inverted.

    Per cell and THEN aggregated, which is the rule run_deattenuated_gap.py
    exists to enforce: never a difference or a median of independently pooled
    medians.
    """
    if not cal["invertible"]:
        return None
    return (np.asarray(values, float) - cal["intercept"]) / cal["slope"]


def within_calibrated_range(measured: float, cal: dict) -> bool:
    """Is the measured budget BETWEEN the two recovered plant points?

    Outside it, de-attenuation is extrapolation past an endpoint that was
    planted, and the returned "truth" is a value the calibration never saw.
    Reported per cell because it fires at R = 1 and it changes what the
    de-attenuated figure there is allowed to mean.
    """
    lo = min(cal["collapse_recovered"], cal["additive_recovered"])
    hi = max(cal["collapse_recovered"], cal["additive_recovered"])
    return bool(lo <= measured <= hi)


def gate_verdict(pair_snr: float, separation: float | None) -> str:
    """The estimability gate, verbatim from run_depth2_snr's pre-registration.

    Quoted rather than re-derived so this script cannot hold an arm to a
    different bar from the one the paper holds it to.
    """
    snr_ok = bool(np.isfinite(pair_snr) and pair_snr >= PAIR_SNR_GATE)
    sep_ok = bool(separation is not None and separation >= SEPARATION_GATE)
    if snr_ok and sep_ok:
        return "ESTIMABLE"
    if snr_ok:
        return ("partial -- pair SNR met, subtraction separation still below "
                "its gate")
    return "NOT ESTIMABLE"


def cheapest_clearing(grid: dict) -> str | None:
    """The cheapest grid cell whose gate verdict is ESTIMABLE, or None.

    Cheapest by total generations per profile, R + Rp. Derived rather than
    asserted because the answer is not what the paper's cost narrative assumes:
    on the primary arm the gate clears at four depth-1 runs, not the
    twenty-four that were bought.
    """
    ok = [(e["r_depth01"] + e["r_depth2"], tag) for tag, e in grid.items()
          if e.get("gate_verdict") == "ESTIMABLE"]
    return min(ok)[1] if ok else None


def item17_verdicts(r1: dict | None, rmax: dict | None,
                    material: float = MATERIAL, sharp: float = SHARP) -> dict:
    """The three pre-registered labels, ALL that fire, applied by code.

    `r1` and `rmax` are {"point": float, "ci": [lo, hi]} for the DE-ATTENUATED
    budget at the cheapest cell and at the top of the arm's grid. Either may be
    None when the calibration at that cell could not be inverted, and a label
    whose inputs are missing does not fire -- it is recorded as unevaluable,
    because a label that fires on absent data is worse than no label.
    """
    out = {"fired": [], "evaluated": {}, "unevaluable": []}
    if r1 is None:
        out["unevaluable"] = list(VERDICT_LABELS)
        out["_why"] = ("the R=1 de-attenuated budget does not exist: its "
                       "calibration line could not be inverted")
        return out
    lo, hi = float(r1["ci"][0]), float(r1["ci"][1])
    width = hi - lo
    holds_collapse = bool(lo <= COLLAPSE_TRUTH <= hi)
    holds_additive = bool(lo <= ADDITIVE_TRUTH <= hi)

    agreement = bool(holds_collapse and holds_additive)
    out["evaluated"]["AGREEMENT UNINFORMATIVE"] = {
        "fires": agreement, "ci": [lo, hi],
        "contains_collapse_truth": holds_collapse,
        "contains_additive_truth": holds_additive,
        "_rule": ("the R=1 de-attenuated budget's 95% interval contains both "
                  "1.0 and 2.0")}

    strict = bool((not holds_additive) and width < sharp)
    out["evaluated"]["GATE TOO STRICT"] = {
        "fires": strict, "width": width, "sharp_threshold": sharp,
        "excludes_additive_truth": not holds_additive,
        "_rule": ("at R=1 the interval excludes 2.0 AND its width is below "
                  f"{sharp}")}

    if rmax is None:
        out["unevaluable"].append("CHEAP ESTIMATE MISLEADING")
    else:
        d = abs(float(r1["point"]) - float(rmax["point"]))
        out["evaluated"]["CHEAP ESTIMATE MISLEADING"] = {
            "fires": bool(d > material), "difference": d,
            "material_threshold": material,
            "r1_point": float(r1["point"]), "rmax_point": float(rmax["point"]),
            "_rule": (f"the R=1 and top-of-grid points differ by more than "
                      f"{material}")}
    out["fired"] = [k for k, v in out["evaluated"].items() if v["fires"]]
    # Carried beside the labels because it decides what they are allowed to
    # mean. When the measured budget sits OUTSIDE the two planted recoveries,
    # the de-attenuated figure is an extrapolation past an endpoint that was
    # planted, not an inversion of the line between them -- and an interval
    # that "excludes 2.0" by sitting entirely above it is not evidence that the
    # quantity was estimable. The flag does not suppress a pre-registered
    # label; it is reported so the label cannot be read without it.
    out["r1_measured_within_calibrated_range"] = r1.get(
        "measured_within_calibrated_range")
    return out


# ------------------------------------------------------------- the machinery

def _replay_rng(config_seed: int) -> np.random.Generator:
    """One generator, from the config seed, for every replay in the grid.

    COMMON RANDOM NUMBERS, deliberately. Each factorial cell replays from the
    same config seed, so two rows differ by their run counts and not by which
    noise vectors were drawn, and the trend across the grid is not a seed
    artefact. It also means the top-of-grid cell on the primary arm reproduces
    the committed separation (+0.1584) and the committed calibration exactly,
    which is this script's reconciliation against the artefacts it reuses.
    """
    return np.random.default_rng(config_seed)


def separation_at(kept_rows, pool1, pool2, shrink, gate, r_tracer: int,
                  r_pair: int, config_seed: int, n_draws: int = N_DRAWS):
    """Item 5's planted separation, replayed at (R, Rp). None on too few cells.

    `kept_rows` is the FULL-data, signal-filtered cell set and it does not
    change across the grid: the planted truth is held fixed and only the
    injected noise is scaled. The tracers average `r_tracer` measured depth-1
    deltas (`simulate_cell` does the averaging) and the pair takes one depth-2
    delta from a pool pre-scaled to an `r_pair`-run mean, which is exactly how
    `run_depth2_snr` scales it.
    """
    if len(kept_rows) < 30:
        return None
    scaled2 = {k: np.asarray(v, float) / np.sqrt(r_pair)
               for k, v in pool2.items()}
    got = {}
    for beta in (0.0, -0.5):
        per = plant(kept_rows, pool1, scaled2, _replay_rng(config_seed), gate,
                    beta, "observed", shrink, n_draws=n_draws,
                    tracer_runs=r_tracer)
        if not per:
            return None
        got[beta] = stem_boot([x["stem"] for x in per], [x["opp"] for x in per],
                              np.random.default_rng(config_seed + 5))
    return {"beta_0": got[0.0], "beta_minus_half": got[-0.5],
            "separation": float(got[-0.5]["point"] - got[0.0]["point"])}


def calibrate_at(replay: ArmReplay, pop0_full, d1_full, d2_full,
                 cell_subset, r_tracer: int, r_pair: int, variant: str,
                 reps: int, config_seed: int) -> dict:
    """Replay the two planted truths at (R, Rp) and return the calibration line.

    The run counts are overridden on the replay's own vector tables rather than
    reimplemented: `ArmReplay.draws` scales each cell's injected noise by that
    cell's run count, so substituting R for it replays the identical loop at a
    different generation budget. The MEANS are untouched -- the planted truth
    stays the best available estimate, per the module docstring.

    `cell_subset` restricts the replay to the cells the MEASUREMENT retained at
    this (R, Rp). Calibrating on cells whose budget was never measured would
    correct one population with a line fitted on another, and at R=1 that is a
    third of the headline set.
    """
    replay.pop0 = {i: (v[0], v[1], r_tracer) for i, v in pop0_full.items()}
    replay.d1 = {k: (v[0], v[1], r_tracer) for k, v in d1_full.items()}
    replay.d2 = {k: (v[0], v[1], r_pair) for k, v in d2_full.items()}
    keep = set(cell_subset)
    replay.cells = [c for c in replay._all_cells if (c[0], c[1]) in keep]

    points, clips, nfits = {}, {}, {}
    for truth, (a_true, b_true) in PLANTS_BY_TRUTH.items():
        stems, al, be, clip = replay.fits(
            "model", a_true, b_true, variant, reps, _replay_rng(config_seed))
        if not al:
            return {"slope": float("nan"), "intercept": float("nan"),
                    "additive_recovered": float("nan"),
                    "collapse_recovered": float("nan"), "invertible": False,
                    "variant": variant, "n_fits": 0,
                    "_why": "the replay produced no fit at this cell"}
        # stem_boot's `point` IS stat(values); the median is taken directly
        # because the calibration needs a point and not an interval, and
        # run_deattenuated_gap.py treats the line as fixed when it bootstraps.
        points[truth] = float(np.median(np.asarray(al) + np.asarray(be)))
        clips[truth] = float(clip)
        nfits[truth] = len(al)
    cal = calibration(points[ADDITIVE_TRUTH], points[COLLAPSE_TRUTH])
    cal.update({"variant": variant, "clip_rate": clips,
                "n_fits": nfits, "n_cells_replayed": len(replay.cells)})
    return cal


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None,
                    help="results are append-only; this path must not exist")
    ap.add_argument("--committed-basis", action="store_true",
                    help="replace the pre-registered grid with two cells per "
                         "arm -- (1, 1) and the arm's OWN committed run "
                         "counts. OFF-GRID and reported as such: the "
                         "pre-registered R grid is {1,2,4,8,24} x {1,4}, and "
                         "two of the three reported arms have their committed "
                         "basis outside it (Gemma B at 12 depth-2 runs, "
                         "Mistral B at 16 depth-1 and 12 depth-2). Without "
                         "this limb the 'expensive' end of their factorial is "
                         "not the number the paper prints, so the R=1 "
                         "comparison would be against a cell nobody reports. "
                         "Writes its own artefact; the pre-registered grid's "
                         "verdicts are the ones in the other file.")
    ap.add_argument("--arms", default=",".join(ARMS),
                    help="comma-separated subset of the reported arms")
    ap.add_argument("--reps", type=int, default=20,
                    help="plant replications per truth, as "
                         "run_planted_additive.py uses")
    ap.add_argument("--n-boot", type=int, default=10_000,
                    help="stem-clustered bootstrap draws, as "
                         "run_deattenuated_gap.py uses")
    args = ap.parse_args()

    out_path = pathlib.Path(
        args.out or (COMMITTED_OUT if args.committed_basis else DEFAULT_OUT))
    if out_path.exists():
        print(f"REFUSING to overwrite {out_path} (results are append-only). "
              f"Pass --out to write elsewhere.", file=sys.stderr)
        return 1

    cfg = yaml.safe_load(CONFIG.read_text())
    seed = int(cfg["seed"])
    gate = float(cfg["analysis"]["collinearity_gate"])
    qs = json.loads(QUESTION_SET.read_text())
    k_of = {e["var"]: e["k"] for e in qs["items"]}
    stem_of = stem_map()
    arm_keys = [a for a in args.arms.split(",") if a]
    for a in arm_keys:
        if a not in ARMS:
            print(f"unknown arm {a!r}; known: {', '.join(ARMS)}",
                  file=sys.stderr)
            return 1

    print("=" * 118)
    print("ITEM 17 -- THE ONE-GENERATION BUDGET, AND A FACTORIAL OVER "
          "GENERATION COUNTS")
    print(f"  pre-registered: {PREREG}")
    print(f"  depth-0/1 R in {R_GRID}  x  depth-2 R in {RP_GRID}, leading "
          f"prefixes of the run index")
    print(f"  thresholds: materially different {MATERIAL}, sharp {SHARP}; "
          f"gates: pair SNR {PAIR_SNR_GATE}, separation {SEPARATION_GATE}")
    print("=" * 118)

    out = {
        "_preregistered": PREREG,
        "_prompted_by": ("docs/reviews/2026-10-09-external-review.md, "
                         "requested change 2"),
        "_arm": ARMS[PRIMARY_ARM][0],
        "_arms": {k: ARMS[k][0] for k in arm_keys},
        "_run_basis": bases_for(GEN, [ARMS[k][0] for k in arm_keys]),
        "_seed": seed,
        "_scope": (
            "OFF-GRID: two cells per arm, (1, 1) and the arm's own committed "
            "run counts. The pre-registered grid is {1,2,4,8,24} x {1,4} and "
            "two of the three reported arms have their committed basis outside "
            "it, so this limb exists to put the R=1 point beside the number "
            "the paper actually prints. The pre-registered verdicts are in "
            f"{DEFAULT_OUT}, computed on the grid as registered."
            if args.committed_basis else
            "the pre-registered grid, as registered"),
        "_grid_source": ("committed basis per arm, off-grid"
                         if args.committed_basis else "pre-registered"),
        "_design": {
            "r_grid": list(R_GRID), "rp_grid": list(RP_GRID),
            "run_subsets": "leading prefixes of the run index, range(R)",
            "drop_rule": ("a cell that does not hold every requested run is "
                          "DROPPED, never averaged over the subset it has; "
                          "run_endpoints.build does this at depth 0/1 via "
                          "tracer_runs and at depth 2 via pair_runs"),
            "measured_at_r": ["pair SNR", "tracer SNR", "naive budget"],
            "replayed_at_r": ["planted separation",
                              "de-attenuation calibration"],
            "_why_split": ("a replay holds the planted truth at the best "
                           "available estimate and scales only the injected "
                           "noise, per run_depth2_snr.snr's doctrine that the "
                           "true steering does not depend on how many runs "
                           "were bought"),
            "reps": args.reps, "n_boot": args.n_boot, "n_draws": N_DRAWS,
            "rng": ("every cell replays from the config seed -- common random "
                    "numbers, so a difference between rows is the run count "
                    "and not the draw"),
        },
        "_thresholds": {"material": MATERIAL, "sharp": SHARP,
                        "pair_snr_gate": PAIR_SNR_GATE,
                        "separation_gate": SEPARATION_GATE,
                        "collapse_truth": COLLAPSE_TRUTH,
                        "additive_truth": ADDITIVE_TRUTH},
        "arms": {},
    }

    for arm in arm_keys:
        slug, label, cells_path = ARMS[arm]
        basis = run_basis(GEN / slug)
        d01 = min(basis.get("depth0", 0), basis.get("depth1", 0))
        d2 = basis.get("depth2", 0)
        if args.committed_basis:
            # The cheapest design and the one the paper reports, and nothing
            # between them. Off the pre-registered grid, by construction.
            cells = sorted({(1, 1)} | ({(d01, d2)} if d01 and d2 else set()))
        else:
            cells = grid_for(d01, d2)
        print(f"\n{'=' * 118}\n{label}  ({slug})")
        print(f"  on disk: depth0 {basis.get('depth0')}  depth1 "
              f"{basis.get('depth1')}  depth2 {basis.get('depth2')}  "
              f"-> {len(cells)} of {len(R_GRID) * len(RP_GRID)} grid cells")
        if not cells:
            print("  no grid cell is fillable on this arm -- skipped")
            out["arms"][arm] = {"_slug": slug, "_label": label, "grid": {},
                               "_skipped": "no fillable grid cell"}
            continue

        # ---- the fixed, full-data objects every cell of this arm reuses ----
        mv = means_and_vars(slug)
        pop_full = {i: v for (_k, i), v in mv[0].items()}
        d1_full, d2_full = mv[1], mv[2]
        _p, _s, _pr, pool1 = build(slug, noise_depths=(1,))
        _p, _s, _pr, pool2 = build(slug, noise_depths=(2,))
        shrink = shrink_factors(slugs=[slug]).get(slug, {})
        zero = zero_signal_singles(slug)
        pop_f, sing_f, pairs_f, _n = build(slug)
        rows_full = observed_rows(pop_f, sing_f, pairs_f, k_of, stem_of, gate)
        rows4_full = [r for r in rows_full
                      if r["k"] >= MIN_K_FOR_DECOMPOSITION]

        def has_signal(r):
            a, b = r["profile_key"].split("|")
            return not (zero.get((a, r["item"]), False)
                        or zero.get((b, r["item"]), False))

        kept_full = [r for r in rows4_full if has_signal(r)]
        headline = headline_cells(pathlib.Path(cells_path))
        print(f"  planted-truth cell set: {len(rows4_full):,} identified "
              f"K>={MIN_K_FOR_DECOMPOSITION}, {len(kept_full):,} with signal "
              f"on both singles")
        print(f"  headline cell set: {len(headline):,}  ({cells_path})")

        replay = ArmReplay(arm, cfg, want_human=False, log=lambda *_a: None)
        replay._all_cells = list(replay.cells)

        print()
        print(f"  {'R':>3} {'Rp':>3} {'n':>6} {'ident':>6} {'pairSNR':>8} "
              f"{'trcrSNR':>8} {'sep':>8} {'gate':>13} "
              f"{'naive':>7} {'naive 95% CI':>18} {'slope':>7} "
              f"{'de-att':>7} {'de-att 95% CI':>18} {'in':>3} {'shared':>7}")
        print("  " + "-" * 118)
        print("  (in = the measured budget lies between the two planted "
              "recoveries, so the de-attenuation")
        print("   inverts the line rather than extrapolating past an endpoint "
              "that was planted)")

        grid_out = {}
        for (r, rp) in cells:
            tag = f"R={r},Rp={rp}"
            pop, sing, pairs, _nz = build(slug, tracer_runs=prefix(r),
                                          pair_runs=prefix(rp))

            # ---- measurements at R generations -------------------------
            # `build` returns the population as {item: mean} and
            # `means_and_vars` keys it ("_pop", item); `snr` reads pop[item], so
            # the restricted means go in as they are and the full-run table
            # supplies the variance.
            pop_in = snr_inputs(pop, pop_full, r)
            pair_snr = snr(snr_inputs(pairs, d2_full, rp), pop_in)
            tracer_snr = snr(snr_inputs(sing, d1_full, r), pop_in)
            # The committed counterfactual, for the reconciliation: full means,
            # only the NOISE term moved to rp. run_depth2_snr computes its
            # `pair_snr_at_one_run` with exactly this call.
            pair_snr_noise_only = snr(d2_full, pop_full, r_override=rp)

            stems, budgets, keys, att = headline_budgets(
                headline, pop, sing, pairs, gate)
            naive = (stem_boot(stems, budgets,
                               np.random.default_rng(cell_seed(seed, f"{tag}:naive")),
                               n=args.n_boot, stat=np.median)
                     if len(budgets) else None)
            rows = observed_rows(pop, sing, pairs, k_of, stem_of, gate)
            rows4 = [x for x in rows if x["k"] >= MIN_K_FOR_DECOMPOSITION]
            unfiltered = (stem_boot(
                [x["stem"] for x in rows4], [x["budget"] for x in rows4],
                np.random.default_rng(cell_seed(seed, f"{tag}:unfiltered")),
                n=args.n_boot, stat=np.median) if len(rows4) >= 30 else None)

            # ---- replays at R generations ------------------------------
            sep = separation_at(kept_full, pool1, pool2, shrink, gate, r, rp,
                                seed)
            entry = {
                "r_depth01": r, "r_depth2": rp,
                "pair_snr": pair_snr,
                "tracer_snr": tracer_snr,
                "pair_snr_noise_only": pair_snr_noise_only,
                "separation": sep,
                "gate_verdict": gate_verdict(
                    pair_snr["snr"], None if sep is None else sep["separation"]),
                "attrition": att,
                "budget_naive": naive,
                "budget_naive_unfiltered_k4": unfiltered,
                "n_cells_identified_k4": len(rows4),
                "calibration": {}, "budget_deattenuated": {},
            }

            for variant in ("exact", "shared"):
                cal = calibrate_at(replay, pop_full, d1_full, d2_full, keys,
                                   r, rp, variant, args.reps, seed)
                entry["calibration"][variant] = cal
                dv = deattenuate(budgets, cal) if len(budgets) else None
                if dv is None:
                    entry["budget_deattenuated"][variant] = None
                    continue
                b = stem_boot(
                    stems, dv,
                    np.random.default_rng(cell_seed(seed, f"{tag}:{variant}")),
                    n=args.n_boot, stat=np.median)
                b["measured_within_calibrated_range"] = within_calibrated_range(
                    float(naive["point"]), cal)
                entry["budget_deattenuated"][variant] = b

            grid_out[tag] = entry

            de = entry["budget_deattenuated"].get("exact")
            sh = entry["budget_deattenuated"].get("shared")
            cal_e = entry["calibration"]["exact"]
            print(f"  {r:>3} {rp:>3} {att['identified']:>6,} "
                  f"{att['identified_share']:>6.1%} "
                  f"{pair_snr['snr']:>8.4f} {tracer_snr['snr']:>8.4f} "
                  f"{(sep['separation'] if sep else float('nan')):>+8.4f} "
                  f"{entry['gate_verdict'].split(' --')[0]:>13} "
                  f"{naive['point']:>7.4f} "
                  f"[{naive['ci'][0]:>7.4f},{naive['ci'][1]:>7.4f}] "
                  f"{cal_e['slope']:>7.4f} "
                  + (f"{de['point']:>7.4f} [{de['ci'][0]:>7.4f},"
                     f"{de['ci'][1]:>7.4f}]" if de else f"{'--':>7} {'--':>18}")
                  + (f" {('in' if de['measured_within_calibrated_range'] else 'OUT'):>3}"
                     if de else f" {'--':>3}")
                  + (f" {sh['point']:>7.4f}" if sh else f" {'--':>7}"))

        # ---- the verdicts --------------------------------------------------
        #
        # The pre-registration crosses R with Rp, so "the R=1 cell" is two
        # cells and not one. The labels are emitted for BOTH, because the rule
        # is "all that fire" and because (1, 1) and (1, 4) answer different
        # questions: one generation everywhere, against one generation of the
        # tracers with the pair left at four. The cheapest cell -- one
        # generation per profile at every depth, which is the design the paper
        # says is not estimable -- is the primary reading.
        top_tag = f"R={cells[-1][0]},Rp={cells[-1][1]}"
        r1_tags = [t for t in (f"R=1,Rp={rp}" for rp in RP_GRID)
                   if t in grid_out]
        verdicts = {}
        for r1_tag in r1_tags:
            for variant in ("exact", "shared"):
                r1 = grid_out[r1_tag]["budget_deattenuated"].get(variant)
                top = grid_out.get(top_tag, {}).get(
                    "budget_deattenuated", {}).get(variant)
                v = item17_verdicts(r1, top)
                v["_cells"] = {"r1": r1_tag, "top_of_grid": top_tag}
                v["_calibration_variant"] = variant
                verdicts[f"{r1_tag}|{variant}"] = v

        naive_gaps = {}
        for r1_tag in r1_tags:
            a = grid_out[r1_tag]["budget_naive"]
            b = grid_out.get(top_tag, {}).get("budget_naive")
            naive_gaps[r1_tag] = (abs(float(a["point"]) - float(b["point"]))
                                  if a and b else None)

        out["arms"][arm] = {
            "_slug": slug, "_label": label, "_cells_csv": cells_path,
            "_run_basis": basis,
            "_grid_cells": [list(c) for c in cells],
            "_reference_cells": {"primary_r1": r1_tags[0] if r1_tags else None,
                                 "all_r1": r1_tags, "top_of_grid": top_tag},
            "_top_of_grid_is_committed_basis": bool(
                cells[-1][0] == basis.get("depth1")
                and cells[-1][1] == basis.get("depth2")),
            "n_headline_cells": len(headline),
            "n_planted_cells": len(kept_full),
            "grid": grid_out,
            "verdicts": verdicts,
            "cheapest_gate_clearing_cell": cheapest_clearing(grid_out),
            "naive_r1_vs_top_of_grid": naive_gaps,
        }

        print()
        for key, v in verdicts.items():
            fired = ", ".join(v["fired"]) if v["fired"] else "none"
            print(f"  VERDICT [{key}]: {fired}")
            for name, d in v.get("evaluated", {}).items():
                print(f"      {'FIRES' if d['fires'] else '     '}  "
                      f"{name:<26} " + "  ".join(
                          (f"{k}=[{d[k][0]:.4f}, {d[k][1]:.4f}]"
                           if k == "ci" else f"{k}={d[k]:.4f}")
                          for k in ("ci", "width", "difference") if k in d))
            for name in v.get("unevaluable", []):
                print(f"      UNEVAL  {name}")
            if v.get("r1_measured_within_calibrated_range") is False:
                print("      NOTE    the measured budget lies OUTSIDE the two "
                      "planted recoveries, so this de-attenuated")
                print("              figure extrapolates past an endpoint that "
                      "was planted rather than inverting between them")
        cheap = out["arms"][arm]["cheapest_gate_clearing_cell"]
        print(f"\n  cheapest grid cell clearing the estimability gate: "
              f"{cheap or 'none'}"
              + (f"   (the committed basis is {top_tag})" if cheap else ""))
        if not out["arms"][arm]["_top_of_grid_is_committed_basis"]:
            print(f"  NOTE: the top of this arm's grid ({top_tag}) is BELOW "
                  f"its committed basis (depth1 {basis.get('depth1')}, depth2 "
                  f"{basis.get('depth2')}): the pre-registered grid has no "
                  f"point at those counts, so the 'expensive' end of this "
                  f"arm's factorial is not the number the paper reports.")

    # ---- reconciliation against the committed pair_snr_at_one_run ---------
    print("\n" + "=" * 118)
    print("RECONCILIATION against the committed `pair_snr_at_one_run`")
    print("  That field is a COUNTERFACTUAL -- it keeps the full-run pair MEAN")
    print("  and divides only the noise term by one -- while this factorial's")
    print("  Rp=1 row is a MEASUREMENT on one generation, whose mean is one")
    print("  run and whose population baseline is also restricted to R. The")
    print("  two are different quantities and the third column is the bridge:")
    print("  the committed call, reproduced here.")
    print("-" * 118)
    print(f"  {'arm':<26} {'committed':>10} {'reproduced':>11} "
          f"{'measured R=1,Rp=1':>18} {'measured R=24,Rp=1':>19}")
    recon = {}
    for arm in arm_keys:
        a = out["arms"].get(arm, {})
        if not a.get("grid"):
            continue
        doc = json.loads(pathlib.Path(GATE_ARTEFACT[arm]).read_text())
        committed = float(doc["pair_snr_at_one_run"]["snr"])
        top_r = a["_grid_cells"][-1][0]
        repro = a["grid"].get("R=1,Rp=1", {}).get(
            "pair_snr_noise_only", {}).get("snr")
        measured_1 = a["grid"].get("R=1,Rp=1", {}).get("pair_snr", {}).get("snr")
        measured_top = a["grid"].get(f"R={top_r},Rp=1", {}).get(
            "pair_snr", {}).get("snr")
        recon[arm] = {
            "_source": GATE_ARTEFACT[arm],
            "committed_pair_snr_at_one_run": committed,
            "reproduced_noise_only_at_rp1": repro,
            "abs_difference": (abs(committed - repro)
                              if repro is not None else None),
            "agrees": (bool(repro is not None and abs(committed - repro) < 1e-9)),
            "measured_r1_rp1": measured_1,
            "measured_top_r_rp1": measured_top,
            "_why_they_differ": (
                "the committed field holds the pair mean at every run and "
                "scales only the noise, and it leaves the population baseline "
                "at its full run count; the measured Rp=1 figure averages one "
                "depth-2 run and restricts the baseline to R, so it is lower"),
        }
        print(f"  {a['_label']:<26} {committed:>10.4f} "
              f"{(repro if repro is not None else float('nan')):>11.4f} "
              f"{(measured_1 if measured_1 is not None else float('nan')):>18.4f} "
              f"{(measured_top if measured_top is not None else float('nan')):>19.4f}")
    out["reconciliation_pair_snr_at_one_run"] = recon
    bad = [k for k, v in recon.items() if not v["agrees"]]
    if bad:
        print(f"\n  DISAGREEMENT on {', '.join(bad)}: the committed call could "
              f"not be reproduced. That is a defect, not a reading.")
    else:
        print("\n  Every arm's committed `pair_snr_at_one_run` is reproduced "
              "exactly by the same call on the same data.")

    out["verdicts_fired"] = sorted({
        lab for a in out["arms"].values()
        for v in a.get("verdicts", {}).values() for lab in v.get("fired", [])})
    print("\n" + "=" * 118)
    print(f"LABELS FIRED anywhere in the factorial: "
          f"{', '.join(out['verdicts_fired']) or 'none'}")
    print("=" * 118)

    out_path.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
