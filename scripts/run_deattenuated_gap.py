#!/usr/bin/env python
"""The de-attenuated budget gap, computed PER CELL and then aggregated.

Follows the ATTENUATED reading of the pre-registration "does the pipeline recover
a budget of 2 from an additive truth?" (docs/PILOT.md, 2026-09-30), which requires
both budgets requoted against their own recovered ceiling.

WHY THIS IS A SEPARATE SCRIPT. run_planted_additive.py reports
`gap_deattenuated` as the difference of the two de-attenuated MEDIANS. This paper
forbids that construction everywhere else -- the gap is computed per cell and then
aggregated, never as a difference of two independently pooled medians -- and a
calibration figure is no excuse to break the rule the headline follows. The
recovery figures in that artefact stand; only its gap field is superseded, and it
is superseded here rather than edited there, because results files are
append-only.

The calibration is linear per side, so de-attenuating a cell is
(budget - intercept) / slope, and the paired difference follows as usual.

--independent-half, ADDED 2026-10-09 for pre-registered item 21(b)
------------------------------------------------------------------
The committed calibration's plant treats the ESTIMATED single-feature vectors as
truth and then hands the fit independently re-noised copies of those same
vectors. Truth and regressor therefore share every bit of estimation error, the
plant is more reliable than any real regressor can be, the measured attenuation
is too small and the de-attenuation under-corrects. `--independent-half` rebuilds
the plant truth from depth-0/1 runs 0-11 and scores it on runs 12-23, so the
truth shares no noise with the basis that scores it.

THE HEADLINE STAYS ON THE COMMITTED BASIS. Each half has half the runs, so every
regressor on this basis is noisier by sqrt(2); moving the headline here would
halve the effective run count behind it. This is a disclosed sensitivity in a new
artefact, and `--independent-half` therefore writes to its own path and cannot
touch results/pilot/planted_additive_paired.json.

Human side unchanged, and this is a limitation rather than a choice: the human
instrument is one sample of respondents and has no run index to split. The gap
moves through the model limb alone.

Without the flag this script is byte-for-byte what it was: the new code path is
never entered, and the bootstrap rng is not touched by it.
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from run_collapse_floor import stem_boot
from run_mixture_baseline import CELLS, CONFIG, MIN_K_FOR_DECOMPOSITION, SLUG

from idcollapse.provenance import bases_for

PLANTED = pathlib.Path("results/pilot/planted_additive.json")
BASIS = "depth0"

DEFAULT_OUT = "results/pilot/planted_additive_paired.json"
INDEP_OUT = "results/pilot/planted_additive_paired_indep.json"
NESTED_OUT = "results/pilot/planted_additive_paired_nested.json"
# The refitted HUMAN calibration, from the nested plant pre-registered on
# 2026-10-23. Read, never recomputed here: this script de-attenuates per cell and
# aggregates, and the line it inverts is somebody else's measurement.
NESTED_HUMAN = pathlib.Path("results/pilot/planted_additive_nested.json")

# Pre-registered, item 21(b): how far the de-attenuated gap may move before the
# committed plant's reliability is called overstated. 0.25 is the width of the
# committed gap interval, so the comparison is against this paper's own
# resolution rather than against a threshold invented for the check.
GAP_MOVEMENT_GATE = 0.25
# Which runs build the plant and which score it. Disjoint, leading and trailing
# halves of the 24 depth-0/1 runs, asserted disjoint in
# run_planted_additive.independent_half_means rather than assumed.
BUILD_RUNS = tuple(range(0, 12))
SCORE_RUNS = tuple(range(12, 24))


def independent_half_calibration(cfg, reps, log=print):
    """The model limb of the de-attenuation, on a plant that shares no noise
    with the basis that scores it.

    Returns (calibration, detail): the {"slope", "intercept"} line and the two
    planted points it was built from. Same two planted truths as the committed
    calibration -- (1, 0) and (1, 1) -- and the same arithmetic, via
    `run_planted_additive.two_point_calibration`, so the only thing that differs
    between the two bases is the plant's reliability.

    The replay rng is seeded from the config seed exactly as
    run_planted_additive.py seeds its own, so the two calibrations differ in
    basis and not in seed.
    """
    from run_planted_additive import (PLANTS_BY_TRUTH, build_plant_setup,
                                      independent_half_means,
                                      independent_plant_fits,
                                      two_point_calibration)

    setup, _pop0, _popm = build_plant_setup(cfg, SLUG, want_human=False, log=log)
    halves = independent_half_means(SLUG, BUILD_RUNS, SCORE_RUNS)
    (pop_b, sing_b), (pop_s, sing_s) = halves
    log(f"  plant-truth basis  runs {BUILD_RUNS[0]}-{BUILD_RUNS[-1]}: "
        f"{len(pop_b)} population, {len(sing_b):,} single")
    log(f"  scoring basis      runs {SCORE_RUNS[0]}-{SCORE_RUNS[-1]}: "
        f"{len(pop_s)} population, {len(sing_s):,} single")

    plant_rng = np.random.default_rng(cfg["seed"])
    detail = {}
    for name, truth in (("collapse", 1.0), ("additive", 2.0)):
        plant = PLANTS_BY_TRUTH[truth]
        stems, vals, clip = independent_plant_fits(setup, halves, plant,
                                                   reps, plant_rng)
        point = float(np.median(vals)) if vals else float("nan")
        detail[name] = {"planted_budget": truth,
                        "planted_alpha": plant[0], "planted_beta": plant[1],
                        "recovered": point, "bias": point - truth,
                        "n_fits": len(vals), "n_stems": len(set(stems)),
                        "clip_rate": clip}
        log(f"  {name:<9} truth {truth:.1f} -> {point:.4f}   "
            f"bias {point - truth:+.4f}   n {len(vals):,}  clip {clip:.1%}")
    line = two_point_calibration(detail["collapse"]["recovered"],
                                 detail["additive"]["recovered"])
    return line, detail


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=DEFAULT_OUT)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--independent-half", action="store_true",
                    help="item 21(b): rebuild the MODEL plant truth from "
                         "depth-0/1 runs 0-11 and score it on runs 12-23, so "
                         "the plant shares no noise with its scoring basis. "
                         "A disclosed sensitivity; writes its own artefact.")
    ap.add_argument("--reps", type=int, default=25,
                    help="passes of the cell set per plant on the "
                         "independent-half basis; 25 is what the committed "
                         "calibration used")
    ap.add_argument("--human-nested", action="store_true",
                    help="the registered outcome 2 of the 2026-10-23 nested "
                         "human plant: invert the HUMAN limb through the "
                         "refitted line in "
                         "results/pilot/planted_additive_nested.json, so the "
                         "human point, the paired gap and both intervals are "
                         "computed on a plant whose single-feature draws share "
                         "the intersection's error as the survey sample does. "
                         "Writes its own artefact.")
    args = ap.parse_args()

    cfg = yaml.safe_load(CONFIG.read_text())
    rng = np.random.default_rng(cfg["seed"])
    cal = json.loads(PLANTED.read_text())["results"][BASIS]["calibration"]
    committed_cal = {k: dict(v) for k, v in cal.items() if k in ("model", "human")}
    indep = None

    print("=" * 74)
    print("DE-ATTENUATED GAP -- per cell, then aggregated")
    print("=" * 74)

    if args.independent_half and args.human_nested:
        raise SystemExit("the two sensitivities move different limbs and "
                         "crossing them would report a gap no basis in the "
                         "paper describes; run them separately")
    if args.human_nested:
        if args.out == DEFAULT_OUT:
            args.out = NESTED_OUT
        nested = json.loads(NESTED_HUMAN.read_text())
        line = nested["legs"]["nested"]["deattenuated"]
        print("  the 2026-10-23 refit: NESTED human plant")
        print("    the committed human plant draws an intersection and its "
              "singles independently;")
        print("    the survey's singles CONTAIN the intersection, so here they "
              "share its error.")
        cal = {"model": {**committed_cal["model"],
                         "_basis": ("UNCHANGED: generations are not nested, so "
                                    "the model plant has nothing to refit")},
               "human": {"slope": line["slope"], "intercept": line["intercept"],
                         "measured": committed_cal["human"]["measured"],
                         "_basis": (f"{NESTED_HUMAN}, legs/nested: the two-point "
                                    f"line from a plant whose single-feature "
                                    f"draws share the intersection draw's error "
                                    f"at the weight their effective samples "
                                    f"give"),
                         "_points": {k: nested["legs"]["nested"][k]
                                     for k in ("collapse", "additive")}}}
        print()
    if args.independent_half:
        if args.out == DEFAULT_OUT:
            args.out = INDEP_OUT
        print("  item 21(b): INDEPENDENT-HALF plant, model side")
        print("    the committed plant re-noises the vectors it built its own "
              "truth from;")
        print("    here the truth is built on runs "
              f"{BUILD_RUNS[0]}-{BUILD_RUNS[-1]} and scored on runs "
              f"{SCORE_RUNS[0]}-{SCORE_RUNS[-1]}.")
        line, indep = independent_half_calibration(cfg, args.reps)
        cal = {"model": {**line,
                         "_basis": (f"plant truth on depth-0/1 runs "
                                    f"{BUILD_RUNS[0]}-{BUILD_RUNS[-1]}, scored "
                                    f"on runs {SCORE_RUNS[0]}-"
                                    f"{SCORE_RUNS[-1]}"),
                         "_points": indep},
               "human": {**committed_cal["human"],
                         "_basis": ("UNCHANGED: the human instrument is one "
                                    "sample of respondents and has no run "
                                    "index to split")}}
        print()
    for side in ("model", "human"):
        c = cal[side]
        print(f"  {side:<6} recovered = {c['slope']:.4f} * truth "
              f"{c['intercept']:+.4f}")

    def invert(v, side):
        c = cal[side]
        return (v - c["intercept"]) / c["slope"]

    stems, m_raw, h_raw, m_true, h_true = [], [], [], [], []
    for r in csv.DictReader(open(CELLS)):
        if r["insert_defect_item"] != "0" or int(r["k"]) < MIN_K_FOR_DECOMPOSITION:
            continue
        mb, hb = float(r["model_budget"]), float(r["human_budget"])
        stems.append(r["stem"])
        m_raw.append(mb)
        h_raw.append(hb)
        m_true.append(invert(mb, "model"))
        h_true.append(invert(hb, "human"))
    print(f"\n  cells: {len(stems):,}")

    m_raw, h_raw = np.array(m_raw), np.array(h_raw)
    m_true, h_true = np.array(m_true), np.array(h_true)

    def med(v):
        return stem_boot(stems, v, rng, n=args.n_boot, stat=np.median)

    out = {
        "_preregistered": ("docs/PILOT.md, 'does the pipeline recover a budget "
                           "of 2 from an additive truth?' (2026-09-30), the "
                           "ATTENUATED reading"),
        "_supersedes": ("results/pilot/planted_additive.json "
                        "results/depth0/calibration/gap_deattenuated, which is a "
                        "difference of medians; this is per cell then aggregated"),
        "_basis": BASIS,
        "_calibration": cal,
        "_n_cells": len(stems),
    }
    rows = (("model budget", m_raw, m_true, "model_budget"),
            ("human budget", h_raw, h_true, "human_budget"))
    print("\n  %-16s %-26s %s" % ("", "measured", "de-attenuated"))
    for label, raw, true, field in rows:
        gr, gt = med(raw), med(true)
        print("  %-16s %.3f [%.3f, %.3f]      %.3f [%.3f, %.3f]"
              % (label, gr["point"], gr["ci"][0], gr["ci"][1],
                 gt["point"], gt["ci"][0], gt["ci"][1]))
        out[field] = {"measured": gr, "deattenuated": gt}

    gap_raw, gap_true = med(h_raw - m_raw), med(h_true - m_true)
    print("  %-16s %.3f [%.3f, %.3f]      %.3f [%.3f, %.3f]"
          % ("gap", gap_raw["point"], gap_raw["ci"][0], gap_raw["ci"][1],
             gap_true["point"], gap_true["ci"][0], gap_true["ci"][1]))
    out["gap"] = {"measured": gap_raw, "deattenuated": gap_true}
    out["gap_in_mdes_deattenuated"] = (abs(gap_true["point"]) / gap_true["mde"]
                                       if gap_true.get("mde") else None)
    print(f"\n  de-attenuated gap is "
          f"{out['gap_in_mdes_deattenuated']:.1f} x its own MDE")

    # ---- the 2026-10-23 refit's registered reading -----------------------
    if args.human_nested:
        committed = json.loads(pathlib.Path(DEFAULT_OUT).read_text())
        base_gap = committed["gap"]["deattenuated"]
        base_human = committed["human_budget"]["deattenuated"]
        human_true = out["human_budget"]["deattenuated"]
        threshold = abs(json.loads(PLANTED.read_text())["results"][BASIS]
                        ["verdict"]["differential_attenuation"])
        moved_human = human_true["point"] - base_human["point"]
        moved_gap = gap_true["point"] - base_gap["point"]
        out["_preregistered"] = ("docs/PILOT.md, 'refitting the human plant "
                                 "with nested draws' (2026-10-23), the "
                                 "registered outcome 2")
        out["_prompted_by"] = ("docs/reviews/2026-10-23-reviewer-answers.md, "
                               "the answer to Q2")
        out["_basis"] = f"{BASIS}/human-nested"
        out["_arm"] = SLUG
        out["_run_basis"] = bases_for("results/gen", [SLUG])
        out["_model_side_note"] = (
            "The model limb is the committed one. Generations are not nested, "
            "so the model plant has nothing to refit, and the registration "
            "says any movement in the model limb means this run touched "
            "something it should not have.")
        out["human_nested"] = {
            "committed_human_deattenuated": base_human,
            "nested_human_deattenuated": human_true,
            "human_movement": moved_human,
            "predicted_direction": "down",
            "_prediction": ("pre-registered BEFORE the refit: an "
                            "intersection's respondents are a share of each "
                            "single's, so the deployed pipeline's regressors "
                            "carry part of the regressand's error, that "
                            "covariance inflates the coefficients, the real "
                            "pipeline recovers a planted two HIGHER than the "
                            "independent plant does, and the measurement "
                            "inverted against a higher anchor returns LESS"),
            "direction_as_predicted": bool(moved_human < 0),
            "committed_gap_deattenuated": base_gap,
            "nested_gap_deattenuated": gap_true,
            "gap_movement": moved_gap,
            "threshold": threshold,
            "_threshold_is": ("the differential attenuation the paired "
                              "comparison rests on. The registration says a "
                              "human move larger than this is what requires "
                              "this recomputation, and this artefact IS that "
                              "recomputation"),
            "human_move_exceeds_the_threshold": bool(abs(moved_human) > threshold),
            "measured_scale_untouched": {
                "human_measured": out["human_budget"]["measured"]["point"],
                "model_measured": out["model_budget"]["measured"]["point"],
                "gap_measured": gap_raw["point"],
                "_why": ("the measured scale inverts no calibration, so these "
                         "must equal the committed artefact's to the last "
                         "decimal. Asserted below rather than hoped for"),
            },
        }
        for field, got in (("human_budget", out["human_budget"]["measured"]),
                           ("model_budget", out["model_budget"]["measured"]),
                           ("gap", gap_raw)):
            want = committed[field]["measured"]
            if abs(want["point"] - got["point"]) > 1e-12:
                raise SystemExit(
                    f"the measured {field} moved from {want['point']!r} to "
                    f"{got['point']!r}. The measured scale inverts no "
                    f"calibration and cannot move; outcome 4 of the "
                    f"registration says this run touched something it should "
                    f"not have")
        if abs(out["model_budget"]["deattenuated"]["point"]
               - committed["model_budget"]["deattenuated"]["point"]) > 1e-12:
            raise SystemExit("the model limb moved; generations are not nested "
                             "and the model plant was not refit")
        print()
        print("  the registered reading:")
        print(f"    human   committed {base_human['point']:.4f} "
              f"[{base_human['ci'][0]:.4f}, {base_human['ci'][1]:.4f}]"
              f"  ->  nested {human_true['point']:.4f} "
              f"[{human_true['ci'][0]:.4f}, {human_true['ci'][1]:.4f}]"
              f"   ({moved_human:+.4f})")
        print(f"    gap     committed {base_gap['point']:.4f} "
              f"[{base_gap['ci'][0]:.4f}, {base_gap['ci'][1]:.4f}]"
              f"  ->  nested {gap_true['point']:.4f} "
              f"[{gap_true['ci'][0]:.4f}, {gap_true['ci'][1]:.4f}]"
              f"   ({moved_gap:+.4f})")
        print(f"    direction as predicted: {moved_human < 0}"
              f"   move over threshold {threshold:.4f}: "
              f"{abs(moved_human) > threshold}")

    # ---- item 21(b): the pre-registered reading --------------------------
    if args.independent_half:
        committed = json.loads(pathlib.Path(DEFAULT_OUT).read_text())
        base_gap = committed["gap"]["deattenuated"]
        moved = gap_true["point"] - base_gap["point"]
        # Pre-registered BEFORE the run: treating noisy vectors as truth makes
        # the plant look more reliable than it is, so the measured attenuation
        # is too small, so the de-attenuation under-corrects -- and the
        # committed gap is biased UPWARD, towards this paper's own conclusion.
        # Removing the shared noise should therefore push the gap DOWN, and a
        # negative movement is the predicted direction.
        verdict = ("PLANT RELIABILITY OVERSTATED"
                   if abs(moved) > GAP_MOVEMENT_GATE else "WITHIN TOLERANCE")
        out["_preregistered"] = ("docs/PILOT.md, 'Item 21 -- calibration "
                                 "linearity, and plant reliability' "
                                 "(2026-10-09), limb (b)")
        out["_prompted_by"] = ("docs/reviews/2026-10-09-external-review.md, "
                               "weakness 6")
        out["_basis"] = f"{BASIS}/independent-half"
        out["_arm"] = SLUG
        out["_run_basis"] = bases_for("results/gen", [SLUG])
        out["_reps"] = args.reps
        out["_runs"] = {"plant_truth": list(BUILD_RUNS),
                        "scoring": list(SCORE_RUNS),
                        "disjoint": True}
        out["_headline_note"] = (
            "A DISCLOSED SENSITIVITY, NOT THE HEADLINE. The committed basis "
            "stays in results/pilot/planted_additive_paired.json: each half "
            "here has half the runs, so switching the headline onto this basis "
            "would halve the effective run count behind it.")
        out["_human_side_note"] = (
            "The human limb of the calibration is the committed one. The human "
            "instrument is one sample of respondents and has no run index to "
            "split, so the gap moves through the model limb alone.")
        out["independent_half"] = {
            "committed_gap_deattenuated": base_gap,
            "independent_gap_deattenuated": gap_true,
            "gap_movement": moved,
            "gate": GAP_MOVEMENT_GATE,
            "predicted_direction": "down",
            "_prediction": ("pre-registered: treating noisy vectors as truth "
                            "biases the de-attenuated gap UPWARD, towards our "
                            "own conclusion, so removing the shared noise "
                            "should move it DOWN"),
            "direction_as_predicted": bool(moved < 0),
            "_brackets_rather_than_replaces": (
                "The two bases err in OPPOSITE directions and neither is the "
                "deployed pipeline. The committed plant's regressor differs "
                "from its own truth by one 24-run noise draw, which is the "
                "real pipeline's error -- but the truth is that same estimate, "
                "so the shared term makes the plant too reliable and the "
                "correction too small. Here truth and regressor are two "
                "independent 12-run means, so they differ by sqrt(2) times a "
                "12-run noise -- TWICE the deployed pipeline's error -- and "
                "the correction is correspondingly too large. The honest "
                "reading is a bracket: the committed gap under-corrects, this "
                "one over-corrects, and the pre-registered question is only "
                "whether the bracket is wider than the 0.25 the paper can "
                "resolve."),
            "model_calibration_committed": committed_cal["model"],
            "model_calibration_independent": {k: v for k, v in cal["model"].items()
                                              if not k.startswith("_")},
            "model_plant_points": indep,
            "verdict": verdict,
        }
        print()
        print("  item 21(b) reading:")
        print(f"    committed basis        gap {base_gap['point']:.4f} "
              f"[{base_gap['ci'][0]:.4f}, {base_gap['ci'][1]:.4f}]")
        print(f"    independent-half basis gap {gap_true['point']:.4f} "
              f"[{gap_true['ci'][0]:.4f}, {gap_true['ci'][1]:.4f}]")
        print(f"    movement {moved:+.4f} against gate {GAP_MOVEMENT_GATE} -> "
              f"{verdict}")
        print(f"    direction: predicted DOWN, observed "
              f"{'DOWN' if moved < 0 else 'UP'} -> "
              f"{'AS PREDICTED' if moved < 0 else 'AGAINST THE PREDICTION'}")
        print("    the two bases bracket rather than replace each other: the "
              "committed plant")
        print("    under-corrects (shared noise), this one over-corrects (two "
              "12-run means")
        print("    differ by twice the deployed pipeline's error). See "
              "_brackets_rather_than_replaces.")

    p = pathlib.Path(args.out)
    if p.exists():
        print(f"\n  REFUSING to overwrite {p} -- results are append-only")
        return 1
    p.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"\nwrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
