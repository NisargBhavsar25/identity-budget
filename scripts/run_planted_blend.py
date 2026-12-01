#!/usr/bin/env python
"""Can a blend be told from a collapse? Plant both and see.

PRE-REGISTERED in docs/PILOT.md, "can a blend be told from a collapse?"
(2026-10-06), including the secondary shared-baseline variant. Concern 1 and
question 2 of docs/reviews/2026-10-06-external-review.md.

WHY THE EXISTING PLANT DOES NOT COVER THIS. run_planted_additive.py plants the
budget-1 truth as `pm + sA + 0`. That is pure collapse. A blend -- both features
kept at half strength, alpha = beta = 0.5 -- has the SAME budget of one and the
opposite mechanism, and it has never been planted anywhere in this pipeline. The
paper reports the sum and then says the arms "discard" a feature, which is a claim
about the split.

WHY THE MEASURED NUMBER DOES NOT SETTLE IT. Median |alpha - beta| on real cells is
large, which looks like collapse. But the regressors are near-parallel -- that is
why there is a collinearity gate -- and errors-in-variables on a near-collinear
basis throws the two coefficients apart in opposite directions while PRESERVING
their sum. A genuine blend could therefore return a large |alpha - beta| for no
reason but noise. That is the mechanism this script exists to measure.

TWO DIFFERENCES FROM THE 2026-09-30 SCRIPT, both conservative:
  * noise is scaled by each CELL's own run count, not by the arm's maximum. That
    is defect 13 fixed rather than inherited, and it matters: Mistral B's depth-2
    run counts run from 2 to 12, so the maximum overstates the precision of most
    cells. More noise makes separation harder to reach.
  * the statistic is |alpha - beta|, absolute, because a real cell's feature order
    is arbitrary while the plant always keeps A. The absolute value pushes the
    blend's noise-only distribution away from zero, which again makes separation
    harder.

Append-only: writes to --out, never mutates an existing artefact.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from planted_replay import (ARMS, ArmReplay, observed, observed_human,
                            summarise)

from idcollapse.provenance import bases_for
from run_mixture_baseline import CONFIG

# Where each arm's artefact lands. The arm table itself lives in planted_replay,
# because run_asymmetry_grid.py reads the same arms and a second copy would drift.
# 2026-11-26: both Gemma chat arms are rerun and stand in (docs/PILOT.md,
# RESULT G); run_planted_blend_nested.py reads these as the artefacts it refits.
OUT = {"gemma_c": "results/pilot/planted_blend_gemma_c_rerun.json",
       "gemma_b": "results/pilot/planted_blend_gemma_b.json",
       "mistral_b": "results/pilot/planted_blend_mistral_b.json",
       "gemma27_c": "results/pilot/planted_blend_gemma27_c_rerun.json"}

# (alpha, beta) planted. The budget-1 pair is the whole point: collapse and blend
# are indistinguishable in the sum and opposite in the split.
PLANTS = {"additive": (1.0, 1.0), "collapse": (1.0, 0.0), "blend": (0.5, 0.5)}
PLANTED_ABSDIFF = {n: abs(a - b) for n, (a, b) in PLANTS.items()}
PLANTED_BUDGET = {n: a + b for n, (a, b) in PLANTS.items()}

# Pre-registered, and deliberately the magnitude and the no-partial-credit rule of
# run_depth2_snr.SEPARATION_GATE rather than a threshold invented for this check.
SEPARATION_GATE = 0.10
# run_planted_additive.TIGHT, reused: the budget tolerance that decides whether the
# shared-baseline variant forces the de-attenuation calibration to be recomputed.
BUDGET_TOLERANCE = 0.15


def _inside(value, ci):
    return bool(ci[0] <= value <= ci[1])


def _disjoint(a, b):
    return bool(a[1] < b[0] or b[1] < a[0])


def gate_a(collapse, blend):
    """SEPARABLE iff the gap reaches the gate AND the intervals do not overlap."""
    gap = collapse["absdiff"]["point"] - blend["absdiff"]["point"]
    disjoint = _disjoint(collapse["absdiff"]["ci"], blend["absdiff"]["ci"])
    return {
        "gap": gap, "gate": SEPARATION_GATE, "intervals_disjoint": disjoint,
        "separable": bool(gap >= SEPARATION_GATE and disjoint),
        "collapse_ci": collapse["absdiff"]["ci"], "blend_ci": blend["absdiff"]["ci"],
    }


def gate_b(obs, collapse, blend):
    """Which planted mechanism the measured statistic is consistent with."""
    d = obs["absdiff"]["point"]
    cci, bci = collapse["absdiff"]["ci"], blend["absdiff"]["ci"]
    in_c, in_b = _inside(d, cci), _inside(d, bci)
    if in_c and not in_b:
        name = "COLLAPSE"
    elif d > cci[1]:
        name = "BEYOND COLLAPSE"
    elif in_b and not in_c:
        name = "BLEND"
    else:
        name = "INDETERMINATE"
    return {"name": name, "observed": d, "collapse_ci": cci, "blend_ci": bci,
            "inside_collapse": in_c, "inside_blend": in_b}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=sorted(ARMS), default="gemma_c")
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--reps", type=int, default=20)
    ap.add_argument("--no-human", action="store_true",
                    help="skip the human control, which needs the raw .sav")
    args = ap.parse_args()

    slug, label, cells_path = ARMS[args.arm]
    out_path = pathlib.Path(args.out or OUT[args.arm])

    cfg = yaml.safe_load(CONFIG.read_text())
    rng = np.random.default_rng(cfg["seed"])

    print("=" * 74)
    print(f"PLANTED BLEND -- can a blend be told from a collapse? {label}")
    print("=" * 74)

    arm = ArmReplay(args.arm, cfg, want_human=not args.no_human)
    cells, sides = arm.cells, arm.sides

    def replay(side, plant, variant):
        """One plant's aggregate statistics. The loop lives in planted_replay."""
        a_true, b_true = PLANTS[plant]
        stems, al, be, clip = arm.fits(side, a_true, b_true, variant,
                                       args.reps, rng)
        if not al:
            return None
        g = summarise(stems, al, be, rng, args.n_boot)
        g.update({
            "planted_budget": PLANTED_BUDGET[plant],
            "planted_absdiff": PLANTED_ABSDIFF[plant],
            "n_fits": g.pop("n_cells"),
            "clip_rate": clip,
            # dropped before serialising; the falsification number needs the
            # whole distribution, not its median
            "absdiff_values": np.abs(np.asarray(al, float)
                                     - np.asarray(be, float)),
        })
        return g

    obs = {"model": observed(cells, rng, args.n_boot)}
    if "human" in sides:
        obs["human"] = observed_human(cells, rng, args.n_boot)
        if obs["human"]:
            print(f"  MEASURED human: median |a-b| "
                  f"{obs['human']['absdiff']['point']:.4f}   median budget "
                  f"{obs['human']['budget']['point']:.4f}   on "
                  f"{obs['human']['n_cells']:,} cells")
    print(f"\n  MEASURED (committed CSV): median |a-b| "
          f"{obs['model']['absdiff']['point']:.4f} "
          f"{np.round(obs['model']['absdiff']['ci'], 4).tolist()}   "
          f"median budget {obs['model']['budget']['point']:.4f}   "
          f"dominant share {obs['model']['dominant_share']:.4f}")

    out = {
        "_preregistered": ("docs/PILOT.md, 'can a blend be told from a "
                           "collapse?' (2026-10-06)"),
        "_prompted_by": ("docs/reviews/2026-10-06-external-review.md, concern 1 "
                         "and question 2"),
        "_arm": slug, "_arm_label": label, "_cells": cells_path,
        # Declared, not inferred: an artefact cannot notice that new generations
        # arrived, it can only record what it saw. check_run_basis.py compares this
        # against results/gen and fails the build when the data underneath has moved.
        "_run_basis": bases_for("results/gen", [slug]),
        "_reps": args.reps, "_n_cells": len(cells),
        "_noise_scaling": ("each cell's own run count, not the arm's maximum "
                           "(defect 13 fixed rather than inherited)"),
        "_statistic": ("median |alpha - beta|, absolute because a real cell's "
                       "feature order is arbitrary while the plant always keeps A"),
        "_gates": {"separation": SEPARATION_GATE,
                   "budget_tolerance": BUDGET_TOLERANCE},
        "_plants": {n: {"alpha": a, "beta": b} for n, (a, b) in PLANTS.items()},
        "observed": {},
        "plants": {},
        "verdict": {},
    }

    for variant in ("exact", "shared"):
        print(f"\n  --- variant: {variant} baseline "
              f"{'(inherited replay)' if variant == 'exact' else '(the real pipeline)'}")
        for plant in PLANTS:
            for side in sides:
                g = replay(side, plant, variant)
                if g is None:
                    continue
                out["plants"].setdefault(variant, {}).setdefault(
                    plant, {})[side] = g
                print(f"    {plant:<9} {side:<6} budget "
                      f"{g['planted_budget']:.1f} -> {g['budget']['point']:.4f}"
                      f"   |a-b| {g['planted_absdiff']:.1f} -> "
                      f"{g['absdiff']['point']:.4f} "
                      f"{np.round(g['absdiff']['ci'], 4).tolist()}"
                      f"   dom {g['dominant_share']:.3f}"
                      f"   neg {g['negative_coefficient_share']:.1%}"
                      f"   n {g['n_fits']:,}  clip {g['clip_rate']:.1%}")

    # ---- the pre-registered readings -------------------------------------
    print()
    for variant in ("exact", "shared"):
        v = out["plants"].get(variant, {})
        for side in sides:
            col, bl = v.get("collapse", {}).get(side), v.get("blend", {}).get(side)
            add = v.get("additive", {}).get(side)
            if not (col and bl):
                continue
            o = obs.get(side)
            if o is None:
                continue
            A = gate_a(col, bl)
            B = gate_b(o, col, bl) if A["separable"] else {
                "name": "NOT SEPARABLE",
                "observed": o["absdiff"]["point"]}
            # the falsification number: how often noise alone, on a truth that
            # keeps both features equally, reaches the lopsidedness we observe
            p_blend = float(np.mean(bl["absdiff_values"]
                                   >= o["absdiff"]["point"]))
            rec = {"gate_a": A, "gate_b": B, "p_blend_reaches_observed": p_blend,
                   "observed_absdiff": o["absdiff"]["point"],
                   "observed_absdiff_ci": o["absdiff"]["ci"],
                   # what BEYOND COLLAPSE means concretely: a coefficient of the
                   # wrong sign, which is a feature opposed and not merely dropped
                   "negative_coefficient_share": {
                       "observed": o["negative_coefficient_share"],
                       "collapse_plant": col["negative_coefficient_share"],
                       "blend_plant": bl["negative_coefficient_share"]},
                   "dominant_share": {
                       "observed": o["dominant_share"],
                       "collapse_plant": col["dominant_share"],
                       "blend_plant": bl["dominant_share"]}}
            if add:
                rec["budget_recovery"] = {
                    "additive": add["budget"]["point"],
                    "collapse": col["budget"]["point"],
                    "blend": bl["budget"]["point"]}
            out["verdict"].setdefault(variant, {})[side] = rec
            print(f"  {variant:<7} {side:<6} gap {A['gap']:+.4f} "
                  f"(gate {SEPARATION_GATE}), disjoint {A['intervals_disjoint']}"
                  f" -> {'SEPARABLE' if A['separable'] else 'NOT SEPARABLE'}"
                  f"   mechanism {B['name']}"
                  f"   P(blend reaches {o['absdiff']['point']:.3f}) = {p_blend:.1%}")

    # ---- the two-point budget calibration, per variant -------------------
    #
    # run_planted_additive.py already inverts (1, collapse) and (2, additive) to
    # map a measured budget back to the truth behind it. Doing it per VARIANT is
    # what turns question 2 from "the shift is within tolerance" into a direction
    # on the headline: if sharing baseline noise attenuates further, the committed
    # de-attenuated gap is conservative, and if it attenuates less the committed
    # gap is optimistic. One of those is a problem and the other is not.
    #
    # The measured budget is read from each side's OWN observed median rather than
    # typed in. run_planted_additive.py has it as MEASURED = {"model": 0.9212,
    # "human": 1.7433}: a measured fact hardcoded, which is this repository's most
    # common defect class and would silently misprice any other arm.
    for variant in ("exact", "shared"):
        v = out["plants"].get(variant, {})
        cal = {}
        for side in sides:
            add = v.get("additive", {}).get(side)
            col = v.get("collapse", {}).get(side)
            o = obs.get(side)
            if not (add and col and o):
                continue
            slope = add["budget"]["point"] - col["budget"]["point"]
            if abs(slope) < 1e-9:
                continue
            icept = col["budget"]["point"] - slope * PLANTED_BUDGET["collapse"]
            measured = o["budget"]["point"]
            cal[side] = {"slope": slope, "intercept": icept,
                         "measured": measured,
                         "deattenuated": (measured - icept) / slope}
        if len(cal) == 2:
            cal["gap_measured"] = (cal["human"]["measured"]
                                   - cal["model"]["measured"])
            cal["gap_deattenuated"] = (cal["human"]["deattenuated"]
                                       - cal["model"]["deattenuated"])
        out.setdefault("calibration", {})[variant] = cal
        if len(cal) == 2:
            print(f"\n  {variant} two-point budget calibration:")
            for side in sides:
                c = cal[side]
                print(f"    {side:<6} measured {c['measured']:.4f} -> true "
                      f"{c['deattenuated']:.4f}   (slope {c['slope']:.4f})")
            print(f"    gap    {cal['gap_measured']:.4f} -> "
                  f"{cal['gap_deattenuated']:.4f}")
    e = out.get("calibration", {}).get("exact", {})
    s = out.get("calibration", {}).get("shared", {})
    if "gap_deattenuated" in e and "gap_deattenuated" in s:
        shift = s["gap_deattenuated"] - e["gap_deattenuated"]
        out["calibration"]["gap_shift_shared_minus_exact"] = shift
        out["calibration"]["shared_is_conservative"] = bool(shift > 0)
        print(f"\n  de-attenuated gap, shared minus exact: {shift:+.4f} -> the "
              f"inherited replay is "
              f"{'CONSERVATIVE' if shift > 0 else 'OPTIMISTIC'}")

    # does the faithful variant move the budget recovery enough to force the
    # de-attenuation calibration to be recomputed? pre-registered at TIGHT.
    moved = {}
    for plant in PLANTS:
        for side in sides:
            e = out["plants"].get("exact", {}).get(plant, {}).get(side)
            s = out["plants"].get("shared", {}).get(plant, {}).get(side)
            if e and s:
                moved[f"{plant}/{side}"] = s["budget"]["point"] - e["budget"]["point"]
    if moved:
        worst = max(abs(v) for v in moved.values())
        out["verdict"]["budget_shift_shared_minus_exact"] = {
            "by_plant": moved, "worst_abs": worst,
            "tolerance": BUDGET_TOLERANCE,
            "forces_recalibration": bool(worst > BUDGET_TOLERANCE)}
        print(f"\n  budget shift, shared minus exact: worst |{worst:.4f}| against "
              f"tolerance {BUDGET_TOLERANCE} -> "
              f"{'RECALIBRATE' if worst > BUDGET_TOLERANCE else 'within tolerance'}")

    out["observed"] = {k: v for k, v in obs.items() if v}
    for variant in out["plants"].values():
        for plant in variant.values():
            for g in plant.values():
                g.pop("absdiff_values", None)

    if out_path.exists():
        print(f"\n  REFUSING to overwrite {out_path} -- results are append-only")
        return 1
    out_path.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
