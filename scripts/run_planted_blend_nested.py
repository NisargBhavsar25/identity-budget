#!/usr/bin/env python
"""Refit the blend artefact's human calibration with nested draws, per arm.

Run:  uv run python scripts/run_planted_blend_nested.py --arm gemma_b
      (no tokens, no GPU; about three minutes an arm)

PRE-REGISTERED in docs/PILOT.md, "the two plants the first refit left standing"
(2026-10-23, night), written before `planted_replay.py` carried the
construction. It continues the refit registered under "refitting the human
plant with nested draws", whose result block closes by naming the two plants
that still draw a survey intersection and its single-feature cells
independently. This is the first of them.

WHY THIS PLANT MATTERS. `run_stacked_eiv.inherited` reads
`planted_blend{,_gemma_b,_mistral_b}.json`'s human two-point calibration for
every arm but the primary one, so this is what the headline table's
de-attenuated column prints on the Gemma B and Mistral B rows. The primary arm
moved to the refitted headline plant on 2026-10-23; these two did not, and a
table whose cells sit on two plants is the mixed-basis defect this project's own
move rule forbids.

WHY IT IS A SEPARATE SCRIPT AND NOT A FLAG. `run_planted_blend.py` consumes ONE
generator across both sides, three plants and two variants, in that nesting.
Nesting takes an extra complement draw per single, so a flag on that script
would shift every model replay that follows a human one and the model limb
would move as a side effect of a human refit. The model limb has no nesting to
refit, so the right structure is this: the human legs are replayed here on their
own streams, the model limb is READ from the committed artefact, and both are
checked against it rather than trusted.

WHAT IS CHECKED BEFORE ANYTHING IS REPORTED, each at zero tolerance:
  * the committed human anchors reproduce, by replaying the committed stream in
    the committed order, which is also the test that this script is looking at
    the same artefact it claims to refit;
  * the measured human and model budgets reproduce. They are the real sample
    and no plant touches them;
  * the committed model de-attenuated point, which the gap is formed against,
    is the committed one and is not recomputed here at all.

THE COMPARISON IS PAIRED. The nested leg against the committed anchors would
confound the nesting with the draw stream, so the independent plant is re-run
here from this script's own seed and the nested-minus-independent difference on
one stream is the estimate of the nesting.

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

from planted_replay import ARMS, ArmReplay, observed, observed_human, summarise
from run_planted_additive import PlantSetup
from run_planted_additive_nested import weight_diagnostics
from run_planted_blend import OUT as COMMITTED_OUT
from run_planted_blend import PLANTED_BUDGET, PLANTS

from idcollapse.provenance import bases_for
from run_mixture_baseline import CONFIG

OUT = {arm: p.replace("planted_blend", "planted_blend_nested")
       for arm, p in COMMITTED_OUT.items()}

# The headline plant's own measured move, for the cross-plant agreement test
# registered as threshold 2. Imported, never retyped.
HEADLINE = pathlib.Path("results/pilot/planted_additive_nested.json")

# The plant order the two-point line is built from. The blend plant is not on
# the line and is not replayed here: it feeds the mechanism gates, which are
# model-side and untouched.
LINE_TRUTHS = ("collapse", "additive")

VARIANTS = ("exact", "shared")

# Rule 7's multiplier, as everywhere else in this project.
MDE_MULTIPLIER = 2.8

# Equality, not closeness, for the reproduction preconditions: the committed
# figures came out of these same functions on this same seed.
REPRODUCE_TOL = 0.0


def derive_seed(seed: int, *parts: str) -> int:
    """sha256(config_seed : parts), the project's seed-derivation convention."""
    h = hashlib.sha256(":".join([str(seed), *parts]).encode()).digest()
    return int.from_bytes(h[:8], "big")


def two_point(collapse: float, additive: float, measured: float) -> dict:
    """The line through the two recovered anchors, and the inverted measurement.

    Written the way `run_planted_blend.main` writes it, from the planted budgets
    rather than from the literals 1 and 2, so the two cannot drift.
    """
    slope = additive - collapse
    if abs(slope) < 1e-9:
        return None
    icept = collapse - slope * PLANTED_BUDGET["collapse"]
    return {"slope": slope, "intercept": icept, "measured": measured,
            "deattenuated": (measured - icept) / slope}


def deattenuated_se(additive, collapse, measured, se_additive, se_collapse):
    """The inverted figure's standard error, propagated from the two anchors.

    THE DELTA METHOD, and labelled as an approximation. The inverted value is
    (m + a - 2c) / (a - c), so its derivatives in the two anchors are closed
    forms, and the anchors carry stem-clustered standard errors from their own
    bootstraps. The two anchors are replayed as separate passes of one stream
    and are treated as independent, which is what lets the two terms add in
    quadrature.

    It exists because the registration's cross-plant agreement test is stated on
    the INVERTED figure, and the bootstrap this script runs intervals the
    anchors rather than the inversion. `_delta_method_check` below reports this
    against the headline plant's own bootstrapped interval so the approximation
    is a measured quantity and not an assumption.
    """
    d = additive - collapse
    if abs(d) < 1e-9:
        return None
    n = measured + additive - 2.0 * collapse
    d_add = (d - n) / (d * d)
    d_col = (n - 2.0 * d) / (d * d)
    return float(np.hypot(d_add * se_additive, d_col * se_collapse))


def _delta_method_check(headline):
    """The propagated SE against a bootstrapped one, on the headline plant.

    The headline refit intervals its de-attenuated human figure by bootstrap in
    `planted_additive_paired_nested.json`; here the same figure's SE is
    propagated from the anchors. Reporting the ratio makes the approximation
    above auditable instead of asserted. Nothing is gated on it.
    """
    paired = pathlib.Path("results/pilot/planted_additive_paired_nested.json")
    if not paired.exists():
        return None
    nes = headline["legs"]["nested"]
    got = deattenuated_se(nes["additive"]["point"], nes["collapse"]["point"],
                          nes["deattenuated"]["measured"],
                          nes["additive"]["se"], nes["collapse"]["se"])
    boot = json.loads(paired.read_text())["human_budget"]["deattenuated"]["se"]
    return {"propagated": got, "bootstrapped": boot,
            "ratio": (got / boot) if boot else None,
            "_what": ("the delta-method SE of the inverted figure against the "
                      "bootstrapped one, on the plant where both exist. A "
                      "diagnostic, not a gate")}


def reproduce_committed(arm_replay, cfg, reps, n_boot, committed, log=print):
    """The committed human anchors, by replaying the committed stream.

    `run_planted_blend.main` seeds one generator from the config seed and
    consumes it in a fixed order: the model's observed summary, the human's,
    then variant x plant x side, each replay followed by `summarise`'s two
    10,000-draw bootstraps. Reproducing the human anchors means reproducing all
    of it, which is what this does. Tolerance is zero.
    """
    rng = np.random.default_rng(cfg["seed"])
    obs = {"model": observed(arm_replay.cells, rng, n_boot),
           "human": observed_human(arm_replay.cells, rng, n_boot)}
    got = {}
    for variant in VARIANTS:
        for plant in PLANTS:
            for side in arm_replay.sides:
                a_true, b_true = PLANTS[plant]
                stems, al, be, _clip = arm_replay.fits(side, a_true, b_true,
                                                       variant, reps, rng)
                if not al:
                    continue
                g = summarise(stems, al, be, rng, n_boot)
                if side == "human" and plant in LINE_TRUTHS:
                    got[(variant, plant)] = g["budget"]
    want = {(v, p): committed["plants"][v][p]["human"]["budget"]["point"]
            for v in VARIANTS for p in LINE_TRUTHS}
    worst_anchor = max(abs(got[k]["point"] - want[k]) for k in want)
    worst_measured = max(
        abs(obs[side]["budget"]["point"]
            - committed["calibration"]["exact"][side]["measured"])
        for side in ("model", "human"))
    log(f"  reproduction: worst anchor diff {worst_anchor:g}, worst measured "
        f"diff {worst_measured:g} -> "
        f"{'OK' if max(worst_anchor, worst_measured) <= REPRODUCE_TOL else 'FAILED'}")
    return {
        "committed_human_anchors": {f"{v}/{p}": want[(v, p)] for v, p in want},
        "rebuilt_human_anchors": {f"{v}/{p}": got[(v, p)]["point"]
                                  for v, p in got},
        "worst_abs_diff_anchor": worst_anchor,
        "measured_budgets": {s: obs[s]["budget"]["point"]
                             for s in ("model", "human")},
        "worst_abs_diff_measured": worst_measured,
        "tolerance": REPRODUCE_TOL,
        "_stream": ("run_planted_blend.main's order: observed model, observed "
                    "human, then variant x plant x side with two 10,000-draw "
                    "stem bootstraps after each replay, all on "
                    "np.random.default_rng(cfg['seed'])"),
        "ok": bool(max(worst_anchor, worst_measured) <= REPRODUCE_TOL),
    }


def human_legs(arm_replay, reps, n_boot, seed, arm, measured):
    """Both legs' human anchors and inverted figures, one stream per leg."""
    legs = {}
    for leg, nested in (("independent", False), ("nested", True)):
        rng = np.random.default_rng(
            derive_seed(seed, "planted_blend_nested", arm, leg))
        per_variant = {}
        for variant in VARIANTS:
            anchors = {}
            for plant in LINE_TRUTHS:
                a_true, b_true = PLANTS[plant]
                stems, al, be, clip = arm_replay.fits("human", a_true, b_true,
                                                      variant, reps, rng,
                                                      nested=nested)
                if not al:
                    raise SystemExit(f"the {leg} leg recovered no fits at "
                                     f"{variant}/{plant}")
                g = summarise(stems, al, be, rng, n_boot)
                anchors[plant] = {
                    "point": g["budget"]["point"], "ci": g["budget"]["ci"],
                    "se": g["budget"]["se"],
                    "planted_budget": PLANTED_BUDGET[plant],
                    "n_fits": g["n_cells"], "clip_rate": clip}
            line = two_point(anchors["collapse"]["point"],
                             anchors["additive"]["point"], measured)
            line["se_propagated"] = deattenuated_se(
                anchors["additive"]["point"], anchors["collapse"]["point"],
                measured, anchors["additive"]["se"], anchors["collapse"]["se"])
            per_variant[variant] = {**anchors, "human": line}
        legs[leg] = per_variant
    return legs


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=sorted(ARMS), default="gemma_c")
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--reps", type=int, default=None,
                    help="defaults to the committed artefact's own _reps")
    ap.add_argument("--skip-reproduction", action="store_true",
                    help="a timing probe only; the artefact records that the "
                         "precondition was not run and is not publishable")
    args = ap.parse_args()

    slug, label, cells_path = ARMS[args.arm]
    out_path = pathlib.Path(args.out or OUT[args.arm])
    if out_path.exists():
        raise SystemExit(f"{out_path} exists; results files are append-only")

    cfg = yaml.safe_load(CONFIG.read_text())
    committed = json.loads(pathlib.Path(COMMITTED_OUT[args.arm]).read_text())
    reps = args.reps if args.reps is not None else int(committed["_reps"])
    headline = json.loads(HEADLINE.read_text())

    print("=" * 74)
    print(f"THE BLEND ARTEFACT'S HUMAN CALIBRATION, REFIT NESTED -- {label}")
    print("=" * 74)

    arm = ArmReplay(args.arm, cfg, want_human=True)
    if "human" not in arm.sides:
        raise SystemExit("no human side; this refit is survey-side only")

    repro = (None if args.skip_reproduction
             else reproduce_committed(arm, cfg, reps, args.n_boot, committed))
    if repro is not None and not repro["ok"]:
        print("  ABORTING: the committed human calibration does not reproduce, "
              "so this would be refitting something else")
        return 1

    measured = committed["calibration"]["exact"]["human"]["measured"]
    model_committed = {v: committed["calibration"][v]["model"]
                       for v in VARIANTS}

    weights = weight_diagnostics(PlantSetup(
        d1=arm.d1, pool1=arm.pool1, pool2=arm.pool2, R1=1, R2=1,
        cells=[(c[0], c[1], c[2], c[3]) for c in arm.cells],
        hpop=arm.hpop, h1=arm.h1, h2=arm.h2, cgate=arm.cgate))
    print(f"  shared share w: median {weights['median']:.3f}, "
          f"5th-95th {weights['p5']:.3f}-{weights['p95']:.3f}, "
          f"clamped at one {weights['share_clamped_at_one']:.1%}")

    legs = human_legs(arm, reps, args.n_boot, cfg["seed"], args.arm, measured)

    # ---- the calibration, per leg and variant, model limb READ -------------
    calibration = {}
    for leg, per_variant in legs.items():
        calibration[leg] = {}
        for variant in VARIANTS:
            human = per_variant[variant]["human"]
            model = model_committed[variant]
            calibration[leg][variant] = {
                "model": dict(model), "human": human,
                "gap_measured": human["measured"] - model["measured"],
                "gap_deattenuated": (human["deattenuated"]
                                     - model["deattenuated"]),
            }
            print(f"  {leg:<12} {variant:<7} human {human['measured']:.4f} -> "
                  f"{human['deattenuated']:.4f}   (slope {human['slope']:.4f})"
                  f"   gap -> {calibration[leg][variant]['gap_deattenuated']:.4f}")

    # ---- the answer, decided here rather than in prose --------------------
    head = headline["answer"]
    head_move = head["deattenuated_human_moves_by"]
    head_anchor_se = head["se_combined_on_the_anchor"]
    moves = {}
    for variant in VARIANTS:
        ind = legs["independent"][variant]
        nes = legs["nested"][variant]
        d_true = nes["human"]["deattenuated"] - ind["human"]["deattenuated"]
        se_true = float(np.hypot(nes["human"]["se_propagated"],
                                 ind["human"]["se_propagated"]))
        d_add = nes["additive"]["point"] - ind["additive"]["point"]
        d_col = nes["collapse"]["point"] - ind["collapse"]["point"]
        se_add = float(np.hypot(nes["additive"]["se"], ind["additive"]["se"]))
        gap_move = (calibration["nested"][variant]["gap_deattenuated"]
                    - calibration["independent"][variant]["gap_deattenuated"])
        se_cross = float(np.hypot(se_true, head_anchor_se))
        moves[variant] = {
            "additive_anchor_moves_by": d_add,
            "collapse_anchor_moves_by": d_col,
            "both_anchors_rose": bool(d_add > 0 and d_col > 0),
            "collapse_rose_by_more": bool(d_col > d_add),
            "intercept_moves_by": (nes["human"]["intercept"]
                                   - ind["human"]["intercept"]),
            "deattenuated_human_moves_by": d_true,
            "deattenuated_human_fell": bool(d_true < 0),
            "deattenuated_gap_moves_by": gap_move,
            "deattenuated_gap_fell": bool(gap_move < 0),
            "gap_stays_positive": bool(
                calibration["nested"][variant]["gap_deattenuated"] > 0),
            "se_on_the_anchor_move": se_add,
            "mde_on_the_anchor_move": MDE_MULTIPLIER * se_add,
            "anchor_move_detectable": bool(abs(d_add) > MDE_MULTIPLIER * se_add),
            "se_on_the_inverted_move": se_true,
            "mde_on_the_inverted_move": MDE_MULTIPLIER * se_true,
            "inverted_move_detectable": bool(abs(d_true)
                                             > MDE_MULTIPLIER * se_true),
            "headline_plant_move": head_move,
            "difference_from_the_headline_plant": d_true - head_move,
            "mde_on_that_difference": MDE_MULTIPLIER * se_cross,
            "agrees_with_the_headline_plant": bool(
                abs(d_true - head_move) <= MDE_MULTIPLIER * se_cross),
        }
        m = moves[variant]
        print(f"  {variant:<7} anchors {d_add:+.4f} / {d_col:+.4f}   inverted "
              f"{d_true:+.4f} (MDE {m['mde_on_the_inverted_move']:.4f})   gap "
              f"{gap_move:+.4f}   against the headline plant's {head_move:+.4f}"
              f" -> agrees {m['agrees_with_the_headline_plant']}")

    predicted = all(m["both_anchors_rose"] and m["deattenuated_human_fell"]
                    and m["deattenuated_gap_fell"] for m in moves.values())
    agrees = all(m["agrees_with_the_headline_plant"] for m in moves.values())
    detectable = all(m["inverted_move_detectable"] for m in moves.values())
    if not predicted:
        outcome = ("3 -- a move ran upward: the mechanism predicted the wrong "
                   "sign and the covariance argument is restated as a "
                   "plant-specific observation")
    elif not agrees:
        outcome = ("3 -- the plants disagree beyond noise: the size of the "
                   "defect depends on which cells a plant covers, and the "
                   "appendix has to say so")
    else:
        outcome = ("1 or 2 -- this plant is repointed; which of the two the "
                   "paper is in is decided by the ladder's raw-budget guard, "
                   "not here")

    out = {
        "_what": ("the blend artefact's human two-point calibration refit so "
                  "that a single-feature draw shares the intersection draw's "
                  "error at the weight their effective samples give, which is "
                  "what the survey sample does and what the committed plant "
                  "does not"),
        "_preregistered": ("docs/PILOT.md, 'the two plants the first refit "
                           "left standing' (2026-10-23, night)"),
        "_supersedes": (f"{COMMITTED_OUT[args.arm]}, calibration/*/human and "
                        "calibration/*/gap_deattenuated. Every other field of "
                        "that artefact is model-side and stands"),
        "_construction": ("planted_replay.ArmReplay.draws(nested=True), which "
                          "calls run_planted_additive.nested_single_draw: "
                          "ra = vA + w e_int + (1 - w) e_comp"),
        "_what_is_still_not_nested": (
            "the POPULATION BASELINE, on this plant as on the headline one. "
            "The survey's population marginal contains every cell it is "
            "subtracted from, and that nesting runs the same way, so the "
            "refitted figures here are if anything still overestimates"),
        "_model_limb_is_read_not_recomputed": (
            "generations are not nested, so the model limb has nothing to "
            "refit. It is read from the committed artefact and the gap is "
            "formed against it, which is also why every blend macro the paper "
            "prints is unaffected by this run"),
        "_arm": slug, "_arm_label": label, "_arm_key": args.arm,
        "_cells": cells_path,
        "_run_basis": bases_for("results/gen", [slug]),
        "_reps": reps, "_n_boot": args.n_boot, "_n_cells": len(arm.cells),
        "_mde": MDE_MULTIPLIER,
        "_clustering": ("rule 4, unchanged: percentile interval from a "
                        "bootstrap clustered on canonical question stems"),
        "_seed": cfg["seed"],
        "_seed_derivation": ('sha256(config_seed : "planted_blend_nested" : '
                             "arm : leg), one stream per leg so neither leg "
                             "inherits the other's state. The reproduction "
                             "precondition uses the config seed itself, "
                             "because reproducing the committed anchors "
                             "requires the stream that wrote them"),
        "_artefacts_read": [str(CONFIG), COMMITTED_OUT[args.arm], str(HEADLINE),
                            "data/raw (the survey microdata, through "
                            "run_planted_additive.human_side)"],
        "_microdata": ("the survey .sav is read for the cell distributions and "
                       "effective sample sizes, and nothing respondent-level "
                       "is written here"),
        "reproduction": repro,
        "weights": weights,
        "legs": legs,
        "calibration": calibration,
        "answer": {
            "by_variant": moves,
            "registered_prediction_held": predicted,
            "agrees_with_the_headline_plant": agrees,
            "both_moves_detectable": detectable,
            "outcome": outcome,
            "headline_plant": {
                "move": head_move,
                "source": f"{HEADLINE}, answer/deattenuated_human_moves_by",
                "se_on_the_anchor": head_anchor_se,
            },
            "delta_method_check": _delta_method_check(headline),
        },
    }
    print(f"\n  prediction held: {predicted}   agrees across plants: {agrees}")
    print(f"  outcome: {outcome}")

    out_path.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
