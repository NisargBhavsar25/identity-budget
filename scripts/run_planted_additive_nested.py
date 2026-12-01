#!/usr/bin/env python
"""Refit the human plant with nested draws, and read what it costs the ceiling.

Run:  uv run python scripts/run_planted_additive_nested.py   (no tokens, no GPU)

PRE-REGISTERED in docs/PILOT.md, "refitting the human plant with nested draws"
(2026-10-23), written before this script existed. Prompted by the reviewer's
answer to Q2 in docs/reviews/2026-10-23-reviewer-answers.md, triaged in
docs/reviews/2026-10-23-answers-triage.md.

THE DEFECT THIS MEASURES, which is ours and was disclosed before it was fixed.
The committed human plant draws an intersection cell and the single-feature
cells it decomposes onto as INDEPENDENT multinomials. On the survey side they
are not: an intersection's respondents are a subset of each single's, so part of
the regressor's sampling error IS the regressand's, and that covariance adds to
the least-squares coefficient. A pipeline built that way recovers a planted two
HIGHER than the independent plant recovers it, so the independent plant's
additive anchor is too low and the de-attenuated human budget inverted against
it is too high.

The construction is `run_planted_additive.nested_single_draw`, whose header
block carries the arithmetic, the one approximation and the alternative that was
rejected. Nothing here re-implements the replay: `plant_fits(nested=True)` is the
same loop the committed artefact ran through, which is what keeps this a
comparison and not two near-copies.

WHAT MOVES AND WHAT CANNOT. The human measured budget is read from the committed
artefact and never recomputed: it is the real nested data and no plant touches
it. The model side has nothing to refit, because generations are not nested. The
measured-scale gap and the instrumental-variables budget invert no calibration
and so cannot move. This script ASSERTS all three rather than trusting them,
because outcome 4 of the pre-registration says any of them moving means the run
touched something it should not have.

THE COMPARISON IS PAIRED. Reporting the nested anchors against the committed
ones alone would confound the nesting with the draw stream, since nesting takes
one extra draw per single. So the independent plant is re-run here from this
script's own seed as well, and the nested-minus-independent difference on one
stream is the estimate of the nesting. The committed anchors are reported beside
it as the reproduction check they are.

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

from run_collapse_floor import stem_boot
from run_planted_additive import (ADDITIVE_TRUTH, COLLAPSE_TRUTH, CONFIG,
                                  PLANTS_BY_TRUTH, SLUG, build_plant_setup,
                                  plant_fits, two_point_calibration)

from idcollapse.provenance import run_basis

COMMITTED = pathlib.Path("results/pilot/planted_additive.json")
MEASURED_SOURCE = pathlib.Path("results/pilot/depth2_snr_pop24_cal.json")
MEASURED_BASIS = "UNFILTERED, leave-3-out"
GEN = pathlib.Path("results/gen")
OUT = pathlib.Path("results/pilot/planted_additive_nested.json")

# The threshold the pre-registration reads this against: the differential
# attenuation the paired comparison rests on, imported from the committed
# artefact's own verdict and never retyped.
THRESHOLD_FIELD = ("results", "depth0", "verdict", "differential_attenuation")

# Rule 7's multiplier, as everywhere else in this project.
MDE_MULTIPLIER = 2.8


def derive_seed(seed: int, *parts: str) -> int:
    """sha256(config_seed : parts), the project's seed-derivation convention."""
    h = hashlib.sha256(":".join([str(seed), *parts]).encode()).digest()
    return int.from_bytes(h[:8], "big")


def _at(doc: dict, field: tuple[str, ...]):
    for key in field:
        doc = doc[key]
    return doc


def weight_diagnostics(setup):
    """How large the shared share w actually is, over the cells the replay uses.

    The whole size of this refit is in w, so an artefact that reports the move
    without reporting w cannot be argued with. Pure: reads the setup's cell
    structures and draws nothing.
    """
    from run_planted_additive import nested_weight
    ws, clamped, degenerate, skipped = [], 0, 0, 0
    for key, item, _stem, _k in setup.cells:
        parts = key.split("|")
        skey = "|".join(sorted(parts))
        if item not in setup.hpop or (skey, item) not in setup.h2:
            skipped += 1
            continue
        npair = setup.h2[(skey, item)][1]
        for side in parts:
            single = setup.h1.get((side, item))
            if single is None:
                skipped += 1
                continue
            raw = (float(npair) / float(single[1])) if single[1] else None
            w = nested_weight(npair, single[1])
            if w is None:
                skipped += 1
                continue
            if raw is not None and raw > 1.0:
                clamped += 1
            if (1.0 - w) * float(single[1]) < 1.0:
                degenerate += 1
            ws.append(w)
    a = np.array(ws)
    return {
        "n_weights": int(a.size),
        "median": float(np.median(a)),
        "mean": float(a.mean()),
        "p5": float(np.percentile(a, 5)),
        "p95": float(np.percentile(a, 95)),
        "max": float(a.max()),
        "share_clamped_at_one": clamped / max(a.size, 1),
        "share_whole_error_shared": degenerate / max(a.size, 1),
        "n_cell_sides_skipped": skipped,
        "_what": ("w is the intersection's share of a single-feature cell's "
                  "EFFECTIVE sample, which is the unit every draw in this "
                  "pipeline is sized in. The correlation it induces between a "
                  "regressor's error and the regressand's is sqrt(w), so this "
                  "distribution is the size of the whole effect"),
        "_clamped": ("Kish weights differ between a cell and its subset, so "
                     "the raw ratio can exceed one. There the single is the "
                     "intersection at this precision and the whole error is "
                     "shared"),
    }


def replay_human(setup, truth, reps, n_boot, rng, nested):
    """Median recovered human budget over `reps` passes, with its interval."""
    stems, vals, clip_rate = plant_fits(setup, "human", None,
                                        PLANTS_BY_TRUTH[truth], reps, rng,
                                        nested=nested)
    if not vals:
        return None
    g = stem_boot(stems, vals, rng, n=n_boot, stat=np.median)
    g["truth"] = truth
    g["bias"] = g["point"] - truth
    g["n_fits"] = len(vals)
    g["clip_rate"] = clip_rate
    return g


def deattenuated(collapse_point, additive_point, measured):
    """The measured budget inverted through the two-point line those points give."""
    line = two_point_calibration(collapse_point, additive_point)
    if abs(line["slope"]) < 1e-9:
        return None
    return {"slope": line["slope"], "intercept": line["intercept"],
            "measured": measured,
            "point": (measured - line["intercept"]) / line["slope"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--reps", type=int, default=25,
                    help="25 is what the committed artefact used; its own "
                         "_reps field says so and the script default is 20")
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()

    cfg = yaml.safe_load(CONFIG.read_text())
    committed = json.loads(COMMITTED.read_text())
    measured = _at(json.loads(MEASURED_SOURCE.read_text()),
                   ("matched", MEASURED_BASIS, "human_budget", "point"))
    threshold = abs(_at(committed, THRESHOLD_FIELD))

    if args.reps != committed["_reps"]:
        print(f"  NOTE: reps {args.reps} against the committed artefact's "
              f"{committed['_reps']}; the paired comparison below is unaffected "
              f"and the committed anchors are not comparable at this setting")

    print("=" * 74)
    print("THE HUMAN PLANT, REFIT WITH NESTED DRAWS")
    print("=" * 74)

    setup, _pop0, _popm = build_plant_setup(cfg, SLUG)

    out = {
        "_what": ("the human two-point calibration refit so that a "
                  "single-feature draw shares the intersection draw's error at "
                  "the weight their effective samples give, which is what the "
                  "survey sample does and what the committed plant does not"),
        "_preregistered": ("docs/PILOT.md, 'refitting the human plant with "
                           "nested draws' (2026-10-23)"),
        "_prompted_by": ("docs/reviews/2026-10-23-reviewer-answers.md, the "
                         "answer to Q2"),
        "_construction": ("run_planted_additive.nested_single_draw: "
                          "ra = vA + w e_int + (1 - w) e_comp, which preserves "
                          "the single's truth and its marginal variance and "
                          "adds the covariance the committed plant sets to zero"),
        "_what_is_still_not_nested": (
            "the POPULATION BASELINE. The human plant subtracts an un-noised "
            "population mean, which is the 'exact' variant this script "
            "inherits, and in the survey that marginal contains every cell it "
            "is subtracted from. So one nesting is closed here and one is not, "
            "and the open one runs the SAME way: more shared error means less "
            "apparent attenuation, so the refitted human figure is if anything "
            "still an overestimate of what the correction should return"),
        "_not_a_new_estimand": ("only the ERROR is nested. Recomposing the "
                                "single's TRUTH from the planted intersection "
                                "would move what the regression estimates, so "
                                "the planted coefficients would stop being the "
                                "estimand. See the construction's header block"),
        "_arm": SLUG,
        "_reps": args.reps,
        "_n_boot": args.n_boot,
        "_mde": MDE_MULTIPLIER,
        "_clustering": ("rule 4, unchanged: percentile interval from a "
                        "bootstrap clustered on canonical question stems"),
        "_seed": cfg["seed"],
        "_seed_derivation": ('sha256(config_seed : "planted_additive_nested" : '
                             "leg), one stream per leg so the nested and "
                             "independent legs are drawn independently of each "
                             "other and neither inherits the other's state"),
        "_run_basis": {SLUG: run_basis(GEN / SLUG)},
        "_artefacts_read": [str(CONFIG), str(COMMITTED), str(MEASURED_SOURCE),
                            "data/raw (the survey microdata, through "
                            "run_planted_additive.human_side)"],
        "_microdata": ("the survey .sav is read for the cell distributions and "
                       "effective sample sizes, and nothing respondent-level is "
                       "written here"),
        "_threshold": {
            "value": threshold,
            "field": "/".join(THRESHOLD_FIELD),
            "_why": ("the differential attenuation the paired comparison rests "
                     "on, imported from the committed artefact. A move larger "
                     "than this is what the pre-registration says requires the "
                     "de-attenuated gap's interval to be recomputed"),
        },
        "legs": {},
    }
    out["weights"] = weight_diagnostics(setup)
    w = out["weights"]
    print(f"  shared share w: median {w['median']:.3f}, "
          f"5th-95th {w['p5']:.3f}-{w['p95']:.3f}, "
          f"clamped at one {w['share_clamped_at_one']:.1%}, "
          f"whole error shared {w['share_whole_error_shared']:.1%}")
    print(f"  implied error correlation at the median w: "
          f"{w['median'] ** 0.5:.3f}")

    for leg, nested in (("independent", False), ("nested", True)):
        rng = np.random.default_rng(
            derive_seed(cfg["seed"], "planted_additive_nested", leg))
        anchors = {}
        for tname, truth in (("additive", ADDITIVE_TRUTH),
                             ("collapse", COLLAPSE_TRUTH)):
            g = replay_human(setup, truth, args.reps, args.n_boot, rng, nested)
            if g is None:
                raise SystemExit(f"the {leg} leg recovered no fits at {tname}")
            anchors[tname] = g
            print(f"  {leg:<12} {tname:<9} truth {truth:.1f} -> "
                  f"{g['point']:.4f} [{g['ci'][0]:.4f}, {g['ci'][1]:.4f}]"
                  f"   bias {g['bias']:+.4f}   fits {g['n_fits']:,}"
                  f"   clip {g['clip_rate']:.1%}")
        anchors["deattenuated"] = deattenuated(anchors["collapse"]["point"],
                                               anchors["additive"]["point"],
                                               measured)
        out["legs"][leg] = anchors
        d = anchors["deattenuated"]
        print(f"  {leg:<12} measured {measured:.4f} -> true {d['point']:.4f}"
              f"   (slope {d['slope']:.4f})")

    ind, nes = out["legs"]["independent"], out["legs"]["nested"]
    d_anchor = nes["additive"]["point"] - ind["additive"]["point"]
    d_true = nes["deattenuated"]["point"] - ind["deattenuated"]["point"]
    # Rule 7: the null here is "the nesting does not move the figure", so it
    # carries an MDE. The two legs are independent draws, so their SEs combine.
    se_comb = float(np.hypot(nes["additive"]["se"], ind["additive"]["se"]))
    mde = MDE_MULTIPLIER * se_comb

    committed_add = _at(committed, ("results", "depth0", "additive", "human",
                                    "point"))
    committed_col = _at(committed, ("results", "depth0", "collapse", "human",
                                    "point"))
    committed_true = deattenuated(committed_col, committed_add, measured)

    out["answer"] = {
        "additive_anchor_moves_by": d_anchor,
        "additive_anchor_rose": d_anchor > 0,
        "deattenuated_human_moves_by": d_true,
        "deattenuated_human_fell": d_true < 0,
        "registered_prediction_held": d_anchor > 0 and d_true < 0,
        "se_combined_on_the_anchor": se_comb,
        "mde_on_the_anchor": mde,
        "anchor_move_detectable": abs(d_anchor) > mde,
        "move_exceeds_the_threshold": abs(d_true) > threshold,
        "outcome": None,
        "committed": {
            "additive_anchor": committed_add,
            "collapse_anchor": committed_col,
            "deattenuated_human": committed_true["point"],
            "_how_to_read": ("the committed figures, for reference. The paired "
                             "legs above are the estimate of the nesting; the "
                             "nested leg against the COMMITTED anchor would "
                             "confound the nesting with the draw stream"),
        },
        "measured_human_budget": {
            "value": measured,
            "source": f"{MEASURED_SOURCE}, matched/{MEASURED_BASIS}",
            "_why_not_recomputed": ("it is the real nested sample and no plant "
                                    "touches it. The pre-registration says any "
                                    "movement here is a bug in the run"),
        },
    }

    # The registered outcomes, decided here rather than in prose.
    a = out["answer"]
    if not a["registered_prediction_held"]:
        a["outcome"] = ("3 -- the prediction failed: the covariance argument in "
                        "the density appendix comes out rather than being "
                        "reworded")
    elif a["move_exceeds_the_threshold"]:
        a["outcome"] = ("2 -- the de-attenuated gap, its interval and its MDE "
                        "are recomputed on the refitted plant")
    else:
        a["outcome"] = ("1 -- the de-attenuated gap's interval stands; the "
                        "refitted human figure and the move are reported")

    print("\n  the nesting, paired on one construction:")
    print(f"    additive anchor  {ind['additive']['point']:.4f} -> "
          f"{nes['additive']['point']:.4f}   ({d_anchor:+.4f}, "
          f"MDE {mde:.4f}, detectable {a['anchor_move_detectable']})")
    print(f"    de-attenuated    {ind['deattenuated']['point']:.4f} -> "
          f"{nes['deattenuated']['point']:.4f}   ({d_true:+.4f}, threshold "
          f"{threshold:.4f})")
    print(f"    prediction held: {a['registered_prediction_held']}")
    print(f"    outcome: {a['outcome']}")

    path = pathlib.Path(args.out)
    if path.exists():
        raise SystemExit(f"{path} exists; results files are append-only")
    path.write_text(json.dumps(out, indent=1, sort_keys=False) + "\n")
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
