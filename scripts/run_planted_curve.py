#!/usr/bin/env python
"""A calibration curve of planted readings, held-out truths, and fit quality.

Run:  .venv/bin/python scripts/run_planted_curve.py --arm qwen7_c
      --out results/pilot/planted_curve_qwen7_c.json

PRE-REGISTERED in docs/PILOT.md, "PRE-REGISTERED: work for the second review of
the rewrite (2026-11-26, night)", blocks F3 and F4, under the shared
conventions at the top of that section. Block F6's "nested survey planted
readings" for Qwen 2.5 32B and Mistral Small 24B are this artefact's survey
side on those two arms; F6's cell flow is not computed here.

F3. Six plants, (alpha, beta) in PLANTS, through `ArmReplay.draws` with the
shared-baseline construction, on the model side and on the survey side with
nested draws. The reading of each is the median of alpha + beta with a
stem-clustered interval. The arm is distinguishable from a zero-feature model
when its observed budget's interval is disjoint from, and above, the (0, 0)
reading's. Linearity: the readings against planted budgets 0, 1, 1.5, 2, the
three budget-one plants averaged into one point. Held-out truths: the one- and
two-feature plants rerun with each single shift shrunk by its own reliability,
s~ = s * max(0, 1 - tr V_s / ||s||^2), V_s the variance of the mean of the
shift (model: per-option run variance over runs, profile plus baseline; survey:
multinomial at Kish n, profile plus baseline). The plant is built from the
shrunk shifts (the `shift` hook of `ArmReplay.draws`), and the regressors
handed to the fit are noised copies of the shrunk singles Pi(pm + s~), by the
same noise as the standard replay. (The first version centred the regressors
on the measured singles, which hands the fit their estimation error twice and
over-attenuates; corrected 2026-11-26 before any artefact was committed.)

F4. Per-cell R^2 = 1 - residual fraction (`decompose_with_residual`) on the
observed cells, model and survey, and on the F3 (1, 0) and (1, 1) fits (the
same fits, not a second replay). If an observed median sits below both
planted medians' intervals, the intersection has a component outside its
singles' span beyond noise.

WHERE THE REGISTRATION LEAVES A CHOICE, the most literal reading, recorded:
  * "the replay's own reps and streams": reps 20 (run_planted_blend.py's), and
    every replay leg starts from `_replay_rng(config_seed)`, the replay's own
    stream convention (run_generation_factorial, run_density_calibration). So
    plants are common-random-number paired, and each shrunk leg sees the draw
    sequence of its standard leg (the hook draws nothing).
  * "scope planted_curve" names the F3 bootstrap stream,
    derive_seed(config_seed, "planted_curve", arm). F4 names no scope; its
    bootstrap stream is derive_seed(config_seed, "fit_quality", arm).
  * "the one- and two-feature plants" are (1, 0) and (1, 1); (0, 1) is not
    rerun shrunk, because the verdict reads "its standard one-feature
    interval", one interval.
  * "an arm's observed budget" is the model side's, read off the committed
    cell CSV (`planted_replay.observed`), and "lies below / inside" compares
    its point with the intervals. Both verdicts are read on the model side;
    the survey side's readings are reported beside them.
  * F4's rule is applied per side: observed model R^2 against the model
    plants, observed survey R^2 against the nested survey plants.
  * Linearity is an unweighted least-squares line through the four point
    readings.
  * A fit whose regressand is exactly zero (possible on the (0, 0) plant when
    both drawn deltas are zero) returns no fit, as in `ArmReplay.fits`; attempts
    and fits are both recorded. Dropping those draws, which would read 0,
    biases the (0, 0) reading up, so the (0, 0) plant also reports a reading
    that counts them as budget 0 (`decompose` gives (0, 0)), with the zero
    verdict read both ways. R^2 always excludes them (undefined at t = 0).
    That reading is bootstrapped last on the F3 stream, so every other F3
    interval keeps its draws.

Append-only: refuses to overwrite --out.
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

from planted_replay import ARMS, ArmReplay, observed
from run_collapse_floor import stem_boot
from run_density_calibration import derive_seed
from run_generation_factorial import _replay_rng
from run_mixture_baseline import CONFIG

from idcollapse.geometry import EPS, decompose, decompose_with_residual
from idcollapse.provenance import bases_for

PREREG = ("docs/PILOT.md, 'PRE-REGISTERED: work for the second review of the "
          "rewrite (2026-11-26, night)', blocks F3 and F4")
SCOPE, SCOPE_F4 = "planted_curve", "fit_quality"
VARIANT = "shared"
REPS = 20
PLANTS = ((0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (0.5, 0.5), (1.0, 0.5),
          (1.0, 1.0))
SHRUNK = ((1.0, 0.0), (1.0, 1.0))
CURVE_X = (0.0, 1.0, 1.5, 2.0)


def name(plant):
    return f"{plant[0]:g},{plant[1]:g}"


def shrink(s, tr_v):
    """s * max(0, 1 - tr V / ||s||^2): the shift's norm with its noise removed."""
    n2 = float(s @ s)
    if n2 <= 0.0:
        return s
    return s * max(0.0, 1.0 - tr_v / n2)


def shrink_shifts(sA, sB, VA, VB, Vpop):
    """The `shift` hook: a shift's mean is a profile mean minus the baseline mean."""
    return (shrink(sA, float(np.sum(VA) + np.sum(Vpop))),
            shrink(sB, float(np.sum(VB) + np.sum(Vpop))))


def leg(arm, side, plant, rng, reps, shift=None):
    """One plant's per-fit (stems, alpha, beta, R^2), with attempt counts."""
    stems, al, be, r2, stems0, budget0 = [], [], [], [], [], []
    n_try = n_ok = clipped = 0
    for d in arm.draws(side, plant, VARIANT, reps, rng,
                       nested=(side == "human"), shift=shift):
        n_try += 1
        clipped += d.clipped
        if not d.ok:
            continue
        n_ok += 1
        got = decompose_with_residual(d.t, d.u, d.v, collinearity_gate=arm.cgate)
        if got is None:
            if float(d.t @ d.t) <= EPS:
                zero = decompose(d.t, d.u, d.v, collinearity_gate=arm.cgate)
                if zero is not None:
                    stems0.append(d.stem)
                    budget0.append(zero[0] + zero[1])
            continue
        stems0.append(d.stem)
        budget0.append(got[0] + got[1])
        stems.append(d.stem)
        al.append(got[0])
        be.append(got[1])
        r2.append(1.0 - got[2])
    return {"stems": stems, "alpha": np.array(al), "beta": np.array(be),
            "r2": np.array(r2), "stems0": stems0, "budget0": np.array(budget0),
            "n_attempts": n_try, "n_ok": n_ok,
            "n_fits": len(al), "clip_rate": clipped / max(n_try, 1)}


def observed_fits(arm, side):
    """Per-cell (stems, alpha, beta, R^2, CSV alpha/beta) on the measured means.

    Model: the same means and fit run_depth2_snr writes the cell CSV from.
    Survey: the human_side cells the replay plants on.
    """
    stems, al, be, r2, csv = [], [], [], [], []
    for key, item, stem, k, ma, mb in arm.cells:
        parts = key.split("|")
        if side == "model":
            pair = arm.d2.get((key, item))
            a, b = arm.d1.get((parts[0], item)), arm.d1.get((parts[1], item))
            if item not in arm.pop0 or pair is None or a is None or b is None:
                continue
            pm, pt, pa, pb = arm.pop0[item][0], pair[0], a[0], b[0]
        else:
            pair = arm.h2.get(("|".join(sorted(parts)), item))
            a, b = arm.h1.get((parts[0], item)), arm.h1.get((parts[1], item))
            if item not in arm.hpop or pair is None or a is None or b is None:
                continue
            pm, pt, pa, pb = arm.hpop[item][0], pair[0], a[0], b[0]
        if not (len(pa) == len(pb) == len(pm) == len(pt) == k):
            continue
        got = decompose_with_residual(pt - pm, pa - pm, pb - pm,
                                      collinearity_gate=arm.cgate)
        if got is None:
            continue
        stems.append(stem)
        al.append(got[0])
        be.append(got[1])
        r2.append(1.0 - got[2])
        csv.append((ma, mb))
    return stems, np.array(al), np.array(be), np.array(r2), np.array(csv)


def median_ci(stems, values, rng, n_boot):
    return stem_boot(stems, values, rng, n=n_boot, stat=np.median)


def linearity(points):
    """Least-squares line of reading on planted budget, and its r^2."""
    x, y = np.asarray(CURVE_X), np.asarray(points, float)
    slope, icept = np.polyfit(x, y, 1)
    resid = y - (slope * x + icept)
    r2 = 1.0 - float(resid @ resid) / float(((y - y.mean()) ** 2).sum())
    return {"x": list(CURVE_X), "y": y.tolist(), "slope": float(slope),
            "intercept": float(icept), "r2": r2}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=sorted(ARMS), required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--reps", type=int, default=REPS)
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()

    out_path = pathlib.Path(args.out)
    if out_path.exists():
        print(f"REFUSING to overwrite {out_path} (results are append-only)")
        return 1

    cfg = yaml.safe_load(CONFIG.read_text())
    seed = int(cfg["seed"])
    slug, label, cells_path = ARMS[args.arm]
    print(f"PLANTED CURVE -- {label}")
    arm = ArmReplay(args.arm, cfg)
    sides = arm.sides
    boot = np.random.default_rng(derive_seed(seed, SCOPE, args.arm))
    boot4 = np.random.default_rng(derive_seed(seed, SCOPE_F4, args.arm))

    obs = observed(arm.cells, boot, args.n_boot)
    print(f"  observed model budget {obs['budget']['point']:.4f} "
          f"{np.round(obs['budget']['ci'], 4).tolist()}")

    def reading(g):
        b = median_ci(g["stems"], g["alpha"] + g["beta"], boot, args.n_boot)
        return {"budget": b, **{k: g[k] for k in
                                ("n_attempts", "n_ok", "n_fits", "clip_rate")}}

    fits, plants = {}, {}
    for plant in PLANTS:
        rec = {"alpha": plant[0], "beta": plant[1],
               "planted_budget": plant[0] + plant[1]}
        for side in sides:
            g = leg(arm, side, plant, _replay_rng(seed), args.reps)
            fits[(name(plant), side)] = g
            rec[side] = reading(g)
            b = rec[side]["budget"]
            print(f"  plant {name(plant):<8} {side:<6} -> {b['point']:.4f} "
                  f"{np.round(b['ci'], 4).tolist()}  n {g['n_fits']:,}"
                  f"/{g['n_attempts']:,}  clip {g['clip_rate']:.1%}")
        plants[name(plant)] = rec

    zero_ci = plants["0,0"]["model"]["budget"]["ci"]
    zero = {"observed_ci": obs["budget"]["ci"], "zero_plant_ci": zero_ci,
            "distinguishable": bool(obs["budget"]["ci"][0] > zero_ci[1])}
    print(f"  distinguishable from a zero-feature model: "
          f"{zero['distinguishable']}")

    lin = {}
    for side in sides:
        pt = {n: plants[n][side]["budget"]["point"] for n in plants}
        lin[side] = linearity([pt["0,0"],
                               np.mean([pt["1,0"], pt["0,1"], pt["0.5,0.5"]]),
                               pt["1,0.5"], pt["1,1"]])
        print(f"  linearity {side:<6} slope {lin[side]['slope']:.4f}  "
              f"r^2 {lin[side]['r2']:.4f}")

    shrunk = {}
    for plant in SHRUNK:
        rec = {"alpha": plant[0], "beta": plant[1]}
        for side in sides:
            factors = []

            def hook(sA, sB, VA, VB, Vpop, factors=factors):
                a, b = shrink_shifts(sA, sB, VA, VB, Vpop)
                for s, t in ((sA, a), (sB, b)):
                    n2 = float(s @ s)
                    factors.append(float(np.sqrt(t @ t / n2)) if n2 > 0 else 1.0)
                return a, b

            g = leg(arm, side, plant, _replay_rng(seed), args.reps, shift=hook)
            rec[side] = reading(g)
            f = np.asarray(factors)
            rec[side]["shrink_factor"] = {"median": float(np.median(f)),
                                          "zeroed_share": float(np.mean(f == 0))}
            b = rec[side]["budget"]
            print(f"  shrunk {name(plant):<7} {side:<6} -> {b['point']:.4f} "
                  f"{np.round(b['ci'], 4).tolist()}  median factor "
                  f"{np.median(f):.3f}")
        shrunk[name(plant)] = rec

    o = obs["budget"]["point"]
    std, shr = (plants["1,0"]["model"]["budget"]["ci"],
                shrunk["1,0"]["model"]["budget"]["ci"])
    below, inside = bool(o < std[0]), bool(shr[0] <= o <= shr[1])
    held_out = {"observed": o, "standard_one_feature_ci": std,
                "shrunk_one_feature_ci": shr, "below_standard": below,
                "inside_shrunk": inside,
                "verdict": ("SHORTFALL IS INFLATED PLANTED SIGNAL"
                            if below and inside else
                            "SHORTFALL NOT EXPLAINED BY INFLATED PLANTED SIGNAL")}
    print(f"  held-out truths: {held_out['verdict']}")

    for side in sides:
        g = fits[("0,0", side)]
        z = plants["0,0"][side]
        z["budget_counting_zero_regressands"] = median_ci(
            g["stems0"], g["budget0"], boot, args.n_boot)
        z["n_zero_regressands"] = len(g["budget0"]) - g["n_fits"]
        b = z["budget_counting_zero_regressands"]
        print(f"  plant 0,0 {side:<6} counting {z['n_zero_regressands']:,} zero "
              f"regressands as 0 -> {b['point']:.4f} "
              f"{np.round(b['ci'], 4).tolist()}")
    zci0 = plants["0,0"]["model"]["budget_counting_zero_regressands"]["ci"]
    zero["zero_plant_ci_counting_zero_regressands"] = zci0
    zero["distinguishable_counting_zero_regressands"] = bool(
        obs["budget"]["ci"][0] > zci0[1])

    fq = {"observed": {}, "planted": {"1,0": {}, "1,1": {}}, "verdict": {}}
    csv_check = None
    for side in sides:
        st, al, be, r2, csv = observed_fits(arm, side)
        fq["observed"][side] = median_ci(st, r2, boot4, args.n_boot)
        if side == "model":
            # same means, same fit: the recomputed coefficients must be the CSV's
            csv_check = {"n_cells": len(al), "max_abs_diff": float(
                np.max(np.abs(np.column_stack([al, be]) - csv)))}
            print(f"  observed model fits vs cell CSV: {csv_check}")
    for n in ("1,0", "1,1"):
        for side in sides:
            g = fits[(n, side)]
            fq["planted"][n][side] = median_ci(g["stems"], g["r2"], boot4,
                                               args.n_boot)
    for side in sides:
        m = fq["observed"][side]["point"]
        lo = min(fq["planted"][n][side]["ci"][0] for n in ("1,0", "1,1"))
        fq["verdict"][side] = {
            "observed_median": m, "planted_lower_bounds": {
                n: fq["planted"][n][side]["ci"][0] for n in ("1,0", "1,1")},
            "below_both": bool(m < lo),
            "reading": ("COMPONENT OUTSIDE THE SINGLES' SPAN BEYOND NOISE"
                        if m < lo else "NOT BEYOND THE NOISE-ONLY CEILING")}
        print(f"  R^2 {side:<6} observed {m:.4f} "
              f"{np.round(fq['observed'][side]['ci'], 4).tolist()}  "
              f"(1,0) {fq['planted']['1,0'][side]['point']:.4f}  "
              f"(1,1) {fq['planted']['1,1'][side]['point']:.4f}  -> "
              f"{fq['verdict'][side]['reading']}")

    out = {"_preregistered": PREREG, "_arm": slug, "_arm_label": label,
           "_cells": cells_path, "_run_basis": bases_for("results/gen", [slug]),
           "_seed": seed, "_reps": args.reps, "_n_boot": args.n_boot,
           "_variant": VARIANT, "_n_cells": len(arm.cells),
           "_streams": {"replay": "_replay_rng(config_seed), fresh per leg",
                        "f3_bootstrap": f"derive_seed(config_seed, {SCOPE!r}, "
                                        f"{args.arm!r})",
                        "f4_bootstrap": f"derive_seed(config_seed, "
                                        f"{SCOPE_F4!r}, {args.arm!r})"},
           "_survey_side": "human, nested=True",
           "_observed_alpha_beta_vs_csv_max_abs": csv_check,
           "observed": {"model": obs},
           "plants": plants, "zero_distinguishable": zero,
           "linearity": lin, "shrunk": shrunk, "held_out_truths": held_out,
           "fit_quality": fq}
    out_path.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
