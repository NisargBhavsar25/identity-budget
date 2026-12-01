#!/usr/bin/env python
"""Three diagnostics on the stacked estimator, in the order the reviewer would check them.

PRE-REGISTERED in docs/PILOT.md, "the three diagnostics that decide whether the stacked
split can be quoted" (2026-10-06). Phase A item 3 of
docs/reviews/2026-10-06-answers-plan.md; answer 3 of
docs/reviews/2026-10-06-reviewer-answers.md, which the reviewer flagged as hypotheses to
check rather than conclusions.

THE TWO ANOMALIES. Mistral B's stacked model budget is 1.5429 where the per-cell estimator
gives 1.09 and the other arms' stacked budgets are 1.10 and 1.18; and its stacked
|alpha - beta| point estimate, 0.5143, falls BELOW its own bootstrap interval
[0.621, 1.339]. Both are currently disclosed in the paper as unexplained.

  1. THE CROSS-MOMENT, verified rather than asserted. Read from the 2x2 artefact, where the
     planted truth is known: if the numerator correction were missing, the full correction
     would overshoot the planted budget and the naive one would undershoot it.

  2. FULLER'S SMALL-DENOMINATOR SCALING. One parameter contains everything:

         b(lambda) = (Mxx - lambda*Sxx)^-1 (Mxt - lambda*Sxt)

     with lambda = 0 ordinary least squares, lambda = 1 THE ESTIMATOR THE PAPER REPORTS,
     and lambda = lambda-hat the smallest root of |Mzz - lambda*Sigma| = 0 over the joint
     moments of (t, u, v), which is maximum likelihood. WHICH LAMBDA TO USE IS DECIDED BY
     PLANTED BIAS, before its effect on any real budget is read -- the answer-independent
     ground answer 2 asks for.

  3. THE FOLDED STATISTIC. |alpha - beta| is folded, so every resample is pushed upward,
     and each stem resample has fewer distinct stems so every stack is shorter and nearer
     singularity. The signed statistic, the bootstrap's own bias, and a debiased split
     D = sqrt(max((a-b)^2 - Var(a-b), 0)) whose variance comes from the BLEND PLANT rather
     than from the bootstrap, because using the bootstrap to debias a statistic whose
     bootstrap is under suspicion would be circular.

Append-only: writes to --out, never mutates an existing artefact.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from planted_replay import ARMS, ArmReplay
from run_mixture_baseline import CONFIG
from run_stacked_eiv import (CELLS, HEADLINE_BASIS, MIN_ITEMS_PER_PAIR, N_BOOT,
                             _all_cells, build_human, build_model, fit,
                             headline_cells)

from idcollapse.provenance import bases_for

OUT = {"gemma_c": "results/pilot/stacked_diagnostics.json",
       "gemma_b": "results/pilot/stacked_diagnostics_gemma_b.json",
       "mistral_b": "results/pilot/stacked_diagnostics_mistral_b.json",
       "gemma27_c": "results/pilot/stacked_diagnostics_gemma27_c.json"}
STACKED = {"gemma_c": "results/pilot/stacked_eiv.json",
           "gemma_b": "results/pilot/stacked_eiv_gemma_b.json",
           "mistral_b": "results/pilot/stacked_eiv_mistral_b.json",
           "gemma27_c": "results/pilot/stacked_eiv_gemma27_c.json"}
TWOBYTWO = {"gemma_c": "results/pilot/estimator_2x2.json",
            "gemma_b": "results/pilot/estimator_2x2_gemma_b.json",
            "mistral_b": "results/pilot/estimator_2x2_mistral_b.json",
            "gemma27_c": "results/pilot/estimator_2x2_gemma27_c.json"}

# Diagnostic 1's threshold: a third of the blend pre-registration's BUDGET_TOLERANCE,
# because this is a check on arithmetic and not on a substantive quantity.
CROSS_MOMENT_TOLERANCE = 0.05
# Diagnostic 2: half of Mistral B's 0.36 excess over the next-largest stacked budget.
BUDGET_MOVE_TO_EXPLAIN = 0.18
# Diagnostic 3: the amount by which Mistral B's folded point falls below its own interval.
FOLD_SHORTFALL_TO_EXPLAIN = 0.107
LAMBDA_SETTINGS = ("ols", "current", "ml", "fuller_1", "fuller_4")
PLANT_ANCHORS = {"collapse": ((1.0, 0.0), 1.0), "additive": ((1.0, 1.0), 2.0)}


# --------------------------------------------------------------------------
# the one-parameter family
# --------------------------------------------------------------------------

def pair_moments(byitem, stems):
    """(Mzz, Sigma, n_rows, n_items) for one group pair over the given stems.

    z = (t, u, v). Sigma is the joint error moment implied by the shared baseline:
    Var(dt) = Vpair + Vpop, Var(du) = VA + Vpop, Var(dv) = VB + Vpop, and every
    covariance among them is Vpop, because the SAME baseline estimate is subtracted from
    all three. Vpair appears here and nowhere else in this work.
    """
    ts, us, vs = [], [], []
    S = np.zeros((3, 3))
    n_items = 0
    for stem in stems:
        got = byitem.get(stem)
        if got is None:
            continue
        u, v, t, VA, VB, Vpop, Vpair = got
        ts.append(t)
        us.append(u)
        vs.append(v)
        sp = float(np.sum(Vpop))
        S[0, 0] += float(np.sum(Vpair)) + sp
        S[1, 1] += float(np.sum(VA)) + sp
        S[2, 2] += float(np.sum(VB)) + sp
        S[0, 1] += sp
        S[0, 2] += sp
        S[1, 2] += sp
        n_items += 1
    if n_items < MIN_ITEMS_PER_PAIR:
        return None
    S[1, 0], S[2, 0], S[2, 1] = S[0, 1], S[0, 2], S[1, 2]
    Z = np.column_stack([np.concatenate(ts), np.concatenate(us),
                         np.concatenate(vs)])
    return Z.T @ Z, S, Z.shape[0], n_items


def lambda_hat(Mzz, S):
    """The smallest root of |Mzz - lambda S| = 0, by a Cholesky-whitened eigenproblem.

    Returns None when S is not positive definite, which cannot happen here (it is a sum
    of variances with a positive shared part) but is checked rather than assumed.
    """
    try:
        L = np.linalg.cholesky(S)
    except np.linalg.LinAlgError:
        return None
    W = np.linalg.solve(L, np.linalg.solve(L, Mzz).T).T
    ev = np.linalg.eigvalsh((W + W.T) / 2.0)
    return float(np.min(ev))


def lam_fit(Mzz, S, lam):
    """b(lambda) and the conditioning diagnostics, or None if degenerate.

    At lambda = 1 this IS run_stacked_eiv.fit with shared=True: Mxx - Sxx and
    Mxt - Sxt are the same matrices. The equality is asserted in main() on real data
    rather than trusted.
    """
    Mxx = Mzz[1:, 1:]
    Mxt = Mzz[1:, 0]
    Sxx = S[1:, 1:]
    Sxt = S[1:, 0]
    A = Mxx - lam * Sxx
    b = Mxt - lam * Sxt
    ev = np.linalg.eigvalsh((A + A.T) / 2.0)
    base = np.linalg.eigvalsh((Mxx + Mxx.T) / 2.0)
    det = A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]
    pd = bool(ev.min() > 0)
    out = {"min_eig": float(ev.min()),
           "min_eig_ratio": float(ev.min() / base.min()) if base.min() > 0 else None,
           "positive_definite": pd}
    if not np.isfinite(det) or abs(det) < 1e-18 or A[0, 0] <= 0 or A[1, 1] <= 0:
        out["coef"] = None
        return out
    try:
        coef = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        out["coef"] = None
        return out
    out["coef"] = (float(coef[0]), float(coef[1]))
    return out


def lam_value(setting, lh, n_rows, p=2):
    """The lambda a setting asks for, given this pair's lambda-hat and row count."""
    if setting == "ols":
        return 0.0
    if setting == "current":
        return 1.0
    if lh is None:
        return None
    if setting == "ml":
        return lh
    shrink = {"fuller_1": 1.0, "fuller_4": 4.0}[setting]
    return lh - shrink / max(n_rows - p, 1)


def family_fits(data, stems):
    """{setting: {pair: (alpha, beta)}} plus the per-pair diagnostics, over one design."""
    coef: dict = {s: {} for s in LAMBDA_SETTINGS}
    diag: dict = {}
    for key, byitem in data.items():
        got = pair_moments(byitem, stems)
        if got is None:
            continue
        Mzz, S, n_rows, n_items = got
        lh = lambda_hat(Mzz, S)
        diag[key] = {"lambda_hat": lh, "n_rows": n_rows, "n_items": n_items,
                     "by_setting": {}}
        for s in LAMBDA_SETTINGS:
            lam = lam_value(s, lh, n_rows)
            if lam is None:
                continue
            f = lam_fit(Mzz, S, lam)
            diag[key]["by_setting"][s] = {
                "lambda": lam, "min_eig_ratio": f["min_eig_ratio"],
                "positive_definite": f["positive_definite"],
                "degenerate": f["coef"] is None}
            if f["coef"] is not None:
                coef[s][key] = f["coef"]
    return coef, diag


def _summary(coef):
    if not coef:
        return None
    a = np.array([v[0] for v in coef.values()])
    b = np.array([v[1] for v in coef.values()])
    return {"n_pairs": int(a.size), "budget": float(np.median(a + b)),
            "alpha": float(np.median(a)), "beta": float(np.median(b)),
            "absdiff": float(np.median(np.abs(a - b))),
            "signed_diff": float(np.median(a - b))}


# --------------------------------------------------------------------------
# planted designs, for the lambda choice and for the blend variance
# --------------------------------------------------------------------------

def planted_designs(arm, side, plan, baseline, reps, rng):
    """Yield (rep, design) by regrouping planted_replay.draws per replication.

    A six-line regrouping of the shared replay. run_estimator_2x2.py groups the same
    stream differently because it needs per-cell fits interleaved with the stacked
    design; what is shared -- the replay itself and the draw order -- lives in draws().
    """
    design: dict = collections.defaultdict(dict)
    cur = None
    for d in arm.draws(side, plan, baseline, reps, rng):
        if cur is None:
            cur = d.rep
        elif d.rep != cur:
            yield cur, design
            design = collections.defaultdict(dict)
            cur = d.rep
        if d.ok:
            design[d.key][d.stem] = (d.u, d.v, d.t, d.VA, d.VB, d.Vpop, d.Vpair)
    if cur is not None:
        yield cur, design


def planted_bias(arm, side, reps, rng, baseline="shared"):
    """{setting: summed |recovered budget - truth| over the two anchors}.

    THE LAMBDA CHOICE RULE, and it runs before any real budget is read at any setting
    other than 1. Pre-registered.
    """
    per: dict = {s: {} for s in LAMBDA_SETTINGS}
    lam_hats: dict = {}
    for plant, (truth_pair, truth_budget) in PLANT_ANCHORS.items():
        got: dict = {s: [] for s in LAMBDA_SETTINGS}
        lh: list = []
        for _rep, design in planted_designs(arm, side, truth_pair, baseline, reps,
                                            rng):
            stems = sorted({s for d in design.values() for s in d})
            coef, diag = family_fits(design, stems)
            lh.extend([v["lambda_hat"] for v in diag.values()
                       if v["lambda_hat"] is not None])
            for s in LAMBDA_SETTINGS:
                sm = _summary(coef[s])
                if sm:
                    got[s].append(sm["budget"])
        lam_hats[plant] = float(np.median(lh)) if lh else None
        for s in LAMBDA_SETTINGS:
            if got[s]:
                per[s][plant] = {"recovered": float(np.median(got[s])),
                                 "truth": truth_budget,
                                 "bias": float(np.median(got[s])) - truth_budget}
    out = {}
    for s in LAMBDA_SETTINGS:
        if len(per[s]) == len(PLANT_ANCHORS):
            out[s] = {"by_plant": per[s],
                      "total_abs_bias": float(sum(abs(v["bias"])
                                                  for v in per[s].values()))}
    return out, lam_hats


def blend_difference_variance(arm, side, reps, rng, baseline="shared"):
    """{pair: Var(alpha - beta)} from the blend plant's across-replication spread.

    At a symmetric planted truth the realised spread of (alpha-hat - beta-hat) IS the
    noise in the difference, which is what the debiased split subtracts. A planted
    variance, not a bootstrap one.
    """
    diffs: dict = collections.defaultdict(list)
    for _rep, design in planted_designs(arm, side, (0.5, 0.5), baseline, reps, rng):
        stems = sorted({s for d in design.values() for s in d})
        coef, _diag = family_fits(design, stems)
        for key, (a, b) in coef["current"].items():
            diffs[key].append(a - b)
    return {k: float(np.var(v, ddof=1)) for k, v in diffs.items() if len(v) >= 10}


# --------------------------------------------------------------------------
# diagnostic 3
# --------------------------------------------------------------------------

def folded(coef, var_by_pair, stems, data, rng, n_boot):
    """The signed statistic, the bootstrap's own bias, and the debiased split D."""
    keys = sorted(coef)
    if not keys:
        return None
    a = np.array([coef[k][0] for k in keys])
    b = np.array([coef[k][1] for k in keys])

    def debias(ks, al, be):
        out = []
        for k, x, y in zip(ks, al, be, strict=True):
            v = var_by_pair.get(k)
            if v is None:
                continue
            out.append(np.sqrt(max((x - y) ** 2 - v, 0.0)))
        return np.array(out)

    point = {"absdiff": float(np.median(np.abs(a - b))),
             "signed": float(np.median(a - b))}
    d0 = debias(keys, a, b)
    point["debiased"] = float(np.median(d0)) if d0.size else None
    point["n_pairs_debiased"] = int(d0.size)

    uniq = np.asarray(sorted(stems))
    reps: dict = {"absdiff": [], "signed": [], "debiased": []}
    distinct, items_per_pair = [], []
    for _ in range(n_boot):
        drawn = list(rng.choice(uniq, size=len(uniq), replace=True))
        distinct.append(len(set(drawn)))
        c, dg = family_fits(data, drawn)
        got = c["current"]
        if not got:
            continue
        ks = sorted(got)
        al = np.array([got[k][0] for k in ks])
        be = np.array([got[k][1] for k in ks])
        reps["absdiff"].append(float(np.median(np.abs(al - be))))
        reps["signed"].append(float(np.median(al - be)))
        dd = debias(ks, al, be)
        if dd.size:
            reps["debiased"].append(float(np.median(dd)))
        items_per_pair.append(float(np.median([v["n_items"]
                                               for v in dg.values()])) if dg else np.nan)

    out = {"_n_boot": n_boot,
           "median_distinct_stems_per_replicate": float(np.median(distinct)),
           "n_stems": int(uniq.size),
           "median_items_per_pair_in_replicate": float(np.nanmedian(items_per_pair)),
           "median_items_per_pair_full": float(np.median(
               [v["n_items"] for v in family_fits(data, sorted(stems))[1].values()]))}
    for name in ("absdiff", "signed", "debiased"):
        arr = np.asarray(reps[name], float)
        if arr.size < 2 or point.get(name) is None:
            continue
        lo, hi = np.percentile(arr, [2.5, 97.5])
        pt = point[name]
        out[name] = {
            "point": pt, "ci": [float(lo), float(hi)],
            "bootstrap_mean": float(arr.mean()),
            "bootstrap_bias": float(arr.mean() - pt),
            "point_inside_own_interval": bool(lo <= pt <= hi),
            "shortfall_below_lower": float(max(lo - pt, 0.0)),
            "n_boot": int(arr.size)}
    return out


# --------------------------------------------------------------------------

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=sorted(ARMS), default="gemma_c")
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--plant-reps", type=int, default=100)
    args = ap.parse_args()

    slug, label, _c = ARMS[args.arm]
    out_path = pathlib.Path(args.out or OUT[args.arm])
    cfg = yaml.safe_load(CONFIG.read_text())
    rng = np.random.default_rng(int(cfg["seed"]) + 131)

    basis = HEADLINE_BASIS[args.arm]
    cells = (headline_cells(CELLS[args.arm]) if basis.endswith("leave-3-out")
             else _all_cells(CELLS[args.arm]))
    stems = sorted({c[2] for c in cells})
    print("=" * 92)
    print(f"STACKED DIAGNOSTICS -- {label}   item basis {basis}")
    print("=" * 92)

    model = build_model(slug, cells)
    human = build_human(cfg, cells)

    out = {
        "_preregistered": ("docs/PILOT.md, 'the three diagnostics that decide whether "
                           "the stacked split can be quoted' (2026-10-06)"),
        "_prompted_by": ("docs/reviews/2026-10-06-reviewer-answers.md, answer 3; "
                         "Phase A item 3 of "
                         "docs/reviews/2026-10-06-answers-plan.md"),
        "_arm": slug, "_arm_label": label, "_cells": CELLS[args.arm],
        "_item_basis": basis, "_run_basis": bases_for("results/gen", [slug]),
        "_n_stems": len(stems), "_n_cells": len(cells),
        "_thresholds": {"cross_moment_tolerance": CROSS_MOMENT_TOLERANCE,
                        "budget_move_to_explain": BUDGET_MOVE_TO_EXPLAIN,
                        "fold_shortfall_to_explain": FOLD_SHORTFALL_TO_EXPLAIN},
    }

    # ---- the family on real data, and the reproduction check -------------
    coef_m, diag_m = family_fits(model, stems)
    coef_h, diag_h = family_fits(human, stems)
    both = sorted(set(coef_m["current"]) & set(coef_h["current"]))
    committed = json.loads(pathlib.Path(STACKED[args.arm]).read_text())
    ce = committed["estimates"]["shared_baseline"]
    mb = float(np.median([coef_m["current"][k][0] + coef_m["current"][k][1]
                          for k in both]))
    hb = float(np.median([coef_h["current"][k][0] + coef_h["current"][k][1]
                          for k in both]))
    # REFUSE to report unless lambda = 1 reproduces the committed estimator exactly.
    # Not a tolerance: the two are the same arithmetic on the same inputs, and if they
    # differ the family is not the family the paper reports.
    for name, got, want in (("model budget", mb, ce["model_budget"]["point"]),
                            ("human budget", hb, ce["human_budget"]["point"])):
        if abs(got - want) > 1e-9:
            print(f"  REFUSING: lambda=1 {name} {got!r} does not reproduce the "
                  f"committed {want!r}")
            return 1
    print(f"  lambda=1 reproduces the committed stacked estimator exactly "
          f"(model {mb:.4f}, human {hb:.4f}, {len(both)} pairs)")
    out["_reproduces_committed"] = {"model_budget": mb, "human_budget": hb,
                                    "n_pairs": len(both)}

    # ---- diagnostic 1 ----------------------------------------------------
    two = pathlib.Path(TWOBYTWO[args.arm])
    d1 = {"_source": str(two), "_what": (
        "the planted budget the stacked estimator recovers under both corrections. If "
        "the numerator correction were missing, the full correction would overshoot and "
        "the naive one would undershoot")}
    if two.exists():
        J = json.loads(two.read_text())
        plants = J["plants"]["shared"]
        worst = 0.0
        for plant, truth in (("collapse", 1.0), ("additive", 2.0)):
            row = plants[plant]["model"]["stacked"]
            d1[plant] = {"truth": truth}
            for corr in ("shared_baseline", "naive"):
                got = row.get(corr)
                if got is None:
                    continue
                v = got["mc"]["budget"]["point"]
                d1[plant][corr] = {"recovered": v, "bias": v - truth}
                if corr == "shared_baseline":
                    worst = max(worst, abs(v - truth))
        d1["worst_abs_bias_full_correction"] = worst
        d1["tolerance"] = CROSS_MOMENT_TOLERANCE
        d1["verdict"] = ("CROSS-MOMENT PRESENT" if worst <= CROSS_MOMENT_TOLERANCE
                         else "CROSS-MOMENT SUSPECT")
        print(f"\n  DIAGNOSTIC 1: worst planted-budget bias under the full correction "
              f"{worst:.4f} against {CROSS_MOMENT_TOLERANCE} -> {d1['verdict']}")
        for plant in ("collapse", "additive"):
            r = d1[plant]
            print(f"    {plant:<9} truth {r['truth']:.1f}  full "
                  f"{r.get('shared_baseline', {}).get('recovered', float('nan')):.4f}"
                  f"  naive "
                  f"{r.get('naive', {}).get('recovered', float('nan')):.4f}")
    else:
        d1["verdict"] = "NOT RUN -- the 2x2 artefact does not exist yet"
        print(f"\n  DIAGNOSTIC 1: {d1['verdict']}")
    out["diagnostic_1_cross_moment"] = d1

    # ---- diagnostic 2 ----------------------------------------------------
    arm = ArmReplay(args.arm, cfg, want_human=False)
    bias, plant_lh = planted_bias(arm, "model", args.plant_reps, rng)
    chosen = min(bias, key=lambda s: bias[s]["total_abs_bias"]) if bias else "current"
    print(f"\n  DIAGNOSTIC 2: lambda chosen by PLANTED bias, before any real budget is "
          f"read")
    for s in LAMBDA_SETTINGS:
        if s not in bias:
            continue
        r = bias[s]
        print(f"    {s:<9} collapse {r['by_plant']['collapse']['recovered']:.4f} "
              f"additive {r['by_plant']['additive']['recovered']:.4f}   total |bias| "
              f"{r['total_abs_bias']:.4f}" + ("   <-- CHOSEN" if s == chosen else ""))

    lh = np.array([v["lambda_hat"] for v in diag_m.values()
                   if v["lambda_hat"] is not None])
    real = {s: _summary(coef_m[s]) for s in LAMBDA_SETTINGS}
    real_h = {s: _summary(coef_h[s]) for s in LAMBDA_SETTINGS}
    move = None
    if real.get(chosen) and real.get("current"):
        move = real[chosen]["budget"] - real["current"]["budget"]
    d2 = {
        "lambda_hat": {"median": float(np.median(lh)), "q25": float(np.quantile(lh, .25)),
                       "q75": float(np.quantile(lh, .75)),
                       "share_below_one": float(np.mean(lh < 1.0)),
                       "min": float(lh.min()), "max": float(lh.max()),
                       "n_pairs": int(lh.size)},
        "lambda_hat_on_plants": plant_lh,
        "planted_bias": bias, "chosen_setting": chosen,
        "_choice_rule": ("the setting with the smallest summed |bias| on the collapse "
                         "and additive anchors, chosen before its effect on any real "
                         "budget was read"),
        "real_model": real, "real_human": real_h,
        "budget_move_from_current": move,
        "conditioning": {
            s: {"median_min_eig_ratio": float(np.median(
                    [v["by_setting"][s]["min_eig_ratio"]
                     for v in diag_m.values()
                     if s in v["by_setting"]
                     and v["by_setting"][s]["min_eig_ratio"] is not None])),
                "share_not_positive_definite": float(np.mean(
                    [not v["by_setting"][s]["positive_definite"]
                     for v in diag_m.values() if s in v["by_setting"]])),
                "share_degenerate": float(np.mean(
                    [v["by_setting"][s]["degenerate"]
                     for v in diag_m.values() if s in v["by_setting"]]))}
            for s in LAMBDA_SETTINGS},
    }
    if chosen == "current":
        d2["verdict"] = "ALREADY RIGHT"
    elif move is not None and move <= -BUDGET_MOVE_TO_EXPLAIN:
        d2["verdict"] = "EXPLAINED"
    else:
        d2["verdict"] = "NOT EXPLAINED"
    d2["_verdict_basis"] = (
        f"the chosen setting moves the stacked model budget by {move} against a "
        f"pre-registered {BUDGET_MOVE_TO_EXPLAIN} downward; the threshold was set from "
        f"Mistral B's excess and is applied to every arm")
    print(f"    lambda-hat on real data: median {d2['lambda_hat']['median']:.4f} "
          f"[{d2['lambda_hat']['q25']:.4f}, {d2['lambda_hat']['q75']:.4f}]   "
          f"share below one {d2['lambda_hat']['share_below_one']:.1%}")
    for s in LAMBDA_SETTINGS:
        r = real.get(s)
        if r:
            print(f"    real model, {s:<9} budget {r['budget']:+.4f}  a/b "
                  f"{r['alpha']:+.3f}/{r['beta']:+.3f}  |a-b| {r['absdiff']:.4f}  "
                  f"pairs {r['n_pairs']}  notPD "
                  f"{d2['conditioning'][s]['share_not_positive_definite']:.1%}")
    print(f"    VERDICT {d2['verdict']}  (move {move})")
    out["diagnostic_2_lambda"] = d2

    # ---- diagnostic 3 ----------------------------------------------------
    var_by_pair = blend_difference_variance(arm, "model", args.plant_reps, rng)
    f = folded(coef_m["current"], var_by_pair, stems, model, rng, args.n_boot)
    d3 = {"model": f, "_variance_source": (
        "per group pair, the across-replication variance of (alpha - beta) under the "
        f"blend plant at {args.plant_reps} replications -- a planted variance, not a "
        "bootstrap one"),
        "_n_pairs_with_variance": len(var_by_pair)}
    if f:
        signed_ok = f.get("signed", {}).get("point_inside_own_interval")
        fold_bias = f.get("absdiff", {}).get("bootstrap_bias")
        shortfall = f.get("absdiff", {}).get("shortfall_below_lower", 0.0)
        if not f.get("absdiff", {}).get("point_inside_own_interval", True):
            if signed_ok and fold_bias is not None \
                    and fold_bias >= FOLD_SHORTFALL_TO_EXPLAIN:
                d3["verdict"] = "EXPLAINED"
            elif not signed_ok:
                d3["verdict"] = "NOT EXPLAINED"
            else:
                d3["verdict"] = "PARTIAL"
        else:
            d3["verdict"] = "NO ANOMALY ON THIS ARM"
        d3["_verdict_basis"] = {
            "signed_point_inside_own_interval": signed_ok,
            "folded_bootstrap_bias": fold_bias,
            "folded_shortfall_below_lower": shortfall,
            "threshold": FOLD_SHORTFALL_TO_EXPLAIN}
        print(f"\n  DIAGNOSTIC 3: distinct stems per replicate "
              f"{f['median_distinct_stems_per_replicate']:.0f} of {f['n_stems']}, "
              f"items per pair {f['median_items_per_pair_in_replicate']:.0f} against "
              f"{f['median_items_per_pair_full']:.0f} in the full sample")
        for name in ("absdiff", "signed", "debiased"):
            g = f.get(name)
            if not g:
                continue
            print(f"    {name:<9} point {g['point']:+.4f} "
                  f"[{g['ci'][0]:+.4f}, {g['ci'][1]:+.4f}]  boot mean "
                  f"{g['bootstrap_mean']:+.4f}  bias {g['bootstrap_bias']:+.4f}  "
                  f"inside own interval {g['point_inside_own_interval']}")
        print(f"    VERDICT {d3['verdict']}")
    out["diagnostic_3_folded"] = d3

    if out_path.exists():
        print(f"\n  REFUSING to overwrite {out_path} -- results are append-only")
        return 1
    out_path.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
