#!/usr/bin/env python
"""Where does the planted additive budget of 2 lose 0.25? A 2x2 ablation.

PROMPTED BY docs/reviews/2026-10-12-external-review.md: the committed replay
plants an additive truth (alpha = beta = 1, budget 2) and recovers 1.753 on the
human side (\\PlantedAdditiveHuman, results/pilot/planted_additive.json field
`results/depth0/additive/human/point`). The paper attributes the shortfall on
BOTH sides to "finite generations". That cannot be the human cause: a survey has
no generations, and the human single-feature cells carry a mean effective n in
the thousands, so errors-in-variables attenuation from the regressors should be
close to nil. Something else removes 12% of the planted effect, and because the
near-equality of the two sides' attenuation (differential 0.031) is what licenses
the paper's paired comparison, the cause is load-bearing rather than cosmetic.

THE HYPOTHESIS ON TRIAL. `run_planted_additive.plant_fits` builds the planted
truth as `pm + alpha*sA + beta*sB` and then pushes it through
`idcollapse.groundtruth._simplex_project`. At alpha = beta = 1 the two steering
vectors can drive a shared option negative, and the vector is then CLIPPED back
onto the probability simplex. Clipping shortens the planted effect before any
noise is added, so the recovered budget is below 2 BY CONSTRUCTION rather than by
estimation error. The human side clips on 7.7% of headline cells against the
model side's 0.3% (results/pilot/saturation.json,
`arms/gemma_c/clipping_falsification/human_clip_over_model` = 23.5), which is why
the hypothesis points at the human limb specifically.

THE TWO FACTORS, and the one honest compromise.
-----------------------------------------------
(1) PROJECTION. `projected` is the committed behaviour: clip the planted truth
    onto the simplex and replay every cell. `unclipped` EXCLUDES from the replay
    any cell whose planted truth leaves the simplex.

    There is no literal "do not project" arm. A planted truth with a negative
    component is not a distribution, so nothing can be sampled from it and no
    regressand exists. Dropping the cells where the construction is invalid is
    therefore the correct ablation: it measures the recovered budget on the
    subset where the planted truth IS the planted truth. The cost is stated
    rather than hidden -- the two arms run on different cell sets, so the
    projection contrast is a contrast across subsets and not a within-cell
    effect. `clipping_diagnostic` reports the clipped subset's own recovered
    budget and the median length of planted effect that clipping removes, which
    is the within-cell version of the same question.

(2) REGRESSOR NOISE. `noisy` is the committed behaviour: the single-feature
    regressors handed to the fit are independently re-noised copies of the
    measured vectors (jittered from the measured delta pool on the model side,
    redrawn multinomially at each cell's effective n on the human side).
    `exact` hands the fit the measured vectors vA and vB themselves, so
    regressor noise is zero while the regressand stays noisy. That isolates the
    errors-in-variables attenuation, which is the mechanism the reviewer
    correctly expects to be negligible on the human side.

Four recovered budgets per side, both sides, one basis (`depth0`, the headline),
one plant (the additive truth).

WHY THIS IS NOT A SECOND COPY OF THE REPLAY LOOP. A near-copy of `plant_fits` is
the exact defect class this repository has already recorded, so `ablation_fits`
below is a strict generalisation of it and `tests/test_attenuation_ablation.py`
asserts that at (projected, noisy) it returns BIT-IDENTICAL stems, values and
clip rate to the committed `plant_fits` given the same generator, on both sides.
If that test passes, the committed configuration of this ablation and the
committed artefact are the same replay, and the only remaining difference is the
Monte Carlo draw. The draw order inside a cell is part of the contract: pair,
single A, single B, in cell order, per repetition.

THE DECOMPOSITION, and what it cannot do. Writing P/U for projected/unclipped and
N/E for noisy/exact, the reported components are

    total shortfall        = 2 - P_N          (the committed configuration's)
    projection             = U_E - P_E        (at exact regressors)
    regressor noise        = U_E - U_N        (at unclipped cells)
    residual, unexplained  = 2 - U_E
    interaction            = total - (projection + regressor noise + residual)

The interaction term is reported rather than absorbed: the two factors are not
orthogonal, and the alternative marginals (`projection_at_noisy`,
`regressor_noise_at_projected`) are reported too so that no single slice of the
square carries the reading alone.

THE READING WAS FIXED BEFORE THE RUN. Projection EXPLAINS the human shortfall if
it accounts for at least 80% of it, PARTLY EXPLAINS it at 20% or more, and DOES
NOT EXPLAIN it below 20%. A negative result is the finding, not a failure.

SEEDS. One generator per (side, projection, regressor), plus one for each
bootstrap, derived as sha256(config_seed : "attenuation_ablation" : ...) per the
convention in CLAUDE.md, so the config seed controls the run, every arm draws
independently, and the order the square is evaluated in cannot move a number.

REPS. Taken from the committed artefact's own `_reps` field rather than from this
script's own default, because item 1 of the verification is a comparison against
that artefact's point estimate and a different repetition count would make the
comparison not like for like. `run_planted_additive.py`'s FLAG default is 20; the
committed run was made at 25.

Append-only: writes to --out, never mutates an existing artefact.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import pathlib
import sys
from typing import NamedTuple

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from run_collapse_floor import stem_boot
from run_mixture_baseline import CONFIG, SLUG
from run_planted_additive import (ADDITIVE_TRUTH, PLANTS_BY_TRUTH, _draw,
                                  build_plant_setup, jitter)

from idcollapse.geometry import decompose_with_residual
from idcollapse.groundtruth import _simplex_project
from idcollapse.provenance import bases_for

# The committed artefact this ablation decomposes. Read, never written.
PLANTED = pathlib.Path("results/pilot/planted_additive.json")
BASIS = "depth0"
TRUTH_NAME = "additive"

PROJECTIONS = ("projected", "unclipped")
REGRESSORS = ("noisy", "exact")
SIDES = ("model", "human")

# Fixed before the run; see the module docstring. Shares of the committed
# configuration's total shortfall from 2.
EXPLAINS_SHARE, PARTLY_SHARE = 0.80, 0.20


class Replay(NamedTuple):
    """One arm of the square, replayed over the headline cell set.

    `clipped_flags` is aligned with `values`: True where that fit's planted
    truth had to be clipped. It is all-False in the `unclipped` arms by
    construction, and it is what lets the clipped subset be scored on its own.

    `shrinkage` maps each clipped cell to the share of its planted effect length
    that SURVIVES the clip, ||p_true - pm|| / ||planted - pm||. Deterministic in
    the cell, so it is recorded once however many repetitions run.
    """

    stems: list
    values: list
    clip_rate: float
    drop_rate: float
    n_candidates: int
    n_clipped: int
    clipped_flags: list
    shrinkage: dict


def ablation_rng(seed, *parts) -> np.random.Generator:
    """One independent generator per labelled arm, derived from the config seed."""
    tag = ":".join(["attenuation_ablation", *(str(p) for p in parts)])
    h = hashlib.sha256(f"{seed}:{tag}".encode()).hexdigest()
    return np.random.default_rng(int(h[:16], 16))


class CellVectors(NamedTuple):
    """The resolved regressand baseline, tracers and effective counts for a cell."""

    pm: np.ndarray
    vA: np.ndarray
    vB: np.ndarray
    nA: float
    nB: float
    n_pair: float


def cell_vectors(setup, side, pop, cell):
    """(pm, vA, vB, nA, nB, n_pair) for one headline cell, or None to skip it.

    Hoisted out of the replay loop so that `ablation_fits` and
    `regressor_noise_mechanism` resolve a cell's vectors through ONE piece of
    code. Every rejection here is a plain skip in the committed `plant_fits`, so
    returning None is exactly equivalent to its `continue` -- and the bit-identity
    test is what keeps that true rather than merely intended.

    The effective counts are meaningless on the model side (its noise is a
    measured delta pool, not a multinomial), and are returned as nan there so
    that nothing can quietly use them as if they were sample sizes.
    """
    key, item, _stem, k = cell
    parts = key.split("|")
    skey = "|".join(sorted(parts))
    if side == "model":
        if item not in pop:
            return None
        a, b = setup.d1.get((parts[0], item)), setup.d1.get((parts[1], item))
        if a is None or b is None:
            return None
        pm = pop[item][0]
        if not (len(a[0]) == len(b[0]) == len(pm) == k):
            return None
        nan = float("nan")
        return CellVectors(pm, a[0], b[0], nan, nan, nan)
    if item not in setup.hpop or (skey, item) not in setup.h2:
        return None
    hA, hB = setup.h1.get((parts[0], item)), setup.h1.get((parts[1], item))
    if hA is None or hB is None:
        return None
    pm = setup.hpop[item][0]
    if not (len(hA[0]) == len(hB[0]) == len(pm) == k):
        return None
    return CellVectors(pm, hA[0], hB[0], hA[1], hB[1],
                       setup.h2[(skey, item)][1])


def regressor_noise_mechanism(setup, side, pop):
    """A CLOSED-FORM companion to the measured regressor-noise component.

    The reviewer's objection is an argument about magnitudes: the human
    single-feature cells carry an effective n in the thousands, so the regressors
    ought to be nearly exact and errors-in-variables attenuation ought to be
    nil. The measured ablation can agree or disagree with that, but it cannot
    explain it, so this computes the magnitudes the argument turns on from the
    vectors themselves, with no replay and no draws.

    What matters is never n on its own: it is the regressor's noise RELATIVE TO
    THE STEERING SIGNAL it is meant to carry. So this reports, per side,

      median ||s||  : the length of the steering vectors vA - pm and vB - pm,
                      pooled over both features and every headline cell
      median ||e||  : the length of one regressor's measurement error, analytic
                      on the human side -- sqrt(sum_j p_j (1 - p_j) / n) for a
                      multinomial mean at that cell's own effective n -- and
                      empirical on the model side, the median length of a
                      measured delta scaled to an R1-run mean
      snr           : the ratio of the two
      attenuation   : snr^2 / (1 + snr^2), the FIRST-ORDER errors-in-variables
                      factor for one regressor, and 2x it as an implied budget

    The attenuation factor is first order and is labelled as such: it is the
    single-regressor classical result, and the real fit has two correlated
    regressors with correlated errors. It is here to be compared against the
    measured `regressor_noise` component, not to replace it -- a closed form
    that lands near the measurement is evidence the measurement is reading what
    it claims to read, and one that lands far away is a warning.
    """
    sig, noi, neff = [], [], []
    for cell in setup.cells:
        k = cell[3]
        cv = cell_vectors(setup, side, pop, cell)
        if cv is None:
            continue
        pm = cv.pm
        for v, n in ((cv.vA, cv.nA), (cv.vB, cv.nB)):
            sig.append(float(np.linalg.norm(v - pm)))
            if side == "human":
                if not n or n <= 0:
                    continue
                noi.append(float(np.sqrt((v * (1.0 - v)).sum() / n)))
                neff.append(float(n))
            else:
                rows = setup.pool1.get(k)
                if rows is None or len(rows) == 0:
                    continue
                noi.append(float(np.median(np.linalg.norm(rows, axis=1))
                                 / np.sqrt(setup.R1)))
    if not sig or not noi:
        return None
    s, e = float(np.median(sig)), float(np.median(noi))
    snr = s / e if e > 0 else float("inf")
    lam = snr ** 2 / (1.0 + snr ** 2)
    out = {
        "n_tracers": len(sig),
        "median_steering_norm": s,
        "median_regressor_error_norm": e,
        "regressor_snr": snr,
        "first_order_attenuation_factor": lam,
        "implied_budget_first_order": 2.0 * lam,
        "error_source": ("analytic multinomial at each cell's own effective n"
                         if side == "human" else
                         "measured delta pool, scaled to an R1-run mean"),
    }
    if neff:
        out["effective_n"] = {"median": float(np.median(neff)),
                              "mean": float(np.mean(neff)),
                              "min": float(np.min(neff)),
                              "max": float(np.max(neff))}
    return out


def ablation_fits(setup, side, pop, plant, reps, rng, *,
                  projection="projected", regressor="noisy"):
    """`run_planted_additive.plant_fits`, generalised over the two factors.

    At (projection="projected", regressor="noisy") this is the committed replay,
    draw for draw -- pinned by
    tests/test_attenuation_ablation.py::test_committed_corner_is_bit_identical.

    projection : "projected" clips the planted truth onto the simplex and keeps
                 the cell (committed). "unclipped" drops any cell whose planted
                 truth leaves the simplex, so the budget is measured only where
                 the construction is valid. The drop happens BEFORE any draw.
    regressor  : "noisy" re-noises the single-feature regressors (committed).
                 "exact" hands the fit the measured vA and vB unchanged, so
                 regressor noise is zero and the regressand stays noisy.
    """
    if projection not in PROJECTIONS:
        raise ValueError(f"projection must be one of {PROJECTIONS}")
    if regressor not in REGRESSORS:
        raise ValueError(f"regressor must be one of {REGRESSORS}")
    a_true, b_true = plant
    stems, vals, flags = [], [], []
    clipped = dropped = n_try = 0
    shrinkage: dict = {}
    for _rep in range(reps):
        for cell in setup.cells:
            key, item, stem, k = cell
            cv = cell_vectors(setup, side, pop, cell)
            if cv is None:
                continue
            pm, vA, vB = cv.pm, cv.vA, cv.vB
            sA, sB = vA - pm, vB - pm
            planted = pm + a_true * sA + b_true * sB
            p_true, was_clipped = _simplex_project(planted)
            clipped += bool(was_clipped)
            n_try += 1
            if was_clipped:
                built = float(np.linalg.norm(planted - pm))
                kept = float(np.linalg.norm(p_true - pm))
                shrinkage.setdefault(f"{key}|{item}",
                                     kept / built if built > 0 else float("nan"))
                if projection == "unclipped":
                    dropped += 1
                    continue
            if side == "model":
                p_obs = jitter(p_true, setup.pool2, k, setup.R2, rng)
                if regressor == "noisy":
                    ra = jitter(vA, setup.pool1, k, setup.R1, rng)
                    rb = jitter(vB, setup.pool1, k, setup.R1, rng)
                else:
                    ra, rb = vA, vB
            else:
                p_obs = _draw(p_true, cv.n_pair, rng)
                if regressor == "noisy":
                    ra = _draw(vA, cv.nA, rng)
                    rb = _draw(vB, cv.nB, rng)
                else:
                    ra, rb = vA, vB
            if p_obs is None or ra is None or rb is None:
                continue
            got = decompose_with_residual(p_obs - pm, ra - pm, rb - pm,
                                          collinearity_gate=setup.cgate)
            if got is None:
                continue
            stems.append(stem)
            vals.append(got[0] + got[1])
            flags.append(bool(was_clipped))
    return Replay(stems=stems, values=vals,
                  clip_rate=clipped / max(n_try, 1),
                  drop_rate=dropped / max(n_try, 1),
                  n_candidates=n_try, n_clipped=clipped,
                  clipped_flags=flags, shrinkage=shrinkage)


def shortfall_decomposition(points, truth=ADDITIVE_TRUTH):
    """Split `truth - P_N` into projection, regressor noise, residual, interaction.

    `points` is {(projection, regressor): recovered budget}. Pure; the shares are
    None when the total shortfall is zero, because a share of nothing is not zero
    but undefined.

    The signs are chosen so that every component is POSITIVE when it removes
    budget: a projection component of +0.1 means excluding the clipped cells
    raises the recovered budget by 0.1, i.e. clipping was costing 0.1.
    """
    p_n = float(points[("projected", "noisy")])
    p_e = float(points[("projected", "exact")])
    u_n = float(points[("unclipped", "noisy")])
    u_e = float(points[("unclipped", "exact")])
    total = truth - p_n
    projection = u_e - p_e
    regressor_noise = u_e - u_n
    residual = truth - u_e
    interaction = total - (projection + regressor_noise + residual)
    out = {
        "truth": float(truth),
        "committed_point": p_n,
        "total_shortfall": total,
        "projection": projection,
        "projection_at_noisy": u_n - p_n,
        "regressor_noise": regressor_noise,
        "regressor_noise_at_projected": p_e - p_n,
        "residual_unexplained": residual,
        "interaction": interaction,
        "points": {f"{pr}+{rg}": float(points[(pr, rg)])
                   for pr in PROJECTIONS for rg in REGRESSORS},
    }
    if total != 0:
        out["shares"] = {
            "projection": projection / total,
            "regressor_noise": regressor_noise / total,
            "residual_unexplained": residual / total,
            "interaction": interaction / total,
            "explained": (projection + regressor_noise + interaction) / total,
        }
    else:
        out["shares"] = None
    return out


def paired_stem_boot(arms, contrasts, rng, n_boot, stat=np.median):
    """Stem-clustered percentile CIs for CONTRASTS between arms (rule 4).

    `arms` is {name: (stems, values)}; `contrasts` is {label: {name: weight}}.
    Returns {label: {"point", "ci", "se", "n_boot", "excludes_zero"}}.

    ONE STEM MULTISET IS DRAWN PER REPLICATE AND APPLIED TO EVERY ARM, the same
    discipline run_calibration_linearity.clustered_fit_ci uses for its five-point
    fit and for the same reason: the arms are replayed over the same question
    stems, so resampling them independently would destroy the dependence between
    them and overstate the uncertainty of a difference. It is what makes the
    cross-side differential a paired quantity rather than a difference of two
    independent estimates.

    Arms need not share a cell set -- the `unclipped` arms deliberately do not --
    so each arm's stat is recomputed on whichever of its own cells the drawn
    stems select, and a replicate in which any arm loses every cell is dropped.
    """
    index, order = {}, set()
    for name, (stems, values) in arms.items():
        stems = np.asarray(stems)
        values = np.asarray(values, float)
        keep = np.isfinite(values)
        stems, values = stems[keep], values[keep]
        by = {s: np.flatnonzero(stems == s) for s in np.unique(stems)}
        index[name] = (by, values)
        order |= set(by)
    order = sorted(order)

    def combine(point):
        return {label: sum(w * point[n] for n, w in terms.items())
                for label, terms in contrasts.items()}

    full = {name: float(stat(values)) for name, (_by, values) in index.items()}
    points = combine(full)
    draws: dict = {label: [] for label in contrasts}
    for _ in range(n_boot):
        drawn = rng.choice(order, size=len(order), replace=True)
        pt, ok = {}, True
        for name, (by, values) in index.items():
            sel = [by[s] for s in drawn if s in by]
            if not sel:
                ok = False
                break
            pt[name] = float(stat(values[np.concatenate(sel)]))
        if not ok:
            continue
        for label, value in combine(pt).items():
            draws[label].append(value)
    out = {}
    for label, v in draws.items():
        v = np.asarray([x for x in v if np.isfinite(x)], float)
        if v.size == 0:
            out[label] = None
            continue
        lo, hi = np.percentile(v, [2.5, 97.5])
        out[label] = {"point": points[label], "ci": [float(lo), float(hi)],
                      "se": float(np.std(v, ddof=1)), "n_boot": int(v.size),
                      "excludes_zero": bool(lo > 0 or hi < 0)}
    return out


def committed_points(path=PLANTED):
    """(reps, {side: point}) from the committed artefact, for item 1 of the check.

    Read rather than typed, so the reproduction target cannot drift from the file
    it claims to reproduce, and so a regenerated `planted_additive.json` moves
    this check with it.
    """
    doc = json.loads(pathlib.Path(path).read_text())
    res = doc["results"][BASIS][TRUTH_NAME]
    return int(doc["_reps"]), {s: res[s] for s in SIDES}


def verdict(human_shares):
    """The reading fixed before the run. Projection's share of the human shortfall."""
    if human_shares is None:
        return {"name": "UNDEFINED -- no shortfall to decompose"}
    share = human_shares["projection"]
    if share >= EXPLAINS_SHARE:
        name = "PROJECTION EXPLAINS THE HUMAN SHORTFALL"
    elif share >= PARTLY_SHARE:
        name = "PROJECTION PARTLY EXPLAINS THE HUMAN SHORTFALL"
    else:
        name = "PROJECTION DOES NOT EXPLAIN THE HUMAN SHORTFALL"
    return {"name": name, "projection_share": share,
            "explains_gate": EXPLAINS_SHARE, "partly_gate": PARTLY_SHARE,
            "residual_unexplained_share": human_shares["residual_unexplained"]}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/pilot/attenuation_ablation.json")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--reps", type=int, default=None,
                    help="default: the committed artefact's own _reps, so that "
                         "the reproduction check is like for like")
    args = ap.parse_args()

    out_path = pathlib.Path(args.out)
    if out_path.exists():
        print(f"REFUSING to overwrite {out_path} -- results are append-only")
        return 1

    cfg = yaml.safe_load(CONFIG.read_text())
    seed = cfg["seed"]
    com_reps, com_points = committed_points()
    reps = com_reps if args.reps is None else args.reps
    plant = PLANTS_BY_TRUTH[ADDITIVE_TRUTH]

    print("=" * 78)
    print("ATTENUATION ABLATION -- projection x regressor noise on the additive plant")
    print(f"  basis {BASIS}   plant alpha={plant[0]} beta={plant[1]} "
          f"(truth {ADDITIVE_TRUTH})   reps {reps}   n_boot {args.n_boot:,}")
    print("=" * 78)

    setup, pop0, _popm = build_plant_setup(cfg, SLUG)

    arms: dict = {}
    replays: dict = {}
    points: dict = {side: {} for side in SIDES}
    for side in SIDES:
        arms[side] = {}
        for projection in PROJECTIONS:
            arms[side][projection] = {}
            for regressor in REGRESSORS:
                rng = ablation_rng(seed, side, projection, regressor)
                rep = ablation_fits(setup, side, pop0, plant, reps, rng,
                                    projection=projection, regressor=regressor)
                replays[(side, projection, regressor)] = rep
                brng = ablation_rng(seed, "boot", side, projection, regressor)
                g = stem_boot(rep.stems, rep.values, brng, n=args.n_boot,
                              stat=np.median)
                if g is None:
                    print(f"  {side} {projection} {regressor}: NO FITS")
                    continue
                g["truth"] = ADDITIVE_TRUTH
                g["bias"] = g["point"] - ADDITIVE_TRUTH
                g["n_fits"] = len(rep.values)
                g["n_cells_retained"] = int(len(rep.values) / max(reps, 1))
                g["n_candidates_per_rep"] = int(rep.n_candidates / max(reps, 1))
                g["clip_rate"] = rep.clip_rate
                g["drop_rate"] = rep.drop_rate
                # An ATOM AT THE TRUTH, and it is not cosmetic. The model's
                # regressand noise is a draw from a pool of MEASURED run-to-run
                # deltas, and a sizeable share of those deltas are exactly zero
                # -- two generations that agreed option for option. A zero delta
                # returns the planted budget exactly, so the median of a
                # symmetric, unbiased arm can land inside that tie block and
                # report a point of exactly 2 with a zero-width interval. That
                # is a property of the statistic and the pool, not precision,
                # and anything reading a model-side `exact` interval must see
                # this share next to it.
                g["share_exactly_at_truth"] = float(np.mean(
                    np.asarray(rep.values) == ADDITIVE_TRUTH))
                arms[side][projection][regressor] = g
                points[side][(projection, regressor)] = g["point"]
                print(f"  {side:<6} {projection:<10} {regressor:<6} -> "
                      f"{g['point']:.4f} [{g['ci'][0]:.4f}, {g['ci'][1]:.4f}]"
                      f"  bias {g['bias']:+.4f}  cells {g['n_cells_retained']:,}"
                      f"  clip {g['clip_rate']:.2%}  drop {g['drop_rate']:.2%}"
                      f"  tied at truth {g['share_exactly_at_truth']:.1%}")

    # ---- the magnitudes the reviewer's objection turns on ------------------
    mech = {}
    print("\n  regressor noise against steering signal, closed form, no replay:")
    for side in SIDES:
        m = regressor_noise_mechanism(setup, side, pop0)
        if m is None:
            continue
        mech[side] = m
        print(f"    {side:<6} median ||s|| {m['median_steering_norm']:.4f}"
              f"   median ||e|| {m['median_regressor_error_norm']:.4f}"
              f"   snr {m['regressor_snr']:.2f}"
              f"   implied budget {m['implied_budget_first_order']:.4f}")
        if "effective_n" in m:
            en = m["effective_n"]
            print(f"           effective n of the single cells: median "
                  f"{en['median']:,.0f}  mean {en['mean']:,.0f}  "
                  f"min {en['min']:,.0f}  max {en['max']:,.0f}")
    # a pool whose deltas are partly exact zeroes is what produces the tie atom
    zero = {int(k): float(np.mean(np.abs(v).sum(axis=1) == 0))
            for k, v in sorted(setup.pool1.items())}
    print(f"    model depth-1 delta pool, share of EXACTLY ZERO deltas by K: "
          f"{ {k: round(v, 3) for k, v in zero.items()} }")

    # ---- item 1: is the committed corner the committed configuration? ------
    print("\n  reproduction of the committed replay (projected + noisy):")
    repro = {}
    for side in SIDES:
        got = points[side].get(("projected", "noisy"))
        if got is None:
            continue
        com = com_points[side]
        diff = abs(got - com["point"])
        repro[side] = {
            "committed_point": com["point"], "committed_se": com["se"],
            "committed_ci": com["ci"], "ablation_point": got,
            "abs_diff": diff, "diff_in_committed_se": diff / com["se"],
            "within_committed_ci": bool(com["ci"][0] <= got <= com["ci"][1]),
            "committed_clip_rate": com["clip_rate"],
            "ablation_clip_rate": arms[side]["projected"]["noisy"]["clip_rate"],
            "clip_rate_identical": bool(
                com["clip_rate"]
                == arms[side]["projected"]["noisy"]["clip_rate"]),
        }
        r = repro[side]
        print(f"    {side:<6} committed {com['point']:.4f}  ablation {got:.4f}"
              f"  |diff| {diff:.4f} = {r['diff_in_committed_se']:.2f} SE"
              f"  clip identical {r['clip_rate_identical']}")

    # ---- the decomposition -------------------------------------------------
    decomp = {}
    for side in SIDES:
        if len(points[side]) == 4:
            decomp[side] = shortfall_decomposition(points[side])
    if len(decomp) == 2:
        keys = ("total_shortfall", "projection", "projection_at_noisy",
                "regressor_noise", "regressor_noise_at_projected",
                "residual_unexplained", "interaction")
        # SIGN CONVENTION, and it is uniform across this block though it does not
        # look it. The components are SHORTFALLS -- positive means budget lost --
        # so human-minus-model on a component is the same direction as
        # model-minus-human on a recovered budget, which is how the two
        # `at_<corner>` entries below are formed. Both therefore read "how much
        # more the human limb loses than the model limb", and
        # `differential/total_shortfall` and `differential/at_projected_noisy`
        # come out identical, which is the check that the convention holds.
        decomp["differential"] = {k: decomp["human"][k] - decomp["model"][k]
                                  for k in keys}
        decomp["differential"]["committed_differential_attenuation"] = abs(
            com_points["human"]["point"] - com_points["model"]["point"])
        decomp["differential"]["at_projected_noisy"] = (
            points["model"][("projected", "noisy")]
            - points["human"][("projected", "noisy")])
        decomp["differential"]["at_unclipped_exact"] = (
            points["model"][("unclipped", "exact")]
            - points["human"][("unclipped", "exact")])
    for side in SIDES:
        if side not in decomp:
            continue
        d = decomp[side]
        print(f"\n  {side} shortfall from {ADDITIVE_TRUTH}: "
              f"{d['total_shortfall']:.4f}")
        for k in ("projection", "regressor_noise", "interaction",
                  "residual_unexplained"):
            sh = d["shares"][k] if d["shares"] else float("nan")
            print(f"    {k:<22} {d[k]:+.4f}  ({sh:+.1%} of the shortfall)")

    # ---- paired intervals on the contrasts ---------------------------------
    flat = {f"{side}|{pr}|{rg}": (r.stems, r.values)
            for (side, pr, rg), r in replays.items() if r.values}
    contrasts = {}
    for side in SIDES:
        p = f"{side}|projected|"
        u = f"{side}|unclipped|"
        contrasts[f"{side}/projection"] = {u + "exact": 1.0, p + "exact": -1.0}
        contrasts[f"{side}/regressor_noise"] = {u + "exact": 1.0,
                                                u + "noisy": -1.0}
        contrasts[f"{side}/unclipped_exact"] = {u + "exact": 1.0}
    contrasts["differential/at_projected_noisy"] = {
        "model|projected|noisy": 1.0, "human|projected|noisy": -1.0}
    contrasts["differential/at_unclipped_exact"] = {
        "model|unclipped|exact": 1.0, "human|unclipped|exact": -1.0}
    contrasts["differential/projection"] = {
        "human|unclipped|exact": 1.0, "human|projected|exact": -1.0,
        "model|unclipped|exact": -1.0, "model|projected|exact": 1.0}
    missing = {n for terms in contrasts.values() for n in terms} - set(flat)
    cci = {}
    if missing:
        print(f"\n  SKIPPING contrast intervals -- arms missing: {sorted(missing)}")
    else:
        cci = paired_stem_boot(flat, contrasts,
                               ablation_rng(seed, "contrast_boot"), args.n_boot)
        # The residual is 2 - U_E, so its interval is the U_E interval reflected
        # about 2 rather than a separately bootstrapped quantity. Derived here
        # instead of inside the bootstrap so that the resampled contrasts stay
        # plain linear combinations of arm statistics.
        for side in SIDES:
            c = cci.get(f"{side}/unclipped_exact")
            if not c:
                continue
            cci[f"{side}/residual_unexplained"] = {
                "point": ADDITIVE_TRUTH - c["point"],
                "ci": [ADDITIVE_TRUTH - c["ci"][1], ADDITIVE_TRUTH - c["ci"][0]],
                "se": c["se"], "n_boot": c["n_boot"],
                "excludes_zero": bool(ADDITIVE_TRUTH - c["ci"][1] > 0
                                      or ADDITIVE_TRUTH - c["ci"][0] < 0),
                "_derived_from": f"{side}/unclipped_exact, reflected about "
                                 f"{ADDITIVE_TRUTH}"}
        print("\n  stem-clustered intervals on the contrasts "
              "(one stem multiset per replicate, applied to every arm):")
        for label in sorted(cci):
            c = cci[label]
            if c is None:
                continue
            print(f"    {label:<38} {c['point']:+.4f} "
                  f"[{c['ci'][0]:+.4f}, {c['ci'][1]:+.4f}]")

    # ---- the within-cell view of clipping ----------------------------------
    diag = {}
    for side in SIDES:
        rep = replays.get((side, "projected", "exact"))
        if rep is None or not rep.values:
            continue
        flags = np.asarray(rep.clipped_flags, bool)
        stems = np.asarray(rep.stems)
        vals = np.asarray(rep.values, float)
        shr = np.asarray([v for v in rep.shrinkage.values()], float)
        entry = {
            "n_candidates_per_rep": int(rep.n_candidates / max(reps, 1)),
            "n_clipped_per_rep": int(rep.n_clipped / max(reps, 1)),
            "clip_rate": rep.clip_rate,
            "n_clipped_cells_scored": int(flags.sum() / max(reps, 1)),
            "median_effect_share_surviving_the_clip":
                float(np.median(shr)) if shr.size else None,
            "min_effect_share_surviving_the_clip":
                float(np.min(shr)) if shr.size else None,
        }
        for name, mask in (("clipped_cells", flags), ("interior_cells", ~flags)):
            if not mask.any():
                entry[name] = None
                continue
            brng = ablation_rng(seed, "diag", side, name)
            g = stem_boot(stems[mask], vals[mask], brng, n=args.n_boot,
                          stat=np.median)
            if g is not None:
                g["bias"] = g["point"] - ADDITIVE_TRUTH
            entry[name] = g
        diag[side] = entry
        cl = entry["clipped_cells"]
        it = entry["interior_cells"]
        print(f"\n  {side} clipping, within cell (projected + exact):")
        print(f"    cells clipped {entry['n_clipped_per_rep']} of "
              f"{entry['n_candidates_per_rep']} ({entry['clip_rate']:.2%});"
              f"  median planted effect surviving the clip "
              f"{entry['median_effect_share_surviving_the_clip']}")
        if cl:
            print(f"    clipped-cell budget  {cl['point']:.4f} "
                  f"[{cl['ci'][0]:.4f}, {cl['ci'][1]:.4f}]  (n {cl['n']:,})")
        if it:
            print(f"    interior-cell budget {it['point']:.4f} "
                  f"[{it['ci'][0]:.4f}, {it['ci'][1]:.4f}]  (n {it['n']:,})")

    v = verdict(decomp.get("human", {}).get("shares"))
    print(f"\n  VERDICT: {v['name']}")

    doc = {
        "_prompted_by": ("docs/reviews/2026-10-12-external-review.md -- the "
                         "human-side planted shortfall attributed to 'finite "
                         "generations', which a survey cannot have"),
        "_decomposes": str(PLANTED),
        "_arm": SLUG,
        "_basis": BASIS,
        "_truth": TRUTH_NAME,
        "_plant": {"alpha": plant[0], "beta": plant[1],
                   "budget": ADDITIVE_TRUTH},
        "_reps": reps,
        "_reps_source": ("results/pilot/planted_additive.json:_reps"
                         if args.reps is None else "--reps"),
        "_n_boot": args.n_boot,
        "_runs": {"singles": setup.R1, "pairs": setup.R2},
        "_factors": {
            "projection": {
                "projected": "clip the planted truth onto the simplex (committed)",
                "unclipped": ("drop any cell whose planted truth leaves the "
                              "simplex; there is no literal unprojected arm "
                              "because a vector with a negative component "
                              "cannot be sampled from")},
            "regressor": {
                "noisy": "re-noise the single-feature regressors (committed)",
                "exact": ("hand the fit the measured vA and vB, so regressor "
                          "noise is zero and the regressand stays noisy")}},
        "_reading_fixed_before_the_run": {
            "explains_share": EXPLAINS_SHARE, "partly_share": PARTLY_SHARE},
        "_run_basis": bases_for("results/gen", [SLUG]),
        "arms": arms,
        "regressor_noise_mechanism": mech,
        "model_delta_pool_zero_share_by_k": zero,
        "reproduction": repro,
        "decomposition": decomp,
        "contrast_ci": cci,
        "clipping_diagnostic": diag,
        "verdict": v,
    }
    out_path.write_text(json.dumps(doc, indent=1, default=float) + "\n")
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
