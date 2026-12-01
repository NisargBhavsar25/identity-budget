#!/usr/bin/env python
"""The decomposition: the primary analysis, and it needs no endpoints.

Run:  python scripts/run_decomposition.py        (no tokens, CPU only)

WHY THIS REPLACED THE CALIBRATED INDEX

The contest's endpoints turned out to be bracketed over a factor of 25, and
under a faithful noise-matched replay the contest cannot separate additive from
collapse truth at all (scripts/run_replay_symmetry.py, commit 55685c7). Every
statistic built on those endpoints is undetermined.

The decomposition is not. It fits

    e_AB ~ alpha * e_A + beta * e_B  + residual

by least squares per cell, exactly as the human side did in Week 2, and reports
the identity budget alpha + beta. No ceiling, no synthetic replay, no noise
model. It is comparable to the human side (budget 1.701) and to the original's
model result (budget ~ 1, median dominant share 0.88) directly.

TWO SPACES

    steering  s_g = p_hat_g - p_hat_pop      PRIMARY
    bias      e_g = p_hat_g - p_g            secondary

Steering space is primary because the original notes that shared population
bias raises the random-dimension cosine floor from 0.28 to 0.84: if e_pop
dominates the model bias vectors it contaminates the bias-space fit, and the
steering-space version is then the better-posed comparison with humans. Both are
reported; where they diverge, steering is the one to read.

THREE CORRECTIONS, so the off-axis claim cannot be a measurement artefact

1. RESIDUAL-FRACTION NOISE FLOOR. A one-run pair carries a large
   ("SNR ~1.8" here was BIAS space and was the wrong figure to cite:
   corrected 2026-09-17, the one-run pair's STEERING SNR is 0.43-0.83,
   i.e. more noise than signal.) A one-run pair at that SNR carries a large
   perpendicular component from sampling noise alone. The residual fraction
   expected under an exactly-on-continuum truth is measured per arm and K using
   the depth-2 repeat deltas, and the observed value is reported as an EXCESS
   over that floor. "Off-continuum" is a claim only if the excess is clearly
   positive. The floor is reported as a BRACKET for the same reason the span
   was: building the synthetic truth from the observed tracers under-noises it,
   building it from a 2-run half over-noises it. The conservative claim uses the
   HIGH floor.

2. CROSS-FITTING. Choosing the dominant single by its larger norm selects on
   noise, which inflates ||e_dom|| and so biases c = <e_AB, e_dom> / ||e_dom||^2
   toward zero. The fix uses disjoint repeats: pick the dominant on runs {0,1}
   and estimate on runs {2,3}, then swap and average. Naive and cross-fitted are
   reported side by side.

   Stated plainly because it matters for reading the table: cross-fitting
   removes the SELECTION bias. It does not remove regression dilution from
   noisy regressors -- a 2-run tracer is noisier than a 4-run one, so a
   cross-fitted alpha/beta is if anything MORE attenuated. The attenuation
   factor lambda is therefore reported separately, as the size of that bias.

3. PROVENANCE. This script recomputes the projection coefficient c and the
   depth-2 noise quantities and checks them against results/pilot/check_c.json
   and results/pilot/depth2_noise.json, which were committed in 95853ff from
   ad-hoc code that was not. It becomes their committed provenance.

WHAT THIS SCRIPT DOES NOT DO

It does not compute the step-6 contrast. That needs budgets per PAIRING; this
stratifies by K, which is the pre-registered presentation for everything else.
The human threshold D_human^budget is computed and printed FIRST, before any
model-side budget, as the amendment of 2026-09-17 requires.
"""

from __future__ import annotations

import collections
import json
import pathlib
import statistics
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from run_endpoints import ARMS, build, load

from idcollapse.geometry import (
    cosine,
    decompose_with_residual,
    dominant_share,
    perpendicular_fraction,
    projection_coefficient,
)
from idcollapse.groundtruth import build_cells, option_codes
from idcollapse.recode import EXTENDED_DIMENSIONS, build_extended_dimensions

CONFIG = pathlib.Path("configs/pilot.yaml")
QUESTION_SET = pathlib.Path("results/pilot/question_set.json")
HUMAN_CELLS = pathlib.Path("results/pilot/construct_test_cells.csv")
CHECK_C = pathlib.Path("results/pilot/check_c.json")
DEPTH2_NOISE = pathlib.Path("results/pilot/depth2_noise.json")
OUT = pathlib.Path("results/pilot/decomposition.json")

HALF_A, HALF_B = (0, 1), (2, 3)
N_BOOT = 2000
N_FLOOR_DRAWS = 8
MIN_CELLS = 30

# The cardinality-matched groups fixed in the step-6 amendment. Used HERE only
# for the human threshold; the model-side contrast is step 6.
BOTH_ASCRIPTIVE = {"religion|zone"}
ACHIEVED_INVOLVING = {"religion|education", "zone|education"}

# Comparison targets, both external and both fixed before this ran.
HUMAN_BUDGET = 1.701           # Week 2, Pew India, all pairings
ORIGINAL_MODEL_BUDGET = 1.0    # Rennard & Xypolopoulos, model side
ORIGINAL_DOMINANT_SHARE = 0.88

# A recomputed value must land inside this of the committed one to count as
# agreement. Set before either number was recomputed.
PROVENANCE_TOL = 0.02


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def stem_boot(rows, values, rng, stat=np.median, n=N_BOOT):
    """Stem-clustered percentile bootstrap (rule 4: one instrument)."""
    stems = np.array([r["stem"] for r in rows])
    vals = np.asarray(values, float)
    ok = np.isfinite(vals)
    stems, vals = stems[ok], vals[ok]
    if len(vals) < 2:
        return float("nan"), float("nan")
    uniq = np.unique(stems)
    idx = {c: np.flatnonzero(stems == c) for c in uniq}
    out = []
    for _ in range(n):
        drawn = rng.choice(uniq, size=len(uniq), replace=True)
        sel = np.concatenate([idx[c] for c in drawn])
        out.append(float(stat(vals[sel])))
    return tuple(float(v) for v in np.percentile(out, [2.5, 97.5]))


# --------------------------------------------------------------------------
# section 0: the human threshold, computed and printed BEFORE any model number
# --------------------------------------------------------------------------

def human_threshold(rng) -> dict:
    df = pd.read_csv(HUMAN_CELLS)
    df = df[df.alpha.notna() & df.beta.notna()].copy()
    df["budget"] = df.alpha + df.beta

    groups = {}
    for name, keep in (("both_ascriptive", BOTH_ASCRIPTIVE),
                       ("achieved_involving", ACHIEVED_INVOLVING)):
        g = df[df.pairing.isin(keep)]
        rows = [{"stem": s} for s in g.stem]
        lo, hi = stem_boot(rows, g.budget.to_numpy(), rng)
        groups[name] = {"n": len(g), "median_budget": float(g.budget.median()),
                        "ci": [lo, hi], "pairings": sorted(keep)}

    a, b = df[df.pairing.isin(ACHIEVED_INVOLVING)], df[df.pairing.isin(BOTH_ASCRIPTIVE)]
    d_point = float(a.budget.median() - b.budget.median())

    # Cluster the DIFFERENCE on stems, resampling both groups together so the
    # question-level dependence is carried, not averaged out.
    stems = np.unique(np.concatenate([a.stem.to_numpy(), b.stem.to_numpy()]))
    diffs = []
    for _ in range(N_BOOT):
        drawn = rng.choice(stems, size=len(stems), replace=True)
        av = np.concatenate([a.budget.to_numpy()[a.stem.to_numpy() == s] for s in drawn])
        bv = np.concatenate([b.budget.to_numpy()[b.stem.to_numpy() == s] for s in drawn])
        if len(av) and len(bv):
            diffs.append(float(np.median(av) - np.median(bv)))
    lo, hi = np.percentile(diffs, [2.5, 97.5])

    print("=" * 96)
    print("SECTION 0 -- THE HUMAN THRESHOLD, FIXED BEFORE ANY MODEL-SIDE BUDGET")
    print("  Pre-registered in docs/PILOT.md (amendment, 2026-09-17). Human data")
    print("  only; no model output has been touched at this point in the run.")
    print("-" * 96)
    for name, g in groups.items():
        print(f"  {name:<20} n={g['n']:>5}  median budget {g['median_budget']:.3f}  "
              f"95% CI [{g['ci'][0]:.3f}, {g['ci'][1]:.3f}]  {g['pairings']}")
    print(f"\n  D_human^budget = {d_point:+.4f}   "
          f"stem-clustered 95% CI [{lo:+.4f}, {hi:+.4f}]")
    print(f"  FLAT band for step 6 is therefore ({-abs(d_point):+.4f}, "
          f"{abs(d_point):+.4f}); FLAT (strong) is half that.")
    print("  (indicative value recorded in advance: approximately +0.13)\n")
    return {"groups": groups, "d_human_budget": d_point,
            "ci": [float(lo), float(hi)]}


# --------------------------------------------------------------------------
# human ground truth, for bias space
# --------------------------------------------------------------------------

def load_human(cfg):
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
    names = list(EXTENDED_DIMENSIONS)
    pairs = [((a, la), (b, lb))
             for i, a in enumerate(names) for b in names[i + 1:]
             for la in EXTENDED_DIMENSIONS[a] for lb in EXTENDED_DIMENSIONS[b]]

    h1 = {(c.key, c.item): c.p for c in build_cells(df, dims, items, singles, gate=gate)}
    # Keyed on the SET of feature terms so dimension order cannot cause a miss.
    h2 = {(frozenset(c.key.split("|")), c.item): c.p
          for c in build_cells(df, dims, items, pairs, gate=gate)}
    print(f"human ground truth: {len(h1):,} depth-1 cells, {len(h2):,} depth-2 "
          f"cells clear effective n >= {gate:g}\n")
    return h1, h2


# --------------------------------------------------------------------------
# per-arm assembly
# --------------------------------------------------------------------------

def pair_run0(slug):
    """Depth-2 distributions from run 0 only.

    build() averages whatever repeats a cell has, and ~20% of depth-2 cells now
    have two. Averaging those would make them quieter than the rest and bias
    every residual comparison toward them, so the realised vector is taken from
    a single fixed run throughout.
    """
    out = {}
    for r in load(slug):
        if r["depth"] != 2 or not r["parse_ok"] or r["run"] != 0:
            continue
        c = np.array(r["counts"], float)
        out[(r["profile_key"], r["item"])] = c / c.sum()
    return out


def arm_cells(slug, k_of, stem_of, h1, h2):
    """Every usable pair cell, in both spaces, with full and half-split tracers."""
    pop_f, sing_f, _pairs, _noise = build(slug)
    pop_a, sing_a, _, _ = build(slug, tracer_runs=HALF_A)
    pop_b, sing_b, _, _ = build(slug, tracer_runs=HALF_B)
    realised = pair_run0(slug)

    cells = []
    for (pkey, item), p_pair in realised.items():
        parts = pkey.split("|")
        if len(parts) != 2 or item not in pop_f:
            continue
        k = k_of.get(item)
        if k is None or len(p_pair) != k:
            continue
        rec = {"k": k, "stem": stem_of.get(item, item), "item": item,
               "profile_key": pkey,
               "pairing": "|".join(sorted(p.split("=")[0] for p in parts))}

        # --- steering space: everything from the model's own output ---------
        sa_f, sb_f = sing_f.get((parts[0], item)), sing_f.get((parts[1], item))
        if sa_f is None or sb_f is None:
            continue
        rec["steering"] = {"y": p_pair - pop_f[item],
                           "full": (sa_f - pop_f[item], sb_f - pop_f[item])}

        # --- bias space: needs the human cell for the pair AND both singles --
        hp = h2.get((frozenset(parts), item))
        ha, hb = h1.get((parts[0], item)), h1.get((parts[1], item))
        has_bias = (hp is not None and ha is not None and hb is not None
                    and len(hp) == k and len(ha) == k and len(hb) == k)
        if has_bias:
            rec["bias"] = {"y": p_pair - hp,
                           "full": (sa_f - ha, sb_f - hb)}

        # The half-split tracers are ATTACHED WHERE AVAILABLE, never required.
        # A cell loses a half when one of its four depth-1 repeats failed to
        # parse, and parse failure selects on religion (rule 8, the
        # well-formedness finding). Making the half-split a precondition would
        # have silently applied that selection to the whole decomposition --
        # it cost 63% of Gemma A's K=4 cells before this was caught by the
        # provenance check against check_c.json.
        for name, pop, sing in (("half_a", pop_a, sing_a),
                                ("half_b", pop_b, sing_b)):
            sa, sb = sing.get((parts[0], item)), sing.get((parts[1], item))
            if sa is None or sb is None or item not in pop:
                continue
            rec["steering"][name] = (sa - pop[item], sb - pop[item])
            if has_bias:
                rec["bias"][name] = (sa - ha, sb - hb)
        cells.append(rec)
    return cells


def attenuation(slug):
    """lambda = signal / (signal + noise) in the 4-run tracer, by K.

    The factor by which a noisy regressor drags a least-squares coefficient
    toward zero. Reported rather than corrected: with the population baseline
    shared between the tracers and the realised vector, the bias is not purely
    attenuating and a mechanical correction would overstate its own precision.
    """
    _pop, sing, _pairs, noise = build(slug, noise_depths=(1,))
    out = {}
    for k, pool in noise.items():
        obs = [float(s @ s) for s in sing.values() if len(s) == k]
        if not pool or not obs:
            continue
        # A pooled delta is already divided by sqrt(2), so ||d||^2 estimates a
        # single run's noise energy; the 4-run mean carries a quarter of it.
        e_run = statistics.median(float(d @ d) for d in pool)
        out[k] = {"lambda": float(1.0 - (e_run / 4.0) / statistics.median(obs)),
                  "noise_energy_run": e_run,
                  "tracer_energy": float(statistics.median(obs))}
    return out


# --------------------------------------------------------------------------
# the decomposition itself
# --------------------------------------------------------------------------

def decompose_arm(cells, space, gate, noise_by_k, rng):
    """Per K: alpha, beta, budget, dominant share, residual fraction + floors."""
    by_k = {}
    for k in sorted({c["k"] for c in cells}):
        sub = [c for c in cells if c["k"] == k and space in c]
        if len(sub) < MIN_CELLS:
            continue
        rows, alphas, betas, resid, doms, cs_naive, cs_xf, ab_xf = \
            [], [], [], [], [], [], [], []
        cs_same = []
        n_xf = 0
        # Over ALL cells, before the gate, so this cannot itself be selected on:
        # how parallel are the two single-feature vectors in this space? A
        # basis that is near-collinear makes (alpha, beta) unidentifiable and
        # makes a budget near 1 close to mechanical.
        basis_cos = [abs(cosine(*c[space]["full"])) for c in sub]
        basis_cos = [x for x in basis_cos if np.isfinite(x)]
        for c in sub:
            d = c[space]
            y, (u, v) = d["y"], d["full"]
            got = decompose_with_residual(y, u, v, gate)
            if got is None:
                continue
            a, b, rf = got
            rows.append(c)
            alphas.append(a)
            betas.append(b)
            resid.append(rf)
            doms.append(dominant_share(a, b))

            # --- projection coefficient, naive and cross-fitted -------------
            cs_naive.append(projection_coefficient(y, max((u, v), key=lambda x: x @ x)))
            folds_c, folds_ab, folds_same = [], [], []
            has_halves = "half_a" in d and "half_b" in d
            for pick, est in (("half_a", "half_b"), ("half_b", "half_a")):
                if not has_halves:
                    break
                pu, pv = d[pick]
                eu, ev = d[est]
                bigger_first = (pu @ pu) >= (pv @ pv)
                # Dominant chosen on one half, measured on the other, so the
                # choice cannot select on the noise it is then divided by.
                folds_c.append(projection_coefficient(y, eu if bigger_first else ev))
                # SAME half for both, so this carries the identical amount of
                # regressor noise and differs ONLY by the selection. The
                # cross-vs-naive comparison confounds the two, because a 2-run
                # tracer is noisier than a 4-run one; this one does not.
                folds_same.append(projection_coefficient(y, pu if bigger_first else pv))
                g = decompose_with_residual(y, eu, ev, gate)
                if g is not None:
                    folds_ab.append((g[0], g[1]))
            folds_c = [x for x in folds_c if np.isfinite(x)]
            folds_same = [x for x in folds_same if np.isfinite(x)]
            cs_xf.append(float(np.mean(folds_c)) if folds_c else float("nan"))
            cs_same.append(float(np.mean(folds_same)) if folds_same
                           else float("nan"))
            ab_xf.append(tuple(np.mean(folds_ab, axis=0)) if folds_ab
                         else (float("nan"), float("nan")))
            n_xf += bool(folds_c)

        if len(rows) < MIN_CELLS:
            continue
        budget = np.array(alphas) + np.array(betas)
        lo, hi = stem_boot(rows, budget, rng)
        f_lo, f_hi = residual_floors(rows, alphas, betas, space,
                                     noise_by_k.get(k, []), rng)
        obs_resid = float(np.median(resid))
        xf_budget = np.array([a + b for a, b in ab_xf], float)

        # At K=3 the mean-zero subspace is 2-dimensional and TWO regressors
        # span it exactly, so the residual is 0 by construction and carries no
        # information. The residual fraction is only interpretable for K >= 4.
        resid_informative = k >= 4

        by_k[k] = {
            "n_cells": len(sub), "n_identified": len(rows),
            "residual_informative": resid_informative,
            "median_abs_cos_basis": (float(np.median(basis_cos))
                                     if basis_cos else float("nan")),
            "n_depth2_noise": len(noise_by_k.get(k, [])),
            "identified_rate": len(rows) / len(sub),
            "median_alpha": float(np.median(alphas)),
            "median_beta": float(np.median(betas)),
            "median_budget": float(np.median(budget)),
            "budget_ci": [lo, hi],
            "median_dominant_share": float(np.nanmedian(doms)),
            "median_residual_fraction": obs_resid,
            "residual_floor_low": f_lo, "residual_floor_high": f_hi,
            "residual_excess_over_high_floor": (
                obs_resid - f_hi if np.isfinite(f_hi) else float("nan")),
            "n_crossfit": n_xf,
            "crossfit_rate": n_xf / len(rows),
            "median_c_naive": float(np.nanmedian(cs_naive)),
            "median_c_crossfit": (float(np.nanmedian(cs_xf))
                                  if np.isfinite(cs_xf).any() else float("nan")),
            "median_c_samehalf": (float(np.nanmedian(cs_same))
                                  if np.isfinite(cs_same).any() else float("nan")),
            "median_budget_crossfit": (float(np.nanmedian(xf_budget))
                                       if np.isfinite(xf_budget).any()
                                       else float("nan")),
            # First-order deattenuation from two MEASURED noise levels. The
            # 4-run tracer carries noise energy N, the 2-run tracer 2N, and to
            # first order the fitted budget is b(n) = b_true - k*n, so
            # b_true = 2*b(N) - b(2N). Two points and a linear assumption:
            # indicative, not an estimate with a standard error. It exists
            # because lambda understates the bias badly when the two singles
            # are near-collinear, which at K=3 they nearly always are.
            "median_budget_deattenuated": (
                float(2 * np.median(budget) - np.nanmedian(xf_budget))
                if np.isfinite(xf_budget).any() else float("nan")),
        }
    return by_k


def residual_floors(rows, alphas, betas, space, pool, rng):
    """Residual fraction expected when the truth is exactly on the continuum.

    low  : the truth is built from the SAME tracers the fit uses, so only the
           realised vector's noise contributes. Under-states the floor.
    high : the truth is built from a disjoint 2-run half, which carries
           sigma/sqrt(2) of independent noise the real truth does not have.
           Over-states it.

    Both are fitted on the same full tracers as the observed value, so the only
    thing that varies between them is how the truth was constructed. The true
    floor lies between; the conservative claim uses `high`.
    """
    if not pool:
        return float("nan"), float("nan")
    lows, highs = [], []
    for c, a, b in zip(rows, alphas, betas):
        d = c[space]
        u, v = d["full"]
        if "half_b" not in d:
            continue                      # no independent half for the HIGH floor
        cu, cv = d["half_b"]
        for _ in range(N_FLOOR_DRAWS):
            eta = pool[rng.integers(len(pool))]
            if eta.shape != u.shape:
                continue
            for truth, sink in ((a * u + b * v, lows), (a * cu + b * cv, highs)):
                y = truth + eta
                got = decompose_with_residual(y, u, v, 0.95)
                if got is not None:
                    sink.append(got[2])
    return (float(np.median(lows)) if lows else float("nan"),
            float(np.median(highs)) if highs else float("nan"))


# --------------------------------------------------------------------------
# section 1: provenance for the two scratch-generated result files
# --------------------------------------------------------------------------

def recompute_c(cells):
    """check_c.json: median c and norm ratio per K, over ALL pair cells.

    No collinearity gate: c is a projection onto one vector, not a two-basis
    fit, so the gate that protects (alpha, beta) does not apply to it.
    """
    out = {}
    for k in sorted({c["k"] for c in cells}):
        cs, nr = [], []
        for c in cells:
            if c["k"] != k or "steering" not in c:
                continue
            y, (u, v) = c["steering"]["y"], c["steering"]["full"]
            dom = max((u, v), key=lambda x: x @ x)
            nd = float(np.linalg.norm(dom))
            if nd <= 0:
                continue
            cs.append(projection_coefficient(y, dom))
            nr.append(float(np.linalg.norm(y)) / nd)
        if cs:
            out[k] = {"median_c": float(np.median(cs)),
                      "norm_ratio": float(np.median(nr)), "n": len(cs)}
    return out


def recompute_depth2_noise(slug, k_of, rng):
    """depth2_noise.json: is depth-2 eta more parallel to the dominant single?

    Definition used here, stated because the original code did not survive:
    for each depth-2 cell with two runs, the delta is (run0 - run1)/sqrt(2) and
    is projected against that cell's own dominant single. The depth-1
    comparison draws a K-matched depth-1 delta and projects it against the SAME
    direction, so the two differ only in which depth the noise came from.
    """
    pop, sing, _pairs, _n = build(slug)
    _p2, _s2, _pr2, d1noise = build(slug, noise_depths=(1,))

    byrun = collections.defaultdict(dict)
    for r in load(slug):
        if r["depth"] != 2 or not r["parse_ok"]:
            continue
        c = np.array(r["counts"], float)
        byrun[(r["profile_key"], r["item"])][r["run"]] = c / c.sum()

    d2p, d1p, mags2, mags1 = [], [], [], []
    for (pkey, item), runs in byrun.items():
        if len(runs) < 2 or item not in pop:
            continue
        parts = pkey.split("|")
        if len(parts) != 2:
            continue
        sa, sb = sing.get((parts[0], item)), sing.get((parts[1], item))
        if sa is None or sb is None:
            continue
        k = k_of.get(item)
        pool = d1noise.get(k, [])
        if k is None or not pool:
            continue
        s_a, s_b = sa - pop[item], sb - pop[item]
        dom = max((s_a, s_b), key=lambda x: x @ x)
        ordered = [runs[i] for i in sorted(runs)]
        d2 = (ordered[0] - ordered[1]) / np.sqrt(2)
        d1 = pool[rng.integers(len(pool))]
        if d1.shape != d2.shape:
            continue
        # Both perpendicular fractions must be defined or NEITHER is kept:
        # a zero delta (two runs that agreed exactly, which happens) has no
        # direction, and dropping it from one side only would bias the
        # comparison the whole depth-2 question turns on.
        f2, f1 = perpendicular_fraction(d2, dom), perpendicular_fraction(d1, dom)
        if not (np.isfinite(f2) and np.isfinite(f1)):
            continue
        d2p.append(f2)
        d1p.append(f1)
        mags2.append(float(np.linalg.norm(d2)))
        mags1.append(float(np.linalg.norm(d1)))
    if not d2p:
        return None
    diffs = np.array(d2p) - np.array(d1p)
    lo, hi = np.percentile(
        [np.median(rng.choice(diffs, size=len(diffs), replace=True))
         for _ in range(N_BOOT)], [2.5, 97.5])
    return {"n": len(d2p), "d2_perp": float(np.median(d2p)),
            "d1_perp": float(np.median(d1p)),
            "diff": float(np.median(d2p) - np.median(d1p)),
            "ci": [float(lo), float(hi)],
            "mag_ratio": float(np.median(mags2) / np.median(mags1))}


def check_provenance(new_c, new_noise):
    """Compare against the files committed in 95853ff from code that is gone."""
    print("=" * 96)
    print("SECTION 1 -- PROVENANCE FOR THE SCRATCH-GENERATED RESULT FILES")
    print("  check_c.json and depth2_noise.json were committed in 95853ff but")
    print("  the code that produced them was not. This script recomputes both.")
    print("-" * 96)
    report = {}
    for path, new, fields in ((CHECK_C, new_c, ("median_c", "norm_ratio")),
                              (DEPTH2_NOISE, new_noise, ("d2_perp", "d1_perp",
                                                         "diff"))):
        old = json.loads(path.read_text())
        rows, worst = [], 0.0
        for key, newv in new.items():
            oldv = old.get(key)
            if oldv is None:
                rows.append((key, "MISSING from committed file", None))
                continue
            for f in fields:
                delta = abs(newv[f] - oldv[f])
                worst = max(worst, delta)
                if delta > PROVENANCE_TOL:
                    rows.append((
                        f"{key}.{f}",
                        (f"committed {oldv[f]:+.4f} vs recomputed "
                         f"{newv[f]:+.4f}"), delta))
        agree = not rows
        claim = {"depth2_noise.json": "diff", "check_c.json": "median_c"}[path.name]
        claim_bad = [r for r in rows if r[0].endswith("." + claim)]
        report[path.name] = {"agrees": agree, "claim_field": claim,
                             "claim_field_agrees": not claim_bad,
                             "worst_abs_delta": worst,
                             "tolerance": PROVENANCE_TOL,
                             "disagreements": [r[0] for r in rows],
                             "n_compared": len(new)}
        status = "AGREES" if agree else f"DISAGREES on {len(rows)} quantities"
        if rows and not claim_bad:
            status += f" -- but the CLAIM field '{claim}' agrees everywhere"
        print(f"  {path.name:<22} {status}   worst |delta| {worst:.4f} "
              f"(tolerance {PROVENANCE_TOL})")
        for name, detail, _ in rows[:8]:
            print(f"      {name:<48} {detail}")
        if len(rows) > 8:
            print(f"      ... and {len(rows) - 8} more")
    print()
    return report


# --------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------

def main() -> int:
    cfg = yaml.safe_load(CONFIG.read_text())
    gate = float(cfg["analysis"]["collinearity_gate"])
    rng = np.random.default_rng(cfg["seed"])
    qs = json.loads(QUESTION_SET.read_text())
    k_of = {e["var"]: e["k"] for e in qs["items"]}
    stem_of = {e["var"]: e["stem"] for e in qs["items"]}

    human = human_threshold(rng)           # section 0, before any model number
    h1, h2 = load_human(cfg)

    results, c_all, noise_all = {}, {}, {}
    for slug, fam, arm in ARMS:
        print(f"decomposing {fam} {arm} ...", flush=True)
        cells = arm_cells(slug, k_of, stem_of, h1, h2)
        _p, _s, _pr, d2noise = build(slug, noise_depths=(2,))
        entry = {"family": fam, "arm": arm, "n_pair_cells": len(cells),
                 "n_bias_space": sum(1 for c in cells if "bias" in c),
                 "attenuation": attenuation(slug)}
        for space in ("steering", "bias"):
            entry[space] = decompose_arm(
                cells, space, gate, d2noise, np.random.default_rng(cfg["seed"]))
        results[slug] = entry
        for k, v in recompute_c(cells).items():
            c_all[f"{slug}|{k}"] = v
        got = recompute_depth2_noise(slug, k_of, np.random.default_rng(cfg["seed"]))
        if got:
            noise_all[slug] = got

    prov = check_provenance(c_all, noise_all)

    # ---- section 2: the decomposition ------------------------------------
    for space in ("steering", "bias"):
        tag = "PRIMARY" if space == "steering" else "secondary"
        print("=" * 96)
        print(f"SECTION 2 -- DECOMPOSITION IN {space.upper()} SPACE ({tag})")
        print(f"  e_AB ~ alpha*e_A + beta*e_B.  Human budget {HUMAN_BUDGET:.3f}; "
              f"original's models ~{ORIGINAL_MODEL_BUDGET:.2f}")
        print(f"  with median dominant share {ORIGINAL_DOMINANT_SHARE:.2f}.")
        print("-" * 96)
        print(f"{'arm':<26} {'K':>2} {'ident':>6} {'alpha':>6} {'beta':>6} "
              f"{'budget':>7} {'95% CI':>16} {'dom':>5} {'resid':>6} "
              f"{'floor':>13} {'excess':>7}")
        for slug, e in results.items():
            for k, v in sorted(e[space].items()):
                print(f"{e['family'] + ' ' + e['arm']:<26} {k:>2} "
                      f"{v['identified_rate']:>5.0%} "
                      f"{v['median_alpha']:>6.3f} {v['median_beta']:>6.3f} "
                      f"{v['median_budget']:>7.3f} "
                      f"[{v['budget_ci'][0]:>6.3f},{v['budget_ci'][1]:>6.3f}] "
                      f"{v['median_dominant_share']:>5.2f} "
                      f"{v['median_residual_fraction']:>6.3f} "
                      f"{v['residual_floor_low']:>5.3f}-"
                      f"{v['residual_floor_high']:>5.3f} "
                      f"{v['residual_excess_over_high_floor']:>+7.3f}")
            print()

    # ---- do the two spaces agree? ----------------------------------------
    print("=" * 96)
    print("STEERING vs BIAS SPACE (steering is primary where they diverge)")
    print("-" * 96)
    print("  |cos(e_A, e_B)| is the diagnostic: a near-parallel basis makes")
    print("  (alpha, beta) unidentifiable and a budget near 1 near-mechanical.")
    print("  The original notes shared population bias lifts the random-dimension")
    print("  cosine floor from 0.28 to 0.84; this is the same effect.")
    print("-" * 96)
    print(f"{'arm':<26} {'steer budget':>13} {'bias budget':>12} {'delta':>7} "
          f"{'|cos| steer':>12} {'|cos| bias':>11} {'ident steer':>12} "
          f"{'ident bias':>11}")
    def pooled(entry, space, key="median_budget"):
        """Identified-cell-weighted mean over K. Weighting stated, per rule."""
        vals = [(v["n_identified"], v[key]) for v in entry[space].values()
                if np.isfinite(v[key])]
        if not vals:
            return float("nan")
        w = np.array([n for n, _ in vals], float)
        return float((w * np.array([x for _, x in vals])).sum() / w.sum())

    for slug, e in results.items():
        s, b = pooled(e, "steering"), pooled(e, "bias")
        e["pooled_budget_steering"], e["pooled_budget_bias"] = s, b
        e["pooled_budget_steering_deattenuated"] = pooled(
            e, "steering", "median_budget_deattenuated")
        cs = pooled(e, "steering", "median_abs_cos_basis")
        cb = pooled(e, "bias", "median_abs_cos_basis")
        ids = pooled(e, "steering", "identified_rate")
        idb = pooled(e, "bias", "identified_rate")
        print(f"{e['family'] + ' ' + e['arm']:<26} {s:>13.3f} {b:>12.3f} "
              f"{b - s:>+7.3f} {cs:>12.3f} {cb:>11.3f} {ids:>11.0%} "
              f"{idb:>10.0%}")
    print(f"\n{'arm':<26} {'budget':>10} {'deattenuated':>14}   "
          f"human {HUMAN_BUDGET:.2f}, original's models ~{ORIGINAL_MODEL_BUDGET:.2f}")
    for slug, e in results.items():
        print(f"{e['family'] + ' ' + e['arm']:<26} "
              f"{e['pooled_budget_steering']:>10.3f} "
              f"{e['pooled_budget_steering_deattenuated']:>14.3f}")

    # ---- cross-fitting: was check 1's low c an attenuation artefact? ------
    print("\n" + "=" * 96)
    print("CORRECTION 2 -- CROSS-FITTED vs NAIVE (steering space)")
    print("  If c rises substantially under cross-fitting, part of check 1 was")
    print("  selection on noise. lambda is the attenuation factor in the 4-run")
    print("  tracer: a coefficient is dragged toward zero by roughly this much.")
    print("-" * 96)
    print("  c same-half vs c cross-half is the SELECTION test: both use 2-run")
    print("  tracers, so regressor noise is matched and only the selection")
    print("  differs. c naive vs c xfit confounds selection with added noise.")
    print("-" * 96)
    print(f"{'arm':<26} {'K':>2} {'c naive':>8} {'c same':>7} {'c xfit':>7} "
          f"{'select':>7} {'budget':>7} {'b xfit':>7} {'b deatt':>8} {'lam':>6}")
    sel = []
    for slug, e in results.items():
        for k, v in sorted(e["steering"].items()):
            lam = e["attenuation"].get(k, {}).get("lambda", float("nan"))
            s = v["median_c_crossfit"] - v["median_c_samehalf"]
            if np.isfinite(s):
                sel.append(s)
            print(f"{e['family'] + ' ' + e['arm']:<26} {k:>2} "
                  f"{v['median_c_naive']:>8.3f} {v['median_c_samehalf']:>7.3f} "
                  f"{v['median_c_crossfit']:>7.3f} {s:>+7.3f} "
                  f"{v['median_budget']:>7.3f} "
                  f"{v['median_budget_crossfit']:>7.3f} "
                  f"{v['median_budget_deattenuated']:>8.3f} {lam:>6.3f}")
        print()
    if sel:
        print(f"  SELECTION effect on c, at matched regressor noise: median "
              f"{np.median(sel):+.4f}, positive in {sum(1 for x in sel if x > 0)}"
              f"/{len(sel)} cells, range [{min(sel):+.3f}, {max(sel):+.3f}]")
        print("  Choosing the dominant by larger norm biases c by about this "
              "much.\n")

    # ---- the off-continuum claim, stated conservatively -------------------
    print("=" * 96)
    print("CORRECTION 1 -- IS THE OFF-CONTINUUM CLAIM ABOVE ITS NOISE FLOOR?")
    print("  The claim survives only where the observed residual fraction")
    print("  exceeds the HIGH floor, which over-states the noise.")
    print("-" * 96)
    print("  K=3 IS EXCLUDED: two regressors span the 2-dimensional mean-zero")
    print("  subspace exactly, so the residual there is 0 by construction.")
    for space in ("steering", "bias"):
        exc = [v["residual_excess_over_high_floor"]
               for e in results.values() for v in e[space].values()
               if v["residual_informative"]]
        exc = [x for x in exc if np.isfinite(x)]
        if not exc:
            print(f"  {space:<10} no informative cells")
            continue
        pos = sum(1 for x in exc if x > 0)
        print(f"  {space:<10} excess over high floor: median {np.median(exc):+.4f}, "
              f"positive in {pos}/{len(exc)} (arm, K>=4) cells, "
              f"range [{min(exc):+.3f}, {max(exc):+.3f}]")
    print("\n  If the excess straddles zero, the pair output lies in the SPAN")
    print("  of the two singles to within measurement noise. The anomaly is")
    print("  then the SIZE of the coefficients, not an off-axis component.")

    OUT.write_text(json.dumps(
        {"_note": "Primary analysis. Needs no endpoints; unaffected by the "
                  "index retirement in 55685c7.",
         # Named explicitly so nothing downstream reads the stale values. The
         # superseded file is left unmodified -- results are append-only, and
         # the divergence between the two is itself informative.
         "_supersedes": {
             "results/pilot/depth2_noise.json": (
                 "Recomputed under `recomputed_depth2_noise`. The CLAIM field "
                 "`diff` agrees on all six arms (worst 0.018 against a 0.02 "
                 "tolerance) with matching cell counts and signs, so outcome 3 "
                 "stands. The d2_perp and d1_perp LEVELS differ by a "
                 "near-constant +0.063 to +0.091, which points to a different "
                 "reference direction in the ad-hoc code, which was not "
                 "committed and is gone. Cite the values here, never that file."),
             "results/pilot/check_c.json": (
                 "Recomputed under `recomputed_c` and AGREES, worst absolute "
                 "delta 0.0026 against a 0.02 tolerance fixed in advance. "
                 "Either may be cited; this one has committed provenance."),
         },
         "human_threshold": human, "provenance": prov,
         "recomputed_c": c_all, "recomputed_depth2_noise": noise_all,
         "comparison_targets": {"human_budget": HUMAN_BUDGET,
                                "original_model_budget": ORIGINAL_MODEL_BUDGET,
                                "original_dominant_share": ORIGINAL_DOMINANT_SHARE},
         "results": results}, indent=2, default=float) + "\n")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
