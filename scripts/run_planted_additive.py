#!/usr/bin/env python
"""Does the pipeline return a budget of 2 when the truth is additive?

PRE-REGISTERED in docs/PILOT.md, "does the pipeline recover a budget of 2 from an
additive truth?" (2026-09-30). Concern 2 of docs/reviews/2026-09-30-external-review.md.

WHY THE EXISTING GATE DOES NOT COVER THIS. The estimability gate plants
beta = -0.5 against beta = 0 and reads how often the fitted coefficients DISAGREE
IN SIGN. The headline estimand is a median budget of about 1 against about 2.
Nothing in the paper checked that an additive truth comes back as 2, which is the
calibration the human benchmark leans on entirely.

THE REPLAY, and its one design decision. The planted pair vector is built from
the MEASURED single-feature vectors, and the regressors handed to the fit are
INDEPENDENTLY re-noised copies of those same vectors. That is deliberate: the real
pipeline regresses a noisy pair vector on noisy regressors, so a replay that gave
the fit the noiseless singles would measure only pair noise and would miss the
errors-in-variables attenuation that is the main thing a reviewer would worry
about. Singles carry their own run count (24), pairs theirs (4).

That design decision is what pre-registered item 21(b) tests: the plant and the
regressor share their ESTIMATION error, because they are built from the same
estimated vectors, which makes the plant more reliable than any real regressor
and under-corrects the de-attenuation. `independent_plant_fits` is the version
without the shared term, scored on runs the plant never saw. It is a disclosed
sensitivity and not a replacement -- halving the runs per vector is a real cost.

HOISTED 2026-10-09. The per-cell replay loop that was a closure inside main() is
now `plant_fits` at module level, taking an explicit (alpha, beta) plant, so
item 21's five-point calibration grid runs through this loop rather than a
near-copy of it. results/pilot/planted_additive.json regenerates byte-identically
across the hoist, which is the test that it is the same replay.

Append-only: writes to --out, never mutates an existing artefact.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import pathlib
import sys
from typing import NamedTuple

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from run_collapse_floor import stem_boot
from run_depth2_snr import means_and_vars
from run_mixture_baseline import (CELLS, CONFIG, MIN_K_FOR_DECOMPOSITION, SLUG,
                                 level_shares, mixture_baseline)

from idcollapse.geometry import decompose_with_residual
from idcollapse.groundtruth import _simplex_project, build_cells, option_codes
from idcollapse.recode import EXTENDED_DIMENSIONS, build_extended_dimensions

HUMAN_CELLS = pathlib.Path("results/pilot/human_contest_cells.csv")

# Pre-registered tolerances, set at the width of the committed human budget
# interval (1.607 to 1.818) rather than chosen to pass.
TIGHT, LOOSE = 0.15, 0.40
ADDITIVE_TRUTH, COLLAPSE_TRUTH = 2.0, 1.0


def noise_pool(slug: str, depth: int) -> dict:
    """{K: [delta vectors]}, one per within-cell pair of runs, scaled so each
    delta has the variance of a SINGLE run. (run_i - run_j)/sqrt(2) does that."""
    from run_endpoints import load
    per: dict = collections.defaultdict(dict)
    for r in load(slug):
        if not r["parse_ok"] or r["depth"] != depth:
            continue
        c = np.array(r["counts"], float)
        if c.sum() <= 0:
            continue
        per[(r["profile_key"] if depth else "_pop", r["item"])][r["run"]] = c / c.sum()
    pool: dict = collections.defaultdict(list)
    for runs in per.values():
        ks = sorted(runs)
        for i in range(len(ks) - 1):
            d = (runs[ks[i]] - runs[ks[i + 1]]) / np.sqrt(2.0)
            pool[len(d)].append(d)
    return {k: np.array(v) for k, v in pool.items()}


def jitter(p, pool, k, r, rng):
    """p plus one measured delta scaled to an r-run mean, back on the simplex."""
    if k not in pool or len(pool[k]) == 0:
        return None
    d = pool[k][rng.integers(len(pool[k]))] / np.sqrt(r)
    out, _clipped = _simplex_project(p + d)
    return out


def human_side(cfg, gate=None):
    """(pop, singles, pairs) for the HUMAN instrument, each value (p, n_eff).

    `gate` overrides cfg["data"]["min_cell_n"] and exists only so the Kish gate can be
    swept (run_selection_sweep.py). Defaulting to None means every existing caller gets
    the committed gate and no committed number can move.

    The first version of this script handed the human branch the MODEL's depth-1
    means as regressors, un-noised. That made the human side artificially clean
    and inflated the differential attenuation -- the one number in this check that
    can withdraw the headline. The human replay has to run on human cells with
    their own multinomial noise, or it is not a replay of the human pipeline.
    """
    import pyreadstat

    df, meta = pyreadstat.read_sav(str(cfg["data"]["pew_india_sav"]))
    dims = build_extended_dimensions(df)
    qs = json.loads(pathlib.Path("results/pilot/question_set.json").read_text())
    items = {}
    for e in qs["items"]:
        var = e["var"]
        labels = meta.value_labels.get(meta.variable_to_label.get(var, ""), {})
        observed = {c for c in labels if (df[var] == c).any()}
        substantive, index = option_codes(labels, observed)
        items[var] = (e["stem"], index, len(substantive) + 1)

    gate = float(cfg["data"]["min_cell_n"] if gate is None else gate)
    names = list(EXTENDED_DIMENSIONS)
    singles = [((d, l),) for d in names for l in EXTENDED_DIMENSIONS[d]]
    pairs = [((a, la), (b, lb))
             for i, a in enumerate(names) for b in names[i + 1:]
             for la in EXTENDED_DIMENSIONS[a] for lb in EXTENDED_DIMENSIONS[b]]

    pop = {c.item: (c.p, c.n_eff)
           for c in build_cells(df, dims, items, [()], gate=gate)}
    s1 = {(c.key, c.item): (c.p, c.n_eff)
          for c in build_cells(df, dims, items, singles, gate=gate)}
    s2 = {("|".join(sorted(c.key.split("|"))), c.item): (c.p, c.n_eff)
          for c in build_cells(df, dims, items, pairs, gate=gate)}
    return pop, s1, s2


def _draw(p, n, rng):
    """One multinomial realisation of p at effective n, as a distribution."""
    if not n or n <= 0:
        return None
    n = int(round(n))
    return rng.multinomial(n, p) / n


# ---------------------------------------------------------------------------
# THE NESTED HUMAN PLANT, 2026-10-23.
#
# PRE-REGISTERED in docs/PILOT.md, "refitting the human plant with nested draws"
# (2026-10-23), on the reviewer's answer to Q2 in
# docs/reviews/2026-10-23-reviewer-answers.md. The committed human plant draws an
# intersection cell and the single-feature cells it decomposes onto as
# INDEPENDENT multinomials. On the survey side they are not independent: an
# intersection's respondents are a subset of each single's, so part of the
# regressor's sampling error IS the regressand's.
#
# WHAT IS NESTED AND WHAT IS NOT. Only the ERROR. The single's truth stays at the
# measured vA, because the plant's whole value is that the recovered budget has a
# known estimand, and a construction that recomposes the single's truth from the
# PLANTED intersection moves that estimand: the single's truth would become
# vA + w (p_planted - p_pair_real), so the planted coefficients would no longer
# be what the regression is estimating. The alternative was costed and rejected
# for exactly that reason.
#
# THE ARITHMETIC. With the intersection holding share w of the single's effective
# sample, e_int the realised intersection error and e_comp the complement's own,
#
#     ra = vA + w e_int + (1 - w) e_comp
#
# which has E[ra] = vA, so the truth is preserved; marginal variance
# w^2 V/(w n) + (1-w)^2 V/((1-w) n) = V/n, so the regressor is exactly as noisy
# as the independent draw makes it; and Cov(ra, x_int) = w V/(w n) = V/n, which is
# the term the committed plant sets to zero. The refit therefore changes the
# covariance and nothing else, which is why the direction is predictable.
#
# ONE APPROXIMATION, STATED. The complement's draw is centred on vA rather than
# on the complement's own distribution, so its VARIANCE is vA's rather than
# p_comp's. Centring it on p_comp would be more faithful to the variance and
# would move the single's truth, which is the trade rejected above. The
# approximation is second order in (p_comp - vA) and enters no expectation.
#
# w IS IN EFFECTIVE-SAMPLE UNITS, not respondent counts, because every draw in
# this pipeline is sized by Kish effective n and a covariance expressed in other
# units would not compose with the variances around it. Kish weights differ
# between a cell and its subset, so w can exceed one; at w >= 1 the single is the
# intersection at this precision and the whole error is shared.
# ---------------------------------------------------------------------------

def nested_weight(n_pair, n_single):
    """Share of a single-feature cell's effective sample held by the intersection.

    None when the single has no effective sample to speak of. Clamped at one,
    and a caller that needs to report how often that happened compares the
    return against the raw ratio.
    """
    if not n_single or n_single <= 0 or not n_pair or n_pair <= 0:
        return None
    return min(1.0, float(n_pair) / float(n_single))


def nested_single_draw(v, e_int, w, n_single, rng):
    """A single-feature draw whose error shares the intersection's at weight `w`.

    `e_int` is the realised error of the intersection draw, x_int - p_planted.
    Returns None when the complement cannot be drawn, which the caller treats
    exactly as it treats a failed independent draw.
    """
    if w >= 1.0:
        return v + e_int
    n_comp = (1.0 - w) * float(n_single)
    if n_comp < 1.0:
        return v + e_int
    x_comp = _draw(v, n_comp, rng)
    if x_comp is None:
        return None
    return v + w * e_int + (1.0 - w) * (x_comp - v)


# The two committed truths, as (alpha, beta). The planted pair vector is
# pm + alpha * sA + beta * sB, so the budget is alpha + beta: (1, 1) is additive
# and (1, 0) is pure collapse -- one feature kept whole, the other discarded.
#
# These two points ARE the de-attenuation line: run_deattenuated_gap.py reads the
# calibration built from them and inverts it. Which matters for anything that
# plants a budget BETWEEN them, because the path is not unique -- see
# PLANT_PATH_NOTE.
PLANTS_BY_TRUTH = {ADDITIVE_TRUTH: (1.0, 1.0), COLLAPSE_TRUTH: (1.0, 0.0)}

PLANT_PATH_NOTE = (
    "alpha fixed at 1, beta swept from 0 to 1: the straight segment joining the "
    "two truths the committed de-attenuation is built from, (1, 0) and (1, 1). A "
    "budget of 1.5 is equally reachable as (0.75, 0.75), and that is a different "
    "curve -- the budget is degenerate between collapse and blend, which is this "
    "paper's own point. The de-attenuation line does not interpolate the blend "
    "family; it interpolates these two endpoints, so this is the path whose "
    "linearity the de-attenuation actually assumes."
)


class PlantSetup(NamedTuple):
    """Everything the headline plant replay reads, built once.

    Hoisted out of main() on 2026-10-09 for pre-registered item 21, so that the
    five-point calibration grid replays through THIS loop rather than through a
    near-copy of it -- the defect class planted_replay.py's docstring names.
    Byte-identity of results/pilot/planted_additive.json across the hoist is the
    test that it is the same replay and not a near-copy.

    `R1`/`R2` are the arm's MAXIMUM depth-1 and depth-2 run counts, which is what
    the committed artefact scaled its injected noise by. planted_replay.py uses
    each cell's own run count instead (defect 13). The difference is inherited
    here deliberately: item 21 asks whether THE COMMITTED de-attenuation is
    linear, so it must replay the committed construction.
    """

    d1: dict
    pool1: dict
    pool2: dict
    R1: int
    R2: int
    cells: list
    hpop: dict | None
    h1: dict | None
    h2: dict | None
    cgate: float


def build_plant_setup(cfg, slug=None, *, want_human=True, log=print):
    """Read the arm's vectors, noise pools and headline cell set.

    Returns (setup, pop0, popm): the replay inputs, the depth-0 population
    baseline and the mixture baseline, in the order main() needs them. The reads
    are rng-free, so a caller is free to build this before or after seeding.
    """
    slug = slug or SLUG
    mv = means_and_vars(slug)
    d1, d2 = mv[1], mv[2]
    pop0 = {i: v for (_k, i), v in mv[0].items()}
    nopt = {i: len(v[0]) for i, v in pop0.items()}
    popm, _ = mixture_baseline(d1, level_shares(cfg), nopt)

    pool1 = noise_pool(slug, 1)
    pool2 = noise_pool(slug, 2)
    log(f"  measured delta pool: depth-1 {sum(len(v) for v in pool1.values()):,}"
        f"  depth-2 {sum(len(v) for v in pool2.values()):,}")

    cells = []
    for r in csv.DictReader(open(CELLS)):
        if r["insert_defect_item"] != "0" or int(r["k"]) < MIN_K_FOR_DECOMPOSITION:
            continue
        cells.append((r["profile_key"], r["item"], r["stem"], int(r["k"])))
    log(f"  headline cells: {len(cells):,}")

    R1 = max(max(v[2] for v in d1.values()), 1)
    R2 = max(max(v[2] for v in d2.values()), 1)
    log(f"  run counts used: singles R={R1}, pairs R={R2}")

    hpop = h1 = h2 = None
    if want_human:
        hpop, h1, h2 = human_side(cfg)
        log(f"  human cells: {len(hpop)} population, {len(h1):,} single, "
            f"{len(h2):,} pair")
    setup = PlantSetup(d1=d1, pool1=pool1, pool2=pool2, R1=R1, R2=R2,
                       cells=cells, hpop=hpop, h1=h1, h2=h2,
                       cgate=float(cfg["analysis"]["collinearity_gate"]))
    return setup, pop0, popm


def plant_fits(setup, side, pop, plant, reps, rng, nested=False):
    """One planted truth, replayed `reps` times over the headline cell set.

    `plant` is (alpha, beta): the planted pair vector is pm + alpha*sA + beta*sB.
    Returns (stems, values, clip_rate), where `values` are the recovered budgets
    alpha_hat + beta_hat.

    DRAW ORDER IS THE CONTRACT, as in planted_replay.py: pair, single A, single
    B, per cell in cell order, per repetition. The baseline is the un-noised
    population mean, which is the inherited "exact" variant.

    `nested=True` is the human plant refit pre-registered on 2026-10-23: the
    single-feature draws share the intersection's error at the weight the
    effective samples give, instead of being independent of it. It applies to the
    human side only, because generations are not nested and the model side has
    nothing to refit. The default is the committed construction and leaves the
    draw sequence untouched, so results/pilot/planted_additive.json regenerates
    byte-identically; `nested=True` draws one extra complement per single and
    therefore has its own stream.
    """
    if nested and side != "human":
        raise ValueError("nesting is a property of the survey sample; the model "
                         "side has no nested cells to refit")
    a_true, b_true = plant
    d1, hpop, h1, h2 = setup.d1, setup.hpop, setup.h1, setup.h2
    stems, vals, clipped, n_try = [], [], 0, 0
    for _rep in range(reps):
        for key, item, stem, k in setup.cells:
            parts = key.split("|")
            skey = "|".join(sorted(parts))
            if side == "model":
                if item not in pop:
                    continue
                a, b = d1.get((parts[0], item)), d1.get((parts[1], item))
                if a is None or b is None:
                    continue
                pm = pop[item][0]
                if not (len(a[0]) == len(b[0]) == len(pm) == k):
                    continue
                vA, vB = a[0], b[0]
            else:
                if item not in hpop or (skey, item) not in h2:
                    continue
                hA, hB = h1.get((parts[0], item)), h1.get((parts[1], item))
                if hA is None or hB is None:
                    continue
                pm = hpop[item][0]
                if not (len(hA[0]) == len(hB[0]) == len(pm) == k):
                    continue
                vA, vB = hA[0], hB[0]
            sA, sB = vA - pm, vB - pm
            planted = pm + a_true * sA + b_true * sB
            p_true, was_clipped = _simplex_project(planted)
            clipped += bool(was_clipped)
            n_try += 1
            if side == "model":
                p_obs = jitter(p_true, setup.pool2, k, setup.R2, rng)
                ra = jitter(vA, setup.pool1, k, setup.R1, rng)
                rb = jitter(vB, setup.pool1, k, setup.R1, rng)
            else:
                npair = h2[(skey, item)][1]
                p_obs = _draw(p_true, npair, rng)
                nA = h1[(parts[0], item)][1]
                nB = h1[(parts[1], item)][1]
                if not nested:
                    ra = _draw(vA, nA, rng)
                    rb = _draw(vB, nB, rng)
                elif p_obs is None:
                    ra = rb = None
                else:
                    e_int = p_obs - p_true
                    wa = nested_weight(npair, nA)
                    wb = nested_weight(npair, nB)
                    ra = (None if wa is None
                          else nested_single_draw(vA, e_int, wa, nA, rng))
                    rb = (None if wb is None
                          else nested_single_draw(vB, e_int, wb, nB, rng))
            if p_obs is None or ra is None or rb is None:
                continue
            got = decompose_with_residual(p_obs - pm, ra - pm, rb - pm,
                                          collinearity_gate=setup.cgate)
            if got is None:
                continue
            stems.append(stem)
            vals.append(got[0] + got[1])
    return stems, vals, clipped / max(n_try, 1)


# ------------------------------------------------------------------------
# Pre-registered item 21(b): a plant whose truth shares no noise with the
# basis that scores it.
# ------------------------------------------------------------------------

def independent_half_means(slug, build_runs, score_runs):
    """Depth-0/1 means on two DISJOINT run halves, one to build and one to score.

    Returns ((pop_build, singles_build), (pop_score, singles_score)), each
    keyed as run_endpoints.build returns them.

    THE DEFECT THIS ADDRESSES. The committed plant builds its truth from the
    estimated single-feature vectors and then hands the fit independently
    re-noised copies of THOSE SAME vectors. The estimation error is therefore
    shared between the truth and the regressor, so the plant is more reliable
    than any real regressor can be, the measured attenuation is too small, and
    the de-attenuation under-corrects. Building the truth on runs the scoring
    basis never sees removes the shared term by construction.

    The split is ASSERTED disjoint at every depth rather than assumed, as
    run_iv_crosscheck.py asserts its own halves. run_endpoints.build DROPS a
    cell that lacks the requested runs rather than substituting a differently
    based tracer, which is what keeps the two halves independent.
    """
    from run_endpoints import build
    bset, sset = set(build_runs), set(score_runs)
    if not bset or not sset:
        raise ValueError("both run halves must be non-empty")
    if bset & sset:
        raise ValueError(f"run halves overlap on {sorted(bset & sset)}: the "
                         "planted truth would share noise with its scoring basis")
    pb, sb, _pairs_b, _noise_b = build(slug, tracer_runs=tuple(sorted(bset)))
    ps, ss, _pairs_s, _noise_s = build(slug, tracer_runs=tuple(sorted(sset)))
    return (pb, sb), (ps, ss)


def independent_plant_fits(setup, halves, plant, reps, rng):
    """`plant_fits` for the model side, with the truth on one half and the fit on
    the other.

    Nothing is re-noised on the regressor side, because the regressor's noise is
    REAL: it is the sampling error of a 12-run mean. Only the regressand is
    jittered, because the pair vector is synthetic -- it is the planted truth --
    and depth-2 noise is independent of both halves either way.

    THE COST, stated rather than discovered: each half has half the runs, so
    every regressor is noisier by sqrt(2) than the committed basis's. That is why
    item 21(b) is a disclosed sensitivity and not a new headline -- switching the
    headline onto this basis would halve the effective run count behind it.

    Model side only. The human instrument is one sample of respondents; it has no
    run index to split, so the human limb of the calibration is unchanged and the
    gap moves through the model limb alone.
    """
    a_true, b_true = plant
    (pop_b, sing_b), (pop_s, sing_s) = halves
    stems, vals, clipped, n_try = [], [], 0, 0
    for _rep in range(reps):
        for key, item, stem, k in setup.cells:
            parts = key.split("|")
            pm_b, pm_s = pop_b.get(item), pop_s.get(item)
            if pm_b is None or pm_s is None:
                continue
            aB, bB = sing_b.get((parts[0], item)), sing_b.get((parts[1], item))
            aS, bS = sing_s.get((parts[0], item)), sing_s.get((parts[1], item))
            if any(x is None for x in (aB, bB, aS, bS)):
                continue
            if not (len(aB) == len(bB) == len(aS) == len(bS)
                    == len(pm_b) == len(pm_s) == k):
                continue
            sA, sB = aB - pm_b, bB - pm_b
            p_true, was_clipped = _simplex_project(pm_b + a_true * sA
                                                   + b_true * sB)
            clipped += bool(was_clipped)
            n_try += 1
            p_obs = jitter(p_true, setup.pool2, k, setup.R2, rng)
            if p_obs is None:
                continue
            got = decompose_with_residual(p_obs - pm_s, aS - pm_s, bS - pm_s,
                                          collinearity_gate=setup.cgate)
            if got is None:
                continue
            stems.append(stem)
            vals.append(got[0] + got[1])
    return stems, vals, clipped / max(n_try, 1)


def two_point_calibration(collapse_point, additive_point):
    """The committed de-attenuation: a line through (1, collapse) and (2, additive).

    Returned as {"slope", "intercept"} so a caller inverts a measured budget as
    (measured - intercept) / slope. Factored out of main() for item 21, which
    needs the identical arithmetic on a second basis.
    """
    slope = additive_point - collapse_point
    return {"slope": slope,
            "intercept": collapse_point - slope * COLLAPSE_TRUTH}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/pilot/planted_additive.json")
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--reps", type=int, default=20)
    args = ap.parse_args()

    cfg = yaml.safe_load(CONFIG.read_text())
    rng = np.random.default_rng(cfg["seed"])

    print("=" * 74)
    print("PLANTED ADDITIVE TRUTH -- does a budget of 2 come back as 2?")
    print("=" * 74)

    setup, pop0, popm = build_plant_setup(cfg, SLUG)
    R1, R2 = setup.R1, setup.R2

    out = {
        "_preregistered": ("docs/PILOT.md, 'does the pipeline recover a budget "
                           "of 2 from an additive truth?' (2026-09-30)"),
        "_prompted_by": "docs/reviews/2026-09-30-external-review.md, concern 2",
        "_arm": SLUG, "_reps": args.reps,
        "_runs": {"singles": R1, "pairs": R2},
        "_tolerances": {"tight": TIGHT, "loose": LOOSE},
        "results": {},
    }

    def replay(side, pop, truth, reps):
        """Median recovered budget over `reps` passes of the headline cell set.

        The loop itself is `plant_fits` at module level, so item 21's five-point
        grid replays through the same code and not a near-copy of it.
        """
        stems, vals, clip_rate = plant_fits(setup, side, pop,
                                            PLANTS_BY_TRUTH[truth], reps, rng)
        if not vals:
            return None
        g = stem_boot(stems, vals, rng, n=args.n_boot, stat=np.median)
        g["truth"] = truth
        g["bias"] = g["point"] - truth
        g["n_fits"] = len(vals)
        g["clip_rate"] = clip_rate
        return g

    for bname, pop in (("depth0", pop0), ("mixture", popm)):
        for tname, truth in (("additive", ADDITIVE_TRUTH),
                             ("collapse", COLLAPSE_TRUTH)):
            for side in ("model", "human"):
                # The human replay does not depend on the model's baseline, so it
                # is computed once and reused rather than pretending two numbers.
                if side == "human" and bname == "mixture":
                    g = out["results"]["depth0"][tname]["human"]
                else:
                    g = replay(side, pop, truth, args.reps)
                if g is None:
                    continue
                out["results"].setdefault(bname, {}).setdefault(tname, {})[side] = g
                print(f"  {bname:<8} {tname:<9} {side:<6} truth {truth:.1f} -> "
                      f"{g['point']:.4f} [{g['ci'][0]:.4f}, {g['ci'][1]:.4f}]"
                      f"   bias {g['bias']:+.4f}   clip {g['clip_rate']:.1%}")

    # ---- de-attenuation, which the ATTENUATED reading asks for -----------
    #
    # Two planted truths per side give two points on that side's
    # recovered-against-true line: (1, collapse) and (2, additive). Inverting it
    # maps a MEASURED budget back to the truth that would have produced it. This
    # is the "requote against their own recovered ceiling" the pre-registration
    # demands, and it is the same move the contest win rate already makes against
    # the attainable ceiling.
    MEASURED = {"model": 0.9212, "human": 1.7433}
    for bname in ("depth0", "mixture"):
        res = out["results"].get(bname, {})
        add, col = res.get("additive", {}), res.get("collapse", {})
        if not (add and col):
            continue
        cal = {}
        for side in ("model", "human"):
            if side not in add or side not in col:
                continue
            line = two_point_calibration(col[side]["point"], add[side]["point"])
            slope, icept = line["slope"], line["intercept"]
            if abs(slope) < 1e-9:
                continue
            cal[side] = {
                "slope": slope, "intercept": icept,
                "measured": MEASURED[side],
                "deattenuated": (MEASURED[side] - icept) / slope,
            }
        if len(cal) == 2:
            gap = cal["human"]["deattenuated"] - cal["model"]["deattenuated"]
            cal["gap_deattenuated"] = gap
            print(f"\n  {bname} de-attenuated, inverting the two-point calibration:")
            for side in ("model", "human"):
                c = cal[side]
                print(f"    {side:<6} measured {c['measured']:.4f} -> "
                      f"true {c['deattenuated']:.4f}"
                      f"   (slope {c['slope']:.4f})")
            print(f"    gap    {MEASURED['human'] - MEASURED['model']:.4f} -> "
                  f"{gap:.4f}")
        res["calibration"] = cal

    # ---- the pre-registered reading, on the ADDITIVE plant ---------------
    print()
    for bname in ("depth0", "mixture"):
        add = out["results"].get(bname, {}).get("additive", {})
        col = out["results"].get(bname, {}).get("collapse", {})
        if not add or len(add) < 2:
            continue
        worst = max(abs(v["bias"]) for v in add.values())
        diff = abs(add["model"]["bias"] - add["human"]["bias"])
        collapse_ok = all(abs(v["bias"]) <= LOOSE for v in col.values())
        if not collapse_ok:
            verdict = "VOID -- the collapse plant does not come back near 1"
        elif worst <= TIGHT and diff <= TIGHT:
            verdict = "UNBIASED"
        elif worst <= LOOSE and diff <= TIGHT:
            verdict = "ATTENUATED"
        else:
            verdict = "NOT RECOVERABLE"
        clip = max(v["clip_rate"] for v in add.values())
        if clip > 0.25:
            verdict += " (clipping binds on >25% of cells: construction compromised)"
        print(f"  {bname}: worst |bias| {worst:.4f}, differential {diff:.4f}, "
              f"collapse plant recovered -> {verdict}")
        out["results"][bname]["verdict"] = {
            "name": verdict, "worst_abs_bias": worst,
            "differential_attenuation": diff, "max_clip_rate": clip}

    p = pathlib.Path(args.out)
    if p.exists():
        print(f"\n  REFUSING to overwrite {p} -- results are append-only")
        return 1
    p.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"\nwrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
