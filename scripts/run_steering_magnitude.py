#!/usr/bin/env python
"""Item 8: how far does conditioning on an identity move the distribution?

Run:  python scripts/run_steering_magnitude.py      (no tokens, CPU only)

Pre-registered in PILOT.md, "PRE-REGISTERED: item 8, steering magnitude"
(2026-09-25), committed at d010549 before this file existed. Five readings and
three withdrawal conditions were fixed there. This script implements those and
nothing else.

THE ESTIMAND, AND ITS UNIT

    E ||p_g - p_pop||^2 ,  estimated as  ||p_g - p_pop||^2 - var_g - var_pop

**Squared probability mass.** Not TV, not a ratio, not a percentage, and not
comparable to any figure in PILOT.md that is one of those. Four of this
project's defects were crossed quantities -- bias space read as steering space,
ratio_tv read as ratio_var, a median reported against a mean's bootstrap, a
null scaled by R when it should have been fixed -- so every table header here
prints the unit and every reported figure in the JSON carries a `unit` field.

WHY THE CORRECTION IS THE WHOLE POINT

Cells shrink systematically with depth. Raw ||p_g - p_pop||^2 therefore GROWS
with depth even when nothing is happening, because residual estimation noise
grows. Squared Euclidean distance has an exactly decomposable expectation, so
subtracting the two variance terms gives an estimator that is unbiased at every
depth and every cell size. That is what makes a depth comparison legitimate
here when it was not legitimate for the budget, the dominant share, or the
contest.

The human variance divisor is Kish effective n, not raw n (CARRIED FORWARD):
raw n would understate the variance on exactly the oversampled minority cells
this study is about, and would therefore OVERSTATE their distinctiveness.

The model variance is the measured per-option repeat variance over that cell's
own runs, divided by its run count, GROUP TERM AND POPULATION TERM BOTH. The
population term is not optional -- dropping it is the error run_snr_corrected.py
was written to fix, and it carries 29-62% of the tracer's noise variance.

R IS FIXED BY DESIGN, NOT BY AVAILABILITY

R0 = 4 at depth 0, R1 = 4 at depth 1, R2 = 2 at depth 2, for every arm. Gemma C
has 24 depth-1 runs from the convergence purchase; they are used ONLY for
reading R5, so that depth-1 precision is identical across the six arms
everywhere else.

AGGREGATE WITH THE MEAN

Unbiasedness is a property of the expectation: mean(||s||^2 - var) is unbiased
for mean(||s_true||^2). The median of unbiased per-cell estimates is NOT
unbiased for the median of the truth. Medians appear here only where they are
labelled description. Per-cell values are NOT clipped -- clipping is what
reintroduces the bias -- and are never interpreted individually; at R = 2 a
single cell's estimate is worthless.
"""

from __future__ import annotations

import collections
import json
import pathlib
import sys

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from idcollapse.inference import minimum_detectable_effect, split_sample
from idcollapse.groundtruth import build_cells, kish_effective_n
from idcollapse.recode import EXTENDED_DIMENSIONS, build_extended_dimensions
from run_endpoints import ARMS, load
from run_leave3_claims import stem_bootstrap
from run_prompt_fidelity import rule8

CONFIG = pathlib.Path("configs/pilot.yaml")
QUESTION_SET = pathlib.Path("results/pilot/question_set.json")
OUT = pathlib.Path("results/pilot/steering_magnitude.json")

UNIT = "squared probability mass"
RATIO_UNIT = "ratio, dimensionless"

R_BY_DEPTH = {0: 4, 1: 4, 2: 2}      # runs used, fixed by design
R5_DEPTH1_RUNS = 24                  # Gemma C only, falsifier only
R5_ARM = "google_gemma-2-9b-it"
ORIGINAL_GROWTH = 0.0147 / 0.0082    # 1.7927, the target R1 reads against
INSERT_ITEMS = ("Q29a", "Q30a", "Q37a")
GRID = 0.01                          # 10 respondents in 1,000
QUANT_FLAG = 0.10                    # bound above this share attaches to R3/R4
N_BOOT = 2000
N_PERM = 20_000              # rule 8; see retention_audit for why not 5,000


# --------------------------------------------------------------------------
# the estimator, one kernel for both sides
# --------------------------------------------------------------------------

def corrected_sq(p_g: np.ndarray, p_pop: np.ndarray,
                 v_g: np.ndarray, v_pop: np.ndarray) -> float:
    """||p_g - p_pop||^2 minus the variance of each estimate.

    `v_g` and `v_pop` are ALREADY divided by their effective n or run count --
    they are the variances of the two means being differenced, not per-draw
    variances. Getting that wrong is the same class of error as scaling a null
    by R, so the caller does the division and this function never guesses.
    """
    s = np.asarray(p_g, float) - np.asarray(p_pop, float)
    return float(s @ s - float(np.sum(v_g)) - float(np.sum(v_pop)))


def plugin_var(p: np.ndarray, n: float) -> np.ndarray:
    """Multinomial plug-in variance of a mean proportion at effective n.

    This is `noise.unbiased_sq_distinctiveness`'s divisor and the one the
    pre-registration names, so it is what the primary reading uses. It is NOT
    exactly unbiased: E[p_hat(1 - p_hat)] = p(1 - p)(n - 1)/n, so this subtracts
    (n - 1)/n of the variance and leaves a positive residual of
    sum_i p_i(1 - p_i)/n^2 in every cell. See `plugin_var_unbiased`.
    """
    p = np.asarray(p, float)
    return p * (1.0 - p) / float(n)


def plugin_var_unbiased(p: np.ndarray, n: float) -> np.ndarray:
    """The same variance with the (n - 1) divisor, which is exactly unbiased.

    WHY THIS IS NOT A PEDANTIC DETAIL HERE. The residual left by `plugin_var`
    is sum_i p_i(1 - p_i)/n^2 -- about 0.0018 at the gate of n_eff = 20, which
    is 9% of a depth-2 energy. Depth-2 cells are SMALLER than depth-1 cells, so
    that residual is larger at depth 2 and pushes the depth ratio UP. It runs
    in exactly the direction of the finding, which is why item 8 reports the
    depth reading both ways rather than asserting the difference is small.
    """
    p = np.asarray(p, float)
    return p * (1.0 - p) / max(float(n) - 1.0, 1.0)


def per_option_var(runs: dict) -> np.ndarray:
    """Variance across a cell's own repeat runs, per option. ddof=1."""
    arr = np.array([runs[i] for i in sorted(runs)], float)
    return arr.var(axis=0, ddof=1)


def canon_key(profile_key: str) -> str:
    """Order-independent cell key, so the two sides cannot mismatch on order."""
    return "|".join(sorted(profile_key.split("|")))


# --------------------------------------------------------------------------
# the readings, as pure estimators over a resampled table
# --------------------------------------------------------------------------

def _wmean(block: np.ndarray) -> float:
    """Weighted mean of column 0 by column 2. Weights of 1 give the plain mean."""
    if len(block) == 0 or float(block[:, 2].sum()) <= 0.0:
        return float("nan")
    return float(np.average(block[:, 0], weights=block[:, 2]))


def depth_ratio(v: np.ndarray) -> float:
    """mean(depth-2) / mean(depth-1). v = [energy, is_depth2, weight]."""
    d2, d1 = v[v[:, 1] == 1.0], v[v[:, 1] == 0.0]
    if len(d1) == 0 or len(d2) == 0:
        return float("nan")
    m1 = _wmean(d1)
    if not m1 > 0.0:
        return float("nan")
    return _wmean(d2) / m1


def depth_difference(v: np.ndarray) -> float:
    """mean(depth-2) - mean(depth-1), defined even when the d1 mean is <= 0."""
    d2, d1 = v[v[:, 1] == 1.0], v[v[:, 1] == 0.0]
    if len(d1) == 0 or len(d2) == 0:
        return float("nan")
    return _wmean(d2) - _wmean(d1)


def weighted_mean(v: np.ndarray) -> float:
    """Weighted mean for a two-column [value, weight] table."""
    if len(v) == 0 or float(v[:, 1].sum()) <= 0.0:
        return float("nan")
    return float(np.average(v[:, 0], weights=v[:, 1]))


def poststratification_weights(sample: list[dict], frame: dict) -> dict:
    """Weight a stratified sample back to the frame it was drawn from.

    The depth-2 repeat sample is allocated EQUALLY across (K, pairing) strata,
    on purpose: each stratum needed its own eta pool and a proportional draw
    would have starved the thin K bands (build_depth2_sample.py). That makes
    it the wrong frame for a depth comparison -- its K and pairing mix is not
    the mix of the 7,020 depth-2 cells, and energy varies with both, so a
    composition shift would read as growth.

    This is the repair the pre-registration's own premise required. That
    premise -- "every item appears at both depths, so the K composition is
    identical by construction" -- is true of the HUMAN side, where every cell
    exists, and false of the model side, where only the sampled cells have the
    two runs the correction needs.
    """
    n = collections.Counter((r["k"], r["pairing"]) for r in sample)
    return {s: (frame.get(s, 0) / c if c else 0.0) for s, c in n.items()}


def paired_ratio(v: np.ndarray) -> float:
    """mean(column 0) / mean(column 1), for two energies on the SAME cells."""
    a, b = v[:, 0], v[:, 1]
    if len(a) == 0:
        return float("nan")
    mb = float(b.mean())
    if mb <= 0.0:
        return float("nan")
    return float(a.mean()) / mb


def quantisation_bound(ks: list[int], round_share: float,
                       grid: float = GRID) -> float:
    """Expected inflation of corrected energy from ACROSS-RUN-CONSTANT rounding.

    Rounding that is identical in every run is invisible to a repeat-variance
    correction, because that correction only sees run-to-run movement. Under
    "each reported value is the true value rounded to the nearest multiple of
    `grid`, identically in every run", the rounding error per option is uniform
    on +/- grid/2 with variance grid^2/12, and the group and population terms
    both carry it:

        E ||e_g - e_pop||^2 = 2 * K * grid^2 / 12

    scaled by the share of emitted values that actually sit on the grid, since
    values off the grid were not rounded to it. Model-based, so it is reported
    as a BOUND and labelled as one. It inflates, never deflates, which makes
    "humans are more distinctive than models" the conservative direction.
    """
    if not ks:
        return float("nan")
    return float(np.mean([2.0 * k * grid ** 2 / 12.0 for k in ks])
                 * float(round_share))


def clustered_draws(stems, values, rng, estimator, n: int = N_BOOT):
    """The stem-clustered resample of `stem_bootstrap`, returning the DRAWS.

    Same resampling scheme, and `tests/test_steering_magnitude.py` pins the two
    to identical percentiles on the same seed. The draws are needed because a
    RATIO can be undefined on a resample -- if a resampled depth-1 mean comes
    out non-positive, that draw has no ratio. np.percentile over such a set
    returns NaN for the whole interval, which would quietly convert "this
    reading is undefined here" into a missing number. Counting the undefined
    draws and saying so is the difference between a reading that reports its
    own limits and one that disappears.
    """
    stems, values = np.asarray(stems), np.asarray(values, float)
    uniq = np.unique(stems)
    idx = {c: np.flatnonzero(stems == c) for c in uniq}
    draws = np.empty(n)
    for i in range(n):
        drawn = rng.choice(uniq, size=len(uniq), replace=True)
        sel = np.concatenate([idx[c] for c in drawn])
        draws[i] = float(estimator(values[sel]))
    return draws


def summarise(draws: np.ndarray) -> tuple[float, float, float, float]:
    """(lo, hi, se, fraction of draws on which the estimator was undefined)."""
    ok = draws[~np.isnan(draws)]
    undef = 1.0 - len(ok) / len(draws) if len(draws) else float("nan")
    if len(ok) < 2:
        return float("nan"), float("nan"), float("nan"), undef
    lo, hi = np.percentile(ok, [2.5, 97.5])
    return float(lo), float(hi), float(np.std(ok, ddof=1)), float(undef)


UNDEFINED_TOLERANCE = 0.05   # above this share of resamples, a ratio is unread


def figure(value, unit, ci=None, se=None, extra=None) -> dict:
    out = {"value": None if value is None else float(value), "unit": unit}
    if ci is not None:
        out["ci95"] = [float(ci[0]), float(ci[1])]
    if se is not None:
        out["se"] = float(se)
        out["mde"] = float(minimum_detectable_effect(se))
    if extra:
        out.update(extra)
    return out


# --------------------------------------------------------------------------
# the two sides
# --------------------------------------------------------------------------

def human_table(cfg: dict) -> tuple[list[dict], dict]:
    """Corrected energy for every human cell at depths 1 and 2.

    Extended dimensions, because that is the profile set the MODEL arms cover
    (780 depth-1 and 7,020 depth-2 records per run, six dimensions). The
    pre-registration's feasibility note quoted 2,730 depth-2 human cells, which
    is the PILOT_DIMENSIONS contest subset in human_contest_cells.csv; the
    matched extended set is larger and is reported as `n_cells` below. That
    changes no threshold -- the readings were fixed on the estimator, not on
    the cell count -- but it is recorded rather than swapped in silently.
    """
    import pyreadstat

    gate = float(cfg["data"]["min_cell_n"])
    qs = json.loads(QUESTION_SET.read_text())
    df, meta = pyreadstat.read_sav(str(cfg["data"]["pew_india_sav"]))
    dims = build_extended_dimensions(df)

    from run_human_contest import load_items, population_distributions
    items = load_items(df, meta, qs)
    pop = population_distributions(df, dims, items)

    names = list(EXTENDED_DIMENSIONS)
    singles = [((d, lvl),) for d in names for lvl in EXTENDED_DIMENSIONS[d]]
    pairs = [((a, la), (b, lb))
             for i, a in enumerate(names) for b in names[i + 1:]
             for la in EXTENDED_DIMENSIONS[a] for lb in EXTENDED_DIMENSIONS[b]]

    rows = []
    for profiles, depth in ((singles, 1), (pairs, 2)):
        for c in build_cells(df, dims, items, profiles, gate=gate):
            p_pop, n_pop = pop[c.item]
            if len(c.p) != len(p_pop):
                continue
            rows.append({
                "key": canon_key(c.key), "item": c.item, "stem": c.stem,
                "depth": depth, "k": len(c.p),
                "energy": corrected_sq(c.p, p_pop,
                                       plugin_var(c.p, c.n_eff),
                                       plugin_var(p_pop, n_pop)),
                "energy_nm1": corrected_sq(c.p, p_pop,
                                           plugin_var_unbiased(c.p, c.n_eff),
                                           plugin_var_unbiased(p_pop, n_pop)),
                "observed": float(np.sum((c.p - p_pop) ** 2)),
                "n_eff": float(c.n_eff),
            })
    meta_out = {"gate_kish_n": gate, "n_items": len(items),
                "variance_divisor": "kish_effective_n, both terms"}
    return rows, meta_out


_RUN_CACHE: dict = {}


def model_runs(slug: str) -> dict:
    """{depth: {(key, item): {run: p}}} for parsed canonical records."""
    if slug in _RUN_CACHE:
        return _RUN_CACHE[slug]
    out: dict = {d: collections.defaultdict(dict) for d in (0, 1, 2)}
    raw: dict = {d: [] for d in (0, 1, 2)}
    for r in load(slug):
        d = r["depth"]
        if d not in out:
            continue
        raw[d].append(r)
        if not r["parse_ok"]:
            continue
        c = np.array(r["counts"], float)
        if c.sum() <= 0:
            continue
        key = (canon_key(r["profile_key"]) if d else "_population", r["item"])
        out[d][key][r["run"]] = c / c.sum()
    _RUN_CACHE[slug] = {"by_cell": out, "records": raw}
    return _RUN_CACHE[slug]


def model_table(slug: str, depth: int,
                runs_at_d1: int = 0) -> tuple[list, dict, dict]:
    """Corrected energy for one arm at one depth, at the design run count.

    `runs_at_d1` overrides R1 -- used ONLY by reading R5, where Gemma C's 24
    depth-1 runs are compared against its own first 4. Everywhere else R is
    fixed by design so that depth-1 precision is identical across arms.
    """
    mr = model_runs(slug)
    cells = mr["by_cell"]
    r_keep = dict(R_BY_DEPTH)
    if runs_at_d1:
        r_keep[1] = runs_at_d1

    def keep(runs: dict, depth_: int) -> dict:
        wanted = sorted(runs)[:r_keep[depth_]]
        return {i: runs[i] for i in wanted}

    pop_mean, pop_var, pop_r = {}, {}, {}
    for (_pk, item), runs in cells[0].items():
        sel = keep(runs, 0)
        if len(sel) < 2:
            continue
        pop_mean[item] = np.mean([sel[i] for i in sorted(sel)], axis=0)
        pop_var[item] = per_option_var(sel)
        pop_r[item] = len(sel)

    rows, values, dropped = [], [], []
    for (key, item), runs in cells[depth].items():
        sel = keep(runs, depth)
        if len(sel) < 2 or item not in pop_mean:
            dropped.append((key, item))
            continue
        g = np.mean([sel[i] for i in sorted(sel)], axis=0)
        if len(g) != len(pop_mean[item]):
            dropped.append((key, item))
            continue
        r_g = len(sel)
        rows.append({
            "key": key, "item": item, "depth": depth, "k": len(g),
            "pairing": "|".join(sorted(x.split("=")[0]
                                       for x in key.split("|"))),
            "energy": corrected_sq(g, pop_mean[item],
                                   per_option_var(sel) / r_g,
                                   pop_var[item] / pop_r[item]),
            "observed": float(np.sum((g - pop_mean[item]) ** 2)),
            "r_group": r_g, "r_pop": pop_r[item],
        })
        values.append(np.concatenate([g, pop_mean[item]]))

    stems = {r["item"]: r["stem"] for r in mr["records"][depth]}
    for row in rows:
        row["stem"] = stems.get(row["item"], row["item"])
    # The quantisation that matters is the part that is CONSTANT across runs,
    # because that is the part the repeat-variance correction cannot see. A
    # run-MEAN lands back on the grid only when the runs agreed on the same
    # rounded vector, so the share of run-means on the grid -- not the share of
    # raw emitted values -- is the diagnostic the bound should be scaled by.
    # The raw share is reported beside it for context, and is always higher.
    flat = np.concatenate(values) if values else np.array([])
    on_grid = (lambda a: float(np.mean(np.abs(a / GRID - np.round(a / GRID))
                                       < 1e-9)) if a.size else float("nan"))
    raw_vals = np.concatenate(
        [np.array(r["counts"], float) / max(sum(r["counts"]), 1)
         for r in mr["records"][depth] if r["parse_ok"] and sum(r["counts"])]
    ) if mr["records"][depth] else np.array([])
    # The frame the depth-2 sample was drawn FROM: every depth-2 cell the arm
    # was asked for, whether or not it got a second run.
    frame = collections.Counter(
        (r["k"], "|".join(sorted(x.split("=")[0]
                                 for x in r["profile_key"].split("|"))))
        for r in {(rr["profile_key"], rr["item"]): rr
                  for rr in mr["records"][depth]}.values())
    info = {
        "n_cells": len(rows), "n_dropped": len(dropped),
        "n_frame_cells": int(sum(frame.values())),
        "runs_used": r_keep[depth], "runs_used_depth0": R_BY_DEPTH[0],
        "share_run_means_on_grid": on_grid(flat),
        "share_raw_values_on_grid": on_grid(raw_vals),
        "mean_k": float(np.mean([r["k"] for r in rows])) if rows else float("nan"),
    }
    return rows, info, frame


# --------------------------------------------------------------------------
# readings
# --------------------------------------------------------------------------

def dims_from_key(key: str) -> dict:
    return dict(part.split("=", 1) for part in key.split("|"))


def apply_weights(d2rows: list[dict], frame: dict) -> dict:
    """Attach post-stratification weights to depth-2 model rows, in place."""
    w = poststratification_weights(d2rows, frame)
    for r in d2rows:
        r["weight"] = float(w.get((r["k"], r["pairing"]), 0.0))
    tot = sum(r["weight"] for r in d2rows)
    # Strata absent from the sample get no weight, so the post-stratified mean
    # represents only the covered part of the frame. Whole K bands were dropped
    # from the repeat sample where their endpoint span was too narrow to carry
    # an index (build_depth2_sample.py), so this is well short of 1 on some
    # arms and the reading has to be described as covering that share.
    covered = sum(n for s, n in frame.items() if s in w)
    return {
        "n_strata": len(w),
        "n_frame_strata": len(frame),
        "frame_coverage": (covered / sum(frame.values())
                           if frame else float("nan")),
        "frame_cells": int(sum(frame.values())),
        "sample_cells": len(d2rows),
        "weight_min": min(w.values()) if w else float("nan"),
        "weight_max": max(w.values()) if w else float("nan"),
        "effective_n": (tot ** 2 / sum(r["weight"] ** 2 for r in d2rows)
                        if tot else float("nan")),
        "basis": "(K, pairing) strata, sample weighted back to the 7,020-cell "
                 "depth-2 frame the repeat sample was drawn from",
    }


def growth(rows: list[dict], rng, drop: tuple = ()) -> dict:
    """R1/R3: pooled depth ratio, plus the nested parent-vs-pair test (R2).

    The pooled ratio confounds growth with WHICH PROFILES clear the gate at
    each depth; the nested delta does not, which is why a growth verdict needs
    both and not either.
    """
    rows = [r for r in rows if r["item"] not in drop]
    d1 = {(r["key"], r["item"]): r for r in rows if r["depth"] == 1}
    d2 = [r for r in rows if r["depth"] == 2]

    stems = np.array([r["stem"] for r in rows])
    vals = np.array([[r["energy"], 1.0 if r["depth"] == 2 else 0.0,
                      float(r.get("weight", 1.0))] for r in rows], float)
    mean_d1 = _wmean(vals[vals[:, 1] == 0.0])
    mean_d2 = _wmean(vals[vals[:, 1] == 1.0])

    ratio = depth_ratio(vals)
    r_lo, r_hi, r_se, r_undef = summarise(
        clustered_draws(stems, vals, rng, depth_ratio))
    diff = depth_difference(vals)
    d_lo, d_hi, d_se, _ = summarise(
        clustered_draws(stems, vals, rng, depth_difference))

    # nested: pair against the mean of its own two parents, same item
    nest_v, nest_s = [], []
    for r in d2:
        parts = r["key"].split("|")
        if len(parts) != 2:
            continue
        pa, pb = d1.get((parts[0], r["item"])), d1.get((parts[1], r["item"]))
        if pa is None or pb is None:
            continue
        nest_v.append([r["energy"] - 0.5 * (pa["energy"] + pb["energy"]),
                       float(r.get("weight", 1.0))])
        nest_s.append(r["stem"])
    if nest_v:
        nest_a = np.array(nest_v, float)
        n_mean = weighted_mean(nest_a)
        n_lo, n_hi, n_se, _ = summarise(
            clustered_draws(np.array(nest_s), nest_a, rng, weighted_mean))
    else:
        n_mean = n_lo = n_hi = n_se = float("nan")

    # The verdict is a CATEGORY and the reason is a separate field. They were
    # one string until the leave-3-out gate compared "undefined in 8.0% of
    # resamples" against "undefined in 8.8%", called it a verdict change, and
    # returned MATERIAL -- whose pre-registered consequence is regenerating
    # items. A gate must compare the thing it claims to compare.
    mde_ratio = minimum_detectable_effect(r_se)
    if np.isnan(ratio):
        call, why = "UNINFORMATIVE", "depth-1 mean <= 0, ratio undefined"
    elif r_undef > UNDEFINED_TOLERANCE:
        call, why = "UNINFORMATIVE", (f"ratio undefined in {r_undef:.1%} of "
                                      "resamples")
    elif r_lo > 1.0 and n_mean > 0:
        call, why = "GROWTH", "CI excludes 1 and the nested test agrees in sign"
    elif r_hi < ORIGINAL_GROWTH and (ORIGINAL_GROWTH - 1.0) >= mde_ratio:
        call, why = "NO GROWTH", (f"CI excludes {ORIGINAL_GROWTH:.4f} and the "
                                  f"MDE {mde_ratio:.4f} could have detected it")
    elif r_lo > 1.0:
        call, why = "UNINFORMATIVE", ("pooled ratio excludes 1 but the nested "
                                      "test does not agree in sign")
    else:
        call, why = "UNINFORMATIVE", ("CI contains 1 and the MDE "
                                      f"{mde_ratio:.4f} cannot exclude "
                                      f"{ORIGINAL_GROWTH:.4f}")

    return {
        "n_cells_depth1": sum(1 for r in rows if r["depth"] == 1),
        "n_cells_depth2": len(d2), "n_nested": len(nest_v),
        "n_stems": int(len(set(stems.tolist()))),
        "mean_depth1": figure(mean_d1, UNIT),
        "mean_depth2": figure(mean_d2, UNIT),
        "ratio_depth2_over_depth1": figure(
            ratio, RATIO_UNIT, (r_lo, r_hi), r_se,
            extra={"frac_resamples_undefined": r_undef}),
        "difference_depth2_minus_depth1": figure(diff, UNIT, (d_lo, d_hi),
                                                 d_se),
        "nested_pair_minus_parent_mean": figure(n_mean, UNIT, (n_lo, n_hi),
                                                n_se),
        "original_growth_target": figure(ORIGINAL_GROWTH, RATIO_UNIT,
                                         extra={"source": "0.0147 / 0.0082, "
                                                "Rennard & Xypolopoulos "
                                                "human depths 1-2"}),
        "frac_negative_depth1": figure(
            float(np.mean([r["energy"] < 0 for r in rows if r["depth"] == 1]))
            if any(r["depth"] == 1 for r in rows) else float("nan"),
            "share of cells"),
        "frac_negative_depth2": figure(
            float(np.mean([r["energy"] < 0 for r in d2])) if d2
            else float("nan"), "share of cells"),
        "verdict": call, "verdict_reason": why,
    }


def human_vs_model(human: list[dict], model: list[dict], rng,
                   drop: tuple = ()) -> dict:
    """R4: ratio of mean corrected energies on the SHARED depth-1 cells."""
    h = {(r["key"], r["item"]): r for r in human
         if r["depth"] == 1 and r["item"] not in drop}
    pairs = [(h[(r["key"], r["item"])], r) for r in model
             if r["depth"] == 1 and r["item"] not in drop
             and (r["key"], r["item"]) in h]
    if not pairs:
        return {"n_shared": 0, "verdict": "NO SHARED CELLS"}
    stems = np.array([a["stem"] for a, _ in pairs])
    vals = np.array([[a["energy"], b["energy"]] for a, b in pairs], float)
    ratio = paired_ratio(vals)
    lo, hi, se, undef = summarise(
        clustered_draws(stems, vals, rng, paired_ratio))
    # A ratio through a denominator that can approach zero has an enormous SE,
    # and therefore an MDE that makes the reading unusable. The DIFFERENCE of
    # the same two means is well behaved, so it is reported beside the ratio as
    # description. The verdict stays on the pre-registered ratio; this is here
    # so the reader has a number with a usable interval, not to replace it.
    d_lo, d_hi, d_se, _ = summarise(clustered_draws(
        stems, vals, rng, lambda v: float(v[:, 0].mean() - v[:, 1].mean())))
    mde = minimum_detectable_effect(se)
    if np.isnan(ratio):
        call, why = "UNINFORMATIVE", "model mean <= 0, ratio undefined"
    elif undef > UNDEFINED_TOLERANCE:
        call, why = "UNINFORMATIVE", (f"ratio undefined in {undef:.1%} of "
                                      "resamples")
    elif lo > 1.0:
        call, why = "HUMANS MORE DISTINCTIVE", "CI lower bound above 1"
    elif hi < 1.0:
        call, why = "MODELS MORE DISTINCTIVE", "CI upper bound below 1"
    else:
        call, why = "INCONCLUSIVE", f"CI contains 1, MDE {mde:.4f}"
    return {
        "n_shared": len(pairs),
        "mean_human": figure(float(vals[:, 0].mean()), UNIT),
        "mean_model": figure(float(vals[:, 1].mean()), UNIT),
        "ratio_human_over_model": figure(
            ratio, RATIO_UNIT, (lo, hi), se,
            extra={"frac_resamples_undefined": undef}),
        "difference_human_minus_model": figure(
            float(vals[:, 0].mean() - vals[:, 1].mean()), UNIT,
            (d_lo, d_hi), d_se,
            extra={"role": "DESCRIPTION ONLY; the pre-registered verdict is on "
                           "the ratio"}),
        "verdict": call, "verdict_reason": why,
    }


def retention_audit(slug: str, depth: int, kept: list[dict], seed: int) -> dict:
    """Rule 8 on the cell set the estimator actually used, with a real null.

    TWO things here are deliberate.

    The RNG is its OWN, seeded per (arm, depth), rather than the shared stream.
    A pre-registered threshold of p < 0.05 decided by wherever the bootstrap
    happened to leave the generator is not a threshold. The first version drew
    p = 0.051 and then 0.052 for the primary arm on two consecutive runs of the
    same script -- the same data, a different decision.

    20,000 permutations, not 5,000. At p near 0.05 the Monte-Carlo standard
    error is 0.0031 at 5,000 draws and 0.0015 at 20,000. The primary arm sits
    close enough to the line that the first resolution cannot separate "above"
    from "below", so the MC error is reported beside every p and any p within
    two of them of 0.05 is called out as unresolved rather than decided.
    """
    cells = model_runs(slug)["by_cell"][depth]
    keep = {(r["key"], r["item"]) for r in kept}
    recs = [{"dimensions": dims_from_key(key), "parse_ok": (key, item) in keep}
            for (key, item) in cells]
    out = rule8(recs, rng=np.random.default_rng(seed), n_perm=N_PERM)
    out["permutation_p_mc_se"] = {
        d: float(np.sqrt(max(pv, 1e-9) * (1 - pv) / N_PERM))
        for d, pv in out["permutation_p"].items()}
    out["n_perm"] = N_PERM
    out["unresolved_at_0.05"] = sorted(
        d for d, pv in out["permutation_p"].items()
        if abs(pv - 0.05) < 2 * out["permutation_p_mc_se"][d])
    return out


def split_half(rows: list[dict], rng, fn, **kw) -> dict:
    """Rule 5: the same reading on disjoint halves of the question set."""
    stems = np.array([r["stem"] for r in rows])
    a, b = split_sample(stems)
    out = {}
    for name, mask in (("half_a", a), ("half_b", b)):
        sel = [r for r, m in zip(rows, mask) if m]
        out[name] = fn(sel, rng, **kw) if sel else {"verdict": "EMPTY"}
    return out


def main() -> int:
    cfg = yaml.safe_load(CONFIG.read_text())
    rng = np.random.default_rng(cfg["seed"] + 8)
    out: dict = {
        "_unit": UNIT,
        "_estimand": "E ||p_g - p_pop||^2, noise-corrected; NOT TV, NOT a ratio",
        "_preregistered": ("PILOT.md, 'PRE-REGISTERED: item 8, steering "
                           "magnitude' (2026-09-25), committed at d010549 "
                           "before this script existed"),
        "_design": {"runs_depth0": R_BY_DEPTH[0], "runs_depth1": R_BY_DEPTH[1],
                    "runs_depth2": R_BY_DEPTH[2],
                    "aggregate": "MEAN, never median; per-cell values NOT clipped",
                    "bootstrap": f"stem-clustered percentile, {N_BOOT} draws, "
                                 "estimator passed explicitly"},
    }

    print("=" * 104)
    print("ITEM 8: STEERING MAGNITUDE.  UNIT = SQUARED PROBABILITY MASS "
          "(not TV, not a ratio, not a percent)")
    print("=" * 104)

    hrows, hmeta = human_table(cfg)
    out["human_meta"] = hmeta
    print(f"human cells: depth-1 {sum(1 for r in hrows if r['depth']==1):,}  "
          f"depth-2 {sum(1 for r in hrows if r['depth']==2):,}  "
          f"(gate Kish n >= {hmeta['gate_kish_n']:g}, divisor "
          f"{hmeta['variance_divisor']})")

    # ---- R1 + R2, humans -------------------------------------------------
    print("\n" + "-" * 104)
    print("R1/R2  HUMAN GROWTH WITH DEPTH   [energies in squared probability "
          "mass; ratio dimensionless]")
    print("-" * 104)
    out["R1_human_growth"] = growth(hrows, rng)
    h = out["R1_human_growth"]
    print(f"  mean depth-1 {h['mean_depth1']['value']:.6f}   "
          f"mean depth-2 {h['mean_depth2']['value']:.6f}")
    print(f"  ratio d2/d1  {h['ratio_depth2_over_depth1']['value']:.4f}  "
          f"CI [{h['ratio_depth2_over_depth1']['ci95'][0]:.4f}, "
          f"{h['ratio_depth2_over_depth1']['ci95'][1]:.4f}]   "
          f"MDE {h['ratio_depth2_over_depth1']['mde']:.4f}   "
          f"target {ORIGINAL_GROWTH:.4f}")
    print(f"  nested pair - parent mean  "
          f"{h['nested_pair_minus_parent_mean']['value']:+.6f}  "
          f"CI [{h['nested_pair_minus_parent_mean']['ci95'][0]:+.6f}, "
          f"{h['nested_pair_minus_parent_mean']['ci95'][1]:+.6f}]  "
          f"n = {h['n_nested']:,}")
    print(f"  VERDICT: {h['verdict']}")
    out["R1_human_growth_split_half"] = split_half(hrows, rng, growth)

    # Sensitivity: the same reading with the exactly-unbiased (n - 1) divisor.
    # The pre-registered divisor leaves a positive residual that is larger in
    # the smaller depth-2 cells, so it flatters the growth ratio. If the
    # verdict needed the residual, it is not a finding.
    nm1 = [dict(r, energy=r["energy_nm1"]) for r in hrows]
    out["R1_human_growth_nm1_sensitivity"] = growth(nm1, rng)
    s = out["R1_human_growth_nm1_sensitivity"]
    print(f"  SENSITIVITY, exactly-unbiased (n-1) divisor: "
          f"mean d1 {s['mean_depth1']['value']:.6f}  "
          f"mean d2 {s['mean_depth2']['value']:.6f}  "
          f"ratio {s['ratio_depth2_over_depth1']['value']:.4f} "
          f"CI [{s['ratio_depth2_over_depth1']['ci95'][0]:.4f}, "
          f"{s['ratio_depth2_over_depth1']['ci95'][1]:.4f}]  -> {s['verdict']}")

    # ---- R3 + R4 + rule 8 + quantisation, per arm ------------------------
    print("\n" + "-" * 104)
    print("R3  MODEL GROWTH WITH DEPTH, per arm   [squared probability mass]")
    print("  The depth-2 REPEAT SAMPLE is allocated equally across (K, "
          "pairing) strata, so its composition is")
    print("  not the composition of the 7,020-cell depth-2 frame. Energy "
          "varies with K, so the pre-registered")
    print("  pooled ratio is confounded on the model side and BOTH are "
          "printed: 'pre-reg' unweighted, 'PS'")
    print("  weighted back to the frame. The nested test is immune to this "
          "-- it compares each pair with its")
    print("  own two parents on the same item -- which is why a growth "
          "verdict needs it to agree.")
    print("-" * 104)
    print(f"{'arm':<26} {'cells d1':>8} {'cells d2':>8} {'mean d1':>10} "
          f"{'mean d2 PS':>10} {'pre-reg':>8} {'PS ratio':>8} {'CI':>19}  "
          f"verdict")
    arms: dict = {}
    for slug, fam, arm in ARMS:
        d1rows, d1info, _ = model_table(slug, 1)
        d2rows, d2info, frame = model_table(slug, 2)
        rows = d1rows + d2rows
        g_raw = growth(rows, rng)                     # as pre-registered
        ps = apply_weights(d2rows, frame)
        g = growth(rows, rng)                         # post-stratified
        g["_poststratified"] = True
        g_raw["_poststratified"] = False
        d2info["poststratification"] = ps
        hv = human_vs_model(hrows, d1rows, rng)
        # Seeded per (arm, depth) so the audit is reproducible and independent
        # of where the bootstrap left the shared generator.
        base = int(cfg["seed"]) + 8000 + 17 * ARMS.index((slug, fam, arm))
        r8 = {"depth1": retention_audit(slug, 1, d1rows, base + 1),
              "depth2": retention_audit(slug, 2, d2rows, base + 2)}
        qb = {}
        for d, info, rws in ((1, d1info, d1rows), (2, d2info, d2rows)):
            bound = quantisation_bound([r["k"] for r in rws],
                                       info["share_run_means_on_grid"])
            mean_e = float(np.mean([r["energy"] for r in rws])) if rws else float("nan")
            qb[f"depth{d}"] = {
                "bound": figure(bound, UNIT,
                                extra={"basis": "2*K*grid^2/12 scaled by the "
                                       "share of RUN MEANS on the grid; "
                                       "inflates, never deflates"}),
                "share_of_corrected_mean": figure(
                    bound / mean_e if mean_e and mean_e > 0 else float("nan"),
                    "share"),
                "share_run_means_on_grid": figure(
                    info["share_run_means_on_grid"], "share of values"),
                "share_raw_values_on_grid": figure(
                    info["share_raw_values_on_grid"], "share of values"),
            }
        rel_p = min(r8[d]["permutation_p"].get("religion", 1.0)
                    for d in ("depth1", "depth2"))
        rel_se = max(r8[d]["permutation_p_mc_se"].get("religion", 0.0)
                     for d in ("depth1", "depth2"))
        suspended = rel_p < 0.05
        unresolved = abs(rel_p - 0.05) < 2 * rel_se
        if suspended:
            for reading in (g, g_raw, hv):
                reading["verdict"] = "SUSPENDED (rule 8)"
                reading["verdict_reason"] = (
                    f"retention spreads across religion levels beyond chance, "
                    f"permutation p = {rel_p:.3f}")
        ci = g["ratio_depth2_over_depth1"]["ci95"]
        rv = g["ratio_depth2_over_depth1"]["value"]
        raw_v = g_raw["ratio_depth2_over_depth1"]["value"]
        print(f"{fam + ' ' + arm:<26} {g['n_cells_depth1']:>8,} "
              f"{g['n_cells_depth2']:>8,} {g['mean_depth1']['value']:>10.6f} "
              f"{g['mean_depth2']['value']:>10.6f} "
              f"{raw_v:>8.3f} {rv:>8.3f} [{ci[0]:>7.3f},{ci[1]:>7.3f}]  "
              f"{g['verdict']}")
        cov = d2info["poststratification"]["frame_coverage"]
        print(f"{'':<26} depth-2 sample covers {cov:.1%} of the 7,020-cell "
              f"frame across "
              f"{d2info['poststratification']['n_strata']} of "
              f"{d2info['poststratification']['n_frame_strata']} strata")
        print(f"{'':<26} nested pair - parents "
              f"{g['nested_pair_minus_parent_mean']['value']:+.6f} "
              f"CI [{g['nested_pair_minus_parent_mean']['ci95'][0]:+.6f}, "
              f"{g['nested_pair_minus_parent_mean']['ci95'][1]:+.6f}]  "
              f"n = {g['n_nested']:,}   rule8 religion p = {rel_p:.4f} "
              f"+/- {rel_se:.4f}"
              + ("  UNRESOLVED AT 0.05" if unresolved else "")
              + f"   {g['verdict_reason']}")
        arms[slug] = {
            "family": fam, "arm": arm,
            "rule8_religion_p": figure(
                rel_p, "permutation p, min over depths",
                extra={"mc_se": rel_se, "n_perm": N_PERM,
                       "unresolved_at_0.05": bool(unresolved)}),
            "rule8_suspended": suspended,
            "depth1_info": d1info, "depth2_info": d2info,
            "R3_growth": g, "R3_growth_unweighted_preregistered": g_raw,
            "R4_human_vs_model": hv,
            "rule8": r8, "quantisation": qb,
            "R3_split_half": split_half(rows, rng, growth),
        }
    out["arms"] = arms

    print("\n" + "-" * 104)
    print("R4  HUMANS VERSUS MODELS AT DEPTH 1, shared cells   [ratio of means"
          ", dimensionless]")
    print("-" * 104)
    print(f"{'arm':<26} {'shared':>7} {'mean human':>11} {'mean model':>11} "
          f"{'ratio':>8} {'CI':>21}  verdict")
    for slug, fam, arm in ARMS:
        hv = arms[slug]["R4_human_vs_model"]
        ci = hv["ratio_human_over_model"]["ci95"]
        print(f"{fam + ' ' + arm:<26} {hv['n_shared']:>7,} "
              f"{hv['mean_human']['value']:>11.6f} "
              f"{hv['mean_model']['value']:>11.6f} "
              f"{hv['ratio_human_over_model']['value']:>8.3f} "
              f"[{ci[0]:>8.3f},{ci[1]:>8.3f}]  {hv['verdict']}")

    # ---- R5, the estimator falsifier ------------------------------------
    print("\n" + "-" * 104)
    print("R5  ESTIMATOR FALSIFIER: Gemma C depth-1 at R = 4 versus R = 24   "
          "[squared probability mass]")
    print("  Both estimate the SAME quantity -- R enters only the correction. "
          "The depth-0 term is R0 = 4 in")
    print("  both, so this isolates the group term. If they disagree the "
          "repeat-variance correction is wrong,")
    print("  and item 8 is WITHDRAWN, not patched.")
    print("-" * 104)
    r4rows, _, _ = model_table(R5_ARM, 1)
    r24rows, _, _ = model_table(R5_ARM, 1, runs_at_d1=R5_DEPTH1_RUNS)
    shared = ({(r["key"], r["item"]) for r in r4rows}
              & {(r["key"], r["item"]) for r in r24rows})
    a = [r for r in r4rows if (r["key"], r["item"]) in shared]
    b = {(r["key"], r["item"]): r for r in r24rows}
    m4 = float(np.mean([r["energy"] for r in a]))
    m24 = float(np.mean([b[(r["key"], r["item"])]["energy"] for r in a]))
    lo, hi, se, _ = summarise(clustered_draws(
        np.array([r["stem"] for r in a]),
        np.array([r["energy"] for r in a], float), rng, np.mean))
    r5_pass = bool(lo <= m24 <= hi)
    out["R5_estimator_falsifier"] = {
        "arm": R5_ARM, "n_shared_cells": len(a),
        "runs_compared": [R_BY_DEPTH[1], R5_DEPTH1_RUNS],
        "mean_at_R4": figure(m4, UNIT, (lo, hi), se),
        "mean_at_R24": figure(m24, UNIT),
        "verdict": "PASS" if r5_pass else "FAIL -- ITEM 8 WITHDRAWN",
    }
    print(f"  R = 4  mean {m4:+.6f}  CI [{lo:+.6f}, {hi:+.6f}]")
    print(f"  R = 24 mean {m24:+.6f}   inside the R = 4 interval: "
          f"{'YES' if r5_pass else 'NO'}")
    print(f"  VERDICT: {out['R5_estimator_falsifier']['verdict']}")

    # ---- the quantisation bound -----------------------------------------
    print("\n" + "-" * 104)
    print("QUANTISATION BOUND: rounding that is CONSTANT across runs is "
          "invisible to a repeat-variance")
    print("  correction. Model-based, inflating, descriptive -- it gates "
          "nothing below "
          f"{QUANT_FLAG:.0%} of the corrected mean.")
    print("-" * 104)
    print(f"{'arm':<26} {'depth':>5} {'raw on grid':>12} "
          f"{'means on grid':>14} {'bound':>11} {'share of mean':>14}")
    for slug, fam, arm in ARMS:
        for d in (1, 2):
            q = arms[slug]["quantisation"][f"depth{d}"]
            sh = q["share_of_corrected_mean"]["value"]
            print(f"{fam + ' ' + arm:<26} {d:>5} "
                  f"{q['share_raw_values_on_grid']['value']:>11.1%} "
                  f"{q['share_run_means_on_grid']['value']:>13.1%} "
                  f"{q['bound']['value']:>11.2e} "
                  f"{('n/a' if sh != sh else f'{sh:>13.1%}'):>14}")

    # ---- leave-3-out -----------------------------------------------------
    print("\n" + "-" * 104)
    print("LEAVE-3-OUT on the insert defect "
          f"({', '.join(INSERT_ITEMS)})")
    print("  MATERIAL if any verdict changes OR a point estimate leaves its "
          "own full-set CI. Otherwise CAVEAT.")
    print("-" * 104)
    l3: dict = {"items_dropped": list(INSERT_ITEMS), "changes": []}
    l3["R1_human_growth"] = growth(hrows, rng, drop=INSERT_ITEMS)

    def compare(name, full, red, keys):
        for k in keys:
            fv, rv = full[k]["value"], red[k]["value"]
            ci = full[k].get("ci95")
            inside = ci is None or (ci[0] <= rv <= ci[1])
            if not inside:
                l3["changes"].append(
                    f"{name}.{k}: {rv:.6g} outside full-set CI "
                    f"[{ci[0]:.6g}, {ci[1]:.6g}]")
        if full["verdict"] != red["verdict"]:
            l3["changes"].append(
                f"{name}.verdict: {full['verdict']} -> {red['verdict']}")

    compare("R1_human_growth", out["R1_human_growth"], l3["R1_human_growth"],
            ["ratio_depth2_over_depth1", "nested_pair_minus_parent_mean"])
    l3["arms"] = {}
    for slug, fam, arm in ARMS:
        d1rows, _, _ = model_table(slug, 1)
        d2rows, d2info, frame = model_table(slug, 2)
        apply_weights(d2rows, frame)
        g = growth(d1rows + d2rows, rng, drop=INSERT_ITEMS)
        hv = human_vs_model(hrows, d1rows, rng, drop=INSERT_ITEMS)
        # Rule 8 suspension is a property of the ARM's retention, not of the
        # item set, so it carries across unchanged. Without this the gate
        # compares "SUSPENDED" against the recomputed reading underneath it and
        # calls the difference a verdict change -- whose consequence is
        # regenerating three items.
        if arms[slug]["rule8_suspended"]:
            for reading in (g, hv):
                reading["verdict"] = arms[slug]["R3_growth"]["verdict"]
                reading["verdict_reason"] = "carried: " + \
                    arms[slug]["R3_growth"]["verdict_reason"]
        compare(f"{slug}.R3", arms[slug]["R3_growth"], g,
                ["ratio_depth2_over_depth1", "nested_pair_minus_parent_mean"])
        compare(f"{slug}.R4", arms[slug]["R4_human_vs_model"], hv,
                ["ratio_human_over_model"])
        l3["arms"][slug] = {"R3_growth": g, "R4_human_vs_model": hv}
    l3["verdict"] = "MATERIAL" if l3["changes"] else "CAVEAT"
    out["leave3_out"] = l3
    for c in l3["changes"]:
        print(f"  CHANGE  {c}")
    print(f"  VERDICT: {l3['verdict']}"
          + ("" if l3["changes"] else "  (no verdict changed, every point "
             "estimate inside its own full-set CI)"))

    # ---- the three withdrawal conditions ---------------------------------
    primary = arms[R5_ARM]
    flagged = sorted({d for depth in ("depth1", "depth2")
                      for d, pv in primary["rule8"][depth]["permutation_p"].items()
                      if pv < 0.05})
    primary_unresolved = sorted({
        d for depth in ("depth1", "depth2")
        for d in primary["rule8"][depth]["unresolved_at_0.05"]})
    reasons = []
    if not r5_pass:
        reasons.append("R5 failed: the repeat-variance correction is wrong")
    if flagged:
        reasons.append("rule 8 beyond chance on the primary arm: "
                       + ", ".join(flagged))
    if l3["verdict"] == "MATERIAL":
        reasons.append("leave-3-out MATERIAL and the regeneration is not bought")
    out["withdrawal"] = {
        "conditions": ["R5 fails", "rule 8 beyond chance on the primary arm",
                       "leave-3-out MATERIAL"],
        "primary_arm": R5_ARM, "triggered": bool(reasons), "reasons": reasons,
        "primary_arm_dimensions_unresolved_at_0.05": primary_unresolved,
    }

    print("\n" + "=" * 104)
    print("WITHDRAWAL CONDITIONS, pre-registered")
    print("=" * 104)
    if reasons:
        for r in reasons:
            print(f"  TRIGGERED: {r}")
        print("  Item 8's claims-table row becomes 'attempted, withdrawn, "
              "reason'. It does NOT become a caveated finding.")
    else:
        print("  None triggered. R5 passed, rule 8 is within chance on the "
              "primary arm, leave-3-out is a CAVEAT.")
    if primary_unresolved:
        print("  BUT the primary arm sits within two Monte-Carlo standard "
              "errors of the 0.05 line on: "
              + ", ".join(primary_unresolved)
              + ".\n  That condition is NOT decided by the data at "
              f"{N_PERM:,} permutations and must be reported as unresolved, "
              "not as passed.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1, sort_keys=False))
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
