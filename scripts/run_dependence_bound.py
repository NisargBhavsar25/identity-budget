#!/usr/bin/env python
"""Does feature dependence alone produce the human budget? Two plants on the joint.

Run:  uv run python scripts/run_dependence_bound.py    (no tokens, human data only)

Pre-registered in docs/PILOT.md, "PRE-REGISTERED: the dependence bound on the
human budget (2026-10-24, night)", written before this file existed. The block
and this file land in the same commit; the author approves commits per wave.

THE OBJECTION

The round-6 reviewer's weakness 2: "When features are dependent, s_A + s_B
double-counts the shared component, so a human budget near 2 is partly an
artefact of marginal steering vectors, not evidence of additive composition."
Indian religion, caste and zone are strongly dependent (Cramer's V at Kish n in
dependence_confound.json), so the human budget of about 1.7 could be what
dependence returns through marginal vectors, with no additive composition at
all. The title's first clause says people nearly add up. This decides whether
that reading survives.

THE CONSTRUCTION

Two synthetic populations on the survey's ACTUAL joint distribution of the four
dimensions the human budget uses (religion, caste category, zone, gender), per
item, with each joint cell's own survey weight and Kish effective n:

  ADDITIVE-JOINT   joint cell = p_pop + e_rel + e_caste + e_zone + e_gender,
                   the effects fitted by a weighted no-interaction least squares
                   over the joint cells and re-centred to weighted zero sum, so
                   they are CONDITIONAL main effects within the joint. Additive
                   by construction; the marginals it implies carry the joint's
                   dependence, which is the reviewer's mechanism.
  COLLAPSE-JOINT   joint cell = p_pop + ONE effect, the one of its four with the
                   largest norm. A one-feature composer on the same joint.

Both are projected onto the simplex, drawn once per joint cell at that cell's
effective n, and the pipeline's own MARGINAL steering vectors are rebuilt from
the drawn joint cells by weight aggregation, so the pair's respondents sit
inside both singles as they do in the data. The per-cell regression then
returns a budget on the SAME cell set and estimator as \\HumanBudgetAll:
leave-3-out cells, decompose at the collinearity gate, median of alpha + beta
over identified cells, stem-clustered percentile bootstrap of the median, MDE
2.80 x SE. Call them B_add and B_col.

THE READINGS, quoted from the pre-registration so the verdict cannot drift

  SEPARATION            B_add - B_col >= 0.10 AND the two stem-bootstrap
                        intervals are disjoint. The 0.10 is run_depth2_snr's
                        registered separation gate, reused.
  ADDITIVE-CONSISTENT   separable, |H - B_add| < |H - B_col|, and |H - B_add|
                        inside H's own interval half-width. The title's first
                        clause stays; 4.2 and the abstract say dependence does
                        not produce the figure without additive composition.
  NOT ATTRIBUTABLE      separable but nearer the collapse plant, or outside the
                        half-width of both. The title's first clause becomes a
                        measurement; the abstract and 4.2 say dependence can
                        produce the figure without additive composition.
  NOT SEPARABLE         the plants are not separable on the human side. Read as
                        NOT ATTRIBUTABLE, with the reason named.

THE FALLBACK the reviewer named, reported either way and gating nothing: the
human budget on the weakest-dependence pairings only, the lower half of
Cramer's V in dependence_confound.json (seven of fifteen). Two bases, because
the human budget's own cell set carries the six pilot pairings and the fifteen
live in the extended construct-test cells: (1) \\HumanBudgetAll's own cells on
the pilot pairings that are among the weakest seven; (2) the extended cells on
all seven.

POWER: the fallback has three pairings on the first basis and seven on the
second; the plants' MDE is beside every figure; a null is not read as absence.
"""

from __future__ import annotations

import hashlib
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import yaml

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from idcollapse.geometry import decompose
from idcollapse.groundtruth import _simplex_project, weighted_distribution
from idcollapse.recode import PILOT_DIMENSIONS, build_dimensions, kish_effective_n
from run_dependence_confound import canon
from run_leave3_claims import INSERT_DEFECT_ITEMS, MDE_MULTIPLIER, stem_bootstrap

CONFIG = pathlib.Path("configs/pilot.yaml")
QUESTION_SET = pathlib.Path("results/pilot/question_set.json")
CELLS = pathlib.Path("results/pilot/human_contest_cells.csv")
EXTENDED_CELLS = pathlib.Path("results/pilot/construct_test_cells.csv")
PUBLISHED = pathlib.Path("results/pilot/leave3_claims.json")
DEPENDENCE = pathlib.Path("results/pilot/dependence_confound.json")
OUT = pathlib.Path("results/pilot/dependence_bound.json")

PREREGISTERED = ("docs/PILOT.md, 'PRE-REGISTERED: the dependence bound on the "
                 "human budget (2026-10-24, night)', written before this script "
                 "existed")
SEPARATION_GATE = 0.10          # run_depth2_snr.SEPARATION_GATE, reused
MISSING = "(missing)"
DIMENSIONS = list(PILOT_DIMENSIONS)      # religion, caste_category, zone, gender
VERDICTS = ("ADDITIVE-CONSISTENT", "NOT ATTRIBUTABLE", "NOT SEPARABLE")
SEED_OFFSETS = {"additive": 41, "collapse": 42, "bootstrap": 43}
DRAW_SENSITIVITY_OFFSETS = (101, 202, 303, 404)     # diagnostic redraws, points only


# ------------------------------------------------------------------ the fit

def fit_additive_effects(P: np.ndarray, W: np.ndarray, labels: list[np.ndarray]):
    """Weighted no-interaction fit of joint-cell distributions on level dummies.

    P : (n_cells, K) distributions; W : (n_cells,) survey weights;
    labels : one integer array (n_cells,) per dimension.

    Returns (mu, effects, r2). `effects[d]` is a dict {level: (K,) effect}
    re-centred so that sum_l w_d(l) e_d[l] = 0 with w_d(l) the level's marginal
    weight. Under that constraint the fitted values' weighted mean is mu, and a
    weighted least-squares fit with an intercept has weighted mean of fitted
    values equal to the weighted mean of P, so mu IS the population baseline.
    The dummy design is rank-deficient by one per dimension; the min-norm
    solution has the same fitted values as any other, and the re-centring then
    picks the one parametrisation the construction wants.

    `r2` is the weighted share of between-cell variance the no-interaction
    model explains, a summary of how additive the real joint is, not a result.
    """
    P, W = np.asarray(P, float), np.asarray(W, float)
    n, _k = P.shape
    cols, index = [np.ones(n)], []
    for d, lab in enumerate(labels):
        lab = np.asarray(lab)
        for lvl in np.unique(lab):
            cols.append((lab == lvl).astype(float))
            index.append((d, lvl))
    X = np.column_stack(cols)
    sw = np.sqrt(W)[:, None]
    coef, *_ = np.linalg.lstsq(X * sw, P * sw, rcond=None)
    mu = coef[0].copy()
    effects = [dict() for _ in labels]
    for (d, lvl), row in zip(index, coef[1:]):
        effects[d][lvl] = row.copy()
    for d, lab in enumerate(labels):
        lab = np.asarray(lab)
        lw = {lvl: float(W[lab == lvl].sum()) for lvl in effects[d]}
        total = sum(lw.values())
        mean = sum(lw[lvl] * effects[d][lvl] for lvl in effects[d]) / total
        for lvl in effects[d]:
            effects[d][lvl] = effects[d][lvl] - mean
        mu = mu + mean
    fitted = X @ coef
    pbar = (W[:, None] * P).sum(0) / W.sum()
    ss_res = float((W[:, None] * (P - fitted) ** 2).sum())
    ss_tot = float((W[:, None] * (P - pbar) ** 2).sum())
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")
    return mu, effects, r2


def additive_population(mu, effects, labels):
    """Baseline plus every feature's conditional effect. Returns (P, n_clipped)."""
    n = len(labels[0])
    out, clipped = np.empty((n, len(mu))), 0
    for i in range(n):
        p = mu.copy()
        for d, lab in enumerate(labels):
            p = p + effects[d][lab[i]]
        out[i], off = _simplex_project(p)
        clipped += off
    return out, clipped


def collapse_population(mu, effects, labels):
    """Baseline plus ONE effect, the largest-norm of the cell's own features.

    Returns (P, n_clipped, kept) where `kept[i]` is the dimension index kept.
    """
    n = len(labels[0])
    out, clipped, kept = np.empty((n, len(mu))), 0, np.empty(n, int)
    for i in range(n):
        cand = [effects[d][lab[i]] for d, lab in enumerate(labels)]
        k = int(np.argmax([np.linalg.norm(c) for c in cand]))
        out[i], off = _simplex_project(mu + cand[k])
        clipped += off
        kept[i] = k
    return out, clipped, kept


def draw_population(P: np.ndarray, n_eff: np.ndarray,
                    rng: np.random.Generator | None) -> np.ndarray:
    """One multinomial draw per joint cell at its own effective n (floor one).

    `rng=None` returns the population itself: the noise-free plant, which the
    tests use because the answer is then known exactly.
    """
    if rng is None:
        return np.asarray(P, float).copy()
    out = np.empty_like(P)
    for i, (p, n) in enumerate(zip(P, n_eff)):
        n_int = max(int(round(float(n))), 1)
        out[i] = rng.multinomial(n_int, p) / n_int
    return out


def aggregate(P: np.ndarray, W: np.ndarray, mask: np.ndarray) -> np.ndarray | None:
    """Weight-aggregated distribution over the masked joint cells."""
    w = W[mask]
    if w.sum() <= 0:
        return None
    return (w[:, None] * P[mask]).sum(0) / w.sum()


def score_pair_cells(pair_cells, P: np.ndarray, W: np.ndarray,
                     labels: list[np.ndarray], level_index: list[dict],
                     collinearity_gate: float = 0.95) -> list[tuple[float, float] | None]:
    """(alpha, beta) per pair cell, or None where the synthetic basis is
    near-collinear, from marginal vectors rebuilt out of the drawn joint cells.

    pair_cells : iterable of ((dim_a, lvl_a), (dim_b, lvl_b)) with dims as
                 indices into `labels` and levels as the strings `level_index`
                 maps to label integers.
    """
    everyone = np.ones(len(W), bool)
    p_pop = aggregate(P, W, everyone)
    out = []
    for (da, la), (db, lb) in pair_cells:
        ia, ib = level_index[da].get(la), level_index[db].get(lb)
        if ia is None or ib is None:
            out.append(None)
            continue
        in_a, in_b = labels[da] == ia, labels[db] == ib
        p_a, p_b, p_ab = (aggregate(P, W, in_a), aggregate(P, W, in_b),
                          aggregate(P, W, in_a & in_b))
        if p_a is None or p_b is None or p_ab is None:
            out.append(None)
            continue
        out.append(decompose(p_ab - p_pop, p_a - p_pop, p_b - p_pop,
                             collinearity_gate=collinearity_gate))
    return out


# ------------------------------------------------------------- the estimator

def budget_statistics(stems, coefs, rng, n_boot: int) -> dict:
    """\\HumanBudgetAll's estimator on whatever (stem, coef) rows are passed.

    Median of alpha + beta over identified cells; stem-clustered percentile
    bootstrap resampling the MEDIAN; MDE = 2.80 x SE.
    """
    stems = np.asarray(stems)
    ident = np.array([c is not None for c in coefs])
    values = np.array([c[0] + c[1] for c in coefs if c is not None], float)
    if values.size == 0:
        return {"point": None, "ci": [None, None], "se": None, "mde": None,
                "n_cells": int(len(coefs)), "n_identified": 0,
                "n_stems": int(len(np.unique(stems)))}
    lo, hi, se = stem_bootstrap(stems[ident], values, rng,
                                estimator=np.median, n=n_boot)
    return {"point": float(np.median(values)), "estimator": "median",
            "ci": [lo, hi], "se": se, "mde": MDE_MULTIPLIER * se,
            "n_cells": int(len(coefs)), "n_identified": int(ident.sum()),
            "n_stems": int(len(np.unique(stems)))}


def paired_difference_bootstrap(stems, coefs_a, coefs_b, rng, n_boot: int):
    """Interval and SE for median(B_a) - median(B_b) under ONE stem resample.

    The two plants are scored on the same cell set, so the honest interval for
    their difference resamples stems once and evaluates both medians on the
    same draw. Two independent intervals would overstate the difference's
    uncertainty; the gate's disjointness test uses those anyway, as registered.
    """
    stems = np.asarray(stems)
    uniq = np.unique(stems)
    idx = {c: np.flatnonzero(stems == c) for c in uniq}

    def med(coefs, sel):
        v = [coefs[i][0] + coefs[i][1] for i in sel if coefs[i] is not None]
        return float(np.median(v)) if v else float("nan")

    point = med(coefs_a, range(len(stems))) - med(coefs_b, range(len(stems)))
    draws = []
    for _ in range(n_boot):
        drawn = rng.choice(uniq, size=len(uniq), replace=True)
        sel = np.concatenate([idx[c] for c in drawn])
        draws.append(med(coefs_a, sel) - med(coefs_b, sel))
    draws = np.array(draws)
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return {"point": point, "ci": [float(lo), float(hi)],
            "se": float(np.std(draws, ddof=1))}


# --------------------------------------------------------------- the reading

def read_verdict(b_add: dict, b_col: dict, human: dict,
                 gate: float = SEPARATION_GATE) -> dict:
    """The pre-registered reading, on {point, ci} dicts for both plants and H.

    Pure, so the tests can hand it constructed inputs and demand each label.
    """
    diff = b_add["point"] - b_col["point"]
    disjoint = b_add["ci"][0] > b_col["ci"][1]
    separable = bool(diff >= gate and disjoint)
    h = human["point"]
    half = (human["ci"][1] - human["ci"][0]) / 2.0
    d_add, d_col = abs(h - b_add["point"]), abs(h - b_col["point"])
    nearer_additive = d_add < d_col
    inside = d_add < half
    if not separable:
        verdict = "NOT SEPARABLE"
    elif nearer_additive and inside:
        verdict = "ADDITIVE-CONSISTENT"
    else:
        verdict = "NOT ATTRIBUTABLE"
    assert verdict in VERDICTS
    return {
        "separation": {"difference": diff, "gate": gate,
                       "difference_clears_gate": bool(diff >= gate),
                       "intervals_disjoint": bool(disjoint), "met": separable},
        "attribution": {"H": h, "H_ci": list(human["ci"]), "H_half_width": half,
                        "distance_to_additive": d_add,
                        "distance_to_collapse": d_col,
                        "nearer_additive": bool(nearer_additive),
                        "inside_half_width_of_additive": bool(inside),
                        "inside_half_width_of_collapse": bool(d_col < half),
                        "read": verdict if separable else "not read: not separable"},
        "verdict": verdict,
    }


# ------------------------------------------------------------------ the data

def parse_profile(key: str) -> tuple[tuple[str, str], tuple[str, str]]:
    """'religion=Hindu|zone=South' -> (('religion','Hindu'), ('zone','South'))."""
    a, b = key.split("|")
    da, la = a.split("=", 1)
    db, lb = b.split("=", 1)
    return (da, la), (db, lb)


def joint_cells_for_item(df, dims, var, index, n_opt):
    """The item's joint over the four dimensions, missing kept as a level.

    Returns (P, W, n_eff, labels, level_index): one row per non-empty joint
    cell among respondents who answered the item; `labels[d]` are integer
    level codes and `level_index[d]` maps the level string to its code.
    """
    answered = df[var].notna()
    sub = dims.loc[answered, DIMENSIONS + ["weight"]].copy()
    for d in DIMENSIONS:
        sub[d] = sub[d].astype(object).where(sub[d].notna(), MISSING)
    resp = df.loc[answered, var].map(index).to_numpy(dtype=int)
    sub["_resp"] = resp
    groups = sub.groupby(DIMENSIONS, sort=True)
    P, W, n_eff, keys = [], [], [], []
    for key, g in groups:
        w = g["weight"].to_numpy(dtype=float)
        P.append(weighted_distribution(g["_resp"].to_numpy(dtype=int), w, n_opt))
        W.append(float(w.sum()))
        n_eff.append(kish_effective_n(w))
        keys.append(key)
    level_index = []
    labels = []
    for d, dim in enumerate(DIMENSIONS):
        levels = sorted({k[d] for k in keys})
        li = {lvl: i for i, lvl in enumerate(levels)}
        level_index.append(li)
        labels.append(np.array([li[k[d]] for k in keys], int))
    return np.array(P), np.array(W), np.array(n_eff), labels, level_index


def sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def weakest_pairings(dependence: dict) -> list[str]:
    """Lower half of Cramer's V, canonical keys: seven of fifteen."""
    rows = sorted(dependence["pairings"], key=lambda r: r["cramers_v"])
    return [canon(r["pairing"]) for r in rows[: len(rows) // 2]]


def main() -> int:
    import pyreadstat
    from run_human_contest import load_items

    cfg = yaml.safe_load(CONFIG.read_text())
    seed = int(cfg["seed"])
    n_boot = int(cfg["analysis"]["n_boot"])
    coll = float(cfg["analysis"]["collinearity_gate"])
    sav = pathlib.Path(cfg["data"]["pew_india_sav"])
    for path in (sav, QUESTION_SET, CELLS, EXTENDED_CELLS, PUBLISHED, DEPENDENCE):
        if not path.exists():
            print(f"error: {path} not found.", file=sys.stderr)
            return 1

    # ---- the cell set and the published H it must reproduce ---------------
    cells = pd.read_csv(CELLS)
    cells = cells[~cells.item.isin(INSERT_DEFECT_ITEMS)].reset_index(drop=True)
    pub = json.loads(PUBLISHED.read_text())["leave3"]
    ident = cells.dropna(subset=["alpha", "beta"])
    h_point = float((ident.alpha + ident.beta).median())
    if abs(h_point - pub["median_budget"]["point"]) > 1e-9:
        print("error: the cells file no longer reproduces leave3/median_budget",
              file=sys.stderr)
        return 1
    if len(cells) != pub["n_cells"] or len(ident) != pub["n_identified"]:
        print("error: the leave-3-out cell set differs from leave3_claims.json",
              file=sys.stderr)
        return 1
    human = {"point": pub["median_budget"]["point"],
             "ci": pub["median_budget"]["ci"], "se": pub["median_budget"]["se"],
             "mde": pub["median_budget"]["mde"], "n_cells": pub["n_cells"],
             "n_identified": pub["n_identified"], "n_stems": pub["n_stems"],
             "source": f"{PUBLISHED}: leave3/median_budget"}

    # ---- the survey and the items ----------------------------------------
    df, meta = pyreadstat.read_sav(str(sav))
    dims = build_dimensions(df)
    question_set = json.loads(QUESTION_SET.read_text())
    items = {var: v for var, v in load_items(df, meta, question_set).items()
             if var in set(cells.item)}
    print(f"items {len(items)} (leave-3-out) | pair cells {len(cells):,} | "
          f"stems {cells.stem.nunique()} | n_boot {n_boot:,}\n")

    rng = {k: np.random.default_rng(seed + off) for k, off in SEED_OFFSETS.items()}
    fit_rows, kept_share = [], np.zeros(len(DIMENSIONS))
    kept_weight = 0.0
    clipped = {"additive": 0, "collapse": 0}
    n_joint, populations = [], {}
    for var, (_stem, index, n_opt) in items.items():
        P, W, n_eff, labels, level_index = joint_cells_for_item(
            df, dims, var, index, n_opt)
        n_joint.append(len(W))
        mu, effects, r2 = fit_additive_effects(P, W, labels)
        norms = {}
        for d, dim in enumerate(DIMENSIONS):
            ss = sum(W[labels[d] == code].sum() * float(effects[d][code] @ effects[d][code])
                     for code in level_index[d].values())
            norms[dim] = float(np.sqrt(ss / W.sum()))
        fit_rows.append({"item": var, "n_joint_cells": int(len(W)),
                         "fit_r2": r2, "effect_rms_norm": norms})
        p_add, c_add = additive_population(mu, effects, labels)
        p_col, c_col, kept = collapse_population(mu, effects, labels)
        clipped["additive"] += c_add
        clipped["collapse"] += c_col
        for d in range(len(DIMENSIONS)):
            kept_share[d] += float(W[kept == d].sum())
        kept_weight += float(W.sum())
        rows = cells.index[cells.item == var]
        specs = []
        for i in rows:
            (da, la), (db, lb) = parse_profile(cells.profile[i])
            specs.append(((DIMENSIONS.index(da), la), (DIMENSIONS.index(db), lb)))
        populations[var] = (p_add, p_col, W, n_eff, labels, level_index, rows, specs)

    def score_plants(rng_add, rng_col):
        """Draw both plants once per joint cell and score every pair cell."""
        out = {"additive": [None] * len(cells), "collapse": [None] * len(cells)}
        for p_add, p_col, W, n_eff, labels, level_index, rows, specs in populations.values():
            for name, pop_, r in (("additive", p_add, rng_add), ("collapse", p_col, rng_col)):
                scored = score_pair_cells(specs, draw_population(pop_, n_eff, r),
                                          W, labels, level_index, coll)
                for i, c in zip(rows, scored):
                    out[name][i] = c
        return out

    coefs = score_plants(rng["additive"], rng["collapse"])
    noise_free_coefs = score_plants(None, None)

    # ---- the budgets ------------------------------------------------------
    stems = cells.stem.to_numpy()
    b_add = budget_statistics(stems, coefs["additive"], rng["bootstrap"], n_boot)
    b_col = budget_statistics(stems, coefs["collapse"], rng["bootstrap"], n_boot)
    diff = paired_difference_bootstrap(stems, coefs["additive"], coefs["collapse"],
                                       rng["bootstrap"], n_boot)
    noise_free = {k: budget_statistics(stems, noise_free_coefs[k],
                                       np.random.default_rng(0), 50)
                  for k in ("additive", "collapse")}
    # What the stem bootstrap cannot see: the plants are ONE multinomial draw
    # per joint cell, and resampling stems never redraws them. Four further
    # seeds, points only, so the artefact says how far a redraw moves each plant
    # and whether the reading would have moved with it.
    sensitivity = []
    for k, off in enumerate(DRAW_SENSITIVITY_OFFSETS):
        c = score_plants(np.random.default_rng(seed + off),
                         np.random.default_rng(seed + off + 1))
        ba = budget_statistics(stems, c["additive"], np.random.default_rng(k), 200)
        bc = budget_statistics(stems, c["collapse"], np.random.default_rng(k), 200)
        sensitivity.append({"seed_offset": off, "additive": ba["point"],
                            "collapse": bc["point"],
                            "difference": ba["point"] - bc["point"],
                            "verdict": read_verdict(ba, bc, human)["verdict"]})
    reading = read_verdict(b_add, b_col, human)
    reading["separation"]["ci"] = diff["ci"]
    reading["separation"]["se"] = diff["se"]
    reading["separation"]["mde"] = MDE_MULTIPLIER * diff["se"]

    # ---- the fallback -----------------------------------------------------
    dependence = json.loads(DEPENDENCE.read_text())
    weakest = weakest_pairings(dependence)
    own = cells[cells.pairing.map(canon).isin(weakest)]
    own_coefs = [((a, b) if np.isfinite(a) and np.isfinite(b) else None)
                 for a, b in zip(own.alpha, own.beta)]
    fb_own = budget_statistics(own.stem.to_numpy(), own_coefs, rng["bootstrap"],
                               n_boot)
    fb_own["pairings_used"] = sorted(set(own.pairing.map(canon)))
    fb_own["basis"] = (f"{CELLS}: HumanBudgetAll's own leave-3-out cells, "
                       "pilot pairings in the weakest seven")
    ext = pd.read_csv(EXTENDED_CELLS)
    ext = ext[~ext.item.isin(INSERT_DEFECT_ITEMS)]
    ext = ext[ext.pairing.map(canon).isin(weakest)]
    ext_coefs = [((a, b) if np.isfinite(a) and np.isfinite(b) else None)
                 for a, b in zip(ext.alpha, ext.beta)]
    fb_ext = budget_statistics(ext.stem.to_numpy(), ext_coefs, rng["bootstrap"],
                               n_boot)
    fb_ext["pairings_used"] = sorted(set(ext.pairing.map(canon)))
    fb_ext["basis"] = (f"{EXTENDED_CELLS}: the fifteen-pairing extended cells, "
                       "leave-3-out, the weakest seven pairings")

    # ---- report -----------------------------------------------------------
    def fmt(b):
        return (f"{b['point']:.3f} [{b['ci'][0]:.3f}, {b['ci'][1]:.3f}]  "
                f"SE {b['se']:.3f}  MDE {b['mde']:.3f}  "
                f"identified {b['n_identified']}/{b['n_cells']}")

    print("=" * 92)
    print("THE DEPENDENCE BOUND ON THE HUMAN BUDGET")
    print("=" * 92)
    print(f"  joint cells per item: median {int(np.median(n_joint))}, "
          f"range {min(n_joint)}-{max(n_joint)}")
    print(f"  no-interaction fit R^2: median {np.median([r['fit_r2'] for r in fit_rows]):.3f}")
    print("  collapse plant keeps (weight share): " + ", ".join(
        f"{d} {kept_share[i]/kept_weight:.3f}" for i, d in enumerate(DIMENSIONS)))
    print(f"  clipped joint cells: additive {clipped['additive']}, "
          f"collapse {clipped['collapse']}")
    print()
    print(f"  B_add (additive-joint)  : {fmt(b_add)}")
    print(f"  B_col (collapse-joint)  : {fmt(b_col)}")
    print(f"    noise-free points     : additive {noise_free['additive']['point']:.3f}, "
          f"collapse {noise_free['collapse']['point']:.3f}")
    print("    redraw sensitivity    : " + "; ".join(
        f"add {r['additive']:.3f} col {r['collapse']:.3f} -> {r['verdict']}"
        for r in sensitivity))
    print(f"  H  (\\HumanBudgetAll)    : {human['point']:.3f} "
          f"[{human['ci'][0]:.3f}, {human['ci'][1]:.3f}]")
    print()
    s, a = reading["separation"], reading["attribution"]
    print(f"  separation: B_add - B_col = {s['difference']:+.3f} "
          f"[{s['ci'][0]:+.3f}, {s['ci'][1]:+.3f}]  gate {s['gate']}  "
          f"disjoint {s['intervals_disjoint']}  -> {'SEPARABLE' if s['met'] else 'NOT separable'}")
    print(f"  attribution: |H - B_add| = {a['distance_to_additive']:.3f}, "
          f"|H - B_col| = {a['distance_to_collapse']:.3f}, "
          f"half-width {a['H_half_width']:.3f}")
    print(f"  fallback, own cells ({', '.join(fb_own['pairings_used'])}): {fmt(fb_own)}")
    print(f"  fallback, extended ({len(fb_ext['pairings_used'])} pairings): {fmt(fb_ext)}")
    print()
    print("=" * 92)
    print(f"THE PRE-REGISTERED READING  ->  {reading['verdict']}")
    print("=" * 92)

    OUT.write_text(json.dumps({
        "_preregistered": PREREGISTERED,
        "_data_basis": {
            "survey": sav.name, "n_respondents": int(len(df)),
            "weights": "survey weight; Kish effective n per joint cell per item",
            "dimensions": DIMENSIONS, "missing_level": MISSING,
            "cells_source": str(CELLS), "cells_sha256": sha256(CELLS),
            "published_source": str(PUBLISHED), "published_sha256": sha256(PUBLISHED),
            "extended_cells_source": str(EXTENDED_CELLS),
            "extended_cells_sha256": sha256(EXTENDED_CELLS),
            "dependence_source": str(DEPENDENCE), "dependence_sha256": sha256(DEPENDENCE),
            "items_dropped": list(INSERT_DEFECT_ITEMS),
            "n_items": len(items), "n_pair_cells": int(len(cells)),
            "n_stems": int(cells.stem.nunique()),
            "gate_effective_n": float(cfg["data"]["min_cell_n"]),
            "collinearity_gate": coll, "seed": seed, "seed_offsets": SEED_OFFSETS,
            "n_boot": n_boot, "mde_multiplier": MDE_MULTIPLIER,
        },
        "_readings": ("SEPARATION iff B_add - B_col >= 0.10 and intervals disjoint; "
                      "ADDITIVE-CONSISTENT iff separable and |H - B_add| < |H - B_col| "
                      "and |H - B_add| < H's half-width; else NOT ATTRIBUTABLE; "
                      "NOT SEPARABLE when separation fails"),
        "effects": {
            "fit": fit_rows,
            "fit_r2_median": float(np.median([r["fit_r2"] for r in fit_rows])),
            "joint_cells_per_item": {"median": float(np.median(n_joint)),
                                     "min": int(min(n_joint)), "max": int(max(n_joint))},
            "collapse_kept_weight_share": {d: float(kept_share[i] / kept_weight)
                                           for i, d in enumerate(DIMENSIONS)},
            "clipped_joint_cells": clipped,
        },
        "plants": {"additive": b_add, "collapse": b_col,
                   "noise_free": {"additive": noise_free["additive"]["point"],
                                  "collapse": noise_free["collapse"]["point"]}},
        "_draw_sensitivity": {
            "_why": ("the plants are one multinomial draw per joint cell and the "
                     "stem bootstrap never redraws them; these are redraws under "
                     "other seeds, points only, with the verdict each would give"),
            "redraws": sensitivity,
            "verdict_stable": all(r["verdict"] == reading["verdict"] for r in sensitivity),
        },
        "human": human,
        "separation": reading["separation"],
        "attribution": reading["attribution"],
        "fallback": {"weakest_pairings": weakest, "own_cells": fb_own,
                     "extended_cells": fb_ext},
        "verdict": reading["verdict"],
    }, indent=1, default=float) + "\n")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
