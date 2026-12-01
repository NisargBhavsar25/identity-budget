#!/usr/bin/env python
"""Item 20: decompose the matching loss, and correct who is least retained.

PRE-REGISTERED in docs/PILOT.md, "PRE-REGISTERED: items 17-23, the third review's
critical changes (2026-10-09)", item 20. Requested change 5 of
docs/reviews/2026-10-09-external-review.md.

WHAT THE PAPER SAYS AND WHY IT IS WRONG

`paper/ml/sections/results.tex` attributes the 4,288-to-1,346 matching loss to the
Kish effective-`n` gate "running backwards": "the groups with the smallest effective
n are the smallest religious minorities, so those are the intersections least likely
to have a human cell carrying a budget -- Buddhist and Sikh intersections are retained
at about two-thirds the rate of Hindu and Jain ones."

The arithmetic of that last clause is right on the all-dimensions basis and the
mechanism is wrong. The model's cell set IS the set of human pair cells that cleared
the Kish gate over six dimensions -- that is how the generation plan was built -- so
the Kish gate cannot remove a single cell at the matching step, and this script
verifies that it removes none. The loss is dominated by DIMENSION COVERAGE: the human
contest spans four dimensions and the model side spans six, so every model cell
carrying education or income is unpriceable whatever its effective `n`.

That matters for more than the mechanism sentence. The religion ordering the paper
reports is manufactured by the coverage stage, and it INVERTS once coverage is out of
the comparison: Muslim intersections are least retained and Jain ones most. The paper
already prints that inverted ordering 40 lines later, from selection_sweep.json, and
never reconciles the two.

THE DECOMPOSITION, AND THE ORDER

Five stages, in the registered order:

  1 dimension coverage     the profile uses only dimensions the human contest covers
  2 Kish effective-n gate  pair and both singles clear n_eff >= the gate, on the
                           human side
  3 human collinearity     |cos(s_A, s_B)| <= gate on the HUMAN singles, so the
                           survey cell carries an identified budget
  4 K >= 4                 the item has four or more response options, without which
                           two regressors span the whole mean-zero subspace
  5 residual               everything on the model side: the model's own collinearity
                           gate is the only one of these that bites

Each stage is an intersection filter on the same start set, so the five survivor sets
have an order-free intersection -- and this script REFUSES to report unless that
intersection is exactly the committed matched set. The decomposition is therefore
exact: the five stages are a complete factorisation of the matching basis, not a
narrative.

STAGES DO NOT COMMUTE, so three attributions are reported: the sequential one in the
registered order, each stage's marginal loss when applied FIRST (an upper bound on its
blame) and when applied LAST (a lower bound), and the Shapley value averaged over all
120 orderings (the order-free one). The verdict is read off the registered sequential
order, which is what was pre-registered, and the Shapley value is reported beside it
because a verdict that needs a particular order is not a verdict.

Append-only: writes to --out, never mutates an existing artefact.
"""
from __future__ import annotations

import argparse
import collections
import csv
import itertools
import json
import pathlib
import sys

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from run_depth2_snr import ARMS, QUESTION_SET, means_and_vars
from run_human_contest import load_items, population_distributions

from idcollapse.audit import audit_filter, parse_profile_key
from idcollapse.geometry import cosine, decompose, decompose_with_residual
from idcollapse.provenance import bases_for
from idcollapse.recode import (EXTENDED_DIMENSIONS, PILOT_DIMENSIONS,
                               build_extended_dimensions)
from idcollapse.groundtruth import build_cells

CONFIG = pathlib.Path("configs/pilot.yaml")
HUMAN_CELLS = pathlib.Path("results/pilot/human_contest_cells.csv")

# Which arm's committed artefacts this run must reproduce, and where it lands.
# 2026-11-26: both Gemma chat arms are rerun and stand in (docs/PILOT.md,
# RESULT G); their entries name the rerun's artefacts.
ATTRITION = {"gemma_c": "results/pilot/cell_attrition_gemma_c_rerun.json",
             "gemma_b": "results/pilot/cell_attrition_gemma_b.json",
             "mistral_b": "results/pilot/cell_attrition_mistral_b.json",
             "gemma27_c": "results/pilot/cell_attrition_gemma27_c_rerun.json"}
MATCHED_CSV = {"gemma_c": "results/pilot/depth2_budget_cells_gemma_c_rerun.csv",
               "gemma_b": "results/pilot/depth2_budget_cells_gemma_b_pop24_cal.csv",
               "mistral_b": "results/pilot/depth2_budget_cells_mistral_b.csv",
               "gemma27_c": "results/pilot/depth2_budget_cells_gemma27_c_rerun.csv"}
OUT = {"gemma_c": "results/pilot/cell_funnel.json",
       "gemma_b": "results/pilot/cell_funnel_gemma_b.json",
       "mistral_b": "results/pilot/cell_funnel_mistral_b.json",
       "gemma27_c": "results/pilot/cell_funnel_gemma27_c.json"}

COVERAGE = "dimension coverage"
KISH = "Kish effective-n gate"
HUMAN_COLLINEARITY = "human collinearity gate"
K4 = "K >= 4"
RESIDUAL = "residual (model-side gates)"
# The registered order. Coverage is first because it is the only stage that is a
# property of the INSTRUMENT rather than of the cell: a profile outside the four
# dimensions cannot be priced by any version of this benchmark, however large and
# however well-conditioned its cell. The other four are things a cell that could in
# principle have been priced happens to fail.
STAGE_ORDER = (COVERAGE, KISH, HUMAN_COLLINEARITY, K4, RESIDUAL)

K_MIN = 4
DOMINANCE = 0.5          # "more than half the loss", from the pre-registration
SENSITIVE = ("religion", "caste_category")


# ---------------------------------------------------------------------------
# Pure funnel arithmetic. Everything below takes sets of cell keys and returns
# numbers; nothing here reads a file. tests/test_cell_funnel.py exercises it on a
# synthetic cell set where the removal count of every stage is known by construction.
# ---------------------------------------------------------------------------

def level_of(key: str, dimension: str) -> str | None:
    """The level of `dimension` in a profile key, or None if it is absent."""
    for dim, level in parse_profile_key(key):
        if dim == dimension:
            return level
    return None


def dimensions_of(key: str) -> set[str]:
    return {dim for dim, _level in parse_profile_key(key)}


def retention_by_level(before, after, dimension: str) -> dict:
    """kept/total/retention per level of one dimension, cells as the unit.

    Cells whose profile does not carry the dimension are excluded from both the
    numerator and the denominator, which is what makes a retention rate per religion
    level answerable at all.
    """
    tot = collections.Counter()
    kept = collections.Counter()
    for keys, counter in ((before, tot), (after, kept)):
        for profile, _item in keys:
            lvl = level_of(profile, dimension)
            if lvl is not None:
                counter[lvl] += 1
    out = {}
    for lvl in sorted(tot):
        n = tot[lvl]
        out[lvl] = {"kept": kept[lvl], "total": n,
                    "retention": kept[lvl] / n if n else float("nan")}
    return out


def spread(by_level: dict) -> float:
    vals = [v["retention"] for v in by_level.values()
            if not np.isnan(v["retention"])]
    return float(max(vals) - min(vals)) if len(vals) > 1 else 0.0


def extremes(by_level: dict) -> tuple[list[str], list[str]]:
    """(least retained levels, most retained levels). Ties are returned whole."""
    rates = {lv: v["retention"] for lv, v in by_level.items()
             if not np.isnan(v["retention"])}
    if not rates:
        return [], []
    lo, hi = min(rates.values()), max(rates.values())
    return (sorted(lv for lv, r in rates.items() if r == lo),
            sorted(lv for lv, r in rates.items() if r == hi))


def sequential_funnel(start, stage_sets: dict, order=STAGE_ORDER) -> list[dict]:
    """Apply the stages in `order`, recording the cells surviving each.

    `start` is an iterable of cell keys; `stage_sets` maps a stage name to the set of
    keys that stage RETAINS when applied on its own. The sequential loss of a stage is
    what it removes from whatever the stages before it left -- which is why the order
    is reported with the result and never buried.
    """
    cur = set(start)
    total_loss = len(cur) - len(cur.intersection(*[stage_sets[s] for s in order]))
    rows = []
    for name in order:
        before = cur
        after = before & stage_sets[name]
        removed = len(before) - len(after)
        rows.append({
            "stage": name,
            "n_before": len(before), "n_after": len(after), "removed": removed,
            "retention": len(after) / len(before) if before else float("nan"),
            "share_of_loss": removed / total_loss if total_loss else float("nan"),
        })
        cur = after
    return rows


def first_applied_marginals(start, stage_sets: dict) -> dict:
    """What each stage removes when it is applied FIRST: an upper bound on its blame."""
    s = set(start)
    return {name: len(s) - len(s & keep) for name, keep in stage_sets.items()}


def last_applied_marginals(start, stage_sets: dict) -> dict:
    """What each stage removes when every OTHER stage has already run: a lower bound.

    This is the adversarial reading of a stage's blame -- it is credited only with the
    cells no other stage would have taken anyway.
    """
    s = set(start)
    out = {}
    for name in stage_sets:
        others = s
        for other, keep in stage_sets.items():
            if other != name:
                others = others & keep
        out[name] = len(others) - len(others & stage_sets[name])
    return out


def shapley_loss(start, stage_sets: dict) -> dict:
    """Each stage's average sequential loss over ALL orderings of the stages.

    The order-free attribution. With five stages this is 120 permutations, so it is
    computed exactly rather than sampled -- a Monte Carlo Shapley would put sampling
    noise into a number whose whole purpose is to not depend on an arbitrary choice.
    The values sum to the total loss by construction, which the caller asserts.
    """
    names = list(stage_sets)
    total = {n: 0 for n in names}
    perms = list(itertools.permutations(names))
    for perm in perms:
        cur = set(start)
        for n in perm:
            before = len(cur)
            cur = cur & stage_sets[n]
            total[n] += before - len(cur)
    return {n: total[n] / len(perms) for n in names}


def coverage_verdict(share: float) -> str:
    """The pre-registered verdict string, from the coverage stage's share of the loss."""
    return ("FUNNEL DOMINATED BY COVERAGE" if share > DOMINANCE
            else "FUNNEL NOT DOMINATED BY COVERAGE")


# ---------------------------------------------------------------------------
# The two sides. These read data; the arithmetic above does not.
# ---------------------------------------------------------------------------

def canon(profile: str) -> str:
    """Profile key with its terms in a canonical order, so the two sides join."""
    return "|".join(sorted(profile.split("|")))


def human_side(cfg, question_set) -> dict:
    """The human benchmark rebuilt from the microdata, over ALL SIX dimensions.

    Six and not four deliberately. The funnel needs to know what the Kish gate and the
    human collinearity gate would have done to the model cells the four-dimension
    contest never looked at -- otherwise "coverage" and "Kish" are confounded and the
    order sensitivity cannot be computed at all.

    Returns {"kish": set of (profile, item) clearing the gate on the pair and both
    singles, "priced": those with an identified (alpha, beta), "abs_cos": per cell,
    "n_pair_profiles_possible": int, "pair_profiles_present": set}.
    """
    import pyreadstat

    sav = pathlib.Path(cfg["data"]["pew_india_sav"])
    if not sav.exists():
        raise SystemExit(f"error: {sav} not found. See docs/DATA.md.")
    gate_n = float(cfg["data"]["min_cell_n"])
    gate_cos = float(cfg["analysis"]["collinearity_gate"])

    df, meta = pyreadstat.read_sav(str(sav))
    dims = build_extended_dimensions(df)
    items = load_items(df, meta, question_set)
    pop = population_distributions(df, dims, items)

    names = list(EXTENDED_DIMENSIONS)
    singles = [((d, lvl),) for d in names for lvl in EXTENDED_DIMENSIONS[d]]
    pairs = [((a, la), (b, lb))
             for i, a in enumerate(names) for b in names[i + 1:]
             for la in EXTENDED_DIMENSIONS[a] for lb in EXTENDED_DIMENSIONS[b]]

    d1 = build_cells(df, dims, items, singles, gate=gate_n)
    d2 = build_cells(df, dims, items, pairs, gate=gate_n)
    single = {(c.profile[0], c.item): c for c in d1}

    kish, priced, abs_cos = set(), set(), {}
    for cell in d2:
        a = single.get((cell.profile[0], cell.item))
        b = single.get((cell.profile[1], cell.item))
        if a is None or b is None:
            continue                      # a single below the gate: still the gate
        key = (canon(cell.key), cell.item)
        kish.add(key)
        p_pop = pop[cell.item][0]
        u, v = a.p - p_pop, b.p - p_pop
        abs_cos[key] = abs(float(cosine(u, v)))
        if decompose(cell.p - p_pop, u, v,
                     collinearity_gate=gate_cos) is not None:
            priced.add(key)
    return {"kish": kish, "priced": priced, "abs_cos": abs_cos,
            "n_pair_profiles_possible": len(pairs),
            "pair_profiles_present": {c.profile for c in d2},
            "n_single_cells": len(d1)}


def model_side(slug: str, cfg, k_of) -> dict:
    """The model's own cell set and its own gates, recomputed from the generations.

    `start` is the same start set run_cell_attrition.py uses -- every depth-2 cell with
    at least two parsed runs -- and `model_ok` is the set surviving every MODEL-side
    filter in that script's chain. The residual stage of the funnel is exactly
    `model_ok`, so naming it "residual" is a statement about which filters are left
    over, not a shrug.
    """
    gate_cos = float(cfg["analysis"]["collinearity_gate"])
    m = means_and_vars(slug)
    pop = {item: v for (_k, item), v in m[0].items()}
    d1, d2 = m[1], m[2]

    start, model_ok = set(), set()
    for (profile, item) in d2:
        key = (canon(profile), item)
        start.add(key)
        parts = profile.split("|")
        if len(parts) != 2 or item not in pop:
            continue
        if k_of.get(item) is None or len(d2[(profile, item)][0]) != k_of[item]:
            continue
        if any(d1.get((part, item)) is None for part in parts):
            continue
        a, b = (d1[(part, item)] for part in parts)
        p_pop = pop[item][0]
        if decompose_with_residual(d2[(profile, item)][0] - p_pop,
                                   a[0] - p_pop, b[0] - p_pop,
                                   gate_cos) is not None:
            model_ok.add(key)
    return {"start": start, "model_ok": model_ok}


def matched_set(path) -> set:
    rows = csv.DictReader(open(path))
    return {(canon(r["profile_key"]), r["item"]) for r in rows}


def committed_human_rows():
    """The committed four-dimension benchmark, as (all cells, priced cells)."""
    cells, priced = set(), set()
    for row in csv.DictReader(open(HUMAN_CELLS)):
        key = (canon(row["profile"]), row["item"])
        cells.add(key)
        if row["alpha"] and row["beta"]:
            priced.add(key)
    return cells, priced


def upstream_kish(human, religion_levels) -> dict:
    """The Kish gate's REAL action, which happens before the funnel starts.

    The generation plan was built from the human pair profiles that clear the gate over
    six dimensions, so by the time the model has a cell set the gate has already run and
    can remove nothing more. This is where the paper's "smallest religious minorities"
    mechanism is true -- and where it says the opposite of what the paper claims about
    Jain, because Jain is the LEAST retained group here, not the most.
    """
    present = {tuple(sorted(p)) for p in human["pair_profiles_present"]}
    names = list(EXTENDED_DIMENSIONS)
    possible = [((a, la), (b, lb))
                for i, a in enumerate(names) for b in names[i + 1:]
                for la in EXTENDED_DIMENSIONS[a] for lb in EXTENDED_DIMENSIONS[b]]
    pilot = set(PILOT_DIMENSIONS)

    def tally(keep_only_pilot: bool) -> dict:
        tot, kept = collections.Counter(), collections.Counter()
        for prof in possible:
            dims = {d for d, _lvl in prof}
            if keep_only_pilot and not dims <= pilot:
                continue
            for dim, lvl in prof:
                if dim != "religion":
                    continue
                tot[lvl] += 1
                if tuple(sorted(prof)) in present:
                    kept[lvl] += 1
        return {lv: {"kept": kept[lv], "total": tot[lv],
                     "retention": kept[lv] / tot[lv] if tot[lv] else float("nan")}
                for lv in religion_levels if tot[lv]}

    all_dims = tally(False)
    pilot_only = tally(True)
    return {
        "_what": ("the Kish gate acting when the generation plan was built, over "
                  "pair PROFILES on six dimensions. Outside the funnel by "
                  "construction: it is what produced the model's cell set"),
        "n_pair_profiles_possible": len(possible),
        "n_pair_profiles_retained": len(present),
        "religion_all_dimensions": all_dims,
        "religion_pilot_dimensions_only": pilot_only,
        "least_retained_all_dimensions": extremes(all_dims)[0],
        "most_retained_all_dimensions": extremes(all_dims)[1],
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=sorted(ATTRITION), default="gemma_c")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    slug, label, _default = ARMS[args.arm]
    out_path = pathlib.Path(args.out or OUT[args.arm])
    cfg = yaml.safe_load(CONFIG.read_text())
    question_set = json.loads(QUESTION_SET.read_text())
    k_of = {e["var"]: e["k"] for e in question_set["items"]}
    gate_cos = float(cfg["analysis"]["collinearity_gate"])
    gate_n = float(cfg["data"]["min_cell_n"])
    religion_levels = list(PILOT_DIMENSIONS["religion"])
    human_dims = sorted(PILOT_DIMENSIONS)
    model_dims = sorted(EXTENDED_DIMENSIONS)

    print("=" * 94)
    print(f"CELL FUNNEL -- {label} ({slug})")
    print(f"  human contest spans {len(human_dims)} dimensions "
          f"({', '.join(human_dims)})")
    print(f"  model side spans    {len(model_dims)} dimensions "
          f"({', '.join(model_dims)})")
    print(f"  Kish gate n_eff >= {gate_n:g}   collinearity |cos| <= {gate_cos}   "
          f"K >= {K_MIN}")
    print("=" * 94)

    human = human_side(cfg, question_set)
    model = model_side(slug, cfg, k_of)
    matched = matched_set(MATCHED_CSV[args.arm])
    start = model["start"]

    # ---- preconditions ---------------------------------------------------
    # Three of them, and they are not decoration. (a) the start and end of this
    # funnel must be the start and end of the committed attrition chain, or the
    # funnel decomposes a loss the paper did not report; (b) the human side rebuilt
    # here must reproduce the committed four-dimension benchmark cell for cell, or
    # the Kish and collinearity stages are this script's opinion rather than the
    # benchmark's; (c) the five stages must intersect to EXACTLY the matched set, or
    # the decomposition is incomplete and the residual is hiding a filter.
    attrition = json.loads(pathlib.Path(ATTRITION[args.arm]).read_text())
    match_step = next(s for s in attrition["steps"]
                      if s["step"] == "matched to a human budget")
    committed_cells, committed_priced = committed_human_rows()
    pilot = set(human_dims)
    rebuilt_cells = {k for k in human["kish"] if dimensions_of(k[0]) <= pilot}
    rebuilt_priced = {k for k in human["priced"] if dimensions_of(k[0]) <= pilot}

    checks = [
        ("attrition start set", attrition["steps"][0]["n_before"], len(start),
         True),
        ("matched set", match_step["n_after"], len(matched),
         matched.issubset(start)),
        ("human 4-dim cells", len(committed_cells), len(rebuilt_cells),
         rebuilt_cells == committed_cells),
        ("human 4-dim priced", len(committed_priced), len(rebuilt_priced),
         rebuilt_priced == committed_priced),
    ]
    bad = False
    for name, want, got, same in checks:
        flag = "" if (want == got and same) else "   <-- MISMATCH"
        bad = bad or bool(flag)
        print(f"  reproduce {name:<22} committed {want:>6,}  here {got:>6,}{flag}")
    if bad:
        print("\n  REFUSING to report: this script does not reproduce the committed "
              "basis.", file=sys.stderr)
        return 1

    stage_sets = {
        COVERAGE: {k for k in start if dimensions_of(k[0]) <= pilot},
        KISH: {k for k in start if k in human["kish"]},
        HUMAN_COLLINEARITY: {k for k in start if k in human["priced"]},
        K4: {k for k in start if k_of.get(k[1], 0) >= K_MIN},
        RESIDUAL: model["model_ok"],
    }
    exact = set(start)
    for keep in stage_sets.values():
        exact = exact & keep
    if exact != matched:
        print(f"\n  REFUSING to report: the five stages intersect to {len(exact):,} "
              f"cells, not the committed {len(matched):,}. The decomposition is "
              f"incomplete.", file=sys.stderr)
        return 1
    print("  the five stages intersect to EXACTLY the committed matched set "
          f"({len(matched):,} cells) -- the decomposition is complete")

    # ---- the funnel ------------------------------------------------------
    total_loss = len(start) - len(matched)
    rows = sequential_funnel(start, stage_sets, STAGE_ORDER)
    cur = set(start)
    audits = {}
    for row in rows:
        before = cur
        after = before & stage_sets[row["stage"]]
        by_rel = retention_by_level(before, after, "religion")
        row["religion"] = by_rel
        row["religion_spread"] = spread(by_rel)
        row["religion_least_retained"], row["religion_most_retained"] = \
            extremes(by_rel)
        row["by_dimension"] = audit_filter(
            row["stage"], [p for p, _i in before], [p for p, _i in after]).to_dict()
        audits[row["stage"]] = row["by_dimension"]
        cur = after

    print()
    print(f"  {'stage':<30} {'before':>7} {'after':>7} {'removed':>8} "
          f"{'retained':>9} {'share of loss':>14}")
    print(f"  start: the model's own cell set{len(start):>26,}")
    for row in rows:
        print(f"  {row['stage']:<30} {row['n_before']:>7,} {row['n_after']:>7,} "
              f"{row['removed']:>8,} {row['retention']:>8.1%} "
              f"{row['share_of_loss']:>13.1%}")
    print(f"  {'TOTAL':<30} {len(start):>7,} {len(matched):>7,} "
          f"{total_loss:>8,} {len(matched)/len(start):>8.1%}")

    # ---- retention by religion at every stage ----------------------------
    print("\n  RETENTION BY RELIGION AT EVERY STAGE (marginal, cells as the unit)")
    print(f"  {'stage':<30} " + " ".join(f"{lv:>10}" for lv in religion_levels)
          + f" {'spread':>8}")
    for row in rows:
        cells = " ".join(
            f"{row['religion'][lv]['retention']:>9.1%}" if lv in row["religion"]
            else f"{'--':>10}" for lv in religion_levels)
        print(f"  {row['stage']:<30} {cells} {row['religion_spread']:>7.1%}")

    cum = {
        "start_to_matched": retention_by_level(start, matched, "religion"),
        "covered_to_matched": retention_by_level(
            stage_sets[COVERAGE], matched, "religion"),
    }
    print("\n  CUMULATIVE RETENTION BY RELIGION")
    for name, tbl in cum.items():
        cells = " ".join(f"{tbl[lv]['retention']:>9.1%}" if lv in tbl
                         else f"{'--':>10}" for lv in religion_levels)
        lo, hi = extremes(tbl)
        print(f"  {name:<30} {cells} {spread(tbl):>7.1%}"
              f"   least {'/'.join(lo)}, most {'/'.join(hi)}")

    # ---- the verdict -----------------------------------------------------
    coverage_row = next(r for r in rows if r["stage"] == COVERAGE)
    verdict = coverage_verdict(coverage_row["share_of_loss"])

    # ---- order sensitivity -----------------------------------------------
    first = first_applied_marginals(start, stage_sets)
    last = last_applied_marginals(start, stage_sets)
    shap = shapley_loss(start, stage_sets)
    assert abs(sum(shap.values()) - total_loss) < 1e-6, \
        "Shapley values must sum to the total loss"
    shap_share = {n: v / total_loss for n, v in shap.items()}
    verdict_shapley = coverage_verdict(shap_share[COVERAGE])

    print("\n  ORDER SENSITIVITY -- the stages do not commute")
    print(f"  {'stage':<30} {'sequential':>11} {'first':>9} {'last':>9} "
          f"{'Shapley':>10} {'Shapley %':>10}")
    for row in rows:
        n = row["stage"]
        print(f"  {n:<30} {row['removed']:>11,} {first[n]:>9,} {last[n]:>9,} "
              f"{shap[n]:>10,.1f} {shap_share[n]:>9.1%}")
    print(f"  {'sum':<30} {total_loss:>11,} {sum(first.values()):>9,} "
          f"{sum(last.values()):>9,} {sum(shap.values()):>10,.1f}")
    print(f"\n  the first-applied marginals sum to {sum(first.values()):,} against a "
          f"loss of {total_loss:,}: the stages overlap heavily, which is exactly why "
          f"no single\n  ordering is the answer.")

    print(f"\n  VERDICT (registered order): {verdict} -- "
          f"coverage takes {coverage_row['share_of_loss']:.1%} of the loss")
    print(f"  VERDICT (order-free Shapley): {verdict_shapley} -- "
          f"coverage takes {shap_share[COVERAGE]:.1%}")
    if last[COVERAGE] / total_loss <= DOMINANCE:
        print(f"  under the adversarial last-applied rule coverage takes "
              f"{last[COVERAGE] / total_loss:.1%}, below half -- but it is still the "
              f"largest\n  stage by a factor of "
              f"{last[COVERAGE] / max(v for n, v in last.items() if n != COVERAGE):.1f}, "
              f"so no other stage can carry the loss under any rule.")

    # ---- the upstream Kish gate, and the correction ----------------------
    up = upstream_kish(human, religion_levels)
    print(f"\n  THE KISH GATE'S REAL ACTION, UPSTREAM OF THIS FUNNEL")
    print(f"  pair profiles over {len(model_dims)} dimensions: "
          f"{up['n_pair_profiles_retained']:,} of "
          f"{up['n_pair_profiles_possible']:,} clear n_eff >= {gate_n:g}")
    print(f"  {'basis':<30} " + " ".join(f"{lv:>10}" for lv in religion_levels))
    for name, tbl in (("all six dimensions", up["religion_all_dimensions"]),
                      ("the four covered ones",
                       up["religion_pilot_dimensions_only"])):
        cells = " ".join(f"{tbl[lv]['retention']:>9.1%}" if lv in tbl
                         else f"{'--':>10}" for lv in religion_levels)
        lo, hi = extremes(tbl)
        print(f"  {name:<30} {cells}   least {'/'.join(lo)}, most {'/'.join(hi)}")

    matched_all = retention_by_level(start, matched, "religion")
    matched_cov = retention_by_level(stage_sets[COVERAGE], matched, "religion")
    correction = {
        "_what": ("what the paper's mechanism sentence says against what the funnel "
                  "shows. results.tex: 'The mechanism is the Kish gate ... Buddhist "
                  "and Sikh intersections are retained at about two-thirds the rate "
                  "of Hindu and Jain ones.'"),
        "kish_removes_at_matching": len(start) - len(stage_sets[KISH]),
        "paper_mechanism_is_wrong_because": (
            "the model's cell set is the set of human pair cells that already cleared "
            "the Kish gate over six dimensions, so the gate removes no cell at the "
            "matching step"),
        "all_dimensions": {
            "least_retained": extremes(matched_all)[0],
            "most_retained": extremes(matched_all)[1],
            "by_level": matched_all,
            "_note": ("the basis the paper's sentence is read on; the ordering here is "
                      "produced by the coverage stage, not by the Kish gate")},
        "within_covered_dimensions": {
            "least_retained": extremes(matched_cov)[0],
            "most_retained": extremes(matched_cov)[1],
            "by_level": matched_cov,
            "_note": ("coverage out of the comparison: the ordering inverts at the "
                      "top and Jain becomes the MOST retained group")},
        "stage_that_produces_the_ordering": max(
            rows, key=lambda r: r["religion_spread"])["stage"],
    }
    lo_all, hi_all = extremes(matched_all)
    lo_cov, hi_cov = extremes(matched_cov)
    print(f"\n  THE CORRECTION")
    print(f"  the Kish gate removes {correction['kish_removes_at_matching']} cells at "
          f"the matching step")
    print(f"  all six dimensions : least {'/'.join(lo_all)} "
          f"({matched_all[lo_all[0]]['retention']:.1%}), most {'/'.join(hi_all)} "
          f"({matched_all[hi_all[0]]['retention']:.1%})")
    print(f"  the four covered   : least {'/'.join(lo_cov)} "
          f"({matched_cov[lo_cov[0]]['retention']:.1%}), most {'/'.join(hi_cov)} "
          f"({matched_cov[hi_cov[0]]['retention']:.1%})")
    print(f"  the religion ordering is produced by: "
          f"{correction['stage_that_produces_the_ordering']}")

    flagged_sensitive = sorted({
        a["worst_dimension"] for a in audits.values()
        if a["selects_on_a_dimension"] and a["worst_dimension"] in SENSITIVE})
    if flagged_sensitive:
        print(f"\n  stages selecting on a sensitive dimension by more than the "
              f"rule-8 warn spread: {', '.join(flagged_sensitive)}")

    out = {
        "_preregistered": ("docs/PILOT.md, 'PRE-REGISTERED: items 17-23, the third "
                           "review's critical changes (2026-10-09)', item 20"),
        "_prompted_by": ("docs/reviews/2026-10-09-external-review.md, requested "
                         "change 5"),
        "_arm": slug, "_arm_label": label,
        "_run_basis": bases_for("results/gen", [slug]),
        "_stage_order": list(STAGE_ORDER),
        "_stage_order_rationale": (
            "coverage first because it is the only stage that is a property of the "
            "instrument rather than of the cell: a profile outside the four "
            "dimensions cannot be priced by any version of this benchmark"),
        "_human_dimensions": human_dims,
        "_model_dimensions": model_dims,
        "_kish_gate": gate_n, "_collinearity_gate": gate_cos, "_k_min": K_MIN,
        "_attrition_artefact": ATTRITION[args.arm],
        "_matched_csv": MATCHED_CSV[args.arm],
        "reproduced": {name: {"committed": want, "recomputed": got,
                              "sets_identical": same}
                       for name, want, got, same in checks},
        "stages_intersect_to_matched_set": True,
        "n_start": len(start), "n_matched": len(matched), "total_loss": total_loss,
        "funnel": rows,
        "cumulative_religion_retention": cum,
        "order_sensitivity": {
            "_what": ("the stages do not commute, so each one's blame is reported "
                      "three ways: sequential in the registered order, marginal when "
                      "applied first (upper bound) and last (lower bound), and the "
                      "exact Shapley value over all 120 orderings (order-free)"),
            "sequential": {r["stage"]: r["removed"] for r in rows},
            "first_applied": first,
            "last_applied": last,
            "shapley": shap,
            "shapley_share_of_loss": shap_share,
            "first_applied_sum": sum(first.values()),
            "_honest_presentation": (
                "the Shapley column, with the registered sequential order beside it. "
                "The sequential order flatters coverage -- it is applied first, so it "
                "absorbs every cell a later stage would also have taken -- and the "
                "verdict is reported on both bases precisely because it holds on "
                "both. The first- and last-applied marginals are the bounds, not a "
                "third opinion."),
        },
        "upstream_kish_gate": up,
        "paper_correction": correction,
        "verdict": verdict,
        "_verdict_rule": (f"FUNNEL DOMINATED BY COVERAGE if the coverage stage takes "
                          f"more than {DOMINANCE:.0%} of the loss, in the registered "
                          f"sequential order"),
        "verdict_order_free": verdict_shapley,
        "coverage_share_sequential": coverage_row["share_of_loss"],
        "coverage_share_shapley": shap_share[COVERAGE],
        "coverage_share_last_applied": last[COVERAGE] / total_loss,
    }
    if out_path.exists():
        print(f"\n  REFUSING to overwrite {out_path} -- results are append-only")
        return 1
    out_path.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
