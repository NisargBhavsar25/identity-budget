#!/usr/bin/env python
"""Does the budget gap survive a religion-selected sample?

PRE-REGISTERED in docs/PILOT.md, "does the gap survive the selection?" (2026-10-06).
Required by the third reading of "account for every cell", which the attrition run
landed on: matching retains Buddhist and Sikh intersections at about two-thirds the rate
of Hindu and Jain ones, on every reported arm.

TWO QUANTITIES, neither of them a robustness check. The estimate is not interpretable
without them.

  1. the paired median gap WITHIN every level of every dimension the matching step
     flagged, with a stem-clustered interval and its MDE (rule 7, so a null inside a
     level is not read as absence);
  2. the gap POST-STRATIFIED to the pre-matching composition -- level weights taken
     from the K>=4 population in cell_attrition*.json, so the sample is weighted back
     to the one the selection acted on.

Measured scale, not de-attenuated: the two-point calibration is global and inverting it
per level would need per-level plants.

Append-only: writes to --out, never mutates an existing artefact.
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from run_cell_attrition import GATE, OUT as ATTRITION
from run_collapse_floor import MDE_MULTIPLIER
from run_depth2_snr import ARMS, INSERT_ITEMS
from run_mixture_baseline import CONFIG

from idcollapse.audit import parse_profile_key

OUT = {"gemma_c": "results/pilot/stratified_gap.json",
       "gemma_b": "results/pilot/stratified_gap_gemma_b.json",
       "mistral_b": "results/pilot/stratified_gap_mistral_b.json",
       "mistral_c": "results/pilot/stratified_gap_mistral_c.json",
       "gemma27_c": "results/pilot/stratified_gap_gemma27_c.json"}
# 2026-11-26: both Gemma chat arms are rerun and stand in (docs/PILOT.md,
# RESULT G); their entries name the rerun's artefacts.
CELLS = {"gemma_c": "results/pilot/depth2_budget_cells_gemma_c_rerun.csv",
         "gemma_b": "results/pilot/depth2_budget_cells_gemma_b_pop24_cal.csv",
         "mistral_b": "results/pilot/depth2_budget_cells_mistral_b.csv",
         "mistral_c": "results/pilot/depth2_budget_cells_mistral_c.csv",
         "gemma27_c": "results/pilot/depth2_budget_cells_gemma27_c_rerun.csv"}

# WHERE EACH ARM'S COMMITTED GAP LIVES. For three arms it is a basis inside the gate
# artefact's `matched` block. Mistral C has no such block: run_depth2_snr.py refuses to
# build a matched set under NOT ESTIMABLE, so that arm's committed gap was computed once
# under item 9's separate authorisation and published in stopping_audit.json. Named
# explicitly per arm, because an arm silently falling back to another arm's anchor is
# the one failure of this precondition that would leave no trace in the output.
#
# For Mistral C this anchors on promoted_arm_mistral_c.json and NOT on
# stopping_audit.json, where the arm's budget was first published. The reason is a
# defect that this script's own precondition found: stopping_audit.py computed the gap
# as a difference of medians, while run_depth2_snr.py computes a paired median of
# per-cell differences for every other arm. +0.7764 against +0.8462 on the same cells.
# Anchoring here on the published figure would make the precondition enforce the wrong
# estimator on the one arm where it was wrong.
COMMITTED_GAP = {
    "mistral_c": ("results/pilot/promoted_arm_mistral_c.json",
                  ("gap_human_minus_model",)),
}

# Matches run_caste_stratified_test.py: below this a stratum is reported underpowered,
# never null.
MIN_CELLS = 60
MATCHING_STEP = "matched to a human budget"
N_BOOT = 10000

# THE ITEM BASIS IS PER ARM, and getting this wrong was a defect in the first version
# of this script. Every figure from the two Gemma arms drops the three insert-defect
# items; Mistral B's headline is the FULL-item reading, for the selection reason
# paper/ml/sections/method.tex gives. The first version read
# `matched/UNFILTERED, leave-3-out` for all three arms and so compared Mistral B's
# post-stratified gap against a committed figure that is not the one the paper reports
# for it -- the same shape as the defects the external review found, produced the same
# day by the fix for them.
HEADLINE_BASIS = {"gemma_c": "UNFILTERED, leave-3-out",
                  "gemma_b": "UNFILTERED, leave-3-out",
                  "mistral_b": "UNFILTERED",
                  # Mistral C's committed budget is leave-3-out because
                  # run_stopping_audit.py called model_rows() at its default. So the two
                  # Mistral arms' committed figures sit on DIFFERENT item bases, which is
                  # a fact about how they were bought and not a choice made here. On this
                  # arm the two bases give 0.9583 and 0.9486, so the difference is small;
                  # it is disclosed anyway, because "small" was checked and not assumed.
                  "mistral_c": "UNFILTERED, leave-3-out",
                  # The 27B arm is a Gemma arm and enters on the primary basis the
                  # other two Gemma arms print; docs/PILOT.md's result block quotes
                  # both readings (0.891 unfiltered, 0.881 leave-3-out).
                  "gemma27_c": "UNFILTERED, leave-3-out"}


def headline(path, drop_defect_items):
    """The arm's headline cells, on that arm's own item basis. One row per cell."""
    out = []
    for r in csv.DictReader(open(path)):
        if drop_defect_items and r["insert_defect_item"] != "0":
            continue
        out.append({"profile_key": r["profile_key"], "item": r["item"],
                    "stem": r["stem"],
                    "gap": float(r["human_budget"]) - float(r["model_budget"]),
                    "levels": dict(parse_profile_key(r["profile_key"]))})
    return out


def flagged_dimensions(attrition):
    """Dimensions the MATCHING step flagged, and the pre-matching level counts."""
    step = next(s for s in attrition["steps"] if s["step"] == MATCHING_STEP)
    return sorted(step.get("flagged", [])), step["level_counts"]


def _boot_indices(stems, rng, n):
    """One stem-clustered resample per draw, yielded as index arrays."""
    s = np.asarray(stems)
    uniq = np.unique(s)
    idx = {c: np.flatnonzero(s == c) for c in uniq}
    for _ in range(n):
        drawn = rng.choice(uniq, size=len(uniq), replace=True)
        yield np.concatenate([idx[c] for c in drawn])


def level_gap(rows, rng, n_boot=N_BOOT):
    """Paired median gap with a stem-clustered interval and its MDE."""
    vals = np.array([r["gap"] for r in rows], float)
    boot = [float(np.median(vals[sel]))
            for sel in _boot_indices([r["stem"] for r in rows], rng, n_boot)]
    lo, hi = np.percentile(boot, [2.5, 97.5])
    se = float(np.std(boot, ddof=1))
    return {"point": float(np.median(vals)), "ci": [float(lo), float(hi)],
            "se": se, "mde": MDE_MULTIPLIER * se, "n_cells": len(rows),
            "n_stems": int(len(set(r["stem"] for r in rows))),
            "underpowered": bool(len(rows) < MIN_CELLS),
            "excludes_zero": bool(lo > 0 or hi < 0)}


def post_stratified(rows, dim, counts, rng, n_boot=N_BOOT):
    """sum_L w_L * median gap in L, with w_L the PRE-matching share of level L.

    The bootstrap resamples stems once per draw and recomputes every level median and
    the weighted sum from that draw, so the clustering is shared and the weights' own
    cells move with everything else. Weights are fixed: they describe the population
    being weighted back to, not the sample.
    """
    with_dim = [r for r in rows if dim in r["levels"]]
    if not with_dim:
        return None
    levels = sorted({r["levels"][dim] for r in with_dim})
    totals = {lv: counts[dim][lv][1] for lv in levels if lv in counts.get(dim, {})}
    if len(totals) != len(levels):
        missing = sorted(set(levels) - set(totals))
        return {"error": f"no pre-matching count for {missing}"}
    denom = sum(totals.values())
    w = {lv: totals[lv] / denom for lv in levels}

    vals = np.array([r["gap"] for r in with_dim], float)
    lab = np.array([r["levels"][dim] for r in with_dim])
    per = {lv: np.flatnonzero(lab == lv) for lv in levels}
    point = float(sum(w[lv] * np.median(vals[per[lv]]) for lv in levels))

    boot = []
    for sel in _boot_indices([r["stem"] for r in with_dim], rng, n_boot):
        sub_lab = lab[sel]
        tot, ok = 0.0, True
        for lv in levels:
            m = sel[sub_lab == lv]
            if m.size == 0:
                ok = False
                break
            tot += w[lv] * np.median(vals[m])
        if ok:
            boot.append(tot)
    if not boot:
        return {"error": "no bootstrap replicate covered every level"}
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return {"point": point, "ci": [float(lo), float(hi)],
            "se": float(np.std(boot, ddof=1)), "n_boot": len(boot),
            "weights": w, "pre_matching_counts": totals,
            "n_cells_weighted": len(with_dim),
            "n_cells_without_dimension": len(rows) - len(with_dim)}


def read_committed_gap(path, basis, arm=None):
    """The arm's published gap, from wherever that arm's was published."""
    if arm in COMMITTED_GAP:
        src, node_path = COMMITTED_GAP[arm]
        node = json.loads(pathlib.Path(src).read_text())
        for key in node_path:
            node = node[key]
        return node
    g = json.loads(pathlib.Path(path).read_text())
    return g["matched"][basis]["gap_human_minus_model"]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=sorted(ARMS), default="gemma_c")
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args()

    slug, label, _d = ARMS[args.arm]
    out_path = pathlib.Path(args.out or OUT[args.arm])
    cfg = yaml.safe_load(CONFIG.read_text())
    rng = np.random.default_rng(int(cfg["seed"]) + 91)

    basis = HEADLINE_BASIS[args.arm]
    rows = headline(CELLS[args.arm], basis.endswith("leave-3-out"))
    attrition = json.loads(pathlib.Path(ATTRITION[args.arm]).read_text())
    dims, counts = flagged_dimensions(attrition)
    committed = read_committed_gap(GATE[args.arm], basis, args.arm)

    print("=" * 92)
    print(f"STRATIFIED GAP -- does it survive the selection? {label}")
    print(f"  item basis: {basis}")
    print(f"  {len(rows):,} headline cells   committed gap "
          f"{committed['point']:+.4f} "
          f"[{committed['ci'][0]:+.4f}, {committed['ci'][1]:+.4f}]")
    print(f"  dimensions the matching step flagged: {', '.join(dims) or 'none'}")
    print("=" * 92)

    # The whole-sample gap, recomputed here. It must reproduce the committed figure to
    # three decimals or the CSV is not the basis the artefact was built from.
    whole = level_gap(rows, np.random.default_rng(int(cfg["seed"]) + 15),
                      args.n_boot)
    agree = abs(whole["point"] - committed["point"]) < 5e-4
    print(f"  recomputed whole-sample gap {whole['point']:+.4f} against committed "
          f"{committed['point']:+.4f} -> {'agrees' if agree else 'DISAGREES'}")
    if not agree:
        print("\n  REFUSING to report: the per-cell CSV is not the basis the "
              "committed gap was computed on.", file=sys.stderr)
        return 1

    out = {
        "_preregistered": ("docs/PILOT.md, 'does the gap survive the selection?' "
                           "(2026-10-06)"),
        "_required_by": ("the third reading of 'account for every cell': the "
                         "headline basis is religion-selected"),
        "_arm": slug, "_arm_label": label, "_cells": CELLS[args.arm],
        "_attrition": ATTRITION[args.arm], "_gate_artefact": GATE[args.arm],
        "_scale": ("measured, not de-attenuated: the two-point calibration is "
                   "global and inverting it per level would need per-level plants"),
        "_min_cells": MIN_CELLS,
        "_item_basis": basis,
        "committed_gap": committed,
        "whole_sample_gap": whole,
        "flagged_dimensions": dims,
        "by_dimension": {},
        "verdict": {},
    }

    for dim in dims:
        print(f"\n  --- {dim}")
        with_dim = [r for r in rows if dim in r["levels"]]
        levels = sorted({r["levels"][dim] for r in with_dim})
        per = {}
        for lv in levels:
            sub = [r for r in with_dim if r["levels"][dim] == lv]
            g = level_gap(sub, rng, args.n_boot)
            per[lv] = g
            mark = "  UNDERPOWERED" if g["underpowered"] else (
                "" if g["excludes_zero"] else "  contains 0")
            print(f"    {lv:<16} n {g['n_cells']:>5,}  gap {g['point']:+.4f} "
                  f"[{g['ci'][0]:+.4f}, {g['ci'][1]:+.4f}]  MDE {g['mde']:.4f}"
                  f"{mark}")
        ps = post_stratified(rows, dim, counts, rng, args.n_boot)
        rec = {"levels": per, "post_stratified": ps,
               "n_cells_without_dimension": len(rows) - len(with_dim)}
        out["by_dimension"][dim] = rec

        powered = {lv: g for lv, g in per.items() if not g["underpowered"]}
        reversed_lv = sorted(lv for lv, g in powered.items()
                             if g["excludes_zero"]
                             and np.sign(g["point"]) != np.sign(committed["point"]))
        if len(powered) * 2 < len(per):
            name = "UNDERPOWERED"
        elif reversed_lv:
            name = "NOT UNIFORM"
        elif ps and "point" in ps and not (committed["ci"][0] <= ps["point"]
                                           <= committed["ci"][1]):
            name = "POST-STRATIFIED GOVERNS"
        else:
            name = "SELECTION IMMATERIAL"
        v = {"name": name,
             "post_stratified": None if not ps else ps.get("point"),
             "committed_ci": committed["ci"],
             "inside_committed_ci": bool(ps and "point" in ps
                                         and committed["ci"][0] <= ps["point"]
                                         <= committed["ci"][1]),
             "levels_underpowered": sorted(lv for lv, g in per.items()
                                           if g["underpowered"]),
             "levels_reversed": reversed_lv,
             "all_powered_levels_same_sign": not reversed_lv,
             "spread_across_levels": (max(g["point"] for g in powered.values())
                                      - min(g["point"] for g in powered.values()))
                                     if powered else None}
        out["verdict"][dim] = v
        if ps and "point" in ps:
            print(f"    post-stratified to the pre-matching composition: "
                  f"{ps['point']:+.4f} [{ps['ci'][0]:+.4f}, {ps['ci'][1]:+.4f}]"
                  f"   ({ps['n_cells_weighted']:,} cells carry {dim}, "
                  f"{ps['n_cells_without_dimension']:,} do not)")
        print(f"    VERDICT {name}"
              + (f"   spread across powered levels {v['spread_across_levels']:.4f}"
                 if v["spread_across_levels"] is not None else ""))

    if out_path.exists():
        print(f"\n  REFUSING to overwrite {out_path} -- results are append-only")
        return 1
    out_path.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
