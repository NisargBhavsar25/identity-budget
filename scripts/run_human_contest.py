#!/usr/bin/env python
"""Week 2: the human additivity contest on Pew India. No model tokens.

Run:  python scripts/run_human_contest.py

This is the decision point for the whole project. It asks one question: when a
real Indian subgroup is defined by two identity features at once, is its
response distribution the ADDITIVE combination of what each feature does alone?

If yes, the benchmark exists and the model contest in Week 3 has something to be
measured against. If no, the framing changes: the contest would need rebuilding
around whatever composition rule actually holds, and that is a different and
probably more interesting paper.

WHAT IS REPORTED, AND WHY EACH NUMBER NEEDS ITS COMPANION

  median (alpha, beta)  perfect composition is (1, 1); pure collapse is (1, 0).
  identity budget       alpha + beta. The original's humans reach 1.83.
  additive win rate     share of pair cells where the additive predictor beats
                        the better single.
  attainable ceiling    the SAME statistic on cells where truth is additive BY
                        CONSTRUCTION, with multinomial noise at each cell's own
                        effective n. Never borrowed -- the original's 49.3% came
                        from their cell sizes, not ours.
  % of attainable       win rate / ceiling. This is the interpretable number.

A raw win rate means nothing on its own. Even a flawless additive composer
loses this contest about half the time, because the singles are estimated with
noise too, not just the pair.

Intervals cluster on question STEM (29 clusters), with a wild cluster bootstrap
and leave-one-stem-out alongside, because 29 clusters is not many.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from idcollapse.geometry import cosine, dominant_share
from idcollapse.groundtruth import (
    additive_ceiling,
    additive_ceiling_nested,
    additive_ceiling_pair_only,
    build_cells,
    option_codes,
    score_pair,
    weighted_distribution,
)
from idcollapse.inference import cluster_bootstrap, split_sample, wild_cluster_bootstrap
from idcollapse.recode import PILOT_DIMENSIONS, build_dimensions, kish_effective_n

CONFIG = pathlib.Path("configs/pilot.yaml")
QUESTION_SET = pathlib.Path("results/pilot/question_set.json")
OUT = pathlib.Path("results/pilot/human_contest.json")

N_SIM_CEILING = 200      # simulated additive-truth replicates per cell


def load_items(df, meta, question_set):
    """{var: (stem, code_to_index, n_options)} for the selected items."""
    items = {}
    for entry in question_set["items"]:
        var = entry["var"]
        labels = meta.value_labels.get(meta.variable_to_label.get(var, ""), {})
        observed = {c for c in labels if (df[var] == c).any()}
        substantive, index = option_codes(labels, observed)
        items[var] = (entry["stem"], index, len(substantive) + 1)
    return items


def population_distributions(df, dims, items):
    """p_pop and its effective n, per item, over everyone who answered it."""
    pop = {}
    for var, (_stem, index, n_opt) in items.items():
        answered = df[var].notna()
        w = dims.loc[answered, "weight"].to_numpy(dtype=float)
        idx = df.loc[answered, var].map(index).to_numpy(dtype=int)
        pop[var] = (weighted_distribution(idx, w, n_opt), kish_effective_n(w))
    return pop


def main() -> int:
    import pyreadstat

    cfg = yaml.safe_load(CONFIG.read_text())
    seed = cfg["seed"]
    gate = float(cfg["data"]["min_cell_n"])
    sav = pathlib.Path(cfg["data"]["pew_india_sav"])
    if not sav.exists():
        print(f"error: {sav} not found. See docs/DATA.md.", file=sys.stderr)
        return 1
    if not QUESTION_SET.exists():
        print("error: run scripts/build_item_inventory.py first.", file=sys.stderr)
        return 1

    rng = np.random.default_rng(seed)
    question_set = json.loads(QUESTION_SET.read_text())
    df, meta = pyreadstat.read_sav(str(sav))
    dims = build_dimensions(df)
    items = load_items(df, meta, question_set)
    pop = population_distributions(df, dims, items)

    print(f"items {len(items)} | clusters {question_set['n_stems']} "
          f"(canonical stems) | gate effective n >= {gate:g}\n")

    # ---- depth-1 cells, the singles the contest compares against ----------
    singles = [(d, lvl) for d, levels in PILOT_DIMENSIONS.items() for lvl in levels]
    d1 = build_cells(df, dims, items, [(s,) for s in singles], gate=gate)
    single_lookup = {(c.profile[0], c.item): c for c in d1}
    print(f"depth-1 cells: {len(d1)} "
          f"({len({c.profile for c in d1})} profiles x {len(items)} items)")

    # ---- depth-2 cells ---------------------------------------------------
    dim_names = list(PILOT_DIMENSIONS)
    pairs = []
    for i, a in enumerate(dim_names):
        for b in dim_names[i + 1:]:
            for la in PILOT_DIMENSIONS[a]:
                for lb in PILOT_DIMENSIONS[b]:
                    pairs.append(((a, la), (b, lb)))
    d2 = build_cells(df, dims, items, pairs, gate=gate)
    print(f"depth-2 cells: {len(d2)} "
          f"({len({c.profile for c in d2})} profiles clear the gate)\n")

    # ---- the contest -----------------------------------------------------
    rows = []
    off_simplex = 0
    for cell in d2:
        (dim_a, lvl_a), (dim_b, lvl_b) = cell.profile
        sa_cell = single_lookup.get(((dim_a, lvl_a), cell.item))
        sb_cell = single_lookup.get(((dim_b, lvl_b), cell.item))
        if sa_cell is None or sb_cell is None:
            continue
        p_pop, n_pop = pop[cell.item]
        s_pair = cell.p - p_pop
        s_a, s_b = sa_cell.p - p_pop, sb_cell.p - p_pop

        # Four disjoint regions among everyone who answered this item, so the
        # ceiling can reproduce the real nesting: the pair cell's respondents
        # ARE part of each single's sample.
        answered = df[cell.item].notna()
        in_a = answered & (dims[dim_a] == lvl_a)
        in_b = answered & (dims[dim_b] == lvl_b)
        masks = [in_a & in_b, in_a & ~in_b, in_b & ~in_a, answered & ~in_a & ~in_b]
        region_w = np.array([dims.loc[m, "weight"].sum() for m in masks])
        region_n = np.array([kish_effective_n(dims.loc[m, "weight"]) for m in masks])

        wins, c_add, c_best, coef = score_pair(
            s_pair, s_a, s_b, collinearity_gate=cfg["analysis"]["collinearity_gate"])
        # Angle between the two single-feature directions. When |cos| is near 1
        # the basis is near-collinear and (alpha, beta) are unidentifiable, so
        # this is the variable the exclusion is conditioned on.
        cos_basis = cosine(s_a, s_b)
        ceiling, off = additive_ceiling_nested(
            p_pop, sa_cell.p, sb_cell.p, region_w, region_n, rng,
            n_sim=N_SIM_CEILING,
            collinearity_gate=cfg["analysis"]["collinearity_gate"])
        ceiling_indep, _ = additive_ceiling(
            p_pop, sa_cell.p, sa_cell.n_eff, sb_cell.p, sb_cell.n_eff,
            cell.n_eff, n_pop, rng, n_sim=N_SIM_CEILING,
            collinearity_gate=cfg["analysis"]["collinearity_gate"])
        # The authors' own construction, both as they run it (raw n) and with
        # the weighting handled correctly (effective n).
        ceiling_theirs_rawn, _ = additive_ceiling_pair_only(
            p_pop, sa_cell.p, sb_cell.p, cell.n_raw, rng, n_sim=N_SIM_CEILING,
            collinearity_gate=cfg["analysis"]["collinearity_gate"])
        ceiling_theirs_effn, _ = additive_ceiling_pair_only(
            p_pop, sa_cell.p, sb_cell.p, cell.n_eff, rng, n_sim=N_SIM_CEILING,
            collinearity_gate=cfg["analysis"]["collinearity_gate"])
        off_simplex += off
        rows.append({
            "profile": cell.key, "item": cell.item, "stem": cell.stem,
            "wins": wins, "cos_additive": c_add, "cos_best_single": c_best,
            "alpha": coef[0] if coef else np.nan,
            "beta": coef[1] if coef else np.nan,
            "n_eff": cell.n_eff, "n_raw": cell.n_raw, "ceiling": ceiling,
            "cos_basis": cos_basis,
            "dominant_share": (dominant_share(*coef) if coef else np.nan),
            "ceiling_independent": ceiling_indep,
            "ceiling_pair_only_rawn": ceiling_theirs_rawn,
            "ceiling_pair_only_effn": ceiling_theirs_effn,
            "overlap_a": region_w[0] / (region_w[0] + region_w[1]),
            "overlap_b": region_w[0] / (region_w[0] + region_w[2]),
        })

    res = pd.DataFrame(rows)
    identified = res.dropna(subset=["alpha", "beta"])
    win_rate = float(res.wins.mean())
    ceiling = float(res.ceiling.mean())
    budget = (identified.alpha + identified.beta)

    # ---- inference -------------------------------------------------------
    stems = res.stem.to_numpy()
    _point, lo, hi = cluster_bootstrap(stems, lambda v: float(np.mean(v)),
                                      res.wins.to_numpy(dtype=float),
                                      n_boot=cfg["analysis"]["n_boot"],
                                      rng=np.random.default_rng(seed + 1))
    wlo, whi = wild_cluster_bootstrap(stems, res.wins.to_numpy(dtype=float),
                                      n_boot=cfg["analysis"]["n_boot"],
                                      rng=np.random.default_rng(seed + 2))
    loo = {s: float(res[res.stem != s].wins.mean()) for s in np.unique(stems)}
    half_a, half_b = split_sample(stems)

    def pct(x):
        return f"{100 * x:.1f}%"

    print("=" * 74)
    print("HUMAN ADDITIVITY CONTEST -- Pew India, depth 2")
    print("=" * 74)
    print(f"  pair cells scored            : {len(res):,}")
    print(f"  identifiable (alpha, beta)   : {len(identified):,} "
          f"({pct(len(identified)/len(res))}; rest near-collinear)")
    print(f"  additive construction off-simplex: {off_simplex} cells (clipped)")
    print()
    print(f"  median alpha                 : {identified.alpha.median():.3f}")
    print(f"  median beta                  : {identified.beta.median():.3f}")
    print(f"  median identity budget       : {budget.median():.3f}")
    print("    (original's humans: (0.95, 0.95), budget 1.83)")
    print()
    print(f"  additive win rate            : {pct(win_rate)}")
    print(f"  attainable ceiling (nested)  : {pct(ceiling)}")
    print(f"  ceiling, authors' rule (raw n): {pct(res.ceiling_pair_only_rawn.mean())} "
          f"-> {pct(win_rate / res.ceiling_pair_only_rawn.mean())} of attainable")
    print(f"  ceiling, authors' rule (eff n): {pct(res.ceiling_pair_only_effn.mean())} "
          f"-> {pct(win_rate / res.ceiling_pair_only_effn.mean())} of attainable")
    print(f"  ceiling, all-independent      : {pct(res.ceiling_independent.mean())} "
          f"<- our first attempt; injects single noise the real contest lacks")
    print(f"  % of attainable              : {pct(win_rate / ceiling)}")
    # The published 49.3/49.4 ATP ceiling is the Kish+nested construction
    # (Rennard, personal communication 2026-09-17), and on that construction
    # ATP attainment is 83% at n>=100, not 90.1%. Both are printed so the
    # superseded figure stays visible next to the one to cite.
    print("    (original, as published: 44.4% against a 49.3% ceiling = 90.1%)")
    print("    (original, Kish+nested per his reply: 44.4/53.6 = 82.8% -- CITE THIS)")
    print()
    print(f"  95% CI, stem-clustered       : [{pct(lo)}, {pct(hi)}]")
    print(f"  95% CI, wild cluster         : [{pct(wlo)}, {pct(whi)}]")
    print(f"  leave-one-stem-out range     : [{pct(min(loo.values()))}, "
          f"{pct(max(loo.values()))}]")
    print(f"  split-half A / B             : {pct(res.wins[half_a].mean())} / "
          f"{pct(res.wins[half_b].mean())}")
    print()
    print("  by depth-2 pairing:")
    res["pairing"] = res.profile.str.replace(r"=[^|]+", "", regex=True)
    for pairing, g in res.groupby("pairing"):
        print(f"    {pairing:<34} n={len(g):>5}  win={pct(g.wins.mean())}  "
              f"ceiling={pct(g.ceiling.mean())}  "
              f"overlap={g.overlap_a.mean():.2f}  "
              f"budget={(g.alpha + g.beta).median():.2f}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({
        "seed": seed, "gate_effective_n": gate,
        "n_pair_cells": len(res), "n_identified": len(identified),
        "n_clusters": int(res.stem.nunique()),
        "off_simplex_cells": int(off_simplex),
        "median_alpha": float(identified.alpha.median()),
        "median_beta": float(identified.beta.median()),
        "median_budget": float(budget.median()),
        "additive_win_rate": win_rate,
        "attainable_ceiling": ceiling,
        "attainable_ceiling_independent": float(res.ceiling_independent.mean()),
        "attainable_ceiling_authors_rule_rawn": float(res.ceiling_pair_only_rawn.mean()),
        "attainable_ceiling_authors_rule_effn": float(res.ceiling_pair_only_effn.mean()),
        "pct_of_attainable": win_rate / ceiling,
        "ci_cluster_bootstrap": [lo, hi],
        "ci_wild_cluster": [wlo, whi],
        "leave_one_stem_out": loo,
        "split_half": [float(res.wins[half_a].mean()), float(res.wins[half_b].mean())],
        "reference_original": {"alpha": 0.95, "beta": 0.95, "budget": 1.83,
                               "win_rate": 0.444, "ceiling": 0.493},
    }, indent=2) + "\n")
    cells_out = OUT.with_name("human_contest_cells.csv")
    res.to_csv(cells_out, index=False)
    print(f"\nwrote {OUT}")
    print(f"wrote {cells_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
