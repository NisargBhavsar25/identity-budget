#!/usr/bin/env python
"""Respondents' one-feature population, recomputed on the headline basis.

Pre-registered in docs/PILOT.md, "PRE-REGISTERED: work for the second review of
the rewrite (2026-11-26, night)", block F2, before this file existed.
Descriptive: no gate, no verdict.

Two populations on the survey's joint religion x caste x zone x gender cells,
built from run_dependence_bound's own fit, draw and scoring (imported, not
copied):

  collapse   `collapse_population`: each joint cell keeps, per item, the
             largest-norm of its four main effects (the committed plant).
  mixture    each joint cell is an equal mixture of its four one-feature
             distributions, Pi(mu + e_d) for d in the four dimensions (each
             person keeps one feature, drawn at random). The "(missing)" level
             of a dimension carries its own fitted effect, as in `collapse`.

THE BASIS. The literal reading of "the headline basis (the 22 headline stems,
K >= 4)": the committed plant's own cell set (human_contest_cells.csv, the
insert-defect items dropped) restricted to items with K >= 4. That is the
survey-side headline set every arm's matched cells are drawn from, and it is
arm-independent, so the Gemma reruns cannot move it. The 22 stems it leaves are
checked against the stems of the six reported arms' headline CSVs. The cells
the six arms' headline CSVs share are scored as a secondary basis on the same
draw, so the artefact shows whether the choice matters.

Streams: derive_seed(config_seed, "onefeature_population", variant), one per
variant, used first for the one multinomial draw per joint cell and then for
the bootstrap(s), primary basis first. The survey's own budget on each basis is
reported beside them on derive_seed(config_seed, "onefeature_population",
"human").

Append-only: refuses to overwrite --out.
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from idcollapse.groundtruth import _simplex_project  # noqa: E402
from idcollapse.recode import build_dimensions  # noqa: E402
from run_common_item_basis import derive_seed  # noqa: E402
from run_dependence_bound import (CELLS, CONFIG, DIMENSIONS, QUESTION_SET,  # noqa: E402
                                  budget_statistics, collapse_population,
                                  draw_population, fit_additive_effects,
                                  joint_cells_for_item, parse_profile,
                                  score_pair_cells, sha256)
from run_leave3_claims import INSERT_DEFECT_ITEMS  # noqa: E402

COMMITTED = pathlib.Path("results/pilot/dependence_bound.json")
OUT = pathlib.Path("results/pilot/onefeature_population.json")
SCOPE = "onefeature_population"
MIN_K = 4
VARIANTS = ("collapse", "mixture")
# The six reported arms (build_paper_tmlr.MODELS); their CSVs from planted_replay.ARMS.
REPORTED = ("gemma_c", "gemma27_c", "mistral_c", "mistral24_c", "qwen7_c", "qwen32_c")


def mixture_population(mu, effects, labels):
    """Equal mixture of the cell's one-feature distributions. Returns (P, n_clipped)."""
    n = len(labels[0])
    out, clipped = np.empty((n, len(mu))), 0
    for i in range(n):
        parts = []
        for d, lab in enumerate(labels):
            p, off = _simplex_project(mu + effects[d][lab[i]])
            parts.append(p)
            clipped += off
        out[i] = np.mean(parts, axis=0)
    return out, clipped


def canon(profile: str) -> str:
    return "|".join(sorted(profile.split("|")))


def arm_headline_keys(path) -> tuple[set, set]:
    """(canonical profile, item) keys and stems of an arm's headline cells."""
    keys, stems = set(), set()
    for r in csv.DictReader(open(path)):
        if r["insert_defect_item"] == "0" and int(r["k"]) >= MIN_K:
            keys.add((canon(r["profile_key"]), r["item"]))
            stems.add(r["stem"])
    return keys, stems


def main() -> int:
    import pyreadstat
    from planted_replay import ARMS
    from run_human_contest import load_items

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out_path = pathlib.Path(args.out)
    if out_path.exists():
        print(f"REFUSING to overwrite {out_path} (results are append-only).")
        return 1

    cfg = yaml.safe_load(CONFIG.read_text())
    seed = int(cfg["seed"])
    n_boot = int(cfg["analysis"]["n_boot"])
    coll = float(cfg["analysis"]["collinearity_gate"])
    sav = pathlib.Path(cfg["data"]["pew_india_sav"])
    if not sav.exists():
        print(f"error: {sav} not found.", file=sys.stderr)
        return 1
    qs = json.loads(QUESTION_SET.read_text())
    k_of = {e["var"]: e["k"] for e in qs["items"]}

    cells = pd.read_csv(CELLS)
    cells = cells[~cells.item.isin(INSERT_DEFECT_ITEMS)]
    cells = cells[cells.item.map(k_of) >= MIN_K].reset_index(drop=True)

    arm_keys, arm_stems = {}, set()
    for arm in REPORTED:
        arm_keys[arm], stems = arm_headline_keys(ARMS[arm][2])
        arm_stems |= stems
    if set(cells.stem) != arm_stems:
        print("REFUSING: the K >= 4 survey cells' stems are not the arms' headline "
              f"stems ({cells.stem.nunique()} vs {len(arm_stems)})", file=sys.stderr)
        return 1
    common = set.intersection(*arm_keys.values())
    cell_key = [(canon(p), i) for p, i in zip(cells.profile, cells.item)]
    in_common = np.array([k in common for k in cell_key])
    if in_common.sum() != len(common):
        print("REFUSING: a cell the six arms share is not in the survey cell set",
              file=sys.stderr)
        return 1

    df, meta = pyreadstat.read_sav(str(sav))
    dims = build_dimensions(df)
    items = {var: v for var, v in load_items(df, meta, qs).items()
             if var in set(cells.item)}
    print(f"items {len(items)} | cells {len(cells):,} | stems {cells.stem.nunique()} | "
          f"common to six arms {int(in_common.sum()):,} | n_boot {n_boot:,}")

    rng = {v: np.random.default_rng(derive_seed(seed, SCOPE, v)) for v in VARIANTS}
    coefs = {v: [None] * len(cells) for v in VARIANTS}
    noise_free = {v: [None] * len(cells) for v in VARIANTS}
    clipped = {v: 0 for v in VARIANTS}
    for var, (_stem, index, n_opt) in items.items():
        P, W, n_eff, labels, level_index = joint_cells_for_item(df, dims, var, index, n_opt)
        mu, effects, _r2 = fit_additive_effects(P, W, labels)
        p_col, c_col, _kept = collapse_population(mu, effects, labels)
        p_mix, c_mix = mixture_population(mu, effects, labels)
        pops = {"collapse": p_col, "mixture": p_mix}
        clipped["collapse"] += c_col
        clipped["mixture"] += c_mix
        rows = cells.index[cells.item == var]
        specs = []
        for i in rows:
            (da, la), (db, lb) = parse_profile(cells.profile[i])
            specs.append(((DIMENSIONS.index(da), la), (DIMENSIONS.index(db), lb)))
        for v in VARIANTS:
            drawn = score_pair_cells(specs, draw_population(pops[v], n_eff, rng[v]),
                                     W, labels, level_index, coll)
            exact = score_pair_cells(specs, draw_population(pops[v], n_eff, None),
                                     W, labels, level_index, coll)
            for i, c, e in zip(rows, drawn, exact):
                coefs[v][i] = c
                noise_free[v][i] = e

    stems = cells.stem.to_numpy()
    # Third-review block (docs/PILOT.md, 2026-11-27): the near-independent gender
    # pairings, scored after the first two bases so their draws are unchanged.
    gender_pairs = {("caste_category", "gender"), ("gender", "religion"),
                    ("gender", "zone")}
    on_gender = np.array([tuple(sorted(d for d, _ in parse_profile(p))) in gender_pairs
                          for p in cells.profile])
    bases = {"headline_survey_cells": np.ones(len(cells), bool),
             "common_to_six_arms": in_common,
             "gender_pairings": on_gender}
    real = [((a, b) if np.isfinite(a) and np.isfinite(b) else None)
            for a, b in zip(cells.alpha, cells.beta)]
    h_rng = np.random.default_rng(derive_seed(seed, SCOPE, "human"))
    results = {}
    for basis, mask in bases.items():
        sel = np.flatnonzero(mask)
        res = {"n_cells": int(mask.sum()), "n_stems": int(len(set(stems[sel])))}
        for v in VARIANTS:
            res[v] = budget_statistics(stems[sel], [coefs[v][i] for i in sel],
                                       rng[v], n_boot)
            res[v]["noise_free_point"] = float(np.median(
                [c[0] + c[1] for c in (noise_free[v][i] for i in sel) if c is not None]))
        res["survey_observed"] = budget_statistics(stems[sel], [real[i] for i in sel],
                                                   h_rng, n_boot)
        results[basis] = res

    committed = json.loads(COMMITTED.read_text())["plants"]
    for basis, res in results.items():
        print(f"\n{basis}: {res['n_cells']:,} cells, {res['n_stems']} stems")
        for v in (*VARIANTS, "survey_observed"):
            b = res[v]
            nf = f"  noise-free {b['noise_free_point']:.3f}" if v in VARIANTS else ""
            print(f"  {v:16s} {b['point']:.3f} [{b['ci'][0]:.3f}, {b['ci'][1]:.3f}]"
                  f"  SE {b['se']:.3f}  MDE {b['mde']:.3f}  identified "
                  f"{b['n_identified']}/{b['n_cells']}{nf}")
    print(f"\ncommitted collapse (27 stems): {committed['collapse']['point']:.3f} "
          f"[{committed['collapse']['ci'][0]:.3f}, {committed['collapse']['ci'][1]:.3f}]")

    out_path.write_text(json.dumps({
        "_preregistered": ("docs/PILOT.md, 'PRE-REGISTERED: work for the second review "
                           "of the rewrite (2026-11-26, night)', block F2"),
        "_basis": ("primary 'headline_survey_cells': human_contest_cells.csv, "
                   "insert-defect items dropped, K >= 4 (question_set.json k): the "
                   "committed plant's cell set restricted to the 22 headline stems, "
                   "arm-independent; secondary 'common_to_six_arms': the (profile, "
                   "item) cells every reported arm's headline CSV (planted_replay.ARMS) "
                   "contains. Cells are scored whether or not the real survey "
                   "identifies them, as in run_dependence_bound; the budget is the "
                   "median over cells the synthetic population identifies"),
        "_variants": {"collapse": "run_dependence_bound.collapse_population",
                      "mixture": ("equal mixture of the four one-feature "
                                  "distributions Pi(mu + e_d), the '(missing)' "
                                  "level's effect included as in collapse")},
        "_streams": (f"derive_seed({seed}, '{SCOPE}', variant): the draw, then the "
                     "primary-basis bootstrap, then the secondary; the survey's own "
                     f"budget on derive_seed({seed}, '{SCOPE}', 'human')"),
        "_data_basis": {"cells_source": str(CELLS), "cells_sha256": sha256(CELLS),
                        "arm_csvs": {a: ARMS[a][2] for a in REPORTED},
                        "items_dropped": list(INSERT_DEFECT_ITEMS), "min_k": MIN_K,
                        "n_items": len(items), "collinearity_gate": coll,
                        "n_boot": n_boot, "seed": seed},
        "clipped_component_distributions": clipped,
        "bases": results,
        "committed_27_stems": {"source": f"{COMMITTED}: plants/collapse",
                               "collapse": committed["collapse"],
                               "noise_free_collapse": committed["noise_free"]["collapse"]},
    }, indent=1, default=float) + "\n")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
