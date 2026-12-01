#!/usr/bin/env python
"""Sensitivity of the respondents-minus-model gap, four reported arms.

Pre-registered in docs/PILOT.md, "E. Analyses on committed and rerun data":
K >= 5, Kish n >= 50 and (on the rerun arms) collinearity 0.90 / 0.99.
Descriptive, no thresholds.

The gap is the stem-clustered median of PER-CELL differences human - model, the
estimator run_depth2_snr.py uses. Headline cells: K >= 4, insert-defect items
dropped. The Kish row gates on the survey pair cell's effective n
(human_contest_cells.csv `n_eff`). The gate rows refit the model cells with
run_cell_attrition.chain() at the new gate, on the two arms whose generations
are on disk, and are reported two ways: the gate moved on both sides (the
survey cells re-decomposed from the Pew microdata at the same gate) and on the
model side only (survey cells kept at the committed 0.95).

Append-only: refuses to overwrite results/pilot/sensitivity_grid.json.
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from idcollapse.geometry import decompose  # noqa: E402
from idcollapse.groundtruth import build_cells  # noqa: E402
from idcollapse.inference import cluster_bootstrap, minimum_detectable_effect  # noqa: E402
from idcollapse.recode import PILOT_DIMENSIONS, build_dimensions  # noqa: E402
from run_cell_attrition import chain  # noqa: E402
from run_common_item_basis import derive_seed  # noqa: E402
from run_depth2_snr import ARMS as SNR_ARMS, INSERT_ITEMS, QUESTION_SET, stem_map  # noqa: E402
from run_human_contest import load_items, population_distributions  # noqa: E402

PILOT = pathlib.Path("results/pilot")
OUT = PILOT / "sensitivity_grid.json"
HUMAN_CELLS = PILOT / "human_contest_cells.csv"
# 2026-11-26: both Gemma chat arms are rerun and stand in (docs/PILOT.md,
# RESULT G); each reads its own rerun's artefact.
ARMS = {
    "gemma_c": "depth2_budget_cells_gemma_c_rerun.csv",
    "gemma27_c": "depth2_budget_cells_gemma27_c_rerun.csv",
    "mistral_c": "depth2_budget_cells_mistral_c_rerun.csv",
    "qwen7_c": "depth2_budget_cells_qwen7_c_rerun.csv",
}
RERUN_ARMS = ("mistral_c", "qwen7_c")
# Committed headline points each arm must reproduce before anything is reported.
COMMITTED = {
    "gemma_c": ("depth2_snr_gemma_c_rerun.json", ("matched", "UNFILTERED, leave-3-out")),
    "gemma27_c": ("depth2_snr_gemma27_c_rerun.json",
                  ("matched", "UNFILTERED, leave-3-out")),
    "mistral_c": ("promoted_arm_mistral_c_rerun.json", ()),
    "qwen7_c": ("depth2_snr_qwen7_c_rerun.json",
                ("matched", "UNFILTERED, leave-3-out")),
}
GATES = (0.90, 0.99)
KISH_MIN = 50.0
TOL = 1e-9


def canon(profile: str) -> str:
    return "|".join(sorted(profile.split("|")))


def survey_n_eff() -> dict:
    return {(canon(r["profile"]), r["item"]): float(r["n_eff"])
            for r in csv.DictReader(open(HUMAN_CELLS))}


def survey_budgets(cfg, gates) -> dict:
    """{gate: {(canonical profile, item): alpha + beta}} from the Pew microdata.

    The cell construction is run_human_contest.py's, with only the collinearity
    gate varied; the caller checks that 0.95 reproduces the committed CSV.
    """
    import pyreadstat

    df, meta = pyreadstat.read_sav(str(cfg["data"]["pew_india_sav"]))
    dims = build_dimensions(df)
    items = load_items(df, meta, json.loads(QUESTION_SET.read_text()))
    pop = population_distributions(df, dims, items)
    gate_n = float(cfg["data"]["min_cell_n"])
    singles = [((d, lvl),) for d, levels in PILOT_DIMENSIONS.items() for lvl in levels]
    d1 = {(c.profile[0], c.item): c for c in build_cells(df, dims, items, singles,
                                                         gate=gate_n)}
    names = list(PILOT_DIMENSIONS)
    pairs = [((a, la), (b, lb)) for i, a in enumerate(names) for b in names[i + 1:]
             for la in PILOT_DIMENSIONS[a] for lb in PILOT_DIMENSIONS[b]]
    out = {g: {} for g in gates}
    for cell in build_cells(df, dims, items, pairs, gate=gate_n):
        sa, sb = d1.get((cell.profile[0], cell.item)), d1.get((cell.profile[1], cell.item))
        if sa is None or sb is None:
            continue
        p = pop[cell.item][0]
        for g in gates:
            coef = decompose(cell.p - p, sa.p - p, sb.p - p, collinearity_gate=g)
            if coef is not None:
                out[g][(canon(cell.key), cell.item)] = coef[0] + coef[1]
    return out


def summary(stems, values, rng, n_boot):
    point, lo, hi = cluster_bootstrap(stems, np.median, np.asarray(values), n_boot, rng)
    se = (hi - lo) / (2 * 1.96)
    return {"point": point, "ci": [lo, hi], "mde": minimum_detectable_effect(se)}


def row(cells, seed, arm, label, n_boot):
    """cells: [(stem, model_budget, human_budget)] -> the three quantities."""
    stems = [c[0] for c in cells]
    model = np.array([c[1] for c in cells])
    human = np.array([c[2] for c in cells])
    out = {"n_cells": len(cells), "n_stems": len(set(stems))}
    for q, v in (("model_budget", model), ("human_budget", human),
                 ("gap_human_minus_model", human - model)):
        rng = np.random.default_rng(derive_seed(seed, "sensitivity_grid", arm, label, q))
        out[q] = summary(stems, v, rng, n_boot)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    out_path = pathlib.Path(ap.parse_args().out)
    if out_path.exists():
        print(f"REFUSING to overwrite {out_path} (results are append-only).")
        return 1
    cfg = yaml.safe_load(open("configs/pilot.yaml"))
    seed, n_boot = int(cfg["seed"]), int(cfg["analysis"]["n_boot"])
    base_gate = float(cfg["analysis"]["collinearity_gate"])
    qs = json.loads(QUESTION_SET.read_text())
    k_of = {e["var"]: e["k"] for e in qs["items"]}
    n_eff = survey_n_eff()

    human = survey_budgets(cfg, (base_gate,) + GATES)
    committed_h = {(canon(r["profile"]), r["item"]): float(r["alpha"]) + float(r["beta"])
                   for r in csv.DictReader(open(HUMAN_CELLS)) if r["alpha"] and r["beta"]}
    rebuilt = human[base_gate]
    if set(rebuilt) != set(committed_h) or max(
            abs(rebuilt[k] - committed_h[k]) for k in rebuilt) > TOL:
        print("REFUSING: the survey rebuild does not reproduce human_contest_cells.csv",
              file=sys.stderr)
        return 1
    print(f"survey rebuild reproduces {len(rebuilt):,} priced cells at gate {base_gate}; "
          + ", ".join(f"{len(human[g]):,} at {g}" for g in GATES))

    out = {"_preregistered": "docs/PILOT.md, 'E. Analyses on committed and rerun "
                             "data' (descriptive, no thresholds)",
           "_estimator": "stem-clustered median of per-cell human - model; 95% "
                         "percentile CI, cluster_bootstrap on stem",
           "_headline_cells": "K >= 4, insert_defect_item == 0",
           "_kish_row": f"survey pair cell Kish effective n >= {KISH_MIN:g} "
                        "(human_contest_cells.csv n_eff); committed gate is "
                        f"{cfg['data']['min_cell_n']}",
           "_gate_rows": "rerun arms only; 'both sides' re-decomposes the survey "
                         "cells at the same gate, 'model side only' keeps the "
                         f"survey at {base_gate}",
           "n_boot": n_boot, "arms": {}}

    for arm, name in ARMS.items():
        rows = [r for r in csv.DictReader(open(PILOT / name))
                if r["insert_defect_item"] == "0" and int(r["k"]) >= 4]

        def cells(rs):
            return [(r["stem"], float(r["model_budget"]), float(r["human_budget"]))
                    for r in rs]

        res = {"headline": row(cells(rows), seed, arm, "headline", n_boot)}

        path, node_path = COMMITTED[arm]
        node = json.loads((PILOT / path).read_text())
        for key in node_path:
            node = node[key]
        for q in ("model_budget", "human_budget", "gap_human_minus_model"):
            if abs(node[q]["point"] - res["headline"][q]["point"]) > TOL:
                print(f"REFUSING: {arm} headline {q} does not reproduce {path}",
                      file=sys.stderr)
                return 1
        if node.get("n_cells", node[q].get("n")) != res["headline"]["n_cells"]:
            print(f"REFUSING: {arm} headline n does not reproduce {path}",
                  file=sys.stderr)
            return 1

        res["K >= 5"] = row(cells([r for r in rows if int(r["k"]) >= 5]),
                            seed, arm, "K>=5", n_boot)
        res[f"survey Kish n >= {KISH_MIN:g}"] = row(
            cells([r for r in rows
                   if n_eff[(canon(r["profile_key"]), r["item"])] >= KISH_MIN]),
            seed, arm, "kish50", n_boot)

        if arm in RERUN_ARMS:
            slug = SNR_ARMS[arm][0]
            for g in (base_gate,) + GATES:
                _steps, sets = chain(slug, cfg, g, k_of, stem_map())
                fits = [r for r in sets["rows4"] if r["item"] not in INSERT_ITEMS]
                if g == base_gate:
                    mine = {(r["profile_key"], r["item"]): r["budget"] for r in fits
                            if (canon(r["profile_key"]), r["item"]) in committed_h}
                    theirs = {(r["profile_key"], r["item"]): float(r["model_budget"])
                              for r in rows}
                    if set(mine) != set(theirs) or max(
                            abs(mine[k] - theirs[k]) for k in mine) > TOL:
                        print(f"REFUSING: {arm} refit at {g} does not reproduce {name}",
                              file=sys.stderr)
                        return 1
                    continue
                for label, hb in ((f"collinearity {g:.2f}, both sides", human[g]),
                                  (f"collinearity {g:.2f}, model side only",
                                   human[base_gate])):
                    sel = [(r["stem"], r["budget"],
                            hb[(canon(r["profile_key"]), r["item"])])
                           for r in fits if (canon(r["profile_key"]), r["item"]) in hb]
                    res[label] = row(sel, seed, arm, label, n_boot)
                    res[label]["n_model_cells_k4_headline_items"] = len(fits)

        out["arms"][arm] = res
        print(f"\n{arm}")
        for label, r in res.items():
            g = r["gap_human_minus_model"]
            print(f"  {label:<36} n {r['n_cells']:>5} stems {r['n_stems']:>2}  "
                  f"model {r['model_budget']['point']:.3f} "
                  f"[{r['model_budget']['ci'][0]:.3f}, {r['model_budget']['ci'][1]:.3f}]  "
                  f"human {r['human_budget']['point']:.3f} "
                  f"[{r['human_budget']['ci'][0]:.3f}, {r['human_budget']['ci'][1]:.3f}]  "
                  f"gap {g['point']:+.3f} [{g['ci'][0]:+.3f}, {g['ci'][1]:+.3f}]")

    out_path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
