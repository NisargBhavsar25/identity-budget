#!/usr/bin/env python
"""Cell flow for the four reported arms, survey side included.

Pre-registered in docs/PILOT.md, "E. Analyses on committed and rerun data"
(descriptive, no thresholds).

From the 7,020 planned pair cells, through each model-side filter and each
survey-side filter, to the matched set and the headline set. The old table's
single "matched to a human cell carrying a budget" step is split, applied after
the model-side gates, into: survey dimension coverage, the survey Kish gate,
and the survey collinearity gate. Per-religion survival is reported on three
denominators (all possible intersections, planned cells, covered cells).

Gemma C and Gemma 27B read committed artefacts only (their generations are
lost): cell_attrition*.json for the model side, cell_funnel*.json for the
split of the matching step, human_contest_cells.csv for the survey side, and
the committed cell CSV for the matched set. The two rerun arms are recomputed
from results/gen with run_cell_attrition.chain() and run_cell_funnel.human_side().

Append-only: refuses to overwrite results/pilot/cell_flow_reported.json.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import pathlib
import sys

import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from idcollapse.recode import EXTENDED_DIMENSIONS, PILOT_DIMENSIONS  # noqa: E402
from run_cell_attrition import chain  # noqa: E402
from run_cell_funnel import canon, dimensions_of, human_side, level_of  # noqa: E402
from run_depth2_snr import ARMS as SNR_ARMS, QUESTION_SET, stem_map  # noqa: E402

PILOT = pathlib.Path("results/pilot")
OUT = PILOT / "cell_flow_reported.json"
HUMAN_CELLS = PILOT / "human_contest_cells.csv"
# 2026-11-26: both Gemma chat arms are rerun and stand in (docs/PILOT.md,
# RESULT G), so they read their rerun's CSV and are recomputed from results/gen
# like the other two; COMMITTED is left empty.
CSV = {"gemma_c": "depth2_budget_cells_gemma_c_rerun.csv",
       "gemma27_c": "depth2_budget_cells_gemma27_c_rerun.csv",
       "mistral_c": "depth2_budget_cells_mistral_c_rerun.csv",
       "qwen7_c": "depth2_budget_cells_qwen7_c_rerun.csv"}
# The two larger checkpoints (block C of the first-review work), recomputed from
# results/gen like the reruns; they go to their own file with --arms/--out
# (docs/PILOT.md, second-review block F6).
LARGER = {"qwen32_c": "depth2_budget_cells_qwen32_c.csv",
          "mistral24_c": "depth2_budget_cells_mistral24_c.csv"}
COMMITTED = {}
MODEL_STEPS = ("two features and a baseline", "option count matches K",
               "both singles measured", "collinearity gate", "K >= 4")
K_MIN = 4
PILOT_DIMS = set(PILOT_DIMENSIONS)
RELIGIONS = list(PILOT_DIMENSIONS["religion"])


def religion_counts(keys) -> dict:
    c = collections.Counter(level_of(p, "religion") for p, _i in keys)
    return {lv: c[lv] for lv in RELIGIONS}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=list(CSV), choices=[*CSV, *LARGER])
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out_path = pathlib.Path(args.out)
    if out_path.exists():
        print(f"REFUSING to overwrite {out_path} (results are append-only).")
        return 1
    cfg = yaml.safe_load(open("configs/pilot.yaml"))
    gate = float(cfg["analysis"]["collinearity_gate"])
    qs = json.loads(QUESTION_SET.read_text())
    k_of = {e["var"]: e["k"] for e in qs["items"]}
    n_items = len(k_of)

    # ---- survey side, arm-independent ---------------------------------------
    hum = human_side(cfg, qs)                       # six dimensions, from the .sav
    committed_cells, committed_priced = set(), set()
    for r in csv.DictReader(open(HUMAN_CELLS)):
        key = (canon(r["profile"]), r["item"])
        committed_cells.add(key)
        if r["alpha"] and r["beta"]:
            committed_priced.add(key)
    rebuilt_cells = {k for k in hum["kish"] if dimensions_of(k[0]) <= PILOT_DIMS}
    rebuilt_priced = {k for k in hum["priced"] if dimensions_of(k[0]) <= PILOT_DIMS}
    if rebuilt_cells != committed_cells or rebuilt_priced != committed_priced:
        print("REFUSING: the survey rebuild does not reproduce human_contest_cells.csv",
              file=sys.stderr)
        return 1
    planned = hum["kish"]                           # Kish gate over six dimensions
    covered = {k for k in planned if dimensions_of(k[0]) <= PILOT_DIMS}
    priced = {k for k in covered if k in hum["priced"]}
    priced_k4 = {k for k in priced if k_of[k[1]] >= K_MIN}
    names = list(EXTENDED_DIMENSIONS)
    n_profiles_possible = sum(len(EXTENDED_DIMENSIONS[a]) * len(EXTENDED_DIMENSIONS[b])
                              for i, a in enumerate(names) for b in names[i + 1:])
    survey = {
        "pair profiles possible over six dimensions": n_profiles_possible,
        "pair profiles clearing Kish n_eff >= 20 (pair and both singles)":
            len(hum["pair_profiles_present"]),
        "cells possible (profiles x items)": n_profiles_possible * n_items,
        "cells clearing Kish over six dimensions (= the generation plan)": len(planned),
        "profile uses only the four survey dimensions": len(covered),
        "Kish n_eff >= 20 on pair and both singles, within covered (removes none: the plan was built from it)": len(
            {k for k in covered if k in hum["kish"]}),
        "survey collinearity gate |cos| <= 0.95 (cell carries a budget)": len(priced),
        "K >= 4": len(priced_k4),
    }
    print("SURVEY SIDE")
    for k, v in survey.items():
        print(f"  {k:<70} {v:>6,}")

    possible_by_rel = {lv: n_items * sum(len(EXTENDED_DIMENSIONS[d])
                                         for d in names if d != "religion")
                       for lv in RELIGIONS}
    out = {"_preregistered": "docs/PILOT.md, 'E. Analyses on committed and rerun "
                             "data' (descriptive, no thresholds)",
           "_matching_split_order": ("after every model-side gate and K >= 4: survey "
                                     "dimension coverage, then survey Kish gate, then "
                                     "survey collinearity gate"),
           "survey_side": survey, "arms": {}}

    for arm in args.arms:
        name = {**CSV, **LARGER}[arm]
        rows = list(csv.DictReader(open(PILOT / name)))
        matched = {(canon(r["profile_key"]), r["item"]) for r in rows}
        headline = {(canon(r["profile_key"]), r["item"]) for r in rows
                    if r["insert_defect_item"] == "0"}
        if arm in COMMITTED:
            att = json.loads((PILOT / COMMITTED[arm][0]).read_text())
            fun = json.loads((PILOT / COMMITTED[arm][1]).read_text())
            by = {s["step"]: s for s in att["steps"]}
            start_n = att["steps"][0]["n_before"]
            model = {s: by[s]["n_after"] for s in MODEL_STEPS}
            os_ = fun["order_sensitivity"]
            if (by["matched to a human budget"]["n_after"] != len(matched)
                    or by["insert-defect items dropped"]["n_after"] != len(headline)
                    or fun["n_matched"] != len(matched)
                    or os_["first_applied"]["Kish effective-n gate"] != 0
                    or fun["n_start"] != len(planned)):
                print(f"REFUSING: {arm} committed artefacts disagree", file=sys.stderr)
                return 1
            # Kish removes nothing from the start set, so the survey-collinearity
            # stage applied last is exactly the loss among covered model survivors.
            covered_survivors = len(matched) + os_["last_applied"][
                "human collinearity gate"]
            k4 = model["K >= 4"]
            split = {"model survivors after K >= 4": k4,
                     "removed: profile carries education or income (not covered)":
                         k4 - covered_survivors,
                     "removed: survey Kish gate": 0,
                     "removed: survey collinearity gate (no survey budget)":
                         covered_survivors - len(matched),
                     "matched": len(matched)}
            start_rel = {lv: v["total"] for lv, v in
                         fun["cumulative_religion_retention"]["start_to_matched"].items()}
            covered_rel = {lv: v["total"] for lv, v in
                           fun["cumulative_religion_retention"]["covered_to_matched"].items()}
            source = "committed artefacts"
        else:
            steps, sets = chain(SNR_ARMS[arm][0], cfg, gate, k_of, stem_map())
            start = {(canon(p), i) for p, i in steps[0][1]}
            by = {n: a for n, _b, a in steps}
            start_n = len(steps[0][1])
            model = {s: len(by[s]) for s in MODEL_STEPS}
            rows4 = {(canon(p), i) for p, i in by["K >= 4"]}
            if ({(canon(p), i) for p, i in by["matched to a human budget"]} != matched
                    or not start <= planned):
                print(f"REFUSING: {arm} recomputed chain does not reproduce {name}",
                      file=sys.stderr)
                return 1
            a = {k for k in rows4 if dimensions_of(k[0]) <= PILOT_DIMS}
            b = {k for k in a if k in hum["kish"]}
            c = {k for k in b if k in hum["priced"]}
            if c != matched:
                print(f"REFUSING: {arm} split does not end at the matched set",
                      file=sys.stderr)
                return 1
            split = {"model survivors after K >= 4": len(rows4),
                     "removed: profile carries education or income (not covered)":
                         len(rows4) - len(a),
                     "removed: survey Kish gate": len(a) - len(b),
                     "removed: survey collinearity gate (no survey budget)":
                         len(b) - len(c),
                     "matched": len(c)}
            # A recomputed arm may lack two parsed runs on some planned cells
            # (Mistral Small 24B: 645 of 7,020), so its parsed set need only lie
            # inside the plan; the religion denominators below come from the plan.
            start_rel = religion_counts(start)
            source = "recomputed from results/gen"

        if source == "committed artefacts" and (
                start_rel != religion_counts(planned)
                or covered_rel != religion_counts(covered)):
            print(f"REFUSING: {arm} religion denominators disagree with the survey "
                  "rebuild", file=sys.stderr)
            return 1
        planned_rel, covered_rel = religion_counts(planned), religion_counts(covered)
        m_rel, h_rel = religion_counts(matched), religion_counts(headline)
        religion = {lv: {
            "possible_cells": possible_by_rel[lv], "planned_cells": planned_rel[lv],
            "covered_cells": covered_rel[lv], "matched_cells": m_rel[lv],
            "headline_cells": h_rel[lv],
            "matched_over_covered": m_rel[lv] / covered_rel[lv],
            "matched_over_planned": m_rel[lv] / planned_rel[lv],
            "matched_over_possible": m_rel[lv] / possible_by_rel[lv],
            "headline_over_possible": h_rel[lv] / possible_by_rel[lv]}
            for lv in RELIGIONS}
        model_side = {"planned cells with >= 2 parsed runs": start_n, **model}
        # The explicit parse step, only for the larger arms, so the committed
        # four-arm file regenerates byte for byte.
        if arm in LARGER:
            model_side = {"planned cells (the generation plan)": len(planned),
                          "removed: fewer than 2 parsed runs": len(planned) - start_n,
                          **model_side}
            for lv in RELIGIONS:
                religion[lv]["parsed_cells"] = start_rel[lv]

        out["arms"][arm] = {
            "_source": source,
            "model_side": model_side,
            "matching_step_split": split,
            "insert-defect items dropped (headline)": len(headline),
            "religion": religion}
        print(f"\n{arm} ({source})")
        print(f"  model: start {start_n:,} -> " +
              " -> ".join(f"{s} {n:,}" for s, n in model.items()))
        print("  " + " | ".join(f"{k} {v:,}" for k, v in split.items()))
        print(f"  headline {len(headline):,}")
        for lv, r in religion.items():
            print(f"    {lv:<10} possible {r['possible_cells']:>4} planned "
                  f"{r['planned_cells']:>4} covered {r['covered_cells']:>4} matched "
                  f"{r['matched_cells']:>4}  /covered {r['matched_over_covered']:.1%}  "
                  f"/planned {r['matched_over_planned']:.1%}  "
                  f"/possible {r['matched_over_possible']:.1%}")

    out_path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
