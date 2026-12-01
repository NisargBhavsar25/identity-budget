#!/usr/bin/env python
"""Where every cell goes, from parsed generations to the headline basis.

PRE-REGISTERED in docs/PILOT.md, "account for every cell" (2026-10-06). Concern 5 and
question 3 of docs/reviews/2026-10-06-external-review.md.

WHAT WAS WRONG. The paper's cell-flow table steps from 4,288 model pair cells to 1,346
matched in one move and explains none of it; "collinearity gate" appears undefined; and
the rule-8 selection audit runs on the positive-energy filter, which the headline does
NOT use, instead of on the matching step, which it does. The table's row label is itself
wrong in the flattering direction -- "with four or more response options" is already past
the collinearity gate and already requires both single-feature vectors to exist, so three
filters are reported as one and the label names the least consequential.

THE REPRODUCTION CHECK IS A PRECONDITION. This script recomputes the chain
independently of run_depth2_snr.py and refuses to report anything unless it reproduces
that artefact's own n_cells_k4 and matched counts exactly. Two scripts disagreeing about
what the headline was computed on is worth more than any table either could print.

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

from run_convergence import rule8_retention
from run_depth2_snr import (ARMS, INSERT_ITEMS, QUESTION_SET, means_and_vars,
                            stem_map, zero_signal_singles)
from run_mixture_baseline import CONFIG

from idcollapse.audit import audit_filter, report_all
from idcollapse.provenance import bases_for
from idcollapse.geometry import cosine, decompose_with_residual

HUMAN_CELLS = pathlib.Path("results/pilot/human_contest_cells.csv")

# Which committed gate artefact each arm's counts must reproduce, and where this
# script's own artefact lands.
# 2026-11-26: both Gemma chat arms are rerun and stand in (docs/PILOT.md,
# RESULT G); their entries name the rerun's artefacts.
GATE = {"gemma_c": "results/pilot/depth2_snr_gemma_c_rerun.json",
        "gemma_b": "results/pilot/depth2_snr_gemma_b_pop24_cal.json",
        "mistral_b": "results/pilot/depth2_snr_mistral_b.json",
        "mistral_c": "results/pilot/depth2_snr_mistral_c_tranche2.json",
        "gemma27_c": "results/pilot/depth2_snr_gemma27_c_rerun.json"}
OUT = {"gemma_c": "results/pilot/cell_attrition_gemma_c_rerun.json",
       "gemma_b": "results/pilot/cell_attrition_gemma_b.json",
       "mistral_b": "results/pilot/cell_attrition_mistral_b.json",
       "mistral_c": "results/pilot/cell_attrition_mistral_c.json",
       "gemma27_c": "results/pilot/cell_attrition_gemma27_c_rerun.json"}

# Mistral C failed the pair-SNR gate, so run_depth2_snr.py returned before it built
# any matched set and its artefact carries no `matched` block at all. The
# headline-basis matched count for that arm exists in one place, stopping_audit.json,
# which computed the arm's budget on it. So this arm's precondition is THREE counts
# and not four: nothing ever recorded its UNFILTERED matched count, so there is
# nothing to reproduce against. Named here, and printed by the run, because a
# precondition that quietly checks less on one arm is worse than one that says so.
MATCHED_FROM = {
    "mistral_c": ("results/pilot/stopping_audit.json",
                  ("item9_mistral_c_budget", "n_matched_cells"),
                  ("matched_UNFILTERED",)),
}

# The steps the rule-8 permutation null runs on: the three that remove enough cells to
# matter. Running it on all nine would bury the three that can change a conclusion.
PERMUTED_STEPS = ("collinearity gate", "K >= 4", "matched to a human budget")
# K <= 3 is where two regressors span the whole mean-zero subspace, so the residual is
# identically zero however the model behaves (see geometry.decompose_with_residual).
K_MIN = 4


def human_budgets():
    """(sorted profile, item) -> human budget, for the cells the survey can price."""
    hb = {}
    for row in csv.DictReader(open(HUMAN_CELLS)):
        if not row["alpha"] or not row["beta"]:
            continue
        key = "|".join(sorted(row["profile"].split("|")))
        hb[(key, row["item"])] = float(row["alpha"]) + float(row["beta"])
    return hb


def chain(slug, cfg, gate, k_of, stem_of):
    """Every step, in the order run_depth2_snr.py applies it.

    Returns (steps, final_rows). `steps` is [(name, before_keys, after_keys)], one per
    filter, with the cell as the unit throughout -- a profile can clear a filter on one
    item and fail it on another, and it is cells that enter the analysis.
    """
    m = means_and_vars(slug)
    pop = {item: v for (_k, item), v in m[0].items()}
    d1, d2 = m[1], m[2]

    start = list(d2.keys())
    steps = []

    s2 = [(p, i) for (p, i) in start
          if len(p.split("|")) == 2 and i in pop]
    steps.append(("two features and a baseline", start, s2))

    s3 = [(p, i) for (p, i) in s2
          if k_of.get(i) is not None and len(d2[(p, i)][0]) == k_of[i]]
    steps.append(("option count matches K", s2, s3))

    s4 = [(p, i) for (p, i) in s3
          if all(d1.get((part, i)) is not None for part in p.split("|"))]
    steps.append(("both singles measured", s3, s4))

    # the collinearity gate, which is what decompose_with_residual returns None for
    fitted, cosines = [], []
    for (p, i) in s4:
        a, b = (d1[(part, i)] for part in p.split("|"))
        pm = pop[i][0]
        u, v = a[0] - pm, b[0] - pm
        cosines.append(abs(cosine(u, v)))
        got = decompose_with_residual(d2[(p, i)][0] - pm, u, v, gate)
        if got is None:
            continue
        fitted.append({"profile_key": p, "item": i, "k": k_of[i],
                       "stem": stem_of.get(i, i),
                       "alpha": got[0], "beta": got[1],
                       "budget": got[0] + got[1]})
    s5 = [(r["profile_key"], r["item"]) for r in fitted]
    steps.append(("collinearity gate", s4, s5))

    rows4 = [r for r in fitted if r["k"] >= K_MIN]
    s6 = [(r["profile_key"], r["item"]) for r in rows4]
    steps.append(("K >= 4", s5, s6))

    hb = human_budgets()
    matched = [r for r in rows4
               if ("|".join(sorted(r["profile_key"].split("|"))), r["item"]) in hb]
    s7 = [(r["profile_key"], r["item"]) for r in matched]
    steps.append(("matched to a human budget", s6, s7))

    head = [r for r in matched if r["item"] not in INSERT_ITEMS]
    s8 = [(r["profile_key"], r["item"]) for r in head]
    steps.append(("insert-defect items dropped", s7, s8))

    zero = zero_signal_singles(slug)
    energetic = [r for r in head
                 if not any(zero.get((part, r["item"]), False)
                            for part in r["profile_key"].split("|"))]
    s9 = [(r["profile_key"], r["item"]) for r in energetic]
    steps.append(("positive energy on both singles", s8, s9))

    return steps, {"fitted": fitted, "rows4": rows4, "matched": matched,
                   "headline": head, "energetic": energetic,
                   "abs_cosine": cosines}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=sorted(ARMS), default="gemma_c")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    slug, label, _default = ARMS[args.arm]
    out_path = pathlib.Path(args.out or OUT[args.arm])
    cfg = yaml.safe_load(CONFIG.read_text())
    gate = float(cfg["analysis"]["collinearity_gate"])
    qs = json.loads(QUESTION_SET.read_text())
    k_of = {e["var"]: e["k"] for e in qs["items"]}

    print("=" * 90)
    print(f"CELL ATTRITION -- {label} ({slug})")
    print(f"  collinearity gate |cos(sA, sB)| <= {gate}   K >= {K_MIN}")
    print("=" * 90)

    steps, sets = chain(slug, cfg, gate, k_of, stem_map())

    # ---- the precondition: do we reproduce the committed counts? ----------
    committed = json.loads(pathlib.Path(GATE[args.arm]).read_text())
    want = {"n_cells_k4": committed["n_cells_k4"],
            "n_cells_with_signal": committed["n_cells_with_signal"]}
    unavailable: tuple[str, ...] = ()
    if committed.get("matched"):
        want["matched_UNFILTERED"] = committed["matched"]["UNFILTERED"]["n_cells"]
        want["matched_leave3"] = committed["matched"][
            "UNFILTERED, leave-3-out"]["n_cells"]
    else:
        src, node_path, unavailable = MATCHED_FROM[args.arm]
        node = json.loads(pathlib.Path(src).read_text())
        for key in node_path:
            node = node[key]
        want["matched_leave3"] = node
    got = {"n_cells_k4": len(sets["rows4"]),
           "matched_UNFILTERED": len(sets["matched"]),
           "matched_leave3": len(sets["headline"]),
           "n_cells_with_signal": None}
    # n_cells_with_signal is counted on rows4, not on the headline, in the gate run
    zero = zero_signal_singles(slug)
    got["n_cells_with_signal"] = sum(
        1 for r in sets["rows4"]
        if not any(zero.get((p, r["item"]), False)
                   for p in r["profile_key"].split("|")))
    bad = {k: (want[k], got[k]) for k in want if want[k] != got[k]}
    for k in want:
        flag = "" if k not in bad else "   <-- MISMATCH"
        print(f"  reproduce {k:<22} committed {want[k]:>6,}  here {got[k]:>6,}{flag}")
    if bad:
        print("\n  REFUSING to report: this script and run_depth2_snr.py disagree "
              "about what the headline was computed on.", file=sys.stderr)
        return 1
    for k in unavailable:
        print(f"  reproduce {k:<22} NOT RECORDED for this arm, so not checked")
    print(f"  every committed count reproduced exactly "
          f"({len(want)} checked, {len(unavailable)} unavailable)")

    # ---- the table, and the audit on every step --------------------------
    print()
    audits, rows = [], []
    for name, before, after in steps:
        a = audit_filter(f"{slug}: {name}", [p for p, _i in before],
                         [p for p, _i in after])
        audits.append(a)
        row = {"step": name, "n_before": len(before), "n_after": len(after),
               "removed": len(before) - len(after),
               "retention": a.retention,
               "worst_dimension": a.worst_spread()[0],
               "worst_spread": a.worst_spread()[1],
               "audit": a.to_dict(),
               # RAW counts, not just the rates to_dict carries. Post-stratifying the
               # headline back to the pre-matching composition needs the denominators,
               # and a rate cannot be un-divided.
               "level_counts": {d: {lv: list(c) for lv, c in sorted(lvls.items())}
                                for d, lvls in sorted(a.counts.items())}}
        if name in PERMUTED_STEPS:
            r8 = rule8_retention(before, set(after), int(cfg["seed"]) + 8700)
            row["rule8_permutation"] = r8
            row["flagged"] = sorted(r8["flagged"])
        rows.append(row)
        extra = ""
        if "rule8_permutation" in row:
            fl = row["flagged"]
            extra = ("   rule 8: " + (", ".join(fl) + " FLAGGED" if fl
                                      else "no dimension flagged"))
        print(f"  {name:<32} {len(before):>6,} -> {len(after):>6,} "
              f"({a.retention:>5.1%})  worst {row['worst_dimension'] or '--'} "
              f"{row['worst_spread']:.1%}{extra}")

    cos = np.asarray(sets["abs_cosine"], float)
    out = {
        "_preregistered": ("docs/PILOT.md, 'account for every cell' "
                           "(2026-10-06)"),
        "_prompted_by": ("docs/reviews/2026-10-06-external-review.md, concern 5 "
                         "and question 3"),
        "_arm": slug, "_arm_label": label,
        # Declared, not inferred: an artefact cannot notice that new generations
        # arrived, it can only record what it saw. check_run_basis.py compares this
        # against results/gen and fails the build when the data underneath has moved.
        "_run_basis": bases_for("results/gen", [slug]),
        "_collinearity_gate": gate, "_k_min": K_MIN,
        "_gate_artefact": GATE[args.arm],
        "_preconditions_checked": sorted(want),
        "_preconditions_unavailable": sorted(unavailable),
        "_permuted_steps": list(PERMUTED_STEPS),
        "reproduced": {"committed": want, "recomputed": got},
        "abs_cosine_singles": {
            "median": float(np.median(cos)), "p90": float(np.percentile(cos, 90)),
            "p99": float(np.percentile(cos, 99)),
            "share_above_gate": float(np.mean(cos > gate)), "n": int(cos.size),
            "_what": ("|cos(sA, sB)| over the cells that reached the gate; the "
                      "share above it is what the gate removes")},
        "steps": rows,
    }
    print(f"\n  |cos(sA, sB)|: median {np.median(cos):.3f}, "
          f"p90 {np.percentile(cos, 90):.3f}, p99 {np.percentile(cos, 99):.3f}, "
          f"{np.mean(cos > gate):.1%} above the {gate} gate")
    print("\n" + report_all(audits))

    flagged = {r["step"]: r["flagged"] for r in rows if r.get("flagged")}
    out["flagged_steps"] = flagged
    SENSITIVE = ("religion", "caste_category")
    out["flagged_on_a_sensitive_dimension"] = sorted(
        {d for fl in flagged.values() for d in fl if d in SENSITIVE})
    print()
    if not flagged:
        print("  VERDICT: no audited step selects on any dimension at p < 0.05")
    else:
        for step, fl in flagged.items():
            print(f"  FLAGGED: {step} selects on {', '.join(fl)}")
        if out["flagged_on_a_sensitive_dimension"]:
            print(f"  ON A SENSITIVE DIMENSION: "
                  f"{', '.join(out['flagged_on_a_sensitive_dimension'])} -- the "
                  f"headline basis is selected on a dimension the paper is about")

    if out_path.exists():
        print(f"\n  REFUSING to overwrite {out_path} -- results are append-only")
        return 1
    out_path.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
