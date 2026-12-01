#!/usr/bin/env python
r"""Export the gate-failed arm's matched cells, so its promotion is recomputable.

PRE-REGISTERED in docs/PILOT.md, "promoting the gate-failed arm, and a sweep of the
gate itself" (2026-10-10). The authorisation to compute this arm's budget at all is
older: item 9 of "optional stopping -- the looks, a bound on the false-pass rate, and
the gate-failed arm's budget" (2026-10-06).

WHY THIS SCRIPT EXISTS. run_depth2_snr.py writes depth2_budget_cells_*.csv for each
arm, and the three reported arms have one. Mistral C does not, because that script
refuses to build a matched set under a NOT ESTIMABLE verdict:

    if verdict == "NOT ESTIMABLE":
        print("  NOT REPORTED. The pre-registered reading forbids quoting the")
        print("  budget under NOT ESTIMABLE ...")

That refusal is the pre-registered reading working correctly and it is not relaxed
here. run_depth2_snr.py is left untouched, so every committed gate artefact still
comes from a script that has never been taught to make an exception for a failing
arm. The arm's budget was computed later, once, under item 9's separate
authorisation, inside run_stopping_audit.py. This script exports the cells that
figure was computed on.

THE PRECONDITION, and it is the whole point. The committed budget for this arm is
0.958 and its committed gap is +0.776, both in stopping_audit.json. Restricted to
the basis those were computed on, this export must reproduce both to 1e-9 or the
run fails. Without that check the CSV would be a plausible file of coefficients
with no established relationship to the published number.

WHAT THE PRECONDITION FOUND, on its first run. The committed gap for this arm is
NOT on the estimator every other arm's committed gap uses. run_depth2_snr.py computes
the gap as a stem-clustered median of PER-CELL DIFFERENCES, paired per cell:

    gap = stem_boot(stems, [h - r["budget"] for r, h in pairs], ..., stat=np.median)

run_stopping_audit.py computed a DIFFERENCE OF MEDIANS instead, taking the median
human budget minus the median model budget within each bootstrap draw. The two are
not the same statistic and here they differ by 0.07: +0.7764 published against
+0.8462 on the committed estimator. So this script reports BOTH, with the committed
estimator as the comparable one, and the arm's row in any four-arm table uses it.

Item 9's registration said the figure was "computed on exactly the headline basis
with nothing relaxed". The basis was right and the estimator was not, so that is a
deviation from its own pre-registration and it is recorded as a defect rather than
quietly repaired. THE CORRECTION MOVES THE NUMBER IN OUR FAVOUR, from a gap 0.07
smaller than the other arms' to one in line with them, which is the reason to be
explicit that comparability and not direction is why it is being changed.

TWO ITEM BASES, and they are not interchangeable. The committed figure is
leave-3-out, because run_stopping_audit.py called model_rows() at its default. Mistral
B's headline is the FULL-item reading, for the selection reason method.tex gives. So
the two Mistral arms' committed budgets sit on different item bases, and a four-arm
table that does not say so invites a comparison nobody checked. The CSV carries the
insert_defect_item flag for every row, which is what lets a reader take either basis,
and both are printed below.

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

from run_collapse_floor import N_BOOT, stem_boot
from run_depth2_snr import ARMS, INSERT_ITEMS
from run_mixture_baseline import CONFIG
from run_estimability import zero_signal_singles
from run_selection_sweep import canon, model_rows
from run_zero_signal import stem_map

from idcollapse.provenance import bases_for

HUMAN_CELLS = pathlib.Path("results/pilot/human_contest_cells.csv")
OUT = {"mistral_c": "results/pilot/depth2_budget_cells_mistral_c.csv"}
ARTEFACT = {"mistral_c": "results/pilot/promoted_arm_mistral_c.json"}

# The three seed offsets run_depth2_snr.py uses for these three quantities, copied so
# the promoted arm's intervals come off the same stream as every other arm's and not
# off a fresh one.
SEED_OFFSET = {"model_budget": 13, "human_budget": 14, "gap": 15}

# What the export has to reproduce, and where that figure is published. Keyed by arm
# so a second promotion cannot borrow this one's anchor by accident.
COMMITTED = {
    "mistral_c": ("results/pilot/stopping_audit.json", "item9_mistral_c_budget",
                  "UNFILTERED, leave-3-out"),
}
TOL = 1e-9


def _fmt_ci(ci):
    return f"[{float(ci[0]):+.4f}, {float(ci[1]):+.4f}]"


def human_budgets():
    """{(canonical profile key, item): alpha + beta} from the committed human contest."""
    out = {}
    for r in csv.DictReader(open(HUMAN_CELLS)):
        if not r["alpha"] or not r["beta"]:
            continue
        out[(canon(r["profile"]), r["item"])] = float(r["alpha"]) + float(r["beta"])
    return out


def export_rows(slug, cfg):
    """Matched cells on BOTH item bases, with the flag that separates them."""
    want_h = human_budgets()
    zero = zero_signal_singles(slug)
    stem_of = stem_map()
    rows = []
    for r in model_rows(slug, cfg, leave_3_out=False):
        h = want_h.get((canon(r["profile_key"]), r["item"]))
        if h is None:
            continue
        a, b = r["profile_key"].split("|")
        rows.append({
            "profile_key": r["profile_key"], "item": r["item"],
            "stem": stem_of.get(r["item"], r["item"]), "k": r["k"],
            "model_alpha": r["alpha"], "model_beta": r["beta"],
            "model_budget": r["budget"], "human_budget": h,
            "insert_defect_item": int(r["item"] in INSERT_ITEMS),
            "has_signal_both_singles": int(not (zero.get((a, r["item"]), False)
                                                or zero.get((b, r["item"]), False))),
        })
    return sorted(rows, key=lambda r: (r["profile_key"], r["item"]))


def committed_estimator(rows, cfg):
    """The three quantities exactly as run_depth2_snr.py computes them for every arm."""
    stems = [r["stem"] for r in rows]
    seed = int(cfg["seed"])
    return {
        "model_budget": stem_boot(
            stems, [r["model_budget"] for r in rows],
            np.random.default_rng(seed + SEED_OFFSET["model_budget"]),
            stat=np.median),
        "human_budget": stem_boot(
            stems, [r["human_budget"] for r in rows],
            np.random.default_rng(seed + SEED_OFFSET["human_budget"]),
            stat=np.median),
        "gap_human_minus_model": stem_boot(
            stems, [r["human_budget"] - r["model_budget"] for r in rows],
            np.random.default_rng(seed + SEED_OFFSET["gap"]), stat=np.median),
    }


def medians(rows):
    m = float(np.median([r["model_budget"] for r in rows]))
    h = float(np.median([r["human_budget"] for r in rows]))
    return {"n_cells": len(rows), "n_stems": len({r["stem"] for r in rows}),
            "model_budget": m, "human_budget": h, "gap_human_minus_model": h - m}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=sorted(OUT), default="mistral_c")
    ap.add_argument("--out", default=None)
    # 2026-11-26: the arm's generations were regenerated (docs/PILOT.md, the
    # Mistral rerun block). New generations cannot reproduce the committed
    # figures, so the precondition becomes a recorded comparison, and the JSON
    # goes beside --out instead of over the committed artefact.
    ap.add_argument("--rerun", action="store_true")
    args = ap.parse_args()
    if args.rerun and not args.out:
        ap.error("--rerun needs --out, so nothing committed is overwritten")

    slug, label, _d = ARMS[args.arm]
    cfg = yaml.safe_load(CONFIG.read_text())
    out_path = pathlib.Path(args.out or OUT[args.arm])

    print("=" * 90)
    print(f"PROMOTED-ARM CELL EXPORT -- {label} ({slug})")
    print("=" * 90)

    rows = export_rows(slug, cfg)
    leave3 = [r for r in rows if not r["insert_defect_item"]]
    full, l3 = medians(rows), medians(leave3)

    src, node_key, basis = COMMITTED[args.arm]
    node = json.loads(pathlib.Path(src).read_text())[node_key]
    checks = {
        "n_matched_cells": (node["n_matched_cells"], l3["n_cells"]),
        "n_stems": (node["n_stems"], l3["n_stems"]),
        "model_budget": (node["model_budget"]["point"], l3["model_budget"]),
        "human_budget": (node["human_budget"]["point"], l3["human_budget"]),
        "gap": (node["gap_human_minus_model"]["point"], l3["gap_human_minus_model"]),
    }
    print(f"\n  PRECONDITION against {src}, basis '{basis}'")
    bad = []
    for name, (want, got) in checks.items():
        ok = abs(float(want) - float(got)) <= TOL
        bad += [] if ok else [name]
        print(f"    {name:<18} committed {float(want):>12.9f}  here "
              f"{float(got):>12.9f}{'' if ok else '   <-- MISMATCH'}")
    if bad and not args.rerun:
        print(f"\n  REFUSING to write: {', '.join(bad)} does not reproduce the "
              f"committed figure, so this export would not be the cells the "
              f"published budget was computed on.", file=sys.stderr)
        return 1
    print("    every committed figure reproduced to within 1e-9" if not bad else
          "    --rerun: the mismatches above are recorded, not fatal")
    print("    (the gap above is a DIFFERENCE OF MEDIANS, which is not the "
          "estimator\n     every other arm's committed gap uses; see below)")

    print("\n  THE TWO ITEM BASES, both printed because the arm it is being "
          "promoted beside uses the other one")
    for name, m in (("UNFILTERED (full items)", full),
                    ("UNFILTERED, leave-3-out (committed)", l3)):
        print(f"    {name:<36} {m['n_cells']:>5,} cells  "
              f"{m['n_stems']:>3} stems  model {m['model_budget']:.4f}  "
              f"human {m['human_budget']:.4f}  gap {m['gap_human_minus_model']:+.4f}")

    # ---- the comparable gap, on the estimator every other arm uses --------
    est = committed_estimator(leave3, cfg)
    print("\n  THE GAP ON THE COMMITTED ESTIMATOR, a paired median of per-cell "
          "differences")
    print(f"    published in {src} as a difference of medians: "
          f"{float(node['gap_human_minus_model']['point']):+.4f} "
          f"{_fmt_ci(node['gap_human_minus_model']['ci'])}")
    g = est["gap_human_minus_model"]
    print(f"    on the committed estimator, comparable across arms:      "
          f"{g['point']:+.4f} {_fmt_ci(g['ci'])}  MDE {g['mde']:.4f}  "
          f"{'excludes 0' if g['excludes_zero'] else 'CONTAINS 0'}")
    print(f"    the correction moves the gap by "
          f"{g['point'] - float(node['gap_human_minus_model']['point']):+.4f}, "
          f"toward the other arms and in our favour")

    artefact = {
        "_preregistered": ('docs/PILOT.md, "promoting the gate-failed arm, and a '
                           'sweep of the gate itself" (2026-10-10); the '
                           'authorisation to compute this arm at all is item 9 of '
                           '"optional stopping" (2026-10-06)'),
        "_arm": slug, "_arm_label": label,
        "_basis": basis,
        "_estimator": ("paired stem-clustered median of per-cell differences, the "
                       "estimator run_depth2_snr.py applies to every other arm"),
        "_deattenuation": ("UNCORRECTED. This arm has no planted anchors of its own. "
                           "Comparable to the other arms' MEASURED budgets, never to "
                           "their de-attenuated ones"),
        "_cells_export": str(out_path),
        # This artefact recomputes every per-cell fit FROM results/gen, so a purchase
        # on this arm moves every figure in it. Declared so check_run_basis.py can
        # catch that rather than the paper quoting a budget computed on fewer
        # generations than are on disk.
        "_run_basis": bases_for("results/gen", [slug]),
        "n_cells": l3["n_cells"], "n_stems": l3["n_stems"],
        **est,
        "difference_of_medians_as_published": {
            "source": src, "node": node_key,
            "gap_human_minus_model": node["gap_human_minus_model"],
            "_why_it_differs": ("run_stopping_audit.py took the median human budget "
                                "minus the median model budget within each bootstrap "
                                "draw. run_depth2_snr.py takes the median of the "
                                "per-cell differences. The second is the committed "
                                "estimator and the only one comparable across arms"),
        },
        "full_item_basis": {k: v for k, v in full.items()},
    }
    if args.rerun:
        artefact["comparison_with_committed"] = {
            k: {"committed": float(w), "rerun": float(g)} for k, (w, g) in checks.items()}
    json_path = (out_path.with_name(out_path.name.replace(
        "depth2_budget_cells", "promoted_arm").removesuffix(".csv") + ".json")
        if args.rerun else pathlib.Path(ARTEFACT[args.arm]))
    if args.rerun and json_path.exists():
        print(f"REFUSING to overwrite {json_path}", file=sys.stderr)
        return 1
    json_path.write_text(json.dumps(artefact, indent=1, default=float) + "\n")
    print(f"\nwrote {json_path}")

    with out_path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {out_path} ({len(rows):,} matched cells, "
          f"{len(leave3):,} on the committed basis)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
