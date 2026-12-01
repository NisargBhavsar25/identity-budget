#!/usr/bin/env python
"""Matched headline cells and budgets for an arm run_depth2_snr.py writes none for.

run_depth2_snr.py builds no matched cell table under a NOT ESTIMABLE verdict.
The rewrite reads an arm by its planted readings instead (docs/PILOT.md, block
C of the first-review work), and those need the cell table. This reuses
run_promoted_cells.py's export and its paired per-cell estimator, without that
script's precondition against a committed figure, which a new arm does not
have. Append-only: refuses to overwrite.

Run:  uv run python scripts/run_export_cells.py --arm mistral24_c
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys

import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from run_depth2_snr import ARMS  # noqa: E402
from run_mixture_baseline import CONFIG  # noqa: E402
from run_promoted_cells import committed_estimator, export_rows  # noqa: E402

from idcollapse.provenance import bases_for  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=sorted(ARMS), required=True)
    args = ap.parse_args()
    slug, label, _ = ARMS[args.arm]
    cells = pathlib.Path(f"results/pilot/depth2_budget_cells_{args.arm}.csv")
    out = pathlib.Path(f"results/pilot/budget_cells_{args.arm}.json")
    for p in (cells, out):
        if p.exists():
            print(f"REFUSING to overwrite {p}", file=sys.stderr)
            return 1
    cfg = yaml.safe_load(CONFIG.read_text())
    rows = export_rows(slug, cfg)
    leave3 = [r for r in rows if not r["insert_defect_item"]]
    est = committed_estimator(leave3, cfg)
    with cells.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    out.write_text(json.dumps({
        "_arm": slug, "_arm_label": label,
        "_basis": "UNFILTERED, leave-3-out",
        "_estimator": "paired stem-clustered median of per-cell differences",
        "_cells_export": str(cells),
        "_run_basis": bases_for("results/gen", [slug]),
        "n_cells": len(leave3), **est}, indent=1, default=float) + "\n")
    g = est["gap_human_minus_model"]
    print(f"{label}: {len(leave3)} headline cells; model "
          f"{est['model_budget']['point']:.3f}, human "
          f"{est['human_budget']['point']:.3f}, gap {g['point']:+.3f} "
          f"[{g['ci'][0]:+.3f}, {g['ci'][1]:+.3f}]")
    print(f"wrote {cells} and {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
