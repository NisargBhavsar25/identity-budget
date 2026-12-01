#!/usr/bin/env python
"""Does natural profile phrasing move Gemma 2 9B's budget?

Run:  python scripts/run_natural_contrast.py --out results/pilot/natural_contrast.json

PRE-REGISTERED in docs/PILOT.md, second-review block H: the natural-phrasing
arm's model budget against the template arm's (block G rerun) on their common
headline cells, as a per-cell paired difference (natural minus template),
stem-clustered percentile interval and MDE at 2.80 SE. Each arm's own
headline figures (budget, respondents, gap) come from its run_depth2_snr
output; this script adds only the paired contrast.

Cells: each arm's budget-cells CSV, insert-defect items dropped, K >= 4, the
same filter as every headline figure. A cell is common when its sorted
profile key and item appear in both.

Append-only: refuses to overwrite --out.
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

from run_common_item_basis import derive_seed  # noqa: E402
from run_independent_pairings import MIN_K, summary  # noqa: E402

PILOT = pathlib.Path("results/pilot")
TEMPLATE = PILOT / "depth2_budget_cells_gemma_c_rerun.csv"
NATURAL = PILOT / "depth2_budget_cells_gemma_nat.csv"


def headline(path):
    out = {}
    for r in csv.DictReader(open(path)):
        if r["insert_defect_item"] != "0" or int(r["k"]) < MIN_K:
            continue
        key = ("|".join(sorted(r["profile_key"].split("|"))), r["item"])
        out[key] = (r["stem"], float(r["model_budget"]), float(r["human_budget"]))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out_path = pathlib.Path(args.out)
    if out_path.exists():
        print(f"REFUSING to overwrite {out_path} (results are append-only).")
        return 1
    seed = int(yaml.safe_load(open("configs/pilot.yaml"))["seed"])
    rng = np.random.default_rng(derive_seed(seed, "natural_contrast", "gemma_nat"))
    tmpl, nat = headline(TEMPLATE), headline(NATURAL)
    common = sorted(set(tmpl) & set(nat))
    stems = [tmpl[k][0] for k in common]
    diff = [nat[k][1] - tmpl[k][1] for k in common]
    out = {"_preregistered": "docs/PILOT.md, second-review block H",
           "_inputs": {"template": str(TEMPLATE), "natural": str(NATURAL)},
           "cells": {"template": len(tmpl), "natural": len(nat),
                     "common": len(common)},
           "model_budget_template_common": summary(
               stems, [tmpl[k][1] for k in common], rng),
           "model_budget_natural_common": summary(
               stems, [nat[k][1] for k in common], rng),
           "natural_minus_template_paired": summary(stems, diff, rng)}
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    d = out["natural_minus_template_paired"]
    print(f"common cells {len(common)}; natural - template {d['point']:+.3f} "
          f"[{d['ci'][0]:+.3f}, {d['ci'][1]:+.3f}] MDE {d['mde']:.3f}")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
