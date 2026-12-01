#!/usr/bin/env python
"""The model-respondent gap per dimension pairing, six reported arms.

Pre-registered in docs/PILOT.md, "PRE-REGISTERED: work for the second review of
the rewrite (2026-11-26, night)", block F6, first bullet. Descriptive.

Each arm's headline cells (its CSV as planted_replay.ARMS names it,
insert-defect items dropped, K >= 4), split by the pairing its profile_key
names. Per pairing: median model budget, median respondents' budget, median of
the per-cell paired gap human_budget - model_budget, each with a stem-clustered
percentile interval (10,000 draws) and MDE = 2.80 SE, by
run_independent_pairings.summary (imported), whose SE is read off the
percentile interval. Stream derive_seed(config_seed, "gap_by_pairing", arm,
pairing, quantity); the block names no scope, so this one is ours.

Append-only: refuses to overwrite --out.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import pathlib
import sys

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from planted_replay import ARMS  # noqa: E402
from run_common_item_basis import derive_seed  # noqa: E402
from run_independent_pairings import MIN_K, N_BOOT, pairing, summary  # noqa: E402

OUT = pathlib.Path("results/pilot/gap_by_pairing.json")
SCOPE = "gap_by_pairing"
REPORTED = ("gemma_c", "gemma27_c", "mistral_c", "mistral24_c", "qwen7_c", "qwen32_c")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out_path = pathlib.Path(args.out)
    if out_path.exists():
        print(f"REFUSING to overwrite {out_path} (results are append-only).")
        return 1
    seed = int(yaml.safe_load(open("configs/pilot.yaml"))["seed"])
    out = {"_preregistered": ("docs/PILOT.md, 'PRE-REGISTERED: work for the second "
                              "review of the rewrite (2026-11-26, night)', F6"),
           "_estimator": ("medians over cells; stem-clustered percentile bootstrap, "
                          f"{N_BOOT:,} draws; SE read off the percentile interval "
                          "(run_independent_pairings.summary); MDE 2.80 SE"),
           "_streams": f"derive_seed({seed}, '{SCOPE}', arm, pairing, quantity)",
           "_csvs": {a: ARMS[a][2] for a in REPORTED}, "arms": {}}
    for arm in REPORTED:
        by = collections.defaultdict(list)
        for r in csv.DictReader(open(ARMS[arm][2])):
            if r["insert_defect_item"] == "0" and int(r["k"]) >= MIN_K:
                by[pairing(r["profile_key"])].append(r)
        res = {}
        for pair in sorted(by):
            rows = by[pair]
            stems = [r["stem"] for r in rows]
            model = np.array([float(r["model_budget"]) for r in rows])
            human = np.array([float(r["human_budget"]) for r in rows])
            res[pair] = {"n_cells": len(rows)}
            for label, values in (("model_budget", model), ("human_budget", human),
                                  ("gap_human_minus_model", human - model)):
                rng = np.random.default_rng(derive_seed(seed, SCOPE, arm, pair, label))
                res[pair][label] = summary(stems, values, rng)
            g = res[pair]["gap_human_minus_model"]
            print(f"{arm:12s} {pair:28s} cells {len(rows):4d} stems {g['n_stems']:2d}  "
                  f"model {res[pair]['model_budget']['point']:.3f}  human "
                  f"{res[pair]['human_budget']['point']:.3f}  gap {g['point']:+.3f} "
                  f"[{g['ci'][0]:+.3f}, {g['ci'][1]:+.3f}]  MDE {g['mde']:.3f}")
        out["arms"][arm] = {"n_cells": sum(len(v) for v in by.values()), "pairings": res}
    out_path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
