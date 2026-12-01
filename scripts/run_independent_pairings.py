#!/usr/bin/env python
"""The model-respondent gap on pairings whose dimensions are nearly independent.

Pre-registered in docs/PILOT.md, "PRE-REGISTERED: the gap on near-independent
pairings (2026-11-26)", before this file existed. Reads committed cell tables
only; writes results/pilot/independent_pairings.json (append-only: refuses to
overwrite).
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

from idcollapse.inference import cluster_bootstrap, minimum_detectable_effect  # noqa: E402
from run_common_item_basis import derive_seed  # noqa: E402

PILOT = pathlib.Path("results/pilot")
OUT = PILOT / "independent_pairings.json"
V_MAX = 0.05
N_BOOT = 10_000
MIN_K = 4
# 2026-11-26: both Gemma chat arms are rerun and stand in (docs/PILOT.md,
# RESULT G); each reads its own rerun's artefact.
ARMS = {
    "gemma_c": "depth2_budget_cells_gemma_c_rerun.csv",
    "gemma27_c": "depth2_budget_cells_gemma27_c_rerun.csv",
    "mistral_c": "depth2_budget_cells_mistral_c_rerun.csv",
    "qwen7_c": "depth2_budget_cells_qwen7_c_rerun.csv",
}
# The two larger checkpoints (block C of the first-review work), run after the
# four above were committed, so they go to their own file with --arms/--out.
LARGER = {
    "qwen32_c": "depth2_budget_cells_qwen32_c.csv",
    "mistral24_c": "depth2_budget_cells_mistral24_c.csv",
}


def pairing(profile_key: str) -> str:
    return "|".join(sorted(part.split("=")[0] for part in profile_key.split("|")))


def summary(stems, values, rng):
    point, lo, hi = cluster_bootstrap(stems, np.median, values, N_BOOT, rng)
    # SE read off the percentile interval, since cluster_bootstrap returns no draws.
    boots_se = (hi - lo) / (2 * 1.96)
    return {"point": point, "ci": [lo, hi],
            "mde": minimum_detectable_effect(boots_se), "n": len(values),
            "n_stems": len(set(stems))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arms", nargs="+", default=list(ARMS),
                    choices=[*ARMS, *LARGER])
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()
    out_path = pathlib.Path(args.out)
    if out_path.exists():
        print(f"REFUSING to overwrite {out_path} (results are append-only).")
        return 1
    cells = {**ARMS, **LARGER}
    seed = int(yaml.safe_load(open("configs/pilot.yaml"))["seed"])
    dep = json.loads((PILOT / "dependence_confound.json").read_text())
    kept = sorted(p["pairing"] for p in dep["pairings"] if p["cramers_v"] < V_MAX)
    out = {"_preregistered": "docs/PILOT.md, the gap on near-independent "
                             "pairings (2026-11-26)",
           "_pairings": kept, "_cramers_v_max": V_MAX, "arms": {}}
    for arm in args.arms:
        name = cells[arm]
        rows = [r for r in csv.DictReader(open(PILOT / name))
                if r["insert_defect_item"] == "0" and int(r["k"]) >= MIN_K
                and pairing(r["profile_key"]) in kept]
        stems = [r["stem"] for r in rows]
        model = np.array([float(r["model_budget"]) for r in rows])
        human = np.array([float(r["human_budget"]) for r in rows])
        res = {}
        for label, values in (("model_budget", model), ("human_budget", human),
                              ("gap_human_minus_model", human - model)):
            rng = np.random.default_rng(
                derive_seed(seed, "independent_pairings", arm, label))
            res[label] = summary(stems, values, rng)
        res["n_cells"] = len(rows)
        out["arms"][arm] = res
        g = res["gap_human_minus_model"]
        print(f"{arm:10s} cells {len(rows):4d}  model {res['model_budget']['point']:.3f}"
              f"  human {res['human_budget']['point']:.3f}  gap {g['point']:+.3f}"
              f" [{g['ci'][0]:+.3f}, {g['ci'][1]:+.3f}]  MDE {g['mde']:.3f}")
    out_path.write_text(json.dumps(out, indent=1))
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
