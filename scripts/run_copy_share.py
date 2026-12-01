#!/usr/bin/env python
"""How often is a pair generation an exact copy of one of its singles'?

Run:  python scripts/run_copy_share.py --out results/pilot/copy_share.json

POST-HOC DIAGNOSTIC, labelled as such in docs/PILOT.md, RESULT A of "work for
the first review of the rewrite" (2026-11-26): the allocations repeat a few
templates, and a cell whose pair generation equals one of its singles'
generations has a budget of exactly one. This reproduces the numbers quoted
there from the generations on the two rerun arms. No threshold, no reading.

A cell is a COPY when its pair vector equals single A's or single B's vector
exactly (counts normalised, so identical counts compare equal). At R' = 4 two
definitions are kept: the pair MEAN equals a single's vector (which is what
forces the budget to exactly one), and ANY of the four pair runs equals one.
Shares are over the headline cells the collinearity gate identifies, the cells
that carry a budget; the median without copies is over the rest.

Two run choices. LEADING: run index 0 for baseline, singles and pair (and runs
0-3 for the pair at R' = 4), the generation factorial's prefix. RANDOM: the
200 draws of run_density_calibration.py's R = 1 columns, on that script's own
streams, so each draw is the same subset and its median reproduces
density_calibration.json's observed_per_draw (checked, and recorded).

Append-only: refuses to overwrite --out.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from planted_replay import ARMS, headline_cells
from run_density_calibration import derive_seed, group, pct, split
from run_endpoints import load
from run_generation_factorial import headline_budgets

CONFIG = pathlib.Path("configs/pilot.yaml")
DENSITY = pathlib.Path("results/pilot/density_calibration.json")
# The density calibration's stream name, kept so the random draws are its draws.
SCOPE = "density_calibration"
DEFAULT_ARMS = ("qwen7_c", "mistral_c")
RP_GRID = (1, 4)


def subset_runs(groups, r: int, rng) -> dict:
    """{key: (r, K) chosen runs}, drawn exactly as subset_means draws them."""
    out = {}
    for keys, arr in groups:
        m, n, _k = arr.shape
        if n < r:
            continue
        idx = np.argsort(rng.random((m, n)), axis=1)[:, :r]
        chosen = np.take_along_axis(arr, idx[:, :, None], axis=1)
        out.update(zip(keys, chosen))
    return out


def run_tables(slug: str, headline) -> dict:
    """run_density_calibration.run_tables, keeping each run's index.

    The leading subset is run indices 0..r-1, as `build`'s prefix takes them,
    and on Mistral (68 depth-1 runs) the lowest index a cell holds is not
    always 0.
    """
    items = {c[1] for c in headline}
    singles = {(p, c[1]) for c in headline for p in c[0].split("|")}
    pairs = {(c[0], c[1]) for c in headline}
    byrun = collections.defaultdict(dict)
    for r in load(slug):
        if not r["parse_ok"]:
            continue
        d, key = r["depth"], (r["profile_key"], r["item"])
        if not ((d == 0 and r["item"] in items) or (d == 1 and key in singles)
                or (d == 2 and key in pairs)):
            continue
        c = np.array(r["counts"], float)
        byrun[(d, r["profile_key"], r["item"])][r["run"]] = c / c.sum()
    return byrun


def leading_runs(byrun, depths, r: int) -> dict:
    """Runs 0..r-1; a cell missing any of them is dropped, as `build` drops it."""
    return {k: np.array([runs[i] for i in range(r)]) for k, runs in byrun.items()
            if k[0] in depths and set(range(r)) <= set(runs)}


def copies(headline, runs: dict, keys) -> dict:
    """{cell key: (mean copy, any-run copy)} for the identified cells."""
    out = {}
    for pkey, item in keys:
        pair = runs[(2, pkey, item)]
        singles = [runs[(1, p, item)][0] for p in pkey.split("|")]
        mean = pair.mean(axis=0)
        out[(pkey, item)] = (
            any(np.array_equal(mean, s) for s in singles),
            any(np.array_equal(g, s) for g in pair for s in singles))
    return out


def measure(headline, runs: dict, gate: float) -> dict:
    means = {k: v.mean(axis=0) for k, v in runs.items()}
    _st, bud, keys, _att = headline_budgets(headline, *split(means), gate)
    c = copies(headline, runs, keys)
    mean_copy = np.array([c[k][0] for k in keys], bool)
    any_copy = np.array([c[k][1] for k in keys], bool)
    return {"identified": len(keys), "median_budget": float(np.median(bud)),
            "copy_share_mean": float(mean_copy.mean()),
            "copy_share_any_run": float(any_copy.mean()),
            "median_without_mean_copies": float(np.median(bud[~mean_copy])),
            "median_without_any_run_copies": float(np.median(bud[~any_copy]))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/pilot/copy_share.json")
    ap.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    ap.add_argument("--draws", type=int, default=200)
    args = ap.parse_args()
    out_path = pathlib.Path(args.out)
    if out_path.exists():
        print(f"REFUSING to overwrite {out_path} (results are append-only)",
              file=sys.stderr)
        return 1

    cfg = yaml.safe_load(CONFIG.read_text())
    seed = int(cfg["seed"])
    gate = float(cfg["analysis"]["collinearity_gate"])
    density = json.loads(DENSITY.read_text())["arms"]
    out = {"_post_hoc": ("docs/PILOT.md, RESULT A (2026-11-26), 'Post-hoc "
                         "diagnostic, labelled as such'"),
           "_seed": seed,
           "_streams": ("run_density_calibration.py's: derive_seed(seed, "
                        "'density_calibration', arm, 'tracers'|'pairs', "
                        "'R=1'|'Rp=<R'>', draw)"),
           "_copy": ("pair vector identical to single A's or B's (counts "
                     "normalised); 'mean': the pair mean over R' runs, "
                     "'any_run': any one of the R' pair runs"),
           "_denominator": "headline cells identified at the collinearity gate",
           "_collinearity_gate": gate, "_draws": args.draws, "arms": {}}

    for arm in [a for a in args.arms.split(",") if a]:
        slug, label, cells_path = ARMS[arm]
        headline = headline_cells(pathlib.Path(cells_path))
        byrun = run_tables(slug, headline)
        tables = {k: np.array([runs[i] for i in sorted(runs)])
                  for k, runs in byrun.items()}
        g01, g2 = group(tables, (0, 1)), group(tables, (2,))
        rec = {"_slug": slug, "_label": label, "_cells_csv": cells_path,
               "n_headline_cells": len(headline)}
        for rp in RP_GRID:
            tag = f"R=1,Rp={rp}"
            lead = measure(headline, {**leading_runs(byrun, (0, 1), 1),
                                      **leading_runs(byrun, (2,), rp)}, gate)
            draws = []
            for i in range(args.draws):
                r01 = subset_runs(g01, 1, np.random.default_rng(
                    derive_seed(seed, SCOPE, arm, "tracers", "R=1", str(i))))
                r2 = subset_runs(g2, rp, np.random.default_rng(
                    derive_seed(seed, SCOPE, arm, "pairs", f"Rp={rp}", str(i))))
                draws.append(measure(headline, {**r01, **r2}, gate))
            committed = density[arm]["grid"][tag]
            rec[tag] = {
                "leading_runs": lead,
                "leading_reproduces_density_calibration": (
                    lead["identified"]
                    == committed["observed_leading_prefix"]["identified"]
                    and abs(lead["median_budget"] - committed[
                        "observed_leading_prefix"]["median_budget"]) < 1e-12),
                "random_draws": {k: pct([d[k] for d in draws]) for k in draws[0]},
                "random_reproduce_density_calibration_max_abs": float(max(
                    abs(d["median_budget"] - c) for d, c in
                    zip(draws, committed["observed_per_draw"]))),
            }
            r = rec[tag]["random_draws"]
            print(f"{arm} {tag}: leading copy {lead['copy_share_mean']:.3f} "
                  f"(any run {lead['copy_share_any_run']:.3f}), median "
                  f"{lead['median_budget']:.3f} -> {lead['median_without_mean_copies']:.3f}"
                  f" | draws copy {r['copy_share_mean']['median']:.3f}, median "
                  f"{r['median_budget']['median']:.3f} -> "
                  f"{r['median_without_mean_copies']['median']:.3f}"
                  f" | reproduces {rec[tag]['leading_reproduces_density_calibration']}, "
                  f"{rec[tag]['random_reproduce_density_calibration_max_abs']:.1e}",
                  flush=True)
        out["arms"][arm] = rec

    out_path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
