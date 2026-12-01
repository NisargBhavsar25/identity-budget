#!/usr/bin/env python
"""Is the noise model calibrated at low density? Random run subsets, two arms.

Run:  python scripts/run_density_calibration.py
      --out results/pilot/density_calibration.json

PRE-REGISTERED in docs/PILOT.md, "PRE-REGISTERED: work for the first review of
the rewrite (2026-11-26, evening)", block A. Reviewer W1, W2.

The generation factorial measures each column on ONE run subset, the leading
prefix, so its interval resamples questions within that subset and says nothing
about which runs landed. Here every column is measured on N random subsets,
drawn without replacement and independently per cell (one (depth, profile,
item) cell's draw does not constrain another's), and the observed median budget's
distribution across draws is set beside the planted one-feature and two-feature
readings at the same column.

THE PLANTED READINGS are `run_generation_factorial.calibrate_at`'s construction,
not a near-copy of it: `pin_run_counts` puts the replay at (R, R, R'),
`ArmReplay.fits` replays the shared-baseline plant from a fresh
`_replay_rng(config_seed)` per truth, and the reading is the median of
alpha + beta. Two cell sets. PRIMARY is the cells the leading-prefix
measurement retained at that column, which is exactly what the factorial
replays on and so what "the planted reading at that column" meant when the
primary arm's 0.751 was written. SECONDARY is every headline cell, because the
random draws retain different cells and the replay applies the collinearity
gate to its own noised vectors anyway. Intervals are `stem_boot` on the
replayed budgets (rule 4).

PAIRING. A draw's depth-0/1 subsets are seeded by (R, draw) and its depth-2
subsets by (R', draw), so the R'=1 and R'=4 columns at one R share their
tracers draw for draw, and the R'=1 -> R'=4 jump is a paired difference.

SEEDS. configs/pilot.yaml only: run-subset and bootstrap streams are
sha256(config_seed : "density_calibration" : arm : ...) (`derive_seed`); the
replay uses the config seed itself, as the factorial does, because that is the
construction the committed planted readings were written with.

Append-only: refuses to overwrite --out.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import pathlib
import sys
import time

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from planted_replay import ARMS, ArmReplay, headline_cells
from run_attenuation_unification import pin_run_counts
from run_collapse_floor import stem_boot
from run_endpoints import build, load
from run_generation_factorial import _replay_rng, headline_budgets, prefix
from run_planted_additive import ADDITIVE_TRUTH, COLLAPSE_TRUTH, PLANTS_BY_TRUTH

from idcollapse.provenance import run_basis

CONFIG = pathlib.Path("configs/pilot.yaml")
GEN = pathlib.Path("results/gen")
SCOPE = "density_calibration"
PREREG = ("docs/PILOT.md, 'PRE-REGISTERED: work for the first review of the "
          "rewrite (2026-11-26, evening)', block A")
DEFAULT_ARMS = ("qwen7_c", "mistral_c")
R_GRID = (1, 2, 4, 8, 24)
RP_GRID = (1, 4)
REPS = 20                     # the replay's own reps, as the factorial
VARIANT = "shared"


def derive_seed(seed: int, *parts: str) -> int:
    """sha256(seed : part : part ...) as a 63-bit integer (CLAUDE.md)."""
    h = hashlib.sha256(":".join((str(seed),) + parts).encode()).hexdigest()
    return int(h[:16], 16) >> 1


def run_tables(slug: str, headline) -> dict:
    """{(depth, profile_key, item): (n_runs, K) array} for the headline's cells.

    The same records and normalisation as `run_endpoints.build`; only the cells
    a headline budget can read are kept.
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
    return {k: np.array([runs[i] for i in sorted(runs)])
            for k, runs in byrun.items()}


def group(tables: dict, depths) -> list:
    """[(keys, (m, n, K) array)] per (n_runs, K), in a fixed order."""
    g = collections.defaultdict(list)
    for key in sorted(tables, key=str):
        if key[0] in depths:
            g[tables[key].shape].append(key)
    return [(keys, np.stack([tables[k] for k in keys]))
            for _shape, keys in sorted(g.items())]


def subset_means(groups, r: int, rng) -> dict:
    """Each cell's mean over r of its runs, drawn without replacement.

    A cell holding fewer than r runs is dropped, never averaged over what it
    has: `build`'s rule for the prefix, kept so a column is one design.
    """
    out = {}
    for keys, arr in groups:
        m, n, _k = arr.shape
        if n < r:
            continue
        idx = np.argsort(rng.random((m, n)), axis=1)[:, :r]
        means = np.take_along_axis(arr, idx[:, :, None], axis=1).mean(axis=1)
        out.update(zip(keys, means))
    return out


def split(means: dict):
    """build()'s (pop, singles, pairs) shapes from {(depth, pkey, item): mean}."""
    pop, sing, pairs = {}, {}, {}
    for (d, pkey, item), m in means.items():
        if d == 0:
            pop[item] = m
        elif d == 1:
            sing[(pkey, item)] = m
        else:
            pairs[(pkey, item)] = m
    return pop, sing, pairs


def pct(values) -> dict:
    v = np.asarray(values, float)
    return {"median": float(np.median(v)), "mean": float(v.mean()),
            "sd": float(v.std(ddof=1)) if v.size > 1 else None,
            "p2_5": float(np.percentile(v, 2.5)),
            "p97_5": float(np.percentile(v, 97.5)),
            "min": float(v.min()), "max": float(v.max()), "n": int(v.size)}


def planted_at(replay, full, cell_keys, r, rp, seed, rng_of, n_boot) -> dict:
    """Both planted readings at (R, R, R') on one cell set, with intervals.

    r = None replays at each cell's own measured run counts (unpinned).
    """
    if r is None:
        replay.pop0, replay.d1, replay.d2 = (dict(t) for t in full)
    else:
        pin_run_counts(replay, *full, r, r, rp)
    keep = None if cell_keys is None else set(cell_keys)
    replay.cells = [c for c in replay._all_cells
                    if keep is None or (c[0], c[1]) in keep]
    out = {"n_cells_replayed": len(replay.cells)}
    for truth, name in ((COLLAPSE_TRUTH, "one_feature"),
                        (ADDITIVE_TRUTH, "two_feature")):
        a, b = PLANTS_BY_TRUTH[truth]
        stems, al, be, clip = replay.fits("model", a, b, VARIANT, REPS,
                                          _replay_rng(seed))
        row = stem_boot(stems, np.asarray(al) + np.asarray(be), rng_of(name),
                        n=n_boot, stat=np.median)
        row.update({"planted_alpha": a, "planted_beta": b, "clip_rate": clip})
        out[name] = row
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"results/pilot/{SCOPE}.json")
    ap.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--n-boot", type=int, default=10_000)
    args = ap.parse_args()

    out_path = pathlib.Path(args.out)
    if out_path.exists():
        print(f"REFUSING to overwrite {out_path} (results are append-only)",
              file=sys.stderr)
        return 1

    t0 = time.time()
    cfg = yaml.safe_load(CONFIG.read_text())
    seed = int(cfg["seed"])
    gate = float(cfg["analysis"]["collinearity_gate"])
    out = {"_preregistered": PREREG, "_seed": seed, "_scope": SCOPE,
           "_design": {
               "r_grid": list(R_GRID), "rp_grid": list(RP_GRID),
               "draws": args.draws, "reps": REPS, "n_boot": args.n_boot,
               "variant": VARIANT, "collinearity_gate": gate,
               "run_subsets": ("random, without replacement, independently per "
                               "(depth, profile, item) cell; depth-0/1 seeded by "
                               "(R, draw), depth-2 by (R', draw), so the two R' "
                               "columns at one R share tracers draw for draw"),
               "observed": ("median budget over the arm's headline cells "
                            "(planted_replay.headline_cells) identified at the "
                            "collinearity gate, via "
                            "run_generation_factorial.headline_budgets"),
               "planted": ("run_generation_factorial.calibrate_at's "
                           "construction: pin_run_counts(R, R, R'), "
                           "ArmReplay.fits(shared), fresh _replay_rng(config "
                           "seed) per truth, median of alpha + beta; stem_boot "
                           "interval. primary cell set = cells the leading-"
                           "prefix measurement retained at the column (the "
                           "factorial's set); secondary = every headline cell"),
           },
           "arms": {}}

    for arm in [a for a in args.arms.split(",") if a]:
        slug, label, cells_path = ARMS[arm]
        basis = run_basis(GEN / slug)
        d01 = min(basis["depth0"], basis["depth1"])
        cols = [(r, rp) for r in R_GRID if r <= d01
                for rp in RP_GRID if rp <= basis["depth2"]]
        headline = headline_cells(pathlib.Path(cells_path))
        tables = run_tables(slug, headline)
        g01, g2 = group(tables, (0, 1)), group(tables, (2,))
        print(f"\n{label} ({slug}): basis {basis}, {len(headline):,} headline "
              f"cells, {len(cols)} columns", flush=True)

        # Reconciliation: every run reproduces the arm's committed cell table.
        _s, full_b, _k, att = headline_budgets(headline, *build(slug)[:3], gate)
        csv_median = float(np.median([c[4] + c[5] for c in headline]))
        recon = {"observed_all_runs": float(np.median(full_b)),
                 "csv_median_model_budget": csv_median,
                 "identified": att["identified"]}
        print(f"  all runs: {recon['observed_all_runs']:.4f} against the CSV's "
              f"{csv_median:.4f} ({att['identified']}/{len(headline)})")

        replay = ArmReplay(arm, cfg, want_human=False, log=lambda *_a: None)
        replay._all_cells = list(replay.cells)
        full = (dict(replay.pop0), dict(replay.d1), dict(replay.d2))
        # The replay at every cell's own run counts, against the committed
        # planted_blend_<arm>.json (a different stream, so close, not equal).
        recon["planted_unpinned_all_cells"] = planted_at(
            replay, full, None, None, None, seed,
            lambda q: np.random.default_rng(
                derive_seed(seed, SCOPE, arm, "basis", q)), args.n_boot)

        grid = {}
        for r, rp in cols:
            tag = f"R={r},Rp={rp}"
            tc = time.time()
            obs, ident, per_draw = [], [], []
            for i in range(args.draws):
                m01 = subset_means(g01, r, np.random.default_rng(
                    derive_seed(seed, SCOPE, arm, "tracers", f"R={r}", str(i))))
                m2 = subset_means(g2, rp, np.random.default_rng(
                    derive_seed(seed, SCOPE, arm, "pairs", f"Rp={rp}", str(i))))
                _st, bud, _ky, a = headline_budgets(
                    headline, *split({**m01, **m2}), gate)
                obs.append(float(np.median(bud)))
                ident.append(a["identified"])
            pstems, pbud, pkeys, patt = headline_budgets(
                headline, *build(slug, tracer_runs=prefix(r),
                                 pair_runs=prefix(rp))[:3], gate)

            def rng_of(cellset):
                return lambda q: np.random.default_rng(
                    derive_seed(seed, SCOPE, arm, tag, cellset, q))

            planted = {
                "prefix_retained_cells": planted_at(
                    replay, full, pkeys, r, rp, seed,
                    rng_of("prefix_retained_cells"), args.n_boot),
                "all_headline_cells": planted_at(
                    replay, full, None, r, rp, seed,
                    rng_of("all_headline_cells"), args.n_boot),
            }
            one = planted["prefix_retained_cells"]["one_feature"]
            two = planted["prefix_retained_cells"]["two_feature"]
            om = float(np.median(obs))
            grid[tag] = {
                "r_depth01": r, "r_depth2": rp,
                "observed_random_subsets": pct(obs),
                "observed_per_draw": obs,
                "identified_per_draw": pct(ident),
                "observed_leading_prefix": {
                    "median_budget": float(np.median(pbud)),
                    "identified": patt["identified"]},
                "planted": planted,
                "observed_median_vs_one_feature": (
                    "inside" if one["ci"][0] <= om <= one["ci"][1]
                    else ("above" if om > one["ci"][1] else "below")),
            }
            print(f"  {tag:<10} obs {om:.4f} [{np.percentile(obs, 2.5):.4f}, "
                  f"{np.percentile(obs, 97.5):.4f}] prefix "
                  f"{np.median(pbud):.4f} | one {one['point']:.4f} "
                  f"[{one['ci'][0]:.4f}, {one['ci'][1]:.4f}] two "
                  f"{two['point']:.4f} [{two['ci'][0]:.4f}, {two['ci'][1]:.4f}]"
                  f" | all-cells one "
                  f"{planted['all_headline_cells']['one_feature']['point']:.4f}"
                  f"  ({time.time() - tc:.0f}s)", flush=True)

        jump = None
        if "R=1,Rp=1" in grid and "R=1,Rp=4" in grid:
            d = (np.array(grid["R=1,Rp=1"]["observed_per_draw"])
                 - np.array(grid["R=1,Rp=4"]["observed_per_draw"]))
            jump = {"r1rp1_minus_r1rp4_paired": pct(d),
                    "leading_prefix": (
                        grid["R=1,Rp=1"]["observed_leading_prefix"]["median_budget"]
                        - grid["R=1,Rp=4"]["observed_leading_prefix"]["median_budget"]),
                    "_pairing": "same depth-0/1 subsets per draw"}
        out["arms"][arm] = {"_slug": slug, "_label": label,
                            "_cells_csv": cells_path, "_run_basis": basis,
                            "n_headline_cells": len(headline),
                            "reconciliation": recon, "grid": grid,
                            "jump_rp1_vs_rp4_at_r1": jump}

    reading = {a: v["grid"].get("R=1,Rp=1", {}).get(
        "observed_median_vs_one_feature") for a, v in out["arms"].items()}
    if any(x == "above" for x in reading.values()):
        verdict = ("ABOVE on at least one arm: the noise model does not "
                   "reproduce real noise at the lowest density; the rule "
                   "withdraws the corrected one-generation figure")
    elif reading and all(x == "inside" for x in reading.values()):
        verdict = ("INSIDE on both arms: the primary arm's residual is "
                   "specific to its own generations")
    else:
        verdict = ("neither branch of the rule: below the one-feature "
                   "interval on at least one arm, and above on none")
    out["preregistered_reading"] = {
        "at_r1_rp1": reading, "verdict": verdict,
        "_rule": PREREG}
    out["_runtime_seconds"] = time.time() - t0
    print(f"\nR=R'=1 placement: {reading}  ({out['_runtime_seconds']:.0f}s)")
    out_path.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
