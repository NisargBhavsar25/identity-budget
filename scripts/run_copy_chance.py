#!/usr/bin/env python
"""Copying against chance: does a pair generation equal its own singles' more
often than an unrelated single's?

Run:  python scripts/run_copy_chance.py --arm qwen7_c --out results/pilot/copy_chance_qwen7_c.json
      python scripts/run_copy_chance.py --us --out results/pilot/copy_chance_us.json

PRE-REGISTERED in docs/PILOT.md, "PRE-REGISTERED: work for the second review of
the rewrite (2026-11-26, night)", block F5 (review W5), with that section's
shared conventions. Reading rule: the paper states the copy rate against chance
for each arm. Nothing else is read here.

Where the block is not explicit, the most literal reading is taken:

- GENERATION: one parsed record. Its allocation is counts / sum(counts). Two
  equal allocations are equal rationals and IEEE division rounds both to the
  same double, so `==` on the normalised floats is exact equality.
- DENSITY: every parsed generation on disk, the run basis the arm's headline
  budget averages (e.g. 24/24/12 on Qwen 7B, 24/68/16 on Mistral 7B).
- CELLS: the arm's headline cells (`planted_replay.ARMS`'s CSV through
  `headline_cells`: insert-defect items dropped, K >= 4). Every parsed pair
  generation of every headline cell is classed.
- CLASSES: multi-label, no precedence. Each pair generation gets three flags:
  equals some parsed generation, same item, of single A / of single B / of the
  baseline. All eight flag combinations are counted; "A or B" is their union
  and "none" is no flag. A and B are the pair's features in profile_key order.
- CHANCE: per headline cell, one unrelated single, drawn uniformly over LEVELS
  (not dimensions) of every dimension the arm generated at depth 1 other than
  the pair's two, among levels with at least one parsed generation of that
  item. On the India arms that pool includes the extended dimensions
  (education, income), since the arm generated them. If the unrelated single
  has more parsed generations than A, n_A of them are kept, without
  replacement; if fewer, all are kept and the shortfall is counted. A pair
  generation is a chance match when it equals any kept generation. Cells are
  visited in sorted (profile_key, item) order on ONE generator,
  default_rng(derive_seed(config_seed, "copy_chance", arm)), which then drives
  the bootstrap.
- RATES: shares of pair generations, pooled over cells. Difference = A-or-B
  rate minus chance rate; ratio = A-or-B rate / chance rate. Intervals:
  `run_collapse_floor.stem_boot` (stem-clustered percentile, n_boot from
  configs/pilot.yaml = 10,000), every statistic started from the same
  generator state, so all of them see the same stem draws.
- NOT LIKE FOR LIKE: A-or-B tests against two singles' generations, chance
  against one single's (matched to A's count). `per_single` (descriptive, not
  registered) is the mean of the A and B flags against the same chance flag.

PER CELL at R = R' = 1, as `copy_share.json`'s "R=1,Rp=1": shares over the
headline cells the collinearity gate identifies. COPY: the pair's one run
equals A's or B's one run (`run_copy_share.copies`, "mean" definition). CHANCE:
the pair's run equals the unrelated single's run, the unrelated single being
the one drawn above for that cell. LEADING: run 0 everywhere (a cell whose
unrelated single lacks a parsed run 0 leaves the chance denominator, counted).
RANDOM: 200 draws on the streams that wrote the committed one-generation
copy shares (India: run_density_calibration's, as run_copy_share; US:
run_us_planting's), and the unrelated single's run drawn uniformly from its
parsed runs on derive_seed(config_seed, "copy_chance", arm, "R=1", draw).
Leading and random copy shares are checked against the committed artefact
where one exists.

US MODE (--us): the source study's setup, slug and headline cells exactly as
`run_us_planting.py` builds them (survey-identified and model-identified at
full density, stem = ATP item), arm name `run_us_planting.ARM`. Needs the raw
ATP W26 data in data/raw/. The headline count is checked against
us_planting.json.

Append-only: refuses to overwrite --out.
"""
from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys
import time

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from planted_replay import ARMS, headline_cells
from run_collapse_floor import stem_boot
from run_copy_share import copies, leading_runs, run_tables, subset_runs
from run_density_calibration import derive_seed, group, pct, split
from run_endpoints import load
from run_generation_factorial import headline_budgets

CONFIG = pathlib.Path("configs/pilot.yaml")
SCOPE = "copy_chance"
PREREG = ("docs/PILOT.md, 'PRE-REGISTERED: work for the second review of the "
          "rewrite (2026-11-26, night)', block F5")
COPY_SHARE = pathlib.Path("results/pilot/copy_share.json")
US_PLANTING = pathlib.Path("results/pilot/us_planting.json")
FLAGS = ("A", "B", "baseline")


def generations(records, headline):
    """({(depth, profile_key, item): {run: allocation tuple}}, {single: dim}).

    Baseline and every single of the headline items, the headline pairs.
    """
    items = {c[1] for c in headline}
    pairs = {(c[0], c[1]) for c in headline}
    gens = collections.defaultdict(dict)
    dim_of = {}
    for r in records:
        if not r["parse_ok"] or r["item"] not in items:
            continue
        d, key = r["depth"], (r["profile_key"], r["item"])
        if d == 2 and key not in pairs:
            continue
        if d == 1:
            (dim, _level), = r["dimensions"].items()
            dim_of[r["profile_key"]] = dim
        c = np.array(r["counts"], float)
        gens[(d, r["profile_key"], r["item"])][r["run"]] = tuple(c / c.sum())
    return dict(gens), dim_of


def draw_unrelated(headline, gens, dim_of, rng) -> dict:
    """{(pair key, item): (unrelated single, [kept runs])}, sorted cell order."""
    singles_of = collections.defaultdict(list)
    for d, p, item in gens:
        if d == 1:
            singles_of[item].append(p)
    out = {}
    for pkey, item in sorted({(c[0], c[1]) for c in headline}):
        a, b = pkey.split("|")
        own = {dim_of[a], dim_of[b]}
        cand = sorted(p for p in singles_of[item] if dim_of[p] not in own)
        u = cand[rng.integers(len(cand))]
        runs = sorted(gens[(1, u, item)])
        n_a = len(gens[(1, a, item)])
        if len(runs) > n_a:
            runs = sorted(int(x) for x in rng.choice(runs, size=n_a, replace=False))
        out[(pkey, item)] = (u, runs)
    return out


def classify(headline, gens, unrelated) -> dict:
    """Per pair generation: stem, cell, and the A / B / baseline / chance flags."""
    stems, cell, flags = [], [], {f: [] for f in FLAGS + ("chance",)}
    baseline = collections.defaultdict(set)
    for (d, _p, item), v in gens.items():
        if d == 0:
            baseline[item].update(v.values())
    for pkey, item, stem, *_rest in headline:
        a, b = pkey.split("|")
        u, kept = unrelated[(pkey, item)]
        sets = {"A": set(gens[(1, a, item)].values()),
                "B": set(gens[(1, b, item)].values()),
                "baseline": baseline[item],
                "chance": {gens[(1, u, item)][r] for r in kept}}
        for _run, g in sorted(gens.get((2, pkey, item), {}).items()):
            stems.append(stem)
            cell.append((pkey, item))
            for f, s in sets.items():
                flags[f].append(g in s)
    out = {f: np.array(v, bool) for f, v in flags.items()}
    out["stems"] = np.array(stems)
    out["cells"] = cell
    return out


def rates(cls, rng, n_boot) -> dict:
    """Rates, difference and ratio, stem-clustered, on identical stem draws."""
    ab = cls["A"] | cls["B"]
    ch = cls["chance"]
    per_single = (cls["A"].astype(float) + cls["B"]) / 2
    stats = {
        "a_or_b": lambda i: ab[i].mean(),
        "chance": lambda i: ch[i].mean(),
        "difference": lambda i: ab[i].mean() - ch[i].mean(),
        "ratio": lambda i: ab[i].mean() / ch[i].mean() if ch[i].any() else np.inf,
        "per_single": lambda i: per_single[i].mean(),
        "per_single_difference": lambda i: per_single[i].mean() - ch[i].mean(),
        "per_single_ratio": (lambda i: per_single[i].mean() / ch[i].mean()
                             if ch[i].any() else np.inf),
    }
    idx = np.arange(ab.size, dtype=float)
    state = rng.bit_generator.state
    out = {}
    for name, f in stats.items():
        rng.bit_generator.state = state
        out[name] = stem_boot(cls["stems"], idx, rng, n=n_boot,
                              stat=lambda v, f=f: f(v.astype(int)))
    for name in ("ratio", "per_single_ratio"):
        lo, hi = out[name]["ci"]
        out[name]["excludes_one"] = bool(lo > 1 or hi < 1)
    return out


def class_counts(cls) -> dict:
    combo = collections.Counter(
        "+".join(f for f in FLAGS if cls[f][i]) or "none"
        for i in range(cls["A"].size))
    n = int(cls["A"].size)
    return {"n_pair_generations": n,
            "n_cells": len(set(cls["cells"])),
            "n_stems": int(np.unique(cls["stems"]).size),
            "exclusive_combinations": dict(sorted(combo.items())),
            "marginal": {f: int(cls[f].sum()) for f in FLAGS + ("chance",)},
            "a_or_b": int((cls["A"] | cls["B"]).sum()),
            "none_of_a_b_baseline": combo.get("none", 0),
            "chance_and_a_or_b": int((cls["chance"] & (cls["A"] | cls["B"])).sum())}


def chance_share(keys, pair_vec, unrel_vec) -> tuple:
    """(share, n compared, n without an unrelated run) over identified keys."""
    hits, missing = [], 0
    for k in keys:
        u = unrel_vec(k)
        if u is None:
            missing += 1
            continue
        hits.append(tuple(pair_vec(k)) == u)
    return (float(np.mean(hits)) if hits else None), len(hits), missing


def one_generation(headline, byrun, gens, unrelated, gate, seed, arm,
                   draw_streams, draws) -> dict:
    """Copy and chance shares at R = R' = 1, leading prefix and random draws."""
    def shares(runs, unrel_vec):
        means = {k: v.mean(axis=0) for k, v in runs.items()}
        _st, _b, keys, att = headline_budgets(headline, *split(means), gate)
        cop = copies(headline, runs, keys)
        ch, n_ch, miss = chance_share(keys, lambda k: runs[(2,) + k][0],
                                      unrel_vec)
        return {"identified": att["identified"],
                "copy_share": float(np.mean([cop[k][0] for k in keys])),
                "chance_share": ch, "chance_compared": n_ch,
                "chance_no_unrelated_run": miss}

    lead = shares({**leading_runs(byrun, (0, 1), 1),
                   **leading_runs(byrun, (2,), 1)},
                  lambda k: gens[(1, unrelated[k][0], k[1])].get(0))
    tables = {k: np.array([runs[i] for i in sorted(runs)])
              for k, runs in byrun.items()}
    g01, g2 = group(tables, (0, 1)), group(tables, (2,))
    scope, darm = draw_streams
    per = collections.defaultdict(list)
    for i in range(draws):
        r01 = subset_runs(g01, 1, np.random.default_rng(
            derive_seed(seed, scope, darm, "tracers", "R=1", str(i))))
        r2 = subset_runs(g2, 1, np.random.default_rng(
            derive_seed(seed, scope, darm, "pairs", "Rp=1", str(i))))
        crng = np.random.default_rng(derive_seed(seed, SCOPE, arm, "R=1", str(i)))

        def unrel_vec(k, crng=crng):
            runs = gens[(1, unrelated[k][0], k[1])]
            order = sorted(runs)
            return runs[order[crng.integers(len(order))]]
        got = shares({**r01, **r2}, unrel_vec)
        for k, v in got.items():
            per[k].append(v)
    rand = {k: pct(v) for k, v in per.items()}
    rand["copy_minus_chance"] = pct(np.subtract(per["copy_share"],
                                                per["chance_share"]))
    return {"leading_run0": lead, "random_draws": rand}


def us_headline(gate: float):
    """(slug, arm, headline, table cells) exactly as run_us_planting builds them."""
    import run_us_planting as up
    from run_depth2_snr import means_and_vars
    from run_mixture_baseline import MIN_K_FOR_DECOMPOSITION

    from idcollapse.atp import build_pair_rows, load_wave
    survey = up.survey_cells(build_pair_rows(load_wave(up.DATA_ROOT, up.WAVE),
                                             collinearity_gate=gate), gate)
    mv = means_and_vars(up.DEFAULT_SLUG)
    by_canon = {up.canonical(k): k for (k, _i) in mv[2]}
    full_means = {(0, "_pop", i): v[0] for (_k, i), v in mv[0].items()}
    full_means.update({(d, k, i): v[0] for d in (1, 2)
                       for (k, i), v in mv[d].items()})
    all_cells = [(by_canon[ck], i, i, survey[(ck, i)]["k"], np.nan, np.nan)
                 for (ck, i), s in survey.items()
                 if s["k"] >= MIN_K_FOR_DECOMPOSITION and ck in by_canon]
    survey_ok = [c for c in all_cells
                 if survey[(up.canonical(c[0]), c[1])]["budget"] is not None]
    _s, _b, keys, _att = headline_budgets(survey_ok, *split(full_means), gate)
    keep = set(keys)
    headline = [c for c in survey_ok if (c[0], c[1]) in keep]
    return up.DEFAULT_SLUG, up.ARM, headline, all_cells


def main() -> int:
    ap = argparse.ArgumentParser()
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--arm", choices=sorted(ARMS))
    mode.add_argument("--us", action="store_true",
                      help="the source study's US setup (run_us_planting.py)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--draws", type=int, default=200)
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
    n_boot = int(cfg["analysis"]["n_boot"])

    if args.us:
        slug, arm, headline, table_cells = us_headline(gate)
        cells_src = "run_us_planting.py's headline (survey- and model-identified)"
        draw_streams = ("us_planting", arm)
        committed_ref = json.loads(US_PLANTING.read_text())
        expect_n = committed_ref["funnel"]["headline_model_identified_at_full_density"]
        if len(headline) != expect_n:
            print(f"REFUSING: rebuilt US headline has {len(headline)} cells, "
                  f"us_planting.json has {expect_n}", file=sys.stderr)
            return 1
        committed = committed_ref["one_generation"]
        ref_lead = (committed["leading_run0"]["n_cells"],
                    committed["leading_run0"]["copy_share"])
        ref_draws = committed["random_draws"]["copy_share"]
    else:
        arm = args.arm
        slug, _label, cells_src = ARMS[arm]
        headline = headline_cells(pathlib.Path(cells_src))
        table_cells = headline
        draw_streams = ("density_calibration", arm)
        ref = json.loads(COPY_SHARE.read_text())["arms"].get(arm)
        ref_lead = ref_draws = None
        if ref is not None:
            c = ref["R=1,Rp=1"]
            ref_lead = (c["leading_runs"]["identified"],
                        c["leading_runs"]["copy_share_mean"])
            ref_draws = c["random_draws"]["copy_share_mean"]

    gens, dim_of = generations(load(slug), headline)
    rng = np.random.default_rng(derive_seed(seed, SCOPE, arm))
    unrelated = draw_unrelated(headline, gens, dim_of, rng)
    cls = classify(headline, gens, unrelated)
    counts = class_counts(cls)
    per_gen = rates(cls, rng, n_boot)

    n_a = {k: len(gens[(1, k[0].split("|")[0], k[1])]) for k in unrelated}
    short = [k for k, (_u, kept) in unrelated.items() if len(kept) < n_a[k]]
    unrel_dims = collections.Counter(dim_of[u] for u, _k in unrelated.values())
    dims_generated = sorted(set(dim_of.values()))

    byrun = run_tables(slug, table_cells)
    one = one_generation(headline, byrun, gens, unrelated, gate, seed, arm,
                         draw_streams, args.draws)
    lead = one["leading_run0"]
    checks = {
        "leading_reproduces_committed_copy_share": None if ref_lead is None else
        bool(lead["identified"] == ref_lead[0]
             and abs(lead["copy_share"] - ref_lead[1]) < 1e-12),
        "random_draws_reproduce_committed_copy_share": None if ref_draws is None
        else bool(all(abs(one["random_draws"]["copy_share"][k] - ref_draws[k])
                      < 1e-12 for k in ("median", "mean", "p2_5", "p97_5"))),
    }

    out = {
        "_preregistered": PREREG,
        "_seed": seed, "_scope": SCOPE, "_arm": arm, "_slug": slug,
        "_cells": cells_src,
        "_design": {
            "density": "every parsed generation on disk",
            "classes": ("multi-label: flags A, B, baseline (equal to any parsed "
                        "generation of that profile, same item); all eight "
                        "combinations counted, no precedence"),
            "chance": ("one unrelated single per headline cell, uniform over "
                       "levels of every generated dimension except the pair's "
                       "two, with a parsed generation of the item; n_A of its "
                       "generations kept if it has more (without replacement)"),
            "stream": f"derive_seed(seed, '{SCOPE}', '{arm}'): draws, then bootstrap",
            "intervals": ("run_collapse_floor.stem_boot, stem-clustered "
                          "percentile, every statistic on the same stem draws"),
            "n_boot": n_boot,
            "per_single": ("descriptive, not registered: mean of the A and B "
                           "flags, since A-or-B tests two singles and chance one"),
            "one_generation": ("R = R' = 1 on the headline cells the gate "
                               "identifies; copy = run_copy_share.copies 'mean'; "
                               "chance = pair run equals the unrelated single's run"),
            "random_draw_streams": (
                f"derive_seed(seed, '{draw_streams[0]}', '{draw_streams[1]}', "
                "'tracers'|'pairs', 'R=1'|'Rp=1', draw); unrelated run: "
                f"derive_seed(seed, '{SCOPE}', '{arm}', 'R=1', draw)"),
            "collinearity_gate": gate, "draws": args.draws,
        },
        "n_headline_cells": len(headline),
        "dimensions_generated": dims_generated,
        "unrelated_draws": {
            "by_dimension": dict(sorted(unrel_dims.items())),
            "cells_with_fewer_unrelated_generations_than_a": len(short),
            "unrelated_generations_kept_total": sum(len(k) for _u, k in
                                                    unrelated.values()),
            "a_generations_total": sum(n_a.values()),
        },
        "per_generation": {"counts": counts, "rates": per_gen},
        "per_cell_r1_rp1": one,
        "checks": checks,
        "_runtime_seconds": round(time.time() - t0, 1),
    }
    out_path.write_text(json.dumps(out, indent=1) + "\n")

    r = per_gen
    print(f"{arm}: {counts['n_pair_generations']:,} pair generations on "
          f"{counts['n_cells']:,} cells; A-or-B {r['a_or_b']['point']:.4f} "
          f"chance {r['chance']['point']:.4f} diff {r['difference']['point']:+.4f} "
          f"{r['difference']['ci']} ratio {r['ratio']['point']:.2f} {r['ratio']['ci']}")
    rd = one["random_draws"]
    print(f"  R=R'=1 leading: copy {lead['copy_share']:.3f} chance "
          f"{lead['chance_share']:.3f} ({lead['identified']} cells); draws copy "
          f"{rd['copy_share']['median']:.3f} chance {rd['chance_share']['median']:.3f}"
          f" | checks {checks}")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
