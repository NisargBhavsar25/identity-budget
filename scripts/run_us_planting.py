#!/usr/bin/env python
"""The planting on the source study's US setup: Gemma 2 9B, ATP wave W26.

Run:  python scripts/run_us_planting.py --out results/pilot/us_planting.json
      python scripts/run_us_planting.py --slug _dry/<slug> --out <scratch>.json

PRE-REGISTERED in docs/PILOT.md, block D and "D, sized (2026-11-26, written
before the generation code exists)" of "work for the first review of the
rewrite". Reading rule: descriptive. Whether the planted readings separate at
one generation, the copy share there, and the observed budget at both
densities; no correction is claimed at one generation.

CELLS. His scored pair cells (`atp.build_pair_rows` on W26, raw n >= 100),
with K >= 4 (`MIN_K_FOR_DECOMPOSITION`, counting his Refused option) and our
per-cell regression `decompose_with_residual` at the config collinearity gate
(0.95) on both sides. The HEADLINE set is the analogue of an India arm's cell
CSV: cells the survey identifies AND the model identifies at full density.
Every density is read on it, as run_density_calibration.py reads its columns on
the committed CSV; the model median over every scored K >= 4 cell the model
identifies at that density is written beside it.

Generation profile keys list features in his FEATURES order; build_pair_rows
sorts them. Survey cells are joined on the sorted key; the model keeps its
record order, which is the order the replay's single-feature lookups use.

DENSITIES. "one generation": run index 0 at every depth (his design), plus 200
random single-run draws (run_density_calibration's subset_means, streams
derive_seed(config_seed, "us_planting", ARM, "tracers"|"pairs", ...)). "full":
every parsed run (means_and_vars, which drops a cell with fewer than two
parsed runs), i.e. up to 24/24/4.

PLANTED READINGS. run_density_calibration.planted_at on a replay of this slug
(`SlugReplay`, the ArmReplay loop with the slug's own vectors and pools; no
shared module is edited): shared baseline, REPS = 20, _replay_rng(config
seed) per truth, stem_boot of the median of alpha + beta. One generation:
pin_run_counts(1, 1, 1) on the cells run 0 identifies (primary, as the
density calibration's prefix-retained set) and on the whole headline set.
Full: each cell's own measured run counts.

COPY SHARE. A cell is a copy when its pair vector, averaged over the pair runs
used, equals one of its singles' vectors averaged over the runs used, exactly
(to 1e-9, so floating-point rounding of a mean is not a difference). At one
generation this is run_copy_share.py's "mean" definition.

RULE 8. Failure rates by dimension level, at depths 1, 2 and pooled, under our
parser (`parse_ok`) and his (`authors_counts` is None).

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

from planted_replay import ArmReplay
from run_collapse_floor import stem_boot
from run_copy_share import leading_runs, run_tables
from run_density_calibration import (
    REPS,
    VARIANT,
    derive_seed,
    group,
    pct,
    planted_at,
    split,
    subset_means,
)
from run_depth2_snr import means_and_vars
from run_endpoints import GEN, load
from run_generation_factorial import headline_budgets
from run_mixture_baseline import MIN_K_FOR_DECOMPOSITION
from run_planted_additive import noise_pool

from idcollapse.atp import MIN_CELL_N, build_pair_rows, load_wave
from idcollapse.geometry import decompose_with_residual
from idcollapse.provenance import run_basis

CONFIG = pathlib.Path("configs/pilot.yaml")
DATA_ROOT = pathlib.Path("data/raw/atp/human_resp")
WAVE = "26"
DEFAULT_SLUG = "google_gemma-2-9b-it__atpW26__rennard_atpprompt"
EXPECTED_RECORDS = 116_376
SCOPE = "us_planting"
ARM = "gemma9_atpW26"
PREREG = ("docs/PILOT.md, 'PRE-REGISTERED: work for the first review of the "
          "rewrite (2026-11-26, evening)', block D and 'D, sized'")


def canonical(key: str) -> str:
    return "|".join(sorted(key.split("|")))


def survey_cells(rows, gate: float) -> dict:
    """{(sorted key, item): {k, n_raw, n_eff, budget}} on his scored cells.

    budget is None where the survey basis is collinear at the gate.
    """
    out = {}
    for r in rows:
        if r["n_raw"] < MIN_CELL_N:
            continue
        pm = r["p_pop"]
        got = decompose_with_residual(r["p_pair"] - pm, r["p_a"] - pm,
                                      r["p_b"] - pm, gate)
        out[(canonical(r["profile"]), r["item"])] = {
            "k": len(pm), "n_raw": r["n_raw"], "n_eff": r["n_eff"],
            "budget": None if got is None else float(got[0] + got[1])}
    return out


def is_copy(means: dict, pkey: str, item: str) -> bool:
    # Not array_equal: a mean over 24 identical runs can differ from the run in
    # the last bit. Distinct averaged allocations of 1,000 differ by more than
    # 1e-5, so this tolerance separates rounding from a real difference.
    pair = means[(2, pkey, item)]
    return any(np.allclose(pair, means[(1, p, item)], rtol=0.0, atol=1e-9)
               for p in pkey.split("|"))


def measure(cells, means: dict, human: dict, gate: float):
    """(stems, model budgets, human budgets, copy flags, attrition) on `cells`.

    `means` is {(depth, profile_key, item): mean vector}; `human` maps the
    sorted key to the survey budget.
    """
    stems, bud, keys, att = headline_budgets(cells, *split(means), gate)
    hum = np.array([human[(canonical(k), i)] for k, i in keys], float)
    cop = np.array([is_copy(means, k, i) for k, i in keys], bool)
    return np.asarray(stems), bud, hum, cop, keys, att


def summarise(stems, bud, hum, cop, rng_of, n_boot) -> dict:
    keep = ~cop
    return {
        "n_cells": int(bud.size),
        "model_budget": stem_boot(stems, bud, rng_of("model"), n=n_boot,
                                  stat=np.median),
        "respondents_budget": stem_boot(stems, hum, rng_of("respondents"),
                                        n=n_boot, stat=np.median),
        "gap_respondents_minus_model": stem_boot(
            stems, hum - bud, rng_of("gap"), n=n_boot, stat=np.median),
        "copy_share": float(cop.mean()) if cop.size else None,
        "n_copies": int(cop.sum()),
        "model_budget_without_copies": stem_boot(
            stems[keep], bud[keep], rng_of("without_copies"), n=n_boot,
            stat=np.median),
    }


class SlugReplay(ArmReplay):
    """ArmReplay's loop on vectors handed in, not read through ARMS."""

    def __init__(self, cells, cgate, mv, pools):
        self.slug = self.label = self.cells_path = None
        self.cgate = float(cgate)
        self.pop0 = {i: v for (_k, i), v in mv[0].items()}
        self.d1, self.d2 = mv[1], mv[2]
        self.pool0, self.pool1, self.pool2 = pools
        self.cells = list(cells)
        self._all_cells = list(cells)
        self.hpop = self.h1 = self.h2 = None
        self.sides = ["model"]


def failure_tally(records) -> dict:
    """Rule 8: failure rate by dimension level, our parser and his."""
    parsers = {"ours": lambda r: not r["parse_ok"],
               "his": lambda r: r.get("authors_counts") is None}
    out = {}
    for name, failed in parsers.items():
        by_depth = collections.defaultdict(lambda: [0, 0])
        levels = {d: collections.defaultdict(lambda: [0, 0])
                  for d in ("depth1", "depth2", "depth1_2")}
        reasons = collections.Counter()
        for r in records:
            f = failed(r)
            by_depth[r["depth"]][0] += f
            by_depth[r["depth"]][1] += 1
            if name == "ours" and f:
                reasons[r.get("failure_reason")] += 1
            if r["depth"] == 0:
                continue
            for dim, lv in r["dimensions"].items():
                for tag in (f"depth{r['depth']}", "depth1_2"):
                    levels[tag][(dim, lv)][0] += f
                    levels[tag][(dim, lv)][1] += 1
        tab = {"overall_by_depth": {f"depth{d}": {"rate": f / n, "n": n}
                                    for d, (f, n) in sorted(by_depth.items())}}
        for tag, cells in levels.items():
            dims = collections.defaultdict(dict)
            for (dim, lv), (f, n) in sorted(cells.items()):
                dims[dim][lv] = {"rate": f / n, "n": n}
            tab[tag] = {dim: {"levels": lv,
                              "spread": (max(v["rate"] for v in lv.values())
                                         - min(v["rate"] for v in lv.values()))}
                        for dim, lv in dims.items()}
        if name == "ours":
            tab["by_reason"] = dict(reasons)
        out[name] = tab
    return out


def placement(x: float, ci) -> str:
    return "inside" if ci[0] <= x <= ci[1] else ("above" if x > ci[1] else "below")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"results/pilot/{SCOPE}.json")
    ap.add_argument("--slug", default=DEFAULT_SLUG,
                    help="generation directory under results/gen/, e.g. "
                         "_dry/<slug> for the dry-backend copy")
    ap.add_argument("--draws", type=int, default=200)
    ap.add_argument("--n-boot", type=int, default=None,
                    help="default: configs/pilot.yaml analysis.n_boot")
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
    n_boot = args.n_boot or int(cfg["analysis"]["n_boot"])
    slug = args.slug

    records = load(slug)
    if len(records) != EXPECTED_RECORDS:
        print(f"REFUSING: {GEN / slug} holds {len(records):,} records, the "
              f"registered design is {EXPECTED_RECORDS:,}", file=sys.stderr)
        return 1
    basis = run_basis(GEN / slug)
    print(f"{slug}: {len(records):,} records, runs {basis}", flush=True)

    # ---------------------------------------------------------- survey side
    wv = load_wave(DATA_ROOT, WAVE)
    rows = build_pair_rows(wv, collinearity_gate=gate)
    survey = survey_cells(rows, gate)
    del rows

    # ------------------------------------------------- the model's full means
    mv = means_and_vars(slug)
    by_canon = {canonical(k): k for (k, _i) in mv[2]}
    gen_pairs = {canonical(r["profile_key"]) for r in records if r["depth"] == 2}
    full_means = {(0, "_pop", i): v[0] for (_k, i), v in mv[0].items()}
    full_means.update({(d, k, i): v[0] for d in (1, 2)
                       for (k, i), v in mv[d].items()})

    scored = [(ck, i) for (ck, i), s in survey.items()
              if s["k"] >= MIN_K_FOR_DECOMPOSITION]
    # Every scored K >= 4 cell in record key order; a pair whose depth-2 runs
    # all failed has no record key in mv and stays out, counted below.
    all_cells = [(by_canon[ck], i, i, survey[(ck, i)]["k"], np.nan, np.nan)
                 for ck, i in scored if ck in by_canon]
    survey_ok = [c for c in all_cells
                 if survey[(canonical(c[0]), c[1])]["budget"] is not None]
    human = {(canonical(c[0]), c[1]): survey[(canonical(c[0]), c[1])]["budget"]
             for c in survey_ok}
    _s, _b, full_keys, full_att = headline_budgets(
        survey_ok, *split(full_means), gate)
    keep = set(full_keys)
    headline = [c for c in survey_ok if (c[0], c[1]) in keep]
    funnel = {
        "scored_pair_cells_raw_n_ge_100": len(survey),
        "scored_profiles": len({ck for ck, _i in survey}),
        "generated_pair_profiles": len(gen_pairs),
        "scored_profiles_not_generated": len({ck for ck, _i in survey}
                                             - gen_pairs),
        "k_ge_4": len(scored),
        "k_ge_4_with_full_density_pair_mean": len(all_cells),
        "survey_identified": len(survey_ok),
        "headline_model_identified_at_full_density": len(headline),
        "full_density_attrition": full_att,
        "n_items_headline": len({c[1] for c in headline}),
    }
    print(f"funnel: {funnel['scored_pair_cells_raw_n_ge_100']:,} scored, "
          f"{funnel['k_ge_4']:,} K>=4, {len(survey_ok):,} survey-identified, "
          f"{len(headline):,} headline ({funnel['n_items_headline']} items)",
          flush=True)

    sv_stems = [c[1] for c in survey_ok]
    survey_all = stem_boot(
        sv_stems, [human[(canonical(c[0]), c[1])] for c in survey_ok],
        np.random.default_rng(derive_seed(seed, SCOPE, ARM, "survey_all")),
        n=n_boot, stat=np.median)

    def rng_for(*parts):
        return lambda q: np.random.default_rng(
            derive_seed(seed, SCOPE, ARM, *parts, q))

    def model_all(means, tag):
        st, bud, _k, att = headline_budgets(all_cells, *split(means), gate)
        return {"budget": stem_boot(st, bud, rng_for(tag, "all_scored")("model"),
                                    n=n_boot, stat=np.median),
                "attrition": att}

    # ------------------------------------------------- the replay, built once
    pools = tuple(noise_pool(slug, d) for d in (0, 1, 2))
    replay = SlugReplay(headline, gate, mv, pools)
    full_tables = (dict(replay.pop0), dict(replay.d1), dict(replay.d2))

    # ------------------------------------------------------------- full density
    st, bud, hum, cop, _k, att = measure(headline, full_means, human, gate)
    full = summarise(st, bud, hum, cop, rng_for("full"), n_boot)
    full["attrition"] = att
    full["all_scored_cells"] = model_all(full_means, "full")
    full["planted"] = planted_at(replay, full_tables, None, None, None, seed,
                                 rng_for("full", "planted"), n_boot)
    print(f"full: model {full['model_budget']['point']:.4f}, respondents "
          f"{full['respondents_budget']['point']:.4f}, copy "
          f"{full['copy_share']:.3f}, planted one "
          f"{full['planted']['one_feature']['point']:.4f} two "
          f"{full['planted']['two_feature']['point']:.4f}", flush=True)

    # ---------------------------------------------------------- one generation
    cand = {(c[0], c[1]) for c in all_cells}
    byrun = run_tables(slug, [(k, i) + (None,) * 4 for k, i in cand])
    lead_runs = {**leading_runs(byrun, (0, 1), 1),
                 **leading_runs(byrun, (2,), 1)}
    lead_means = {k: v.mean(axis=0) for k, v in lead_runs.items()}
    st, bud, hum, cop, lead_keys, att = measure(headline, lead_means, human, gate)
    one = {"leading_run0": summarise(st, bud, hum, cop, rng_for("one", "run0"),
                                     n_boot)}
    one["leading_run0"]["attrition"] = att
    one["leading_run0"]["all_scored_cells"] = model_all(lead_means, "one_run0")

    tables = {k: np.array([runs[i] for i in sorted(runs)])
              for k, runs in byrun.items()}
    g01, g2 = group(tables, (0, 1)), group(tables, (2,))
    per = collections.defaultdict(list)
    for i in range(args.draws):
        m = subset_means(g01, 1, np.random.default_rng(
            derive_seed(seed, SCOPE, ARM, "tracers", "R=1", str(i))))
        m.update(subset_means(g2, 1, np.random.default_rng(
            derive_seed(seed, SCOPE, ARM, "pairs", "Rp=1", str(i)))))
        _st, b, h, c, _k, a = measure(headline, m, human, gate)
        per["model_budget"].append(float(np.median(b)))
        per["gap_respondents_minus_model"].append(float(np.median(h - b)))
        per["identified"].append(a["identified"])
        per["copy_share"].append(float(c.mean()))
        per["model_budget_without_copies"].append(float(np.median(b[~c])))
    one["random_draws"] = {k: pct(v) for k, v in per.items()}
    one["random_draws"]["model_budget_per_draw"] = per["model_budget"]

    one["planted"] = {
        "run0_identified_cells": planted_at(
            replay, full_tables, lead_keys, 1, 1, seed,
            rng_for("one", "planted", "run0_identified_cells"), n_boot),
        "all_headline_cells": planted_at(
            replay, full_tables, None, 1, 1, seed,
            rng_for("one", "planted", "all_headline_cells"), n_boot),
    }
    p1 = one["planted"]["run0_identified_cells"]
    print(f"one generation: run0 model {one['leading_run0']['model_budget']['point']:.4f}"
          f", draws median {one['random_draws']['model_budget']['median']:.4f}, "
          f"copy {one['leading_run0']['copy_share']:.3f}, planted one "
          f"{p1['one_feature']['point']:.4f} two "
          f"{p1['two_feature']['point']:.4f}", flush=True)

    # ---------------------------------------------------------- the reading
    def reading(planted, observed):
        o, t = planted["one_feature"], planted["two_feature"]
        return {"planted_intervals_disjoint": bool(o["ci"][1] < t["ci"][0]
                                                   or t["ci"][1] < o["ci"][0]),
                "observed_vs_one_feature": placement(observed, o["ci"]),
                "observed": observed}

    out = {
        "_preregistered": PREREG, "_seed": seed, "_scope": SCOPE, "_arm": ARM,
        "_slug": slug, "_run_basis": basis, "_n_records": len(records),
        "_wave": f"W{WAVE}",
        "_design": {
            "cells": ("his scored pair cells (atp.build_pair_rows, raw n >= "
                      f"{MIN_CELL_N}), K >= {MIN_K_FOR_DECOMPOSITION} counting "
                      "Refused, decompose_with_residual at the collinearity "
                      "gate on both sides; headline = survey-identified and "
                      "model-identified at full density; join on the sorted "
                      "profile key"),
            "collinearity_gate": gate, "n_boot": n_boot, "draws": args.draws,
            "reps": REPS, "variant": VARIANT,
            "baselines": ("model: the depth-0 'Average American' profile; "
                          "survey: the W26 population distribution"),
            "full_density": ("every parsed run; a cell with fewer than two "
                             "parsed runs is dropped (means_and_vars)"),
            "one_generation": ("run index 0 at every depth; random draws as "
                               "run_density_calibration.subset_means, streams "
                               "derive_seed(seed, 'us_planting', ARM, "
                               "'tracers'|'pairs', 'R=1'|'Rp=1', draw)"),
            "planted": ("run_density_calibration.planted_at: shared baseline, "
                        "_replay_rng(config seed) per truth, stem_boot of the "
                        "median alpha + beta; full = each cell's own run "
                        "counts; one generation = pin_run_counts(1, 1, 1)"),
            "copy": ("pair vector averaged over the pair runs used equals a "
                     "single's vector averaged over the runs used, exactly"),
            "intervals": "stem_boot, stem = ATP item key (rule 4)",
        },
        "funnel": funnel,
        "respondents_all_survey_identified_cells": survey_all,
        "full_density": full,
        "one_generation": one,
        "reading": {
            "_rule": ("descriptive (D, sized): whether the planted readings "
                      "separate at one generation, the copy share there, the "
                      "observed budget at both densities; no correction "
                      "claimed at one generation"),
            "one_generation": reading(p1, one["leading_run0"]["model_budget"]["point"]),
            "full_density": reading(full["planted"],
                                    full["model_budget"]["point"]),
        },
        "rule8_failures": failure_tally(records),
    }
    out["_runtime_seconds"] = time.time() - t0
    out_path.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"wrote {out_path} ({out['_runtime_seconds']:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
