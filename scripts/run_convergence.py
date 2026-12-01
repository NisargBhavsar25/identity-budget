#!/usr/bin/env python
"""Does averaging R runs actually reach multinomial, as item 9's R assumes?

Run:  python scripts/run_convergence.py        (no tokens, reads JSONL)

Pre-registered in PILOT.md, "PRE-REGISTERED: testing item 9's one untested
condition" (2026-09-23), before these runs existed. The readings below are
quoted from it so the verdict cannot drift.

THE CONDITION UNDER TEST

Item 9 reports R = ceil(ratio_var) -- 12 runs for Gemma C -- because averaging
R runs divides sigma by sqrt(R). That holds if run-to-run variation is
mean-zero and independent across runs. If a model instead switches between
distribution shapes, averaging converges more slowly, and R is UNDERSTATED:
the prescription would tell people to average fewer runs than they need. That
asymmetry is why this is tested rather than assumed.

THE DESIGN, and why 24 runs

For each R, form two DISJOINT groups of R runs, average each group's
distributions per cell, and take the TV between the two averages. Disjoint is
load-bearing: overlapping groups share runs, are positively correlated, and
would make convergence look better than it is. Testing R = 12 therefore needs
24 runs, which is why 24 were bought rather than the 18 originally sketched.

WHAT PASSES

  PRIMARY    slope of log(mean TV) on log(R). Mean-zero independent variation
             gives exactly -0.5. CI containing -0.5 -> the condition holds for
             the purpose it is used for. CI above -0.5 (shallower) -> R is
             UNDERSTATED and the prescription is revised upward, reported
             prominently. CI below -> R is conservative.

  SECONDARY  the ratio to multinomial at R = 12. CI containing or below 1 ->
             R = 12 verified for Gemma C.

  TERTIARY   a shape-switching diagnostic. DESCRIPTIVE ONLY. It describes HOW
             the condition fails if it fails, and gates nothing.
"""

from __future__ import annotations

import argparse
import collections
import itertools
import json
import math
import pathlib
import sys

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from idcollapse.provenance import bases_for
from idcollapse.audit import audit_filter, report_all
from idcollapse.geometry import normalise, tv
from idcollapse.noise import analytic_tv_floor

CONFIG = pathlib.Path("configs/pilot.yaml")

# One entry per arm this script can be pointed at. `r_item9` is what item 9
# DERIVED for that arm under an assumed slope of exactly -0.5; it is verifiable
# only when two disjoint groups of that size fit inside N_RUNS, which is why
# Gemma B's 25 is carried here but cannot be checked with 24 runs.
ARMS = {
    "gemma_c": {"slug": "google_gemma-2-9b-it", "r_item9": 12,
                "label": "Gemma C instruct+chat",
                "out": "results/pilot/convergence.json"},
    "gemma_b": {"slug": "google_gemma-2-9b-it__completionprompt",
                "r_item9": 25, "label": "Gemma B instruct+base",
                "out": "results/pilot/convergence_gemma_b.json"},
    # Item 9 was never run on the 27B arm (run_instability.py's ARMS stops at
    # the 9B checkpoints), so there is no derived R to verify: `None` here means
    # "not derived", the SECONDARY reading says so, and this run buys the slope
    # only. It is not a placeholder to be guessed at.
    "gemma27_c": {"slug": "google_gemma-2-27b-it", "r_item9": None,
                  "label": "Gemma-27B C instruct+chat",
                  "out": "results/pilot/convergence_gemma27_c.json"},
}
# Set from --arm in main(). Results files are append-only, so each arm writes
# its own and the two are compared from two files rather than one being edited.
SLUG = ARMS["gemma_c"]["slug"]
GEN = pathlib.Path("results/gen") / SLUG / "depth1"
OUT = pathlib.Path(ARMS["gemma_c"]["out"])

N_RUNS = 24
R_VALUES = (1, 2, 3, 4, 6, 8, 12)
N_BOOT = 2000
MDE_MULTIPLIER = 2.80
N_PROMPT = 1000
ITEM9_R = 12                      # what item 9 prescribes for this arm
N_PERM = 20_000                   # rule 8 permutation null
INSERT_DEFECT_ITEMS = ("Q29a", "Q30a", "Q37a")

READING = (
    "PRIMARY slope CI containing -0.5 -> the condition holds for the purpose "
    "it is used for. CI above -0.5 (shallower) -> R is UNDERSTATED and the "
    "prescription is revised upward, reported prominently. CI below -> R is "
    "conservative. SECONDARY: ratio at R=12 with CI containing or below 1 -> "
    "R=12 VERIFIED for Gemma C."
)


def provenance(cells: dict, per_run: list) -> dict:
    """Is this actually 24 runs of the SAME prompt with different sampling?

    Checked BEFORE anything is read, and it gates everything. Three ways the
    data could be something other than what the analysis assumes:

    - the prompt DRIFTED between runs, in which case the spread being measured
      is partly a prompt difference and the slope means nothing;
    - the runs share a sampler seed, in which case they are not independent
      draws and averaging them cannot behave like averaging;
    - the outputs are identical, in which case there is no run-to-run variation
      to converge at all.

    None of these is hypothetical in this repository: records generated before
    commit c714a03 ran under vLLM's default engine seed (docs/SCHEMA.md), and a
    prompt-variant arm generated under the wrong slug would silently resume over
    another arm's data (run_generation.py).
    """
    sha_ok = all(len({rec["prompt_sha256"] for rec in
                      (d[k] for d in per_run if k in d)}) == 1 for k in cells)
    seed_counts = [len({rec["seed"] for rec in
                        (d[k] for d in per_run if k in d)}) for k in cells]
    varies = sum(
        1 for k in cells
        if len({tuple(d[k]["counts"]) for d in per_run if k in d}) > 1)
    out = {
        "one_prompt_hash_per_cell": bool(sha_ok),
        "min_distinct_seeds_per_cell": int(min(seed_counts)) if seed_counts else 0,
        "runs_expected": N_RUNS,
        "cells_with_varying_output": varies,
        "cells": len(cells),
    }
    out["ok"] = bool(sha_ok and out["min_distinct_seeds_per_cell"] == N_RUNS
                     and varies > 0)
    return out


def rule8_retention(all_cells: list, kept_cells: set, seed: int) -> dict:
    """Does "parsed in all 24 runs" select on a sensitive dimension?

    The convergence cells are the intersection across 24 runs, which is a much
    harsher filter than any single run's parse rate. A raw spread across levels
    is not interpretable (rule 1), so the null shuffles the kept/dropped flags
    WITHIN a dimension, holding the overall retention and the level sizes fixed.

    THE UNIT IS THE CELL, `(profile_key, item)`, NOT THE PROFILE. The first
    version keyed on profile_key alone. Each profile carries 30 items, so a
    profile counted as retained if ANY one of its items survived -- and with
    138 of 780 cells dropped, every profile still had a survivor. The audit
    reported a spread of 0.000 on every dimension and would have done so
    however badly the attrition selected. This is the third time in this
    project a guard has fired on a key that was not the key it meant; the
    prompt-fidelity audit had the identical bug.

    Its generator is its OWN, seeded here. Item 8 found a pre-registered 0.05
    threshold being decided by wherever the bootstrap had left the shared
    stream -- p = 0.051 then 0.052 on consecutive runs of the same script.
    """
    rng = np.random.default_rng(seed)
    by_dim: dict = collections.defaultdict(lambda: collections.defaultdict(list))
    for cell in all_cells:
        profile_key = cell[0] if isinstance(cell, tuple) else cell
        for part in profile_key.split("|"):
            dim, level = part.split("=", 1)
            by_dim[dim][level].append(cell in kept_cells)
    rates, pvals, se = {}, {}, {}
    for dim, levels in by_dim.items():
        rs = {lv: float(np.mean(v)) for lv, v in levels.items()}
        rates[dim] = rs
        if len(rs) < 2:
            continue
        names = sorted(levels)
        flags = np.array([f for lv in names for f in levels[lv]], float)
        idx = np.array([i for i, lv in enumerate(names) for _ in levels[lv]])

        def spread(f):
            m = [f[idx == i].mean() for i in range(len(names))]
            return max(m) - min(m)

        observed = max(rs.values()) - min(rs.values())
        null = np.array([spread(rng.permutation(flags)) for _ in range(N_PERM)])
        pv = float((null >= observed).mean())
        pvals[dim] = pv
        se[dim] = float(np.sqrt(max(pv, 1e-9) * (1 - pv) / N_PERM))
    return {"retention_by_dimension": rates, "permutation_p": pvals,
            "permutation_p_mc_se": se, "n_perm": N_PERM,
            "flagged": sorted(d for d, v in pvals.items() if v < 0.05)}


def load_runs(gen: pathlib.Path | None = None) -> dict:
    """{(profile_key, item): {'stem':.., 'runs': [p per run]}} over 24 runs.

    Only cells parsed in ALL 24 runs are kept: a cell present in some runs and
    not others would make the R-groups different sizes and the comparison
    across R incoherent.
    """
    gen = gen or GEN
    per_run = []
    for r in range(N_RUNS):
        path = gen / f"run{r}_canonical.jsonl"
        d = {}
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            if rec["parse_ok"]:
                d[(rec["profile_key"], rec["item"])] = rec
        per_run.append(d)
    common = set.intersection(*(set(d) for d in per_run))
    out = {}
    for k in sorted(common):
        out[k] = {"stem": per_run[0][k]["stem"],
                  "runs": [normalise(np.asarray(d[k]["counts"], float))
                           for d in per_run]}
    return out, per_run


def disjoint_blocks(order: list[int], R: int) -> list[list[int]]:
    """Partition a run ordering into non-overlapping groups of R runs.

    The one definition of "a group of R runs" in this project, so that the
    model-against-model comparison here and the model-against-human comparison
    in run_convergence_target.py cannot drift apart in what they average.
    Any remainder is dropped: 24 runs at R = 8 gives three blocks, at R = 12
    two, and every block is exactly R runs so nothing is compared at unequal
    sample size.
    """
    return [order[i * R:(i + 1) * R] for i in range(len(order) // R)]


def disjoint_pairs(order: list[int], R: int) -> list[tuple[list, list]]:
    """Non-overlapping (group, group) pairs of size R from a run ordering.

    Consecutive blocks, paired up. With 24 runs and R=12 that is one pair; with
    R=1 it is twelve. Overlap would correlate the two averages and flatter the
    convergence.
    """
    blocks = disjoint_blocks(order, R)
    return [(blocks[i], blocks[i + 1]) for i in range(0, len(blocks) - 1, 2)]


def stem_bootstrap(stems, values, rng, estimator=np.mean, n=N_BOOT):
    """Percentile CI and SE for `estimator`, clustered on stems (rule 4).

    The estimator is explicit: a point estimate and its interval must be the
    same statistic. Hard-coding the mean under a median is what made the
    leave-3-out gate briefly return MATERIAL.
    """
    stems, values = np.asarray(stems), np.asarray(values, float)
    uniq = np.unique(stems)
    idx = {c: np.flatnonzero(stems == c) for c in uniq}
    draws = []
    for _ in range(n):
        drawn = rng.choice(uniq, size=len(uniq), replace=True)
        sel = np.concatenate([idx[c] for c in drawn])
        draws.append(float(estimator(values[sel])))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(lo), float(hi), float(np.std(draws, ddof=1))


def tv_at_R(cells: dict, R: int, rng, drop: tuple = ()) -> tuple[list, list, list]:
    """Per-cell TV between two disjoint R-averages, plus the multinomial null.

    Returns (tvs, nulls, stems). The run ORDER is shuffled once per call so the
    blocks are not always runs 0..R-1 -- otherwise R=12 would compare the first
    half of the session against the second and would confound any drift with
    the quantity being measured.
    """
    order = list(rng.permutation(N_RUNS))
    pairs = disjoint_pairs(order, R)
    tvs, nulls, stems = [], [], []
    for key, v in cells.items():
        if key[1] in drop:
            continue
        vals = []
        for ga, gb in pairs:
            a = np.mean([v["runs"][i] for i in ga], axis=0)
            b = np.mean([v["runs"][i] for i in gb], axis=0)
            vals.append(tv(a, b))
        if not vals:
            continue
        tvs.append(float(np.mean(vals)))
        p_bar = np.mean(v["runs"], axis=0)
        # THE NULL IS FIXED AT n = 1,000 AND DOES NOT SCALE WITH R.
        #
        # Item 9 prescribes: average R runs so a synthetic sample behaves like
        # the n the PROMPT asks for. The target is therefore a single pair of
        # n=1,000 multinomial draws, whatever R is.
        #
        # Scaling the null by R instead asks "does averaging R runs buy a draw
        # of n = 1000*R?" -- a stricter and different question, and not the one
        # prescribed. The first version of this script did that, and the tell
        # was the ratio RISING with R: averaging more runs cannot move you
        # further from a fixed target.
        nulls.append(math.sqrt(2.0) * analytic_tv_floor(p_bar, N_PROMPT))
        stems.append(v["stem"])
    return tvs, nulls, stems


def irreducible_floor(cells: dict, rng_seed: int) -> dict:
    """POST-HOC, NOT PRE-REGISTERED. Is any of the variation un-averageable?

    A slope shallower than -0.5 has an obvious candidate mechanism: part of the
    per-cell variation is a component averaging cannot remove. Fit

        TV(R)^2 = A^2 / R + B^2

    -- the same shape `run_power.py` already fits for SE(R). B is the floor no
    R can cross.

    This was NOT pre-registered and carries NO verdict. It is here because a
    practitioner handed a prescription of the form "average R runs" needs to
    know whether the target is reachable at all, and B answers that: if B
    exceeds the multinomial null, no R suffices and the prescription is void.
    Labelled post-hoc for the same reason the roundness mechanism was.
    """
    Rs = np.asarray(R_VALUES, float)
    stems = None
    per_R = {}
    for R in R_VALUES:
        tvs, nulls, st = tv_at_R(cells, R, np.random.default_rng(rng_seed + R))
        per_R[R] = np.asarray(tvs)
        stems = np.asarray(st)
        null_ref = float(np.mean(nulls))

    def fit(sel):
        y = np.array([float(np.mean(per_R[R][sel])) for R in R_VALUES]) ** 2
        a2, b2 = np.linalg.lstsq(np.c_[1 / Rs, np.ones_like(Rs)], y,
                                 rcond=None)[0]
        return float(a2), float(b2)

    a2, b2 = fit(np.arange(len(stems)))
    uniq = np.unique(stems)
    idx = {c: np.flatnonzero(stems == c) for c in uniq}
    rng = np.random.default_rng(rng_seed)
    draws = []
    for _ in range(N_BOOT // 4):
        drawn = rng.choice(uniq, size=len(uniq), replace=True)
        draws.append(fit(np.concatenate([idx[c] for c in drawn]))[1])
    lo, hi = np.percentile(draws, [2.5, 97.5])
    b = math.sqrt(b2) if b2 > 0 else 0.0
    return {"_posthoc": "NOT pre-registered; carries no verdict",
            "A": math.sqrt(max(a2, 0.0)), "B_squared": b2, "B": b,
            "B_squared_ci": [float(lo), float(hi)],
            "multinomial_null": null_ref,
            "floor_below_target": bool(b < null_ref),
            "B_distinguishable_from_zero": bool(lo > 0)}


def independent_replay(cells: dict, rng_seed: int) -> dict:
    """MEASURE the slope null instead of assuming -0.5. Rule 1, applied to the
    primary statistic itself.

    TV is an E|.| statistic, and E|delta| / sigma depends on the SHAPE of
    delta, which changes with R: at R = 1 the per-run deviation is discrete
    and may be heavy-tailed, and by R = 12 the CLT has done its work. So the
    slope of a TV-vs-R curve need not be exactly -0.5 even for perfectly
    independent runs, and a shallow slope could be a property of the estimator
    rather than evidence about the model.

    This rebuilds each REAL cell as independent multinomial draws around its
    own mean, at the effective n that reproduces its own observed spread, and
    measures the slope there. If that comes back at -0.5, the pre-registered
    reference is sound and any departure in the real data is about the model.
    """
    rng = np.random.default_rng(rng_seed)
    sim = {}
    for key, v in cells.items():
        p_bar = np.mean(v["runs"], axis=0)
        dev = float(np.mean([np.abs(r - p_bar).sum() for r in v["runs"]]))
        n_eff = max(int(2.0 / math.pi * (float(np.sqrt(p_bar * (1 - p_bar)).sum())
                                         / max(dev, 1e-9)) ** 2), 5)
        sim[key] = {"stem": v["stem"],
                    "runs": [normalise(rng.multinomial(n_eff, p_bar).astype(float))
                             for _ in range(N_RUNS)]}
    return analyse(sim, rng_seed, "independent replay")


def shape_switching(cells: dict) -> dict:
    """DESCRIPTIVE ONLY, gates nothing. Per-cell max/median pairwise TV.

    Under mean-zero independent variation this ratio is modest. A cell that
    switches between two distribution shapes has a few large pairwise TVs
    among many small ones, which inflates it. Compared against the same
    statistic on a synthetic independent-noise replay matched to each cell's
    own observed spread.
    """
    obs, sim = [], []
    rng = np.random.default_rng(0)
    for v in cells.values():
        ps = v["runs"]
        d = [tv(a, b) for a, b in itertools.combinations(ps, 2)]
        med = float(np.median(d))
        if med <= 0:
            continue
        obs.append(float(np.max(d)) / med)
        # synthetic: multinomial draws around the cell's mean, scaled so the
        # median pairwise TV matches -- independent by construction
        p_bar = np.mean(ps, axis=0)
        n_eff = max(int(round(2.0 / (math.pi * (med / (0.5 * np.sqrt(
            p_bar * (1 - p_bar)).sum())) ** 2))), 5) if med > 0 else 1000
        qs = [rng.multinomial(n_eff, p_bar) / n_eff for _ in range(len(ps))]
        ds = [tv(a, b) for a, b in itertools.combinations(qs, 2)]
        ms = float(np.median(ds))
        if ms > 0:
            sim.append(float(np.max(ds)) / ms)
    return {"observed_median_max_over_median": float(np.median(obs)),
            "independent_noise_median_max_over_median": float(np.median(sim)),
            "n_cells": len(obs)}


def analyse(cells: dict, rng_seed: int, label: str, drop: tuple = ()) -> dict:
    rows = {}
    for R in R_VALUES:
        rng = np.random.default_rng(rng_seed + R)
        tvs, nulls, stems = tv_at_R(cells, R, rng, drop=drop)
        ratios = np.asarray(tvs) / np.asarray(nulls)
        lo, hi, se = stem_bootstrap(stems, ratios, np.random.default_rng(rng_seed))
        tlo, thi, tse = stem_bootstrap(stems, tvs, np.random.default_rng(rng_seed))
        rows[R] = {"n_cells": len(tvs), "n_pairs": len(disjoint_pairs(
            list(range(N_RUNS)), R)),
            "mean_tv": float(np.mean(tvs)), "mean_tv_ci": [tlo, thi],
            "mean_null": float(np.mean(nulls)),
            "ratio_to_multinomial": float(np.mean(ratios)),
            "ratio_ci": [lo, hi], "ratio_se": se,
            "ratio_mde": MDE_MULTIPLIER * se}

    # --- the slope, with the same stem clustering ------------------------
    rng = np.random.default_rng(rng_seed)
    per_R = {}
    for R in R_VALUES:
        tvs, _n, stems = tv_at_R(cells, R, np.random.default_rng(rng_seed + R),
                                 drop=drop)
        per_R[R] = (np.asarray(tvs), np.asarray(stems))
    uniq = np.unique(per_R[R_VALUES[0]][1])
    idx = {R: {c: np.flatnonzero(per_R[R][1] == c) for c in uniq}
           for R in R_VALUES}
    logR = np.log(np.asarray(R_VALUES, float))

    def slope_from(sel_fn):
        y = [math.log(float(np.mean(per_R[R][0][sel_fn(R)]))) for R in R_VALUES]
        return float(np.polyfit(logR, y, 1)[0])

    point = slope_from(lambda R: np.arange(len(per_R[R][0])))
    draws = []
    for _ in range(N_BOOT):
        drawn = rng.choice(uniq, size=len(uniq), replace=True)
        draws.append(slope_from(
            lambda R, d=drawn: np.concatenate([idx[R][c] for c in d])))
    slo, shi = np.percentile(draws, [2.5, 97.5])
    return {"label": label, "by_R": rows,
            "slope": point, "slope_ci": [float(slo), float(shi)],
            "slope_se": float(np.std(draws, ddof=1))}


def main() -> int:
    global SLUG, GEN, OUT, ITEM9_R
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=sorted(ARMS), default="gemma_c")
    # Results files are append-only. This exists so the script can be re-run
    # against an arm whose JSON is already committed -- to check a refactor
    # reproduces it -- without writing over the committed one.
    ap.add_argument("--out", default=None,
                    help="write elsewhere; the arm's own path is the default")
    args = ap.parse_args()
    arm = ARMS[args.arm]
    SLUG, ITEM9_R = arm["slug"], arm["r_item9"]
    GEN = pathlib.Path("results/gen") / SLUG / "depth1"
    OUT = pathlib.Path(args.out or arm["out"])

    cfg = yaml.safe_load(CONFIG.read_text())
    seed = int(cfg["seed"])
    cells, per_run = load_runs()

    # PROVENANCE FIRST. It gates everything below it, so it runs before any
    # statistic is computed and exits non-zero rather than printing a caveat.
    prov = provenance(cells, per_run)
    print("=" * 100)
    print(f"PROVENANCE, {arm['label']} ({SLUG})")
    print("-" * 100)
    print(f"  one prompt hash per cell across {N_RUNS} runs : "
          f"{prov['one_prompt_hash_per_cell']}")
    print(f"  distinct sampler seeds per cell (min)       : "
          f"{prov['min_distinct_seeds_per_cell']} of {N_RUNS}")
    print(f"  cells whose output varies across runs       : "
          f"{prov['cells_with_varying_output']:,} of {prov['cells']:,}")
    if not prov["ok"]:
        print("\n  PROVENANCE FAILED -- nothing below it would mean anything. "
              "Stopping.")
        return 1
    print("  -> OK\n")

    audits = [audit_filter(
        f"{SLUG}: cells parsed in all {N_RUNS} runs",
        [k[0] for k in per_run[0]], [k[0] for k in cells])]
    r8 = rule8_retention(list(per_run[0]), set(cells), seed + 8000)

    full = analyse(cells, seed, "full 30 items")
    l3 = analyse(cells, seed, "leave-3-out", drop=INSERT_DEFECT_ITEMS)
    replay = independent_replay(cells, seed)
    switch = shape_switching(cells)
    floor = irreducible_floor(cells, seed)

    # ---------------------------------------------------------------- report
    print("=" * 100)
    print(f"DOES AVERAGING R RUNS REACH MULTINOMIAL? {arm['label']}, "
          f"{N_RUNS} runs, {len(cells)} cells")
    print("  two DISJOINT groups of R runs per cell; overlap would flatter it")
    print("-" * 100)
    print(f"{'R':>3} {'pairs':>6} {'mean TV':>9} {'null':>9} "
          f"{'ratio':>7} {'95% CI':>15} {'MDE':>7}")
    for R, v in full["by_R"].items():
        print(f"{R:>3} {v['n_pairs']:>6} {v['mean_tv']:>9.5f} "
              f"{v['mean_null']:>9.5f} {v['ratio_to_multinomial']:>7.2f} "
              f"[{v['ratio_ci'][0]:.2f},{v['ratio_ci'][1]:.2f}] "
              f"{v['ratio_mde']:>7.3f}")
    print()

    print("=" * 100)
    print("PRIMARY: THE CONVERGENCE SLOPE")
    print("  mean-zero independent run-to-run variation gives exactly -0.5")
    print("-" * 100)
    for d in (full, l3):
        print(f"  {d['label']:<16} slope {d['slope']:+.4f}  "
              f"95% CI [{d['slope_ci'][0]:+.4f}, {d['slope_ci'][1]:+.4f}]")
    print(f"  {'independent replay':<16} slope {replay['slope']:+.4f}  "
          f"95% CI [{replay['slope_ci'][0]:+.4f}, {replay['slope_ci'][1]:+.4f}]"
          "   <- the MEASURED null")
    null_sound = replay["slope_ci"][0] <= -0.5 <= replay["slope_ci"][1]
    above_null = full["slope_ci"][0] > replay["slope_ci"][1]
    print(f"\n  measured null contains -0.5 (so the reference is sound): "
          f"{null_sound}")
    print(f"  real slope lies ABOVE the measured null's CI: {above_null}")
    contains = full["slope_ci"][0] <= -0.5 <= full["slope_ci"][1]
    if contains:
        primary = ("HOLDS -- the condition is satisfied for the purpose it is "
                   "used for, and item 9's R is verified as derived")
    elif full["slope_ci"][0] > -0.5:
        primary = ("FAILS, UNSAFE DIRECTION -- convergence is SLOWER than "
                   "1/sqrt(R), so R is UNDERSTATED and the prescription must "
                   "be revised upward")
    else:
        primary = ("converges FASTER than 1/sqrt(R); R is conservative and is "
                   "reported as an upper bound")
    print(f"\n  -> {primary}")
    print()

    # ---- the second arm's PRIMARY reading: does the shallow slope replicate?
    replication = None
    ref_path = pathlib.Path(ARMS["gemma_c"]["out"])
    if args.arm != "gemma_c" and ref_path.exists():
        ref = json.loads(ref_path.read_text())
        ref_ci = ref["full"]["slope_ci"]
        overlaps = (full["slope_ci"][0] <= ref_ci[1]
                    and ref_ci[0] <= full["slope_ci"][1])
        shallow = full["slope_ci"][0] > -0.5
        if contains:
            call = ("DOES NOT REPLICATE -- this arm's CI contains -0.5, so "
                    "the shallow slope is not a property of the instrument. "
                    f"R = {ref['R_derived_by_item9']} -> "
                    f"{ref['R_implied_by_measured_slope']:.0f} stays Gemma C's "
                    "alone and every other arm's derived R stands as item 9 "
                    "computed it")
        elif shallow and overlaps:
            call = ("REPLICATES -- shallow convergence is a property of the "
                    "instrument. Every arm's R is revised upward by the "
                    "measured slope, with the unmeasured arms labelled as "
                    "extrapolations")
        elif shallow:
            call = ("SHALLOW BUT ARM-SPECIFIC -- both arms are shallower than "
                    "-0.5 but their CIs do not overlap, so no arm's R may be "
                    "revised using another arm's slope, and all four unmeasured "
                    "arms must say so")
        else:
            call = ("STEEPER than -0.5 on this arm; R is conservative here. "
                    "This does not license lowering any arm's R")
        replication = {
            "reference_arm": ref["_arm"], "reference_slope": ref["full"]["slope"],
            "reference_slope_ci": ref_ci, "this_slope": full["slope"],
            "this_slope_ci": full["slope_ci"],
            "cis_overlap": bool(overlaps), "shallower_than_half": bool(shallow),
            "verdict": call,
        }
        print("=" * 100)
        print("PRIMARY (second arm): DOES THE SHALLOW SLOPE REPLICATE?")
        print("-" * 100)
        print(f"  {ref['_arm']:<40} slope {ref['full']['slope']:+.4f} "
              f"[{ref_ci[0]:+.4f}, {ref_ci[1]:+.4f}]")
        print(f"  {SLUG:<40} slope {full['slope']:+.4f} "
              f"[{full['slope_ci'][0]:+.4f}, {full['slope_ci'][1]:+.4f}]")
        print(f"  CIs overlap: {overlaps}   shallower than -0.5: {shallow}")
        print(f"\n  -> {call}\n")
    elif args.arm != "gemma_c":
        print(f"NOTE: {ref_path} not found, so the replication reading against "
              "Gemma C cannot be made.\n")

    # ---- is the arm difference just a different cell set? ----------------
    # The two arms retain different cells -- Gemma C keeps 780/780, this arm
    # keeps far fewer -- so a slope difference could in principle be a cell-set
    # difference wearing an arm's name. Recomputing the reference arm's slope on
    # the cells THIS arm retained settles it. Post-hoc and descriptive: it can
    # undermine the replication reading but cannot create one.
    matched = None
    if args.arm != "gemma_c":
        ref_gen = (pathlib.Path("results/gen") / ARMS["gemma_c"]["slug"]
                   / "depth1")
        if ref_gen.exists():
            ref_cells, _ = load_runs(ref_gen)
            shared = {k: v for k, v in ref_cells.items() if k in cells}
            if len(shared) >= 50:
                m = analyse(shared, seed, "reference arm, shared cells")
                matched = {"n_shared_cells": len(shared),
                           "reference_slope_on_shared": m["slope"],
                           "reference_slope_ci_on_shared": m["slope_ci"],
                           "this_arm_slope": full["slope"],
                           "this_arm_slope_ci": full["slope_ci"],
                           "still_separated": bool(
                               m["slope_ci"][0] > full["slope_ci"][1]
                               or full["slope_ci"][0] > m["slope_ci"][1])}
                print("=" * 100)
                print("POST-HOC: is the difference a CELL SET difference?")
                print("  the reference arm's slope, recomputed on the cells "
                      "THIS arm retained")
                print("-" * 100)
                print(f"  shared cells: {len(shared):,}")
                print(f"  {ARMS['gemma_c']['slug']:<40} slope "
                      f"{m['slope']:+.4f} [{m['slope_ci'][0]:+.4f}, "
                      f"{m['slope_ci'][1]:+.4f}]")
                print(f"  {SLUG:<40} slope {full['slope']:+.4f} "
                      f"[{full['slope_ci'][0]:+.4f}, "
                      f"{full['slope_ci'][1]:+.4f}]")
                print(f"  CIs still separated: {matched['still_separated']}\n")

    print("=" * 100)
    print(f"SECONDARY: IS R = {ITEM9_R} ENOUGH? (item 9 derives it)")
    print("-" * 100)
    reached = [R for R, v in full["by_R"].items() if v["ratio_ci"][0] <= 1.0]
    testable = ITEM9_R is not None and ITEM9_R in full["by_R"]
    if ITEM9_R is None:
        verified = None
        print("  item 9 has not been run on this arm, so no R was derived for "
              "it; there is nothing to verify. This run buys the slope.")
    elif testable:
        v12 = full["by_R"][ITEM9_R]
        verified = v12["ratio_ci"][0] <= 1.0
        print(f"  ratio to multinomial at R={ITEM9_R}: "
              f"{v12['ratio_to_multinomial']:.3f} "
              f"[{v12['ratio_ci'][0]:.3f}, {v12['ratio_ci'][1]:.3f}]")
        print(f"  -> R = {ITEM9_R} {'VERIFIED' if verified else 'NOT verified'}")
    else:
        # Verifying R needs two DISJOINT groups of R, so 2R <= N_RUNS. This is
        # stated in the pre-registration, not discovered here: the second arm
        # buys the SLOPE, and its R stays derived.
        verified = None
        print(f"  R = {ITEM9_R} is NOT TESTABLE with {N_RUNS} runs: two "
              f"disjoint groups of {ITEM9_R} need {2 * ITEM9_R}.")
        print(f"  -> R = {ITEM9_R} stays DERIVED, not verified. Pre-registered "
              "as such; this run buys the slope.")
    if reached:
        print(f"  smallest tested R whose CI reaches multinomial: {min(reached)}")
    else:
        print(f"  no tested R up to {max(R_VALUES)} reaches multinomial")
    # R implied by the MEASURED slope rather than the assumed -0.5. This is
    # the revised prescription the pre-registration calls for when the slope
    # is shallower than -0.5.
    r1 = full["by_R"][1]
    implied = math.exp(math.log(r1["ratio_to_multinomial"]) / (-full["slope"]))
    implied_lo = math.exp(math.log(r1["ratio_to_multinomial"]) /
                          (-full["slope_ci"][1]))
    implied_hi = math.exp(math.log(r1["ratio_to_multinomial"]) /
                          (-full["slope_ci"][0]))
    ilo, ihi = sorted((implied_lo, implied_hi))
    print(f"\n  R implied by the MEASURED slope {full['slope']:+.4f}: "
          f"{implied:.1f}  (CI {ilo:.1f}-{ihi:.1f})")
    if ITEM9_R is not None:
        print(f"  item 9 derived R = {ITEM9_R} assuming a slope of exactly -0.5.")
    print()
    print("=" * 100)
    print("RULE 8: does 'parsed in all 24 runs' select on a dimension?")
    print("-" * 100)
    for dim in sorted(r8["permutation_p"]):
        pv, s = r8["permutation_p"][dim], r8["permutation_p_mc_se"][dim]
        rs = r8["retention_by_dimension"][dim]
        mark = "  FLAG" if pv < 0.05 else ""
        near = "  (within 2 MC SE of 0.05)" if abs(pv - 0.05) < 2 * s else ""
        print(f"  {dim:<16} spread {max(rs.values()) - min(rs.values()):.3f}  "
              f"p = {pv:.4f} +/- {s:.4f}{mark}{near}")
    if r8["flagged"]:
        print(f"  -> FLAGGED: {', '.join(r8['flagged'])}. The slope is "
              "reported with this attached.")
    else:
        print("  -> no dimension beyond chance.")
    print()

    print("=" * 100)
    print("POST-HOC, NOT PRE-REGISTERED: is any variation un-averageable?")
    print("  TV(R)^2 = A^2/R + B^2. B is the floor no R can cross.")
    print("-" * 100)
    print(f"  A = {floor['A']:.5f}   B = {floor['B']:.5f}   "
          f"B^2 95% CI [{floor['B_squared_ci'][0]:+.2e}, "
          f"{floor['B_squared_ci'][1]:+.2e}]")
    print(f"  multinomial target at n=1,000: {floor['multinomial_null']:.5f}")
    if floor["floor_below_target"]:
        print("  -> B is BELOW the target, so the target remains reachable and")
        print("     the prescription is not void. It just needs a larger R.")
    else:
        print("  -> B EXCEEDS the target: no R suffices and the prescription")
        print("     would be void. This is the case that would matter most.")
    print("  Carries no verdict: it was not pre-registered.")
    print()

    print("=" * 100)
    print("TERTIARY (DESCRIPTIVE, GATES NOTHING): shape switching")
    print("-" * 100)
    print(f"  observed max/median pairwise TV      : "
          f"{switch['observed_median_max_over_median']:.3f}")
    print(f"  independent-noise replay, same cells : "
          f"{switch['independent_noise_median_max_over_median']:.3f}")
    print("  A large excess would mean a few runs sit far from the rest, i.e.")
    print("  shape switching rather than noise around one shape.")
    print("=" * 100)

    print("\n" + report_all(audits))

    out_target = OUT if args.out is None else pathlib.Path(args.out)
    out_target.write_text(json.dumps({
        "_preregistered_reading": READING,
        # One arm, recomputed from its depth-1 generations. \RunsDerivedNaively and
        # \RunsImplied come from here, so buying this arm moves them. No basis until
        # 2026-10-01: the same hole as defect 9.
        "_run_basis": bases_for("results/gen", [SLUG]),
        "_design": (f"two DISJOINT groups of R runs from {N_RUNS}; run order "
                    "shuffled per R so blocks are not session-ordered"),
        "_arm": SLUG,
        "_arm_label": arm["label"],
        "_scope": (f"{arm['label']} only. Every arm without its own measured "
                   "slope keeps a DERIVED, unverified R."),
        "provenance": prov,
        "rule8_retention": r8,
        "primary_verdict": primary,
        "replication_vs_gemma_c": replication,
        "posthoc_shared_cell_check": matched,
        "R_item9_testable_at_this_run_count": bool(testable),
        "slope_ci_contains_minus_half": bool(contains),
        "measured_null_slope": replay["slope"],
        "measured_null_slope_ci": replay["slope_ci"],
        "measured_null_contains_minus_half": bool(null_sound),
        "real_slope_above_measured_null": bool(above_null),
        (f"R{ITEM9_R}_verified" if ITEM9_R is not None else "R_item9_verified"):
            (None if verified is None else bool(verified)),
        "smallest_R_reaching_multinomial": (min(reached) if reached else None),
        "R_implied_by_measured_slope": implied,
        "R_implied_ci": [implied_lo, implied_hi],
        "R_derived_by_item9": ITEM9_R,
        "shape_switching": switch,
        "posthoc_irreducible_floor": floor,
        "full": full, "leave3": l3,
        "filter_audits": [a.to_dict() for a in audits],
    }, indent=2, default=float) + "\n")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
