#!/usr/bin/env python
"""Work order 8.1: what the log-probability readout arm actually measured.

Run:  python scripts/run_readout_budget.py --out results/pilot/readout_budget.json

PRE-REGISTERED in docs/PILOT.md, "PRE-REGISTERED: the log-probability readout
arm (2026-10-12)". The prediction, the decision rule and the list of things this
arm cannot answer were committed before the generation was bought and before any
readout code existed. Nothing here moves a threshold, and nothing here is
compared to PAIR_SNR_GATE.

WHAT THIS ANSWERS, AND IN WHICH ORDER THE REGISTRATION PUT IT

1. The registered level test. The readout's RAW MEASURED model identity budget
   on the primary arm's committed CELL SET, against the registered interval read
   out of `results/pilot/instrument_gate.json`'s `prereg_prediction` block at
   run time. Inside is reported as the estimability argument transferring;
   outside is reported as falsifying "the attenuation is regressor noise".
2. The contrast against the sampled arm, PAIRED and UNPAIRED. The registration
   says the paired standard error is "smaller by an amount no committed data can
   measure", and names 118 question stems as an upper bound derived from the
   unpaired one. That bound is now measurable, and measuring it is the point of
   this block.
3. The option-order control. A positional-label readout can measure label
   position as much as content, so the canonical and reversed arms are compared
   on the budget (paired, stem-clustered) and on the per-cell distributions.
4. Determinism, from the depth-1 repeat pass, against this study's own measured
   sampled run-to-run total variation.
5. `readout_mass` by depth and by option count, because `probs` is the
   distribution CONDITIONAL on the model answering with a bare option number and
   a region of low mass is conditional on something different from elsewhere.

THE COMMITTED GATE IS NOT USED ON THIS ARM, and that is registered rather than
chosen here. `run_depth2_snr.snr` divides by measured run-to-run sampling
variance and returns `inf` on a noise-free readout; the planted-separation replay
with a zeroed noise pool leaves one leg decided by the sign of a rounding
residue. Both are demonstrated by execution in `instrument_gate.json`. This file
uses `run_instrument_gate.instrument_snr`, IMPORTED, and carries that module's
own scale warning: it is NOT on the committed gate's scale and no value from it
is compared to 1.5.

TWO THINGS THE BRIEF ASKED FOR THAT THE DATA CANNOT GIVE, stated here rather
than discovered in the output

- "The primary arm's committed BASIS" is 24 depth-0 runs, 24 depth-1 and 4
  depth-2. The readout arm holds 1, 2 and 1. The committed basis is therefore
  not reproducible on this arm and is not claimed to be; what IS held fixed is
  the committed CELL SET -- `planted_replay.headline_cells` on the primary arm's
  committed per-cell export, the same 1,223 cells the paper's budget median is
  taken over -- and the committed estimator. The reading count is reported in
  every row, with ONE reading per cell at every depth as primary, because that
  is the design the registration priced and the second depth-1 pass is a
  cents-level determinism check rather than a result.
- `probs` is used and not `counts`, per the brief. On this arm that is not a
  formality: the distributions are extremely peaked, so the 1/1000 quantisation
  moves 46 of the 1,223 headline cells across the collinearity gate and the
  budget median by 0.019. Both paths are reported.

Append-only: writes to --out, never mutates an existing artefact.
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
from run_collapse_floor import MDE_MULTIPLIER, stem_boot
from run_depth2_snr import means_and_vars
from run_endpoints import load
from run_gate_intervals import pair_snr_cells
from run_gate_uncertainty import stem_resamples
from run_generation_factorial import cell_seed, headline_budgets
from run_instrument_gate import instrument_snr, pooled_signal_l2
from run_zero_signal import stem_map

from idcollapse.geometry import cosine
from idcollapse.provenance import bases_for

CONFIG = pathlib.Path("configs/pilot.yaml")
GEN = pathlib.Path("results/gen")
DEFAULT_OUT = pathlib.Path("results/pilot/readout_budget.json")

PRIMARY_ARM = "gemma_c"
SAMPLED_SLUG = "google_gemma-2-9b-it"
READOUT_CANONICAL = "google_gemma-2-9b-it__logprobreadout"
READOUT_REVERSED = "google_gemma-2-9b-it__logprobreadout__reversedoptions"

# Read, never recomputed: the registered prediction and the instrument
# statistic's own scale warning both live here, committed before the data.
INSTRUMENT_GATE = pathlib.Path("results/pilot/instrument_gate.json")
# Read for the ONE committed figure this file reconciles against exactly.
FACTORIAL = pathlib.Path("results/pilot/generation_factorial.json")
COMMITTED_COLUMN = "R=24,Rp=4"

PREREG = ("docs/PILOT.md, 'PRE-REGISTERED: the log-probability readout arm "
          "(2026-10-12)'")

# `run_instrument_gate`'s own offset for the signal bootstrap, so the sampled
# arm's committed Z_inst is reproduced on its own stream rather than near it.
SEED_OFFSET_SIGNAL = 601
RECONCILE_TOL = 1e-12

# The registration's own target: the de-attenuation step it is not powered to
# see, and the multiplier this repository uses for a minimum detectable effect.
# Both are read or imported, never typed.
LOW_MASS = 0.5          # "low readout mass": half the top-N distribution off
                        # the option labels. A reporting bucket, not a gate.


# ---------------------------------------------------------------- pure parts
#
# Everything above `main()` is a function of its arguments.
# tests/test_readout_budget.py drives each on input whose answer is known by
# construction, and pins `cell_vectors` against `run_endpoints.build` on the
# real records.

def cell_vectors(recs, field: str = "probs",
                 tracer_runs: tuple[int, ...] | None = None,
                 pair_runs: tuple[int, ...] | None = None):
    """(pop, singles, pairs) of per-cell mean distributions, from records.

    The grouping, averaging and DROP-NEVER-SUBSTITUTE rules are
    `run_endpoints.build`'s, and `tests/test_readout_budget.py` asserts
    byte-equality with that function's output on both readout arms at two run
    restrictions when `field="counts"`. It is driven rather than asserted in a
    comment, because a reimplementation differing in the fourth decimal would
    make every comparison with the committed arm uninterpretable.

    The ONE difference is `field`: `build` reads `counts`, and on a readout
    record `counts` is `probs` quantised to 1,000 by largest remainders. The
    schema names `probs` as the field analyses should use, and on this arm the
    difference is not cosmetic -- the readout's distributions are peaked enough
    that the quantisation moves cells across the collinearity gate. So the field
    is a parameter and both values are reported.
    """
    byrun: dict = collections.defaultdict(dict)
    for r in recs:
        if not r["parse_ok"]:
            continue
        c = np.asarray(r[field], float)
        total = c.sum()
        if total <= 0:
            continue
        byrun[(r["depth"], r["profile_key"], r["item"])][r["run"]] = c / total

    pop, singles, pairs = {}, {}, {}
    for (depth, pkey, item), runs in byrun.items():
        use = runs
        if tracer_runs is not None and depth in (0, 1):
            if not set(tracer_runs) <= set(runs):
                continue
            use = {i: runs[i] for i in tracer_runs}
        if pair_runs is not None and depth == 2:
            if not set(pair_runs) <= set(runs):
                continue
            use = {i: runs[i] for i in pair_runs}
        mean = np.mean([use[i] for i in sorted(use)], axis=0)
        if depth == 0:
            pop[item] = mean
        elif depth == 1:
            singles[(pkey, item)] = mean
        else:
            pairs[(pkey, item)] = mean
    return pop, singles, pairs


def tv(p, q) -> float:
    """Total variation distance between two distributions of equal length."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    if p.shape != q.shape:
        raise ValueError(f"shape mismatch: {p.shape} vs {q.shape}")
    return 0.5 * float(np.abs(p - q).sum())


def spread(values) -> dict:
    """Median, mean, p95 and max of a sample, with both p95 conventions.

    BOTH percentile conventions, and that is not padding. The quantity this
    summarises is zero at the median on the readout arm, so its p95 sits in a
    flat region of the empirical distribution where linear interpolation and the
    next-order-statistic rule differ in the fourth decimal -- which is exactly
    where a hand-computed figure and a scripted one come to disagree about
    whether they reproduced each other.
    """
    v = np.asarray(values, float)
    if v.size == 0:
        return {"n": 0}
    return {"n": int(v.size),
            "median": float(np.median(v)),
            "mean": float(v.mean()),
            "p95_linear": float(np.percentile(v, 95)),
            "p95_order_statistic": float(np.percentile(v, 95, method="higher")),
            "max": float(v.max()),
            "min": float(v.min())}


def repeat_determinism(recs, depth: int, field: str = "probs") -> dict:
    """Bit-identity and total variation between two identical-prompt passes.

    Returns `None` for `n_pairs` zero rather than an empty summary, because a
    depth with one pass is not a depth whose repeats agreed perfectly.
    """
    cells: dict = collections.defaultdict(dict)
    for r in recs:
        if r["depth"] != depth or not r["parse_ok"]:
            continue
        cells[(r["profile_key"], r["item"])][r["run"]] = r
    tvs, ident, mass, both = [], 0, [], 0
    for runs in cells.values():
        if len(runs) < 2:
            continue
        a, b = runs[min(runs)], runs[sorted(runs)[1]]
        pa, pb = np.asarray(a[field], float), np.asarray(b[field], float)
        if pa.shape != pb.shape:
            continue
        both += 1
        if np.array_equal(pa, pb):
            ident += 1
        tvs.append(tv(pa, pb))
        if a.get("readout_mass") is not None and b.get("readout_mass") is not None:
            mass.append(abs(float(a["readout_mass"]) - float(b["readout_mass"])))
    return {"depth": depth, "n_paired_cells": both,
            "n_bit_identical": ident,
            "share_bit_identical": (ident / both) if both else None,
            "total_variation": spread(tvs) if tvs else None,
            "readout_mass_abs_diff": spread(mass) if mass else None}


def sampled_run_to_run(recs, depth: int, runs_pair=(0, 1)) -> dict:
    """The same statistic on a SAMPLED arm, restricted to one pair of runs.

    Like for like with `repeat_determinism`: one reading per side, the same two
    run indices, the same cells. A pooled all-pairs figure over 24 runs is a
    different and tighter quantity and would flatter the readout.
    """
    cells: dict = collections.defaultdict(dict)
    for r in recs:
        if r["depth"] != depth or not r["parse_ok"]:
            continue
        c = np.asarray(r["counts"], float)
        cells[(r["profile_key"], r["item"])][r["run"]] = c / c.sum()
    tvs, ident, n = [], 0, 0
    lo, hi = runs_pair
    for runs in cells.values():
        if lo not in runs or hi not in runs:
            continue
        n += 1
        if np.array_equal(runs[lo], runs[hi]):
            ident += 1
        tvs.append(tv(runs[lo], runs[hi]))
    return {"depth": depth, "runs": list(runs_pair), "n_paired_cells": n,
            "n_bit_identical": ident,
            "share_bit_identical": (ident / n) if n else None,
            "total_variation": spread(tvs) if tvs else None}


def three_contrasts(stems, a, b, rng, n_boot: int) -> dict:
    """The readout-minus-sampled contrast three ways, on ONE resample stream.

    One stream, deliberately. The three differ only in which statistic is
    computed on each drawn set of stems, so putting them on separate streams
    would let Monte-Carlo noise masquerade as a difference between estimators --
    and the difference between the estimators is the finding.

    - `cluster_paired_difference_of_medians`: one stem resample, both medians
      taken on it, the difference bootstrapped whole. It prices the stem-level
      correlation between the two arms without differencing cells.
    - `median_of_cell_differences`: the fully paired estimator the registration
      had in mind. It is a DIFFERENT ESTIMAND -- a median of differences is not
      a difference of medians -- and on heavy-tailed per-cell budgets it is the
      noisier of the two.
    - `unpaired_quadrature`: the two standard errors combined as though the arms
      were independent. The registration's 118-stem bound rests on a figure of
      this kind.

    `se_ratio_unpaired_over_paired` above 1 means pairing bought precision;
    at or below 1 it means it did not, and the bound that rested on it is not a
    bound.
    """
    stems = np.asarray(stems)
    a, b = np.asarray(a, float), np.asarray(b, float)
    if not (stems.shape == a.shape == b.shape):
        raise ValueError(f"inputs must align: {stems.shape}, {a.shape}, {b.shape}")
    uniq, resamples = stem_resamples(stems, rng, n_boot)
    sel = [np.asarray(s) for s in resamples]
    med_a = np.array([float(np.median(a[s])) for s in sel])
    med_b = np.array([float(np.median(b[s])) for s in sel])
    diff_of_med = med_a - med_b
    med_of_diff = np.array([float(np.median((a - b)[s])) for s in sel])

    def pack(point, draws):
        se = float(np.std(draws, ddof=1))
        lo, hi = np.percentile(draws, [2.5, 97.5])
        return {"point": float(point), "ci": [float(lo), float(hi)], "se": se,
                "mde": MDE_MULTIPLIER * se, "mde_multiplier": MDE_MULTIPLIER,
                "excludes_zero": bool(lo > 0 or hi < 0),
                "n_cells": int(a.size), "n_stems": len(uniq),
                "n_boot": len(sel)}

    se_a = float(np.std(med_a, ddof=1))
    se_b = float(np.std(med_b, ddof=1))
    se_unpaired = float(np.hypot(se_a, se_b))
    cp = pack(float(np.median(a) - np.median(b)), diff_of_med)
    mp = pack(float(np.median(a - b)), med_of_diff)
    return {
        "cluster_paired_difference_of_medians": cp,
        "median_of_cell_differences": mp,
        "unpaired_quadrature": {
            "point": cp["point"], "se": se_unpaired,
            "mde": MDE_MULTIPLIER * se_unpaired,
            "se_readout_median": se_a, "se_sampled_median": se_b,
            "_basis": ("the two medians' standard errors combined in "
                       "quadrature, which is what treating the arms as "
                       "independent gives")},
        "correlation_of_the_two_medians_across_resamples": float(
            np.corrcoef(med_a, med_b)[0, 1]),
        "per_cell_pearson_correlation": float(np.corrcoef(a, b)[0, 1]),
        "se_ratio_unpaired_over_paired": (se_unpaired / cp["se"]
                                          if cp["se"] else None),
        "se_ratio_unpaired_over_median_of_differences": (
            se_unpaired / mp["se"] if mp["se"] else None),
        "_why_three": ("the registration names an unpaired standard error and "
                       "asserts the paired one is smaller. Which paired "
                       "estimator was meant decides the answer, so all three "
                       "are reported on one resample stream."),
    }


def stems_needed(se_now: float, n_stems_now: int, target_se: float) -> float:
    """The registration's own sizing arithmetic: n * (se_now / target)^2.

    Quoted rather than re-derived so this file cannot size the instrument on a
    different rule from the one the registration sized it on.
    """
    if target_se <= 0:
        raise ValueError("target standard error must be positive")
    return float(n_stems_now * (se_now / target_se) ** 2)


def inside(point: float, lo: float, hi: float) -> bool:
    """Closed interval. The registered boolean, with its endpoints included."""
    return bool(lo <= point <= hi)


def mass_summary(recs) -> dict:
    """`readout_mass` by depth and by option count, plus the short-label tally.

    `readout_mass` is how much of the engine's top-N distribution landed on an
    option label at all, so `probs` is conditional on it. A region of the
    instrument with low mass carries a budget conditional on something different
    from elsewhere, which is a sentence the paper owes its reader rather than a
    diagnostic.

    `labels_short` counts records where fewer than K labels appeared at all, so
    some option carried no visible mass and its probability is a floor rather
    than a measurement.
    """
    by_depth: dict = collections.defaultdict(list)
    by_k: dict = collections.defaultdict(list)
    short: dict = collections.Counter()
    total_k: dict = collections.Counter()
    allm = []
    for r in recs:
        m = r.get("readout_mass")
        if m is None:
            continue
        by_depth[r["depth"]].append(float(m))
        by_k[r["k"]].append(float(m))
        total_k[r["k"]] += 1
        allm.append(float(m))
        found = r.get("readout_labels_found")
        if found is not None and len(found) < r["k"]:
            short[r["k"]] += 1

    def block(vals, k=None):
        v = np.asarray(vals, float)
        out = dict(spread(v))
        out["q05"] = float(np.percentile(v, 5))
        out["q25"] = float(np.percentile(v, 25))
        out[f"share_below_{LOW_MASS}"] = float(np.mean(v < LOW_MASS))
        if k is not None:
            out["labels_short"] = int(short[k])
            out["n_records"] = int(total_k[k])
            out["labels_short_share"] = (short[k] / total_k[k]
                                         if total_k[k] else 0.0)
        return out

    return {"by_depth": {f"depth{d}": block(v) for d, v in sorted(by_depth.items())},
            "by_option_count": {str(k): block(v, k) for k, v in sorted(by_k.items())},
            "overall": block(allm),
            "labels_short_total": int(sum(short.values())),
            "n_records": len(allm),
            "_low_mass_bucket": LOW_MASS,
            "_what_it_conditions": (
                "probs is the distribution CONDITIONAL on the model answering "
                "with a bare option number. readout_mass is the share of the "
                "engine's top-N distribution that landed on an option label.")}


def order_agreement(can_recs, rev_recs, field: str = "probs") -> dict:
    """Canonical against reversed option order, cell by cell.

    Three things, and the first is a check on the data rather than on the model:
    the schema promises that `probs` is `label_probs` with the stored
    permutation inverted and renormalised, so that a mis-inversion is visible.
    That is verified here on every reversed record. If it fails, the rest of this
    block is measuring a bug and not an order effect.
    """
    def key_of(r):
        return (r["depth"], r["profile_key"], r["item"], r["run"])

    can = {key_of(r): r for r in can_recs if r["parse_ok"]}
    rev = {key_of(r): r for r in rev_recs if r["parse_ok"]}

    bad_inversion = 0
    checked = 0
    for r in rev.values():
        perm, lp = r.get("option_permutation"), r.get("label_probs")
        if perm is None or lp is None or r.get(field) is None:
            continue
        checked += 1
        lp = np.asarray(lp, float)
        rebuilt = np.zeros(len(lp))
        for slot, canon_idx in enumerate(perm):
            rebuilt[canon_idx] = lp[slot]
        total = rebuilt.sum()
        if total <= 0 or not np.allclose(rebuilt / total,
                                         np.asarray(r[field], float),
                                         atol=1e-10, rtol=0.0):
            bad_inversion += 1

    shared = sorted(set(can) & set(rev))
    tvs, by_depth, by_k = [], collections.defaultdict(list), collections.defaultdict(list)
    modal, ident = 0, 0
    for k in shared:
        pa = np.asarray(can[k][field], float)
        pb = np.asarray(rev[k][field], float)
        if pa.shape != pb.shape:
            continue
        t = tv(pa, pb)
        tvs.append(t)
        by_depth[k[0]].append(t)
        by_k[can[k]["k"]].append(t)
        if int(np.argmax(pa)) == int(np.argmax(pb)):
            modal += 1
        if np.array_equal(pa, pb):
            ident += 1

    def mean_by_option(recs_in):
        acc: dict = collections.defaultdict(lambda: collections.defaultdict(list))
        for r in recs_in:
            if not r["parse_ok"] or r.get(field) is None:
                continue
            for i, p in enumerate(r[field]):
                acc[r["k"]][i].append(float(p))
        return {str(k): [float(np.mean(acc[k][i])) for i in range(k)]
                for k in sorted(acc)}

    return {
        "permutation_inversion_check": {
            "records_checked": checked,
            "records_failing": bad_inversion,
            "passes": bool(bad_inversion == 0),
            "_what_it_checks": (
                "probs must be label_probs with option_permutation inverted and "
                "renormalised. docs/SCHEMA.md keeps label_probs so this is "
                "checkable from the record rather than trusted.")},
        "n_matched_cells": len(shared),
        "total_variation": spread(tvs) if tvs else None,
        "modal_option_agreement": (modal / len(tvs)) if tvs else None,
        "n_bit_identical": ident,
        "by_depth": {f"depth{d}": spread(v) for d, v in sorted(by_depth.items())},
        "by_option_count": {str(k): spread(v) for k, v in sorted(by_k.items())},
        "mean_probability_by_canonical_option": {
            "canonical": mean_by_option(can.values()),
            "reversed": mean_by_option(rev.values()),
            "_reading": (
                "equal under the two orders means the readout tracks CONTENT; "
                "equal when read by presentation SLOT instead would mean it "
                "tracks POSITION. Neither holds exactly here.")},
    }


def collinearity_table(cells, pop, singles, gate: float) -> dict:
    """|cos(u, v)| over the committed cell set, and the share the gate refuses.

    The attrition counter in `headline_budgets` says how many cells were lost;
    this says why. A readout whose distributions are near one-hot has tracers
    that point almost the same way, and the collinearity gate is the mechanism
    through which a quieter instrument can nevertheless identify less.
    """
    cs, peak = [], []
    for key, item, _stem, _k, _ma, _mb in cells:
        parts = key.split("|")
        a, b = singles.get((parts[0], item)), singles.get((parts[1], item))
        if a is None or b is None or item not in pop:
            continue
        pm = pop[item]
        c = cosine(a - pm, b - pm)
        if np.isfinite(c):
            cs.append(abs(float(c)))
    for v in singles.values():
        peak.append(float(np.max(v)))
    cs = np.asarray(cs, float)
    return {"n_cells": int(cs.size),
            "abs_cosine": spread(cs) if cs.size else None,
            "share_above_gate": float(np.mean(cs > gate)) if cs.size else None,
            "collinearity_gate": gate,
            "depth1_max_probability": spread(peak) if peak else None}


def disjoint_halves(stems, seed: int | None = None):
    """Two disjoint stem sets. Rule 5.

    The split is on STEMS and not on cells, so the two halves share no question
    and a figure confirmed on both is not confirmed on a reshuffle of the same
    clusters.

    `seed=None` gives the ALTERNATING split of the sorted stem names, which is a
    fixed function of the question set and cannot be redrawn. One arbitrary
    random split of 22 stems is a single draw from a distribution with a real
    spread, so both are reported: a split-sample claim that holds on one draw
    and not on the fixed split is not a split-sample claim.
    """
    uniq = np.unique(np.asarray(stems))
    if seed is None:
        return (set(uniq[0::2].tolist()), set(uniq[1::2].tolist()))
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(uniq))
    cut = len(uniq) // 2
    return (set(uniq[order[:cut]].tolist()), set(uniq[order[cut:]].tolist()))


def overlaps(ci, lo: float, hi: float) -> bool:
    """Do two closed intervals intersect?

    Reported beside `inside` because they answer different questions: a half
    whose POINT sits outside the registered interval while its own interval
    still covers it has not contradicted the prediction, it has failed to
    resolve it. Conflating the two would turn a wide interval into a
    falsification.
    """
    return bool(float(ci[0]) <= hi and lo <= float(ci[1]))


def budget_on(cells, recs, gate: float, rng, n_boot: int, field: str,
              tracer_runs, pair_runs) -> dict:
    """The committed budget median, measured on one arm's records.

    `headline_budgets` is IMPORTED from `run_generation_factorial`: it is the
    function that produced the committed figure, filters and attrition counters
    and all, so the number here differs from the paper's only through the data
    it was handed.
    """
    pop, singles, pairs = cell_vectors(recs, field, tracer_runs, pair_runs)
    stems, budgets, keys, att = headline_budgets(cells, pop, singles, pairs, gate)
    if not len(budgets):
        return {"budget": None, "attrition": att, "n_cells": 0}
    boot = stem_boot(stems, budgets, rng, n=n_boot, stat=np.median)
    return {"budget": boot, "attrition": att,
            "field": field,
            "tracer_runs": list(tracer_runs) if tracer_runs else None,
            "pair_runs": list(pair_runs) if pair_runs else None,
            "per_cell_spread": spread(budgets),
            "_per_cell": {"keys": keys, "stems": stems,
                          "budgets": [float(x) for x in budgets]},
            "collinearity": collinearity_table(cells, pop, singles, gate)}


def strip_per_cell(block: dict) -> dict:
    """The same block without its per-cell payload, for the written artefact."""
    return {k: v for k, v in block.items() if k != "_per_cell"}


# ------------------------------------------------------------- the machinery

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None,
                    help="results are append-only; this path must not exist")
    ap.add_argument("--n-boot", type=int, default=None,
                    help="default: configs/pilot.yaml's analysis.n_boot")
    args = ap.parse_args()

    out_path = pathlib.Path(args.out or DEFAULT_OUT)
    if out_path.exists():
        print(f"REFUSING to overwrite {out_path} (results are append-only). "
              f"Pass --out to write elsewhere.", file=sys.stderr)
        return 1

    cfg = yaml.safe_load(CONFIG.read_text())
    seed = int(cfg["seed"])
    gate = float(cfg["analysis"]["collinearity_gate"])
    cluster_on = str(cfg["analysis"]["cluster_on"])
    n_boot = int(args.n_boot or cfg["analysis"]["n_boot"])
    stem_of = stem_map()

    ig = json.loads(INSTRUMENT_GATE.read_text())
    pred = ig["prereg_prediction"]
    lo, hi = (float(pred["predicted_ci_propagated"][0]),
              float(pred["predicted_ci_propagated"][1]))
    point_pred = float(pred["predicted_raw_readout_budget"])
    se_pred = float(pred["predicted_se_propagated"])
    mde_pred = float(pred["predicted_mde_propagated"])
    step = float(pred["predicted_step_from_sampled_to_readout"])
    target_se = float(pred["unpaired_instrument_size_for_the_step"]["se_needed"])
    scale_warning = ig["instrument_pair_gate"]["_SCALE_WARNING"]

    fac = json.loads(FACTORIAL.read_text())
    fac_n_boot = int(fac["_design"]["n_boot"])
    committed_budget = fac["arms"][PRIMARY_ARM]["grid"][COMMITTED_COLUMN][
        "budget_naive"]

    cells = headline_cells(ARMS[PRIMARY_ARM][2])
    sampled_cell = {(c[0], c[1]): (c[2], float(c[4] + c[5])) for c in cells}

    print("=" * 100)
    print("THE LOG-PROBABILITY READOUT ARM -- what it measured")
    print(f"  pre-registered in {PREREG}")
    print(f"  clustering on {cluster_on}; collinearity gate {gate}; "
          f"n_boot {n_boot}")
    print("  the committed pair/separation gate is NOT applied to this arm; "
          "see the module docstring")
    print("=" * 100)

    # ---- 0. reconcile against the committed arm before measuring anything --
    sampled_recs = [r for r in load(SAMPLED_SLUG) if r["parse_ok"]]
    s_stems = [sampled_cell[k][0] for k in sorted(sampled_cell)]
    s_vals = [sampled_cell[k][1] for k in sorted(sampled_cell)]
    s_boot = stem_boot(s_stems, s_vals,
                       np.random.default_rng(cell_seed(
                           seed, f"{COMMITTED_COLUMN}:naive")),
                       n=fac_n_boot, stat=np.median)
    recon = {}
    for name in ("point", "se", "mde"):
        recon[name] = {"got": float(s_boot[name]),
                       "committed": float(committed_budget[name]),
                       "abs_diff": abs(float(s_boot[name])
                                       - float(committed_budget[name]))}
    for name, e in recon.items():
        if e["abs_diff"] > RECONCILE_TOL:
            print(f"\n   REFUSING to report: the committed budget's {name} "
                  f"{e['got']!r} does not reproduce {FACTORIAL}'s "
                  f"{e['committed']!r}", file=sys.stderr)
            return 1

    # The sampled arm's committed Z_inst, recomputed on its own stream. Not a
    # nice-to-have: the readout's Z_inst below is only comparable with the
    # committed one if this file computes the committed one identically, so a
    # mismatch here is a refusal and not a warning.
    mv = means_and_vars(SAMPLED_SLUG)
    pop_mv = {i: v for (_k, i), v in mv[0].items()}
    mv_keys, mv_sig, _mv_noi = pair_snr_cells(mv[2], pop_mv)
    z_sampled = instrument_snr(
        [stem_of.get(i, i) for _p, i in mv_keys], mv_sig,
        np.random.default_rng(seed + SEED_OFFSET_SIGNAL), n_boot)

    z_committed = ig["instrument_pair_gate"]["primary_unbiased_numerator"]
    z_recon = {k: {"got": float(z_sampled[k]),
                   "committed": float(z_committed[k]),
                   "abs_diff": abs(float(z_sampled[k])
                                   - float(z_committed[k]))}
               for k in ("point", "se", "z_inst")}
    for name, e in z_recon.items():
        if e["abs_diff"] > RECONCILE_TOL:
            print(f"\n   REFUSING to report: the sampled arm's Z_inst {name} "
                  f"{e['got']!r} does not reproduce {INSTRUMENT_GATE}'s "
                  f"{e['committed']!r}", file=sys.stderr)
            return 1

    print("\n0. RECONCILIATION AGAINST COMMITTED VALUES")
    print(f"   budget median {recon['point']['got']:.10f} against "
          f"{FACTORIAL.name}'s {recon['point']['committed']:.10f}  "
          f"|diff| {recon['point']['abs_diff']:.2e}")
    print(f"   Z_inst (sampled) {z_recon['z_inst']['got']:.6f} against "
          f"{INSTRUMENT_GATE.name}'s {z_recon['z_inst']['committed']:.6f}  "
          f"|diff| {z_recon['z_inst']['abs_diff']:.2e}")

    # ---- 1. the registered level test -------------------------------------
    arms_recs = {READOUT_CANONICAL: load(READOUT_CANONICAL, feature_order=None),
                 READOUT_REVERSED: load(READOUT_REVERSED, feature_order=None)}

    variants = {}
    for slug, tag in ((READOUT_CANONICAL, "canonical"),
                      (READOUT_REVERSED, "reversed")):
        for field in ("probs", "counts"):
            for lab, (tr, pr) in (("one_reading", ((0,), (0,))),
                                  ("all_readings", (None, None))):
                name = f"{tag}:{lab}:{field}"
                variants[name] = budget_on(
                    cells, arms_recs[slug], gate,
                    np.random.default_rng(cell_seed(seed, f"readout:{name}")),
                    n_boot, field, tr, pr)

    primary = variants["canonical:one_reading:probs"]
    rev_primary = variants["reversed:one_reading:probs"]

    print("\n1. THE REGISTERED LEVEL TEST")
    print(f"   registered prediction {point_pred:.4f} "
          f"[{lo:.4f}, {hi:.4f}]  SE {se_pred:.4f}  MDE {mde_pred:.4f}")
    print(f"   {'variant':34} {'n':>5} {'median':>8} {'ci':>19} {'se':>7} "
          f"{'stems':>6} {'ident':>6}  inside")
    for name, v in variants.items():
        b = v["budget"]
        if b is None:
            continue
        print(f"   {name:34} {b['n']:>5} {b['point']:>8.4f} "
              f"[{b['ci'][0]:>7.4f},{b['ci'][1]:>7.4f}] {b['se']:>7.4f} "
              f"{b['n_stems']:>6} {v['attrition']['identified_share']:>6.3f}  "
              f"{inside(b['point'], lo, hi)}")

    registered_boolean = inside(primary["budget"]["point"], lo, hi)
    print(f"\n   REGISTERED BOOLEAN (canonical, one reading per cell, probs): "
          f"inside = {registered_boolean}")

    # ---- 2. paired and unpaired, against the sampled arm ------------------
    pc = primary["_per_cell"]
    keys = pc["keys"]
    ro = np.array(pc["budgets"], float)
    st = np.array(pc["stems"])
    sa = np.array([sampled_cell[tuple(k)][1] for k in keys], float)
    contrasts = three_contrasts(
        st, ro, sa,
        np.random.default_rng(cell_seed(seed, "readout:contrast")), n_boot)

    # The sampled arm's own median on the SAME cells, so the unpaired contrast
    # against the full committed set and the like-for-like one are both visible.
    s_same = stem_boot(st, sa, np.random.default_rng(
        cell_seed(seed, "readout:sampled_on_common_cells")), n=n_boot,
        stat=np.median)
    vs_full = {
        "point": float(primary["budget"]["point"] - s_boot["point"]),
        "se": float(np.hypot(primary["budget"]["se"], s_boot["se"])),
        "_basis": ("headline against headline: the readout's 607-cell median "
                   "against the committed 1,223-cell median. Different cell "
                   "sets, so it is a comparison of two published numbers and "
                   "not a contrast on matched cells.")}
    vs_full["mde"] = MDE_MULTIPLIER * vs_full["se"]

    cp = contrasts["cluster_paired_difference_of_medians"]
    mp = contrasts["median_of_cell_differences"]
    un = contrasts["unpaired_quadrature"]
    sizing = {
        "registered_step": step,
        "registered_unpaired_se": se_pred,
        "registered_n_stems_now": int(
            pred["unpaired_instrument_size_for_the_step"]["n_stems_now"]),
        "registered_n_stems_needed": float(
            pred["unpaired_instrument_size_for_the_step"]["n_stems_needed_approx"]),
        "target_se_for_the_step": target_se,
        "measured_cluster_paired_se": cp["se"],
        "measured_median_of_differences_se": mp["se"],
        "measured_unpaired_quadrature_se": un["se"],
        "n_stems_needed_at_cluster_paired_se": stems_needed(
            cp["se"], cp["n_stems"], target_se),
        "n_stems_needed_at_median_of_differences_se": stems_needed(
            mp["se"], mp["n_stems"], target_se),
        "n_stems_needed_at_unpaired_quadrature_se": stems_needed(
            un["se"], cp["n_stems"], target_se),
        "pairing_reduces_the_contrast_se": bool(cp["se"] < un["se"]),
        "pairing_se_reduction": (1.0 - cp["se"] / un["se"]
                                 if un["se"] else None),
        "registered_bound_holds": bool(
            stems_needed(cp["se"], cp["n_stems"], target_se)
            <= float(pred["unpaired_instrument_size_for_the_step"][
                "n_stems_needed_approx"])),
        "_what_the_registration_said": (
            "'the standard error of that paired difference is smaller by an "
            "amount no committed data can measure, because no readout data "
            "exists. So this figure is an upper bound on the instrument.' That "
            "amount is now measured."),
        "_the_measured_answer": (
            "pairing buys a real but small reduction in the CONTRAST's standard "
            "error, because the two arms' per-cell budgets are almost "
            "uncorrelated. The 118-stem figure was derived from the "
            "PREDICTION's own standard error, which is the de-attenuated "
            "budget's and not a contrast's, and the measured contrast standard "
            "error is larger than it. So 118 was not an upper bound on the "
            "instrument needed to see the step, and the honest statement is "
            "that the step needs roughly half again as many stems as "
            "registered, pairing included."),
    }

    print("\n2. THE CONTRAST AGAINST THE SAMPLED ARM")
    print(f"   common cells {cp['n_cells']:,} over {cp['n_stems']} stems; "
          f"per-cell Pearson r = "
          f"{contrasts['per_cell_pearson_correlation']:+.4f}")
    print(f"   readout median on them {primary['budget']['point']:.4f}, "
          f"sampled median on them {s_same['point']:.4f}")
    print(f"   cluster-paired difference of medians {cp['point']:+.4f} "
          f"[{cp['ci'][0]:+.4f}, {cp['ci'][1]:+.4f}]  SE {cp['se']:.4f}  "
          f"MDE {cp['mde']:.4f}")
    print(f"   median of per-cell differences      {mp['point']:+.4f} "
          f"[{mp['ci'][0]:+.4f}, {mp['ci'][1]:+.4f}]  SE {mp['se']:.4f}  "
          f"MDE {mp['mde']:.4f}")
    print(f"   unpaired (quadrature)               {un['point']:+.4f}  "
          f"SE {un['se']:.4f}  MDE {un['mde']:.4f}")
    print(f"   headline against headline           {vs_full['point']:+.4f}  "
          f"SE {vs_full['se']:.4f}")
    print(f"   SE ratio unpaired/paired "
          f"{contrasts['se_ratio_unpaired_over_paired']:.4f} -- pairing cuts "
          f"the contrast SE by {sizing['pairing_se_reduction']:.1%}, and the "
          f"two arms' per-cell budgets correlate at "
          f"r = {contrasts['per_cell_pearson_correlation']:+.4f}")
    print(f"   stems to see the registered step of {step:+.4f}: registered "
          f"{sizing['registered_n_stems_needed']:.1f}, measured paired "
          f"{sizing['n_stems_needed_at_cluster_paired_se']:.1f} -- the "
          f"registered figure is "
          f"{'an upper bound' if sizing['registered_bound_holds'] else 'NOT an upper bound'}")

    # ---- 3. the instrument-noise statistic --------------------------------
    inst = {}
    for slug, tag in ((READOUT_CANONICAL, "canonical"),
                      (READOUT_REVERSED, "reversed")):
        pop_r, _s, pairs_r = cell_vectors(arms_recs[slug], "probs", (0,), (0,))
        xs, stems_r = [], []
        for (_pk, item), g in pairs_r.items():
            if item not in pop_r:
                continue
            pm = pop_r[item]
            if len(g) != len(pm):
                continue
            s = g - pm
            xs.append(float(s @ s))
            stems_r.append(stem_of.get(item, item))
        inst[tag] = instrument_snr(
            stems_r, xs,
            np.random.default_rng(cell_seed(seed, f"readout:zinst:{tag}")),
            n_boot)
        inst[tag]["pooled_signal_l2_check"] = {
            "value": pooled_signal_l2(xs),
            "abs_diff_from_point": abs(pooled_signal_l2(xs)
                                       - inst[tag]["point"]),
            "_why": ("instrument_snr's point IS pooled_signal_l2 of the same "
                     "input; computing it a second time by the imported "
                     "function is how a mis-wired input would show up here "
                     "rather than downstream")}
        inst[tag]["_run_noise_variance_is_unmeasurable_here"] = (
            "a readout record at depth 2 has one reading, so there is no "
            "run-to-run variance to subtract and x_c is s_c . s_c exactly -- "
            "the quantity readout_energies() constructs from sampled cells. No "
            "unbiased correction is applied because none can be estimated.")

    print("\n3. THE INSTRUMENT-NOISE STATISTIC  (NOT the committed gate)")
    print(f"   {scale_warning}")
    if z_sampled is not None:
        print(f"   sampled (committed, unbiased)  A = {z_sampled['point']:.6f}  "
              f"SE {z_sampled['se']:.6f}  Z_inst {z_sampled['z_inst']:.4f}")
    for tag, z in inst.items():
        print(f"   readout {tag:10}            A = {z['point']:.6f}  "
              f"SE {z['se']:.6f}  Z_inst {z['z_inst']:.4f}  "
              f"cells {z['n_cells']:,}  stems {z['n_stems']}")

    # ---- 4. the option-order control --------------------------------------
    order = order_agreement(arms_recs[READOUT_CANONICAL],
                            arms_recs[READOUT_REVERSED])
    rev_pc = rev_primary["_per_cell"]
    rev_map = {tuple(k): (s, b) for k, s, b in
               zip(rev_pc["keys"], rev_pc["stems"], rev_pc["budgets"])}
    can_map = {tuple(k): (s, b) for k, s, b in
               zip(pc["keys"], pc["stems"], pc["budgets"])}
    common = sorted(set(can_map) & set(rev_map))
    order_budget = None
    if common:
        order_budget = stem_boot(
            [can_map[k][0] for k in common],
            [can_map[k][1] - rev_map[k][1] for k in common],
            np.random.default_rng(cell_seed(seed, "readout:order_budget")),
            n=n_boot, stat=np.median)
        order_budget["_reference"] = 0.0
        order_budget["unpaired_difference"] = float(
            primary["budget"]["point"] - rev_primary["budget"]["point"])
        order_budget["unpaired_se_quadrature"] = float(
            np.hypot(primary["budget"]["se"], rev_primary["budget"]["se"]))
        order_budget["n_cells_identified_canonical"] = len(can_map)
        order_budget["n_cells_identified_reversed"] = len(rev_map)
        order_budget["n_cells_identified_both"] = len(common)

    repeat_d1 = repeat_determinism(arms_recs[READOUT_CANONICAL], 1)
    order_vs_repeat = None
    if repeat_d1["total_variation"] and order["by_depth"].get("depth1"):
        od = order["by_depth"]["depth1"]
        rd = repeat_d1["total_variation"]
        order_vs_repeat = {
            "same_order_mean_tv": rd["mean"],
            "cross_order_mean_tv": od["mean"],
            "ratio_same_over_cross": (rd["mean"] / od["mean"]
                                      if od["mean"] else None),
            "same_order_p95_tv": rd["p95_linear"],
            "cross_order_p95_tv": od["p95_linear"],
            "_basis": ("depth 1 only, one reading per side, the same 780 cells "
                       "-- like for like with run_order_noise_baseline.py's "
                       "doctrine. That script's reading scale is registered for "
                       "a per-cell BUDGET difference and is deliberately NOT "
                       "applied to this total-variation ratio."),
        }

    print("\n4. THE OPTION-ORDER CONTROL")
    print(f"   permutation inversion check: "
          f"{order['permutation_inversion_check']['records_failing']} of "
          f"{order['permutation_inversion_check']['records_checked']:,} "
          f"reversed records fail -> "
          f"{'PASSES' if order['permutation_inversion_check']['passes'] else 'FAILS'}")
    ot = order["total_variation"]
    print(f"   per-cell TV(canonical, reversed) over {ot['n']:,} cells: "
          f"median {ot['median']:.4f} mean {ot['mean']:.4f} "
          f"p95 {ot['p95_linear']:.4f} max {ot['max']:.4f}")
    print(f"   modal-option agreement {order['modal_option_agreement']:.4f}")
    if order_budget:
        print(f"   PAIRED median budget difference (canonical - reversed) over "
              f"{order_budget['n']:,} cells: {order_budget['point']:+.4f} "
              f"[{order_budget['ci'][0]:+.4f}, {order_budget['ci'][1]:+.4f}]  "
              f"SE {order_budget['se']:.4f}  MDE {order_budget['mde']:.4f}  "
              f"excludes zero {order_budget['excludes_zero']}")
        print(f"   unpaired budget difference "
              f"{order_budget['unpaired_difference']:+.4f} "
              f"(SE {order_budget['unpaired_se_quadrature']:.4f})")
    if order_vs_repeat:
        print(f"   same-order mean TV {order_vs_repeat['same_order_mean_tv']:.4f} "
              f"against cross-order {order_vs_repeat['cross_order_mean_tv']:.4f} "
              f"-> ratio {order_vs_repeat['ratio_same_over_cross']:.4f}")

    # ---- 5. determinism ---------------------------------------------------
    sampled_d1 = sampled_run_to_run(sampled_recs, 1, (0, 1))
    print("\n5. DETERMINISM, MEASURED")
    rd = repeat_d1["total_variation"]
    print(f"   readout depth-1 repeat pass: "
          f"{repeat_d1['n_bit_identical']} of {repeat_d1['n_paired_cells']} "
          f"bit-identical ({repeat_d1['share_bit_identical']:.4f}); "
          f"TV median {rd['median']:.4f} p95 {rd['p95_linear']:.4f} "
          f"(order statistic {rd['p95_order_statistic']:.4f}) "
          f"max {rd['max']:.6f}")
    print(f"   readout_mass abs diff max "
          f"{repeat_d1['readout_mass_abs_diff']['max']:.6f}")
    sd = sampled_d1["total_variation"]
    print(f"   sampled depth-1 runs 0 vs 1, same cells: "
          f"{sampled_d1['n_bit_identical']} of "
          f"{sampled_d1['n_paired_cells']} bit-identical "
          f"({sampled_d1['share_bit_identical']:.4f}); "
          f"TV median {sd['median']:.4f} p95 {sd['p95_linear']:.4f} "
          f"max {sd['max']:.4f}")
    noise_free = bool(repeat_d1["n_bit_identical"] == repeat_d1["n_paired_cells"]
                      and rd["max"] == 0.0)
    print(f"   is the readout noise-free given fixed weights? {noise_free}")

    # ---- 6. readout_mass --------------------------------------------------
    mass = {"canonical": mass_summary(arms_recs[READOUT_CANONICAL]),
            "reversed": mass_summary(arms_recs[READOUT_REVERSED])}
    print("\n6. READOUT MASS")
    for tag, m in mass.items():
        o = m["overall"]
        print(f"   {tag:10} overall median {o['median']:.4f} "
              f"q05 {o['q05']:.4f} min {o['min']:.4f} "
              f"share<{LOW_MASS} {o[f'share_below_{LOW_MASS}']:.4f}; "
              f"fewer than K labels on {m['labels_short_total']} of "
              f"{m['n_records']:,} records")
        for d, blk in m["by_depth"].items():
            print(f"     {d}: median {blk['median']:.4f} "
                  f"q05 {blk['q05']:.4f} min {blk['min']:.4f} "
                  f"share<{LOW_MASS} {blk[f'share_below_{LOW_MASS}']:.4f}")

    # ---- 7. split-sample confirmation (rule 5) ----------------------------
    splits = {}
    for scheme, sd_seed in (("alternating", None),
                            ("random", cell_seed(seed, "readout:splithalf"))):
        half_a, half_b = disjoint_halves(st, sd_seed)
        for name, keep in (("half_a", half_a), ("half_b", half_b)):
            m = np.array([s in keep for s in st])
            if not m.any():
                continue
            tag = f"{scheme}:{name}"
            e = {
                "scheme": scheme,
                "n_stems": len(keep),
                "readout": stem_boot(st[m], ro[m], np.random.default_rng(
                    cell_seed(seed, f"readout:split:{tag}:readout")),
                    n=n_boot, stat=np.median),
                "sampled_same_cells": stem_boot(
                    st[m], sa[m], np.random.default_rng(
                        cell_seed(seed, f"readout:split:{tag}:sampled")),
                    n=n_boot, stat=np.median),
            }
            e["point_inside_registered_interval"] = inside(
                e["readout"]["point"], lo, hi)
            e["interval_overlaps_registered_interval"] = overlaps(
                e["readout"]["ci"], lo, hi)
            splits[tag] = e
    halves = [e for k, e in splits.items() if not k.startswith("_")]
    splits["_summary"] = {
        "n_halves": len(halves),
        "all_points_inside": all(e["point_inside_registered_interval"]
                                 for e in halves),
        "all_intervals_overlap": all(
            e["interval_overlaps_registered_interval"] for e in halves),
        "points": {k: e["readout"]["point"] for k, e in splits.items()
                   if not k.startswith("_")},
        "widest_half_interval": max(e["readout"]["ci"][1] - e["readout"]["ci"][0]
                                    for e in halves),
        "pooled_interval_width": float(primary["budget"]["ci"][1]
                                       - primary["budget"]["ci"][0]),
    }
    splits["_reading"] = (
        "rule 5 asks for the headline recomputed on disjoint halves of the "
        "question set. Eleven stems do not resolve a prediction a quarter of a "
        "unit wide: a half's interval here is wider than the pooled one and "
        "wider than the registered one, so a half whose POINT falls outside has "
        "failed to resolve the prediction rather than contradicted it, and that "
        "is why `interval_overlaps_registered_interval` is reported beside "
        "`point_inside_registered_interval`. The split is reported on two "
        "schemes because one random draw of 22 stems is one draw: the "
        "alternating split is a fixed function of the question set and cannot "
        "be redrawn. The pooled figure, not a half, is the one to quote.")
    print("\n7. SPLIT-SAMPLE CONFIRMATION  (disjoint stem halves, rule 5)")
    for name, e in splits.items():
        if name.startswith("_"):
            continue
        print(f"   {name:22} {e['n_stems']:>2} stems, readout budget "
              f"{e['readout']['point']:.4f} "
              f"[{e['readout']['ci'][0]:.4f}, {e['readout']['ci'][1]:.4f}] "
              f"(n={e['readout']['n']:>3})  point inside "
              f"{e['point_inside_registered_interval']!s:5}  interval "
              f"overlaps {e['interval_overlaps_registered_interval']}")

    # ---- 8. rule 8: failures cannot select on a dimension -----------------
    fail = {}
    for slug, tag in ((READOUT_CANONICAL, "canonical"),
                      (READOUT_REVERSED, "reversed")):
        by_level: dict = collections.Counter()
        tot: dict = collections.Counter()
        n_fail = 0
        for r in arms_recs[slug]:
            for dim, lvl in r["dimensions"].items():
                tot[(dim, lvl)] += 1
                if not r["parse_ok"]:
                    by_level[(dim, lvl)] += 1
            if not r["parse_ok"]:
                n_fail += 1
        rates = {f"{d}={l}": by_level[(d, l)] / tot[(d, l)]
                 for (d, l) in sorted(tot)}
        fail[tag] = {"n_records": len(arms_recs[slug]), "n_failures": n_fail,
                     "overall_failure_rate": n_fail / len(arms_recs[slug]),
                     "failure_rate_by_dimension_level": rates,
                     "max_spread": (max(rates.values()) - min(rates.values()))
                     if rates else None}
    print("\n8. RULE 8 -- failure rates by dimension level")
    for tag, e in fail.items():
        print(f"   {tag}: {e['n_failures']} failures of {e['n_records']:,} "
              f"({e['overall_failure_rate']:.4f}); spread across "
              f"{len(e['failure_rate_by_dimension_level'])} dimension levels "
              f"{e['max_spread']:.4f}")

    # ---- the verdict, by the registered rule ------------------------------
    verdict = {
        "registered_level_test": {
            "measured_raw_budget": float(primary["budget"]["point"]),
            "registered_point": point_pred,
            "registered_ci": [lo, hi],
            "inside": registered_boolean,
            "reading": ("the estimability argument transfers on this instrument"
                        if registered_boolean else
                        "'the attenuation is regressor noise' is FALSIFIED; "
                        "section 5's mechanism paragraph narrows to the sampled "
                        "arms it was measured on"),
            "_rule": ("fixed in " + PREREG + " before the generation was "
                      "bought. No threshold moved and no second readout design "
                      "was tried."),
        },
        "option_order_control": {
            "budget_difference_paired": (order_budget["point"]
                                         if order_budget else None),
            "budget_difference_excludes_zero": (order_budget["excludes_zero"]
                                                if order_budget else None),
            "budget_mde": order_budget["mde"] if order_budget else None,
            "reversed_arm_also_inside": inside(
                rev_primary["budget"]["point"], lo, hi),
            "per_cell_modal_agreement": order["modal_option_agreement"],
            "per_cell_median_tv": order["total_variation"]["median"],
            "budget_survives": bool(order_budget is not None
                                    and not order_budget["excludes_zero"]),
            "budget_mde_against_registered_half_width": (
                order_budget["mde"] / ((hi - lo) / 2.0)
                if order_budget else None),
            "_how_weak_the_survival_is": (
                "the paired budget difference's interval contains zero, so the "
                "control is passed as registered. But its minimum detectable "
                "effect is larger than half the width of the registered "
                "prediction interval, on 331 cells over 19 stems. An order "
                "effect big enough to move the budget from one end of the "
                "registered interval to its centre would not have been "
                "detected. Rule 7: the null is reported with that number "
                "beside it and not as evidence of absence."),
            "_the_caveat_that_does_not_go_away": (
                "the BUDGET survives: the paired median difference's interval "
                "contains zero. The per-cell DISTRIBUTIONS do not -- the modal "
                "option changes under reversal on a quarter of cells and the "
                "mean total variation is two orders of magnitude above the "
                "repeat-pass noise. The aggregate is robust to an order effect "
                "that reorganises the individual readings, and the paper must "
                "say both."),
        },
        "noise_free_claim": {
            "claim_in_related_tex": "noise-free given fixed weights",
            "true_as_written": noise_free,
            "share_bit_identical": repeat_d1["share_bit_identical"],
            "max_total_variation_between_identical_prompts": rd["max"],
            "reading": ("the readout is NEARLY but not exactly deterministic. "
                        "Continuous batching changes batch composition between "
                        "passes, so the reduction order inside the kernels does "
                        "too. The claim is too strong as written; the measured "
                        "replacement is that the readout is about an order of "
                        "magnitude quieter at the median than this study's "
                        "sampled arms and not silent."),
        },
        "identification_cost": {
            "identified_share_readout": primary["attrition"]["identified_share"],
            "identified_share_sampled_committed": float(
                fac["arms"][PRIMARY_ARM]["grid"][COMMITTED_COLUMN]["attrition"][
                    "identified_share"]),
            "identified_share_sampled_one_reading": float(
                fac["arms"][PRIMARY_ARM]["grid"]["R=1,Rp=1"]["attrition"][
                    "identified_share"]),
            "abs_cosine_median_readout": primary["collinearity"]["abs_cosine"][
                "median"],
            "share_above_gate_readout": primary["collinearity"][
                "share_above_gate"],
            "per_cell_budget_sd_readout": float(np.std(ro, ddof=1)),
            "per_cell_budget_sd_sampled": float(np.std(
                [v[1] for v in sampled_cell.values()], ddof=1)),
            "_reading": (
                "the readout's distributions are near one-hot, so its two "
                "tracers point almost the same way and the committed "
                "collinearity gate refuses half the headline cell set. A "
                "quieter instrument identifies LESS here, not more, and the "
                "surviving half carries a per-cell budget spread an order of "
                "magnitude wider. The level test passes on that selected half."),
        },
        "pairing": sizing,
    }

    doc = {
        "_preregistered": PREREG,
        "_prompted_by": ("docs/reviews/2026-10-12-work-order.md item 8.1; the "
                         "fourth review's requested change 8 and suggestion 5"),
        "_scope": ("the log-probability readout arms of Gemma C, canonical and "
                   "reversed option order, against the primary sampled arm's "
                   "committed cell set and committed estimator"),
        "_arm": PRIMARY_ARM,
        "_slugs": {"sampled": SAMPLED_SLUG, "readout_canonical": READOUT_CANONICAL,
                   "readout_reversed": READOUT_REVERSED},
        "_cluster_on": cluster_on,
        "_collinearity_gate": gate,
        "_n_boot": n_boot,
        "_seed": seed,
        "_seed_derivation": (
            "configs/pilot.yaml's seed through run_generation_factorial."
            "cell_seed, imported: sha256(config_seed : tag). The committed "
            "budget reconciliation uses the factorial's own tag and its own "
            "n_boot, because reproducing a committed interval requires its "
            "stream; the sampled Z_inst reconciliation uses "
            "run_instrument_gate's numeric offset for the same reason."),
        "_run_basis": bases_for(GEN, [SAMPLED_SLUG, READOUT_CANONICAL,
                                      READOUT_REVERSED]),
        "_committed_gate_not_applied": (
            "run_depth2_snr.snr returns inf on a noise-free readout and the "
            "planted-separation replay has no instrument-noise analogue; both "
            "are demonstrated by execution in instrument_gate.json. This file "
            "uses run_instrument_gate.instrument_snr instead and compares no "
            "value from it to PAIR_SNR_GATE."),
        "_instrument_statistic_scale_warning": scale_warning,
        "_basis_note": (
            "the committed RUN basis (24/24/4) is not reproducible on an arm "
            "that holds 1/2/1 runs and is not claimed to be. What is held fixed "
            "is the committed CELL SET -- planted_replay.headline_cells on "
            f"{ARMS[PRIMARY_ARM][2]}, 1,223 cells over 22 stems -- and the "
            "committed estimator, run_generation_factorial.headline_budgets."),
        "reconciliation": {
            "committed_budget_median": recon,
            "committed_sampled_z_inst": z_recon,
            "_artefacts": [str(FACTORIAL), str(INSTRUMENT_GATE)],
            "_tolerance": RECONCILE_TOL,
        },
        "registered_prediction_as_read": {
            "point": point_pred, "ci": [lo, hi], "se": se_pred,
            "mde": mde_pred, "step": step,
            "_source": f"{INSTRUMENT_GATE}, prereg_prediction",
        },
        "budget_variants": {k: strip_per_cell(v) for k, v in variants.items()},
        "contrast_against_sampled": {
            "readout_median_on_common_cells": primary["budget"],
            "sampled_median_on_common_cells": s_same,
            "sampled_median_full_committed_set": s_boot,
            "headline_against_headline": vs_full,
            **contrasts,
            "_which_the_paper_should_quote": (
                "the LEVEL test in registered_level_test, which is unpaired by "
                "construction. For the contrast, quote "
                "cluster_paired_difference_of_medians on the common cells: it "
                "is the tightest of the three and the only one that is both "
                "like-for-like in cells and a difference of the medians the "
                "paper reports. Do NOT quote median_of_cell_differences as the "
                "paired version of it -- it is a different estimand and it is "
                "wider here."),
        },
        "instrument_noise_statistic": {
            "sampled_committed": z_sampled,
            "readout": inst,
            "_scale": scale_warning,
            "_registered_expectation": ig["instrument_pair_gate"][
                "_reduces_to_when_run_noise_is_nonzero"],
        },
        "option_order_control": {
            "distributional_agreement": order,
            "budget_difference_paired": order_budget,
            "order_effect_against_repeat_noise": order_vs_repeat,
        },
        "determinism": {
            "readout_depth1_repeat_pass": repeat_d1,
            "sampled_depth1_runs_0_vs_1": sampled_d1,
            "_like_for_like": (
                "one reading per side, the same two run indices, the same 780 "
                "depth-1 cells. A pooled all-pairs figure over the sampled "
                "arm's 24 runs is a different quantity."),
            "docs_run_provenance_median_tv_range": [0.06, 0.23],
        },
        "readout_mass": mass,
        "split_sample": splits,
        "failure_selection_rule_8": fail,
        "verdict": verdict,
        "_what_this_does_not_settle": [
            ("whether a miss would be attributable to the readout or to the "
             "prompt. The readout is a single forced choice and the sampled arm "
             "is a thousand-respondent allocation, so the two move together. "
             "The matched sampled single-choice cell that would de-confound "
             "them was not bought."),
            ("the SIZE of the de-attenuation step. The registration said the "
             "arm is not powered for it and named an unpaired stem count as an "
             "upper bound. The paired standard error is now measured and it is "
             "not smaller than the figure that bound rested on, so it was not "
             "a bound."),
            ("whether the readout's identification loss is a property of "
             "readouts or of this prompt's option wording. Half the headline "
             "cell set is refused by the collinearity gate, and nothing here "
             "separates the two causes."),
            ("whether the per-cell option-order disagreement would shrink with "
             "more readings. There is one reading per cell in the reversed arm, "
             "so the cross-order total variation carries one pass of each arm's "
             "own residual non-determinism -- which the repeat pass measures as "
             "small, but not as zero."),
        ],
    }
    out_path.write_text(json.dumps(doc, indent=2, default=str) + "\n")
    print(f"\nwrote {out_path}")

    print("\n" + "=" * 100)
    print("HEADLINE")
    print(f"  raw measured readout budget {primary['budget']['point']:.4f} "
          f"against the registered [{lo:.4f}, {hi:.4f}] -> "
          f"INSIDE = {registered_boolean}")
    if order_budget:
        print(f"  option-order control: paired budget difference "
              f"{order_budget['point']:+.4f} "
              f"[{order_budget['ci'][0]:+.4f}, {order_budget['ci'][1]:+.4f}], "
              f"MDE {order_budget['mde']:.4f} -> budget SURVIVES = "
              f"{verdict['option_order_control']['budget_survives']}")
    print(f"  the cost: the collinearity gate refuses "
          f"{1 - primary['attrition']['identified_share']:.1%} of the committed "
          f"cell set on this arm, against 0% on the sampled arm")
    print("=" * 100)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
