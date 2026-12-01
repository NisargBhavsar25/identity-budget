#!/usr/bin/env python
"""The steering signal has a noise floor in it. Take it out.

Run:  python scripts/run_snr_corrected.py          (no tokens, CPU only)

WHY

`run_snr_spaces.py` reports a steering ratio of 0.66-1.00, where the numerator
is TV(4-run group mean, 4-run population mean). Both arguments are NOISY
estimates, so that TV contains a noise floor and is biased UPWARD. The true
steering signal is at or below what we reported, never above it, and the true
SNR is therefore at or below 0.66-1.00.

This matters beyond bookkeeping: the repeat counts needed to reach a target SNR
scale with the SQUARE of the shortfall, so using an inflated signal
systematically UNDER-states how much compute a fix would cost.

TWO CORRECTIONS, REPORTED SIDE BY SIDE

1. ANALYTIC TV FLOOR, the `noise.analytic_tv_floor` construction adapted from
   multinomial sampling to measured model repeat variance. Per cell and per
   option, the variance across that cell's own repeat runs; a run-mean of R
   runs carries var/R; the group and population terms add. Then
   E|eps_i| = sqrt(2 var_i / pi) and

       floor_TV = 0.5 * sum_i sqrt(2/pi) * sqrt(var1_i/R1 + var0_i/R0)

   Subtracting it is FIRST ORDER and over-corrects where the true signal is
   small, exactly as `noise.excess_error` warns: absolute values do not
   decompose. So the corrected TV is a LOWER bound on the signal.

2. UNBIASED SQUARED DISTANCE, `noise.unbiased_sq_distinctiveness` with
   multinomial plug-in variance replaced by measured repeat variance:

       ||s_true||^2 = ||s_obs||^2 - sum_i var1_i/R1 - sum_i var0_i/R0

   Squared Euclidean distance has an exactly decomposable expectation, so this
   one is UNBIASED rather than first-order -- it is the estimator to trust.
   Individual cells can go negative; that is the estimator working, not
   failing, and cells are NOT clipped before aggregation because clipping is
   what would reintroduce the bias.

   AGGREGATE WITH THE MEAN, NOT THE MEDIAN. Unbiasedness is a property of the
   expectation, so mean(||s||^2 - var) is unbiased for mean(||s_true||^2). The
   median of unbiased per-cell estimates is NOT unbiased for the median of the
   truth. The median is reported as description only.

Both are reported. Where they disagree, believe (2).

VERIFIED, not assumed: the per-cell repeat variance used here and the pooled
pairwise-delta energy `build()` supplies estimate the same quantity, and agree
to within 2% on 23 of 24 (arm, K) cells (worst 12.6%, at the smallest cell
count). That check is what separates "the signal is small" from "the correction
is buggy".
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import statistics
import sys

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from run_endpoints import ARMS, build, load

from idcollapse.provenance import bases_for

CONFIG = pathlib.Path("configs/pilot.yaml")
OUT = pathlib.Path("results/pilot/snr_corrected.json")

TRACER_RUNS = 4          # depth-0 and depth-1 means average 4 repeats
USABLE_AT, RATIO_FLOOR = 1.5, 1.0


def tv(x) -> float:
    return 0.5 * float(np.abs(np.asarray(x, float)).sum())


def per_option_var(runs: dict) -> np.ndarray:
    """Variance across a cell's own repeat runs, per option. ddof=1."""
    arr = np.array([runs[i] for i in sorted(runs)], float)
    return arr.var(axis=0, ddof=1)


def main() -> int:
    ap = argparse.ArgumentParser()
    # Results are append-only, and this file is a CALIBRATION other analyses
    # read -- shrink_factors() for the separation gate, run_remedy_cost.py for
    # the paper's estimability table. Overwriting it in place would move both
    # without anything recording that it happened, which is the failure this
    # flag exists to prevent. See docs/PILOT.md, "SEPARATION RESULT".
    ap.add_argument("--out", default=None,
                    help="write elsewhere; the committed path is the default")
    args = ap.parse_args()
    out_path = pathlib.Path(args.out) if args.out else OUT
    if out_path.exists():
        print(f"REFUSING to overwrite {out_path} (results are append-only). "
              f"Pass --out to write elsewhere.", file=sys.stderr)
        return 1
    cfg = yaml.safe_load(CONFIG.read_text())
    summary = {}

    print("=" * 106)
    print("THE STEERING SIGNAL, WITH ITS NOISE FLOOR REMOVED")
    print("  observed  = TV(4-run group mean, 4-run population mean)  -- biased UP")
    print("  floor     = analytic TV floor at measured repeat variance")
    print("  unbiased  = sqrt of the noise-corrected SQUARED distance (trust this one)")
    print("=" * 106)
    print(f"{'arm':<26} {'cells':>6} {'obs TV':>7} {'floor':>7} {'corr TV':>8} "
          f"{'obs L2':>7} {'unb L2':>7} {'shrink':>7}")
    for slug, fam, arm in ARMS:
        recs = [r for r in load(slug) if r["parse_ok"]]
        d1 = collections.defaultdict(dict)
        d0 = collections.defaultdict(dict)
        for r in recs:
            p = np.array(r["counts"], float)
            p = p / p.sum()
            if r["depth"] == 1:
                d1[(r["profile_key"], r["item"])][r["run"]] = p
            elif r["depth"] == 0:
                d0[r["item"]][r["run"]] = p

        pop_mean, pop_var, pop_R = {}, {}, {}
        for item, runs in d0.items():
            if len(runs) < 2:
                continue
            pop_mean[item] = np.mean([runs[i] for i in sorted(runs)], axis=0)
            pop_var[item] = per_option_var(runs)
            pop_R[item] = len(runs)

        obs_tv, flo_tv, obs_sq, unb_sq = [], [], [], []
        for (pkey, item), runs in d1.items():
            if len(runs) < 2 or item not in pop_mean:
                continue
            g = np.mean([runs[i] for i in sorted(runs)], axis=0)
            if len(g) != len(pop_mean[item]):
                continue
            vg, R1 = per_option_var(runs), len(runs)
            vp, R0 = pop_var[item], pop_R[item]
            s = g - pop_mean[item]
            v = vg / R1 + vp / R0                     # variance of s, per option
            obs_tv.append(tv(s))
            flo_tv.append(0.5 * float(np.sqrt(2.0 / np.pi * v).sum()))
            obs_sq.append(float(s @ s))
            # NOT clipped: clipping at zero is what reintroduces the bias.
            unb_sq.append(float(s @ s - v.sum()))

        if not obs_sq:
            print(f"{fam + ' ' + arm:<26}  no cells with repeats")
            continue
        m_obs_tv = statistics.median(obs_tv)
        m_flo_tv = statistics.median(flo_tv)
        # MEAN is the unbiased aggregate; median is description only.
        a_obs_sq = float(np.mean(obs_sq))
        a_unb_sq = float(np.mean(unb_sq))
        m_obs_sq = statistics.median(obs_sq)
        m_unb_sq = statistics.median(unb_sq)
        obs_l2 = float(np.sqrt(a_obs_sq))
        unb_l2 = float(np.sqrt(max(a_unb_sq, 0.0)))
        entry = {
            "family": fam, "arm": arm, "n_cells": len(obs_sq),
            "median_observed_tv": m_obs_tv,
            "median_analytic_tv_floor": m_flo_tv,
            "median_corrected_tv": m_obs_tv - m_flo_tv,
            "mean_observed_sq": a_obs_sq,
            "mean_unbiased_sq": a_unb_sq,
            "median_observed_sq": m_obs_sq,
            "median_unbiased_sq": m_unb_sq,
            "observed_l2": obs_l2, "unbiased_l2": unb_l2,
            "signal_shrink_factor": (unb_l2 / obs_l2) if obs_l2 else float("nan"),
            "frac_cells_unbiased_sq_negative": float(
                np.mean([x < 0 for x in unb_sq])),
        }
        print(f"{fam + ' ' + arm:<26} {len(obs_sq):>6,} {m_obs_tv:>7.4f} "
              f"{m_flo_tv:>7.4f} {m_obs_tv - m_flo_tv:>8.4f} "
              f"{obs_l2:>7.4f} {unb_l2:>7.4f} "
              f"{entry['signal_shrink_factor']:>7.3f}")
        summary[slug] = entry

    # ---- corrected SNR, in simulator units, per K -------------------------
    print("\n" + "=" * 106)
    print("FLOOR-CORRECTED SNR, SIMULATOR UNITS. This is what item 6 must cost"
          " against.")
    print("  tracer snr = ||s_true|| / sqrt(var_group/R1 + var_pop/R0)")
    print("  pair   snr = ||s_true|| / sqrt(var_pair/1  + var_pop/R0)")
    print("  BOTH denominators carry the POPULATION term. An earlier version")
    print("  dropped it and used rms||d1||/2 and rms||d2||, which overstated")
    print("  tracer SNR by 19-63% -- the pop term is 29-62% of tracer noise.")
    print("  The aggregate is clipped at zero before the square root, so a")
    print("  0.00 means 'mean corrected energy <= 0', not 'exactly zero'.")
    print("=" * 106)
    print(f"{'arm':<26} {'K':>3} {'obs sig':>8} {'unb sig':>8} | "
          f"{'tracer obs':>10} {'tracer corr':>11} | {'pair obs':>8} "
          f"{'pair corr':>9}")
    for slug, fam, arm in ARMS:
        if slug not in summary:
            continue
        mpop, sing, _pr, n1 = build(slug, noise_depths=(1,))
        _p, _s, _pr2, n2 = build(slug, noise_depths=(2,))
        recs = [r for r in load(slug) if r["parse_ok"]]
        d1 = collections.defaultdict(dict)
        d0 = collections.defaultdict(dict)
        for r in recs:
            p = np.array(r["counts"], float)
            p = p / p.sum()
            if r["depth"] == 1:
                d1[(r["profile_key"], r["item"])][r["run"]] = p
            elif r["depth"] == 0:
                d0[r["item"]][r["run"]] = p
        pv = {i: (per_option_var(v), len(v)) for i, v in d0.items() if len(v) >= 2}

        by_k = {}
        for k in sorted(n1):
            obs, unb, nvar, popvar = [], [], [], []
            for (pkey, item), runs in d1.items():
                if len(runs) < 2 or item not in pv or len(runs[sorted(runs)[0]]) != k:
                    continue
                g = np.mean([runs[i] for i in sorted(runs)], axis=0)
                if item not in mpop or len(g) != len(mpop[item]):
                    continue
                vg, R1 = per_option_var(runs), len(runs)
                vp, R0 = pv[item]
                s = g - mpop[item]
                obs.append(float(s @ s))
                v = vg / R1 + vp / R0
                # The tracer's FULL noise energy: group term AND population
                # term, each over its own repeat count. The denominator must
                # carry the same terms the numerator subtracts.
                nvar.append(float(v.sum()))
                popvar.append(float((vp / R0).sum()))
                unb.append(float(s @ s - v.sum()))
            if not obs:
                continue
            n_neg = float(np.mean([x < 0 for x in unb]))
            r1 = float(np.sqrt(np.mean([x @ x for x in n1[k]])))
            p2 = n2.get(k)
            r2 = float(np.sqrt(np.mean([x @ x for x in p2]))) if p2 else None
            # CORRECTED denominators: tracer noise is var_group/R1 + var_pop/R0;
            # pair noise is var_pair/1 + var_pop/R0. The earlier version used
            # rms||d1||/2 and rms||d2||, both of which drop the population term,
            # which carries 29-62% of the tracer's noise variance.
            mean_nvar = float(np.mean(nvar))
            mean_pop = float(np.mean(popvar))
            den_tracer = float(np.sqrt(mean_nvar))
            den_pair = (float(np.sqrt(r2 ** 2 + mean_pop)) if r2 else None)
            so_med = float(np.sqrt(statistics.median(obs)))
            so = float(np.sqrt(float(np.mean(obs))))
            su = float(np.sqrt(max(float(np.mean(unb)), 0.0)))
            by_k[k] = {
                "observed_signal_l2": so, "unbiased_signal_l2": su,
                "n_cells": len(obs), "frac_unbiased_sq_negative": n_neg,
                "observed_signal_l2_median_basis": so_med,
                "tracer_snr_observed_median_basis": so_med / den_tracer,
                "pair_snr_observed_median_basis": ((so_med / den_pair)
                                                   if den_pair else None),
                "tracer_snr_observed_median_basis_group_only": 2 * so_med / r1,
                "rms_depth1_delta": r1, "rms_depth2_delta": r2,
                "tracer_noise_l2_full": den_tracer,
                "tracer_noise_l2_group_only": r1 / 2.0,
                "pop_share_of_tracer_noise_var": mean_pop / mean_nvar,
                "pair_noise_l2_full": den_pair,
                "tracer_snr_observed": so / den_tracer,
                "tracer_snr_corrected": su / den_tracer,
                "pair_snr_observed": (so / den_pair) if den_pair else None,
                "pair_snr_corrected": (su / den_pair) if den_pair else None,
                "tracer_snr_corrected_group_only_denominator": 2 * su / r1,
            }
            ps_o = "--" if den_pair is None else f"{so / den_pair:.2f}"
            ps_c = "--" if den_pair is None else f"{su / den_pair:.2f}"
            print(f"{fam + ' ' + arm:<26} {k:>3} {so:>8.4f} {su:>8.4f} | "
                  f"{so / den_tracer:>10.2f} {su / den_tracer:>11.2f} | "
                  f"{ps_o:>8} {ps_c:>9}   pop {mean_pop / mean_nvar:>5.1%}")
        summary[slug]["by_k"] = by_k

    tc = [v["tracer_snr_corrected"] for e in summary.values()
          for v in e["by_k"].values()]
    to = [v["tracer_snr_observed"] for e in summary.values()
          for v in e["by_k"].values()]
    pc = [v["pair_snr_corrected"] for e in summary.values()
          for v in e["by_k"].values() if v["pair_snr_corrected"] is not None]
    po = [v["pair_snr_observed"] for e in summary.values()
          for v in e["by_k"].values() if v["pair_snr_observed"] is not None]

    tom = [v["tracer_snr_observed_median_basis"] for e in summary.values()
           for v in e["by_k"].values()]
    pom = [v["pair_snr_observed_median_basis"] for e in summary.values()
           for v in e["by_k"].values() if v["pair_snr_observed_median_basis"]]

    print("\n" + "=" * 106)
    print("THE NUMBERS TO USE FROM HERE ON")
    print("-" * 106)
    print("  THREE BASES, and they are not the same number. Stating all three")
    print("  because switching between them silently is how the last error")
    print("  happened.")
    print("    median basis : signal = median over cells of ||s||")
    print("    RMS basis    : signal = sqrt(mean over cells of ||s||^2)")
    print("  ONLY the RMS basis admits the unbiased correction, because")
    print("  unbiasedness is a property of the MEAN of the squared distance.")
    print("  Everything downstream -- item 6's repeat counts -- uses the")
    print("  corrected RMS row.")
    print()
    print(f"  tracer SNR, observed, MEDIAN basis (in the committed doc): "
          f"{min(tom):.2f} - {max(tom):.2f}   median {np.median(tom):.2f}")
    print(f"  pair   SNR, observed, MEDIAN basis                       : "
          f"{min(pom):.2f} - {max(pom):.2f}   median {np.median(pom):.2f}")
    print()
    print(f"  tracer SNR, observed (biased UP) : {min(to):.2f} - {max(to):.2f}"
          f"   median {np.median(to):.2f}")
    print(f"  tracer SNR, FLOOR-CORRECTED      : {min(tc):.2f} - {max(tc):.2f}"
          f"   median {np.median(tc):.2f}")
    print(f"  pair   SNR, observed (biased UP) : {min(po):.2f} - {max(po):.2f}"
          f"   median {np.median(po):.2f}")
    print(f"  pair   SNR, FLOOR-CORRECTED      : {min(pc):.2f} - {max(pc):.2f}"
          f"   median {np.median(pc):.2f}")
    print()
    print("  The correction moves the true signal DOWN, never up. Every repeat")
    print("  count in the remedy costing must be computed against the corrected")
    print("  row, because the cost scales with the SQUARE of the shortfall.")

    out_path.write_text(json.dumps(
        {"_why": ("TV(4-run mean, 4-run mean) contains a noise floor and is "
                  "biased upward, so the steering ratio of 0.66-1.00 in "
                  "snr_spaces.json is an UPPER bound on the true SNR."),
         "_estimators": {
             "analytic_tv_floor": ("noise.analytic_tv_floor adapted to measured "
                                   "repeat variance; FIRST ORDER, over-corrects, "
                                   "so the corrected TV is a lower bound"),
             "unbiased_sq": ("noise.unbiased_sq_distinctiveness with multinomial "
                             "plug-in variance replaced by measured repeat "
                             "variance; UNBIASED, cells not clipped")},
         "_tracer_runs": TRACER_RUNS,
         # The run counts this calibration was computed on, so
         # scripts/check_run_basis.py can tell when the data underneath it has
         # moved. The committed 2026-09-17 version predates this field, and was
         # computed at four runs per depth -- established by recomputation in
         # results/pilot/separation_diagnosis.json, not by inference.
         "_run_basis": bases_for("results/gen", [s for s, _f, _a in ARMS]),
         "summary": {
             "tracer_snr_observed": [min(to), max(to), float(np.median(to))],
             "tracer_snr_corrected": [min(tc), max(tc), float(np.median(tc))],
             "pair_snr_observed": [min(po), max(po), float(np.median(po))],
             "pair_snr_corrected": [min(pc), max(pc), float(np.median(pc))],
             "tracer_snr_observed_median_basis": [min(tom), max(tom),
                                                  float(np.median(tom))],
             "pair_snr_observed_median_basis": [min(pom), max(pom),
                                                float(np.median(pom))],
             "_basis_note": ("median basis = median||s||; RMS basis = "
                             "sqrt(mean||s||^2). Only the RMS basis admits the "
                             "unbiased correction. Item 6 uses the corrected "
                             "RMS row.")},
         "results": summary}, indent=2, default=float) + "\n")
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
