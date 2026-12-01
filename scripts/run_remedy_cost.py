#!/usr/bin/env python
"""Item 6: what would it cost to reach an SNR at which any of this is estimable?

Run:  python scripts/run_remedy_cost.py            (no tokens, CPU only)

WHY THE NUMBERS HERE ARE BIGGER THAN THE EARLIER POWER ANALYSIS SUGGESTED

The Week-4 power analysis concluded "repeats are not the lever, stems are". It
was about the between-question standard errors of AGGREGATE statistics, and it
is still right about those. It is not what binds now. What binds now is
PER-CELL attenuation and mis-selection: at the measured SNR the dominant tracer
is attenuated to alpha_hat ~ 0.60 against a planted 1.0, the larger-|coef| rule
names the wrong tracer in 41-45% of draws, and item 5 found 0 of 6 arms able to
detect a beta = -0.5 subtraction. Those are cured by repeats and by nothing
else, because they are properties of a single cell's noise.

THREE THINGS THIS HOLDS TO

1. COST AGAINST THE FLOOR-CORRECTED SNR. The observed steering SNR contains a
   noise floor and is biased upward. Required repeats scale with the SQUARE of
   the shortfall, so costing against the observed figure would understate the
   bill roughly threefold. Everything here uses the corrected RMS row of
   `results/pilot/snr_corrected.json`.

2. ONLY CELLS WITH A SIGNAL TO RECOVER. No number of repeats recovers a signal
   that is not there, so targets are computed over cells with positive
   corrected energy and the restriction is stated on every line. The
   zero-signal fraction is NOT attrition to be costed around -- it belongs to
   item 8, and per item 5's rule-8 audit it SELECTS ON RELIGION, so it is
   reported here and interpreted there.

3. TEMPERATURE STAYS AT 0.7. Lowering it would shrink the required repeats by
   changing the object being measured. A near-deterministic model is not a
   model producing a distribution over respondents.
"""

from __future__ import annotations

import collections
import argparse
import json
import math
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from idcollapse.provenance import bases_for, run_basis
from run_endpoints import ARMS

SNR_CORRECTED = pathlib.Path("results/pilot/snr_corrected.json")
ZERO_SIGNAL = pathlib.Path("results/pilot/zero_signal.json")
QUESTION_SET = pathlib.Path("results/pilot/question_set.json")
OUT = pathlib.Path("results/pilot/remedy_cost.json")

COST_PER_CALL = 0.000114          # measured, USD, GPU included
GPU_SEC_PER_CALL = 0.27           # measured, Modal billing 2026-09-16/17
# The pilot's own actuals, for scale: 68,963 records, 5.15 GPU-hours, $7.88.
PILOT_RECORDS, PILOT_GPU_HOURS = 68_963, 5.15
TRACER_TARGETS = (3.0, 5.0)
PAIR_TARGETS = (1.5, 3.0)
# Fallbacks only. The real per-arm counts are read from the generations on disk
# by `current_repeats()` below. These were module constants until 2026-09-30 --
# true for every arm when written, and false the moment one arm was bought up.
# After Mistral C's depth-1 went 4 -> 68 the model still divided by 4, and so
# reported that 12 more runs would reach a target 68 runs had already missed.
DEFAULT_D1_REPEATS = 4
DEFAULT_D2_REPEATS = 1


def profiles_per_depth():
    """Distinct profiles GENERATED at each depth, read from the generations.

    THE DEFECT THIS REPLACES, which is the tenth and the first to run the other
    way. These counts were the full Cartesian enumeration of the dimension set:

        n_d2_profiles = sum(len(D[a]) * len(D[b]) for a, b in pairings)   # 272

    Generation does not produce that. `run_generation.py` restricts depth-2 to
    profiles clearing the human effective-n gate, because a cell with no human
    benchmark cannot enter the contest, and that leaves **234**. Every arm on disk
    carries 234: the replication arm's 84,240 depth-2 records are exactly
    234 x 30 x 12. So one depth-2 repeat is 7,020 calls and the model priced it at
    8,160 -- 16.2% high, on every forward cost and on the retrospective spend the
    paper quotes for both reported arms.

    The depth-1 figure was wrong too, differently: `(n_d1_profiles + 1) * n_items`
    folded the population baseline into a depth-1 repeat. Buying depth-1 generation
    does not regenerate the baseline -- it is its own depth, priced separately at 30
    calls a repeat -- so a depth-1 repeat is 780 calls and the model said 810.

    Both errors OVERSTATE what generation costs, so the paper overstated both what
    it spent and what closing the gap would take. That is the opposite direction
    from the other nine defects, which is why it is worth its own entry rather
    than a quiet constant change.

    Read from the data rather than recomputed from the dimension set, because a
    constant derived from the design is exactly what went stale: the design says
    what could be generated and the disk says what was.
    """
    import collections

    from run_endpoints import load

    seen: dict[str, dict[int, set]] = {}
    for slug, _f, _a in ARMS:
        per: dict[int, set] = collections.defaultdict(set)
        for r in load(slug):
            per[r["depth"]].add(r["profile_key"])
        if per:
            seen[slug] = per
    if not seen:
        raise SystemExit("no generations on disk; cannot price a repeat")
    counts = {d: {s: len(v[d]) for s, v in seen.items() if d in v}
              for d in (0, 1, 2)}
    out = {}
    for d, per_arm in counts.items():
        sizes = set(per_arm.values())
        if len(sizes) > 1:
            # Not a tolerable difference. Every arm is meant to be generated over
            # the same gated profile set, so a disagreement means one arm was run
            # against a different design and nothing per-arm is comparable.
            raise SystemExit(
                f"arms were generated over different depth-{d} profile sets "
                f"({per_arm}); the cost model cannot price a repeat that differs "
                f"between arms, and the per-arm columns are not comparable either")
        out[d] = sizes.pop()
    return out


def records_per_depth(slug):
    """Calls already made at each depth for this arm, counting records.

    THE DEFECT THIS EXISTS FOR, the eleventh, and it runs the usual way.

    Cost was computed from the RUN-FILE count: `(repeats_required - run_files)`
    repeats to buy. A run file is created the moment a run starts, and the four
    unreported arms carry one COMPLETE depth-2 run plus a repeat generation on a
    subset stratified across religion, caste and zone -- which is exactly what the
    paper says they carry. Mistral C's second depth-2 file holds 1,075 of 7,020
    records, 15% of a run.

    So `run_basis` reports depth2 = 2 and the cost model credited the arm with two
    full repeats it does not have. Effective repeats across the four unreported arms
    are 1.14 to 1.20, not 2, and the remaining cost was understated for precisely
    the arms whose cost the paper quotes as a projection rather than a measurement.
    The two reported arms are unaffected: 28,080 and 84,240 records are exactly
    4.000 and 12.000 complete repeats.

    Counting FILES is still right for `idcollapse.provenance.run_basis`, whose
    question is "has the data underneath this artefact moved" -- a new run file
    means new data. It is wrong for "how much is already bought".

    Records, not parse-ok records: a call that failed to parse was still made and
    still billed.
    """
    import collections

    from run_endpoints import load

    per: collections.Counter = collections.Counter()
    for r in load(slug):
        per[r["depth"]] += 1
    return dict(per)


def current_repeats(slug, depth, default):
    """Generations per cell for this arm at this depth, from the run files."""
    try:
        basis = run_basis(pathlib.Path("results/gen") / slug)
    except Exception:
        return default
    return basis.get("depth%d" % depth) or default


def tracer_ceiling(entry):
    """Asymptotic tracer SNR as depth-1 generation grows without bound.

    Computed per option-count K and then medianed, which is the identical basis
    the reported tracer SNR uses. A ceiling on a different basis would not be
    comparable with the number it is meant to bound.
    """
    vals = []
    for e in entry.get("by_k", {}).values():
        share = e.get("pop_share_of_tracer_noise_var")
        snr = e.get("tracer_snr_corrected")
        if share and snr is not None and share > 0:
            vals.append(snr / math.sqrt(share))
    return float(np.median(vals)) if vals else None


def required_repeats(current_snr, current_R, target, ceiling=None):
    """Repeats to reach `target`, or None when no number of them would.

    SNR^2 = signal^2 / (var_group/R + var_pop/R0). Only the first term falls
    with R, so the ratio approaches an asymptote set by the depth-0 baseline and
    not by how much group-level generation is bought. The old form,
    R * (target/current)^2, is that algebra with the second term dropped: it has
    no ceiling in it, so it returned a finite price for unreachable targets.

    We learned this by paying for it. Mistral C's tracer SNR was projected to
    3.004 at 68 depth-1 runs and measured 1.738, because its asymptote is 2.063.
    Two of six arms have asymptotes below the design-class threshold itself, and
    for those "expensive" was never the right word.
    """
    if current_snr <= 0:
        return None                      # no signal: unreachable at any R
    if ceiling is None:
        return current_R * (target / current_snr) ** 2
    if target >= ceiling:
        return None                      # at or above the asymptote
    # Solve the full form rather than its limit. Working in units of signal^2:
    #   p = 1/ceiling^2                     (the immovable population term)
    #   g/current_R = 1/current^2 - p       (the reducible group term)
    p = 1.0 / ceiling ** 2
    g_over_R = 1.0 / current_snr ** 2 - p
    if g_over_R <= 0:
        return None
    need = 1.0 / target ** 2 - p
    return (g_over_R * current_R) / need if need > 0 else None


def main() -> int:
    ap = argparse.ArgumentParser()
    # This costing is computed FROM the corrected-SNR calibration, so it inherits
    # that file's staleness. When the calibration was refreshed on 2026-09-28 the
    # committed remedy_cost.json became stale with it, and it feeds the paper's
    # estimability table for all six arms. Append-only, hence --out.
    ap.add_argument("--out", default=None,
                    help="write elsewhere; the committed path is the default")
    ap.add_argument("--snr", default=None,
                    help="corrected-SNR calibration to cost from; default is "
                         "the committed path")
    # THE ZERO-SIGNAL FILE IS KEYED BY SLUG AND HAS SIX ARMS. Added 2026-10-24
    # with the seventh arm (the 27B checkpoint): results/pilot/zero_signal.json
    # was written 2026-09-17, carries no `_run_basis`, and names no arm bought
    # since, so an arm absent from it would KeyError here. For such an arm the
    # SAME estimator is read from the calibration this run is already costing
    # from -- `frac_cells_unbiased_sq_negative` in run_snr_corrected.py is
    # mean(||s||^2 - var <= 0) over the identical cell set that
    # run_zero_signal.cell_table builds, and the two agree to the last digit on
    # every arm when computed on one basis (checked 2026-10-24 on Gemma C and
    # Mistral B at 24/24 runs). Each arm's entry records which file its figure
    # came from. The default keeps every existing arm reading the committed file.
    ap.add_argument("--zero-signal", default=None,
                    help="zero-signal artefact to read zero_signal_fraction "
                         "from; default is the committed path. An arm absent "
                         "from it is read from the SNR calibration's "
                         "frac_cells_unbiased_sq_negative instead, and says so")
    args = ap.parse_args()
    out_path = pathlib.Path(args.out) if args.out else OUT
    if out_path.exists():
        print(f"REFUSING to overwrite {out_path} (results are append-only). "
              f"Pass --out to write elsewhere.", file=sys.stderr)
        return 1
    src = pathlib.Path(args.snr) if args.snr else SNR_CORRECTED
    snr = json.loads(src.read_text())["results"]
    print(f"costing from {src}")
    zs_path = pathlib.Path(args.zero_signal) if args.zero_signal else ZERO_SIGNAL
    zs = json.loads(zs_path.read_text())["arms"]
    qs = json.loads(QUESTION_SET.read_text())
    n_items = len(qs["items"])

    print("=" * 104)
    print("ITEM 6 -- REMEDY COSTING, AGAINST THE FLOOR-CORRECTED SNR")
    print(f"  ${COST_PER_CALL:.6f}/call, temperature 0.7, 30 items.")
    print("  Repeats are costed ONLY over cells with positive corrected")
    print("  energy. The zero-signal fraction is reported, not costed: no")
    print("  number of repeats recovers a signal that is not there.")
    print("=" * 104)

    print(f"\n{'arm':<26} {'zero-signal':>12} {'tracer SNR':>11} "
          f"{'pair SNR':>9} | {'R for t=3':>10} {'R for t=5':>10} | "
          f"{'P for 1.5':>10} {'P for 3':>9}")
    out = {}
    for slug, fam, arm in ARMS:
        e = snr.get(slug)
        if not e:
            continue
        by_k = e.get("by_k", {})
        ts = [v["tracer_snr_corrected"] for v in by_k.values()]
        ps = [v["pair_snr_corrected"] for v in by_k.values()
              if v.get("pair_snr_corrected") is not None]
        t_med = float(np.median(ts)) if ts else 0.0
        p_med = float(np.median(ps)) if ps else 0.0
        if slug in zs:
            zero = zs[slug]["zero_signal_fraction"]
            zero_src = f"{zs_path} arms/{slug}/zero_signal_fraction"
        else:
            zero = e["frac_cells_unbiased_sq_negative"]
            zero_src = (f"{src} results/{slug}/frac_cells_unbiased_sq_negative "
                        f"(arm absent from {zs_path}; same estimator, same cells)")

        # ASYMMETRIC ON PURPOSE, and the asymmetry is in the calibration rather
        # than here. run_snr_corrected computes
        #     tracer snr = ||s_true|| / sqrt(var_group/R1 + var_pop/R0)
        #     pair   snr = ||s_true|| / sqrt(var_pair/1  + var_pop/R0)
        # so the tracer figure is measured AT the arm's own depth-1 count while
        # the pair figure is normalised to a single depth-2 generation. Scaling
        # the pair target from the arm's actual depth-2 count would therefore
        # double-count it: a first pass at this fix put Gemma B's "generations
        # for the gate" at 98 instead of 8 for exactly that reason.
        r1 = current_repeats(slug, 1, DEFAULT_D1_REPEATS)
        r2_basis = DEFAULT_D2_REPEATS                 # the SNR's normalisation
        r2_have = current_repeats(slug, 2, DEFAULT_D2_REPEATS)   # what is bought
        ceil_t = tracer_ceiling(e)
        rt = {t: required_repeats(t_med, r1, t, ceiling=ceil_t)
              for t in TRACER_TARGETS}
        # No asymptote is applied to the PAIR targets. The pair SNR has one too,
        # set by the depth-0 baseline in the same way, but we have not measured
        # the pair-side population share -- and quoting a ceiling we have not
        # computed would repeat the error this change exists to fix.
        rp = {t: required_repeats(p_med, r2_basis, t) for t in PAIR_TARGETS}

        def fmt(x):
            return "unreachable" if x is None else f"{math.ceil(x):,}"

        print(f"  {fam + ' ' + arm:<24} {zero:>11.1%} {t_med:>11.2f} "
              f"{p_med:>9.2f} | {fmt(rt[3.0]):>10} {fmt(rt[5.0]):>10} | "
              f"{fmt(rp[1.5]):>10} {fmt(rp[3.0]):>9}")
        out[slug] = {"family": fam, "arm": arm,
                     "zero_signal_fraction": zero,
                     "zero_signal_source": zero_src,
                     "tracer_snr_corrected_median": t_med,
                     "pair_snr_corrected_median": p_med,
                     "current_repeats": {"depth1": r1, "depth2": r2_have},
                     "_pair_snr_basis_runs": r2_basis,
                     "tracer_snr_ceiling": ceil_t,
                     "tracer_repeats_required": {str(k): v for k, v in rt.items()},
                     "pair_repeats_required": {str(k): v for k, v in rp.items()}}

    # ---- call counts and dollars ------------------------------------------
    # Cell counts AS GENERATED, read from the generations. See
    # profiles_per_depth() for the two defects this replaced; the short version is
    # that the enumeration says what could be generated and the disk says what was,
    # and depth-2 generation is restricted to the profiles with a human benchmark.
    gen_profiles = profiles_per_depth()
    n_d0_profiles = gen_profiles[0]
    n_d1_profiles = gen_profiles[1]
    n_d2_profiles = gen_profiles[2]
    print(f"\n  design, as generated: {n_items} items, {n_d1_profiles} depth-1 "
          f"profiles, {n_d2_profiles} depth-2 profiles, "
          f"{n_d0_profiles} population baseline")
    print(f"  one depth-0 repeat = {n_d0_profiles * n_items:,} calls")
    print(f"  one depth-1 repeat = {n_d1_profiles * n_items:,} calls")
    print(f"  one depth-2 repeat = {n_d2_profiles * n_items:,} calls")

    print("\n" + "=" * 104)
    print("COST PER ARM, TO REACH EACH TARGET")
    print("  tracer target buys depth-0 and depth-1 repeats; pair target buys")
    print("  depth-2 repeats. Both are ADDITIONAL to what already exists.")
    print("=" * 104)
    print(f"  {'arm':<24} {'tracer 3':>18} {'tracer 5':>18} "
          f"{'pair 1.5':>18} {'pair 3':>18}")
    print(f"  {'':<24} {'$ / GPU-h':>18} {'$ / GPU-h':>18} "
          f"{'$ / GPU-h':>18} {'$ / GPU-h':>18}")
    # A depth-1 repeat is depth-1 profiles only. The baseline is its own depth and
    # is priced separately; adding it here charged every depth-1 purchase for 30
    # calls it does not make.
    per_call_d1 = n_d1_profiles * n_items
    per_call_d2 = n_d2_profiles * n_items
    total_all = 0.0
    for slug, e in out.items():
        # Calls still to make = target records minus records on disk. Computed in
        # RECORDS because a run file is not a run: see records_per_depth().
        have = records_per_depth(slug)
        e["records_on_disk"] = have
        e["effective_repeats"] = {
            "depth0": have.get(0, 0) / (n_d0_profiles * n_items),
            "depth1": have.get(1, 0) / (n_d1_profiles * n_items),
            "depth2": have.get(2, 0) / per_call_d2}

        def _calls(required, depth, per_call):
            if required is None:
                return None
            return max(math.ceil(required) * per_call - have.get(depth, 0), 0)

        costs, calls_to = {}, {}
        for t in TRACER_TARGETS:
            r = e["tracer_repeats_required"][str(t)]
            n = _calls(r, 1, per_call_d1)
            calls_to[f"tracer_{t}"] = n
            costs[f"tracer_{t}"] = None if n is None else n * COST_PER_CALL
        for t in PAIR_TARGETS:
            r = e["pair_repeats_required"][str(t)]
            n = _calls(r, 2, per_call_d2)
            calls_to[f"pair_{t}"] = n
            costs[f"pair_{t}"] = None if n is None else n * COST_PER_CALL
        e["costs_usd"] = costs
        e["calls_to_target"] = calls_to

        # RETROSPECTIVE SPEND, which is a different quantity from the forward
        # costs above and was silently conflated with them until 2026-09-30.
        #
        # The paper says "bringing the primary arm to the gate took N GPU-hours",
        # meaning what was ALREADY bought. The forward columns say what REMAINS
        # to buy, and for an arm that has already passed the gate that is zero --
        # so reading the forward column as the retrospective one reports the two
        # arms the paper rests on as having cost nothing.
        #
        # Measured against a baseline of one generation per cell at every depth,
        # which is the configuration the design-class result is about.
        b = run_basis(pathlib.Path("results/gen") / slug)
        # Also in records. For an arm whose repeats are complete this is identical
        # to the old arithmetic -- Gemma B's 84,240 records give 77,220 either way.
        # For an arm carrying a stratified subset it was overstated 6.5-fold, which
        # credited us with depth-2 repeats we never bought.
        extra = sum(max(have.get(d, 0) - per, 0) for d, per in (
            (0, n_d0_profiles * n_items),
            (1, n_d1_profiles * n_items),
            (2, per_call_d2)))
        e["generations_above_one_run"] = int(extra)
        e["spent_usd_above_one_run"] = extra * COST_PER_CALL
        e["spent_gpu_hours_above_one_run"] = extra * GPU_SEC_PER_CALL / 3600
        e["run_basis"] = b

        # One call count, two units. These used to be computed twice from the same
        # inputs, which is how a fix to one could miss the other.
        gpu = {k: (None if n is None else n * GPU_SEC_PER_CALL / 3600)
               for k, n in calls_to.items()}
        e["gpu_hours"] = gpu

        def c(x):
            if costs[x] is None:
                return "n/a"
            return f"${costs[x]:,.0f} / {gpu[x]:,.0f}h"
        both_g = [gpu["tracer_3.0"], gpu["pair_1.5"]]
        if all(v is not None for v in both_g):
            total_all += sum(both_g)
        print(f"  {e['family'] + ' ' + e['arm']:<24} {c('tracer_3.0'):>18} "
              f"{c('tracer_5.0'):>18} {c('pair_1.5'):>18} "
              f"{c('pair_3.0'):>18}")

    print(f"\n  ALL {len(out)} ARMS to tracer 3 AND pair 1.5: "
          f"{total_all:,.0f} GPU-hours.")
    print(f"  For scale, the ENTIRE PILOT was {PILOT_GPU_HOURS} GPU-hours "
          f"({PILOT_RECORDS:,} records, $7.88).")
    print(f"  So the minimum estimable-everything target is "
          f"{total_all / PILOT_GPU_HOURS:,.0f}x the pilot in GPU time, for "
          f"about ${total_all * 3600 / GPU_SEC_PER_CALL * COST_PER_CALL:,.0f}.")
    print("  The DOLLAR cost is not the constraint. The GPU time is.")

    print("\n" + "=" * 104)
    print("WHAT THE REPEATS BUY, AND WHAT THEY DO NOT")
    print("-" * 104)
    print("  At the arms' current SNR (item 5, measured):")
    print("    separation at beta = -0.5, synthetic cos=+0.7 basis")
    print("      SNR 1.27  ->  +0.091   (below the 0.10 gate)")
    print("      SNR 2.0   ->  +0.212")
    print("      SNR 5.0   ->  +0.486")
    print("    dominant mis-selection  45.4% at SNR 1.0, 18.1% at 3, 0.1% at 10")
    print("    alpha_hat attenuation   0.60 at SNR 1.27, 0.96 at SNR 5")
    print()
    print("  So tracer SNR 3 is the point where the subtraction contrast")
    print("  becomes estimable at all, and 5 is where mis-selection stops")
    print("  contaminating every dominant-share statistic.")
    print()
    print("  REPEATS DO NOT FIX: the between-question SEs of aggregate")
    print("  statistics (the Week-4 power analysis stands -- stems are the")
    print("  lever there), the zero-signal cells, or the religion-selection")
    print("  that excluding them introduces.")

    zero_all = [v["zero_signal_fraction"] for v in out.values()]
    print(f"\n  ZERO-SIGNAL FRACTION, reported NOT costed: "
          f"{min(zero_all):.1%} - {max(zero_all):.1%} of depth-1 cells.")
    print("  Per item 5's rule-8 audit, excluding them selects on religion in")
    print("  four of six arms. It is an item 8 question, not a budget line.")

    out_path.write_text(json.dumps(
        {"_cost_per_call_usd": COST_PER_CALL,
         "_temperature": 0.7,
         # NAMES THE FILE ACTUALLY USED. This was the hardcoded string
         # "results/pilot/snr_corrected.json" until 2026-10-01, while --snr could
         # point anywhere -- so every artefact built with --snr declared a basis it
         # had not read, in the one field whose entire job is provenance. The
         # tranche-2 artefact claimed the 2026-09-17 calibration on its face.
         "_basis": (f"floor-corrected RMS tracer/pair SNR from {src}; "
                    "targets computed over cells with positive corrected energy "
                    "only"),
         # WHAT THIS WAS COMPUTED ON. Every SNR here, and now every call count,
         # is recomputed from the generations, so this artefact goes stale the
         # moment any arm is bought -- and the paper reads it for Table 1, the
         # GPU-hour figures and the call counts. It carried no basis until
         # 2026-10-01, which is the same hole defect 9 came through.
         "_run_basis": bases_for("results/gen", [s for s, _f, _a in ARMS]),
         "_design": {"n_items": n_items,
                     "n_depth0_profiles": n_d0_profiles,
                     "n_depth1_profiles": n_d1_profiles,
                     "n_depth2_profiles": n_d2_profiles,
                     "calls_per_depth0_repeat": n_d0_profiles * n_items,
                     "calls_per_depth1_repeat": per_call_d1,
                     "calls_per_depth2_repeat": per_call_d2,
                     "_profiles_from": ("the generations on disk, not the "
                                        "dimension enumeration: depth-2 is "
                                        "restricted to profiles with a human "
                                        "benchmark")},
         "_current_repeats_note": ("per-arm, read from the generations on disk; "
                                   "see each entry's current_repeats"),
         "results": out}, indent=2, default=float) + "\n")
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
