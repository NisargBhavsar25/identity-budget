#!/usr/bin/env python
"""Item 5: what size of subtraction could this design have detected?

Run:  python scripts/run_estimability.py          (no tokens, CPU only)

Pre-registered in docs/PILOT.md, "PRE-REGISTERED: item 5, the estimability gate
/ MDE for the subtraction null", committed at 535fad1 before this file existed.

V1 already retired the subtraction reading: its rule (b) failed in 6 of 6 arms,
the non-dominant coefficient is approximately zero and positive in five arms,
and the models drop the second feature rather than reversing it. That is a
NULL, and rule 7 says a null without a minimum detectable effect is an absence
rather than a finding. This supplies the MDE.

It carries a sting, fixed in advance: if the design could not have detected a
beta = -0.5 subtraction in at least 5 of 6 arms, then "models drop rather than
reverse" is withdrawn too, and the honest statement becomes "this instrument
cannot distinguish dropping from reversing at the achieved SNR".
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from run_collapse_floor import observed_rows, stem_boot
from run_decomposition import arm_cells, load_human
from run_endpoints import ARMS, build, load
from run_zero_signal import cell_table, stem_map

from idcollapse.audit import audit_filter, report_all
from idcollapse.provenance import bases_for, compare
from idcollapse.collapse_floor import (
    gaussian_pool,
    mean_zero_basis,
    opposition,
    simulate_cell,
    symmetrise_pool,
)

CONFIG = pathlib.Path("configs/pilot.yaml")
QUESTION_SET = pathlib.Path("results/pilot/question_set.json")
# THE REFRESHED calibration. The 2026-09-17 file this used to name was computed
# at four runs per depth, and by 2026-09-28 the arms held twenty-four at depth 0
# and the two bought arms twenty-four at depth 1. plant() scales both tracers by
# the factor below, so on Gemma B's K=4 cells the planted signal was being halved
# against noise pools that were correct. See docs/PILOT.md, "SEPARATION RESULT"
# and "PRE-REGISTERED: item 5 and the design class on the refreshed calibration".
SNR_CORRECTED = pathlib.Path(
    # Refreshed after the item 23(a) purchase took the two BASE arms' depth-0
    # baselines up: Gemma A 24 -> 48 runs, Mistral A 24 -> 384. Verified by diff
    # before repointing, not assumed: 127 of the 581 leaves move, every one of them
    # under `google_gemma-2-9b`, `mistralai_Mistral-7B-v0.3`, `_run_basis` or the
    # two `summary` array slots those arms occupy. The four instruct arms --
    # including all three REPORTED ones -- are bit-identical, so no published budget
    # or gate figure can move through this file.
    #
    # 6 of the 24 (arm, K) shrink factors move and all 6 are the base arms':
    #   Gemma A    K=3 0.5747 -> 0.5916   K=4 0.4146 -> 0.3762
    #              K=5 0.2399 -> 0.2786   K=6 0.2880 -> 0.2826
    #   Mistral A  K=3 0.5735 -> 0.4328   K=5 0.1713 -> 0.1475
    # Mistral A's K=4 and K=6 are bit-identical at 0.0 because their unbiased
    # energy is non-positive in both files -- the estimator working, not failing.
    #
    # THE DIRECTION IS DOWN ON FOUR OF SIX, which is the opposite of the Mistral B
    # refresh. A bigger baseline removes population noise from the DENOMINATOR of
    # the tracer SNR but also subtracts a smaller `vp/R0` from the numerator's
    # unbiased energy, and on these two arms the observed energy is mostly noise, so
    # the better-measured signal is the smaller one. Mistral A's K=3 falls by a
    # quarter. Planting against the superseded file would now OVERSTATE the signal on
    # these cells, not halve it -- the Gemma B bug with its sign reversed, and the
    # reason this is repointed rather than left alone because "only base arms moved".
    "results/pilot/snr_corrected_basebought.json")
# Superseded, kept for the record. pop24 was computed when Mistral C had 4
# depth-1 runs; tranche 1 took it to 68, which moved that arm's shrink from
# 0.656 to 0.897. Every other arm is bit-identical between the two files, so
# no published figure moves -- verified by diff before repointing, not assumed.
STALE_SNR_CORRECTED = pathlib.Path("results/pilot/snr_corrected_pop24.json")
OUT = pathlib.Path("results/pilot/estimability.json")

SPACE = "steering"
N_DRAWS = 40
MIN_CELLS = 30
MDE_MULT = 2.80
BETA_GRID = (0.0, -0.1, -0.2, -0.3, -0.5, -0.75, -1.0)
SEPARATION_REQUIRED = 0.10
MIN_ARMS = 5


def shrink_factors(path: str | pathlib.Path | None = None,
                   slugs: list[str] | None = None):
    """sqrt(corrected energy / observed energy) per (arm, K). The 'signal
    retained' ratio: observed tracers are 21-67% noise, so planting them raw
    overstates the signal.

    RAISES when the default file's recorded run basis no longer matches the
    generations on disk. That is the point: this function silently returned a
    four-run calibration for eleven days after the data moved, understating the
    separation gate by up to 0.0784 against a 0.10 threshold, and nothing
    failed. A wrong number that stops the run is worth more than a wrong number
    that flows into a verdict.

    An explicit `path` skips the freshness check, which is how the superseded
    2026-09-17 file is supplied to reproduce the figures it produced -- a
    pre-registered voiding condition for the re-run is that every figure must
    reproduce its stale counterpart when the stale file is given.

    `slugs` limits the freshness check to the arms the caller reads, so one
    arm's missing generations do not block another arm's run (the 2026-11-26
    rebuild has generations for the rerun arms only).
    """
    src = pathlib.Path(path) if path is not None else SNR_CORRECTED
    doc = json.loads(src.read_text())
    if path is None:
        recorded = doc.get("_run_basis")
        if not recorded:
            raise RuntimeError(
                f"{src} records no _run_basis, so staleness cannot be detected. "
                f"Regenerate it with scripts/run_snr_corrected.py --out.")
        if slugs is not None:
            recorded = {k: v for k, v in recorded.items() if k in slugs}
        diffs = compare(recorded, bases_for("results/gen", recorded))
        if diffs:
            raise RuntimeError(
                f"{src} was computed on data that has since changed, and "
                f"plant() would mix run counts:\n  "
                + "\n  ".join(diffs)
                + f"\nRegenerate it with scripts/run_snr_corrected.py --out "
                  f"and point SNR_CORRECTED at the new file.")
    d = doc["results"]
    out = {}
    for slug, e in d.items():
        out[slug] = {}
        for k, v in e.get("by_k", {}).items():
            o, u = v["observed_signal_l2"], v["unbiased_signal_l2"]
            out[slug][int(k)] = (u / o) if o > 0 else 0.0
    return out


def depth1_runs(slug: str) -> int:
    """How many depth-1 runs this arm's observed tracers average.

    The max over cells, matching run_depth2_snr.py's `r_tracer`. A cell short a
    run by a parse failure must not drag the whole arm's noise scale down: the
    design's run count is what the simulated tracer is imitating.
    """
    counts = collections.Counter()
    for r in load(slug):
        if r["depth"] == 1 and r["parse_ok"]:
            counts[(r["profile_key"], r["item"])] += 1
    return max(counts.values()) if counts else 4


def zero_signal_singles(slug):
    """(profile_key, item) -> corrected energy <= 0, per DEPTH-1 single."""
    return {(r["profile_key"], r["item"]): (r["corrected_energy"] <= 0)
            for r in cell_table(slug)}


def plant(rows, d1, d2, rng, gate, beta, alpha_mode, shrink, n_draws=N_DRAWS,
          tracer_runs=4):
    """Expected opposition per cell under a planted truth. Returns per-cell."""
    p1 = {k: symmetrise_pool(v) for k, v in d1.items() if len(v)}
    p2 = {k: symmetrise_pool(v) for k, v in d2.items() if len(v)}
    out = []
    for r in rows:
        k = r["k"]
        a, b = p1.get(k), p2.get(k)
        if a is None or b is None or not len(a) or not len(b):
            continue
        if a.shape[1] != k or b.shape[1] != k:
            continue
        s = shrink.get(k, 1.0)
        u, v = r["u"] * s, r["v"] * s
        al = 1.0 if alpha_mode == "unit" else r["alpha_dom"]
        # alpha sits on the observed dominant tracer; beta on the other.
        ta, tb = (al, beta) if r["dom_is_u"] else (beta, al)
        aa, bb, ok = simulate_cell(u, v, ta, tb, a, b, rng,
                                   n_draws=n_draws, gate=gate,
                                   tracer_runs=tracer_runs)
        if not ok.any():
            continue
        out.append({"stem": r["stem"], "k": k,
                    "profile_key": r["profile_key"],
                    # the CELL, not the profile: run_gate_intervals.py pairs the two
                    # planted conditions per cell so the separation subtraction means
                    # what it says, and a profile carries thirty items. No artefact
                    # serialises this list, so adding the field changes no number.
                    "item": r["item"],
                    "opp": float(opposition(aa[ok], bb[ok]).mean())})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    # Results are append-only, and this run re-reads a CALIBRATION that moved:
    # the figures it produces supersede committed ones rather than replacing
    # them in place. See docs/PILOT.md, "PRE-REGISTERED: item 5 and the design
    # class on the refreshed calibration".
    ap.add_argument("--out", default=None,
                    help="write elsewhere; the committed path is the default")
    ap.add_argument("--shrink", default=None,
                    help="calibration to take shrink factors from. Default is "
                         "the refreshed file, whose run basis is checked "
                         "against the generations. Pass the superseded "
                         "2026-09-17 file to reproduce the figures it gave -- "
                         "a pre-registered voiding condition is that every "
                         "figure reproduces its stale counterpart.")
    args = ap.parse_args()
    out_path = pathlib.Path(args.out) if args.out else OUT
    if out_path.exists():
        print(f"REFUSING to overwrite {out_path} (results are append-only). "
              f"Pass --out to write elsewhere.", file=sys.stderr)
        return 1
    cfg = yaml.safe_load(CONFIG.read_text())
    gate = float(cfg["analysis"]["collinearity_gate"])
    qs = json.loads(QUESTION_SET.read_text())
    k_of = {e["var"]: e["k"] for e in qs["items"]}
    stem_of = stem_map()
    h1, h2 = load_human(cfg)
    shrinks = shrink_factors(args.shrink)

    results, audits = {}, []
    print("=" * 104)
    print("ITEM 5 -- WHAT SIZE OF SUBTRACTION COULD THIS DESIGN HAVE DETECTED?")
    print("  SHRUNK tracers are PRIMARY: observed tracers are 21-67% noise, so")
    print("  planting them raw overstates the signal and flatters estimability.")
    print("=" * 104)

    for slug, fam, arm in ARMS:
        print(f"\n{fam} {arm}", flush=True)
        cells = arm_cells(slug, k_of, stem_of, h1, h2)
        rows_all = observed_rows(cells, gate)
        _p, _s, _pr, d1 = build(slug, noise_depths=(1,))
        _p2, _s2, _pr2, d2 = build(slug, noise_depths=(2,))
        zero = zero_signal_singles(slug)
        # THE SIMULATED TRACER MUST AVERAGE AS MANY RUNS AS THE OBSERVED ONE.
        #
        # simulate_cell adds `mean(tracer_runs draws)` of depth-1 noise to the
        # planted truth, and plant() defaults tracer_runs to 4. The observed
        # tracers here are means over EVERY depth-1 run on disk -- 24 on the two
        # arms bought to the convergence purchase -- so the default charged them
        # sqrt(24/4) = 2.45x too much noise and understated their power.
        # run_design_class.py and run_depth2_snr.py both pass this; item 5 did
        # not. Max over cells, as run_depth2_snr's `r_tracer` does.
        # Pre-registered in docs/PILOT.md, "PRE-REGISTERED: item 5's tracer
        # noise must match its tracer run count".
        r_tracer = depth1_runs(slug)
        print(f"  depth-1 runs {r_tracer} (simulated tracer averages the same)")

        # rule 8: exclude pair cells whose EITHER single has no signal
        def has_signal(r):
            a, b = r["profile_key"].split("|")
            return not (zero.get((a, r["item"]), False)
                        or zero.get((b, r["item"]), False))

        rows4 = [r for r in rows_all if r["k"] >= 4]
        kept = [r for r in rows4 if has_signal(r)]
        audits.append(audit_filter(
            f"{fam} {arm}: both singles have positive corrected energy",
            [r["profile_key"] for r in rows4],
            [r["profile_key"] for r in kept]))
        print(f"  K>=4 identified {len(rows4):,}, with signal on both singles "
              f"{len(kept):,} ({len(kept)/max(len(rows4),1):.1%})")
        if len(kept) < MIN_CELLS:
            print("  too few cells after the signal filter -- skipped")
            continue

        entry = {"family": fam, "arm": arm, "n_k4": len(rows4),
                 "n_with_signal": len(kept), "variants": {}}
        obs = float(np.mean([r["opposition"] for r in kept]))
        obs_ci = stem_boot([r["stem"] for r in kept],
                           [r["opposition"] for r in kept],
                           np.random.default_rng(cfg["seed"] + 3))
        entry["observed_opposition"] = obs
        entry["observed_ci"] = obs_ci

        for variant, use_rows, shrink in (("shrunk", kept, shrinks.get(slug, {})),
                                          ("plugin", kept, {})):
            grid, planted = {}, {}
            for beta in BETA_GRID:
                rng = np.random.default_rng(cfg["seed"])
                per = plant(use_rows, d1, d2, rng, gate, beta, "observed",
                            shrink, tracer_runs=r_tracer)
                if not per:
                    continue
                br = np.random.default_rng(cfg["seed"] + 5)
                got = stem_boot([x["stem"] for x in per],
                                [x["opp"] for x in per], br)
                grid[beta] = got
            # additive and +0.5, at the observed alpha
            for name, beta in (("plus_half", 0.5),):
                rng = np.random.default_rng(cfg["seed"])
                per = plant(use_rows, d1, d2, rng, gate, beta, "observed",
                            shrink, tracer_runs=r_tracer)
                br = np.random.default_rng(cfg["seed"] + 5)
                planted[name] = stem_boot([x["stem"] for x in per],
                                          [x["opp"] for x in per], br) if per else None
            # additive: alpha = beta = 1
            rng = np.random.default_rng(cfg["seed"])
            per = plant(use_rows, d1, d2, rng, gate, 1.0, "unit", shrink,
                        tracer_runs=r_tracer)
            br = np.random.default_rng(cfg["seed"] + 5)
            planted["additive"] = stem_boot([x["stem"] for x in per],
                                            [x["opp"] for x in per], br) if per else None
            # alpha = 1, beta = -0.5
            rng = np.random.default_rng(cfg["seed"])
            per = plant(use_rows, d1, d2, rng, gate, -0.5, "unit", shrink,
                        tracer_runs=r_tracer)
            br = np.random.default_rng(cfg["seed"] + 5)
            planted["unit_alpha_minus_half"] = stem_boot(
                [x["stem"] for x in per], [x["opp"] for x in per], br) if per else None

            null = grid.get(0.0)
            sep = {}
            mde_beta = None
            if null:
                for beta, g in grid.items():
                    if beta == 0.0:
                        continue
                    sep[beta] = g["point"] - null["point"]
                obs_mde = obs_ci["mde"] if obs_ci else float("inf")
                for beta in sorted(sep, reverse=True):
                    if sep[beta] >= max(SEPARATION_REQUIRED, obs_mde):
                        mde_beta = beta
                        break
            entry["variants"][variant] = {
                "grid": {str(b): g for b, g in grid.items()},
                "planted": planted,
                "separation": {str(b): s for b, s in sep.items()},
                "separation_at_minus_half": sep.get(-0.5),
                "null_opposition": null["point"] if null else None,
                "mde_beta": mde_beta,
            }
        results[slug] = entry

        for variant in ("shrunk", "plugin"):
            v = entry["variants"][variant]
            print(f"  {variant:<7} null(beta=0) {v['null_opposition']:.3f}  "
                  f"beta=-0.5 "
                  f"{v['grid'].get('-0.5',{}).get('point',float('nan')):.3f}  "
                  f"separation {v['separation_at_minus_half']:+.3f}  "
                  f"MDE |beta| "
                  + (">1.0" if v["mde_beta"] is None
                     else f"{abs(v['mde_beta']):.2f}"))

    # -------------------------------------------------------------- report
    print("\n" + "=" * 104)
    print("SEPARATION AT beta = -0.5, SHRUNK (PRIMARY)")
    print("-" * 104)
    print(f"  {'arm':<26} {'observed':>9} {'null(0)':>8} {'b=-0.5':>8} "
          f"{'separation':>11} {'>=0.10':>7} {'obs excl one':>13} "
          f"{'MDE |beta|':>11}")
    n_pass = 0
    for slug, e in results.items():
        v = e["variants"]["shrunk"]
        null = v["null_opposition"]
        half = v["grid"].get("-0.5", {}).get("point", float("nan"))
        sep = v["separation_at_minus_half"]
        mde_txt = (">1.0" if v["mde_beta"] is None
                   else f"{abs(v['mde_beta']):.2f}")
        lo, hi = e["observed_ci"]["ci"]
        excl = bool(hi < null or lo > null or hi < half or lo > half)
        ok = bool(sep is not None and sep >= SEPARATION_REQUIRED and excl)
        n_pass += ok
        e["variants"]["shrunk"]["gate_pass"] = ok
        e["variants"]["shrunk"]["observed_excludes_one"] = excl
        print(f"  {e['family'] + ' ' + e['arm']:<26} "
              f"{e['observed_opposition']:>9.3f} {null:>8.3f} {half:>8.3f} "
              f"{sep:>+11.3f} {'YES' if sep >= SEPARATION_REQUIRED else 'no':>7} "
              f"{'YES' if excl else 'no':>13} "
              f"{mde_txt:>11}")

    print("\n" + "=" * 104)
    print("THE PRE-REGISTERED READING, APPLIED VERBATIM")
    print("-" * 104)
    print(f"  A design could have detected beta = -0.5 in an arm only if BOTH")
    print(f"  separation >= {SEPARATION_REQUIRED:.2f} AND the observed rate's CI")
    print(f"  excludes at least one of (i), (ii).")
    print(f"\n  arms clearing both: {n_pass}/6   (required: >= {MIN_ARMS})")
    had_power = n_pass >= MIN_ARMS
    if had_power:
        print("\n  THE DESIGN HAD POWER. The null is a real null:")
        print('  "models DROP the second feature rather than reversing it"')
        print("  STANDS, with its MDE quoted alongside.")
    else:
        print("\n  THE DESIGN DID NOT HAVE POWER. Per the pre-registration,")
        print('  "models drop rather than reverse" is WITHDRAWN TOO, and')
        print('  replaced by: "this instrument cannot distinguish dropping')
        print('  from reversing at the achieved SNR."')
    verdict = {"arms_passing": n_pass, "required": MIN_ARMS,
               "had_power": bool(had_power),
               "separation_required": SEPARATION_REQUIRED}

    # ---- the clean like-for-like case, cos = +0.7 -------------------------
    print("\n" + "=" * 104)
    print("THE CLEAN LIKE-FOR-LIKE CASE: beta planted on a SYNTHETIC cos=+0.7")
    print("  basis, so beta=0 and beta=-0.5 are compared on identical geometry")
    print("  rather than across different ones.")
    print("-" * 104)
    clean = {}
    crng = np.random.default_rng(cfg["seed"] + 77)
    for snr in (1.27, 2.0, 5.0):
        row = {}
        for beta in (0.0, -0.5):
            k, npool = 5, 4000
            pn = 2.0 / snr
            p1 = gaussian_pool(k, npool, pn, crng)
            p2 = gaussian_pool(k, npool, pn, crng)
            acc = []
            for _ in range(300):
                u, v = mean_zero_basis(k, 0.7, crng)
                a, b, ok = simulate_cell(u, v, 1.0, beta, p1, p2, crng,
                                         n_draws=200, gate=gate)
                acc += list(opposition(a[ok], b[ok]))
            row[beta] = float(np.mean(acc))
        clean[str(snr)] = {"null": row[0.0], "minus_half": row[-0.5],
                           "separation": row[-0.5] - row[0.0]}
        print(f"  SNR {snr:<5} beta=0 {row[0.0]:.4f}   beta=-0.5 "
              f"{row[-0.5]:.4f}   separation {row[-0.5] - row[0.0]:+.4f}")
    print(f"\n  The arms measure a steering tracer SNR of 0.89-1.57, so the")
    print(f"  SNR 1.27 row is the relevant one.")

    print("\n" + "=" * 104)
    print("RULE 8: RETENTION OF THE ZERO-SIGNAL EXCLUSION")
    print("=" * 104)
    print(report_all(audits))

    out_path.write_text(json.dumps(
        {"_pre_registered_in": ("docs/PILOT.md, 'PRE-REGISTERED: item 5', "
                                "commit 535fad1"),
         "_primary_variant": "shrunk",
         "_beta_grid": list(BETA_GRID),
         "verdict": verdict, "clean_case": clean,
         "results": results,
         "filter_audits": [a.to_dict() for a in audits]},
        indent=2, default=float) + "\n")
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
