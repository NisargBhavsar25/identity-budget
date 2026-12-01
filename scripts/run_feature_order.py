#!/usr/bin/env python
"""Rule 9: does the identity budget move when the prompt reverses the features?

Pre-registered in docs/PILOT.md, "F. BUY: the feature-order control", with the
2026-09-28 amendment and its correction. Written after the generation because the
pre-registration is the contract; the readings below are copied from it, not
chosen now.

WHY THIS IS REQUIRED RATHER THAN OPTIONAL

An earlier version of the limitations section argued the missing control was
contained, because `alpha + beta` is symmetric under exchanging the two features.
That is a symmetry of the least-squares FIT at a fixed `s_AB`. It says nothing
about whether `s_AB` itself moves when the prompt names A before B. If the model
attends differently to the first feature named, the measured pair vector changes
and the budget changes with it. The budget is not protected.

THE DESIGN ISOLATES EXACTLY THAT

Both orders share the same depth-0 population and the same depth-1 tracers: a
single-feature profile has no order to reverse. So the regressors are held in
CANONICAL FEATURE ORDER for both arms and only the regressand differs. The
paired difference is then attributable to `s_AB` and to nothing else, which is
the quantity the pre-registration says is at risk.

THE READINGS, from the pre-registration

  CONTAINED -- the paired order effect is below the budget's own MDE. The
    headline stands as measured and the effect is reported with its MDE.
  MATERIAL -- the order effect exceeds the MDE. The headline becomes the
    order-averaged budget and the effect appears beside the gap, not in a
    footnote.

THE ORDER-AVERAGED BUDGET IS THE HEADLINE IN BOTH CASES. We are not choosing
whichever order is more favourable, and that was committed before these numbers
existed.

Amendment 1: the reversed arm must clear pair SNR >= 1.5 and separation >= 0.10
before its budget is compared to anything. Missing either returns NOT ESTIMABLE
and no order effect is reported in either direction.

Amendment 2: the slot-tracking diagnostic is UNANSWERABLE here and is reported
without interpretation. Dominant-feature naming is wrong in 41-45% of cells, so
feature-tracking implies an observed agreement rate of 0.505-0.516 and
slot-tracking 0.484-0.495 -- one to three points apart, at or below the bootstrap
SE at this cell count.

Amendment 3, as corrected: cells must be matched on CANONICALISED profile keys.
Reversing the order permutes the key, so matching on the raw key finds zero
overlap and a paired statistic would silently aggregate nothing.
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

from run_collapse_floor import stem_boot
from run_depth2_snr import (ARMS, INSERT_ITEMS, PAIR_SNR_GATE, SEPARATION_GATE,
                            snr)
from run_endpoints import build, load
from run_estimability import (MIN_CELLS, N_DRAWS, depth1_runs, plant,
                              shrink_factors, zero_signal_singles)
from run_snr_corrected import per_option_var
from run_zero_signal import stem_map

from idcollapse.geometry import decompose_with_residual

CONFIG = pathlib.Path("configs/pilot.yaml")
QUESTION_SET = pathlib.Path("results/pilot/question_set.json")
ARM = "gemma_c"          # the arm the headline rests on; the only one bought


def canon_key(pkey: str) -> str:
    """Sort the `dimension=level` parts, so the two orders name the same cell.

    This is amendment 3. Without it the matched set is EMPTY and every paired
    statistic below aggregates nothing while reporting cleanly.
    """
    return "|".join(sorted(pkey.split("|")))


def cells(slug: str, feature_order: str):
    """{depth: {(canonical key, item): (mean, per_option_var, n_runs)}}."""
    by: dict = {0: collections.defaultdict(dict), 1: collections.defaultdict(dict),
                2: collections.defaultdict(dict)}
    prompts: dict = {}
    for r in load(slug, feature_order):
        if not r["parse_ok"] or r["depth"] not in by:
            continue
        c = np.array(r["counts"], float)
        if c.sum() <= 0:
            continue
        key = ("_pop" if r["depth"] == 0 else canon_key(r["profile_key"]),
               r["item"])
        by[r["depth"]][key][r["run"]] = c / c.sum()
        if r["depth"] == 2:
            prompts[(key, r["run"])] = r["prompt_sha256"]
    out = {}
    for d, cs in by.items():
        out[d] = {}
        for key, runs in cs.items():
            if len(runs) < 2:
                continue
            arr = [runs[i] for i in sorted(runs)]
            out[d][key] = (np.mean(arr, axis=0), per_option_var(runs), len(runs))
    return out, prompts


def decompose(d2: dict, d1: dict, pop: dict, k_of: dict, stem_of: dict,
              gate: float) -> dict:
    """{(key, item): row} with the regressors in canonical FEATURE order.

    The regressors are the same objects for both arms -- that is the point. Only
    `d2` differs between calls, so any difference in the budget is a difference
    in the measured pair vector.
    """
    rows = {}
    for (pkey, item), (pv, _vv, _rv) in d2.items():
        parts = pkey.split("|")           # already canonicalised, so sorted
        if len(parts) != 2:
            continue
        k = k_of.get(item)
        if k is None or k < 4 or len(pv) != k:
            continue
        pm = pop.get(("_pop", item))
        a, b = d1.get((parts[0], item)), d1.get((parts[1], item))
        if pm is None or a is None or b is None:
            continue
        u, v = a[0] - pm[0], b[0] - pm[0]
        got = decompose_with_residual(pv - pm[0], u, v, gate)
        if got is None:
            continue
        al, be = float(got[0]), float(got[1])
        rows[(pkey, item)] = {
            "stem": stem_of.get(item, item), "k": k, "item": item,
            "profile_key": pkey, "u": u, "v": v,
            "alpha": al, "beta": be, "budget": al + be,
            # alpha sits on parts[0] in BOTH arms, so "which feature dominates"
            # is comparable across them. That is the slot-tracking diagnostic.
            "dominant_is_first_feature": bool(abs(al) >= abs(be)),
            "alpha_dom": float(al if abs(al) >= abs(be) else be),
            "dom_is_u": bool(abs(al) >= abs(be)),
        }
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/pilot/feature_order.json")
    args = ap.parse_args()
    out_path = pathlib.Path(args.out)
    if out_path.exists():
        print(f"REFUSING to overwrite {out_path} (results are append-only). "
              f"Pass --out to write elsewhere.", file=sys.stderr)
        return 1

    cfg = yaml.safe_load(CONFIG.read_text())
    gate = float(cfg["analysis"]["collinearity_gate"])
    k_of = {e["var"]: e["k"] for e in json.loads(QUESTION_SET.read_text())["items"]}
    stem_of = stem_map()
    slug, label, _d = ARMS[ARM]

    can, can_prompts = cells(slug, "canonical")
    rev, rev_prompts = cells(slug, "reversed")
    print("=" * 100)
    print(f"RULE 9: FEATURE-ORDER CONTROL -- {label} ({slug})")
    print(f"  canonical depth-2 cells {len(can[2]):,}   "
          f"reversed depth-2 cells {len(rev[2]):,}")
    print(f"  shared depth-0 runs {sorted({r for _m, _v, r in can[0].values()})}"
          f"   depth-1 runs {sorted({r for _m, _v, r in can[1].values()})}")
    print("=" * 100)

    # ---- amendment 3's assertions, before any statistic -------------------
    shared_d2 = set(can[2]) & set(rev[2])
    assert shared_d2, ("matched set is EMPTY -- keys were not canonicalised, "
                       "and every paired statistic below would aggregate nothing")
    same_prompt = sum(1 for (key, run), h in rev_prompts.items()
                      if can_prompts.get((key, run)) == h)
    assert same_prompt == 0, (
        f"{same_prompt} reversed cells share a prompt hash with canonical -- "
        f"the reversal is a no-op for them")
    print(f"  matched on canonicalised keys: {len(shared_d2):,}")
    print(f"  reversed cells sharing a canonical prompt hash: {same_prompt} "
          f"(must be 0)")

    # ---- amendment 1: gate the REVERSED arm ------------------------------
    #
    # THE TRACERS AND THE POPULATION COME FROM THE CANONICAL LOAD FOR BOTH ARMS.
    #
    # There are no reversed records at depth 0 or depth 1, and there cannot be:
    # a population prompt names no features and a single-feature profile has no
    # order to reverse. So `rev[0]` and `rev[1]` are EMPTY, and feeding them to
    # decompose() silently yields zero identified cells -- which is what happened
    # on the first run of this script, reported as "identified in BOTH orders: 0"
    # and misread as the reversed arm failing a gate.
    #
    # Reusing the canonical tracers is not a convenience, it is the design:
    # holding the regressors fixed is what makes the paired difference
    # attributable to the pair vector alone.
    assert not rev[0] and not rev[1], (
        "reversed records at depth 0 or 1 mean the generation was misconfigured: "
        "neither has a feature order to reverse")
    pop, tracers = can[0], can[1]
    rev_snr = snr(rev[2], {i: v for (_k, i), v in pop.items()})
    print(f"\n  reversed pair SNR {rev_snr['snr']:.3f} against the "
          f"{PAIR_SNR_GATE} gate -> "
          f"{'MET' if rev_snr['snr'] >= PAIR_SNR_GATE else 'NOT MET'}")

    rows_can = decompose(can[2], tracers, pop, k_of, stem_of, gate)
    rows_rev = decompose(rev[2], tracers, pop, k_of, stem_of, gate)
    shared = sorted(set(rows_can) & set(rows_rev))
    print(f"  identified in BOTH orders, K>=4: {len(shared):,}")

    # separation on the reversed arm, same machinery as the headline gate
    _p, _s, _pr, pool1 = build(slug, noise_depths=(1,))
    _p2, _s2, _pr2, pool2 = build(slug, noise_depths=(2,))
    r_pair = max(r for _m, _v, r in rev[2].values())
    pool2s = {k: np.asarray(v, float) / np.sqrt(r_pair) for k, v in pool2.items()}
    zero = zero_signal_singles(slug)

    def has_signal(r):
        a, b = r["profile_key"].split("|")
        return not (zero.get((a, r["item"]), False)
                    or zero.get((b, r["item"]), False))

    kept = [rows_rev[k] for k in shared if has_signal(rows_rev[k])]
    shrink = shrink_factors(slugs=[slug]).get(slug, {})
    r_tracer = depth1_runs(slug)
    sep = None
    if len(kept) >= MIN_CELLS:
        got = {}
        for beta in (0.0, -0.5):
            per = plant(kept, pool1, pool2s, np.random.default_rng(cfg["seed"]),
                        gate, beta, "observed", shrink, n_draws=N_DRAWS,
                        tracer_runs=r_tracer)
            if per:
                got[beta] = stem_boot([x["stem"] for x in per],
                                      [x["opp"] for x in per],
                                      np.random.default_rng(cfg["seed"] + 5))
        if len(got) == 2:
            sep = got[-0.5]["point"] - got[0.0]["point"]
            print(f"  reversed separation {sep:+.4f} against the "
                  f"{SEPARATION_GATE} gate -> "
                  f"{'CLEARS' if sep >= SEPARATION_GATE else 'below'}")

    snr_ok = rev_snr["snr"] >= PAIR_SNR_GATE
    sep_ok = sep is not None and sep >= SEPARATION_GATE
    estimable = bool(snr_ok and sep_ok)

    out = {
        "_preregistered": ("docs/PILOT.md, 'F. BUY: the feature-order control' "
                           "plus the 2026-09-28 amendment and its correction"),
        "_arm": slug, "_arm_label": label,
        "_design": ("regressors held in canonical FEATURE order for both arms, "
                    "so only the measured pair vector differs"),
        "n_matched_cells": len(shared),
        "reversed_prompts_identical_to_canonical": same_prompt,
        "reversed_pair_snr": rev_snr, "pair_snr_gate": PAIR_SNR_GATE,
        "reversed_separation": sep, "separation_gate": SEPARATION_GATE,
        "reversed_estimable": estimable,
    }

    if not estimable:
        out["verdict"] = ("NOT ESTIMABLE -- the reversed arm misses a "
                          "pre-registered gate, so no order effect is reported "
                          "in either direction")
        print("\n" + "=" * 100)
        print(f"VERDICT: {out['verdict']}")
        out_path.write_text(json.dumps(out, indent=1, default=float) + "\n")
        print(f"wrote {out_path}")
        return 0

    # ---- the pre-registered statistic ------------------------------------
    print("\n" + "-" * 100)
    print("THE ORDER EFFECT, paired per cell")
    print("-" * 100)
    variants = {"all K>=4": shared,
                "leave-3-out": [k for k in shared
                                if rows_can[k]["item"] not in INSERT_ITEMS]}
    out["order_effect"] = {}
    for name, keys in variants.items():
        d = [rows_rev[k]["budget"] - rows_can[k]["budget"] for k in keys]
        stems = [rows_can[k]["stem"] for k in keys]
        b = stem_boot(stems, d, np.random.default_rng(cfg["seed"] + 91),
                      stat=np.median)
        can_b = stem_boot(stems, [rows_can[k]["budget"] for k in keys],
                          np.random.default_rng(cfg["seed"] + 92), stat=np.median)
        rev_b = stem_boot(stems, [rows_rev[k]["budget"] for k in keys],
                          np.random.default_rng(cfg["seed"] + 93), stat=np.median)
        avg = stem_boot(stems, [0.5 * (rows_can[k]["budget"]
                                       + rows_rev[k]["budget"]) for k in keys],
                        np.random.default_rng(cfg["seed"] + 94), stat=np.median)
        # The pre-registered reading, verbatim: CONTAINED when the paired effect
        # is below the budget's own MDE. Both conditions are reported; the MDE
        # comparison is the one the pre-registration names.
        contained = abs(b["point"]) < can_b["mde"]
        # THE AGGREGATE IS NOT THE PER-CELL STORY, and reporting only the median
        # would hide that. The pre-registered statistic is a median of paired
        # differences and it is what the paper's budget is; but the differences
        # themselves are wide and close to symmetric, so they cancel in the
        # median while individual cells move by about as much as the budget is
        # worth. Anyone reading a per-cell budget off this method needs the
        # spread, not the centre. Reported beyond the pre-registration, and
        # labelled as such.
        arr = np.asarray(d, float)
        q05, q25, q50, q75, q95 = np.quantile(arr, [0.05, 0.25, 0.5, 0.75, 0.95])
        dispersion = {
            "_why": ("the pre-registered statistic is the median; these say how "
                     "little that median represents an individual cell"),
            "iqr": float(q75 - q25),
            "quantiles": {"5%": float(q05), "25%": float(q25), "50%": float(q50),
                          "75%": float(q75), "95%": float(q95)},
            "mean": float(arr.mean()),
            "median_abs_difference": float(np.median(np.abs(arr))),
            "exact_zeros": int((arr == 0).sum()),
            "frac_exceeding_canonical_budget": float(
                np.mean(np.abs(arr) > can_b["point"])),
        }
        out["order_effect"][name] = {
            "n_cells": len(keys), "paired_difference": b,
            "per_cell_dispersion": dispersion,
            "canonical_budget": can_b, "reversed_budget": rev_b,
            "order_averaged_budget": avg,
            "below_canonical_mde": bool(contained),
            "difference_excludes_zero": bool(b["excludes_zero"]),
            "verdict": "CONTAINED" if contained else "MATERIAL",
        }
        print(f"  {name:<14} n={len(keys):>5}  canonical {can_b['point']:.4f}  "
              f"reversed {rev_b['point']:.4f}")
        print(f"  {'':<14}        difference {b['point']:+.4f} "
              f"CI [{b['ci'][0]:+.4f}, {b['ci'][1]:+.4f}]  "
              f"vs canonical MDE {can_b['mde']:.4f} -> "
              f"{out['order_effect'][name]['verdict']}")
        print(f"  {'':<14}        ORDER-AVERAGED budget {avg['point']:.4f} "
              f"CI [{avg['ci'][0]:.4f}, {avg['ci'][1]:.4f}]  <- the headline")
        print(f"  {'':<14}        PER-CELL spread: IQR {dispersion['iqr']:.4f}, "
              f"5-95% [{q05:+.3f}, {q95:+.3f}], median |diff| "
              f"{dispersion['median_abs_difference']:.4f}")
        print(f"  {'':<14}        cells whose order effect exceeds the budget "
              f"itself: {dispersion['frac_exceeding_canonical_budget']:.1%}")

    # ---- amendment 2: reported, not interpreted ---------------------------
    agree = [float(rows_can[k]["dominant_is_first_feature"]
                   == rows_rev[k]["dominant_is_first_feature"]) for k in shared]
    ab = stem_boot([rows_can[k]["stem"] for k in shared], agree,
                   np.random.default_rng(cfg["seed"] + 95))
    out["dominance_agreement"] = {
        **ab,
        "_uninterpretable": ("amendment 2: at 41-45% mis-selection, "
                            "feature-tracking implies 0.505-0.516 and "
                            "slot-tracking 0.484-0.495. One to three points "
                            "apart, at or below this SE. Reported, not read."),
        "_feature_tracking_expected": [0.505, 0.516],
        "_slot_tracking_expected": [0.484, 0.495],
        "_why_above_both_bands": (
            "amendment 2's arithmetic assumed the two fits mis-select "
            "INDEPENDENTLY. They do not: both orders are regressed on the SAME "
            "tracers, so whichever coefficient is larger is partly fixed by "
            "shared geometry and the dominance calls are correlated by "
            "construction. Agreement above both bands is what that predicts, "
            "and it makes the diagnostic less interpretable rather than more."),
    }
    print("\n" + "-" * 100)
    print("SLOT-TRACKING DIAGNOSTIC -- reported, NOT interpreted (amendment 2)")
    print(f"  same feature dominant in both orders: {ab['point']:.4f} "
          f"CI [{ab['ci'][0]:.4f}, {ab['ci'][1]:.4f}]")
    print(f"  feature-tracking would give 0.505-0.516; slot-tracking "
          f"0.484-0.495. The two are 1-3 points apart and this SE is "
          f"{ab['se']:.4f}.")
    if not (0.40 < ab["point"] < 0.60):
        print("  NOTE: outside 0.40-0.60, which amendment 2 says indicates a "
              "defect rather than a finding. Investigate before reporting.")

    headline = out["order_effect"]["leave-3-out"]
    out["verdict"] = headline["verdict"]
    out["headline_order_averaged_budget"] = headline["order_averaged_budget"]
    print("\n" + "=" * 100)
    print(f"VERDICT (leave-3-out, primary): {out['verdict']}")
    print("=" * 100)
    out_path.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
