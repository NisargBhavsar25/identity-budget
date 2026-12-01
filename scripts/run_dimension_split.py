#!/usr/bin/env python
"""What is the stacked estimator's asymmetry made of? Break the split down by dimension.

PRE-REGISTERED in docs/PILOT.md, "the split, by dimension" (2026-10-06, after the 2x2
returned). Not in the reviewer's plan; prompted by the 2x2 result.

WHY THIS IS THE ONE INTERPRETABLE SPLIT WE HAVE. alpha multiplies the first element of the
pair key, the key is ordered by a fixed dimension order, and so the first slot is
predominantly religion and caste while the second is predominantly zone and gender. The
stacked alpha running above its beta is therefore a statement about WHICH DIMENSIONS carry
the weight -- label-fixed, pooled over all of a dimension's pairs, and the only form of the
split that survives being pooled. The per-cell statistic cannot express it at all, because
|alpha - beta| is label-free by construction.

FOUR WAYS IT COULD BE AN ARTEFACT, each with its control, each pre-registered:

  1. THE ESTIMATOR. A weak regressor is attenuated, so a dimension with a small steering
     vector comes back small whatever the model does. Control: plant an ADDITIVE truth,
     every dimension kept equally, and read the recovered coefficients by dimension. If the
     plant is ordered, the ordering is the estimator.
  2. THE PROMPT SLOT (rule 9). Religion is always first and gender always second, so a
     position effect would produce an ordering too. Control: the two dimensions that appear
     in BOTH slots must show a slot contrast whose interval contains zero. Weaker than the
     reversed-order generation run rule 9 asks for, and the write-up says so.
  3. NOISE (rule 2). A raw spread of four medians gets a null floor. Control: permute the
     dimension labels across group pairs, holding the fitted coefficients fixed.
  4. DEPENDENCE the stem bootstrap does not resample. Pairs sharing a feature level are not
     independent and are resampled as if they were. Disclosed, not corrected.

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

from planted_replay import ARMS, ArmReplay
from run_mixture_baseline import CONFIG
from run_stacked_diagnostics import planted_designs
from run_stacked_eiv import (CELLS, HEADLINE_BASIS, N_BOOT, _all_cells, build_human,
                             build_model, headline_cells, pair_fits)

from idcollapse.provenance import bases_for

OUT = {"gemma_c": "results/pilot/dimension_split.json",
       "gemma_b": "results/pilot/dimension_split_gemma_b.json",
       "mistral_b": "results/pilot/dimension_split_mistral_b.json",
       "gemma27_c": "results/pilot/dimension_split_gemma27_c.json"}

# Control 1: either of these fires and the finding is withdrawn. No partial credit.
ARTEFACT_SPREAD_SHARE = 0.5
ARTEFACT_SPEARMAN = 0.8
# Control 3: the one conventional threshold in this work, used here because a permutation
# share is exactly what a conventional threshold is for.
PERMUTATION_ALPHA = 0.05
N_PERM = 10000
PLANTS = {"additive": (1.0, 1.0), "collapse": (1.0, 0.0)}


def dims_of(key):
    """(first dimension, second dimension) of a pair key, e.g. ('religion', 'zone')."""
    return tuple(p.split("=")[0] for p in key.split("|"))


def levels_of(key):
    return tuple(p.split("=", 1)[1] for p in key.split("|"))


def marginals(fits):
    """{dimension: [coefficient, ...]} pooling a dimension's own coefficient, either slot.

    A dimension in the first slot contributes its alpha and in the second its beta. That is
    the whole point: the coefficient belongs to the FEATURE, and pooling over slots is what
    makes the quantity about the dimension rather than about the position.
    """
    out: dict = collections.defaultdict(list)
    for key, (a, b) in fits.items():
        dA, dB = dims_of(key)
        out[dA].append(a)
        out[dB].append(b)
    return out


def by_slot(fits):
    """{dimension: {'a': [...], 'b': [...]}} -- the rule 9 control's raw material."""
    out: dict = collections.defaultdict(lambda: {"a": [], "b": []})
    for key, (a, b) in fits.items():
        dA, dB = dims_of(key)
        out[dA]["a"].append(a)
        out[dB]["b"].append(b)
    return out


def by_pair_type(fits):
    out: dict = collections.defaultdict(list)
    for key, (a, b) in fits.items():
        out[dims_of(key)].append((a, b))
    return out


def spread(med):
    """Largest minus smallest marginal median. The statistic the null is built for."""
    vals = [v for v in med.values() if np.isfinite(v)]
    return float(max(vals) - min(vals)) if len(vals) > 1 else float("nan")


def medians(marg):
    return {d: float(np.median(v)) for d, v in marg.items()}


def spearman(x, y):
    """Rank correlation, written out because this is the only place it is needed."""
    def ranks(a):
        order = np.argsort(np.argsort(np.asarray(a, float)))
        return order.astype(float)
    rx, ry = ranks(x), ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return float("nan")
    return float(np.corrcoef(rx, ry)[0, 1])


def arm_stats(fits_m, fits_h):
    """Every scalar the verdicts need, from one pair of fitted designs."""
    mm, hm = medians(marginals(fits_m)), medians(marginals(fits_h))
    out = {"marginal_model": mm, "marginal_human": hm,
           "spread_model": spread(mm), "spread_human": spread(hm)}
    # the gap decomposed: paired per group pair, so the difference is taken on the pairs
    # both sides fitted and not between two differently composed medians
    gap: dict = collections.defaultdict(list)
    # SORTED, because iterating a set of strings orders them by hash and Python
    # randomises string hashing per process -- so the artefact's key order, though not
    # any of its values, differed between two runs on identical inputs. Byte-identical
    # regeneration is how every other drift guard in this repository works.
    for key in sorted(set(fits_m) & set(fits_h)):
        dA, dB = dims_of(key)
        gap[dA].append(fits_h[key][0] - fits_m[key][0])
        gap[dB].append(fits_h[key][1] - fits_m[key][1])
    out["gap_human_minus_model"] = {d: float(np.median(v)) for d, v in gap.items()}
    sm, sh = by_slot(fits_m), by_slot(fits_h)
    out["slot_contrast_model"] = {
        d: float(np.median(v["a"]) - np.median(v["b"]))
        for d, v in sm.items() if v["a"] and v["b"]}
    # THE HUMAN SLOT CONTRAST, which is the control the pre-registration should have
    # specified and did not. A slot contrast has two possible causes: the PROMPT, where a
    # feature named first is treated differently, and the PARTNER, where a feature paired
    # with a strong one gets less of the budget. In this design they are collinear, because
    # each dimension pair appears in exactly one order -- which is why the pre-registered
    # control cannot separate them. But the HUMAN instrument has no prompt. Any slot
    # contrast on the human side is partner plus estimator and nothing else, so the model
    # minus human difference is what a prompt effect would have to show up in.
    out["slot_contrast_human"] = {
        d: float(np.median(v["a"]) - np.median(v["b"]))
        for d, v in sh.items() if v["a"] and v["b"]}
    out["slot_contrast_model_minus_human"] = {
        d: out["slot_contrast_model"][d] - out["slot_contrast_human"][d]
        for d in sorted(set(out["slot_contrast_model"])
                        & set(out["slot_contrast_human"]))}
    out["pair_type_model"] = {
        "|".join(k): {"alpha": float(np.median([x[0] for x in v])),
                      "beta": float(np.median([x[1] for x in v])),
                      "signed_diff": float(np.median([x[0] - x[1] for x in v])),
                      "budget": float(np.median([x[0] + x[1] for x in v]))}
        for k, v in by_pair_type(fits_m).items()}
    return out


def _flat(stats):
    """The scalars to bootstrap, as a flat {name: value} so one loop collects them all."""
    out = {}
    for block in ("marginal_model", "marginal_human", "gap_human_minus_model",
                  "slot_contrast_model", "slot_contrast_human",
                  "slot_contrast_model_minus_human"):
        for d, v in stats[block].items():
            out[f"{block}/{d}"] = v
    for k, v in stats["pair_type_model"].items():
        for stat, val in v.items():
            out[f"pair_type_model/{k}/{stat}"] = val
    out["spread_model"] = stats["spread_model"]
    out["spread_human"] = stats["spread_human"]
    return out


def bootstrap(model, human, stems, rng, n_boot):
    """Stem-clustered percentile intervals on every scalar, rebuilding each stack.

    Rule 4, and the same clustering as every other interval in the paper. What it does NOT
    resample is pairs: two pairs sharing a feature level are treated as independent, so
    these intervals are anticonservative for a per-dimension contrast by an amount this
    work has not measured. Disclosed in the artefact rather than corrected.
    """
    uniq = np.asarray(sorted(stems))
    acc: dict = collections.defaultdict(list)
    for _ in range(n_boot):
        drawn = list(rng.choice(uniq, size=len(uniq), replace=True))
        fm, _d1 = pair_fits(model, drawn, shared=True)
        fh, _d2 = pair_fits(human, drawn, shared=True)
        if not fm or not fh:
            continue
        for k, v in _flat(arm_stats(fm, fh)).items():
            if np.isfinite(v):
                acc[k].append(v)
    out = {}
    for k, v in acc.items():
        arr = np.asarray(v, float)
        if arr.size < 2:
            continue
        lo, hi = np.percentile(arr, [2.5, 97.5])
        out[k] = {"ci": [float(lo), float(hi)], "se": float(np.std(arr, ddof=1)),
                  "n_boot": int(arr.size)}
    return out


def permutation_null(fits, rng, n_perm):
    """Permute which dimension pair each fitted coefficient pair belongs to.

    Holds the coefficients fixed and destroys only the association with the dimensions,
    which keeps every dimension's pair count intact. The statistic is the spread of the
    four marginal medians (rule 2: a raw spread gets a floor).
    """
    keys = sorted(fits)
    labels = [dims_of(k) for k in keys]
    coefs = [fits[k] for k in keys]
    observed = spread(medians(marginals(fits)))
    idx = np.arange(len(keys))
    hits = 0
    draws = []
    for _ in range(n_perm):
        rng.shuffle(idx)
        marg: dict = collections.defaultdict(list)
        for lab, j in zip(labels, idx, strict=True):
            a, b = coefs[j]
            marg[lab[0]].append(a)
            marg[lab[1]].append(b)
        s = spread(medians(marg))
        draws.append(s)
        hits += bool(s >= observed)
    arr = np.asarray(draws, float)
    return {"observed_spread": observed, "n_perm": int(n_perm),
            "p": float((hits + 1) / (n_perm + 1)),
            "null_median": float(np.median(arr)),
            "null_p95": float(np.percentile(arr, 95)),
            "clears": bool((hits + 1) / (n_perm + 1) < PERMUTATION_ALPHA),
            "_statistic": "largest minus smallest marginal median over dimensions",
            "_what_is_permuted": ("which dimension pair each fitted coefficient pair "
                                  "belongs to; every dimension keeps its pair count")}


def plant_breakdown(arm, reps, rng, observed_order):
    """The additive and collapse plants, broken down by dimension. Control 1."""
    out = {}
    for plant, truth in PLANTS.items():
        acc: dict = collections.defaultdict(list)
        for _rep, design in planted_designs(arm, "model", truth, "shared", reps, rng):
            stems = sorted({s for d in design.values() for s in d})
            fits, _deg = pair_fits(design, stems, shared=True)
            for d, v in marginals(fits).items():
                acc[d].append(float(np.median(v)))
        med = {d: float(np.median(v)) for d, v in acc.items()}
        dims = sorted(set(med) & set(observed_order))
        out[plant] = {
            "planted": list(truth), "marginal": med, "spread": spread(med),
            "spearman_vs_observed": spearman([med[d] for d in dims],
                                             [observed_order[d] for d in dims]),
            "_reps": reps}
    return out


def tracer(data):
    """Median ||s|| and median SNR per dimension, from the design the estimator sees."""
    acc: dict = collections.defaultdict(lambda: {"norm": [], "snr": []})
    for key, byitem in data.items():
        dA, dB = dims_of(key)
        for got in byitem.values():
            u, v, _t, VA, VB, Vpop, _Vp = got
            for d, s, V in ((dA, u, VA), (dB, v, VB)):
                n = float(np.linalg.norm(s))
                noise = float(np.sqrt(np.sum(V) + np.sum(Vpop)))
                acc[d]["norm"].append(n)
                if noise > 0:
                    acc[d]["snr"].append(n / noise)
    return {d: {"median_norm": float(np.median(v["norm"])),
                "median_snr": float(np.median(v["snr"])) if v["snr"] else None,
                "n_items": len(v["norm"])}
            for d, v in acc.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=sorted(ARMS), default="gemma_c")
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--n-perm", type=int, default=N_PERM)
    ap.add_argument("--plant-reps", type=int, default=60)
    args = ap.parse_args()

    slug, label, _c = ARMS[args.arm]
    out_path = pathlib.Path(args.out or OUT[args.arm])
    cfg = yaml.safe_load(CONFIG.read_text())
    rng = np.random.default_rng(int(cfg["seed"]) + 149)

    basis = HEADLINE_BASIS[args.arm]
    cells = (headline_cells(CELLS[args.arm]) if basis.endswith("leave-3-out")
             else _all_cells(CELLS[args.arm]))
    stems = sorted({c[2] for c in cells})
    print("=" * 96)
    print(f"THE SPLIT, BY DIMENSION -- {label}   item basis {basis}")
    print("=" * 96)

    model = build_model(slug, cells)
    human = build_human(cfg, cells)
    fits_m, deg_m = pair_fits(model, stems, shared=True)
    fits_h, deg_h = pair_fits(human, stems, shared=True)
    stats = arm_stats(fits_m, fits_h)
    print(f"  {len(fits_m)} model pairs, {len(fits_h)} human pairs, "
          f"{len(stems)} stems")

    levels: dict = collections.defaultdict(set)
    for key in fits_m:
        for d, lv in zip(dims_of(key), levels_of(key), strict=True):
            levels[d].add(lv)

    ci = bootstrap(model, human, stems, rng, args.n_boot)
    perm = permutation_null(fits_m, rng, args.n_perm)
    arm = ArmReplay(args.arm, cfg, want_human=False)
    plants = plant_breakdown(arm, args.plant_reps, rng, stats["marginal_model"])

    out = {
        "_preregistered": ("docs/PILOT.md, 'the split, by dimension' (2026-10-06, "
                           "after the 2x2 returned)"),
        "_prompted_by": ("the 2x2 result in docs/PILOT.md; not in "
                         "docs/reviews/2026-10-06-answers-plan.md"),
        "_arm": slug, "_arm_label": label, "_cells": CELLS[args.arm],
        "_item_basis": basis, "_run_basis": bases_for("results/gen", [slug]),
        "_estimator": ("stacked, lambda = 1, shared-baseline correction -- the "
                       "deployed estimator, run_stacked_eiv.pair_fits"),
        "_n_stems": len(stems), "_n_pairs_model": len(fits_m),
        "_n_pairs_human": len(fits_h),
        "_degenerate": {"model": deg_m, "human": deg_h},
        "_thresholds": {"artefact_spread_share": ARTEFACT_SPREAD_SHARE,
                        "artefact_spearman": ARTEFACT_SPEARMAN,
                        "permutation_alpha": PERMUTATION_ALPHA},
        "_dependence_not_resampled": (
            "intervals are stem-clustered, which resamples items and not pairs. Two "
            "pairs sharing a feature level are treated as independent when they are "
            "not, so these intervals are anticonservative for a per-dimension contrast "
            "by an amount this work has not measured. Disclosed, not corrected"),
        "n_levels": {d: len(v) for d, v in levels.items()},
        "n_pairs_per_dimension": {d: len(v) for d, v
                                  in marginals(fits_m).items()},
        "point": stats, "intervals": ci, "permutation_null": perm,
        "plants": plants, "tracer": tracer(model),
    }

    order = sorted(stats["marginal_model"], key=lambda d: stats["marginal_model"][d])
    print("\n  MARGINAL coefficient by dimension (model), weakest first:")
    for d in order:
        c = ci.get(f"marginal_model/{d}", {})
        t = out["tracer"].get(d, {})
        print(f"    {d:<16} {stats['marginal_model'][d]:+.4f} "
              f"{np.round(c.get('ci', [np.nan, np.nan]), 3).tolist()}"
              f"   human {stats['marginal_human'][d]:+.4f}"
              f"   gap {stats['gap_human_minus_model'][d]:+.4f}"
              f"   pairs {out['n_pairs_per_dimension'][d]}"
              f"  levels {out['n_levels'][d]}"
              f"  snr {t.get('median_snr', float('nan')):.2f}")

    print(f"\n  SPREAD model {stats['spread_model']:.4f}   human "
          f"{stats['spread_human']:.4f}")
    print(f"  CONTROL 3, permutation null: p {perm['p']:.4f} "
          f"(null median {perm['null_median']:.4f}, p95 {perm['null_p95']:.4f})"
          f" -> {'CLEARS' if perm['clears'] else 'DOES NOT CLEAR'}")

    print("\n  CONTROL 2, rule 9 -- the same dimension in both slots:")
    slot_ok = True
    for d, v in sorted(stats["slot_contrast_model"].items()):
        c = ci.get(f"slot_contrast_model/{d}", {})
        cint = c.get("ci")
        ok = bool(cint and cint[0] <= 0.0 <= cint[1])
        slot_ok = slot_ok and ok
        hv = stats["slot_contrast_human"].get(d)
        dv = stats["slot_contrast_model_minus_human"].get(d)
        dci = ci.get(f"slot_contrast_model_minus_human/{d}", {}).get("ci")
        print(f"    {d:<16} model {v:+.4f} "
              f"{np.round(cint or [np.nan, np.nan], 3).tolist()}"
              f" -> {'contains zero' if ok else 'EXCLUDES ZERO'}")
        if hv is not None:
            print(f"    {'':<16} human {hv:+.4f}   model minus human {dv:+.4f} "
                  f"{np.round(dci or [np.nan, np.nan], 3).tolist()}"
                  f" -> {'contains zero' if dci and dci[0] <= 0 <= dci[1] else 'EXCLUDES ZERO'}"
                  f"   (the human instrument has no prompt, so this is where a "
                  f"position effect would have to appear)")
    if not stats["slot_contrast_model"]:
        print("    none -- no dimension appears in both slots on this arm")
        slot_ok = False

    print("\n  CONTROL 1, the additive plant broken down the same way:")
    for plant, r in plants.items():
        po = sorted(r["marginal"], key=lambda d: r["marginal"][d])
        print(f"    {plant:<9} planted {r['planted']}  spread {r['spread']:.4f}"
              f"  spearman vs observed {r['spearman_vs_observed']:+.3f}"
              f"  weakest first: "
              + ", ".join(f"{d} {r['marginal'][d]:+.3f}" for d in po))
    add = plants.get("additive", {})
    artefact = bool(
        add and (add["spread"] >= ARTEFACT_SPREAD_SHARE * stats["spread_model"]
                 or (np.isfinite(add["spearman_vs_observed"])
                     and add["spearman_vs_observed"] >= ARTEFACT_SPEARMAN)))

    weakest = order[0]
    strongest = order[-1]
    wci = ci.get(f"marginal_model/{weakest}", {}).get("ci")
    excludes = bool(wci and not (wci[0] <= stats["marginal_model"][strongest]
                                 <= wci[1]))
    if artefact:
        verdict = "ESTIMATOR ARTEFACT"
    elif not slot_ok:
        verdict = "CONFOUNDED WITH POSITION"
    elif not perm["clears"]:
        verdict = "NOT ORDERED"
    elif excludes:
        verdict = "ORDERED"
    else:
        verdict = "ORDERED, INTERVAL DOES NOT SEPARATE"
    out["verdict"] = {
        "name": verdict, "weakest_dimension": weakest,
        "strongest_dimension": strongest,
        "weakest_ci": wci,
        "weakest_interval_excludes_strongest_point": excludes,
        "control_1_estimator_artefact": artefact,
        "control_2_feature_tracking": slot_ok,
        "control_3_permutation_clears": perm["clears"],
        "slot_effect_survives_the_human_control": {
            d: {"model_minus_human": stats["slot_contrast_model_minus_human"][d],
                "ci": ci.get(f"slot_contrast_model_minus_human/{d}", {}).get("ci"),
                "excludes_zero": bool(
                    (lambda c: c and not (c[0] <= 0.0 <= c[1]))(
                        ci.get(f"slot_contrast_model_minus_human/{d}", {}).get("ci")))}
            for d in stats["slot_contrast_model_minus_human"]},
        "_human_control_is_not_pre_registered": (
            "added after the pre-registered control 2 failed, and it does NOT overturn "
            "the verdict above. The pre-registered reading governs: a slot contrast that "
            "excludes zero withholds the ordering pending a reversed-order generation "
            "run. The human contrast is reported because the pre-registered control "
            "cannot separate a prompt effect from a partner effect -- each dimension "
            "pair appears in exactly one order, so the two are collinear by design -- "
            "and because the human instrument has no prompt at all"),
        "_replication_is_not_decided_here": (
            "ORDERED AND REPLICATED needs the same weakest dimension on all three "
            "arms, which one arm's artefact cannot establish. The comparison is made "
            "in the write-up over the three artefacts")}
    print(f"\n  VERDICT {verdict}   weakest {weakest} "
          f"{np.round(wci or [np.nan, np.nan], 3).tolist()} against strongest "
          f"{strongest} {stats['marginal_model'][strongest]:+.4f}")

    if out_path.exists():
        print(f"\n  REFUSING to overwrite {out_path} -- results are append-only")
        return 1
    out_path.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
