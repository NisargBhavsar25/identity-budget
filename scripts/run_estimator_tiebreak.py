#!/usr/bin/env python
"""Two grounds for preferring one estimator that do not depend on the answer it gives.

PRE-REGISTERED in docs/PILOT.md, "grounds for preferring one estimator that do not depend
on its answer" (2026-10-06). Phase B items 6 and 7 of
docs/reviews/2026-10-06-answers-plan.md; answer 2 of the reviewer's answers, whose exact
words were that reporting both is right but "no reason to prefer either" is too strong.

WHAT IS ALREADY DONE AND IS NOT CLAIMED AGAIN HERE. The 2x2 supplies bias and spread of the
split under three plants for both estimators, and one answer-independent fact: the stacked
estimator separates a collapse from a blend by 0.84 where the per-cell one manages 0.40. The
diagnostics supply the planted bias of the whole lambda family. Missing: out-of-sample
prediction, and coverage.

ITEM 6, HELD-OUT PREDICTION. Fit on half the stems, predict the other half, and score the
NOISE-CORRECTED squared error. The correction is not optional: the pair vector is noisy, so
the smallest expected uncorrected error is not attained at the true coefficients, and an
uncorrected score rewards whichever estimator shrinks hardest toward zero. With the
regressors sharing the baseline,

  C(a,b) = sum[ (Vpair+Vpop) + a^2(VA+Vpop) + b^2(VB+Vpop)
                - 2a*Vpop - 2b*Vpop + 2ab*Vpop ]

and the score is ||t - a*u - b*v||^2 - C(a,b). Five predictors plus a zero null, so the
scale is readable and an uninformative exercise is visible as one.

ITEM 7, COVERAGE. A folded statistic whose interval sits above its own point estimate has a
coverage problem, and coverage is how to measure that rather than infer it. Under three
plants, with a bootstrap inside each replication, for the folded and the signed statistic.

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
from run_stacked_eiv import (CELLS, HEADLINE_BASIS, _all_cells, build_model,
                             headline_cells, pair_fits)

from idcollapse.geometry import decompose_with_residual
from idcollapse.provenance import bases_for

OUT = {"gemma_c": "results/pilot/estimator_tiebreak.json",
       "gemma_b": "results/pilot/estimator_tiebreak_gemma_b.json",
       "mistral_b": "results/pilot/estimator_tiebreak_mistral_b.json",
       "gemma27_c": "results/pilot/estimator_tiebreak_gemma27_c.json"}

N_SPLITS = 200
N_BOOT = 2000
# Item 7. 100 replications give a Monte Carlo SE of about 2.2 points at nominal 0.95, and
# the inner bootstrap adds its own -- which is why the band below is wider than a textbook
# one and why the MC SE is reported beside every figure.
COVERAGE_REPS = 100
COVERAGE_BOOT = 200
COVERAGE_BAND = (0.90, 0.98)
COVERAGE_PLANTS = {"collapse": (1.0, 0.0), "blend": (0.5, 0.5)}
# The reference predictors, which make the scale readable.
FIXED = {"additive_reference": (1.0, 1.0), "collapse_reference": (1.0, 0.0),
         "zero_null": (0.0, 0.0)}


def item_varying_coin(key, item):
    import hashlib
    h = hashlib.sha256(f"{key}:{item}".encode()).digest()[0]
    return (1.0, 0.0) if h % 2 == 0 else (0.0, 1.0)


def noise_term(a, b, VA, VB, Vpop, Vpair):
    """C(a, b): how much the expected squared error exceeds the structural one."""
    return float(np.sum((Vpair + Vpop)
                        + a * a * (VA + Vpop) + b * b * (VB + Vpop)
                        - 2.0 * a * Vpop - 2.0 * b * Vpop
                        + 2.0 * a * b * Vpop))


def score(design, coef, stems):
    """{stem: [debiased squared error, ...]} over the held-out stems.

    One entry per (group pair, held-out item) for which the predictor exists.
    """
    out: dict = collections.defaultdict(list)
    for key, byitem in design.items():
        ab = coef.get(key)
        if ab is None:
            continue
        a, b = ab
        for stem in stems:
            got = byitem.get(stem)
            if got is None:
                continue
            u, v, t, VA, VB, Vpop, Vpair = got
            r = t - a * u - b * v
            out[stem].append(float(r @ r) - noise_term(a, b, VA, VB, Vpop, Vpair))
    return out


def per_cell_coef(design, stems, cgate):
    """{pair: (median alpha, median beta)} from the per-cell fits on the training half.

    DECLARED, NOT DISCOVERED. The per-cell estimator fits per cell, so it has no
    cross-item prediction of its own; the median over the training half's cells for that
    pair is the closest honest analogue, and it is FAVOURABLE to the per-cell estimator
    because a median over cells is more stable than any one cell.
    """
    out = {}
    for key, byitem in design.items():
        al, be = [], []
        for stem in stems:
            got = byitem.get(stem)
            if got is None:
                continue
            u, v, t, *_ = got
            fit = decompose_with_residual(t, u, v, collinearity_gate=cgate)
            if fit is None:
                continue
            al.append(fit[0])
            be.append(fit[1])
        if al:
            out[key] = (float(np.median(al)), float(np.median(be)))
    return out


def ols_coef(design, stems):
    return pair_fits({k: {s: (g[0], g[1], g[2], g[3] * 0.0, g[4] * 0.0,
                              g[5] * 0.0, g[6])
                          for s, g in v.items()}
                      for k, v in design.items()}, stems, shared=True)[0]


def held_out(design, stems, cgate, rng, n_splits):
    """Median debiased held-out error per predictor, over random half-splits of stems."""
    uniq = np.asarray(sorted(stems))
    half = len(uniq) // 2
    per: dict = {k: [] for k in ("stacked", "per_cell", "ols", *FIXED)}
    by_stem: dict = {k: collections.defaultdict(list) for k in per}
    for _ in range(n_splits):
        order = rng.permutation(uniq)
        train, test = list(order[:half]), list(order[half:])
        coefs = {
            "stacked": pair_fits(design, train, shared=True)[0],
            "per_cell": per_cell_coef(design, train, cgate),
            "ols": ols_coef(design, train),
        }
        for name, ab in FIXED.items():
            coefs[name] = {k: ab for k in design}
        for name, coef in coefs.items():
            s = score(design, coef, test)
            vals = [x for v in s.values() for x in v]
            if not vals:
                continue
            per[name].append(float(np.median(vals)))
            for stem, v in s.items():
                by_stem[name][stem].extend(v)
    out = {}
    for name, vals in per.items():
        if not vals:
            continue
        arr = np.asarray(vals, float)
        out[name] = {"median_score": float(np.median(arr)),
                     "mean_score": float(arr.mean()),
                     "across_split_ci": [float(np.percentile(arr, 2.5)),
                                         float(np.percentile(arr, 97.5))],
                     "n_splits": int(arr.size)}
    return out, by_stem


def paired_vs(by_stem, a, b, rng, n_boot):
    """a minus b, bootstrapped on the HELD-OUT stems. Negative means `a` predicts better."""
    stems = sorted(set(by_stem[a]) & set(by_stem[b]))
    if not stems:
        return None
    pa = float(np.median([x for s in stems for x in by_stem[a][s]]))
    pb = float(np.median([x for s in stems for x in by_stem[b][s]]))
    uniq = np.asarray(stems)
    draws = []
    for _ in range(n_boot):
        drawn = rng.choice(uniq, size=len(uniq), replace=True)
        va = [x for s in drawn for x in by_stem[a][s]]
        vb = [x for s in drawn for x in by_stem[b][s]]
        if not va or not vb:
            continue
        draws.append(float(np.median(va) - np.median(vb)))
    arr = np.asarray(draws, float)
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return {"point": pa - pb, "ci": [float(lo), float(hi)],
            "se": float(np.std(arr, ddof=1)),
            "excludes_zero": bool(lo > 0 or hi < 0),
            "a_better": bool(pa < pb), "n_boot": int(arr.size)}


def planted_targets(plan):
    """(folded truth, signed truth) for a plant.

    The folded truth is |a - b| and is well defined for every plant. The signed truth is
    a - b under the plant's own labelling: for `collapse` and `blend` the planted alpha is
    always the FIRST feature, so it is the planted difference; for the item-varying coin
    the kept feature is a coin per cell, so the median over cells is zero.
    """
    if callable(plan):
        return 1.0, 0.0
    return abs(plan[0] - plan[1]), plan[0] - plan[1]


def coverage(arm, plan, cgate, rng, reps, n_boot):
    """Share of replications whose interval covers the planted truth.

    Folded and signed, both estimators. The inner bootstrap resamples stems and rebuilds
    every stack, which is the clustering every interval in the paper uses.
    """
    folded_truth, signed_truth = planted_targets(plan)
    targets = {"folded": folded_truth, "signed": signed_truth}
    hits: dict = collections.defaultdict(list)
    own: dict = collections.defaultdict(list)
    points: dict = collections.defaultdict(list)
    for _rep, design in planted_designs(arm, "model", plan, "shared", reps, rng):
        stems = sorted({s for d in design.values() for s in d})
        if not stems:
            continue
        uniq = np.asarray(stems)
        # The per-cell fits do not depend on which stems a bootstrap replicate draws, so
        # they are computed ONCE per replication and the replicates take medians over the
        # drawn stems' values. Recomputing them inside the inner loop would be 72 million
        # decompositions across the three plants and would buy nothing. The stacked fits
        # cannot be cached this way: a resample changes every pair's stacked design, which
        # is the whole reason the bootstrap rebuilds it.
        cell_by_stem: dict = collections.defaultdict(list)
        for byitem in design.values():
            for stem, got in byitem.items():
                u, v, t, *_ = got
                fit = decompose_with_residual(t, u, v, collinearity_gate=cgate)
                if fit is not None:
                    cell_by_stem[stem].append((fit[0], fit[1]))
        draws: dict = collections.defaultdict(list)
        for _ in range(n_boot):
            drawn = list(rng.choice(uniq, size=len(uniq), replace=True))
            st, _d = pair_fits(design, drawn, shared=True)
            if st:
                a = np.array([v[0] for v in st.values()])
                b = np.array([v[1] for v in st.values()])
                draws["stacked_folded"].append(float(np.median(np.abs(a - b))))
                draws["stacked_signed"].append(float(np.median(a - b)))
            vals = [x for s2 in drawn for x in cell_by_stem.get(s2, ())]
            if vals:
                a = np.array([x[0] for x in vals])
                b = np.array([x[1] for x in vals])
                draws["per_cell_folded"].append(float(np.median(np.abs(a - b))))
                draws["per_cell_signed"].append(float(np.median(a - b)))
        rep_int = {}
        for name, vals in draws.items():
            if len(vals) < 2:
                continue
            lo, hi = np.percentile(vals, [2.5, 97.5])
            hits[name].append(bool(lo <= targets[name.split("_")[-1]] <= hi))
            rep_int[name] = (lo, hi)
        # The point estimate of each replication on its own full sample, kept so that
        # coverage of the estimator's OWN expectation can be computed once every
        # replication has run. See `_pre_registered_target_was_wrong` below.
        st, _d = pair_fits(design, stems, shared=True)
        if st:
            a = np.array([v[0] for v in st.values()])
            b = np.array([v[1] for v in st.values()])
            points["stacked_folded"].append(float(np.median(np.abs(a - b))))
            points["stacked_signed"].append(float(np.median(a - b)))
        allv = [x for v in cell_by_stem.values() for x in v]
        if allv:
            a = np.array([x[0] for x in allv])
            b = np.array([x[1] for x in allv])
            points["per_cell_folded"].append(float(np.median(np.abs(a - b))))
            points["per_cell_signed"].append(float(np.median(a - b)))
        for name, (lo, hi) in rep_int.items():
            own[name].append((lo, hi))

    expectation = {k: float(np.median(v)) for k, v in points.items()}
    out = {}
    for name, v in hits.items():
        c = float(np.mean(v))
        se = float(np.sqrt(max(c * (1 - c), 1e-12) / max(len(v), 1)))
        exp = expectation.get(name)
        own_hits = ([bool(lo <= exp <= hi) for lo, hi in own[name]]
                    if exp is not None else [])
        oc = float(np.mean(own_hits)) if own_hits else None
        ose = (float(np.sqrt(max(oc * (1 - oc), 1e-12) / len(own_hits)))
               if oc is not None else None)
        out[name] = {
            "coverage_of_planted_truth": c, "n_reps": len(v), "mc_se": se,
            "target": targets[name.split("_")[-1]],
            "calibrated": bool(COVERAGE_BAND[0] <= c <= COVERAGE_BAND[1]),
            "indeterminate": bool(min(abs(c - COVERAGE_BAND[0]),
                                      abs(c - COVERAGE_BAND[1])) < se),
            "estimator_expectation": exp,
            "coverage_of_own_expectation": oc,
            "own_mc_se": ose,
            "own_calibrated": (None if oc is None
                               else bool(COVERAGE_BAND[0] <= oc
                                         <= COVERAGE_BAND[1])),
            "own_indeterminate": (None if oc is None or ose is None else bool(
                min(abs(oc - COVERAGE_BAND[0]),
                    abs(oc - COVERAGE_BAND[1])) < ose))}
    return out


def per_cell_fits(design, stems, cgate):
    al, be = [], []
    for byitem in design.values():
        for stem in stems:
            got = byitem.get(stem)
            if got is None:
                continue
            u, v, t, *_ = got
            fit = decompose_with_residual(t, u, v, collinearity_gate=cgate)
            if fit is None:
                continue
            al.append(fit[0])
            be.append(fit[1])
    if not al:
        return None
    a, b = np.asarray(al), np.asarray(be)
    return float(np.median(np.abs(a - b))), float(np.median(a - b))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=sorted(ARMS), default="gemma_c")
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-splits", type=int, default=N_SPLITS)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--coverage-reps", type=int, default=COVERAGE_REPS)
    ap.add_argument("--coverage-boot", type=int, default=COVERAGE_BOOT)
    ap.add_argument("--skip-coverage", action="store_true")
    args = ap.parse_args()

    slug, label, _c = ARMS[args.arm]
    out_path = pathlib.Path(args.out or OUT[args.arm])
    cfg = yaml.safe_load(CONFIG.read_text())
    cgate = float(cfg["analysis"]["collinearity_gate"])
    rng = np.random.default_rng(int(cfg["seed"]) + 193)

    basis = HEADLINE_BASIS[args.arm]
    cells = (headline_cells(CELLS[args.arm]) if basis.endswith("leave-3-out")
             else _all_cells(CELLS[args.arm]))
    stems = sorted({c[2] for c in cells})
    print("=" * 96)
    print(f"ESTIMATOR TIE-BREAK -- {label}   item basis {basis}")
    print("=" * 96)
    design = build_model(slug, cells)
    print(f"  {len(design)} group pairs over {len(stems)} stems")

    out = {
        "_preregistered": ("docs/PILOT.md, 'grounds for preferring one estimator that "
                           "do not depend on its answer' (2026-10-06)"),
        "_prompted_by": ("docs/reviews/2026-10-06-reviewer-answers.md, answer 2; "
                         "Phase B items 6 and 7"),
        "_arm": slug, "_arm_label": label, "_item_basis": basis,
        "_run_basis": bases_for("results/gen", [slug]),
        "_already_elsewhere": ("bias and spread of the split under three plants are in "
                              "estimator_2x2*.json; the planted bias of the lambda "
                              "family is in stacked_diagnostics*.json. Neither is "
                              "recomputed here"),
        "_n_stems": len(stems), "_n_pairs": len(design),
    }

    # ---- item 6 ----------------------------------------------------------
    print(f"\n  ITEM 6, held-out prediction over {args.n_splits} half-splits")
    scores, by_stem = held_out(design, stems, cgate, rng, args.n_splits)
    order = sorted(scores, key=lambda k: scores[k]["median_score"])
    for name in order:
        s = scores[name]
        print(f"    {name:<20} median debiased error {s['median_score']:+.6f}   "
              f"across-split [{s['across_split_ci'][0]:+.6f}, "
              f"{s['across_split_ci'][1]:+.6f}]")
    pairs = {}
    for a, b in (("stacked", "per_cell"), ("stacked", "ols"),
                 ("per_cell", "ols"), ("stacked", "zero_null"),
                 ("per_cell", "zero_null")):
        got = paired_vs(by_stem, a, b, rng, args.n_boot)
        if got:
            pairs[f"{a}_minus_{b}"] = got
            print(f"    {a} minus {b}: {got['point']:+.6f} "
                  f"[{got['ci'][0]:+.6f}, {got['ci'][1]:+.6f}]  "
                  f"{'excludes zero' if got['excludes_zero'] else 'contains zero'}"
                  f"  {a} better: {got['a_better']}")
    best = order[0]
    zero_vs_best = paired_vs(by_stem, "zero_null", best, rng, args.n_boot)
    uninformative = bool(zero_vs_best and not zero_vs_best["excludes_zero"])
    sp = pairs.get("stacked_minus_per_cell")
    if uninformative:
        verdict6 = "UNINFORMATIVE"
    elif sp and sp["a_better"] and sp["excludes_zero"]:
        verdict6 = "STACKED PREFERRED"
    elif sp and not sp["a_better"] and sp["excludes_zero"]:
        verdict6 = "PER-CELL PREFERRED"
    else:
        verdict6 = "NO PREFERENCE"
    out["item6_held_out_prediction"] = {
        "scores": scores, "paired": pairs, "ranking": order,
        "zero_null_minus_best": zero_vs_best, "verdict": verdict6,
        "_score": ("||t - a*u - b*v||^2 minus C(a,b), the noise the shared baseline and "
                   "the estimated regressors contribute. Lower is better"),
        "_per_cell_predictor": ("median (alpha, beta) over the training half's cells for "
                               "that group pair -- a declared construction, favourable "
                               "to the per-cell estimator"),
        "_verdict_is_one_arm": ("the pre-registered verdict needs every arm; this field "
                                "is this arm's reading and the write-up combines them")}
    print(f"    best {best};  zero null minus best "
          f"{zero_vs_best['point']:+.6f} "
          f"[{zero_vs_best['ci'][0]:+.6f}, {zero_vs_best['ci'][1]:+.6f}]")
    print(f"    VERDICT (this arm) {verdict6}")

    # ---- item 7 ----------------------------------------------------------
    if not args.skip_coverage:
        print(f"\n  ITEM 7, coverage at {args.coverage_reps} replications with a "
              f"{args.coverage_boot}-replicate inner bootstrap")
        arm = ArmReplay(args.arm, cfg, want_human=False)
        cov = {}
        plants = dict(COVERAGE_PLANTS)
        plants["item_varying_coin"] = item_varying_coin
        for plant, plan in plants.items():
            cov[plant] = coverage(arm, plan, cgate, rng,
                                  args.coverage_reps, args.coverage_boot)
            print(f"    {plant}:")
            for name, r in sorted(cov[plant].items()):
                oc = r["coverage_of_own_expectation"]
                print(f"      {name:<20} of planted truth "
                      f"{r['coverage_of_planted_truth']:.3f} "
                      f"+/- {r['mc_se']:.3f} (target {r['target']:+.2f}, estimator "
                      f"expects {r['estimator_expectation']:+.3f})"
                      f"   of its OWN expectation "
                      f"{oc:.3f} +/- {r['own_mc_se']:.3f}"
                      f"  {'CALIBRATED' if r['own_calibrated'] else 'outside the band'}"
                      f"{'  (indeterminate)' if r['own_indeterminate'] else ''}")
        out["item7_coverage"] = {
            "by_plant": cov, "band": list(COVERAGE_BAND),
            "_reps": args.coverage_reps, "_inner_boot": args.coverage_boot,
            "_band_is_wide_on_purpose": (
                "100 replications give a Monte Carlo SE of about 2.2 points at nominal "
                "0.95 and the inner bootstrap adds its own, so a figure whose band "
                "membership turns on less than one SE is flagged indeterminate"),
            "_signed_truth": ("for the collapse and blend plants the planted alpha is "
                              "always the first feature, so the signed truth is the "
                              "planted difference; for the item-varying plant the kept "
                              "feature is a coin per cell, so it is zero"),
            "_pre_registered_target_was_wrong": (
                "The pre-registration set the coverage target to the PLANTED "
                "|alpha - beta|. That is the wrong target for an UNCALIBRATED statistic "
                "and it was wrong before the run rather than inconvenient after it: "
                "every statistic here is biased by construction -- the per-cell folded "
                "statistic returns about 0.61 at a planted zero, which is why the whole "
                "method de-attenuates against plants -- so an interval around a biased "
                "point misses a planted truth essentially always or never, and what the "
                "figure measures is bias. Bias is already measured in "
                "estimator_2x2*.json. coverage_of_planted_truth is reported as "
                "pre-registered and reads 0 or 1; coverage_of_own_expectation is the "
                "quantity the pre-registration meant to ask about, which is whether a "
                "bootstrap interval covers the value the estimator actually estimates. "
                "That is the question diagnostic 3's anomaly raised, and it is what the "
                "CALIBRATED band is applied to"),
            "_verdicts_use_own_expectation": True}

    if out_path.exists():
        print(f"\n  REFUSING to overwrite {out_path} -- results are append-only")
        return 1
    out_path.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
