#!/usr/bin/env python
"""A second estimator: one regression per group pair, corrected in closed form.

PRE-REGISTERED in docs/PILOT.md, "a second estimator, stacked and analytically
corrected" (2026-10-06). Concern 2 of docs/reviews/2026-10-06-external-review.md.

WHAT IS WRONG WITH THE ONE ESTIMATOR WE HAVE. Two coefficients on a vector with at most
four free dimensions, per cell, on a basis whose |cos(sA, sB)| has a median of 0.81 --
and a population baseline that enters the regressand and both regressors, so their errors
are correlated. Our correction for all of it is a PLANTED calibration: honest, but one
method, and our own.

THE SECOND ESTIMATOR, in two parts.

  STACKED. For a group pair, every item's mean-zero steering vector is stacked end to end
  and one regression is fitted over all of them. 80+ dimensions instead of 3-5, one
  coefficient pair per GROUP PAIR instead of per cell. No collinearity gate: at this
  dimension the basis is identified, and dropping the cells the per-cell gate drops would
  make the two estimators disagree for an uninteresting reason.

  ANALYTICALLY CORRECTED. With u = pA - ppop, v = pB - ppop, t = pAB - ppop, the
  measurement errors share the baseline, so per coordinate

      Var(du) = V_A + V_pop,   Cov(du, dv) = V_pop,   Cov(du, dt) = V_pop,

  and the corrected fit is (X'X - Sxx)^-1 (X't - sxt). THE OFF-DIAGONAL OF Sxx AND THE
  WHOLE OF sxt ARE THE SHARED BASELINE -- the correlated-error term concern 2 is about,
  which the planted replay can measure but has no analytic handle on. Zeroing them gives
  the naive attenuation-only correction, reported beside the full one so the size of that
  term is a number.

CLUSTERING. Stacking dissolves the per-item observations the bootstrap clusters on, which
would abandon rule 4 silently. So the interval resamples STEMS and rebuilds every pair's
stacked design from the resampled items before refitting.

Append-only: writes to --out, never mutates an existing artefact.
"""
from __future__ import annotations

import argparse
import collections
import csv
import json
import pathlib
import sys

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from planted_replay import ARMS, headline_cells
from run_depth2_snr import INSERT_ITEMS, means_and_vars, stem_map
from run_mixture_baseline import CONFIG
from run_planted_additive import human_side

from idcollapse.provenance import bases_for

OUT = {"gemma_c": "results/pilot/stacked_eiv.json",
       "gemma_b": "results/pilot/stacked_eiv_gemma_b.json",
       "mistral_b": "results/pilot/stacked_eiv_mistral_b.json",
       "gemma27_c": "results/pilot/stacked_eiv_gemma27_c.json"}
# 2026-11-26: both Gemma chat arms are rerun and stand in (docs/PILOT.md,
# RESULT G); their entries name the rerun's artefacts.
CELLS = {"gemma_c": "results/pilot/depth2_budget_cells_gemma_c_rerun.csv",
         "gemma_b": "results/pilot/depth2_budget_cells_gemma_b_pop24_cal.csv",
         "mistral_b": "results/pilot/depth2_budget_cells_mistral_b.csv",
         "gemma27_c": "results/pilot/depth2_budget_cells_gemma27_c_rerun.csv"}
GATE = {"gemma_c": "results/pilot/depth2_snr_gemma_c_rerun.json",
        "gemma_b": "results/pilot/depth2_snr_gemma_b_pop24_cal.json",
        "mistral_b": "results/pilot/depth2_snr_mistral_b.json",
        "gemma27_c": "results/pilot/depth2_snr_gemma27_c_rerun.json"}
# Which matched block each arm's headline uses. Per arm, because Mistral B's headline is
# the full-item reading -- the defect the 2026-10-06 audit found in run_stratified_gap.
HEADLINE_BASIS = {"gemma_c": "UNFILTERED, leave-3-out",
                  "gemma_b": "UNFILTERED, leave-3-out",
                  "mistral_b": "UNFILTERED",
                  "gemma27_c": "UNFILTERED, leave-3-out"}
N_BOOT = 2000
# Below this many items a pair's stacked regression is not meaningfully higher-dimensional
# than the per-cell one it replaces, so it is dropped and counted rather than fitted.
MIN_ITEMS_PER_PAIR = 5
VOID_DEGENERATE_SHARE = 0.10


def fit(u, v, t, Sxx, sxt):
    """(alpha, beta) from the corrected normal equations, or None if degenerate."""
    X = np.column_stack([u, v])
    A = X.T @ X - Sxx
    b = X.T @ t - sxt
    det = A[0, 0] * A[1, 1] - A[0, 1] * A[1, 0]
    # A corrected moment matrix can lose positive-definiteness when the correction
    # exceeds the observed second moments -- which happens exactly when the signal is
    # smaller than the noise it is being cleaned of. That is a refusal, not a fit.
    if not np.isfinite(det) or abs(det) < 1e-18 or A[0, 0] <= 0 or A[1, 1] <= 0:
        return None
    try:
        coef = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return None
    return float(coef[0]), float(coef[1])


def build_model(slug, cells):
    """{pair_key: {stem: (u, v, t, VA, VB, Vpop, Vpair)}} for one arm, per item.

    V's are per-coordinate variances OF THE MEAN, so the measured per-option variance
    divided by that cell's own run count -- not the arm's maximum, which is defect 13.
    Vpair is the pair cell's own variance. This estimator does not use it, because a
    regressand's noise does not bias a coefficient; run_stacked_diagnostics.py needs it
    for the joint error moment that lambda-hat is the smallest root of.
    """
    mv = means_and_vars(slug)
    pop = {i: v for (_k, i), v in mv[0].items()}
    d1, d2 = mv[1], mv[2]
    out: dict = collections.defaultdict(dict)
    for key, item, stem, k, _ma, _mb in cells:
        parts = key.split("|")
        if item not in pop:
            continue
        a, b = d1.get((parts[0], item)), d1.get((parts[1], item))
        pair = d2.get((key, item))
        if a is None or b is None or pair is None:
            continue
        pm, pv, pr = pop[item]
        if not (len(a[0]) == len(b[0]) == len(pm) == len(pair[0]) == k):
            continue
        out[key][stem] = (a[0] - pm, b[0] - pm, pair[0] - pm,
                          a[1] / a[2], b[1] / b[2], pv / pr,
                          np.asarray(pair[1], float) / max(pair[2], 1))
    return out


def build_human(cfg, cells):
    """The same structure on the human instrument, with multinomial variances.

    p(1-p)/n_eff per coordinate, at each cell's own Kish effective n -- the same
    variance the energy correction uses everywhere else in this work.
    """
    hpop, h1, h2 = human_side(cfg)
    out: dict = collections.defaultdict(dict)
    for key, item, stem, k, _ma, _mb in cells:
        parts = key.split("|")
        skey = "|".join(sorted(parts))
        if item not in hpop or (skey, item) not in h2:
            continue
        hA, hB = h1.get((parts[0], item)), h1.get((parts[1], item))
        if hA is None or hB is None:
            continue
        pm, npop = hpop[item]
        if not (len(hA[0]) == len(hB[0]) == len(pm) == k):
            continue
        pair, npair = h2[(skey, item)]

        def var(p, n):
            return np.asarray(p, float) * (1.0 - np.asarray(p, float)) / max(n, 1.0)

        out[key][stem] = (hA[0] - pm, hB[0] - pm, pair - pm,
                          var(hA[0], hA[1]), var(hB[0], hB[1]), var(pm, npop),
                          var(pair, npair))
    return out


def pair_fits(data, stems, *, shared: bool):
    """{pair_key: (alpha, beta)} over the given stems, stacked per pair.

    `shared=False` zeroes the off-diagonal and the cross term, which is the naive
    attenuation-only correction: it treats the three estimates as independent when one
    baseline is subtracted from all of them.
    """
    out, degenerate = {}, 0
    for key, byitem in data.items():
        us, vs, ts = [], [], []
        suu = svv = suv = sut = svt = 0.0
        n_items = 0
        for stem in stems:
            got = byitem.get(stem)
            if got is None:
                continue
            # Leading six only: a seventh field, the pair cell's own variance, was
            # added for the lambda-hat diagnostic and this estimator must not see it.
            u, v, t, VA, VB, Vpop = got[:6]
            us.append(u)
            vs.append(v)
            ts.append(t)
            suu += float((VA + Vpop).sum())
            svv += float((VB + Vpop).sum())
            if shared:
                shared_term = float(Vpop.sum())
                suv += shared_term
                sut += shared_term
                svt += shared_term
            n_items += 1
        if n_items < MIN_ITEMS_PER_PAIR:
            continue
        Sxx = np.array([[suu, suv], [suv, svv]])
        sxt = np.array([sut, svt])
        got = fit(np.concatenate(us), np.concatenate(vs), np.concatenate(ts),
                  Sxx, sxt)
        if got is None:
            degenerate += 1
            continue
        out[key] = got
    return out, degenerate


def summarise(model, human, stems, *, shared, rng, n_boot):
    """Median budgets and the paired gap over group pairs, bootstrapped on stems."""
    mf, mdeg = pair_fits(model, stems, shared=shared)
    hf, hdeg = pair_fits(human, stems, shared=shared)
    both = sorted(set(mf) & set(hf))
    if not both:
        return None
    mb = np.array([mf[k][0] + mf[k][1] for k in both])
    hb = np.array([hf[k][0] + hf[k][1] for k in both])

    # The split, not just the sum. |alpha - beta| and the dominant share are what
    # the asymmetry inversion reports, so they are what makes the two estimators
    # comparable ON THE MECHANISM rather than only on the budget. The pre-registered
    # verdict covers the gap; this is reported beside it because the mechanism claim
    # does not follow from the budget agreeing.
    def absdiff(f, keys):
        return np.array([abs(f[k][0] - f[k][1]) for k in keys])

    def domshare(f, keys):
        out = []
        for k in keys:
            a, b = f[k]
            s = a + b
            out.append(max(abs(a), abs(b)) / abs(s) if abs(s) > 1e-12 else np.nan)
        return np.array(out)

    boot = {"model": [], "human": [], "gap": [],
            "absdiff_model": [], "absdiff_human": []}
    uniq = np.asarray(sorted(stems))
    for _ in range(n_boot):
        drawn = list(rng.choice(uniq, size=len(uniq), replace=True))
        bmf, _d1 = pair_fits(model, drawn, shared=shared)
        bhf, _d2 = pair_fits(human, drawn, shared=shared)
        keys = sorted(set(bmf) & set(bhf))
        if not keys:
            continue
        m = np.array([bmf[k][0] + bmf[k][1] for k in keys])
        h = np.array([bhf[k][0] + bhf[k][1] for k in keys])
        boot["model"].append(float(np.median(m)))
        boot["human"].append(float(np.median(h)))
        boot["gap"].append(float(np.median(h - m)))
        boot["absdiff_model"].append(float(np.median(absdiff(bmf, keys))))
        boot["absdiff_human"].append(float(np.median(absdiff(bhf, keys))))

    def ci(name, point):
        arr = np.asarray(boot[name], float)
        lo, hi = np.percentile(arr, [2.5, 97.5])
        return {"point": float(point), "ci": [float(lo), float(hi)],
                "se": float(np.std(arr, ddof=1)), "n_boot": int(arr.size)}

    return {
        "model_budget": ci("model", np.median(mb)),
        "human_budget": ci("human", np.median(hb)),
        "gap_human_minus_model": ci("gap", np.median(hb - mb)),
        "n_pairs": len(both),
        "n_pairs_model": len(mf), "n_pairs_human": len(hf),
        "degenerate_model": mdeg, "degenerate_human": hdeg,
        "degenerate_share_model": mdeg / max(len(mf) + mdeg, 1),
        "alpha_median_model": float(np.median([mf[k][0] for k in both])),
        "beta_median_model": float(np.median([mf[k][1] for k in both])),
        "alpha_median_human": float(np.median([hf[k][0] for k in both])),
        "beta_median_human": float(np.median([hf[k][1] for k in both])),
        "absdiff_model": ci("absdiff_model", np.median(absdiff(mf, both))),
        "absdiff_human": ci("absdiff_human", np.median(absdiff(hf, both))),
        "dominant_share_model": float(np.nanmedian(domshare(mf, both))),
        "dominant_share_human": float(np.nanmedian(domshare(hf, both))),
    }


PAIRED = "results/pilot/planted_additive_paired.json"
NESTED_PAIRED = "results/pilot/planted_additive_paired_nested.json"
# The blend artefact's human calibration, refit nested, for the arms that
# inherit a blend line instead of a paired plant. Pre-registered 2026-10-23
# night as the first of "the two plants the first refit left standing".
NESTED_BLEND = "results/pilot/planted_blend_nested{suffix}.json"


def inherited(arm, human_nested=False):
    """The de-attenuated figures the paper reports, for the comparison.

    `human_nested` reads the de-attenuated figures off the plant refit with
    nested survey draws, pre-registered 2026-10-23, instead of the plant that
    draws an intersection and its singles independently. Nothing else in this
    script touches a plant: the stacked and closed-form estimates subtract their
    own measured moments, so with the flag every estimate here is bit-identical
    and only this block and the verdict that compares against it move. That is
    the whole reason the flag exists rather than a second script.

    TWO SOURCES, because the two kinds of arm inherit two different plants. The
    primary arm inherits the paired plant and reads `planted_additive_paired*`;
    every other arm inherits the blend artefact's two-point line and reads
    `planted_blend*`. The flag swaps each for its own refit, so the arms stay
    on comparable plants, which is the point: a table whose de-attenuated
    column sat on one refitted cell and two un-refitted ones is the mixed basis
    this project's move rule forbids.
    """
    g = json.loads(pathlib.Path(GATE[arm]).read_text())
    m = g["matched"][HEADLINE_BASIS[arm]]
    out = {"measured_model": m["model_budget"], "measured_human": m["human_budget"],
           "measured_gap": m["gap_human_minus_model"],
           "_basis": HEADLINE_BASIS[arm]}
    if arm == "gemma_c":
        # NAMED ONLY ON THE NESTED PATH. The committed artefact predates this
        # field and results/** is append-only, so adding it unconditionally
        # would make the default path stop reproducing the file on disk -- and
        # byte-identity of that path is the test that the flag changes nothing
        # but the comparison.
        if human_nested:
            out["_plant"] = "nested survey draws"
        d = json.loads(pathlib.Path(
            NESTED_PAIRED if human_nested else PAIRED).read_text())
        out["deattenuated_model"] = d["model_budget"]["deattenuated"]
        out["deattenuated_human"] = d["human_budget"]["deattenuated"]
        out["deattenuated_gap"] = d["gap"]["deattenuated"]
    else:
        suffix = "" if arm == "gemma_c" else "_" + arm
        if human_nested:
            out["_plant"] = "nested survey draws"
            b = json.loads(pathlib.Path(
                NESTED_BLEND.format(suffix=suffix)).read_text())
            # The refit replays the human limb on its own stream and READS the
            # model limb, so `calibration` is keyed by leg first. The nested
            # leg is the one the paper is on; the independent one is kept there
            # as the superseded basis and is not read here.
            cal = b["calibration"]["nested"]["shared"]
        else:
            b = json.loads(pathlib.Path(
                f"results/pilot/planted_blend{suffix}.json").read_text())
            cal = b["calibration"]["shared"]
        out["deattenuated_model"] = {"point": cal["model"]["deattenuated"]}
        out["deattenuated_human"] = {"point": cal["human"]["deattenuated"]}
        out["deattenuated_gap"] = {"point": cal["gap_deattenuated"]}
    return out


def verdict(stacked, inh, degenerate_share):
    """The pre-registered reading: mutual containment of the two gap estimates."""
    if degenerate_share > VOID_DEGENERATE_SHARE:
        return {"name": "VOID -- the stacked fit is degenerate on more than a tenth "
                        "of pairs", "degenerate_share": degenerate_share}
    s = stacked["gap_human_minus_model"]
    i_point = inh["deattenuated_gap"].get("point")
    i_ci = inh["deattenuated_gap"].get("ci")
    s_in_i = bool(i_ci and i_ci[0] <= s["point"] <= i_ci[1])
    i_in_s = bool(i_point is not None and s["ci"][0] <= i_point <= s["ci"][1])
    if s_in_i and i_in_s:
        name = "CORROBORATED"
    elif s_in_i or i_in_s:
        name = "PARTIAL"
    else:
        name = "DISAGREE"
    return {"name": name, "stacked_gap": s["point"], "stacked_ci": s["ci"],
            "inherited_gap": i_point, "inherited_ci": i_ci,
            "stacked_inside_inherited": s_in_i,
            "inherited_inside_stacked": i_in_s,
            "degenerate_share": degenerate_share}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=sorted(ARMS), default="gemma_c")
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--human-nested", action="store_true",
                    help="compare against the de-attenuated figures from the "
                         "plant refit with nested survey draws "
                         "(pre-registered 2026-10-23) instead of the plant "
                         "that draws them independently. The primary arm reads "
                         "the refitted paired plant; the other arms read the "
                         "refitted blend calibration. Writes its own artefact.")
    args = ap.parse_args()

    slug, label, _c = ARMS[args.arm]
    out_path = pathlib.Path(
        args.out or (OUT[args.arm].replace(".json", "_nested.json")
                     if args.human_nested else OUT[args.arm]))
    cfg = yaml.safe_load(CONFIG.read_text())
    rng = np.random.default_rng(int(cfg["seed"]) + 77)

    basis = HEADLINE_BASIS[args.arm]
    # The item basis is the arm's OWN. headline_cells drops the insert-defect items;
    # Mistral B's headline keeps them, so that arm reads every cell. Computing the
    # second estimator on a different item set from the first would not be a
    # comparison -- the defect the 2026-10-06 audit found one file over.
    cells = (headline_cells(CELLS[args.arm]) if basis.endswith("leave-3-out")
             else _all_cells(CELLS[args.arm]))
    stems = sorted({c[2] for c in cells})

    print("=" * 90)
    print(f"STACKED + CLOSED-FORM EIV -- {label}")
    print(f"  item basis {basis}   {len(cells):,} cells over {len(stems)} stems")
    print("=" * 90)

    model = build_model(slug, cells)
    human = build_human(cfg, cells)
    print(f"  group pairs with model data {len(model):,}, human {len(human):,}")

    out = {
        "_preregistered": ("docs/PILOT.md, 'a second estimator, stacked and "
                           "analytically corrected' (2026-10-06)"),
        "_prompted_by": ("docs/reviews/2026-10-06-external-review.md, concern 2"),
        "_arm": slug, "_arm_label": label, "_cells": CELLS[args.arm],
        "_item_basis": basis, "_min_items_per_pair": MIN_ITEMS_PER_PAIR,
        "_run_basis": bases_for("results/gen", [slug]),
        "_n_stems": len(stems),
        "estimates": {}, "inherited": inherited(args.arm, args.human_nested),
    }

    for shared in (True, False):
        name = "shared_baseline" if shared else "naive"
        got = summarise(model, human, stems, shared=shared, rng=rng,
                        n_boot=args.n_boot)
        if got is None:
            continue
        out["estimates"][name] = got
        print(f"\n  --- {name} correction")
        for k in ("model_budget", "human_budget", "gap_human_minus_model"):
            v = got[k]
            print(f"    {k:<24} {v['point']:+.4f} "
                  f"[{v['ci'][0]:+.4f}, {v['ci'][1]:+.4f}]")
        print(f"    alpha/beta model {got['alpha_median_model']:+.3f} / "
              f"{got['beta_median_model']:+.3f}   human "
              f"{got['alpha_median_human']:+.3f} / "
              f"{got['beta_median_human']:+.3f}")
        print(f"    pairs {got['n_pairs']}   degenerate "
              f"{got['degenerate_model']} model / {got['degenerate_human']} human")

    if "shared_baseline" in out["estimates"]:
        s = out["estimates"]["shared_baseline"]
        out["verdict"] = verdict(s, out["inherited"],
                                 s["degenerate_share_model"])
        # THE SPLIT COMPARISON, which the pre-registered gap verdict says nothing
        # about and which is what the mechanism claim rests on. Reported whatever it
        # shows; no threshold is applied, because none was fixed in advance for it.
        grid = pathlib.Path(
            "results/pilot/asymmetry_grid" +
            ("" if args.arm == "gemma_c" else "_" + args.arm) + "_extended.json")
        if grid.exists():
            g = json.loads(grid.read_text())["verdict"]["shared"]["model"]
            out["split_comparison"] = {
                "stacked_absdiff": s["absdiff_model"]["point"],
                "stacked_absdiff_ci": s["absdiff_model"]["ci"],
                "stacked_dominant_share": s["dominant_share_model"],
                "stacked_alpha": s["alpha_median_model"],
                "stacked_beta": s["beta_median_model"],
                "inverted_absdiff": g["asymmetry"],
                "inverted_absdiff_ci": g["ci"],
                "inverted_alpha": g["alpha"], "inverted_beta": g["beta"],
                "inverted_verdict": g["name"],
                "intervals_overlap": bool(
                    s["absdiff_model"]["ci"][0] <= g["ci"][1]
                    and g["ci"][0] <= s["absdiff_model"]["ci"][1]),
                "_what": ("the two estimators' de-attenuated splits side by side. The "
                          "gap verdict above is about the SUM; agreement there is not "
                          "agreement about the mechanism")}
            sc = out["split_comparison"]
            print(f"\n  SPLIT, stacked: alpha {sc['stacked_alpha']:+.3f} "
                  f"beta {sc['stacked_beta']:+.3f}  |a-b| "
                  f"{sc['stacked_absdiff']:.3f} "
                  f"[{sc['stacked_absdiff_ci'][0]:.3f}, "
                  f"{sc['stacked_absdiff_ci'][1]:.3f}]")
            print(f"  SPLIT, inverted: alpha {sc['inverted_alpha']:+.3f} "
                  f"beta {sc['inverted_beta']:+.3f}  |a-b| "
                  f"{sc['inverted_absdiff']:.3f} "
                  f"[{sc['inverted_absdiff_ci'][0]:.3f}, "
                  f"{sc['inverted_absdiff_ci'][1]:.3f}]"
                  f"   ({sc['inverted_verdict']})")
            print(f"  the two splits' intervals overlap: "
                  f"{sc['intervals_overlap']}")
        v = out["verdict"]
        print(f"\n  inherited de-attenuated gap "
              f"{out['inherited']['deattenuated_gap'].get('point')}")
        print(f"  VERDICT {v['name']}")
        if "naive" in out["estimates"]:
            d = (s["gap_human_minus_model"]["point"]
                 - out["estimates"]["naive"]["gap_human_minus_model"]["point"])
            out["shared_baseline_term"] = {
                "gap_shift_vs_naive": d,
                "_what": ("how much the shared-baseline moments move the gap. This is "
                          "concern 2's correlated-error term, as a number")}
            print(f"  shared-baseline term, on the gap: {d:+.4f}")

    if out_path.exists():
        print(f"\n  REFUSING to overwrite {out_path} -- results are append-only")
        return 1
    out_path.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"\nwrote {out_path}")
    return 0


def _all_cells(path):
    out = []
    for r in csv.DictReader(open(path)):
        out.append((r["profile_key"], r["item"], r["stem"], int(r["k"]),
                    float(r["model_alpha"]), float(r["model_beta"])))
    return out


if __name__ == "__main__":
    raise SystemExit(main())
