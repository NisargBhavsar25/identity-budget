#!/usr/bin/env python
"""An instrumental-variables cross-check that never forms S.

PRE-REGISTERED in docs/PILOT.md, "an instrumental-variables cross-check that subtracts no
moments" (2026-10-06). Phase B item 10 of docs/reviews/2026-10-06-answers-plan.md; answer 3's
closing suggestion.

WHY THIS IS NOT A REDUNDANT THIRD OPINION. Every corrected estimate in this paper rests on
SUBTRACTING a measured noise moment -- the planted calibration implicitly, the stacked
estimator explicitly as X'X - Sxx. The diagnostics checked the subtraction's shape and rough
size and found one arm where the realised moments run 1.19-1.21 times what is subtracted. An
estimator that never forms S is the only one whose answer does not depend on our variance
estimates being right.

THE ESTIMATOR. Split an arm's generation runs into two disjoint halves AT EVERY DEPTH,
including the population baseline, and centre each half's vectors on ITS OWN half's baseline.
With X1 = [u1, v1] and y1 = t1 from half one and Z2 = [u2, v2] from half two,

    b_IV = (Z2' X1)^-1 Z2' y1

and both expectations are clean, because the two halves' measurement errors are independent:
E[Z2'X1] = U'U with no +S term, and E[Z2'y1] = U'T. IF THE BASELINE WERE SHARED, Z'X would
carry Var(eps_pop) and the whole point would be lost -- which is why the split is at every
depth and is asserted below rather than assumed.

THE COST, stated rather than discovered: each half has half the runs, so every vector is
noisier by sqrt(2) and the instrument is correspondingly weaker. Gemma C has 4 depth-2 runs,
so its halves have 2 each. This is the least precise estimator in this work and it is run for
its independence from S.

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

from planted_replay import ARMS
from run_depth2_snr import means_and_vars
from run_endpoints import load
from run_mixture_baseline import CONFIG
from run_snr_corrected import per_option_var
from run_stacked_eiv import (CELLS, HEADLINE_BASIS, MIN_ITEMS_PER_PAIR, _all_cells,
                             build_model, headline_cells, pair_fits)

from idcollapse.provenance import bases_for

OUT = {"gemma_c": "results/pilot/iv_crosscheck.json",
       "gemma_b": "results/pilot/iv_crosscheck_gemma_b.json",
       "mistral_b": "results/pilot/iv_crosscheck_mistral_b.json",
       "gemma27_c": "results/pilot/iv_crosscheck_gemma27_c.json"}
# 2026-11-26: both Gemma chat arms are rerun and stand in (docs/PILOT.md,
# RESULT G); their entries name the rerun's artefacts.
STACKED = {"gemma_c": "results/pilot/stacked_eiv_gemma_c_rerun.json",
           "gemma_b": "results/pilot/stacked_eiv_gemma_b.json",
           "mistral_b": "results/pilot/stacked_eiv_mistral_b.json",
           "gemma27_c": "results/pilot/stacked_eiv_gemma27_c_rerun.json"}
N_BOOT = 2000
# Conventional weak-instrument thresholds, reported rather than invented here.
WEAK_F, VERY_WEAK_F = 10.0, 5.0


def half_means(slug):
    """{half: {depth: {(key, item): (mean_p, n_runs)}}} over two disjoint run halves.

    Runs are split by sorted run index: the lower half and the upper half. Deterministic,
    and it does not depend on a seed, because which runs go in which half is arbitrary and
    the estimator is reported both ways round anyway.
    """
    by: dict = {0: collections.defaultdict(dict), 1: collections.defaultdict(dict),
                2: collections.defaultdict(dict)}
    for r in load(slug):
        if not r["parse_ok"] or r["depth"] not in by:
            continue
        c = np.array(r["counts"], float)
        if c.sum() <= 0:
            continue
        key = (r["profile_key"] if r["depth"] else "_pop", r["item"])
        by[r["depth"]][key][r["run"]] = c / c.sum()
    out: dict = {1: {0: {}, 1: {}, 2: {}}, 2: {0: {}, 1: {}, 2: {}}}
    for d, cells in by.items():
        for key, runs in cells.items():
            ks = sorted(runs)
            if len(ks) < 4:
                # Two runs per half is the minimum for any variance at all; below four
                # runs a cell cannot be split and is dropped from this estimator.
                continue
            mid = len(ks) // 2
            for h, part in ((1, ks[:mid]), (2, ks[mid:])):
                out[h][d][key] = (np.mean([runs[i] for i in part], axis=0), len(part))
    return out


def design_from_halves(halves, cells, x_half, z_half):
    """{pair: {stem: (u_x, v_x, t_x, u_z, v_z)}} with each half on its OWN baseline."""
    out: dict = collections.defaultdict(dict)
    hx, hz = halves[x_half], halves[z_half]
    for key, item, stem, k, _ma, _mb in cells:
        parts = key.split("|")
        px, pz = hx[0].get(("_pop", item)), hz[0].get(("_pop", item))
        if px is None or pz is None:
            continue
        ax, bx = hx[1].get((parts[0], item)), hx[1].get((parts[1], item))
        az, bz = hz[1].get((parts[0], item)), hz[1].get((parts[1], item))
        tx = hx[2].get((key, item))
        if None in (ax, bx, az, bz, tx):
            continue
        if not (len(ax[0]) == len(az[0]) == len(px[0]) == len(pz[0]) == k):
            continue
        out[key][stem] = (ax[0] - px[0], bx[0] - px[0], tx[0] - px[0],
                          az[0] - pz[0], bz[0] - pz[0])
    return out


def iv_fits(design, stems):
    """{pair: (alpha, beta)} plus the first-stage diagnostics, per group pair."""
    coef, diag, degenerate = {}, {}, 0
    for key, byitem in design.items():
        ux, vx, tx, uz, vz = [], [], [], [], []
        n_items = 0
        for stem in stems:
            got = byitem.get(stem)
            if got is None:
                continue
            ux.append(got[0])
            vx.append(got[1])
            tx.append(got[2])
            uz.append(got[3])
            vz.append(got[4])
            n_items += 1
        if n_items < MIN_ITEMS_PER_PAIR:
            continue
        X = np.column_stack([np.concatenate(ux), np.concatenate(vx)])
        Z = np.column_stack([np.concatenate(uz), np.concatenate(vz)])
        y = np.concatenate(tx)
        ZX = Z.T @ X
        det = ZX[0, 0] * ZX[1, 1] - ZX[0, 1] * ZX[1, 0]
        # The first stage, per regressor: regress each column of X on both columns of Z
        # and read the F for the instruments. Reported BEFORE the estimate, because weak
        # instruments make an IV estimate badly behaved in a way its SE does not show.
        fs = []
        n, p = X.shape[0], Z.shape[1]
        for j in range(2):
            try:
                beta, *_ = np.linalg.lstsq(Z, X[:, j], rcond=None)
            except np.linalg.LinAlgError:
                fs.append(0.0)
                continue
            resid = X[:, j] - Z @ beta
            centred = X[:, j] - X[:, j].mean()
            ssr = float(centred @ centred - resid @ resid)
            sse = float(resid @ resid)
            fs.append(ssr / p / (sse / max(n - p, 1)) if sse > 0 else np.inf)
        ZtZ = Z.T @ Z
        try:
            conc = float(np.linalg.eigvalsh(
                ZX.T @ np.linalg.inv(ZtZ) @ ZX).min())
        except np.linalg.LinAlgError:
            conc = None
        diag[key] = {"first_stage_f": fs, "min_first_stage_f": float(min(fs)),
                     "concentration": conc, "n_items": n_items, "n_rows": n}
        if not np.isfinite(det) or abs(det) < 1e-18:
            degenerate += 1
            continue
        try:
            b = np.linalg.solve(ZX, Z.T @ y)
        except np.linalg.LinAlgError:
            degenerate += 1
            continue
        coef[key] = (float(b[0]), float(b[1]))
    return coef, diag, degenerate


def summarise(coef):
    if not coef:
        return None
    a = np.array([v[0] for v in coef.values()])
    b = np.array([v[1] for v in coef.values()])
    return {"n_pairs": int(a.size), "budget": float(np.median(a + b)),
            "alpha": float(np.median(a)), "beta": float(np.median(b)),
            "signed_diff": float(np.median(a - b))}


def boot(designs, stems, rng, n_boot):
    """Stem-clustered intervals on the averaged-over-orderings budget."""
    uniq = np.asarray(sorted(stems))
    acc: dict = collections.defaultdict(list)
    for _ in range(n_boot):
        drawn = list(rng.choice(uniq, size=len(uniq), replace=True))
        per = []
        for d in designs:
            c, _dg, _deg = iv_fits(d, drawn)
            s = summarise(c)
            if s:
                per.append(s)
        if len(per) != len(designs):
            continue
        for k in ("budget", "alpha", "beta", "signed_diff"):
            acc[k].append(float(np.mean([s[k] for s in per])))
    out = {}
    for k, v in acc.items():
        arr = np.asarray(v, float)
        arr = arr[np.isfinite(arr)]
        if arr.size < 2:
            continue
        lo, hi = np.percentile(arr, [2.5, 97.5])
        out[k] = {"ci": [float(lo), float(hi)], "se": float(np.std(arr, ddof=1)),
                  "width": float(hi - lo), "n_boot": int(arr.size)}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=sorted(ARMS), default="gemma_c")
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args()

    slug, label, _c = ARMS[args.arm]
    out_path = pathlib.Path(args.out or OUT[args.arm])
    cfg = yaml.safe_load(CONFIG.read_text())
    rng = np.random.default_rng(int(cfg["seed"]) + 227)

    basis = HEADLINE_BASIS[args.arm]
    cells = (headline_cells(CELLS[args.arm]) if basis.endswith("leave-3-out")
             else _all_cells(CELLS[args.arm]))
    stems = sorted({c[2] for c in cells})
    print("=" * 96)
    print(f"IV CROSS-CHECK, no moments subtracted -- {label}   item basis {basis}")
    print("=" * 96)

    halves = half_means(slug)
    runs = {d: sorted({n for _k, (_m, n) in halves[1][d].items()})
            for d in (0, 1, 2)}
    print(f"  runs per half: depth-0 {runs[0]}, depth-1 {runs[1]}, "
          f"depth-2 {runs[2]}")
    # ASSERTED, not assumed: the two halves must share no run at any depth, or Z'X
    # carries a variance term and the estimator loses its only advantage.
    full = means_and_vars(slug)
    for d in (0, 1, 2):
        n1 = {k: v[1] for k, v in halves[1][d].items()}
        n2 = {k: v[1] for k, v in halves[2][d].items()}
        for k in set(n1) & set(n2):
            tot = full[d].get(k)
            if tot is not None and n1[k] + n2[k] != tot[2]:
                print(f"  REFUSING: depth-{d} cell {k} splits {n1[k]}+{n2[k]} against "
                      f"{tot[2]} runs -- the halves are not a partition")
                return 1
    print("  the halves are a partition of the runs at every depth")

    designs = [design_from_halves(halves, cells, 1, 2),
               design_from_halves(halves, cells, 2, 1)]
    per_order, diags = [], []
    for i, d in enumerate(designs, start=1):
        c, dg, deg = iv_fits(d, stems)
        s = summarise(c)
        per_order.append({"x_half": i, "z_half": 3 - i, "summary": s,
                          "degenerate": deg, "n_pairs_with_diagnostics": len(dg)})
        diags.append(dg)
        if s:
            print(f"  halves x={i} z={3 - i}: budget {s['budget']:+.4f}  a/b "
                  f"{s['alpha']:+.3f}/{s['beta']:+.3f}  pairs {s['n_pairs']}  "
                  f"degenerate {deg}")

    allf = [v["min_first_stage_f"] for dg in diags for v in dg.values()]
    conc = [v["concentration"] for dg in diags for v in dg.values()
            if v["concentration"] is not None]
    first_stage = {
        "median_min_first_stage_f": float(np.median(allf)) if allf else None,
        "q25": float(np.quantile(allf, .25)) if allf else None,
        "q75": float(np.quantile(allf, .75)) if allf else None,
        "share_below_10": float(np.mean(np.asarray(allf) < WEAK_F)) if allf else None,
        "share_below_5": float(np.mean(np.asarray(allf) < VERY_WEAK_F)) if allf else None,
        "median_concentration": float(np.median(conc)) if conc else None,
        "n_pair_orderings": len(allf),
        "_thresholds": {"weak": WEAK_F, "very_weak": VERY_WEAK_F},
        "_read_before_the_estimate": True,
    }
    print(f"  FIRST STAGE: median min F {first_stage['median_min_first_stage_f']:.2f} "
          f"[{first_stage['q25']:.2f}, {first_stage['q75']:.2f}]  "
          f"share F<10 {first_stage['share_below_10']:.1%}  "
          f"share F<5 {first_stage['share_below_5']:.1%}")
    weak = bool(first_stage["median_min_first_stage_f"] is not None
                and first_stage["median_min_first_stage_f"] < WEAK_F)

    ci = boot(designs, stems, rng, args.n_boot)
    avg = {k: float(np.mean([p["summary"][k] for p in per_order if p["summary"]]))
           for k in ("budget", "alpha", "beta", "signed_diff")}
    st = json.loads(pathlib.Path(STACKED[args.arm]).read_text())
    se = st["estimates"]["shared_baseline"]
    stacked_point = se["model_budget"]["point"]
    stacked_ci = se["model_budget"]["ci"]
    iv_ci = ci.get("budget", {}).get("ci")
    s_in_iv = bool(iv_ci and iv_ci[0] <= stacked_point <= iv_ci[1])
    iv_in_s = bool(stacked_ci[0] <= avg["budget"] <= stacked_ci[1])

    if weak:
        verdict = "WEAK INSTRUMENT"
    elif s_in_iv and iv_in_s:
        verdict = "CORROBORATED WITHOUT SUBTRACTION"
    elif s_in_iv or iv_in_s:
        verdict = "PARTIAL"
    else:
        verdict = "DISAGREE"

    out = {
        "_preregistered": ("docs/PILOT.md, 'an instrumental-variables cross-check that "
                           "subtracts no moments' (2026-10-06)"),
        "_prompted_by": ("docs/reviews/2026-10-06-reviewer-answers.md, answer 3's "
                         "closing suggestion; Phase B item 10"),
        "_arm": slug, "_arm_label": label, "_item_basis": basis,
        "_run_basis": bases_for("results/gen", [slug]),
        "_estimator": ("b = (Z2'X1)^-1 Z2'y1 on the stacked design, each half centred on "
                       "ITS OWN baseline, so no moment is subtracted anywhere"),
        "_runs_per_half": {str(d): runs[d] for d in (0, 1, 2)},
        "_cost": ("each half has half the runs, so every vector is noisier by sqrt(2) and "
                  "the instrument is correspondingly weaker. Run for independence from S, "
                  "not for precision"),
        "_n_stems": len(stems),
        "by_ordering": per_order, "averaged": avg, "intervals": ci,
        "first_stage": first_stage,
        "comparison_to_stacked": {
            "iv_budget": avg["budget"], "iv_ci": iv_ci,
            "iv_interval_width": ci.get("budget", {}).get("width"),
            "stacked_budget": stacked_point, "stacked_ci": stacked_ci,
            "stacked_interval_width": (stacked_ci[1] - stacked_ci[0]),
            "stacked_point_inside_iv": s_in_iv,
            "iv_point_inside_stacked": iv_in_s,
            "_width_matters": ("an interval wide enough to contain any answer is not "
                               "corroboration; the widths are reported for that reason")},
        "verdict": {"name": verdict, "weak_instrument": weak,
                    "_rule": ("the weak-instrument rule is applied BEFORE the estimate is "
                              "read: a median first-stage F below 10 means the estimate "
                              "is not interpreted, whatever it says")},
    }
    print(f"\n  IV budget (averaged over orderings) {avg['budget']:+.4f} "
          f"{np.round(iv_ci or [np.nan, np.nan], 4).tolist()}  width "
          f"{ci.get('budget', {}).get('width', float('nan')):.4f}")
    print(f"  stacked budget {stacked_point:+.4f} "
          f"{np.round(stacked_ci, 4).tolist()}  width "
          f"{stacked_ci[1] - stacked_ci[0]:.4f}")
    print(f"  VERDICT {verdict}")

    if out_path.exists():
        print(f"\n  REFUSING to overwrite {out_path} -- results are append-only")
        return 1
    out_path.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
