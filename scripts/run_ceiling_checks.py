#!/usr/bin/env python
"""Ceiling checks for reviewer W4 and the de-attenuated gap note.

Run:  python scripts/run_ceiling_checks.py        (no tokens, CPU only)

PRE-REGISTERED in docs/PILOT.md, block E of "work for the first review of the
rewrite" (2026-11-26): descriptive, no thresholds. Prompted by W4 of
docs/reviews/2026-11-26-review-tmlr-draft1.md (if single-feature shifts are
large, p_0 + s_A + s_B leaves the simplex and a budget of two is unreachable in
probability space) and by its minor note that the de-attenuated gap was
computed on the known-baseline line.

What is read and what is recomputed:

- Planted readings and clip rates are READ from planted_blend*.json and
  planted_blend_nested*.json. The two-feature plant's clip rate is the share of
  p_0 + s_A + s_B off the simplex on the arm's real vectors, so it is also the
  real-data off-simplex share.
- Shift norms, the off-simplex share and the log-ratio budget are recomputed
  from the generations on the two rerun arms (qwen7_c, mistral_c) and from the
  survey on every arm's headline cells. The Gemma generations are lost
  (CLAUDE.md), so their model side is read from saturation_gemma27.json and the
  depth2_snr artefacts, which hold medians and p90s of single norms but no
  IQR, no per-cell pair norm and nothing in log-ratio space.
- The log-ratio budget uses the centred log-ratio, which needs no reference
  option; least squares on CLR vectors equals least squares in any isometric
  log-ratio basis. Zeros are floored at FLOORS[0] before renormalising, with the
  other floors as a sensitivity. No planted reading exists in log-ratio space,
  so these budgets are measured, not de-attenuated.
- The de-attenuated gap is per cell then median, as run_deattenuated_gap.py
  does it, inverted through the blend artefacts' lines on both constructions.
  The rerun arms have no nested human line committed, so one is replayed here
  with run_planted_blend_nested.human_legs on its own stream.

Append-only: refuses to overwrite --out.
"""
from __future__ import annotations

import argparse
import csv
import json
import pathlib
import sys

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from planted_replay import ARMS, ArmReplay, headline_cells
from run_common_item_basis import derive_seed
from run_mixture_baseline import CONFIG
from run_planted_additive import human_side
from run_planted_blend_nested import human_legs

from idcollapse.geometry import decompose_with_residual
from idcollapse.groundtruth import _simplex_project
from idcollapse.inference import cluster_bootstrap

OUT = pathlib.Path("results/pilot/ceiling_checks.json")
SCOPE = "ceiling_checks"
REPORTED = ("gemma_c", "gemma27_c", "mistral_c", "qwen7_c", "gemma_b", "mistral_b")
# 2026-11-26: both Gemma chat arms are rerun and stand in (docs/PILOT.md,
# RESULT G), so they are recomputed from their generations like the others.
RERUN = ("qwen7_c", "mistral_c", "gemma_c", "gemma27_c")
FLOORS = (1e-3, 1e-4, 1e-2)
GENDER_PAIRINGS = ("caste_category|gender", "gender|religion", "gender|zone",
                   "gender|income")
PILOT = pathlib.Path("results/pilot")
SATURATION = PILOT / "saturation_gemma27.json"
SNR = {"gemma_c": "depth2_snr_pop24_cal", "gemma27_c": "depth2_snr_gemma27_c_r4",
       "gemma_b": "depth2_snr_gemma_b_pop24_cal", "mistral_b": "depth2_snr_mistral_b",
       "qwen7_c": "depth2_snr_qwen7_c_rerun", "mistral_c": "depth2_snr_mistral_c_rerun"}
# The paper's +0.004: model line from planted_additive.json, human line from the
# nested refit, per-cell gap. Reproduced first so the per-cell code is checked
# against a committed number before it is pointed at anything new.
PAPER_GAP = PILOT / "planted_additive_paired_nested.json"


def blend_path(arm, nested=False):
    stem = "planted_blend_nested" if nested else "planted_blend"
    if arm in ("gemma_c", "gemma27_c"):
        return PILOT / f"{stem}_{arm}_rerun.json"
    return PILOT / f"{stem}_{arm}.json"


def clr(p, floor):
    q = np.maximum(np.asarray(p, float), floor)
    q = np.log(q / q.sum())
    return q - q.mean()


def budget(t, u, v, cgate):
    got = decompose_with_residual(t, u, v, collinearity_gate=cgate)
    return float("nan") if got is None else got[0] + got[1]


def boot(stems, values, rng, n_boot):
    stems, values = np.asarray(stems), np.asarray(values, float)
    keep = np.isfinite(values)
    point, lo, hi = cluster_bootstrap(stems[keep], np.median, values[keep],
                                      n_boot=n_boot, rng=rng)
    return {"point": point, "ci": [lo, hi], "n": int(keep.sum()),
            "n_stems": int(len(np.unique(stems[keep])))}


def spread(x):
    x = np.asarray(x, float)
    q25, med, q75 = np.percentile(x, [25, 50, 75])
    return {"median": float(med), "iqr": [float(q25), float(q75)], "n": int(x.size)}


def synthetic_check(cgate):
    """Logit-additive and logit-collapse cells must read 2 and 1 in CLR space."""
    rng = np.random.default_rng(0)
    worst = 0.0
    for _ in range(200):
        k = int(rng.integers(4, 7))
        l0 = clr(rng.dirichlet(np.ones(k)), 0.0)
        sa, sb = rng.normal(0, 0.5, k), rng.normal(0, 0.5, k)
        sa, sb = sa - sa.mean(), sb - sb.mean()
        for truth, lp in ((2.0, l0 + sa + sb), (1.0, l0 + sa)):
            p = np.exp(lp) / np.exp(lp).sum()
            pa, pb = np.exp(l0 + sa), np.exp(l0 + sb)
            got = budget(clr(p, 0.0) - l0, clr(pa, 0.0) - l0,
                         clr(pb, 0.0) - l0, cgate)
            if np.isfinite(got):
                worst = max(worst, abs(got - truth))
    if worst > 1e-9:
        raise SystemExit(f"CLR budget fails its synthetic check ({worst:.2e})")
    return {"cells": 200, "max_abs_error": worst}


def cell_vectors(cells, pop, singles, pairs, pair_key):
    """(stem, key, p0, pA, pB, pAB) per headline cell present on one instrument."""
    out = []
    for key, item, stem, k, _a, _b in cells:
        a, b = key.split("|")
        if item not in pop or (a, item) not in singles or (b, item) not in singles:
            continue
        pab = pairs.get((pair_key(key), item))
        if pab is None:
            continue
        vecs = [np.asarray(x[0], float) for x in
                (pop[item], singles[(a, item)], singles[(b, item)], pab)]
        if all(len(v) == k for v in vecs):
            out.append((stem, key, item, *vecs))
    return out


def instrument_block(vecs, cgate, rng, n_boot):
    """Norms, off-simplex share and both budgets on one instrument's cells."""
    stems = [v[0] for v in vecs]
    na, nb, nab, off, prob = [], [], [], [], []
    clr_b = {f: [] for f in FLOORS}
    singles = {}
    for stem, key, item, p0, pa, pb, pab in vecs:
        sa, sb, sab = pa - p0, pb - p0, pab - p0
        na.append(np.linalg.norm(sa))
        nb.append(np.linalg.norm(sb))
        nab.append(np.linalg.norm(sab))
        for part, s in zip(key.split("|"), (sa, sb)):
            singles[(part, item)] = float(np.linalg.norm(s))
        off.append(_simplex_project(p0 + sa + sb)[1])
        prob.append(budget(sab, sa, sb, cgate))
        for f in FLOORS:
            l0 = clr(p0, f)
            clr_b[f].append(budget(clr(pab, f) - l0, clr(pa, f) - l0,
                                   clr(pb, f) - l0, cgate))
    off, prob = np.array(off), np.array(prob)
    sv = np.array(list(singles.values()))
    return {
        "n_cells": len(vecs),
        "norms_l2_per_cell": {"s_A": spread(na), "s_B": spread(nb),
                              "s_AB": spread(nab), "s_A_and_s_B": spread(na + nb)},
        "single_norms_l2_unique": {"median": float(np.median(sv)),
                                   "p90": float(np.percentile(sv, 90)),
                                   "n": int(sv.size)},
        "off_simplex": {"rate": float(off.mean()), "n": int(off.sum())},
        "budget_probability": boot(stems, prob, rng, n_boot),
        "budget_probability_inside_simplex": boot(
            np.asarray(stems)[~off], prob[~off], rng, n_boot),
        "budget_clr": {str(f): boot(stems, clr_b[f], rng, n_boot) for f in FLOORS},
        "_per_cell": {"keys": [(v[1], v[2]) for v in vecs], "stems": stems,
                      "prob": prob, "clr": clr_b},
    }


def paired_gap(model, human, rng, n_boot):
    """Median of per-cell human minus model, on cells both instruments fit."""
    hmap = dict(zip(human["keys"], range(len(human["keys"]))))
    out = {}
    for name, mv, hv in [("probability", model["prob"], human["prob"])] + [
            (f"clr_{f}", model["clr"][f], human["clr"][f]) for f in FLOORS]:
        st, d = [], []
        for i, key in enumerate(model["keys"]):
            j = hmap.get(key)
            if j is not None:
                st.append(model["stems"][i])
                d.append(hv[j] - mv[i])
        out[name] = boot(st, d, rng, n_boot)
    return out


def deattenuated_gap(cells_csv, lines, rng, n_boot):
    stems, m, h = [], [], []
    for r in csv.DictReader(open(cells_csv)):
        if r["insert_defect_item"] != "0" or int(r["k"]) < 4:
            continue
        stems.append(r["stem"])
        m.append(float(r["model_budget"]))
        h.append(float(r["human_budget"]))
    m, h = np.array(m), np.array(h)
    inv = {s: (lambda x, c=lines[s]: (x - c["intercept"]) / c["slope"])
           for s in ("model", "human")}
    meas = boot(stems, h - m, rng, n_boot)
    deat = boot(stems, inv["human"](h) - inv["model"](m), rng, n_boot)
    return {"lines": {s: {k: lines[s][k] for k in ("slope", "intercept")}
                      for s in lines},
            "measured": meas, "deattenuated": deat,
            "movement": deat["point"] - meas["point"]}


def planted_readings(arm):
    d = json.loads(blend_path(arm).read_text())
    out = {"source": str(blend_path(arm)), "cells": d["_cells"], "reps": d["_reps"]}
    for variant, plants in d["plants"].items():
        for plant, sides in plants.items():
            for side, g in sides.items():
                out.setdefault(variant, {}).setdefault(plant, {})[side] = {
                    "budget": g["budget"]["point"], "ci": g["budget"]["ci"],
                    "clip_rate": g["clip_rate"], "n_fits": g["n_fits"]}
    if blend_path(arm, nested=True).exists():
        n = json.loads(blend_path(arm, nested=True).read_text())
        out["human_nested"] = {
            v: {p: {"budget": n["legs"]["nested"][v][p]["point"],
                    "ci": n["legs"]["nested"][v][p]["ci"],
                    "clip_rate": n["legs"]["nested"][v][p]["clip_rate"]}
                for p in ("collapse", "additive")}
            for v in ("exact", "shared")}
    return out


def strip(x):
    if isinstance(x, dict):
        return {k: strip(v) for k, v in x.items() if k != "_per_cell"}
    return x


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--reps", type=int, default=20,
                    help="planted replay passes, as the blend artefacts used")
    args = ap.parse_args()
    out_path = pathlib.Path(args.out)
    if out_path.exists():
        raise SystemExit(f"REFUSING to overwrite {out_path} (append-only)")

    cfg = yaml.safe_load(CONFIG.read_text())
    seed, n_boot = cfg["seed"], int(cfg["analysis"]["n_boot"])
    cgate = float(cfg["analysis"]["collinearity_gate"])

    def rng(*parts):
        return np.random.default_rng(derive_seed(seed, SCOPE, *parts))

    sat = json.loads(SATURATION.read_text())
    result = {
        "_preregistered": ("docs/PILOT.md, 'PRE-REGISTERED: work for the first "
                           "review of the rewrite' (2026-11-26), block E; "
                           "descriptive, no thresholds"),
        "_prompted_by": ("docs/reviews/2026-11-26-review-tmlr-draft1.md, W4 and "
                         "the minor note on the de-attenuation construction"),
        "_seed": seed, "_seed_derivation": (
            f"run_common_item_basis.derive_seed(config_seed, '{SCOPE}', arm, "
            "quantity); the rerun arms' nested human lines use "
            "run_planted_blend_nested.human_legs' own stream"),
        "_n_boot": n_boot, "_reps": args.reps, "_collinearity_gate": cgate,
        "_clr_floors": {"primary": FLOORS[0], "sensitivity": list(FLOORS[1:]),
                        "rule": "p <- max(p, floor), renormalised, then centred log"},
        "_norm_unit": "L2 over options of p_g - p_0, raw (not noise-corrected)",
        "_synthetic_check_clr": synthetic_check(cgate),
        "arms": {},
    }

    # The paper's +0.004, reproduced on its own lines before anything new runs.
    pa = json.loads((PILOT / "planted_additive.json").read_text())
    pn = json.loads((PILOT / "planted_additive_nested.json").read_text())
    # The committed +0.004 was computed on the original Gemma C cells, not the
    # rerun's that ARMS now names.
    paper = deattenuated_gap(
        "results/pilot/depth2_budget_cells_pop24_cal.csv",
        {"model": pa["results"]["depth0"]["calibration"]["model"],
         "human": pn["legs"]["nested"]["deattenuated"]},
        rng("gemma_c", "paper_gap"), n_boot)
    committed = json.loads(PAPER_GAP.read_text())["gap"]["deattenuated"]["point"]
    if abs(paper["deattenuated"]["point"] - committed) > 1e-12:
        raise SystemExit("per-cell de-attenuation does not reproduce "
                         f"{PAPER_GAP}: {paper['deattenuated']['point']} vs {committed}")
    result["paper_gap_reproduction"] = {**paper, "committed": committed,
                                        "reproduces": True}

    hpop, h1, h2 = human_side(cfg)
    for arm in REPORTED:
        slug, label, cells_csv = ARMS[arm]
        print(f"== {arm}")
        cells = headline_cells(pathlib.Path(cells_csv))
        rec = {"label": label, "cells": cells_csv, "n_headline_cells": len(cells),
               "planted_readings": planted_readings(arm)}

        human = instrument_block(
            cell_vectors(cells, hpop, h1, h2,
                         lambda k: "|".join(sorted(k.split("|")))),
            cgate, rng(arm, "human"), n_boot)
        csv_h = {(r["profile_key"], r["item"]): float(r["human_budget"])
                 for r in csv.DictReader(open(cells_csv))}
        rec["survey"] = human
        rec["survey_reproduces_csv_max_abs"] = float(max(
            abs(b - csv_h[k]) for k, b in zip(human["_per_cell"]["keys"],
                                             human["_per_cell"]["prob"])))

        lines = {}
        blend = json.loads(blend_path(arm).read_text())["calibration"]
        for v in ("exact", "shared"):
            lines[f"{v}/human_independent"] = {"model": blend[v]["model"],
                                               "human": blend[v]["human"]}
        if blend_path(arm, nested=True).exists():
            nested = json.loads(blend_path(arm, nested=True).read_text())
            for v in ("exact", "shared"):
                lines[f"{v}/human_nested"] = {
                    "model": blend[v]["model"],
                    "human": nested["calibration"]["nested"][v]["human"]}

        if arm in RERUN:
            rep = ArmReplay(arm, cfg, want_human=True)
            model = instrument_block(
                cell_vectors(cells, rep.pop0, rep.d1, rep.d2, lambda k: k),
                cgate, rng(arm, "model"), n_boot)
            csv_m = {(c[0], c[1]): c[4] + c[5] for c in cells}
            rec["model"] = model
            rec["model_reproduces_csv_max_abs"] = float(max(
                abs(b - csv_m[k]) for k, b in zip(model["_per_cell"]["keys"],
                                                 model["_per_cell"]["prob"])))
            rec["gap"] = paired_gap(model["_per_cell"], human["_per_cell"],
                                    rng(arm, "gap"), n_boot)

            measured = blend["exact"]["human"]["measured"]
            legs = human_legs(rep, args.reps, n_boot, seed, arm, measured)
            rec["human_nested_replayed"] = {
                v: {p: {"budget": legs["nested"][v][p]["point"],
                        "ci": legs["nested"][v][p]["ci"],
                        "clip_rate": legs["nested"][v][p]["clip_rate"]}
                    for p in ("collapse", "additive")}
                for v in ("exact", "shared")}
            for v in ("exact", "shared"):
                lines[f"{v}/human_nested"] = {"model": blend[v]["model"],
                                              "human": legs["nested"][v]["human"]}

            gender = [c for c in cells
                      if "|".join(sorted(p.split("=")[0] for p in c[0].split("|")))
                      in GENDER_PAIRINGS]
            rep.cells = gender
            g = {"n_cells": len(gender),
                 "pairings_present": sorted({"|".join(sorted(
                     p.split("=")[0] for p in c[0].split("|"))) for c in gender}),
                 "construction": "shared"}
            r = rng(arm, "gender_planted")
            for side in ("model", "human"):
                for plant, (a_t, b_t) in (("one_feature", (1.0, 0.0)),
                                          ("two_features", (1.0, 1.0))):
                    st, al, be, clip = rep.fits(side, a_t, b_t, "shared",
                                                args.reps, r)
                    g.setdefault(side, {})[plant] = {
                        **boot(st, np.add(al, be), r, n_boot), "clip_rate": clip}
            rec["gender_subset_planted"] = g
        else:
            m = sat["arms"].get(arm)
            snr = json.loads((PILOT / f"{SNR[arm]}.json").read_text())
            rec["model_committed"] = {
                "source": [str(SATURATION), str(PILOT / f"{SNR[arm]}.json")],
                "off_simplex": m and m["off_simplex"],
                "single_norms_l2_unique_matched": m and {
                    s: m["single_norms"]["matched"][s]["l2"] for s in ("model", "human")},
                "norm_ratio_model_over_human_matched": m and m["norm_ratios"]["matched"],
                "budget_on_inside_simplex": m and m["budget_on_inside_simplex"],
                "rms_corrected_norm_all_cells": {
                    "single": snr["tracer_snr"]["unbiased_signal_l2"],
                    "pair": snr["pair_snr_now"]["unbiased_signal_l2"]},
                "not_computable": ("per-cell IQR, ||s_AB|| per cell, the log-ratio "
                                   "budget and gender-subset planted readings need "
                                   "the generations, which are lost"),
            }

        rec["deattenuated_gap"] = {
            name: deattenuated_gap(cells_csv, ln, rng(arm, "deatt", name), n_boot)
            for name, ln in lines.items()}
        result["arms"][arm] = strip(rec)

    out_path.write_text(json.dumps(result, indent=1, default=float) + "\n")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
