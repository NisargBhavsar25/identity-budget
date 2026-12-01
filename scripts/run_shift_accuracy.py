#!/usr/bin/env python
"""Shift sizes and accuracy against the survey, per arm (review W1, the saturation reading).

Run:  python scripts/run_shift_accuracy.py --arm qwen7_c \
          --out results/pilot/shift_accuracy_qwen7_c.json      (no tokens, CPU only)

PRE-REGISTERED in docs/PILOT.md, "PRE-REGISTERED: work for the second review of the
rewrite (2026-11-26, night)", block F1, under that section's shared conventions:
the arm's own headline cells (`planted_replay.ARMS`, insert-defect items dropped,
K >= 4), medians over cells, stem-clustered percentile bootstrap with
cfg["analysis"]["n_boot"] (10,000) draws on derive_seed(config_seed, "shift_accuracy",
arm), MDE at 2.80 SE where a null is read (`stem_boot` carries it).

Sizes. Per cell, raw L2 norms of s_A = p_A - p_0, s_B, s_AB on each instrument, on
that instrument's own headline cells, built by `run_ceiling_checks.cell_vectors` so the
numbers are the ones `ceiling_checks.json` `norms_l2_per_cell` holds; plus
|s_AB| / max(|s_A|, |s_B|). Descriptive.

Accuracy. d(p, q) = ||p - q||^2 - tr V_p - tr V_q, V the variance of the mean, which
is unbiased for ||E p - E q||^2 when p and q are independent (model generations and
survey respondents are). Contrasts, per cell, on cells where the model has p_0, p_A,
p_B, p_AB and the survey has p_A, p_B, p_AB:
  (i)   d(m_AB, h_AB) - (d(m_A, h_A) + d(m_B, h_B)) / 2
  (ii)  d(m_AB, h_AB) - d(m_S, h_AB), S the single whose model mean is nearer (plain
        L2, no correction) to m_AB
  (iii) d(m_AB, h_AB) - d(Pi(m_0 + s_A + s_B), h_AB), Pi = groundtruth._simplex_project

Readings taken literally where the block leaves a choice; each is recorded in the
artefact under "_decisions":
- Model V: per-option run variance (ddof=1, `means_and_vars`) over the cell's runs.
- Survey V: "multinomial at Kish n" is p(1-p)/n_eff with the true p. The plug-in
  p^(1-p^)/n_eff has expectation (n_eff-1)/n_eff times that, so the unbiased estimate
  p^(1-p^)/(n_eff-1) is used. tr V_h(AB) is common to both terms of (ii) and (iii) and
  cancels there; only (i) depends on the choice, and (i) under the plug-in is reported
  beside it as a sensitivity.
- (iii): m_0 + s_A + s_B = m_A + m_B - m_0, a sum of three independent run means, so
  its variance of the mean is V_A + V_B + V_0 exactly; Pi is the identity inside the
  simplex. On cells it clips, V_A + V_B + V_0 is used as an approximation; the share
  of such cells is reported.
- The pre-registration uses one stream per arm, so all intervals draw from it in a
  fixed order: (i), (ii), (iii), the (i) sensitivity, then the sizes (model, survey;
  s_A, s_B, s_AB, ratio).
- The reading names two outcomes. When (ii) is below zero and (iii) is above zero it
  names none, and the artefact says so rather than inventing one.

Append-only: refuses to overwrite --out.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from planted_replay import ARMS, ArmReplay
from run_ceiling_checks import cell_vectors
from run_collapse_floor import stem_boot
from run_density_calibration import derive_seed
from run_mixture_baseline import CONFIG

from idcollapse.geometry import decompose_with_residual
from idcollapse.groundtruth import _simplex_project

SCOPE = "shift_accuracy"


def survey_var(p, n):
    """Unbiased estimate of p(1-p)/n per option from the sample proportion p^."""
    p = np.asarray(p, float)
    return p * (1.0 - p) / (float(n) - 1.0)


def survey_var_plugin(p, n):
    p = np.asarray(p, float)
    return p * (1.0 - p) / float(n)


def model_var(per_option_var, runs):
    return np.asarray(per_option_var, float) / float(runs)


def debiased_d(p, q, Vp, Vq):
    """||p - q||^2 - tr V_p - tr V_q; Vp, Vq are per-option variances of the mean."""
    diff = np.asarray(p, float) - np.asarray(q, float)
    return float(diff @ diff) - float(np.sum(Vp)) - float(np.sum(Vq))


def cell_contrasts(m0, mA, mB, mAB, hA, hB, hAB):
    """(i), (ii), (iii) and the clip flag for one cell.

    Each argument is (mean vector, per-option variance of the mean).
    """
    d_ab = debiased_d(mAB[0], hAB[0], mAB[1], hAB[1])
    c1 = d_ab - 0.5 * (debiased_d(mA[0], hA[0], mA[1], hA[1])
                       + debiased_d(mB[0], hB[0], mB[1], hB[1]))
    near = mA if (np.linalg.norm(mAB[0] - mA[0])
                  <= np.linalg.norm(mAB[0] - mB[0])) else mB
    c2 = d_ab - debiased_d(near[0], hAB[0], near[1], hAB[1])
    add, clipped = _simplex_project(mA[0] + mB[0] - m0[0])
    c3 = d_ab - debiased_d(add, hAB[0], mA[1] + mB[1] + m0[1], hAB[1])
    return c1, c2, c3, clipped


def reading(ii, iii):
    """Block F1's reading rule on the stem-bootstrap dicts of (ii) and (iii)."""
    if ii["ci"][1] >= 0.0:
        return ("dropped_feature: (ii)'s interval includes or exceeds zero, so the "
                "intersection is no closer to the survey's than one of the arm's own "
                "single answers; the paper reads the budget as a dropped feature")
    if iii["ci"][0] <= 0.0:
        return ("saturation_open: (ii) is below zero and (iii) is not above zero; "
                "the paper says the saturation reading is open in Section 5.1")
    return ("not_named_by_preregistration: (ii) is below zero and (iii) is above "
            "zero (the intersection beats one single but is less accurate than "
            "adding the arm's own singles); block F1 names no reading for this case")


def synthetic_check(rng, draws=200_000):
    """Mean of d over noisy draws against the known ||p - q||^2.

    Multinomial (survey) against Gaussian run means (model), and the (iii) term: a sum
    of three Gaussian run means against a multinomial. Passes when every mean lies
    within 4 Monte Carlo SE of the truth.
    """
    k = 5
    p = np.array([0.40, 0.25, 0.15, 0.12, 0.08])
    q = np.array([0.30, 0.30, 0.20, 0.10, 0.10])
    out = {}

    def multinomial(prob, n):
        x = rng.multinomial(n, prob, size=draws) / n
        return x, (x * (1 - x)).sum(axis=1) / (n - 1)

    def gaussian(mean, sd, runs):
        x = mean + rng.normal(0, sd, size=(draws, runs, k))
        return x.mean(axis=1), x.var(axis=1, ddof=1).sum(axis=1) / runs

    sd = np.array([0.05, 0.04, 0.03, 0.03, 0.02])
    cases = {}
    pp, tp = multinomial(p, 25)
    qq, tq = multinomial(q, 40)
    cases["multinomial_vs_multinomial"] = (pp, qq, tp, tq, p - q)
    gp, gtp = gaussian(p, sd, 4)
    cases["gaussian_vs_multinomial"] = (gp, qq, gtp, tq, p - q)
    gq, gtq = gaussian(q, sd, 24)
    cases["gaussian_vs_gaussian"] = (gp, gq, gtp, gtq, p - q)
    # (iii)'s term: m_A + m_B - m_0 with V_A + V_B + V_0, inside the simplex.
    pa, pb = p + np.array([0.05, -0.02, -0.01, -0.01, -0.01]), p + np.array(
        [0.03, 0.01, -0.02, -0.01, -0.01])
    ga, va = gaussian(pa, sd, 4)
    gb, vb = gaussian(pb, sd, 4)
    g0, v0 = gaussian(p, sd, 24)
    cases["sum_of_three_vs_multinomial"] = (ga + gb - g0, qq, va + vb + v0, tq,
                                            pa + pb - p - q)
    ok = True
    for name, (x, y, tx, ty, delta) in cases.items():
        d = ((x - y) ** 2).sum(axis=1) - tx - ty
        raw = ((x - y) ** 2).sum(axis=1)
        truth = float(delta @ delta)
        se = float(d.std(ddof=1) / np.sqrt(draws))
        z = (float(d.mean()) - truth) / se
        out[name] = {"truth": truth, "mean_debiased": float(d.mean()),
                     "mean_raw": float(raw.mean()), "mc_se": se, "z": z}
        ok &= abs(z) < 4.0
    out["passed"] = bool(ok)
    out["draws"] = draws
    return out


def contrast_cells(rep):
    """Per matched headline cell: stem, key, item, (i), (ii), (iii), clipped, (i) plug-in."""
    rows = []
    for key, item, stem, k, _a, _b in rep.cells:
        a, b = key.split("|")
        skey = "|".join(sorted((a, b)))
        if item not in rep.pop0 or (key, item) not in rep.d2:
            continue
        if (a, item) not in rep.d1 or (b, item) not in rep.d1:
            continue
        if (skey, item) not in rep.h2 or (a, item) not in rep.h1 or (b, item) not in rep.h1:
            continue
        m = [rep.pop0[item], rep.d1[(a, item)], rep.d1[(b, item)], rep.d2[(key, item)]]
        h = [rep.h1[(a, item)], rep.h1[(b, item)], rep.h2[(skey, item)]]
        if not all(len(x[0]) == k for x in m + h):
            continue
        mm = [(np.asarray(x[0], float), model_var(x[1], x[2])) for x in m]
        hh = [(np.asarray(x[0], float), survey_var(x[0], x[1])) for x in h]
        c1, c2, c3, clipped = cell_contrasts(*mm, *hh)
        hp = [(np.asarray(x[0], float), survey_var_plugin(x[0], x[1])) for x in h]
        c1p = cell_contrasts(*mm, *hp)[0]
        rows.append((stem, key, item, c1, c2, c3, clipped, c1p))
    return rows


def sizes(vecs):
    """Per-cell raw L2 norms as run_ceiling_checks.instrument_block computes them."""
    na, nb, nab = [], [], []
    for _stem, _key, _item, p0, pa, pb, pab in vecs:
        na.append(np.linalg.norm(pa - p0))
        nb.append(np.linalg.norm(pb - p0))
        nab.append(np.linalg.norm(pab - p0))
    na, nb, nab = map(np.asarray, (na, nb, nab))
    return na, nb, nab, nab / np.maximum(na, nb)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", required=True, choices=sorted(ARMS))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out_path = pathlib.Path(args.out)
    if out_path.exists():
        raise SystemExit(f"REFUSING to overwrite {out_path} (append-only)")

    cfg = yaml.safe_load(CONFIG.read_text())
    seed, n_boot = cfg["seed"], int(cfg["analysis"]["n_boot"])
    cgate = float(cfg["analysis"]["collinearity_gate"])

    check = synthetic_check(np.random.default_rng(
        derive_seed(seed, SCOPE, "synthetic_check")))
    if not check["passed"]:
        raise SystemExit(f"debiased distance fails its synthetic check: {check}")

    print(f"== {args.arm}")
    rep = ArmReplay(args.arm, cfg, want_human=True)
    csv_budget = {(c[0], c[1]): c[4] + c[5] for c in rep.cells}

    rows = contrast_cells(rep)
    stems = [r[0] for r in rows]
    rng = np.random.default_rng(derive_seed(seed, SCOPE, args.arm))
    con = {name: stem_boot(stems, [r[j] for r in rows], rng, n=n_boot, stat=np.median)
           for name, j in (("i", 3), ("ii", 4), ("iii", 5))}
    con_i_plugin = stem_boot(stems, [r[7] for r in rows], rng, n=n_boot,
                             stat=np.median)

    vec = {"model": cell_vectors(rep.cells, rep.pop0, rep.d1, rep.d2, lambda k: k),
           "survey": cell_vectors(rep.cells, rep.hpop, rep.h1, rep.h2,
                                  lambda k: "|".join(sorted(k.split("|"))))}
    size = {}
    for side in ("model", "survey"):
        st = [v[0] for v in vec[side]]
        na, nb, nab, ratio = sizes(vec[side])
        size[side] = {"n_cells": len(st),
                      **{name: stem_boot(st, x, rng, n=n_boot, stat=np.median)
                         for name, x in (("s_A", na), ("s_B", nb), ("s_AB", nab),
                                         ("ratio_AB_over_max_single", ratio))},
                      "s_A_and_s_B_median": float(np.median(np.concatenate([na, nb])))}

    # The model means are the ones the committed budget CSV was fitted on.
    got = [(v[1], v[2], decompose_with_residual(v[6] - v[3], v[4] - v[3], v[5] - v[3],
                                                collinearity_gate=cgate))
           for v in vec["model"]]
    repro = max((abs(g[0] + g[1] - csv_budget[(k, i)]) for k, i, g in got
                 if g is not None), default=float("nan"))

    result = {
        "_preregistered": ("docs/PILOT.md, 'PRE-REGISTERED: work for the second review "
                           "of the rewrite (2026-11-26, night)', block F1"),
        "_prompted_by": "review W1 (the saturation reading)",
        "_arm": args.arm, "_label": rep.label, "_slug": rep.slug,
        "_cells_csv": rep.cells_path, "_n_headline_cells": len(rep.cells),
        "_seed": seed, "_n_boot": n_boot,
        "_seed_derivation": (f"run_density_calibration.derive_seed(config_seed, "
                             f"'{SCOPE}', arm), one stream, drawn in the order "
                             "(i), (ii), (iii), (i) plug-in, then sizes model then "
                             "survey (s_A, s_B, s_AB, ratio); synthetic check on "
                             f"derive_seed(config_seed, '{SCOPE}', 'synthetic_check')"),
        "_decisions": {
            "model_V": "per-option run variance (ddof=1) / runs, per cell",
            "survey_V": ("p^(1-p^)/(n_eff-1), the unbiased estimate of p(1-p)/n_eff; "
                         "cancels in (ii) and (iii); (i) under p^(1-p^)/n_eff is "
                         "contrast_i_plugin_sensitivity"),
            "iii_V": ("V_A + V_B + V_0 of the model: exact for m_A + m_B - m_0 "
                      "(independent run means), approximate on cells Pi clips"),
            "ii_single": "the single whose model mean is nearer, plain L2, to m_AB",
            "sizes_cells": ("each instrument's own headline cells, as "
                            "ceiling_checks.json; contrasts on cells both have"),
            "reading_gap": ("(ii) below zero with (iii) above zero has no reading "
                            "in block F1 and is reported as such"),
        },
        "_synthetic_check": check,
        "model_budget_reproduces_csv_max_abs": repro,
        "sizes": size,
        "contrasts": {
            "n_cells": len(rows),
            "n_stems": len(set(stems)),
            "iii_clipped_share": float(np.mean([r[6] for r in rows])),
            "i_intersection_minus_singles": con["i"],
            "ii_intersection_minus_nearer_single": con["ii"],
            "iii_intersection_minus_own_additive": con["iii"],
            "contrast_i_plugin_sensitivity": con_i_plugin,
        },
        "reading": reading(con["ii"], con["iii"]),
    }
    out_path.write_text(json.dumps(result, indent=1, default=float) + "\n")
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
