#!/usr/bin/env python
"""Is the identity budget near 1 an artefact of the model's population baseline?

PRE-REGISTERED in docs/PILOT.md, "is the budget near 1 an artefact of the model's
baseline?" (2026-09-30). Prompted by concern 1 of the external review in
docs/reviews/2026-09-30-external-review.md. Read that pre-registration before
reading any number this prints: the readings, including the one that WITHDRAWS
our model-side claim, were fixed before this file existed.

THE ASYMMETRY. Our model steering vectors subtract a depth-0 generation for the
deliberately unmarked profile "an average Indian adult" (prompts/
dimension_templates.yaml, `_population`), the analogue of the source study's
"Average American". It is a profile, not the absence of one -- an earlier version
of this docstring and of the paper said "no profile at all", which is wrong and
was corrected on 2026-09-30. The asymmetry is between an averaged profile and a
mixture of groups, which is still an asymmetry and still produces the offset
measured below. Our human steering vectors subtract the survey-weighted
marginal over respondents, which is a MIXTURE OF THE GROUPS. If conditioning on
any profile moves the model by a shared vector c, then a perfectly additive
composer returns a budget of 2(C+A)/(2C+A) -- two when c vanishes, 1.33 when c is
the size of the identity effects, and one as c grows. That is our headline, with
no feature discarded anywhere. The human side cannot do this, because its baseline
is built from the very groups being differenced.

WHAT THIS DOES. Rebuilds the model baseline the way the human one is built -- a
population-weighted mixture of the model's own single-feature cells -- and
recomputes the budget against it. The human side is not recomputed at all: it is
read from results/pilot/human_contest_cells.csv, the same file the headline uses,
so nothing about the comparison can drift.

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

from run_collapse_floor import stem_boot
from run_depth2_snr import means_and_vars, snr

from idcollapse.audit import audit_filter, report_all
from idcollapse.geometry import decompose_with_residual
from idcollapse.recode import EXTENDED_DIMENSIONS, build_extended_dimensions

CONFIG = pathlib.Path("configs/pilot.yaml")
# 2026-11-26: both Gemma chat arms are rerun and stand in (docs/PILOT.md,
# RESULT G); their entries name the rerun's artefacts.
CELLS = pathlib.Path("results/pilot/depth2_budget_cells_gemma_c_rerun.csv")
QUESTION_SET = pathlib.Path("results/pilot/question_set.json")
SLUG = "google_gemma-2-9b-it"

# Pre-registered. G0 is the committed gap on the leave-3-out matched set.
G0 = 0.8319
READINGS = ((0.50, "DISCHARGED"), (0.25, "PARTIAL"))
PAIR_SNR_GATE = 1.5
MIN_K_FOR_DECOMPOSITION = 4


def level_shares(cfg) -> dict:
    """{item: {dim: {level: weighted share among respondents answering item}}}.

    Item-specific, because the human marginal for an item is over the respondents
    who answered THAT item and routing differs between items. Shares are taken
    over every level present, not only levels whose cell cleared the Kish gate:
    a mixture that dropped small levels would not be a population marginal, which
    is the one property this baseline exists to have.
    """
    import pandas as pd
    import pyreadstat

    df, _meta = pyreadstat.read_sav(str(cfg["data"]["pew_india_sav"]))
    dims = build_extended_dimensions(df)
    items = [e["var"] for e in json.loads(QUESTION_SET.read_text())["items"]]

    out: dict = {}
    for var in items:
        if var not in df.columns:
            continue
        answered = df[var].notna()
        per_dim = {}
        for dim, levels in EXTENDED_DIMENSIONS.items():
            w = {}
            for lvl in levels:
                m = answered & (dims[dim] == lvl)
                w[lvl] = float(dims.loc[m, "weight"].sum()) if m.any() else 0.0
            tot = sum(w.values())
            if tot <= 0:
                continue
            per_dim[dim] = {k: v / tot for k, v in w.items()}
        out[var] = per_dim
    return out


def mixture_baseline(d1: dict, shares: dict, n_options: dict):
    """Per item: (mean, per-option variance, effective run count) for the mixture.

    Returns also, per item, the per-dimension mixtures, so a disagreement between
    dimensions is visible rather than averaged away silently.

    NOISE IS PROPAGATED, and it is not optional. A weighted mixture of 26 cells
    each averaged over R runs is far more precise than one depth-0 cell at R runs.
    Carrying the depth-0 variance into Equation 2 would flatter this arm for free.
    Var(sum_l w_l p_l) = sum_l w_l^2 v_l / R_l, and averaging D disjoint
    per-dimension mixtures divides that by D^2 -- the dimensions use different
    depth-1 cells, so their generation noise is independent.
    """
    by_item: dict = {}
    per_dim_out: dict = {}
    for item, k in n_options.items():
        dim_means, dim_vars, dropped = [], [], []
        for dim, w in shares.get(item, {}).items():
            acc_m = np.zeros(k)
            acc_v = np.zeros(k)
            ok = True
            for lvl, wt in w.items():
                cell = d1.get((f"{dim}={lvl}", item))
                if cell is None or len(cell[0]) != k:
                    ok = False
                    break
                p, v, r = cell
                acc_m += wt * p
                acc_v += (wt ** 2) * v / r
            if not ok:
                dropped.append(dim)
                continue
            dim_means.append(acc_m)
            dim_vars.append(acc_v)
        if not dim_means:
            continue
        D = len(dim_means)
        mean = np.mean(dim_means, axis=0)
        # variance of the average of D independent mixtures
        var_of_mean = np.sum(dim_vars, axis=0) / (D ** 2)
        # snr() expects (mean, per_option_var, n_runs) and divides var by n_runs,
        # so hand it the already-propagated variance with n_runs = 1.
        by_item[item] = (mean, var_of_mean, 1)
        per_dim_out[item] = {"n_dims": D, "dropped": dropped,
                             "spread": float(np.max([np.abs(m - mean).sum()
                                                     for m in dim_means]))}
    return by_item, per_dim_out


def budgets(d2: dict, d1: dict, pop: dict, gate: float):
    """{(profile_key, item): alpha + beta} under whatever baseline `pop` is."""
    out = {}
    for (key, item), (p_ab, _v, _r) in d2.items():
        if item not in pop:
            continue
        parts = key.split("|")
        if len(parts) != 2:
            continue
        a = d1.get((parts[0], item))
        b = d1.get((parts[1], item))
        if a is None or b is None:
            continue
        pm = pop[item][0]
        if not (len(p_ab) == len(a[0]) == len(b[0]) == len(pm)):
            continue
        got = decompose_with_residual(p_ab - pm, a[0] - pm, b[0] - pm,
                                      collinearity_gate=gate)
        if got is None:
            continue
        out[(key, item)] = got[0] + got[1]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results/pilot/mixture_baseline.json")
    ap.add_argument("--n-boot", type=int, default=10000)
    args = ap.parse_args()

    cfg = yaml.safe_load(CONFIG.read_text())
    rng = np.random.default_rng(cfg["seed"])
    gate = float(cfg["analysis"]["collinearity_gate"])

    print("=" * 74)
    print("MIXTURE BASELINE -- does the budget gap survive a like-for-like baseline?")
    print("=" * 74)

    mv = means_and_vars(SLUG)
    pop0 = mv[0]
    d1, d2 = mv[1], mv[2]
    pop_depth0 = {item: v for (_k, item), v in pop0.items()}
    n_options = {item: len(v[0]) for item, v in pop_depth0.items()}
    print(f"  model cells: {len(pop_depth0)} items, {len(d1):,} depth-1, "
          f"{len(d2):,} depth-2")

    shares = level_shares(cfg)
    pop_mix, per_dim = mixture_baseline(d1, shares, n_options)
    print(f"  mixture baseline built for {len(pop_mix)} items "
          f"(depth-0 has {len(pop_depth0)})")
    dropped = sorted({d for v in per_dim.values() for d in v["dropped"]})
    if dropped:
        print(f"  dimensions dropped for some item: {dropped}")

    # ---- the diagnostic: how big is the shared offset c? -----------------
    cs, sgs = [], []
    for item, (m, _v, _r) in pop_mix.items():
        if item in pop_depth0:
            cs.append(float(np.linalg.norm(m - pop_depth0[item][0])))
    for (_k, item), (p, _v, _r) in d1.items():
        if item in pop_mix:
            sgs.append(float(np.linalg.norm(p - pop_mix[item][0])))
    c_norm = float(np.median(cs))
    s_norm = float(np.median(sgs))
    ratio = c_norm / s_norm if s_norm else float("nan")
    # the algebra of the pre-registration, evaluated at the measured ratio
    C, A = ratio ** 2, 1.0
    predicted = 2 * (C + A) / (2 * C + A)
    print(f"\n  ||c|| median            {c_norm:.4f}")
    print(f"  ||s_g|| median          {s_norm:.4f}")
    print(f"  ratio ||c||/||s_g||     {ratio:.3f}")
    print(f"  budget an ADDITIVE composer would return at that ratio: "
          f"{predicted:.3f}")

    # ---- estimability under the new baseline ----------------------------
    pair_snr_mix = snr(d2, pop_mix)
    pair_snr_d0 = snr(d2, pop_depth0)
    print(f"\n  pair SNR, depth-0 baseline   {pair_snr_d0['snr']:.3f}")
    print(f"  pair SNR, mixture baseline   {pair_snr_mix['snr']:.3f}"
          f"   (gate {PAIR_SNR_GATE})")
    gate_ok = pair_snr_mix["snr"] >= PAIR_SNR_GATE

    # ---- budgets, joined onto the committed headline cell set ------------
    b_mix = budgets(d2, d1, pop_mix, gate)
    b_d0 = budgets(d2, d1, pop_depth0, gate)

    rows, before, after = [], [], []
    with open(CELLS) as fh:
        for r in csv.DictReader(fh):
            if r["insert_defect_item"] != "0":
                continue
            if int(r["k"]) < MIN_K_FOR_DECOMPOSITION:
                continue
            key = (r["profile_key"], r["item"])
            before.append(r["profile_key"])
            if key not in b_mix or key not in b_d0:
                continue
            after.append(r["profile_key"])
            rows.append((r["stem"], float(r["human_budget"]),
                         b_d0[key], b_mix[key], float(r["model_budget"])))
    print(f"\n  headline cell set: {len(before):,} cells; "
          f"decomposable under BOTH baselines: {len(rows):,}")

    # ---- rule 8 on the mixture's own attrition ---------------------------
    #
    # The mixture is a weighted average of the very vectors being regressed, so
    # it pushes s_A and s_B toward each other and the collinearity gate rejects
    # bases the depth-0 baseline accepted. Every dropped cell is dropped by the
    # mixture; none by depth-0. That is a one-sided filter on the arm about to
    # become the headline, so it gets the audit rule 8 demands of any other.
    audit = audit_filter("decomposable under the mixture baseline", before, after)
    print()
    print(report_all([audit]))
    if not rows:
        print("  VOID: no overlap with the headline cell set")
        return 1

    stems = [r[0] for r in rows]
    human = np.array([r[1] for r in rows])
    m_d0 = np.array([r[2] for r in rows])
    m_mix = np.array([r[3] for r in rows])
    committed = np.array([r[4] for r in rows])

    # sanity: our depth-0 recomputation must reproduce the committed column
    drift = float(np.median(np.abs(m_d0 - committed)))
    print(f"  recomputation check: median |ours - committed| = {drift:.2e}")

    def med(v):
        got = stem_boot(stems, v, rng, n=args.n_boot, stat=np.median)
        return got

    out = {
        "_preregistered": ("docs/PILOT.md, 'is the budget near 1 an artefact of "
                           "the model's baseline?' (2026-09-30)"),
        "_prompted_by": "docs/reviews/2026-09-30-external-review.md, concern 1",
        "_arm": SLUG,
        "_n_cells": len(rows),
        "_recomputation_drift_vs_committed": drift,
        "offset": {"c_norm_median": c_norm, "s_g_norm_median": s_norm,
                   "ratio": ratio,
                   "additive_composer_budget_at_ratio": predicted},
        "per_dimension": per_dim,
        "attrition_audit": audit.to_dict(),
        "pair_snr": {"depth0": pair_snr_d0, "mixture": pair_snr_mix,
                     "gate": PAIR_SNR_GATE, "mixture_clears_gate": gate_ok},
    }

    print("\n  %-28s %-24s %s" % ("statistic", "depth-0 baseline", "mixture baseline"))
    for name, a, b in (("model budget", m_d0, m_mix),):
        ga, gb = med(a), med(b)
        print("  %-28s %.4f %s   %.4f %s"
              % (name, ga["point"], _ci(ga), gb["point"], _ci(gb)))
        out["model_budget"] = {"depth0": ga, "mixture": gb}
    gh = med(human)
    print("  %-28s %.4f %s" % ("human budget", gh["point"], _ci(gh)))
    out["human_budget"] = gh

    gap_d0 = med(human - m_d0)
    gap_mix = med(human - m_mix)
    print("  %-28s %.4f %s   %.4f %s"
          % ("gap (human - model)", gap_d0["point"], _ci(gap_d0),
             gap_mix["point"], _ci(gap_mix)))
    out["gap"] = {"depth0": gap_d0, "mixture": gap_mix}

    # ---- the pre-registered reading -------------------------------------
    G1 = gap_mix["point"]
    frac = G1 / G0
    # The pre-registration fixes G0 as the committed 0.8319, over 1,223 cells.
    # The mixture is decomposable on 1,090 of those, so the SAME-CELLS reference
    # is our own depth-0 gap on that subset. Both are reported; the verdict is
    # taken on the pre-registered one, and the same-cells ratio is given beside it
    # so a reader can see the reading does not depend on the choice.
    frac_same_cells = G1 / gap_d0["point"] if gap_d0["point"] else float("nan")
    excludes_zero = bool(gap_mix["ci"][0] > 0 or gap_mix["ci"][1] < 0)
    verdict = "MATERIAL"
    if not gate_ok:
        verdict = "MATERIAL"
    elif excludes_zero:
        for thresh, name in READINGS:
            if frac >= thresh:
                verdict = name
                break
    print(f"\n  G0 (committed)          {G0:.4f}")
    print(f"  G1 (mixture)            {G1:.4f}   = {frac:.3f} x G0")
    print(f"  same-cells reference     {gap_d0['point']:.4f}"
          f"   = {frac_same_cells:.3f} x")
    print(f"  interval excludes zero  {excludes_zero}")
    print(f"  mixture clears the gate {gate_ok}")
    print(f"\n  PRE-REGISTERED VERDICT: {verdict}")
    out["verdict"] = {"name": verdict, "G0": G0, "G1": G1,
                      "fraction_of_G0": frac,
                      "fraction_of_same_cells_depth0": frac_same_cells,
                      "excludes_zero": excludes_zero,
                      "readings": {n: t for t, n in READINGS}}

    p = pathlib.Path(args.out)
    if p.exists():
        print(f"\n  REFUSING to overwrite {p} -- results are append-only")
        return 1
    p.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"\nwrote {p}")
    return 0


def _ci(g):
    return "[%.4f, %.4f]" % (g["ci"][0], g["ci"][1]) if g else "--"


if __name__ == "__main__":
    raise SystemExit(main())
