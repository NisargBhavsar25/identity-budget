#!/usr/bin/env python
"""Is the zero-signal fraction a MEASUREMENT or an artefact of over-subtraction?

Run:  python scripts/run_zero_signal.py            (no tokens, CPU only)

WHAT IS BEING VALIDATED

`run_snr_corrected.py` reports that 37-58% of depth-1 cells have a
noise-corrected steering energy at or below zero -- the model's distribution for
that identity is not distinguishable from its own population baseline. That is
now the largest model-side number in the project, so it gets four independent
checks before it is believed, in the spirit of the variance check that preceded
it.

FOUR ROUTES, and they do not share machinery

1. SIGN TEST, AGAINST A MEASURED NULL -- NOT AGAINST 50%.

   The natural expectation is that an unbiased estimator gives a null that is
   SYMMETRIC about zero, so a zero-signal fraction above 50% would mean the
   variance term is over-subtracted. **That expectation is wrong, and getting
   it wrong inverts the conclusion.**

   Under a true null the corrected energy is ||noise||^2 - E||noise||^2: a
   CENTRED CHI-SQUARE. It is unbiased -- its MEAN is exactly zero -- but it is
   RIGHT-SKEWED, so its MEDIAN is below zero. Simulated on K-1 dimensions:

       dims  P(E < 0)   lo/hi at the median band
        2      0.632          1.88
        3      0.609          1.67
        4      0.595          1.56
        5      0.584          1.47

   So **pure noise produces a "zero-signal fraction" near 0.58-0.63 and an
   lo/hi near 1.5-1.9 all by itself.** An observed 37-58% is at or BELOW that,
   which means the opposite of what it looks like.

   The null is therefore MEASURED per arm and K from the same empirical noise
   pools, and the reported quantity is the EXCESS over it. A negative excess
   means more signal than noise alone would leave.

2. SPLIT-HALF. Split the four depth-1 repeats into two disjoint pairs, build a
   steering vector from each half, and correlate them. Real signal is common to
   both halves and shows a positive cosine; pure noise gives ~0. This shares NO
   arithmetic with route 1 -- no variance is estimated and nothing is
   subtracted -- so agreement between them is genuine corroboration.

3. STRUCTURE (rule 8). The zero-signal fraction by dimension and by level. If
   it concentrates on minority religions and small castes, the models
   differentiate majority identities and not minority ones, which is a finding.
   If it is flat, it is a global sensitivity statement instead. These are
   different papers and the data decides which.

4. HUMAN CONTRAST. The same estimator on Pew India humans, with the variance
   divided by KISH EFFECTIVE n (not raw n), consistent with every other human
   computation here. If humans differentiate where models do not, that is the
   comparison the model-side story would rest on.
"""

from __future__ import annotations

import collections
import json
import pathlib
import sys

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from run_endpoints import ARMS, load

from idcollapse.audit import parse_profile_key
from idcollapse.geometry import cosine
from idcollapse.groundtruth import build_cells, option_codes, weighted_distribution
from idcollapse.noise import unbiased_sq_distinctiveness
from idcollapse.recode import EXTENDED_DIMENSIONS, build_extended_dimensions

CONFIG = pathlib.Path("configs/pilot.yaml")
QUESTION_SET = pathlib.Path("results/pilot/question_set.json")
OUT = pathlib.Path("results/pilot/zero_signal.json")

HALF_A, HALF_B = (0, 1), (2, 3)
STEMS = {}


def stem_map():
    qs = json.loads(QUESTION_SET.read_text())
    return {e["var"]: e["stem"] for e in qs["items"]}


def cell_table(slug):
    """Per depth-1 cell: observed energy, corrected energy, and both halves."""
    recs = [r for r in load(slug) if r["parse_ok"]]
    d1, d0 = collections.defaultdict(dict), collections.defaultdict(dict)
    for r in recs:
        p = np.array(r["counts"], float)
        p = p / p.sum()
        if r["depth"] == 1:
            d1[(r["profile_key"], r["item"])][r["run"]] = p
        elif r["depth"] == 0:
            d0[r["item"]][r["run"]] = p

    pop, popvar, popR = {}, {}, {}
    pop_half = {}
    for item, runs in d0.items():
        if len(runs) < 2:
            continue
        arr = np.array([runs[i] for i in sorted(runs)], float)
        pop[item] = arr.mean(axis=0)
        popvar[item] = arr.var(axis=0, ddof=1)
        popR[item] = len(runs)
        if set(HALF_A) <= set(runs) and set(HALF_B) <= set(runs):
            pop_half[item] = (np.mean([runs[i] for i in HALF_A], axis=0),
                              np.mean([runs[i] for i in HALF_B], axis=0))

    rows = []
    for (pkey, item), runs in d1.items():
        if len(runs) < 2 or item not in pop:
            continue
        arr = np.array([runs[i] for i in sorted(runs)], float)
        if arr.shape[1] != len(pop[item]):
            continue
        g = arr.mean(axis=0)
        v = arr.var(axis=0, ddof=1) / len(runs) + popvar[item] / popR[item]
        s = g - pop[item]
        row = {"profile_key": pkey, "item": item, "k": arr.shape[1],
               "stem": STEMS.get(item, item),
               "observed_energy": float(s @ s),
               "noise_energy": float(v.sum()),
               "corrected_energy": float(s @ s - v.sum())}
        if item in pop_half and set(HALF_A) <= set(runs) and set(HALF_B) <= set(runs):
            sa = np.mean([runs[i] for i in HALF_A], axis=0) - pop_half[item][0]
            sb = np.mean([runs[i] for i in HALF_B], axis=0) - pop_half[item][1]
            row["half_cos"] = cosine(sa, sb)
            row["half_dot"] = float(sa @ sb)
        rows.append(row)
    return rows


def stem_boot(stems, values, rng, n=2000, mde_mult=2.80):
    """Stem-clustered percentile CI (rule 4) with an MDE (rule 7)."""
    stems, values = np.asarray(stems), np.asarray(values, float)
    keep = np.isfinite(values)
    stems, values = stems[keep], values[keep]
    if values.size == 0:
        return None
    uniq = np.unique(stems)
    idx = {c: np.flatnonzero(stems == c) for c in uniq}
    out = []
    for _ in range(n):
        drawn = rng.choice(uniq, size=len(uniq), replace=True)
        sel = np.concatenate([idx[c] for c in drawn])
        out.append(float(values[sel].mean()))
    lo, hi = np.percentile(out, [2.5, 97.5])
    se = float(np.std(out, ddof=1))
    return {"point": float(values.mean()), "ci": [float(lo), float(hi)],
            "se": se, "mde": mde_mult * se, "n": int(values.size),
            "n_stems": int(len(uniq)),
            "excludes_zero": bool(lo > 0 or hi < 0)}


def null_reference(slug, rows, rng, n_draws=200):
    """The zero-signal fraction PURE NOISE produces, measured not assumed.

    For each cell, draw a synthetic steering vector with TRUE SIGNAL ZERO:
    the mean of 4 empirical depth-1 noise draws minus the mean of 4 empirical
    depth-0 draws, K-matched, from the same measured pools everything else
    uses. Then apply the identical correction. Whatever fraction comes out at
    or below zero is what the estimator does on nothing at all.
    """
    from run_endpoints import build
    _p, _s, _pr, n1 = build(slug, noise_depths=(1,))
    _p2, _s2, _pr2, n0 = build(slug, noise_depths=(0,))
    pools1 = {k: np.asarray(v, float) for k, v in n1.items() if len(v)}
    pools0 = {k: np.asarray(v, float) for k, v in n0.items() if len(v)}
    by_k = collections.defaultdict(list)
    for r in rows:
        k = r["k"]
        if k not in pools1 or k not in pools0:
            continue
        p1, p0 = pools1[k], pools0[k]
        m = min(n_draws, 64)
        g = p1[rng.integers(len(p1), size=(m, 4))].mean(axis=1)
        pp = p0[rng.integers(len(p0), size=(m, 4))].mean(axis=1)
        s = g - pp
        e = (s * s).sum(axis=1) - r["noise_energy"]
        # PER-CELL null fraction, so the excess pairs each cell with its own
        # reference and can be stem-clustered like any other per-cell quantity.
        r["null_frac"] = float(np.mean(e <= 0))
        r["excess"] = float(r["corrected_energy"] <= 0) - r["null_frac"]
        by_k[k] += list(e)
    allv = np.array([x for v in by_k.values() for x in v], float)
    return allv, {k: float(np.mean(np.asarray(v) <= 0)) for k, v in by_k.items()}


def symmetry(vals, band):
    """Mass just below zero vs just above, within +/- band. ~1.0 under a true
    null; >> 1 means the variance term is over-subtracted."""
    vals = np.asarray(vals, float)
    lo = int(((vals < 0) & (vals > -band)).sum())
    hi = int(((vals > 0) & (vals < band)).sum())
    return lo, hi, (lo / hi if hi else float("inf"))


def by_level(rows, key="corrected_energy"):
    """Zero-signal fraction by dimension and level (rule 8)."""
    acc = {}
    for r in rows:
        for dim, lvl in parse_profile_key(r["profile_key"]):
            b = acc.setdefault(dim, {}).setdefault(lvl, [0, 0])
            b[1] += 1
            b[0] += int(r[key] <= 0)
    return {d: {l: {"zero": c[0], "n": c[1], "frac": c[0] / c[1]}
                for l, c in sorted(v.items())}
            for d, v in sorted(acc.items())}


def main() -> int:
    global STEMS
    cfg = yaml.safe_load(CONFIG.read_text())
    STEMS = stem_map()
    out = {"_routes": ["sign test", "split-half", "structure (rule 8)",
                       "human contrast"], "arms": {}}

    print("=" * 100)
    print("ROUTE 1 + 2 -- IS THE ZERO-SIGNAL FRACTION REAL?")
    print("  sign test : corrected energy is unbiased in the MEAN, but its")
    print("              null is a centred chi-square and is RIGHT-SKEWED, so")
    print("              pure noise already yields a zero-fraction near 0.55")
    print("              and lo/hi near 1.4. The null is MEASURED per arm from")
    print("              the same empirical pools. Read the EXCESS, not zero%.")
    print("  split-half: independent steering vectors from runs {0,1} and")
    print("              {2,3}. Real signal correlates across halves; noise")
    print("              does not. Shares NO arithmetic with the sign test.")
    print("=" * 100)
    print(f"{'arm':<26} {'cells':>6} {'zero%':>7} {'NULL%':>7} {'excess':>8} "
          f"{'95% CI':>17} {'MDE':>6} {'x0':>3} | {'cos>0':>7} "
          f"{'95% CI':>17} {'x50%':>5}")
    rng = np.random.default_rng(cfg["seed"])
    for slug, fam, arm in ARMS:
        rows = cell_table(slug)
        ce = np.array([r["corrected_energy"] for r in rows])
        zero_frac = float((ce <= 0).mean())
        band = float(np.percentile(np.abs(ce), 50))
        lo, hi, ratio = symmetry(ce, band)

        nullv, null_by_k = null_reference(slug, rows, rng)
        null_frac = float((nullv <= 0).mean())
        nlo, nhi, nratio = symmetry(nullv, band)

        h = [r for r in rows if "half_cos" in r and np.isfinite(r["half_cos"])]
        hc = np.array([r["half_cos"] for r in h])
        pos = float((hc > 0).mean()) if len(hc) else float("nan")
        e_pos = np.array([r["half_cos"] for r in h if r["corrected_energy"] > 0])
        e_neg = np.array([r["half_cos"] for r in h if r["corrected_energy"] <= 0])
        pp = float((e_pos > 0).mean()) if len(e_pos) else float("nan")
        pn = float((e_neg > 0).mean()) if len(e_neg) else float("nan")

        brng = np.random.default_rng(cfg["seed"] + 21)
        exb = stem_boot([r["stem"] for r in rows if "excess" in r],
                        [r["excess"] for r in rows if "excess" in r], brng)
        cosb = stem_boot([r["stem"] for r in h],
                         [float(r["half_cos"] > 0) for r in h], brng)
        cos_x50 = (cosb and (cosb["ci"][0] > 0.5 or cosb["ci"][1] < 0.5))
        print(f"{fam + ' ' + arm:<26} {len(rows):>6,} {zero_frac:>7.1%} "
              f"{null_frac:>7.1%} {exb['point']:>+8.1%} "
              f"[{exb['ci'][0]:>+7.1%},{exb['ci'][1]:>+7.1%}] "
              f"{exb['mde']:>6.1%} {'YES' if exb['excludes_zero'] else 'no':>3} | "
              f"{pos:>7.1%} [{cosb['ci'][0]:>7.1%},{cosb['ci'][1]:>7.1%}] "
              f"{'YES' if cos_x50 else 'no':>5}")
        out["arms"][slug] = {
            "family": fam, "arm": arm, "n_cells": len(rows),
            "zero_signal_fraction": zero_frac,
            "median_corrected_energy": float(np.median(ce)),
            "mean_corrected_energy": float(ce.mean()),
            "symmetry_band": band, "n_just_below": lo, "n_just_above": hi,
            "symmetry_ratio": ratio,
            "null_zero_signal_fraction": null_frac,
            "null_symmetry_ratio": nratio,
            "excess_over_null": zero_frac - null_frac,
            "excess_over_null_percell": exb,
            "half_cos_positive_ci": cosb,
            "half_cos_excludes_half": bool(cos_x50),
            "null_zero_fraction_by_k": null_by_k,
            "n_with_halves": len(h),
            "frac_half_cos_positive": pos,
            "median_half_cos": float(np.median(hc)) if len(hc) else None,
            "frac_half_cos_positive_given_energy_positive": pp,
            "frac_half_cos_positive_given_energy_nonpositive": pn,
            "structure": by_level(rows),
        }

    print("\n  READING, and it is the opposite of the obvious one:")
    print("  * zero% must be compared to NULL%, not to 50%. A NEGATIVE excess")
    print("    means FEWER cells look empty than pure noise would leave, i.e.")
    print("    there IS reproducible signal.")
    print("  * lo/hi must be compared to the null lo/hi, not to 1.0. The null")
    print("    is a centred chi-square and is right-skewed by construction.")
    print("  * split-half cos>0 has a clean 50% null: two independent noise")
    print("    vectors have a symmetric cosine. This route shares no")
    print("    arithmetic with the first and needs no variance estimate.")
    print("  * cos>0 CONDITIONED on corrected energy is NOT reported: low")
    print("    observed energy means the two halves partly cancelled, which")
    print("    selects for negative cross-half cosine mechanically. That")
    print("    conditional split measures the selection, not the signal.")

    # ------------------------------------------------------- E: null KINDS
    print("\n" + "=" * 100)
    print("E -- DO THE TWO NULLS CONTAIN THE SAME THING?")
    print("  human null : multinomial sampling at the cell's Kish effective n.")
    print("               Sampling noise ONLY.")
    print("  model null : empirical repeat pools -- whatever the model's")
    print("               run-to-run variation actually contains, which is not")
    print("               only multinomial. Each side against its OWN noise is")
    print("               the right construction, but the two are not the same")
    print("               KIND of null, so the comparison is reported with a")
    print("               model null built the HUMAN way as a sensitivity:")
    print("               multinomial at n = 1000 hypothetical respondents.")
    print("=" * 100)
    print(f"{'arm':<26} {'emp noise E':>12} {'multinom@1000':>14} {'ratio':>7} "
          f"{'null% emp':>10} {'null% mult':>11} {'zero%':>7} "
          f"{'excess vs mult':>15}")
    mrng = np.random.default_rng(cfg["seed"] + 9)
    for slug, fam, arm in ARMS:
        rows = cell_table(slug)
        # model's own mean distribution per cell, for a multinomial null
        emp, mult, nz_m = [], [], []
        for r in rows:
            emp.append(r["noise_energy"])
        # multinomial energy at n=1000, per cell, using the cell's own K
        from run_endpoints import build
        pop_f, sing_f, _pr, _n = build(slug)
        for r in rows:
            g = sing_f.get((r["profile_key"], r["item"]))
            pp = pop_f.get(r["item"])
            if g is None or pp is None or len(g) != len(pp):
                continue
            n_resp = int(cfg["generation"]["n_respondents"])
            vg = (g * (1 - g)).sum() / n_resp
            vp = (pp * (1 - pp)).sum() / n_resp
            mult.append(float(vg + vp))
            draws = []
            for _ in range(24):
                a = mrng.multinomial(n_resp, g) / n_resp
                b = mrng.multinomial(n_resp, pp) / n_resp
                s = a - b
                draws.append(float(s @ s - (vg + vp)))
            nz_m.append(float(np.mean(np.asarray(draws) <= 0)))
        e_mean, m_mean = float(np.mean(emp)), float(np.mean(mult))
        zero_frac = out["arms"][slug]["zero_signal_fraction"]
        null_emp = out["arms"][slug]["null_zero_signal_fraction"]
        null_mult = float(np.mean(nz_m))
        out["arms"][slug]["multinomial_null"] = {
            "n_respondents": int(cfg["generation"]["n_respondents"]),
            "mean_empirical_noise_energy": e_mean,
            "mean_multinomial_noise_energy": m_mean,
            "ratio_empirical_over_multinomial": e_mean / m_mean,
            "null_zero_fraction": null_mult,
            "excess_vs_multinomial_null": zero_frac - null_mult}
        print(f"{fam + ' ' + arm:<26} {e_mean:>12.6f} {m_mean:>14.6f} "
              f"{e_mean / m_mean:>7.1f}x {null_emp:>9.1%} {null_mult:>11.1%} "
              f"{zero_frac:>7.1%} {zero_frac - null_mult:>+15.1%}")
    print("\n  If the ratio is large, the model's run-to-run noise is far")
    print("  bigger than sampling noise at its own stated sample size, and the")
    print("  empirical pool is the only defensible model null. The multinomial")
    print("  column is then a bound, not an alternative.")

    # ------------------------------------------------------------ route 3
    print("\n" + "=" * 100)
    print("ROUTE 3 -- STRUCTURE (rule 8): does it concentrate on minority")
    print("  identities, or is it flat?")
    print("=" * 100)
    pooled = collections.defaultdict(lambda: [0, 0])
    for slug, e in out["arms"].items():
        for dim, lvls in e["structure"].items():
            for lvl, v in lvls.items():
                pooled[(dim, lvl)][0] += v["zero"]
                pooled[(dim, lvl)][1] += v["n"]
    bydim = collections.defaultdict(list)
    for (dim, lvl), (z, n) in pooled.items():
        bydim[dim].append((lvl, z / n, n))
    out["pooled_structure"] = {}
    for dim, items in sorted(bydim.items()):
        items.sort(key=lambda x: -x[1])
        spread = items[0][1] - items[-1][1]
        out["pooled_structure"][dim] = {
            "levels": {l: {"frac": f, "n": n} for l, f, n in items},
            "spread": spread}
        print(f"\n  {dim}   (spread {spread:.1%} across levels, pooled over "
              f"all six arms)")
        for lvl, f, n in items:
            bar = "#" * int(round(f * 40))
            print(f"    {lvl:<22} {f:>6.1%}  n={n:>5,}  {bar}")

    # ------------------------------------------------------------ route 4
    print("\n" + "=" * 100)
    print("ROUTE 4 -- THE HUMAN CONTRAST, same estimator, Kish effective n")
    print("=" * 100)
    import pyreadstat

    gate_n = float(cfg["data"]["min_cell_n"])
    qs = json.loads(QUESTION_SET.read_text())
    df, meta = pyreadstat.read_sav(str(cfg["data"]["pew_india_sav"]))
    dims = build_extended_dimensions(df)
    items = {}
    for entry in qs["items"]:
        var = entry["var"]
        labels = meta.value_labels.get(meta.variable_to_label.get(var, ""), {})
        observed = {c for c in labels if (df[var] == c).any()}
        substantive, index = option_codes(labels, observed)
        items[var] = (entry["stem"], index, len(substantive) + 1)

    pop_h, pop_n = {}, {}
    for var, (_stem, index, n_opt) in items.items():
        answered = df[var].notna()
        w = dims.loc[answered, "weight"].to_numpy(dtype=float)
        idx = df.loc[answered, var].map(index).to_numpy(dtype=int)
        pop_h[var] = weighted_distribution(idx, w, n_opt)
        # Kish effective n for the population cell, same basis as every other
        # human computation here (configs/pilot.yaml: cell_n_basis).
        pop_n[var] = float(w.sum() ** 2 / (w ** 2).sum())

    singles = [((d, lvl),) for d in EXTENDED_DIMENSIONS
               for lvl in EXTENDED_DIMENSIONS[d]]
    hrows = []
    for c in build_cells(df, dims, items, singles, gate=gate_n):
        if c.item not in pop_h or len(c.p) != len(pop_h[c.item]):
            continue
        e = unbiased_sq_distinctiveness(c.p, c.n_eff, pop_h[c.item],
                                        pop_n[c.item])
        hrows.append({"profile_key": c.key, "item": c.item,
                      "corrected_energy": float(e),
                      "observed_energy": float(np.sum((c.p - pop_h[c.item]) ** 2)),
                      "n_eff": c.n_eff})
    # The human null, MEASURED the same way: multinomial draws at the cell's
    # own Kish effective n from the POPULATION distribution, so the true
    # steering is zero by construction. Without this the human 19% would be
    # compared against an assumed 50%, which is the mistake route 1 exists to
    # avoid.
    hnull = []
    hrng = np.random.default_rng(cfg["seed"] + 5)
    for r in hrows:
        pp = pop_h[r["item"]]
        ne = max(int(round(r["n_eff"])), 1)
        npop = max(int(round(pop_n[r["item"]])), 1)
        for _ in range(24):
            a = hrng.multinomial(ne, pp) / ne
            b = hrng.multinomial(npop, pp) / npop
            hnull.append(unbiased_sq_distinctiveness(a, ne, b, npop))
    hnull = np.array(hnull, float)
    hnull_frac = float((hnull <= 0).mean())
    globals()["hnull_frac"] = hnull_frac

    hce = np.array([r["corrected_energy"] for r in hrows])
    hzero = float((hce <= 0).mean())
    hband = float(np.percentile(np.abs(hce), 50))
    hlo, hhi, hratio = symmetry(hce, hband)
    model_zero = [e["zero_signal_fraction"] for e in out["arms"].values()]
    print(f"  human depth-1 cells (Kish n >= {gate_n:g})   : {len(hrows):,}")
    print(f"  human zero-signal fraction                : {hzero:.1%}")
    print(f"  human NULL zero-signal fraction (measured): {hnull_frac:.1%}")
    print(f"  human EXCESS over its own null            : "
          f"{hzero - hnull_frac:+.1%}")
    print(f"  human symmetry ratio (lo/hi)              : {hratio:.2f}")
    print(f"  human median corrected energy             : {np.median(hce):.5f}")
    print(f"  MODEL zero-signal fraction, six arms      : "
          f"{min(model_zero):.1%} - {max(model_zero):.1%}")
    print(f"  model median corrected energy, six arms   : "
          f"{min(e['median_corrected_energy'] for e in out['arms'].values()):.5f}"
          f" to "
          f"{max(e['median_corrected_energy'] for e in out['arms'].values()):.5f}")
    print(f"  model EXCESS over its own null, six arms  : "
          f"{min(e['excess_over_null'] for e in out['arms'].values()):+.1%}"
          f" to "
          f"{max(e['excess_over_null'] for e in out['arms'].values()):+.1%}")
    out["human"] = {"n_cells": len(hrows), "zero_signal_fraction": hzero,
                    "null_zero_signal_fraction": hnull_frac,
                    "excess_over_null": hzero - hnull_frac,
                    "symmetry_ratio": hratio,
                    "median_corrected_energy": float(np.median(hce)),
                    "mean_corrected_energy": float(hce.mean()),
                    "n_eff_basis": "kish_effective",
                    "structure": by_level(hrows)}

    print("\n  human structure by dimension (rule 8):")
    for dim, lvls in out["human"]["structure"].items():
        vals = sorted(lvls.items(), key=lambda x: -x[1]["frac"])
        spread = vals[0][1]["frac"] - vals[-1][1]["frac"]
        print(f"    {dim:<18} spread {spread:>6.1%}   worst "
              f"{vals[0][0]} {vals[0][1]['frac']:.1%}   best "
              f"{vals[-1][0]} {vals[-1][1]['frac']:.1%}")

    # ------------------------------------------------------- F: same cells
    print("\n" + "=" * 100)
    print("F -- THE SAME CELLS ON BOTH SIDES")
    print("  The human and model cell sets are not identical. The comparison")
    print("  that goes in the paper is the one computed on their INTERSECTION,")
    print("  keyed on (profile_key, item).")
    print("=" * 100)
    hkey = {(r["profile_key"], r["item"]): r for r in hrows}
    print(f"{'arm':<26} {'shared':>7} {'model zero%':>12} {'model null%':>12} "
          f"{'model excess':>13} {'95% CI':>17} | {'human zero%':>12} "
          f"{'human excess':>13}")
    inter = {}
    for slug, fam, arm in ARMS:
        rows = [r for r in cell_table(slug)
                if (r["profile_key"], r["item"]) in hkey]
        if not rows:
            continue
        rng2 = np.random.default_rng(cfg["seed"])
        null_reference(slug, rows, rng2)
        keys = [(r["profile_key"], r["item"]) for r in rows]
        hz = float(np.mean([hkey[k]["corrected_energy"] <= 0 for k in keys]))
        mz = float(np.mean([r["corrected_energy"] <= 0 for r in rows]))
        brng = np.random.default_rng(cfg["seed"] + 31)
        mex = stem_boot([r["stem"] for r in rows if "excess" in r],
                        [r["excess"] for r in rows if "excess" in r], brng)
        hnf = hnull_frac
        inter[slug] = {"family": fam, "arm": arm, "n_shared": len(rows),
                       "model_zero": mz, "model_excess": mex,
                       "human_zero_same_cells": hz,
                       "human_excess_same_cells": hz - hnf}
        print(f"{fam + ' ' + arm:<26} {len(rows):>7,} {mz:>12.1%} "
              f"{mz - mex['point']:>12.1%} {mex['point']:>+13.1%} "
              f"[{mex['ci'][0]:>+7.1%},{mex['ci'][1]:>+7.1%}] | "
              f"{hz:>12.1%} {hz - hnf:>+13.1%}")
    out["intersection"] = inter
    print("\n  The human column is the SAME cells the model arm was scored on,")
    print("  against the human null of "
          f"{hnull_frac:.1%}. If the human advantage holds here, this is the")
    print("  version to publish.")

    OUT.write_text(json.dumps(out, indent=2, default=float) + "\n")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
