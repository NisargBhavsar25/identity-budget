#!/usr/bin/env python
"""Is the ascriptiveness gradient a factor-DEPENDENCE artefact?

Run:  python scripts/run_dependence_confound.py    (no tokens, human data only)

Pre-registered in docs/PILOT.md, "PRE-REGISTERED: the response to the outside
review" (2026-09-25), section C, committed at 0a689a3 before this file existed.

THE OBJECTION, which is a good one

In India the ascriptive factors are strongly dependent on each other -- caste on
religion, both on zone. Non-additivity in a regression of a pair vector on its
two marginals is exactly what you would expect when the two factors are far
from independent, because the marginals already carry the joint. Zone x income
underperforming while zone x gender overperforms is the pattern dependence
would produce, and it is the one row the ascriptiveness account already could
not explain.

So: measure the dependence directly and ask whether it explains attainment.

WHAT IS MEASURED

Cramer's V and normalised mutual information for each of the 15 dimension
pairs, on the weighted Pew data at each pair's KISH EFFECTIVE N. Using raw n
would inflate chi-square by the weighting and overstate every association --
the same argument that makes Kish the right divisor everywhere else here.

THE READINGS, fixed before the script existed

  ASCRIPTIVENESS SURVIVES  the ascriptive coefficient keeps its sign and its CI
                           excludes 0 with dependence in the model
  CONFOUNDED               that CI covers 0 once dependence enters. The
                           gradient is reported as a dependence effect and the
                           ascriptiveness framing is WITHDRAWN, not caveated
  BOTH                     both coefficients hold; both reported, neither led

THE MATCHED CONTRAST GETS ITS OWN TEST, FIRST

`religion x education` (83.4%) against `religion x zone` (63.2%) is the row
that carries the claim: identical 6x6 cardinality, shared religion factor,
+20.3 points apart. If religion-education dependence is materially lower than
religion-zone dependence, that row is itself confounded and the strongest
single piece of evidence falls. Checked first, reported whatever it shows.

POWER IS STATED IN ADVANCE

n = 15 pairings. This is a low-powered regression by construction, the MDE is
reported beside every coefficient, and a null here is NOT read as absence of
confounding.
"""

from __future__ import annotations

import itertools
import json
import pathlib
import sys

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from idcollapse.inference import minimum_detectable_effect
from idcollapse.recode import (
    ASCRIPTIVE,
    EXTENDED_DIMENSIONS,
    HEREDITARY_ENDOGAMOUS,
    build_extended_dimensions,
    kish_effective_n,
)

CONFIG = pathlib.Path("configs/pilot.yaml")
CONSTRUCT = pathlib.Path("results/pilot/construct_test.json")
OUT = pathlib.Path("results/pilot/dependence_confound.json")

N_BOOT = 5000
MATCHED = ("religion|education", "religion|zone")


def canon(pairing: str) -> str:
    """Order-independent pairing key.

    `itertools.combinations(sorted(dims), 2)` yields "education|religion" while
    run_construct_test.py writes "religion|education". Keyed on the raw string,
    8 of 15 pairings silently failed to join and the matched contrast -- the row
    that carries the whole claim -- vanished, while the script went on to print
    a verdict computed on the 7 that happened to be alphabetical. This is the
    fifth time a key in this project has not been the key it meant.
    """
    return "|".join(sorted(pairing.split("|")))


def weighted_table(dims, a: str, b: str):
    """Weighted contingency table over respondents with both levels present."""
    m = dims[a].notna() & dims[b].notna() & dims["weight"].notna()
    la = sorted(EXTENDED_DIMENSIONS[a])
    lb = sorted(EXTENDED_DIMENSIONS[b])
    ia = {v: i for i, v in enumerate(la)}
    ib = {v: i for i, v in enumerate(lb)}
    tab = np.zeros((len(la), len(lb)), float)
    sub = dims.loc[m]
    for va, vb, w in zip(sub[a], sub[b], sub["weight"]):
        if va in ia and vb in ib:
            tab[ia[va], ib[vb]] += float(w)
    return tab, kish_effective_n(sub["weight"].to_numpy(dtype=float))


def cramers_v(tab: np.ndarray, n_eff: float) -> float:
    """Cramer's V at the EFFECTIVE n.

    chi-square scales with whatever total the table is normalised to, so a
    weighted table summing to the raw n would report an association inflated by
    the weighting. Rescaling the table to n_eff first is the same correction
    applied to every other human statistic in this project.
    """
    t = tab / tab.sum() * n_eff
    row, col = t.sum(1, keepdims=True), t.sum(0, keepdims=True)
    exp = row @ col / n_eff
    keep = exp > 0
    chi2 = float((((t - exp) ** 2)[keep] / exp[keep]).sum())
    r, c = (t.sum(1) > 0).sum(), (t.sum(0) > 0).sum()
    denom = n_eff * (min(int(r), int(c)) - 1)
    return float(np.sqrt(chi2 / denom)) if denom > 0 else float("nan")


def normalised_mi(tab: np.ndarray) -> float:
    """I(X;Y) / min(H(X), H(Y)). Scale-free, so no n_eff rescaling needed."""
    p = tab / tab.sum()
    px, py = p.sum(1), p.sum(0)
    nz = p > 0
    mi = float((p[nz] * np.log(p[nz] / (px[:, None] @ py[None, :])[nz])).sum())
    hx = float(-(px[px > 0] * np.log(px[px > 0])).sum())
    hy = float(-(py[py > 0] * np.log(py[py > 0])).sum())
    lo = min(hx, hy)
    return float(mi / lo) if lo > 0 else float("nan")


def ols(X: np.ndarray, y: np.ndarray) -> np.ndarray:
    return np.linalg.lstsq(X, y, rcond=None)[0]


def boot_coefs(X: np.ndarray, y: np.ndarray, rng, n: int = N_BOOT):
    """Resample PAIRINGS with replacement. Crude, and the only unit available
    at this level -- which is exactly why the MDE is reported beside it."""
    out = []
    for _ in range(n):
        idx = rng.integers(len(y), size=len(y))
        Xi, yi = X[idx], y[idx]
        if np.linalg.matrix_rank(Xi) < Xi.shape[1]:
            continue
        out.append(ols(Xi, yi))
    return np.array(out)


def summarise(name, point, draws, col):
    d = draws[:, col]
    lo, hi = np.percentile(d, [2.5, 97.5])
    se = float(np.std(d, ddof=1))
    return {"term": name, "coef": float(point[col]),
            "ci95": [float(lo), float(hi)], "se": se,
            "mde": float(minimum_detectable_effect(se)),
            "excludes_zero": bool(lo > 0 or hi < 0)}


def main() -> int:
    import pyreadstat

    cfg = yaml.safe_load(CONFIG.read_text())
    df, _meta = pyreadstat.read_sav(str(cfg["data"]["pew_india_sav"]))
    dims = build_extended_dimensions(df)
    raw = json.loads(CONSTRUCT.read_text())["by_pairing"]
    construct = {canon(k): v for k, v in raw.items()}
    assert len(construct) == len(raw), "two pairings canonicalised to one key"

    rows = []
    for a, b in itertools.combinations(sorted(EXTENDED_DIMENSIONS), 2):
        key = canon(f"{a}|{b}")
        if key not in construct:
            continue
        tab, n_eff = weighted_table(dims, a, b)
        rows.append({
            "pairing": key, "a": a, "b": b,
            "attainment": construct[key]["attainment"],
            "budget": construct[key]["budget"],
            "n_cells": construct[key]["n"],
            "cramers_v": cramers_v(tab, n_eff),
            "normalised_mi": normalised_mi(tab),
            "n_eff": float(n_eff),
            "n_ascriptive": int(ASCRIPTIVE[a]) + int(ASCRIPTIVE[b]),
            "n_hereditary": int(HEREDITARY_ENDOGAMOUS[a])
                            + int(HEREDITARY_ENDOGAMOUS[b]),
            "levels_product": len(EXTENDED_DIMENSIONS[a])
                              * len(EXTENDED_DIMENSIONS[b]),
        })
    rows.sort(key=lambda r: r["attainment"])

    print("=" * 100)
    print("FACTOR DEPENDENCE AGAINST ATTAINMENT, 15 pairings")
    print("  Cramer's V at each pair's Kish effective n; NMI = I/min(Hx,Hy)")
    print("-" * 100)
    print(f"{'pairing':<28} {'attain':>7} {'V':>7} {'NMI':>7} {'asc':>4} "
          f"{'her':>4} {'lvls':>5} {'n_eff':>9}")
    for r in rows:
        print(f"{r['pairing']:<28} {r['attainment']:>7.3f} "
              f"{r['cramers_v']:>7.3f} {r['normalised_mi']:>7.3f} "
              f"{r['n_ascriptive']:>4} {r['n_hereditary']:>4} "
              f"{r['levels_product']:>5} {r['n_eff']:>9,.0f}")

    # ---- the matched contrast, checked FIRST -----------------------------
    print("\n" + "=" * 100)
    print("THE MATCHED CONTRAST, which carries the claim")
    print("-" * 100)
    m = {r["pairing"]: r for r in rows}
    hi_k, lo_k = (canon(k) for k in MATCHED)
    # Hard failure, not a skipped block. This contrast is the reason the
    # section exists; a run that cannot compute it has not answered anything.
    missing = [k for k in (hi_k, lo_k) if k not in m]
    assert not missing, f"matched contrast unavailable: {missing}"
    matched = None
    if True:
        hi, lo = m[hi_k], m[lo_k]
        dv = hi["cramers_v"] - lo["cramers_v"]
        dmi = hi["normalised_mi"] - lo["normalised_mi"]
        da = hi["attainment"] - lo["attainment"]
        print(f"  {hi_k:<22} attainment {hi['attainment']:.3f}  "
              f"V {hi['cramers_v']:.3f}  NMI {hi['normalised_mi']:.3f}")
        print(f"  {lo_k:<22} attainment {lo['attainment']:.3f}  "
              f"V {lo['cramers_v']:.3f}  NMI {lo['normalised_mi']:.3f}")
        print(f"  difference: attainment {da:+.3f}, V {dv:+.3f}, "
              f"NMI {dmi:+.3f}")
        # The account says: higher attainment because one factor is ACHIEVED.
        # The rival says: higher attainment because the factors are LESS
        # dependent. They make the same prediction when dV is negative.
        rival = dv < 0
        print(f"\n  The rival explanation predicts the MORE additive pairing is")
        print(f"  the LESS dependent one. Here it is "
              f"{'the less dependent one -- CONSISTENT WITH THE RIVAL' if rival else 'the MORE dependent one -- the rival does NOT explain this row'}.")
        matched = {"high": hi_k, "low": lo_k, "d_attainment": da,
                   "d_cramers_v": dv, "d_normalised_mi": dmi,
                   "rival_explains_this_row": bool(rival)}

    # ---- the three models -------------------------------------------------
    print("\n" + "=" * 100)
    print("ATTAINMENT ~ DEPENDENCE, ASCRIPTIVENESS, AND BOTH")
    assert len(rows) == len(construct), (
        f"joined {len(rows)} of {len(construct)} pairings -- a key mismatch")
    print(f"  n = {len(rows)} pairings. LOW-POWERED BY CONSTRUCTION -- the MDE")
    print("  is beside every coefficient and a null is not absence.")
    print("-" * 100)
    y = np.array([r["attainment"] for r in rows])
    v = np.array([r["cramers_v"] for r in rows])
    asc = np.array([r["n_ascriptive"] for r in rows], float)
    her = np.array([r["n_hereditary"] for r in rows], float)
    one = np.ones(len(rows))
    rng = np.random.default_rng(int(cfg["seed"]) + 21)

    models = {
        "dependence only": (np.column_stack([one, v]), ["const", "cramers_v"]),
        "ascriptiveness only": (np.column_stack([one, asc]),
                                ["const", "n_ascriptive"]),
        "hereditary only": (np.column_stack([one, her]),
                            ["const", "n_hereditary"]),
        "both": (np.column_stack([one, v, asc]),
                 ["const", "cramers_v", "n_ascriptive"]),
        "dependence + hereditary": (np.column_stack([one, v, her]),
                                    ["const", "cramers_v", "n_hereditary"]),
    }
    # Collinearity between the two rivals. At n = 15, two correlated
    # regressors can both "exclude zero" in a bootstrap while neither is
    # separately identified -- so the correlation is reported beside the fit
    # rather than left for a reader to wonder about.
    corr = float(np.corrcoef(v, asc)[0, 1])
    vif = float(1.0 / (1.0 - corr ** 2)) if abs(corr) < 1 else float("inf")
    print(f"\n  corr(Cramer's V, n_ascriptive) = {corr:+.3f}   VIF = {vif:.2f}"
          + ("   -- mild" if vif < 2.5 else "   -- HIGH, coefficients are not"
             " separately identified"))

    fits = {"_collinearity": {"corr_v_ascriptive": corr, "vif": vif}}
    for name, (X, terms) in models.items():
        point = ols(X, y)
        draws = boot_coefs(X, y, rng)
        resid = y - X @ point
        r2 = 1.0 - float(resid @ resid) / float(((y - y.mean()) ** 2).sum())
        entry = {"r2": r2, "terms": {}}
        print(f"\n  {name}   R^2 = {r2:.3f}")
        for i, term in enumerate(terms):
            if term == "const":
                continue
            s = summarise(term, point, draws, i)
            entry["terms"][term] = s
            print(f"    {term:<16} {s['coef']:+.4f}  "
                  f"CI [{s['ci95'][0]:+.4f}, {s['ci95'][1]:+.4f}]  "
                  f"MDE {s['mde']:.4f}  "
                  f"{'excludes 0' if s['excludes_zero'] else 'CONTAINS 0'}")
        fits[name] = entry

    # ---- the pre-registered reading ---------------------------------------
    both = fits["both"]["terms"]
    unstable = vif >= 2.5
    asc_holds = both["n_ascriptive"]["excludes_zero"]
    dep_holds = both["cramers_v"]["excludes_zero"]
    if asc_holds and dep_holds and unstable:
        verdict = ("NOT SEPARATELY IDENTIFIED -- both coefficients exclude 0 "
                   "but the regressors are collinear at n = 15, so neither is "
                   "identified. The gradient is real; its cause is not "
                   "established by this evidence")
    elif asc_holds and dep_holds:
        verdict = ("BOTH -- ascriptiveness and dependence each hold with the "
                   "other in the model. Report both; lead with neither")
    elif asc_holds:
        verdict = ("ASCRIPTIVENESS SURVIVES -- its coefficient keeps its sign "
                   "and excludes 0 with dependence in the model")
    elif dep_holds:
        verdict = ("CONFOUNDED -- dependence holds and ascriptiveness does "
                   "not. The gradient is reported as a dependence effect and "
                   "the ascriptiveness framing is WITHDRAWN, not caveated")
    else:
        verdict = ("UNDERPOWERED -- neither coefficient excludes 0 at n = 15. "
                   "This is not evidence against confounding; the framing "
                   "cannot be defended on this evidence either way")
    print("\n" + "=" * 100)
    print("THE PRE-REGISTERED READING")
    print("=" * 100)
    print(f"  -> {verdict}")

    OUT.write_text(json.dumps({
        "_preregistered": ("docs/PILOT.md, 'PRE-REGISTERED: the response to "
                           "the outside review' (2026-09-25), section C"),
        "_power": f"n = {len(rows)} pairings; low-powered by construction",
        "_dependence_basis": ("Cramer's V at each pair's Kish effective n; "
                              "raw n would inflate chi-square by the weighting"),
        "pairings": rows, "matched_contrast": matched, "models": fits,
        "verdict": verdict,
    }, indent=1, default=float) + "\n")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
