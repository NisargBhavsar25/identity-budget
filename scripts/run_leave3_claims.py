#!/usr/bin/env python
"""Does the insert defect move claims 3 and 4?

Run:  python scripts/run_leave3_claims.py       (no tokens, CPU only)

Pre-registered in PILOT.md, "PRE-REGISTERED: item 9, and the leave-3-out gate
on the insert defect". Item 9 was cleared this morning; this is the half that
was still owed.

WHY THIS IS NOT A FORMALITY ON THE HUMAN SIDE

Q29a, Q30a and Q37a carry unsubstituted interviewer-insert markers. On the
MODEL side that is a missing-text bug: the marker went to the model verbatim.
On the human side there is no missing text -- the interviewer said the right
word -- and it is worse.

    Q29a  "... part of what being [QRELSING] means to you"
    Q30a  "can a person be [INSERT QRELSING] if they ...?"
    Q37a  "give money to a [temple/mosque/church/gurudwara/house of worship]"

The insert is the respondent's OWN religion, so the question WORDING CHANGES
WITH THE RESPONDENT'S RELIGION. A Muslim and a Hindu answering Q30a are
answering different questions. A steering vector `s_g = p_g - p_pop` on such an
item therefore mixes a genuine group difference with a wording difference --
and it does so on the religion dimension specifically, which is the dimension
claim 3 is about. 273 of 2,730 human cells.

NOTHING IS RE-RUN

Every published claim-3 and claim-4 headline is reproducible to 1e-9 from
`human_contest_cells.csv`, which carries per-cell wins, alpha, beta, ceiling
and pairing. So this recomputes from the committed cells rather than
regenerating them: same numbers, same provenance, and no risk of a re-run
silently landing somewhere else.

THE PRE-REGISTERED RULE, quoted so the verdict cannot drift

A caveat requires BOTH: the leave-3-out point estimate lies inside the full-set
95% CI, AND the change is smaller than the full-set MDE (2.80 x SE). Either
failing makes the defect MATERIAL -- the items are regenerated or dropped under
their own pre-registration and their own re-run.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from idcollapse.audit import audit_filter, report_all

CONFIG = pathlib.Path("configs/pilot.yaml")
CELLS = pathlib.Path("results/pilot/human_contest_cells.csv")
PUBLISHED = pathlib.Path("results/pilot/human_contest.json")
OUT = pathlib.Path("results/pilot/leave3_claims.json")

N_BOOT = 2000
MDE_MULTIPLIER = 2.80       # rule 7
INSERT_DEFECT_ITEMS = ("Q29a", "Q30a", "Q37a")

RULE = (
    "a CAVEAT requires BOTH: the leave-3-out point estimate lies inside the "
    "full-set 95% CI, AND the change is smaller than the full-set MDE "
    "(2.80 x SE). Either failing makes the defect MATERIAL."
)


def stem_bootstrap(stems, values, rng, estimator=np.mean, n=N_BOOT):
    """Percentile CI and SE for `estimator`, clustered on stems (rule 4).

    `estimator` is NOT optional in spirit. The first version of this script
    hard-coded the mean and then compared a MEDIAN point estimate against it.
    beta's per-cell distribution is skewed, so the median sat outside the
    mean's interval, the leave-3-out was declared MATERIAL, and the
    pre-registered consequence of that is an expensive re-run of three items.
    A bootstrap must resample the statistic actually being reported.
    """
    stems, values = np.asarray(stems), np.asarray(values, float)
    uniq = np.unique(stems)
    idx = {c: np.flatnonzero(stems == c) for c in uniq}
    draws = []
    for _ in range(n):
        drawn = rng.choice(uniq, size=len(uniq), replace=True)
        sel = np.concatenate([idx[c] for c in drawn])
        draws.append(float(estimator(values[sel])))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(lo), float(hi), float(np.std(draws, ddof=1))


def statistics(df: pd.DataFrame, rng) -> dict:
    """Every claim-3 and claim-4 headline, on whatever cell set is passed.

    One function, two cell sets -- so the full-set and leave-3-out numbers
    cannot be an artefact of two implementations that drifted.
    """
    ident = df.dropna(subset=["alpha", "beta"])
    out = {"n_cells": len(df), "n_identified": len(ident),
           "n_stems": int(df.stem.nunique())}

    # (name, values, frame, estimator). The estimator is carried explicitly so
    # the point estimate and its interval are always the same statistic.
    for name, series, frame, est in (
            ("additive_win_rate", df.wins.astype(float), df, np.mean),
            ("attainable_ceiling", df.ceiling.astype(float), df, np.mean),
            ("median_alpha", ident.alpha, ident, np.median),
            ("median_beta", ident.beta, ident, np.median),
            ("median_budget", ident.alpha + ident.beta, ident, np.median)):
        lo, hi, se = stem_bootstrap(frame.stem.to_numpy(), series.to_numpy(),
                                    rng, estimator=est)
        point = float(est(series.to_numpy()))
        out[name] = {"point": point, "estimator": est.__name__,
                     "ci": [lo, hi], "se": se, "mde": MDE_MULTIPLIER * se}
    out["pct_of_attainable"] = {
        "point": out["additive_win_rate"]["point"] / out["attainable_ceiling"]["point"],
        "ci": [None, None], "se": None, "mde": None}

    # --- the gradient: claim 3's second half -----------------------------
    grad = {}
    for pairing, sub in df.groupby("pairing"):
        si = sub.dropna(subset=["alpha", "beta"])
        if len(si) < 30:
            continue
        grad[pairing] = {
            "n": len(si),
            "median_budget": float((si.alpha + si.beta).median()),
            "win_rate": float(sub.wins.mean()),
        }
    out["gradient_by_pairing"] = grad
    return out


def verdict(full: dict, l3: dict, key: str) -> dict:
    f, g = full[key], l3[key]
    change = g["point"] - f["point"]
    inside = f["ci"][0] <= g["point"] <= f["ci"][1] if f["ci"][0] is not None else None
    under = abs(change) < f["mde"] if f["mde"] is not None else None
    ok = bool(inside and under) if inside is not None else None
    return {"full": f["point"], "leave3": g["point"], "change": change,
            "full_ci": f["ci"], "full_mde": f["mde"],
            "inside_ci": inside, "under_mde": under,
            "call": ("caveat" if ok else "MATERIAL") if ok is not None else "not gated"}


def main() -> int:
    cfg = yaml.safe_load(CONFIG.read_text())
    if not CELLS.exists():
        print(f"error: {CELLS} not found.", file=sys.stderr)
        return 1
    df = pd.read_csv(CELLS)

    # --- the committed headlines must reproduce, or this is measuring
    # --- something other than what was published ------------------------
    pub = json.loads(PUBLISHED.read_text())
    ident = df.dropna(subset=["alpha", "beta"])
    repro = {
        "additive_win_rate": (float(df.wins.mean()), pub["additive_win_rate"]),
        "attainable_ceiling": (float(df.ceiling.mean()), pub["attainable_ceiling"]),
        "median_alpha": (float(ident.alpha.median()), pub["median_alpha"]),
        "median_beta": (float(ident.beta.median()), pub["median_beta"]),
        "median_budget": (float((ident.alpha + ident.beta).median()),
                          pub["median_budget"]),
    }
    bad = {k: v for k, v in repro.items() if abs(v[0] - v[1]) > 1e-9}
    if bad:
        print("error: the cells file no longer reproduces the published "
              f"headlines: {bad}", file=sys.stderr)
        return 1

    kept = df[~df.item.isin(INSERT_DEFECT_ITEMS)]
    audits = [audit_filter("human cells: leave-3-out (insert-defect items)",
                           df.profile.tolist(), kept.profile.tolist())]

    full = statistics(df, np.random.default_rng(cfg["seed"]))
    l3 = statistics(kept, np.random.default_rng(cfg["seed"]))

    keys = ["additive_win_rate", "attainable_ceiling", "median_alpha",
            "median_beta", "median_budget"]
    verdicts = {k: verdict(full, l3, k) for k in keys}
    all_caveat = all(v["call"] == "caveat" for v in verdicts.values())

    # ---------------------------------------------------------------- report
    print("=" * 100)
    print("LEAVE-3-OUT AGAINST CLAIMS 3 AND 4")
    print(f"  dropped: {', '.join(INSERT_DEFECT_ITEMS)} -- "
          f"{len(df) - len(kept)} of {len(df):,} human cells "
          f"({(len(df)-len(kept))/len(df):.1%})")
    print(f"  {RULE}")
    print("-" * 100)
    print(f"{'statistic':<22} {'full':>9} {'leave3':>9} {'change':>9} "
          f"{'MDE':>8} {'full 95% CI':>19}  verdict")
    for k in keys:
        v = verdicts[k]
        print(f"{k:<22} {v['full']:>9.4f} {v['leave3']:>9.4f} "
              f"{v['change']:>+9.4f} {v['full_mde']:>8.4f} "
              f"[{v['full_ci'][0]:.4f},{v['full_ci'][1]:.4f}]  {v['call']}")
    print(f"{'pct_of_attainable':<22} {full['pct_of_attainable']['point']:>9.4f} "
          f"{l3['pct_of_attainable']['point']:>9.4f} "
          f"{l3['pct_of_attainable']['point']-full['pct_of_attainable']['point']:>+9.4f} "
          f"{'--':>8} {'(ratio, not gated)':>19}  derived")
    print()

    print("=" * 100)
    print("CLAIM 3's SECOND HALF: THE GRADIENT ACROSS DIMENSION PAIRS")
    print("  the defect items are religion-referential, so if they distort")
    print("  anything it should be the religion pairings first.")
    print("-" * 100)
    print(f"{'pairing':<34} {'n full':>7} {'budget':>8} {'n l3':>6} "
          f"{'budget':>8} {'change':>8}")
    for pairing in sorted(full["gradient_by_pairing"]):
        a = full["gradient_by_pairing"][pairing]
        b = l3["gradient_by_pairing"].get(pairing)
        if not b:
            continue
        print(f"{pairing:<34} {a['n']:>7,} {a['median_budget']:>8.4f} "
              f"{b['n']:>6,} {b['median_budget']:>8.4f} "
              f"{b['median_budget']-a['median_budget']:>+8.4f}")
    print()

    print("=" * 100)
    print("VERDICT")
    print("-" * 100)
    if all_caveat:
        print("  The insert defect is a CAVEAT for claims 3 and 4, not a re-run.")
        print("  The three items stay. No human-side number is reported without")
        print("  the defect on the record, and the religion-referential wording")
        print("  is stated wherever a religion steering vector is.")
    else:
        failed = [k for k, v in verdicts.items() if v["call"] != "caveat"]
        print(f"  MATERIAL. Fails on: {', '.join(failed)}.")
        print("  The three items are regenerated or dropped under their own")
        print("  pre-registration and their own re-run. Not patched here.")
    print("=" * 100)

    print("\n" + report_all(audits))

    OUT.write_text(json.dumps({
        "_rule": RULE,
        "_why_not_a_formality": (
            "the inserts are religion-referential, so on the HUMAN side the "
            "question wording changes with the respondent's own religion; a "
            "religion steering vector on these items mixes a group difference "
            "with a wording difference"),
        "_source": str(CELLS),
        "_reproduces_published_headlines": True,
        "_items_dropped": list(INSERT_DEFECT_ITEMS),
        "verdicts": verdicts,
        "all_caveat": all_caveat,
        "full": full,
        "leave3": l3,
        "filter_audits": [a.to_dict() for a in audits],
    }, indent=2, default=float) + "\n")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
