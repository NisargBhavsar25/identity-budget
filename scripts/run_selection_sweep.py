#!/usr/bin/env python
"""Is the religion selection confined to the human side, and does the Kish gate move it?

PRE-REGISTERED in docs/PILOT.md, "is the selection confined to the human side, and does
the Kish gate move the answer?" (2026-10-06). Phase B items 4 and 5 of
docs/reviews/2026-10-06-answers-plan.md; answer 4 of the reviewer's answers.

ITEM 4. cell_attrition.json found the matching step selects on religion -- 2,942 of 4,288
cells dropped, retention from 33.6% (Buddhist) to 53.8% (Jain). The reviewer's observation
is that half of that may not be a restriction at all, because THE MODEL BUDGET NEEDS NO
HUMAN COUNTERPART and so can be computed on the cells matching throws away.

The naive version of that check would be wrong. EDUCATION AND INCOME RETAIN EXACTLY ZERO
cells through matching -- the human benchmark has no cells on those dimensions -- so the
unmatched set spans six dimensions and the matched set spans four. With the dimension split
showing a factor-of-two spread across dimensions, the difference between those two sets
would be mostly dimension coverage reported as religion-level selection. Hence three bases,
and the comparison that counts is RESTRICTED against MATCHED.

ITEM 5. The committed Kish gate is 20 on effective n. It was fixed before any result
existed and nothing has ever shown what the answer does as it moves, though the gate is
upstream of everything: which human cells exist, therefore which cells match, therefore the
human budget and the gap.

TWO REPRODUCTION CHECKS, both preconditions. This script rebuilds the per-cell model fits
and the human fits from the generations and the survey rather than sharing code with the
scripts that produced the committed artefacts, so it REFUSES TO REPORT unless the matched
model fits reproduce depth2_budget_cells_*.csv and the human fits at the committed gate
reproduce human_contest_cells.csv, both exactly.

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

from run_collapse_floor import MDE_MULTIPLIER, stem_boot
from run_depth2_snr import ARMS, INSERT_ITEMS, means_and_vars
from run_mixture_baseline import CONFIG, MIN_K_FOR_DECOMPOSITION
from run_planted_additive import HUMAN_CELLS, human_side
from run_zero_signal import stem_map

from idcollapse.geometry import decompose_with_residual
from idcollapse.provenance import bases_for

OUT = {"gemma_c": "results/pilot/selection_sweep.json",
       "gemma_b": "results/pilot/selection_sweep_gemma_b.json",
       "mistral_b": "results/pilot/selection_sweep_mistral_b.json",
       "mistral_c": "results/pilot/selection_sweep_mistral_c.json",
       "gemma27_c": "results/pilot/selection_sweep_gemma27_c.json"}
CELLS = {"gemma_c": "results/pilot/depth2_budget_cells_pop24_cal.csv",
         "gemma_b": "results/pilot/depth2_budget_cells_gemma_b_pop24_cal.csv",
         "mistral_b": "results/pilot/depth2_budget_cells_mistral_b.csv",
         "mistral_c": "results/pilot/depth2_budget_cells_mistral_c.csv",
         "gemma27_c": "results/pilot/depth2_budget_cells_gemma27_c_r4.csv"}
QUESTION_SET = pathlib.Path("results/pilot/question_set.json")

# Pre-registered, fixed before the run. Twenty is the committed value and sits in the
# middle; the range is a factor of six.
GATES = (10, 15, 20, 30, 40, 60)
COMMITTED_GATE = 20
N_BOOT = 10000
REPRODUCTION_TOL = 1e-9


def canon(key):
    return "|".join(sorted(key.split("|")))


def model_rows(slug, cfg, *, leave_3_out=True):
    """Every per-cell model fit surviving the filters BEFORE matching.

    The same five lines run_depth2_snr.py uses, and deliberately not shared with it: the
    reproduction check below is what guarantees they agree, and a reproduction check is
    stronger evidence than a shared import because it would catch a change in either.
    """
    m = means_and_vars(slug)
    pop = {item: v for (_k, item), v in m[0].items()}
    d1, d2 = m[1], m[2]
    k_of = {e["var"]: e["k"] for e in json.loads(QUESTION_SET.read_text())["items"]}
    stem_of = stem_map()
    gate = float(cfg["analysis"]["collinearity_gate"])
    out = []
    for (pkey, item), (pv, _vv, _rv) in d2.items():
        parts = pkey.split("|")
        if len(parts) != 2 or item not in pop:
            continue
        if leave_3_out and item in INSERT_ITEMS:
            continue
        k = k_of.get(item)
        if k is None or k < MIN_K_FOR_DECOMPOSITION or len(pv) != k:
            continue
        a, b = d1.get((parts[0], item)), d1.get((parts[1], item))
        if a is None or b is None:
            continue
        pm = pop[item][0]
        if not (len(a[0]) == len(b[0]) == len(pm) == k):
            continue
        got = decompose_with_residual(pv - pm, a[0] - pm, b[0] - pm, gate)
        if got is None:
            continue
        out.append({"profile_key": pkey, "item": item,
                    "stem": stem_of.get(item, item), "k": k,
                    "dims": tuple(p.split("=")[0] for p in parts),
                    "levels": {p.split("=")[0]: p.split("=", 1)[1] for p in parts},
                    "alpha": float(got[0]), "beta": float(got[1]),
                    "budget": float(got[0] + got[1])})
    return out


def human_rows(cfg, gate, cgate, dims=None):
    """Every human per-cell fit at one Kish gate, as {(canonical key, item): row}.

    `dims` restricts the pairings to a dimension set. IT IS NOT OPTIONAL IN PRACTICE:
    human_side builds cells over all six extended dimensions, 7,020 pair cells, while the
    committed human contest in human_contest_cells.csv covers only the six pairings among
    the four dimensions in configs/pilot.yaml -- 2,730 cells, with counts identical to
    human_side's corresponding pairings. Matching against the unrestricted set would be
    matching against a human benchmark the paper never computed.
    """
    pop, s1, s2 = human_side(cfg, gate=gate)
    out = {}
    for (skey, item), (pair, npair) in s2.items():
        parts = skey.split("|")
        if len(parts) != 2 or item not in pop:
            continue
        if dims is not None and not {p.split("=")[0] for p in parts} <= set(dims):
            continue
        pm, npop = pop[item]
        a, b = s1.get((parts[0], item)), s1.get((parts[1], item))
        if a is None or b is None:
            continue
        if not (len(a[0]) == len(b[0]) == len(pm) == len(pair)):
            continue
        got = decompose_with_residual(np.asarray(pair, float) - pm,
                                      np.asarray(a[0], float) - pm,
                                      np.asarray(b[0], float) - pm, cgate)
        if got is None:
            continue
        out[(skey, item)] = {"alpha": float(got[0]), "beta": float(got[1]),
                             "budget": float(got[0] + got[1]),
                             "n_eff": float(npair)}
    return out


def committed_model_fits(path):
    out = {}
    for r in csv.DictReader(open(path)):
        if r["insert_defect_item"] != "0" or int(r["k"]) < MIN_K_FOR_DECOMPOSITION:
            continue
        out[(r["profile_key"], r["item"])] = (float(r["model_alpha"]),
                                             float(r["model_beta"]))
    return out


def committed_human_fits():
    """{(canonical key, item): (alpha, beta)} from the committed human CSV.

    The CSV's `profile` is in RAW key order, which the human_side pair map is not, so the
    key is canonicalised on the way in. |alpha - beta| and the budget are invariant to the
    order; the individual coefficients are not, and the reproduction check below compares
    the SORTED pair for that reason.
    """
    out = {}
    for r in csv.DictReader(open(HUMAN_CELLS)):
        if not r["alpha"] or not r["beta"]:
            continue
        out[(canon(r["profile"]), r["item"])] = (float(r["alpha"]),
                                                float(r["beta"]))
    return out


def summarise(rows, rng, n_boot, key="budget"):
    if not rows:
        return None
    got = stem_boot([r["stem"] for r in rows], [r[key] for r in rows], rng,
                    n=n_boot, stat=np.median)
    return got


def paired_difference(a_rows, b_rows, rng, n_boot):
    """Median budget on `a` minus on `b`, bootstrapped on the stems they share.

    One resample drives both sides, so the difference is paired on the cluster the
    interval is built from rather than being a difference of two independent intervals.
    """
    stems = sorted({r["stem"] for r in a_rows} | {r["stem"] for r in b_rows})
    by_a: dict = collections.defaultdict(list)
    by_b: dict = collections.defaultdict(list)
    for r in a_rows:
        by_a[r["stem"]].append(r["budget"])
    for r in b_rows:
        by_b[r["stem"]].append(r["budget"])
    point = float(np.median([r["budget"] for r in a_rows])
                  - np.median([r["budget"] for r in b_rows]))
    uniq = np.asarray(stems)
    draws = []
    for _ in range(n_boot):
        drawn = rng.choice(uniq, size=len(uniq), replace=True)
        va = [x for s in drawn for x in by_a.get(s, ())]
        vb = [x for s in drawn for x in by_b.get(s, ())]
        if not va or not vb:
            continue
        draws.append(float(np.median(va) - np.median(vb)))
    arr = np.asarray(draws, float)
    lo, hi = np.percentile(arr, [2.5, 97.5])
    se = float(np.std(arr, ddof=1))
    return {"point": point, "ci": [float(lo), float(hi)], "se": se,
            "mde": MDE_MULTIPLIER * se, "n_boot": int(arr.size),
            "n_stems": int(uniq.size),
            "contains_zero": bool(lo <= 0.0 <= hi),
            "below_own_mde": bool(abs(point) < MDE_MULTIPLIER * se)}


def main() -> int:
    ap = argparse.ArgumentParser()
    # Choices come from CELLS and not from the plant map: planted_replay.ARMS lists
    # the arms that HAVE planted anchors, and Mistral C has none. Adding it there to
    # widen this flag would tell the plant machinery an arm has a calibration it does
    # not have, which is the mistake that would make its budget look de-attenuated.
    ap.add_argument("--arm", choices=sorted(CELLS), default="gemma_c")
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--skip-sweep", action="store_true",
                    help="item 4 only; the sweep re-reads the .sav once per gate")
    args = ap.parse_args()

    slug, label, _d = ARMS[args.arm]
    out_path = pathlib.Path(args.out or OUT[args.arm])
    cfg = yaml.safe_load(CONFIG.read_text())
    cgate = float(cfg["analysis"]["collinearity_gate"])
    rng = np.random.default_rng(int(cfg["seed"]) + 179)

    print("=" * 96)
    print(f"SELECTION SWEEP -- {label}")
    print("=" * 96)

    # The four dimensions the committed human contest covers. Read from the committed
    # CSV rather than from configs/pilot.yaml, because what defines the matched set is
    # the benchmark that was actually computed, not the list it was meant to come from.
    want_h = committed_human_fits()
    pilot_dims = sorted({d for k in want_h
                         for d in (p.split("=")[0] for p in k[0].split("|"))})
    rows = model_rows(slug, cfg)
    human = human_rows(cfg, COMMITTED_GATE, cgate, dims=pilot_dims)
    print(f"  model cells before matching {len(rows):,}   "
          f"human cells at gate {COMMITTED_GATE} {len(human):,}"
          f"   over the committed pairings {pilot_dims}")

    # ---- reproduction checks, both preconditions -------------------------
    want_m = committed_model_fits(CELLS[args.arm])
    got_m = {(r["profile_key"], r["item"]): (r["alpha"], r["beta"]) for r in rows}
    bad = [k for k, v in want_m.items()
           if k not in got_m
           or abs(got_m[k][0] - v[0]) > REPRODUCTION_TOL
           or abs(got_m[k][1] - v[1]) > REPRODUCTION_TOL]
    if bad:
        print(f"  REFUSING: {len(bad)} of {len(want_m)} committed model fits not "
              f"reproduced (first: {bad[:3]})")
        return 1
    print(f"  reproduces all {len(want_m):,} committed model fits exactly")

    badh = []
    for k, v in want_h.items():
        g = human.get(k)
        if g is None:
            badh.append(k)
            continue
        if abs(sorted((g["alpha"], g["beta"]))[0] - sorted(v)[0]) > REPRODUCTION_TOL \
                or abs(sorted((g["alpha"], g["beta"]))[1] - sorted(v)[1]) \
                > REPRODUCTION_TOL:
            badh.append(k)
    if badh:
        print(f"  REFUSING: {len(badh)} of {len(want_h)} committed human fits not "
              f"reproduced (first: {badh[:3]})")
        return 1
    print(f"  reproduces all {len(want_h):,} committed human fits exactly "
          f"at gate {COMMITTED_GATE}")

    # ---- item 4: the three bases ----------------------------------------
    # MATCHED is the headline basis: a model cell survives iff the committed human
    # contest produced a budget for it. Not iff human_side could build the cell --
    # 732 of the 2,730 human cells have no alpha, because the human decomposition hit the
    # collinearity gate, and those are part of the selection rather than outside it.
    matched = [r for r in rows
               if (canon(r["profile_key"]), r["item"]) in want_h]
    matched_dims = sorted({d for r in matched for d in r["dims"]})
    restricted = [r for r in rows if set(r["dims"]) <= set(matched_dims)]
    bases = {"ALL": rows, "RESTRICTED": restricted, "MATCHED": matched}
    print(f"\n  ITEM 4, three bases. matched dimensions {matched_dims}")
    if len(matched) != len(committed_model_fits(CELLS[args.arm])):
        print(f"  REFUSING: the matched basis has {len(matched)} cells against the "
              f"committed {len(committed_model_fits(CELLS[args.arm]))}")
        return 1
    item4 = {"_matched_dimensions": matched_dims, "bases": {},
             "_matched_is_the_committed_set": len(matched)}
    for name, rs in bases.items():
        got = summarise(rs, rng, args.n_boot)
        dims = collections.Counter(d for r in rs for d in r["dims"])
        item4["bases"][name] = {
            "n_cells": len(rs), "budget": got,
            "dimension_counts": dict(sorted(dims.items()))}
        print(f"    {name:<11} {len(rs):>5,} cells   median budget "
              f"{got['point']:+.4f} "
              f"[{got['ci'][0]:+.4f}, {got['ci'][1]:+.4f}]  mde {got['mde']:.4f}")

    diff = paired_difference(restricted, matched, rng, args.n_boot)
    item4["restricted_minus_matched"] = diff
    item4["all_minus_matched"] = paired_difference(rows, matched, rng, args.n_boot)
    confined = bool(diff["contains_zero"] and diff["below_own_mde"])
    item4["verdict"] = ("CONFINED TO THE HUMAN SIDE" if confined else "BOTH SIDES")
    item4["_verdict_rule"] = ("interval contains zero AND point below the budget's own "
                             "MDE; both, because the two sets share most of their cells")
    print(f"    RESTRICTED minus MATCHED {diff['point']:+.4f} "
          f"[{diff['ci'][0]:+.4f}, {diff['ci'][1]:+.4f}]  mde {diff['mde']:.4f}"
          f"  contains zero {diff['contains_zero']}"
          f"  below own mde {diff['below_own_mde']}")
    print(f"    ALL minus MATCHED {item4['all_minus_matched']['point']:+.4f} "
          f"(the dimension-coverage effect the RESTRICTED basis removes)")
    print(f"    VERDICT {item4['verdict']}")

    # per religion level, reported with no threshold
    per_level = {}
    for level in sorted({r["levels"].get("religion") for r in restricted
                         if "religion" in r["levels"]}):
        a = [r for r in restricted if r["levels"].get("religion") == level]
        b = [r for r in matched if r["levels"].get("religion") == level]
        if len(a) < 20 or len(b) < 20:
            continue
        per_level[level] = paired_difference(a, b, rng, max(args.n_boot // 5, 1000))
    # Retention by religion WITHIN the restricted basis. This is what separates the two
    # stories: if the spread survives here, the selection is within-dimension, and if it
    # collapses, cell_attrition's religion flag was dimension coverage wearing a level
    # label.
    ret = {}
    mkeys = {(r["profile_key"], r["item"]) for r in matched}
    for level in sorted({r["levels"].get("religion") for r in restricted
                         if "religion" in r["levels"]}):
        a = [r for r in restricted if r["levels"].get("religion") == level]
        kept = sum((r["profile_key"], r["item"]) in mkeys for r in a)
        ret[level] = {"kept": kept, "total": len(a),
                      "retention": kept / max(len(a), 1)}
    rv = [v["retention"] for v in ret.values()]
    item4["retention_by_religion_within_restricted"] = {
        "by_level": ret, "spread": float(max(rv) - min(rv)) if rv else None,
        "_what": ("retention through matching, restricted to the dimensions the human "
                  "benchmark covers. cell_attrition.json reports a spread of 0.202 over "
                  "all six dimensions; this is the same quantity with dimension coverage "
                  "removed")}
    print("    retention by religion WITHIN the restricted basis "
          f"(spread {item4['retention_by_religion_within_restricted']['spread']:.4f} "
          f"against cell_attrition's 0.2024 over all six dimensions):")
    for lv, v in ret.items():
        print(f"      {lv:<11} {v['kept']:>4}/{v['total']:<4} "
              f"{v['retention']:.3f}")
    item4["per_religion_level"] = per_level
    item4["_per_level_no_threshold"] = (
        "six comparisons at the MDEs the stratified-gap artefact measured at 0.37-1.32, "
        "so a level moving is close to guaranteed by width alone and is not a finding")
    print("    per religion level, RESTRICTED minus MATCHED (no threshold):")
    for lv, d in per_level.items():
        print(f"      {lv:<11} {d['point']:+.4f} "
              f"[{d['ci'][0]:+.4f}, {d['ci'][1]:+.4f}]  mde {d['mde']:.4f}")

    out = {
        "_preregistered": ("docs/PILOT.md, 'is the selection confined to the human "
                           "side, and does the Kish gate move the answer?' "
                           "(2026-10-06)"),
        "_prompted_by": ("docs/reviews/2026-10-06-reviewer-answers.md, answer 4; "
                         "Phase B items 4 and 5"),
        "_arm": slug, "_arm_label": label, "_cells": CELLS[args.arm],
        "_run_basis": bases_for("results/gen", [slug]),
        "_committed_gate": COMMITTED_GATE, "_gates_swept": list(GATES),
        "_reproduces_committed": {"model_fits": len(want_m),
                                  "human_fits": len(want_h)},
        "item4_model_side_selection": item4,
    }

    # ---- item 5: the Kish gate sweep ------------------------------------
    if not args.skip_sweep:
        print(f"\n  ITEM 5, the Kish gate sweep over {list(GATES)}")
        sweep = {}
        for gate in GATES:
            h = (human if gate == COMMITTED_GATE
                 else human_rows(cfg, gate, cgate, dims=pilot_dims))
            keys = {k for k in h if k in {(canon(r["profile_key"]), r["item"])
                                          for r in rows}}
            mrows = [r for r in rows
                     if (canon(r["profile_key"]), r["item"]) in keys]
            if len(mrows) < 100:
                sweep[str(gate)] = {"n_human_cells": len(h),
                                    "n_matched_cells": len(mrows),
                                    "_skipped": "fewer than 100 matched cells"}
                continue
            hrows = [{"stem": r["stem"],
                      "budget": h[(canon(r["profile_key"]), r["item"])]["budget"]}
                     for r in mrows]
            mb = summarise(mrows, rng, args.n_boot)
            hb = summarise(hrows, rng, args.n_boot)
            gap = paired_difference(hrows, mrows, rng, args.n_boot)
            sweep[str(gate)] = {
                "n_human_cells": len(h), "n_matched_cells": len(mrows),
                "model_budget": mb, "human_budget": hb,
                "gap_human_minus_model": gap,
                "median_n_eff": float(np.median(
                    [h[(canon(r["profile_key"]), r["item"])]["n_eff"]
                     for r in mrows]))}
            print(f"    gate {gate:>3}  human cells {len(h):>5,}  matched "
                  f"{len(mrows):>5,}  median n_eff "
                  f"{sweep[str(gate)]['median_n_eff']:>7.1f}  model "
                  f"{mb['point']:+.4f}  human {hb['point']:+.4f}  gap "
                  f"{gap['point']:+.4f} [{gap['ci'][0]:+.4f}, {gap['ci'][1]:+.4f}]")

        live = [g for g in GATES if "gap_human_minus_model" in sweep[str(g)]]
        gaps = [sweep[str(g)]["gap_human_minus_model"]["point"] for g in live]
        committed_mde = sweep[str(COMMITTED_GATE)]["gap_human_minus_model"]["mde"]
        d = gaps[-1] - gaps[0] if len(gaps) > 1 else 0.0
        steps = list(zip(gaps[:-1], gaps[1:], strict=True))
        monotone = bool(len(gaps) > 2 and (all(y >= x for x, y in steps)
                                           or all(y <= x for x, y in steps)))
        trends = bool(abs(d) > committed_mde and monotone)
        out["item5_kish_gate_sweep"] = {
            "by_gate": sweep, "gates_live": list(live), "gaps": gaps,
            "end_to_end_change": d, "committed_gap_mde": committed_mde,
            "monotone": monotone,
            "verdict": "GATE LOAD-BEARING" if trends else "GATE NOT LOAD-BEARING",
            "_verdict_rule": ("monotone across the swept values AND an end-to-end "
                              "change exceeding the committed gap's own MDE. "
                              "Monotonicity as well as magnitude, because six noisy "
                              "points will differ end to end by something"),
            "_mechanical_prediction": (
                "a looser gate admits smaller human cells, whose multinomial noise "
                "attenuates the human budget toward zero and SHRINKS the gap. A trend "
                "in that direction is attenuation, not a finding; the other direction "
                "would be much harder to explain")}
        print(f"    end to end {d:+.4f} against the committed gap's MDE "
              f"{committed_mde:.4f}, monotone {monotone}"
              f" -> {out['item5_kish_gate_sweep']['verdict']}")

    if out_path.exists():
        print(f"\n  REFUSING to overwrite {out_path} -- results are append-only")
        return 1
    out_path.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
