#!/usr/bin/env python
"""Did the depth-2 repeats make claim 2 estimable? Gemma C only.

Run:  python scripts/run_depth2_snr.py            (no tokens, CPU only)

Pre-registered in docs/PILOT.md, "PRE-REGISTERED: the response to the outside
review" (2026-09-25), section A, committed at 0a689a3 before the runs existed.

WHAT CHANGED UNDER THIS ARM

Depth 2 went from ONE generation per cell to FOUR. Depth 1 was already at 24
runs from the convergence purchase. So the realised pair vector is now a 4-run
mean and its noise variance is a quarter of what every previous analysis
carried, which is the only thing that ever bound claim 2.

THE PRE-REGISTERED READING, quoted so the verdict cannot drift

  ESTIMABLE      achieved pair SNR >= 1.5 AND item 5's subtraction separation
                 clears its 0.10 gate when replayed at the achieved SNR
  NOT ESTIMABLE  either fails. Claim 2 stays suspended and is not quoted
  partial        pair SNR >= 1.5 but separation below 0.10: report the budget
                 with its CI and state that the subtraction contrast is still
                 not estimable

Dominant-share statistics stay SUSPENDED regardless of what this returns: this
purchase targeted pair SNR, not the tracer SNR 5 at which mis-selection falls
to ~6%.

ONE ARM. Item 6 costed all six to this target at 126 GPU-hours. Nothing here
says anything about the other five.
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from run_collapse_floor import stem_boot
from run_convergence import rule8_retention
from run_decomposition import load_human
from run_design_class import separation_at_snr
from run_endpoints import build, load
from run_estimability import MIN_CELLS, plant, shrink_factors, zero_signal_singles
from run_snr_corrected import per_option_var
from run_zero_signal import stem_map

from idcollapse.audit import audit_filter, report_all
from idcollapse.geometry import decompose_with_residual

CONFIG = pathlib.Path("configs/pilot.yaml")
QUESTION_SET = pathlib.Path("results/pilot/question_set.json")
OUT = pathlib.Path("results/pilot/depth2_snr.json")
CELLS = pathlib.Path("results/pilot/depth2_budget_cells.csv")

# The arms this script can be pointed at. The primary arm is the default and
# its committed result predates the flag. Everything else about the analysis --
# both pre-registered gates, the stopping rule, the estimator -- is identical
# per arm by construction, which is the point: an arm is compared to the gate,
# never to whichever threshold suits it.
ARMS = {
    "gemma_c": ("google_gemma-2-9b-it", "Gemma C instruct+chat",
                "results/pilot/depth2_snr.json"),
    "gemma_b": ("google_gemma-2-9b-it__completionprompt",
                "Gemma B instruct+base",
                "results/pilot/depth2_snr_gemma_b.json"),
    "mistral_c": ("mistralai_Mistral-7B-Instruct-v0.3",
                  "Mistral C instruct+chat",
                  "results/pilot/depth2_snr_mistral_c.json"),
    "mistral_b": ("mistralai_Mistral-7B-Instruct-v0.3__completionprompt",
                  "Mistral B instruct+base",
                  "results/pilot/depth2_snr_mistral_b.json"),
    # The larger same-family checkpoint, bought 2026-10-24 (docs/PILOT.md,
    # "PRE-REGISTERED: gemma-2-27b-it"). Same gates, same estimator, same
    # stopping rule: the arm is compared to the gate, never to a threshold
    # that suits it.
    "gemma27_c": ("google_gemma-2-27b-it", "Gemma-27B C instruct+chat",
                  "results/pilot/depth2_snr_gemma27_c.json"),
    # Round 6, 2026-10-24 (docs/PILOT.md, the two "PRE-REGISTERED: ... at the
    # gate" blocks): two further instruction-tuned families under the primary
    # arm's prompt style. Registered HERE first, by the standing rule; an arm
    # enters planted_replay.ARMS only once it clears both gates.
    "llama8_c": ("meta-llama_Llama-3.1-8B-Instruct", "Llama-8B C instruct+chat",
                 "results/pilot/depth2_snr_llama8_c.json"),
    "qwen7_c": ("Qwen_Qwen2.5-7B-Instruct", "Qwen-7B C instruct+chat",
                "results/pilot/depth2_snr_qwen7_c.json"),
    # 2026-11-26: the larger checkpoints in the reported families
    # (docs/PILOT.md, block C of the first-review work).
    "qwen32_c": ("Qwen_Qwen2.5-32B-Instruct", "Qwen-32B C instruct+chat",
                 "results/pilot/depth2_snr_qwen32_c.json"),
    "mistral24_c": ("mistralai_Mistral-Small-24B-Instruct-2501",
                    "Mistral-24B C instruct+chat",
                    "results/pilot/depth2_snr_mistral24_c.json"),
    # 2026-11-26: Gemma 2 9B with natural plural profiles, four survey
    # dimensions only (docs/PILOT.md, second-review block H).
    "gemma_nat": ("google_gemma-2-9b-it__naturalprompt",
                  "Gemma C natural phrasing",
                  "results/pilot/depth2_snr_gemma_nat.json"),
}
SLUG = ARMS["gemma_c"][0]
ARM_LABEL = ARMS["gemma_c"][1]
PAIR_SNR_GATE = 1.5
SEPARATION_GATE = 0.10
HUMAN_BUDGET = 1.7012478441939711      # results/pilot/leave3_claims.json
INSERT_ITEMS = ("Q29a", "Q30a", "Q37a")
N_DRAWS = 40


def means_and_vars(slug: str):
    """{depth: {(key, item): (mean_p, per_option_var, n_runs)}}, parsed only."""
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
    out = {}
    for d, cells in by.items():
        out[d] = {}
        for key, runs in cells.items():
            if len(runs) < 2:
                continue
            arr = [runs[i] for i in sorted(runs)]
            out[d][key] = (np.mean(arr, axis=0), per_option_var(runs), len(runs))
    return out


def snr(cells: dict, pop: dict, r_override: int | None = None) -> dict:
    """||s_true|| / sqrt(var_group/R + var_pop/R0), pooled over cells.

    `r_override` changes ONLY THE NOISE TERM. The signal is always estimated at
    the run count the data actually has, because the true steering does not
    depend on how many runs were bought -- only the precision of the estimate
    does. Letting r_override move the signal too would charge one-run noise
    against a signal that had been degraded to match, and the counterfactual
    "what SNR did this design have before the purchase" would understate
    itself twice. `tests/test_depth2_snr.py` pins the consequence: four runs
    instead of one buys exactly a factor of two.
    """
    sig, noi = [], []
    for (_k, item), (g, vg, rg) in cells.items():
        if item not in pop:
            continue
        pm, vp, rp = pop[item]
        if len(g) != len(pm):
            continue
        s = g - pm
        true_sq = float(s @ s) - float((vg / rg).sum() + (vp / rp).sum())
        r = rg if r_override is None else r_override
        v = float((vg / r).sum() + (vp / rp).sum())
        sig.append(true_sq)
        noi.append(v)
    if not sig:
        return {"snr": float("nan"), "n_cells": 0}
    mean_sig = max(float(np.mean(sig)), 0.0)
    mean_noi = float(np.mean(noi))
    return {"snr": float(np.sqrt(mean_sig) / np.sqrt(mean_noi)),
            "unbiased_signal_l2": float(np.sqrt(mean_sig)),
            "noise_l2": float(np.sqrt(mean_noi)),
            "n_cells": len(sig),
            "frac_negative": float(np.mean([x < 0 for x in sig]))}


def headline_note(rule8: dict) -> str:
    """Why the headline budget is read off the unfiltered cells, DERIVED.

    This was a hardcoded string naming "four dimensions including religion" until
    2026-10-06, by which point the arm it was written for flagged FIVE. The paper
    reads the count from `flagged` and so said five, while this field -- the one
    string whose only job is to explain the choice -- said four. Same shape as the
    cost model's hardcoded `_basis`, found the same day: a provenance string that
    cannot notice the data moving underneath it.
    """
    flagged = sorted(rule8.get("flagged", []))
    tested = len(rule8.get("permutation_p", {}))
    note = (f"UNFILTERED, all K>=4 -- the signal filter selects beyond chance on "
            f"{len(flagged)} of {tested} dimensions")
    return note + (f" ({', '.join(flagged)})" if flagged else "")


def leave3_gate(full: dict, l3: dict) -> dict:
    """The leave-3-out gate already pre-registered in PILOT.md, applied to one
    quantity. Both conditions are required for the defect to be a caveat:

    1. the leave-3-out point estimate lies INSIDE the full-set 95% CI; and
    2. the change is SMALLER than the full-set MDE (2.80 x SE).

    Neither condition is invented here -- this is the rule stated in
    "THE LEAVE-3-OUT GATE" (2026-09-23), applied to a statistic it did not yet
    cover. `stem_boot` returns point/ci/se/mde, so both conditions read off the
    full-set bootstrap that is already computed.
    """
    change = float(l3["point"] - full["point"])
    inside = bool(full["ci"][0] <= l3["point"] <= full["ci"][1])
    smaller = bool(abs(change) < full["mde"])
    return {"full": full["point"], "leave_3_out": l3["point"],
            "change": change, "full_ci": full["ci"], "full_mde": full["mde"],
            "inside_full_ci": inside, "change_below_mde": smaller,
            "verdict": "CAVEAT" if (inside and smaller) else "MATERIAL"}


def main() -> int:
    global OUT, CELLS, SLUG, ARM_LABEL
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=sorted(ARMS), default="gemma_c",
                    help="which arm to evaluate against the pre-registered "
                         "gates; every threshold is identical per arm")
    # Results files are append-only. The committed depth2_snr.json predates the
    # leave-3-out variant, so the re-run writes a new file and reproducing the
    # committed numbers inside it is the check that nothing else moved.
    ap.add_argument("--out", default=None,
                    help="write elsewhere; the committed path is the default")
    args = ap.parse_args()
    SLUG, ARM_LABEL, default_out = ARMS[args.arm]
    OUT = pathlib.Path(args.out or default_out)
    # BOTH artefacts are named here, and BOTH are checked before any work.
    #
    # This run writes two files: the JSON summary and the per-cell CSV the
    # published gap is recomputable from. The CSV used to be a hardcoded path
    # written mid-analysis, while the append-only guard sat at the END of
    # main() and covered only the JSON. Two consequences, both realised on
    # 2026-09-28 when the arms were re-evaluated against the 24-run
    # population baseline:
    #
    #   - re-running "to a new path" as --out invites still destroyed the
    #     committed 1,290-row depth2_budget_cells.csv, twice;
    #   - and a run the guard went on to REFUSE had already destroyed it,
    #     because the CSV write happens hundreds of lines earlier. A guard
    #     that fires after the write is not a guard.
    #
    # The CSV name now follows --out, so each arm and variant gets its own,
    # and both paths are refused up front. NOTE: the committed
    # depth2_budget_cells.csv was written by the leave-3-out run, which under
    # this rule would name it depth2_budget_cells_leave3.csv. Its name is
    # kept because tests, the paper build and PILOT.md all cite it.
    CELLS = OUT.with_name(
        OUT.name.replace("depth2_snr", "depth2_budget_cells")
        .removesuffix(".json") + ".csv")
    for path in (OUT, CELLS):
        if path.exists():
            print(f"REFUSING to overwrite {path} (results are append-only). "
                  f"Pass --out to write elsewhere.", file=sys.stderr)
            return 1

    cfg = yaml.safe_load(CONFIG.read_text())
    gate = float(cfg["analysis"]["collinearity_gate"])
    qs = json.loads(QUESTION_SET.read_text())
    k_of = {e["var"]: e["k"] for e in qs["items"]}
    stem_of = stem_map()

    m = means_and_vars(SLUG)
    pop = {item: v for (_k, item), v in m[0].items()}
    d1cells, d2cells = m[1], m[2]
    runs_d2 = sorted({v[2] for v in d2cells.values()})

    print("=" * 100)
    print(f"DEPTH-2 SNR AFTER THE PURCHASE -- {ARM_LABEL} ({SLUG})")
    print(f"  depth-0 runs {sorted({v[2] for v in m[0].values()})}  "
          f"depth-1 runs {sorted({v[2] for v in d1cells.values()})}  "
          f"depth-2 runs {runs_d2}")
    print("=" * 100)

    tracer = snr(d1cells, pop)
    pair_now = snr(d2cells, pop)
    pair_before = snr(d2cells, pop, r_override=1)
    print(f"{'quantity':<34} {'cells':>7} {'signal':>9} {'noise':>9} {'SNR':>7}")
    # THE RUN COUNT IN THE LABEL IS READ, NOT WRITTEN. The label said "4" as a
    # fixed string from the day the primary arm was bought to four, and printed
    # "4" over the 27B arm's two-run figure on 2026-10-24. The number under it
    # was right; the label was not.
    r_now = max(runs_d2)
    for name, e in (("tracer SNR (depth-1, all runs)", tracer),
                    ("pair SNR, 1 depth-2 run (before)", pair_before),
                    (f"pair SNR, {r_now} depth-2 runs (now)", pair_now)):
        print(f"{name:<34} {e['n_cells']:>7,} "
              f"{e['unbiased_signal_l2']:>9.5f} {e['noise_l2']:>9.5f} "
              f"{e['snr']:>7.3f}")

    achieved = pair_now["snr"]
    print(f"\n  pair SNR gate {PAIR_SNR_GATE}: "
          f"{'MET' if achieved >= PAIR_SNR_GATE else 'NOT MET'} "
          f"({achieved:.3f})")

    # ---- the separation replay at the achieved configuration -------------
    print("\n" + "=" * 100)
    print("SEPARATION AT THE ACHIEVED CONFIGURATION")
    print("  Item 5's own planting machinery, same cells, same planted truth.")
    print(f"  The realised pair is now a {r_now}-run MEAN, so its measured noise pool")
    print(f"  is scaled by 1/sqrt({r_now}); the tracers carry their own run count.")
    print("-" * 100)
    _p, _s, _pr, pool1 = build(SLUG, noise_depths=(1,))
    _p2, _s2, _pr2, pool2 = build(SLUG, noise_depths=(2,))
    r_tracer = max(sorted({v[2] for v in d1cells.values()}))
    r_pair = max(runs_d2)
    pool2_scaled = {k: np.asarray(v, float) / np.sqrt(r_pair)
                    for k, v in pool2.items()}

    zero = zero_signal_singles(SLUG)
    rows = []
    for (pkey, item), (pv, _vv, _rv) in d2cells.items():
        parts = pkey.split("|")
        if len(parts) != 2 or item not in pop:
            continue
        k = k_of.get(item)
        if k is None or len(pv) != k:
            continue
        a = d1cells.get((parts[0], item))
        b = d1cells.get((parts[1], item))
        if a is None or b is None:
            continue
        pm = pop[item][0]
        u, v = a[0] - pm, b[0] - pm
        got = decompose_with_residual(pv - pm, u, v, gate)
        if got is None:
            continue
        al, be = got[0], got[1]
        rows.append({"stem": stem_of.get(item, item), "k": k, "item": item,
                     "profile_key": pkey, "u": u, "v": v,
                     "alpha": al, "beta": be,
                     "alpha_dom": float(al if abs(al) >= abs(be) else be),
                     "dom_is_u": bool(abs(al) >= abs(be)),
                     "budget": float(al + be),
                     "opposition": float(al * be < 0)})

    def has_signal(r):
        a, b = r["profile_key"].split("|")
        return not (zero.get((a, r["item"]), False)
                    or zero.get((b, r["item"]), False))

    rows4 = [r for r in rows if r["k"] >= 4]
    kept = [r for r in rows4 if has_signal(r)]
    audits = [audit_filter(f"{SLUG}: both singles have positive corrected energy",
                           [r["profile_key"] for r in rows4],
                           [r["profile_key"] for r in kept])]
    print(f"  identified K>=4 cells {len(rows4):,}; with signal on both singles "
          f"{len(kept):,}")

    sep = None
    if len(kept) >= MIN_CELLS:
        shrink = shrink_factors(slugs=[SLUG]).get(SLUG, {})
        got = {}
        for beta in (0.0, -0.5):
            per = plant(kept, pool1, pool2_scaled,
                        np.random.default_rng(cfg["seed"]), gate, beta,
                        "observed", shrink, n_draws=N_DRAWS,
                        tracer_runs=r_tracer)
            if per:
                b = stem_boot([x["stem"] for x in per], [x["opp"] for x in per],
                              np.random.default_rng(cfg["seed"] + 5))
                got[beta] = b
        if 0.0 in got and -0.5 in got:
            sep = got[-0.5]["point"] - got[0.0]["point"]
            print(f"  beta = 0    {got[0.0]['point']:.4f}  "
                  f"CI [{got[0.0]['ci'][0]:.4f}, {got[0.0]['ci'][1]:.4f}]")
            print(f"  beta = -0.5 {got[-0.5]['point']:.4f}  "
                  f"CI [{got[-0.5]['ci'][0]:.4f}, {got[-0.5]['ci'][1]:.4f}]")
            print(f"  separation  {sep:+.4f}  against the {SEPARATION_GATE} gate"
                  f" -> {'CLEARS' if sep >= SEPARATION_GATE else 'below'}")

    # the idealised curve, for placing the achieved SNR on a threshold
    curve_here = separation_at_snr(max(achieved, 0.01), gate,
                                   np.random.default_rng(cfg["seed"] + 77))

    # ---- the verdict ------------------------------------------------------
    snr_ok = achieved >= PAIR_SNR_GATE
    sep_ok = sep is not None and sep >= SEPARATION_GATE
    if snr_ok and sep_ok:
        verdict = "ESTIMABLE"
    elif snr_ok:
        verdict = ("partial -- pair SNR met, subtraction separation still "
                   "below its gate")
    else:
        verdict = "NOT ESTIMABLE"

    out = {
        "_preregistered": ("docs/PILOT.md, 'PRE-REGISTERED: the response to "
                           "the outside review' (2026-09-25), section A"),
        "_arm": SLUG, "_arm_label": ARM_LABEL,
        "_scope": ("one arm. Item 6 costed all six to this target at 126 "
                   "GPU-hours; nothing here is about the other five."),
        "_dominant_share": ("stays SUSPENDED regardless: this purchase targeted "
                            "pair SNR, not the tracer SNR 5 at which "
                            "mis-selection falls to ~6%"),
        "runs": {"depth0": sorted({v[2] for v in m[0].values()}),
                 "depth1": sorted({v[2] for v in d1cells.values()}),
                 "depth2": runs_d2},
        "tracer_snr": tracer,
        "pair_snr_now": pair_now,
        "pair_snr_at_one_run": pair_before,
        "pair_snr_gate": PAIR_SNR_GATE,
        "separation": sep,
        "separation_gate": SEPARATION_GATE,
        "separation_idealised_at_achieved_snr": curve_here,
        "n_cells_k4": len(rows4), "n_cells_with_signal": len(kept),
        "verdict": verdict,
        "filter_audits": [a.to_dict() for a in audits],
    }

    # ---- rule 8 with a real null, not the fixed 5% guard ------------------
    # The legacy guard fires on any spread above 5 points, and at this n a
    # spread across six education levels moves a great deal by chance. The
    # permutation null is the reading; the raw spread is not interpretable
    # (rule 1). Its generator is seeded here, for the reason item 8 found.
    print("\n" + "=" * 100)
    print("RULE 8 WITH A PERMUTATION NULL: does the signal filter select on a")
    print("  dimension? The filter keeps cells whose BOTH singles have positive")
    print("  corrected energy, and it drops 58% of them.")
    print("-" * 100)
    r8 = rule8_retention([(r["profile_key"], r["item"]) for r in rows4],
                         {(r["profile_key"], r["item"]) for r in kept},
                         int(cfg["seed"]) + 8500)
    for dim in sorted(r8["permutation_p"]):
        rs = r8["retention_by_dimension"][dim]
        pv, se = r8["permutation_p"][dim], r8["permutation_p_mc_se"][dim]
        mark = "  FLAG" if pv < 0.05 else ""
        print(f"  {dim:<16} spread {max(rs.values()) - min(rs.values()):.3f}  "
              f"p = {pv:.4f} +/- {se:.4f}{mark}")
    out["rule8_permutation"] = r8
    if r8["flagged"]:
        print(f"  -> FLAGGED beyond chance: {', '.join(r8['flagged'])}. Every "
              "number below is computed on a\n     dimension-selected sample "
              "and must be reported as such.")
    else:
        print("  -> no dimension beyond chance.")

    # ---- the budget, only where the reading permits it --------------------
    print("\n" + "=" * 100)
    print("THE BUDGET, alpha + beta")
    print("-" * 100)
    if verdict == "NOT ESTIMABLE":
        print("  NOT REPORTED. The pre-registered reading forbids quoting the")
        print("  budget under NOT ESTIMABLE -- in the paper, in an email, or")
        print("  in a talk. Claim 2 stays suspended.")
        out["budget"] = None
    else:
        # THE FILTER COMES OFF for the observed budget, and this is the
        # headline variant. "Both singles have positive corrected energy" is a
        # selection on a NOISY per-cell quantity, and the permutation null above
        # shows it selects beyond chance on religion, education, income and
        # caste -- religion being the dimension this study is about. It is
        # needed where signal is PLANTED, because there is nothing to plant in a
        # cell with none. It is not needed to decompose an observed vector.
        for drop, label, base in (
                ((), "UNFILTERED, all K>=4", rows4),
                ((), "signal-filtered", kept),
                (INSERT_ITEMS, "signal-filtered, leave-3-out", kept)):
            sel = [r for r in base if r["item"] not in drop]
            b = stem_boot([r["stem"] for r in sel], [r["budget"] for r in sel],
                          np.random.default_rng(cfg["seed"] + 11),
                          stat=np.median)
            o = stem_boot([r["stem"] for r in sel],
                          [r["opposition"] for r in sel],
                          np.random.default_rng(cfg["seed"] + 12))
            print(f"  {label:<14} median budget {b['point']:.4f} "
                  f"CI [{b['ci'][0]:.4f}, {b['ci'][1]:.4f}]  "
                  f"opposition {o['point']:.4f}  n={len(sel):,}")
            out.setdefault("budget", {})[label] = {
                "median_budget": b, "opposition": o, "n_cells": len(sel)}
        # DERIVED FROM THE ARTEFACT'S OWN RULE-8 RESULT, not written out. This was
        # the hardcoded string "...selects beyond chance on four dimensions
        # including religion" until 2026-10-06, by which point the arm it was
        # written for flagged FIVE. The paper reads \MistralBRuleEightFlaggedWord
        # from the flagged list and said five while this field said four, in the
        # one string whose job is to explain the choice of headline. Same defect as
        # the cost model's hardcoded _basis, found the same day.
        out["budget"]["_headline"] = headline_note(
            out.get("rule8_permutation", {}))
        print(f"  human median budget, all human cells: {HUMAN_BUDGET:.4f}")
        out["human_budget_all_human_cells"] = HUMAN_BUDGET

        # MATCHED comparison. The human 1.7012 is the median over 2,730 cells
        # built from the THREE pilot dimensions; the model cells here span all
        # fifteen pairings of six. Comparing those two medians directly would
        # be a crossed quantity -- two different cell populations wearing one
        # contrast. This restricts both sides to the cells they share.
        import csv

        hb = {}
        with open("results/pilot/human_contest_cells.csv") as fh:
            for row in csv.DictReader(fh):
                if not row["alpha"] or not row["beta"]:
                    continue
                key = "|".join(sorted(row["profile"].split("|")))
                hb[(key, row["item"])] = (float(row["alpha"])
                                          + float(row["beta"]))
        def matched(base):
            return [(r, hb[("|".join(sorted(r["profile_key"].split("|"))),
                            r["item"])])
                    for r in base
                    if ("|".join(sorted(r["profile_key"].split("|"))),
                        r["item"]) in hb]

        # ---- EXPORT the matched cells, so the headline is recomputable ----
        #
        # Until this existed, the budget gap rested on a bootstrap summary of
        # per-cell values that live only in results/gen/*.jsonl -- which is
        # gitignored, because it holds model generations. So the published
        # number could not be checked by anyone with the repository, including
        # us on a fresh clone.
        #
        # These rows are decomposition COEFFICIENTS per (profile, item) cell.
        # They carry no respondent-level data: the human side is already
        # published at this granularity in human_contest_cells.csv, and the
        # model side is a pair of regression coefficients over a distribution
        # the model emitted, not over anybody's answers.
        cell_rows = []
        for r, h in matched(rows4):
            cell_rows.append({
                "profile_key": r["profile_key"], "item": r["item"],
                "stem": r["stem"], "k": r["k"],
                "model_alpha": r["alpha"], "model_beta": r["beta"],
                "model_budget": r["budget"], "human_budget": h,
                "insert_defect_item": int(r["item"] in INSERT_ITEMS),
                "has_signal_both_singles": int(has_signal(r)),
            })
        cells_path = CELLS
        with cells_path.open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(cell_rows[0]))
            w.writeheader()
            w.writerows(sorted(cell_rows,
                               key=lambda r: (r["profile_key"], r["item"])))
        print(f"\n  wrote {cells_path} ({len(cell_rows):,} matched cells) -- "
              f"the headline is recomputable from this file alone")
        out["matched_cells_export"] = {
            "path": str(cells_path), "n_rows": len(cell_rows),
            "_why": ("the per-cell values behind the headline gap; the "
                     "generation JSONL they derive from is not in the "
                     "repository"),
            "_recompute": ("drop insert_defect_item == 1 for the primary "
                           "column, then the paired median of "
                           "human_budget - model_budget, bootstrapped on stem")}

        out["matched"] = {}
        # The THIRD variant is the one the outside review asked for: the
        # HEADLINE gap recomputed with the three insert-defect items dropped.
        # The two originally here covered the filter, not the defect, and the
        # only leave-3-out in the first version of this file was on the
        # signal-filtered budget -- which is not the headline.
        for mlabel, mbase, mdrop in (("UNFILTERED", rows4, ()),
                                     ("signal-filtered", kept, ()),
                                     ("UNFILTERED, leave-3-out", rows4,
                                      INSERT_ITEMS)):
            pairs = [(r, h) for r, h in matched(mbase)
                     if r["item"] not in mdrop]
            print(f"\n  MATCHED, {mlabel}: {len(pairs):,} cells both sides have")
            if len(pairs) < MIN_CELLS:
                print("  too few shared cells for a matched comparison")
                out["matched"][mlabel] = None
                continue
            stems = [r["stem"] for r, _ in pairs]
            mb = stem_boot(stems, [r["budget"] for r, _ in pairs],
                           np.random.default_rng(cfg["seed"] + 13),
                           stat=np.median)
            hbb = stem_boot(stems, [h for _, h in pairs],
                            np.random.default_rng(cfg["seed"] + 14),
                            stat=np.median)
            gap = stem_boot(stems, [h - r["budget"] for r, h in pairs],
                            np.random.default_rng(cfg["seed"] + 15),
                            stat=np.median)
            print(f"  model  median budget {mb['point']:.4f} "
                  f"CI [{mb['ci'][0]:.4f}, {mb['ci'][1]:.4f}]")
            print(f"  human  median budget {hbb['point']:.4f} "
                  f"CI [{hbb['ci'][0]:.4f}, {hbb['ci'][1]:.4f}]")
            print(f"  GAP, human - model, paired per cell: {gap['point']:+.4f} "
                  f"CI [{gap['ci'][0]:+.4f}, {gap['ci'][1]:+.4f}]  "
                  f"MDE {gap['mde']:.4f}  "
                  f"{'excludes 0' if gap['excludes_zero'] else 'CONTAINS 0'}")
            out["matched"][mlabel] = {
                "n_cells": len(pairs), "model_budget": mb,
                "human_budget": hbb, "gap_human_minus_model": gap,
                "_basis": ("cells present on both sides, keyed (sorted "
                           "profile, item); the human contest covers the "
                           "three pilot dimensions only")}

        # ---- the gate on the headline, all three quantities ---------------
        full, l3 = out["matched"]["UNFILTERED"], out["matched"].get(
            "UNFILTERED, leave-3-out")
        if full and l3:
            gates = {q: leave3_gate(full[q], l3[q])
                     for q in ("gap_human_minus_model", "model_budget",
                               "human_budget")}
            # the gap excluding zero IS a verdict, so it is gated too
            gates["gap_excludes_zero_unchanged"] = {
                "full": full["gap_human_minus_model"]["excludes_zero"],
                "leave_3_out": l3["gap_human_minus_model"]["excludes_zero"],
                "verdict": "CAVEAT" if
                full["gap_human_minus_model"]["excludes_zero"] ==
                l3["gap_human_minus_model"]["excludes_zero"] else "MATERIAL"}
            overall = ("MATERIAL" if any(g["verdict"] == "MATERIAL"
                                         for g in gates.values()) else "CAVEAT")
            out["leave3_gate_on_headline"] = {
                "_rule": ("PILOT.md 'THE LEAVE-3-OUT GATE' (2026-09-23): point "
                          "estimate inside the full-set 95% CI AND change "
                          "below the full-set MDE, both required"),
                "per_quantity": gates, "verdict": overall,
                "consequence": (
                    "CAVEAT -> the three items stay and the defect is recorded "
                    "with every model-side number. MATERIAL -> the three items "
                    "are regenerated with the insert filled, or dropped, under "
                    "their own pre-registration and their own re-run.")}
            print("\n" + "-" * 100)
            print("LEAVE-3-OUT GATE ON THE HEADLINE GAP  (the review asked for "
                  "this; it was missing)")
            print(f"{'quantity':<26} {'full':>9} {'l3':>9} {'change':>9} "
                  f"{'MDE':>8} {'in CI':>6} {'verdict':>9}")
            for q, g in gates.items():
                if "change" not in g:
                    print(f"{q:<26} {str(g['full']):>9} "
                          f"{str(g['leave_3_out']):>9} {'--':>9} {'--':>8} "
                          f"{'--':>6} {g['verdict']:>9}")
                    continue
                print(f"{q:<26} {g['full']:>9.4f} {g['leave_3_out']:>9.4f} "
                      f"{g['change']:>+9.4f} {g['full_mde']:>8.4f} "
                      f"{str(g['inside_full_ci']):>6} {g['verdict']:>9}")
            print(f"  -> {overall}")

    print("\n" + "=" * 100)
    print(f"VERDICT: {verdict}")
    print("=" * 100)
    print("\n" + report_all(audits))

    # The existence check is up at the top now, before anything is written.
    OUT.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
