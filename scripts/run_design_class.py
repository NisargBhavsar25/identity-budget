#!/usr/bin/env python
"""Could a design with SINGLE-RUN tracers have detected beta = -0.5?

Run:  python scripts/run_design_class.py          (no tokens, CPU only)

Pre-registered in docs/PILOT.md, "PRE-REGISTERED: the response to the outside
review" (2026-09-25), section B, committed before this file existed.

WHY THIS EXISTS

An outside review put the decisive objection: a negative estimability result is
publishable on its own only if the limitation is INHERENT TO DESIGNS OF THIS
FORM, not to our pilot. "Our pilot was underpowered" is not a finding.

docs/RENNARD_FOLLOWUP.md records, verified from their source at commit fdca6cb,
that THEIR TRACERS ARE SINGLE-RUN: `build_llm_index` keeps one run per profile
rather than a mean, and their four stochastic runs exist only on wave W26. Item
5 used FOUR-run tracers and found 0 of 6 arms could detect beta = -0.5. A
single-run tracer carries four times the noise variance of a four-run mean, so
the same analysis at their configuration is the comparison that decides whether
the finding is about us or about the design.

TWO ROUTES, BOTH REPORTED

1. EMPIRICAL REPLAY. Item 5's own `plant` machinery on the IDENTICAL cell set
   and the IDENTICAL planted truth, varying only how many depth-1 runs the
   SIMULATED tracer averages: four, as our design does, against one, as theirs
   does.

   The first version of this did it the other way round -- it rebuilt the
   observed tracers from run 0 and left `simulate_cell` averaging four noise
   draws. That made the planted TRUTH noisier without changing the noise it was
   measured against, so single-run tracers came out MORE detectable than
   four-run ones in all six arms, which cannot happen. Two further defects rode
   along: the collinearity gate is noise-dependent, so the two configurations
   were scored on different cell sets (1,752 against 1,951 for Gemma C), and
   `shrink_factors()` is a four-run quantity that would have under-shrunk a
   single-run tracer. Holding the cells and the truth fixed removes all three.

2. THE SNR THRESHOLD. Item 5's clean like-for-like sweep maps tracer SNR to the
   separation between beta = 0 and beta = -0.5 on identical geometry. Run it on
   a fine grid to find the SNR at which separation crosses the 0.10 gate, then
   place each arm's measured SNR at R = 4 and at R = 1 against it. This is what
   lets the result be stated as a THRESHOLD -- "a design of this form needs SNR
   >= X; single-run tracers on this instrument give Y" -- rather than as an
   assertion about anyone's paper.

THE LIMIT, PRE-REGISTERED WITH THE READING RATHER THAN DISCOVERED AFTER IT

This is OUR noise regime, not theirs. It does NOT establish their SNR, and the
paper must say so in the same sentence that states the finding. Their models,
instrument and language differ, and we already told them in writing that the
magnitude cannot be predicted from our numbers. Transferring it needs their
data, which is the open question already with Rennard.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from run_collapse_floor import observed_rows, stem_boot
from run_decomposition import arm_cells, load_human
from run_endpoints import ARMS, build
from run_estimability import (
    MIN_CELLS,
    SEPARATION_REQUIRED,
    plant,
    shrink_factors,
    zero_signal_singles,
)
from run_snr_corrected import per_option_var
from run_zero_signal import cell_table, stem_map

from idcollapse.collapse_floor import (
    gaussian_pool,
    mean_zero_basis,
    opposition,
    simulate_cell,
)
from idcollapse.provenance import bases_for

CONFIG = pathlib.Path("configs/pilot.yaml")
QUESTION_SET = pathlib.Path("results/pilot/question_set.json")
OUT = pathlib.Path("results/pilot/design_class.json")

SNR_GRID = (0.4, 0.6, 0.8, 1.0, 1.27, 1.6, 2.0, 2.5, 3.0, 4.0, 5.0)
N_DRAWS = 40


def depth_runs(slug: str, depth: int) -> int:
    """How many runs this arm's means at `depth` actually average.

    Max over cells, as run_depth2_snr's `r_tracer` does: a cell short a run by a
    parse failure must not drag the arm's whole noise scale down.
    """
    import collections

    from run_endpoints import load

    counts: collections.Counter = collections.Counter()
    for r in load(slug):
        if r["depth"] == depth and r["parse_ok"]:
            key = r["item"] if depth == 0 else (r["profile_key"], r["item"])
            counts[key] += 1
    return max(counts.values()) if counts else 4


def tracer_snr(slug: str, r_group: int, r_pop: int) -> dict:
    """||s_true|| / sqrt(var_group/R1 + var_pop/R0), per K.

    run_snr_corrected.py's construction with the run counts made explicit, so
    the four-run and one-run numbers are the SAME quantity at two R values and
    not two differently-built statistics. The signal is estimated once, at the
    full run count, because it does not depend on how many runs the tracer
    averages -- only the noise term does.
    """
    import collections

    from run_endpoints import load

    recs = [r for r in load(slug) if r["parse_ok"]]
    d1: dict = collections.defaultdict(dict)
    d0: dict = collections.defaultdict(dict)
    for r in recs:
        c = np.array(r["counts"], float)
        if c.sum() <= 0:
            continue
        if r["depth"] == 1:
            d1[(r["profile_key"], r["item"])][r["run"]] = c / c.sum()
        elif r["depth"] == 0:
            d0[r["item"]][r["run"]] = c / c.sum()

    pv = {i: (per_option_var(v), len(v)) for i, v in d0.items() if len(v) >= 2}
    pm = {i: np.mean([v[j] for j in sorted(v)], axis=0) for i, v in d0.items()
          if len(v) >= 2}

    by_k: dict = collections.defaultdict(lambda: {"sig": [], "noise": []})
    for (_pkey, item), runs in d1.items():
        if len(runs) < 2 or item not in pm:
            continue
        g = np.mean([runs[j] for j in sorted(runs)], axis=0)
        if len(g) != len(pm[item]):
            continue
        vg, vp = per_option_var(runs), pv[item][0]
        s = g - pm[item]
        # unbiased squared signal at the FULL run count, then the noise this
        # design's tracer would actually carry at (r_group, r_pop)
        true_sq = float(s @ s - (vg / len(runs)).sum() - (vp / pv[item][1]).sum())
        noise = float((vg / r_group).sum() + (vp / r_pop).sum())
        by_k[len(g)]["sig"].append(true_sq)
        by_k[len(g)]["noise"].append(noise)

    out = {}
    for k, v in by_k.items():
        sig = max(float(np.mean(v["sig"])), 0.0)
        noise = float(np.mean(v["noise"]))
        out[k] = float(np.sqrt(sig) / np.sqrt(noise)) if noise > 0 else float("nan")
    return out


def separation_at_snr(snr: float, gate: float, rng) -> dict:
    """Item 5's clean like-for-like case at one SNR: beta=0 versus beta=-0.5.

    Identical synthetic geometry (cos = +0.7) for both, so the difference is
    the planted subtraction and not a change of basis.
    """
    k, npool = 5, 4000
    pn = 2.0 / snr
    p1 = gaussian_pool(k, npool, pn, rng)
    p2 = gaussian_pool(k, npool, pn, rng)
    row = {}
    for beta in (0.0, -0.5):
        acc = []
        for _ in range(300):
            u, v = mean_zero_basis(k, 0.7, rng)
            a, b, ok = simulate_cell(u, v, 1.0, beta, p1, p2, rng,
                                     n_draws=200, gate=gate)
            acc += list(opposition(a[ok], b[ok]))
        row[beta] = float(np.mean(acc))
    return {"snr": snr, "null": row[0.0], "minus_half": row[-0.5],
            "separation": row[-0.5] - row[0.0]}


def main() -> int:
    ap = argparse.ArgumentParser()
    # Results are append-only, and this run re-reads a CALIBRATION that moved:
    # the figures it produces supersede committed ones rather than replacing
    # them in place. See docs/PILOT.md, "PRE-REGISTERED: item 5 and the design
    # class on the refreshed calibration".
    ap.add_argument("--out", default=None,
                    help="write elsewhere; the committed path is the default")
    ap.add_argument("--shrink", default=None,
                    help="calibration to take shrink factors from. Default is "
                         "the refreshed file, whose run basis is checked "
                         "against the generations. Pass the superseded "
                         "2026-09-17 file to reproduce the figures it gave -- "
                         "a pre-registered voiding condition is that every "
                         "figure reproduces its stale counterpart.")
    args = ap.parse_args()
    out_path = pathlib.Path(args.out) if args.out else OUT
    if out_path.exists():
        print(f"REFUSING to overwrite {out_path} (results are append-only). "
              f"Pass --out to write elsewhere.", file=sys.stderr)
        return 1
    cfg = yaml.safe_load(CONFIG.read_text())
    gate = float(cfg["analysis"]["collinearity_gate"])
    qs = json.loads(QUESTION_SET.read_text())
    k_of = {e["var"]: e["k"] for e in qs["items"]}
    stem_of = stem_map()
    h1, h2 = load_human(cfg)
    shrinks = shrink_factors(args.shrink)

    out: dict = {
        "_preregistered": ("docs/PILOT.md, 'PRE-REGISTERED: the response to "
                           "the outside review' (2026-09-25), section B"),
        "_question": ("could a design with SINGLE-RUN tracers detect "
                      "beta = -0.5, at the noise level measured on THIS "
                      "instrument?"),
        "_limit": ("OUR noise regime, not theirs. This does not establish the "
                   "original's SNR; transferring it needs their data. State "
                   "this in the same sentence as the finding."),
        "_their_configuration": ("build_llm_index keeps a single run per "
                                 "profile; verified from their source at "
                                 "fdca6cb, see docs/RENNARD_FOLLOWUP.md"),
        "separation_gate": SEPARATION_REQUIRED,
        # WHAT THIS FILE WAS COMPUTED ON. `snr_actual` and the empirical replay
        # both read the generations, so this artefact goes stale the moment any
        # arm is bought -- and it is READ, by build_paper_numbers for
        # \ArmsAboveThreshold and by run_ceiling_check. The first version
        # carried no basis, so scripts/check_run_basis.py could not see it, and
        # it published 2 arms above the threshold for three days after Mistral
        # C's depth-1 went from 4 repeats to 68 and the true count became 3.
        "_run_basis": bases_for("results/gen", [s for s, _f, _a in ARMS]),
    }

    # ---- route 2 first: the threshold the arms are placed against ---------
    print("=" * 100)
    print("THE SNR THRESHOLD: at what tracer SNR does beta = -0.5 become")
    print(f"  separable from beta = 0 by the required {SEPARATION_REQUIRED}?")
    print("  Identical synthetic geometry at every SNR, so only noise moves.")
    print("-" * 100)
    print(f"{'SNR':>6} {'beta=0':>9} {'beta=-0.5':>10} {'separation':>11}")
    crng = np.random.default_rng(cfg["seed"] + 77)
    curve = [separation_at_snr(s, gate, crng) for s in SNR_GRID]
    for c in curve:
        flag = "  <- clears the gate" if c["separation"] >= SEPARATION_REQUIRED else ""
        print(f"{c['snr']:>6.2f} {c['null']:>9.4f} {c['minus_half']:>10.4f} "
              f"{c['separation']:>+11.4f}{flag}")
    cleared = [c["snr"] for c in curve if c["separation"] >= SEPARATION_REQUIRED]
    threshold = min(cleared) if cleared else None
    out["snr_curve"] = curve
    out["snr_threshold_for_separation"] = threshold
    print(f"\n  Smallest SNR on the grid that clears {SEPARATION_REQUIRED}: "
          f"{threshold if threshold else 'none up to ' + str(max(SNR_GRID))}")

    # ---- measured tracer SNR at both configurations -----------------------
    print("\n" + "=" * 100)
    print("MEASURED TRACER SNR, ours (R=4) against the original's (R=1)")
    print("  Same construction, same signal estimate; only the run counts in")
    print("  the noise term change. A single run carries 4x the group-term")
    print("  variance of a four-run mean.")
    print("-" * 100)
    print(f"{'arm':<26} {'K':>3} {'SNR R=4':>9} {'SNR R=1':>9} "
          f"{'both below threshold':>21}")
    snr_rows: dict = {}
    for slug, fam, arm in ARMS:
        four = tracer_snr(slug, 4, 4)
        one = tracer_snr(slug, 1, 1)
        # AND AT THE RUN COUNTS THIS ARM ACTUALLY HAS.
        #
        # `snr_4run` and `snr_1run` are counterfactual DESIGNS -- both pin the
        # population term at the same count as the group term, which is what
        # makes the four-versus-one comparison mean anything. Neither is this
        # arm's own SNR once the depth-0 baseline went to 24 runs and the two
        # reported arms' depth-1 to 24. Without this row the paper compares a
        # counterfactual design's SNR with a threshold and never states the
        # SNR it actually has, which turns out to be the more damaging number.
        rg, rp = depth_runs(slug, 1), depth_runs(slug, 0)
        actual = tracer_snr(slug, rg, rp)
        snr_rows[slug] = {"family": fam, "arm": arm,
                          "snr_4run": {str(k): v for k, v in sorted(four.items())},
                          "snr_1run": {str(k): v for k, v in sorted(one.items())},
                          "snr_actual": {str(k): v for k, v in sorted(actual.items())},
                          "actual_runs": {"depth1": rg, "depth0": rp}}
        for k in sorted(four):
            below = (threshold is None
                     or (four[k] < threshold and one[k] < threshold))
            print(f"{fam + ' ' + arm:<26} {k:>3} {four[k]:>9.3f} "
                  f"{one[k]:>9.3f} {str(below):>21}")
    out["tracer_snr"] = snr_rows

    # ---- route 1: the empirical replay ------------------------------------
    print("\n" + "=" * 100)
    print("EMPIRICAL REPLAY: item 5's contest at FOUR-run and ONE-run tracers")
    print("  Same cells, same measured noise pools, same planting machinery.")
    print("-" * 100)
    print(f"{'arm':<26} {'cells':>6} {'config':>8} {'beta=0':>9} "
          f"{'beta=-0.5':>10} {'separation':>11}  verdict")
    replay: dict = {}
    for slug, fam, arm in ARMS:
        _p, _s, _pr, d1 = build(slug, noise_depths=(1,))
        _p2, _s2, _pr2, d2 = build(slug, noise_depths=(2,))
        zero = zero_signal_singles(slug)
        entry: dict = {"family": fam, "arm": arm, "configs": {}}

        # ONE cell set and ONE planted truth for both configurations. The
        # tracers are the four-run means throughout, because they are the best
        # estimate of the true tracer direction available; what changes between
        # configurations is only the noise a design of that form would carry.
        cells = arm_cells(slug, k_of, stem_of, h1, h2)
        rows = [r for r in observed_rows(cells, gate) if r["k"] >= 4]

        def has_signal(r):
            a, b = r["profile_key"].split("|")
            return not (zero.get((a, r["item"]), False)
                        or zero.get((b, r["item"]), False))

        kept = [r for r in rows if has_signal(r)]
        if len(kept) < MIN_CELLS:
            print(f"{fam + ' ' + arm:<26} {len(kept):>6}  too few cells -- skipped")
            continue

        for name, n_runs in (("4-run", 4), ("1-run", 1)):
            got = {}
            for beta in (0.0, -0.5):
                per = plant(kept, d1, d2, np.random.default_rng(cfg["seed"]),
                            gate, beta, "observed", shrinks.get(slug, {}),
                            n_draws=N_DRAWS, tracer_runs=n_runs)
                if not per:
                    continue
                boot = stem_boot([x["stem"] for x in per],
                                 [x["opp"] for x in per],
                                 np.random.default_rng(cfg["seed"] + 5))
                if boot is None:
                    continue
                got[beta] = {"mean": boot["point"], "ci": boot["ci"],
                             "se": boot["se"], "mde": boot["mde"],
                             "n_stems": boot["n_stems"]}
            if 0.0 not in got or -0.5 not in got:
                continue
            sep = got[-0.5]["mean"] - got[0.0]["mean"]
            detect = sep >= SEPARATION_REQUIRED
            entry["configs"][name] = {
                "n_cells": len(kept), "beta_0": got[0.0],
                "beta_minus_half": got[-0.5], "separation": sep,
                "detectable": bool(detect)}
            print(f"{fam + ' ' + arm:<26} {len(kept):>6} {name:>8} "
                  f"{got[0.0]['mean']:>9.4f} {got[-0.5]['mean']:>10.4f} "
                  f"{sep:>+11.4f}  "
                  f"{'DETECTABLE' if detect else 'not detectable'}")
        replay[slug] = entry
    out["empirical_replay"] = replay

    # ---- the pre-registered reading ---------------------------------------
    def any_detect(config):
        return [s for s, e in replay.items()
                if e["configs"].get(config, {}).get("detectable")]

    det4, det1 = any_detect("4-run"), any_detect("1-run")
    worse_or_equal = all(
        e["configs"]["1-run"]["separation"] <= e["configs"]["4-run"]["separation"]
        for e in replay.values()
        if "1-run" in e["configs"] and "4-run" in e["configs"])
    if not det1 and worse_or_equal:
        verdict = ("DESIGN-CLASS RESULT -- at the noise level measured on this "
                   "instrument, a design with single-run tracers cannot detect "
                   "the effect it reports, and it is no better than our own "
                   "four-run configuration in any arm")
    elif det1:
        verdict = ("NOT A DESIGN-CLASS RESULT -- single-run tracers clear the "
                   f"gate in {len(det1)} arm(s), so our configuration is the "
                   "problem rather than the design")
    else:
        verdict = ("MIXED -- single-run tracers clear the gate nowhere, but "
                   "separation is not uniformly at or below the four-run "
                   "value; report per arm and do not generalise")
    out["verdict"] = verdict
    out["arms_detectable_4run"] = det4
    out["arms_detectable_1run"] = det1

    print("\n" + "=" * 100)
    print("THE PRE-REGISTERED READING")
    print("=" * 100)
    print(f"  arms where beta = -0.5 is detectable, 4-run tracers: "
          f"{len(det4)} of {len(replay)}")
    print(f"  arms where beta = -0.5 is detectable, 1-run tracers: "
          f"{len(det1)} of {len(replay)}")
    print(f"\n  -> {verdict}")
    print("\n  LIMIT, pre-registered with the reading: this is OUR noise")
    print("  regime. It does not establish the original's SNR, and the paper")
    print("  must say so in the same sentence that states the finding.")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
