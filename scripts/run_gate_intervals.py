#!/usr/bin/env python
"""How precisely do we know the two gate statistics? Bootstrap them.

PRE-REGISTERED in docs/PILOT.md, "intervals on the gate statistics" (2026-10-06).
Concern 3 of docs/reviews/2026-10-06-external-review.md.

WHAT WAS MISSING. Both gates are reported as a point against a threshold. Mistral C
fails pair SNR by 0.0029 and is presented as NOT ESTIMABLE; Mistral B passes by 0.095 and
is a reported arm. With no interval on either, the paper cannot say whether those two
decisions are distinguishable, and the result reads as one chosen by where a threshold
happened to fall.

THE GATE DECISION IS NOT RE-MADE HERE. The purchases were sized and stopped against the
point estimate, which is what the 2026-09-25 pre-registration specified. Re-deciding them
against an interval nobody pre-registered would be choosing a decision rule after seeing
the outcome. These intervals are a DISCLOSURE ABOUT PRECISION. An arm whose interval
straddles its gate is reported and labelled borderline; nothing is added to or removed
from the reported set.

Run on all four arms, the two failures included. An interval on an arm we did not report
is the only way to show the gate is a gate and not a story about the arms that cleared it.

Append-only: writes to --out, never mutates an existing artefact.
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

from run_depth2_snr import (ARMS, PAIR_SNR_GATE, QUESTION_SET, SEPARATION_GATE,
                            means_and_vars, stem_map)
from run_endpoints import build
from run_estimability import MIN_CELLS, plant, shrink_factors, zero_signal_singles
from run_mixture_baseline import CONFIG
from run_snr_corrected import per_option_var

from idcollapse.provenance import bases_for
from idcollapse.geometry import decompose_with_residual

# Which committed gate artefact each arm's point estimates must agree with.
GATE = {"gemma_c": "results/pilot/depth2_snr_pop24_cal.json",
        "gemma_b": "results/pilot/depth2_snr_gemma_b_pop24_cal.json",
        "mistral_c": "results/pilot/depth2_snr_mistral_c_tranche2.json",
        "mistral_b": "results/pilot/depth2_snr_mistral_b.json",
        "gemma27_c": "results/pilot/depth2_snr_gemma27_c_r4.json",
        # Round 6 (2026-10-24): stopped after its sizing tranche by the
        # tracer-SNR rule, so its committed reading is the unsuffixed tranche-1
        # file. Intervals on a stopped arm are the disclosure this script exists
        # for: the gate is a gate only if the arms it rejected are shown on it.
        "llama8_c": "results/pilot/depth2_snr_llama8_c.json",
        # Cleared both gates at twelve repeats on 2026-10-24; the committed
        # reading is the final one.
        "qwen7_c": "results/pilot/depth2_snr_qwen7_c_r12.json"}
OUT = {"gemma_c": "results/pilot/gate_intervals.json",
       "gemma_b": "results/pilot/gate_intervals_gemma_b.json",
       "mistral_c": "results/pilot/gate_intervals_mistral_c.json",
       "mistral_b": "results/pilot/gate_intervals_mistral_b.json",
       "gemma27_c": "results/pilot/gate_intervals_gemma27_c.json",
       "llama8_c": "results/pilot/gate_intervals_llama8_c.json",
       "qwen7_c": "results/pilot/gate_intervals_qwen7_c.json"}
N_BOOT = 10000
N_DRAWS = 40


def label(ci, gate):
    """Where an interval sits relative to its gate. Pre-registered three-way."""
    if ci[0] > gate:
        return "CLEARS"
    if ci[1] < gate:
        return "FAILS"
    return "BORDERLINE"


def _stem_boot_pooled(stems, sig, noi, rng, n_boot):
    """Interval for sqrt(mean sig)/sqrt(mean noise), resampling stem clusters.

    The statistic is a ratio of two POOLED means, so it is bootstrapped whole. A
    ratio of two separately bootstrapped intervals would be a different and wrong
    quantity, and the corrected signal is a difference that can go negative per cell
    -- only its mean is floored, exactly as snr() floors it.
    """
    s = np.asarray(stems)
    sig, noi = np.asarray(sig, float), np.asarray(noi, float)
    uniq = np.unique(s)
    idx = {c: np.flatnonzero(s == c) for c in uniq}
    out = []
    for _ in range(n_boot):
        sel = np.concatenate([idx[c] for c in rng.choice(uniq, size=len(uniq),
                                                         replace=True)])
        ms = max(float(sig[sel].mean()), 0.0)
        out.append(float(np.sqrt(ms) / np.sqrt(float(noi[sel].mean()))))
    lo, hi = np.percentile(out, [2.5, 97.5])
    return {"ci": [float(lo), float(hi)], "se": float(np.std(out, ddof=1)),
            "n_stems": int(len(uniq)), "n_boot": n_boot}


def pair_snr_cells(d2, pop):
    """Per-cell (stem_key, corrected signal squared, noise variance) for pair SNR.

    The same arithmetic as run_depth2_snr.snr, kept per cell so it can be resampled.
    Reproducing that function's pooled point estimate is checked below, not assumed.
    """
    keys, sig, noi = [], [], []
    for (pkey, item), (g, vg, rg) in d2.items():
        if item not in pop:
            continue
        pm, vp, rp = pop[item]
        if len(g) != len(pm):
            continue
        s = g - pm
        sig.append(float(s @ s) - float((vg / rg).sum() + (vp / rp).sum()))
        noi.append(float((vg / rg).sum() + (vp / rp).sum()))
        keys.append((pkey, item))
    return keys, sig, noi


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=sorted(ARMS), default="gemma_c")
    ap.add_argument("--out", default=None)
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args()

    slug, arm_label, _d = ARMS[args.arm]
    out_path = pathlib.Path(args.out or OUT[args.arm])
    cfg = yaml.safe_load(CONFIG.read_text())
    gate = float(cfg["analysis"]["collinearity_gate"])
    qs = json.loads(QUESTION_SET.read_text())
    k_of = {e["var"]: e["k"] for e in qs["items"]}
    stem_of = stem_map()
    committed = json.loads(pathlib.Path(GATE[args.arm]).read_text())

    print("=" * 92)
    print(f"GATE INTERVALS -- {arm_label} ({slug})")
    print(f"  pair SNR gate {PAIR_SNR_GATE}   separation gate {SEPARATION_GATE}")
    print("=" * 92)

    m = means_and_vars(slug)
    pop = {item: v for (_k, item), v in m[0].items()}
    d1cells, d2cells = m[1], m[2]

    # ---- pair SNR ---------------------------------------------------------
    keys, sig, noi = pair_snr_cells(d2cells, pop)
    stems = [stem_of.get(i, i) for _p, i in keys]
    point = float(np.sqrt(max(float(np.mean(sig)), 0.0))
                  / np.sqrt(float(np.mean(noi))))
    want = float(committed["pair_snr_now"]["snr"])
    agree = abs(point - want) < 1e-9
    print(f"  pair SNR point {point:.6f} against committed {want:.6f} -> "
          f"{'agrees' if agree else 'DISAGREES'}  ({len(sig):,} cells)")
    if not agree:
        print("\n  REFUSING to report: this script does not reproduce the gate "
              "statistic it claims to bootstrap.", file=sys.stderr)
        return 1
    b_snr = _stem_boot_pooled(stems, sig, noi,
                              np.random.default_rng(int(cfg["seed"]) + 101),
                              args.n_boot)
    snr_label = label(b_snr["ci"], PAIR_SNR_GATE)
    print(f"  pair SNR {point:.4f} [{b_snr['ci'][0]:.4f}, {b_snr['ci'][1]:.4f}]"
          f"  against {PAIR_SNR_GATE} -> {snr_label}")

    # ---- separation, paired per cell across the two planted conditions ----
    _p, _s, _pr, pool1 = build(slug, noise_depths=(1,))
    _p2, _s2, _pr2, pool2 = build(slug, noise_depths=(2,))
    r_pair = max(sorted({v[2] for v in d2cells.values()}))
    pool2_scaled = {k: np.asarray(v, float) / np.sqrt(r_pair)
                    for k, v in pool2.items()}
    r_tracer = max(sorted({v[2] for v in d1cells.values()}))
    zero = zero_signal_singles(slug)

    rows = []
    for (pkey, item), (pv, _vv, _rv) in d2cells.items():
        parts = pkey.split("|")
        if len(parts) != 2 or item not in pop:
            continue
        k = k_of.get(item)
        if k is None or len(pv) != k:
            continue
        a, b = d1cells.get((parts[0], item)), d1cells.get((parts[1], item))
        if a is None or b is None:
            continue
        pm = pop[item][0]
        u, v = a[0] - pm, b[0] - pm
        got = decompose_with_residual(pv - pm, u, v, gate)
        if got is None or k < 4:
            continue
        if any(zero.get((p, item), False) for p in parts):
            continue
        al, be = got[0], got[1]
        rows.append({"stem": stem_of.get(item, item), "k": k, "item": item,
                     "profile_key": pkey, "u": u, "v": v,
                     "alpha": al, "beta": be,
                     "alpha_dom": float(al if abs(al) >= abs(be) else be),
                     "dom_is_u": bool(abs(al) >= abs(be))})
    print(f"  separation cells (signal-filtered, K>=4): {len(rows):,}")

    sep_out = None
    if len(rows) >= MIN_CELLS:
        shrink = shrink_factors().get(slug, {})
        per = {}
        for beta in (0.0, -0.5):
            per[beta] = plant(rows, pool1, pool2_scaled,
                              np.random.default_rng(cfg["seed"]), gate, beta,
                              "observed", shrink, n_draws=N_DRAWS,
                              tracer_runs=r_tracer)
        by = {beta: {(x["profile_key"], x["item"]): x for x in p}
              for beta, p in per.items()}
        shared = sorted(set(by[0.0]) & set(by[-0.5]))
        dropped = {beta: len(by[beta]) - len(shared) for beta in by}
        d = np.array([by[-0.5][c]["opp"] - by[0.0][c]["opp"] for c in shared])
        sstems = np.array([by[0.0][c]["stem"] for c in shared])
        uniq = np.unique(sstems)
        idx = {c: np.flatnonzero(sstems == c) for c in uniq}
        rng = np.random.default_rng(int(cfg["seed"]) + 102)
        boot = []
        for _ in range(args.n_boot):
            sel = np.concatenate([idx[c] for c in rng.choice(uniq, size=len(uniq),
                                                             replace=True)])
            boot.append(float(d[sel].mean()))
        lo, hi = np.percentile(boot, [2.5, 97.5])
        sep_point = float(d.mean())
        sep_out = {"point": sep_point, "ci": [float(lo), float(hi)],
                   "se": float(np.std(boot, ddof=1)),
                   "n_cells_paired": len(shared), "n_stems": int(len(uniq)),
                   "n_dropped_unpaired": dropped,
                   "label": label([float(lo), float(hi)], SEPARATION_GATE),
                   "committed_point": committed.get("separation"),
                   "_pairing": ("per cell on (profile_key, item), so the two "
                                "planted conditions are subtracted cell by cell "
                                "rather than as two independently pooled means")}
        print(f"  separation {sep_point:+.4f} "
              f"[{lo:+.4f}, {hi:+.4f}]  against {SEPARATION_GATE} -> "
              f"{sep_out['label']}   committed point "
              f"{committed.get('separation')}")
        print(f"    paired on {len(shared):,} cells; unpaired dropped "
              f"{dropped}")

    arm_label_out = ("CLEARS" if snr_label == "CLEARS"
                     and sep_out and sep_out["label"] == "CLEARS" else None)
    if arm_label_out is None:
        labels = [snr_label] + ([sep_out["label"]] if sep_out else ["MISSING"])
        arm_label_out = ("FAILS" if "FAILS" in labels else "BORDERLINE")

    out = {
        "_preregistered": ("docs/PILOT.md, 'intervals on the gate statistics' "
                           "(2026-10-06)"),
        "_prompted_by": ("docs/reviews/2026-10-06-external-review.md, concern 3"),
        "_not_a_new_gate": ("the purchases were sized and stopped against the "
                            "POINT estimate, as pre-registered on 2026-09-25. "
                            "These intervals disclose precision; no arm is added "
                            "to or removed from the reported set because of them"),
        "_arm": slug, "_arm_label": arm_label, "_gate_artefact": GATE[args.arm],
        # Declared, not inferred: an artefact cannot notice that new generations
        # arrived, it can only record what it saw. check_run_basis.py compares this
        # against results/gen and fails the build when the data underneath has moved.
        "_run_basis": bases_for("results/gen", [slug]),
        "pair_snr": {"point": point, "gate": PAIR_SNR_GATE, "label": snr_label,
                     "n_cells": len(sig), **b_snr},
        "separation": sep_out,
        "arm_label": arm_label_out,
        "committed_verdict": committed.get("verdict"),
    }
    print(f"\n  ARM {arm_label_out}   (committed verdict: "
          f"{committed.get('verdict')})")

    if out_path.exists():
        print(f"\n  REFUSING to overwrite {out_path} -- results are append-only")
        return 1
    out_path.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
