#!/usr/bin/env python
"""The F1 accuracy contrasts by their means, against a perfect-model reference.

Run:  python scripts/run_shift_accuracy_means.py --arm qwen7_c \
          --out results/pilot/shift_accuracy_means_qwen7_c.json

AMENDED, POST-HOC AND LABELLED in docs/PILOT.md (second review, F1, 2026-11-26
night). The registered medians of run_shift_accuracy.py have no power: per
cell, the survey's own intersection sits within sampling noise of its nearer
single, so a model that reproduced the survey exactly would also read about
zero. The debiased distance is unbiased in the mean, so this reports the
means of (i)-(iii) and, for (ii), the reference a perfect model would score:
minus the mean debiased survey distance from the intersection to the single
the model side chose as nearer.

Reading, as amended: (ii)'s mean above zero with its interval excluding the
reference means the model's intersection is no closer to the survey than one
of its own singles, while a correct model would be.

Same cells and per-cell contrasts as run_shift_accuracy.contrast_cells.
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

from planted_replay import ARMS, ArmReplay  # noqa: E402
from run_collapse_floor import stem_boot  # noqa: E402
from run_density_calibration import derive_seed  # noqa: E402
from run_mixture_baseline import CONFIG  # noqa: E402
from run_shift_accuracy import (cell_contrasts, debiased_d, model_var,  # noqa: E402
                                survey_var)

SCOPE = "shift_accuracy_means"


def cell_rows(mm, hh):
    """(i), (ii), (iii) and the perfect-model reference for (ii) on one cell.

    mm: model (mean, var) for baseline, A, B, AB; hh: survey (mean, var) for A,
    B, AB. The reference picks the survey single matching the model's choice.
    """
    c1, c2, c3, _ = cell_contrasts(*mm, *hh)
    m_ab = mm[3][0]
    near_is_a = (np.linalg.norm(m_ab - mm[1][0]) <= np.linalg.norm(m_ab - mm[2][0]))
    h_near = hh[0] if near_is_a else hh[1]
    ref = -debiased_d(hh[2][0], h_near[0], hh[2][1], h_near[1])
    # A model equal to the survey would pick the survey's own nearer single.
    d_sa = debiased_d(hh[2][0], hh[0][0], hh[2][1], hh[0][1])
    d_sb = debiased_d(hh[2][0], hh[1][0], hh[2][1], hh[1][1])
    s_near_is_a = (np.linalg.norm(hh[2][0] - hh[0][0])
                   <= np.linalg.norm(hh[2][0] - hh[1][0]))
    ref_survey = -(d_sa if s_near_is_a else d_sb)
    return c1, c2, c3, ref, ref_survey


def rows_for(rep):
    out = []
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
        out.append((stem, *cell_rows(mm, hh)))
    return out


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
    rep = ArmReplay(args.arm, cfg, want_human=True)
    rows = rows_for(rep)
    stems = [r[0] for r in rows]
    rng = np.random.default_rng(derive_seed(seed, SCOPE, args.arm))
    got = {name: stem_boot(stems, [r[j] for r in rows], rng, n=n_boot, stat=np.mean)
           for name, j in (("i", 1), ("ii", 2), ("iii", 3), ("ii_reference", 4),
                           ("ii_reference_survey_nearer", 5))}
    ii, ref = got["ii"], got["ii_reference"]["point"]
    excludes = bool(ii["ci"][0] > ref or ii["ci"][1] < ref)
    ref_s = got["ii_reference_survey_nearer"]["point"]
    excludes_s = bool(ii["ci"][0] > ref_s or ii["ci"][1] < ref_s)
    if ii["point"] > 0 and excludes:
        verdict = "no closer than one of its own singles, while a correct model would be"
    elif ii["ci"][1] < 0 and not excludes:
        verdict = "consistent with a correct model"
    else:
        verdict = "not named by the amendment"
    out = {"_amended": "docs/PILOT.md, second review F1, AMENDED, POST-HOC AND "
                       "LABELLED (2026-11-26, night)",
           "arm": args.arm, "n_cells": len(rows), "n_stems": len(set(stems)),
           "means": got, "ii_excludes_reference": excludes, "reading": verdict,
           "_post_amendment_note": (
               "The amendment's reference uses the model's choice of nearer single, "
               "but a model equal to the survey would choose the survey's own. "
               "Both are reported; the second is the one a correct model scores."),
           "ii_excludes_reference_survey_nearer": excludes_s}
    out_path.write_text(json.dumps(out, indent=2) + "\n")
    print(f"{args.arm}: (ii) mean {ii['point']:+.4f} [{ii['ci'][0]:+.4f}, "
          f"{ii['ci'][1]:+.4f}] reference {ref:+.4f} (survey-nearer {ref_s:+.4f}, "
          f"excluded {excludes_s}) -> {verdict}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
