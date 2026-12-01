#!/usr/bin/env python
"""The planted replay, once, so three scripts cannot drift apart.

run_planted_blend.py asks a yes/no question of a planted blend; run_asymmetry_grid.py
inverts a whole grid of planted asymmetries; run_estimator_2x2.py hands the same draw to
two different estimators. All need the identical replay -- planted pair vector built from
measured single-feature vectors, regressors handed to the fit as independently re-noised
copies of those same vectors, measured run-to-run deltas as the noise, each cell's own run
count, the committed collinearity gate. A second copy of that loop is how this
repository's recorded defects happen: two artefacts computed by code that agreed on the
day it was written.

`draws()` is the replay and `fits()` is one consumer of it. They were one function until
2026-10-06, when the 2x2 needed the SAME noised vectors fed to a second estimator -- which
only means anything if both estimators see one draw and not two samples. Splitting them
keeps the draw order a single fact: pair, single A, single B, baseline, per cell, in cell
order, per repetition. The three committed planted_blend artefacts and six asymmetry_grid
artefacts regenerate bit-identically across the split, which is the test that it is the
same replay and not a near-copy.

Nothing here decides anything. Gates, inversions and verdicts live in the callers,
because those are what each pre-registration fixes and they are not shared.
"""
from __future__ import annotations

import csv
import pathlib
from typing import NamedTuple

import numpy as np

from run_collapse_floor import stem_boot
from run_depth2_snr import means_and_vars
from run_mixture_baseline import MIN_K_FOR_DECOMPOSITION
from run_planted_additive import (HUMAN_CELLS, human_side, jitter,
                                  nested_single_draw, nested_weight,
                                  noise_pool, _draw)

from idcollapse.geometry import decompose_with_residual
from idcollapse.groundtruth import _simplex_project

# The four reported arms, each with the cell set its own gate run produced. Mistral C
# is absent because it failed the gate and reports no budget; a mechanism check on an
# arm with no reported mechanism would be decoration. The 27B arm entered on
# 2026-10-24 when `results/pilot/depth2_snr_gemma27_c_r4.json` read ESTIMABLE at
# four repeats (docs/PILOT.md, "RESULT: the 27B arm is ESTIMABLE at four
# repeats"); its cell table is the `_r4` CSV that gate run wrote, not the
# tranche-1 reading under the unsuffixed name.
ARMS = {
    # 2026-11-26: both Gemma chat arms are rerun and stand in (docs/PILOT.md,
    # RESULT G); each reads the cell table its own rerun wrote.
    "gemma_c": ("google_gemma-2-9b-it", "Gemma C instruct+chat",
                "results/pilot/depth2_budget_cells_gemma_c_rerun.csv"),
    "gemma_b": ("google_gemma-2-9b-it__completionprompt",
                "Gemma B instruct+base",
                "results/pilot/depth2_budget_cells_gemma_b_pop24_cal.csv"),
    "mistral_b": ("mistralai_Mistral-7B-Instruct-v0.3__completionprompt",
                  "Mistral B instruct+base",
                  "results/pilot/depth2_budget_cells_mistral_b.csv"),
    "gemma27_c": ("google_gemma-2-27b-it", "Gemma-27B C instruct+chat",
                  "results/pilot/depth2_budget_cells_gemma27_c_rerun.csv"),
    # 2026-11-26: the rewrite reports each family's chat arm with its planted
    # readings (docs/PILOT.md, the Qwen and Mistral rerun blocks). Both read
    # the cell table their own rerun wrote.
    "qwen7_c": ("Qwen_Qwen2.5-7B-Instruct", "Qwen-7B C instruct+chat",
                "results/pilot/depth2_budget_cells_qwen7_c_rerun.csv"),
    "mistral_c": ("mistralai_Mistral-7B-Instruct-v0.3", "Mistral C instruct+chat",
                  "results/pilot/depth2_budget_cells_mistral_c_rerun.csv"),
    "qwen32_c": ("Qwen_Qwen2.5-32B-Instruct", "Qwen-32B C instruct+chat",
                 "results/pilot/depth2_budget_cells_qwen32_c.csv"),
    "mistral24_c": ("mistralai_Mistral-Small-24B-Instruct-2501",
                    "Mistral-24B C instruct+chat",
                    "results/pilot/depth2_budget_cells_mistral24_c.csv"),
    # Second-review block H: Gemma 2 9B with natural plural profiles.
    "gemma_nat": ("google_gemma-2-9b-it__naturalprompt", "Gemma C natural phrasing",
                  "results/pilot/depth2_budget_cells_gemma_nat.csv"),
}


def headline_cells(path):
    """The arm's headline cell set, filtered exactly as every budget median is."""
    out = []
    for r in csv.DictReader(open(path)):
        if r["insert_defect_item"] != "0" or int(r["k"]) < MIN_K_FOR_DECOMPOSITION:
            continue
        out.append((r["profile_key"], r["item"], r["stem"], int(r["k"]),
                    float(r["model_alpha"]), float(r["model_beta"])))
    return out


def summarise(stems, alpha, beta, rng, n_boot):
    """The aggregate statistics, with stem-clustered intervals (rule 4).

    absdiff BEFORE budget: the two share one rng, so the call order is part of what
    makes an artefact reproducible from its seed.
    """
    a, b = np.asarray(alpha, float), np.asarray(beta, float)
    budget = a + b
    dom = np.where(np.abs(budget) > 1e-12,
                   np.maximum(np.abs(a), np.abs(b)) / np.abs(budget), np.nan)
    return {
        "absdiff": stem_boot(stems, np.abs(a - b), rng, n=n_boot, stat=np.median),
        "budget": stem_boot(stems, budget, rng, n=n_boot, stat=np.median),
        "dominant_share": float(np.nanmedian(dom)),
        "negative_coefficient_share": float(np.mean(np.minimum(a, b) < 0.0)),
        "n_cells": int(a.size),
    }


def observed(cells, rng, n_boot):
    """What the arm actually measured: median |alpha - beta| and median budget.

    Read off the committed per-cell CSV, not recomputed, so the comparison is against
    the number the paper reports and not against a near-copy of it.
    """
    return summarise([c[2] for c in cells], [c[4] for c in cells],
                     [c[5] for c in cells], rng, n_boot)


def observed_pairs(cells):
    """(stems, alpha, beta) as measured, for a caller that bootstraps them itself."""
    return ([c[2] for c in cells], np.array([c[4] for c in cells]),
            np.array([c[5] for c in cells]))


def observed_human_pairs(cells):
    """The same on the HUMAN instrument, over the same cell set.

    Human alpha and beta come from results/pilot/human_contest_cells.csv, whose feature
    order need not match the model CSV's. |alpha - beta| is invariant to that, and so
    is the budget.
    """
    want = {("|".join(sorted(c[0].split("|"))), c[1]): c[2] for c in cells}
    stems, al, be = [], [], []
    for r in csv.DictReader(open(HUMAN_CELLS)):
        key = ("|".join(sorted(r["profile"].split("|"))), r["item"])
        if key not in want or not r["alpha"]:
            continue
        stems.append(want[key])
        al.append(float(r["alpha"]))
        be.append(float(r["beta"]))
    return stems, np.array(al), np.array(be)


def observed_human(cells, rng, n_boot):
    stems, al, be = observed_human_pairs(cells)
    if not len(al):
        return None
    return summarise(stems, al, be, rng, n_boot)


class Draw(NamedTuple):
    """One cell of one replication of a planted replay.

    `u`, `v`, `t` are the baseline-subtracted vectors the fit sees; `VA`, `VB`, `Vpop`
    are the per-coordinate variances OF THE MEAN that the closed-form correction
    subtracts; `realised` is (du.du, dv.dv, du.dv, du.dt, dv.dt) for the errors this
    draw actually realised, so the correction can be checked against the noise it was
    built to remove rather than assumed to match it.

    `Vpair` is the pair cell's own variance of the mean. It is last because it is used
    in one place only -- the lambda-hat diagnostic, which needs the full joint error
    moment over (t, u, v). The deployed estimator never needed it, because noise in a
    regressand does not bias a coefficient.

    Every attempted cell is yielded. `ok` is False when a draw failed, and the vectors
    are then None -- the record still exists because the clip rate is computed over
    attempts, which is how the committed artefacts compute it.
    """

    rep: int
    key: str
    item: str
    stem: str
    k: int
    a_true: float
    b_true: float
    clipped: bool
    ok: bool
    t: np.ndarray | None
    u: np.ndarray | None
    v: np.ndarray | None
    VA: np.ndarray | None
    VB: np.ndarray | None
    Vpop: np.ndarray | None
    realised: tuple | None
    Vpair: np.ndarray | None


def _multinomial_var(p, n):
    """p(1-p)/n_eff per coordinate -- the human side's variance of the mean."""
    p = np.asarray(p, float)
    return p * (1.0 - p) / max(float(n), 1.0)


class ArmReplay:
    """One arm's measured vectors, noise pools and cell set, ready to replay.

    Construction is the expensive part (it reads every generation record), so a caller
    that plants a grid builds this once and calls `fits` for each planted truth.
    """

    def __init__(self, arm, cfg, *, want_human=True, log=print):
        self.slug, self.label, self.cells_path = ARMS[arm]
        self.cgate = float(cfg["analysis"]["collinearity_gate"])
        mv = means_and_vars(self.slug)
        self.d1, self.d2 = mv[1], mv[2]
        self.pop0 = {i: v for (_k, i), v in mv[0].items()}
        self.pool0, self.pool1, self.pool2 = (noise_pool(self.slug, d)
                                              for d in (0, 1, 2))
        for d, pool in ((0, self.pool0), (1, self.pool1), (2, self.pool2)):
            log(f"  measured delta pool depth-{d}: "
                f"{sum(len(v) for v in pool.values()):,}")
        self.cells = headline_cells(pathlib.Path(self.cells_path))
        log(f"  headline cells: {len(self.cells):,}  ({self.cells_path})")
        self.hpop = self.h1 = self.h2 = None
        self.sides = ["model"]
        if want_human:
            self.hpop, self.h1, self.h2 = human_side(cfg)
            self.sides.append("human")
            log(f"  human cells: {len(self.hpop)} population, "
                f"{len(self.h1):,} single, {len(self.h2):,} pair")

    def draws(self, side, plan, variant, reps, rng, nested=False, shift=None):
        """Replay the cell set `reps` times and yield one record per attempted cell.

        `plan` is either an (a_true, b_true) tuple -- one planted truth for every
        cell -- or a callable (pair_key, item) -> (a_true, b_true), which is what an
        item-varying plant needs. A callable is consulted once per cell per
        repetition and must be deterministic, because the planted truth is a property
        of the cell and not of the noise draw.

        `variant` is "exact" (the inherited replay: the fit gets the un-noised
        population baseline) or "shared" (the real pipeline: ONE draw of the baseline
        per cell and repetition, subtracted from the regressand and from both
        regressors, so their errors are correlated as they actually are).

        DRAW ORDER IS THE CONTRACT, and it is why this is one function: pair, single
        A, single B, baseline, per cell, in cell order, per repetition. Every cell
        that reaches the plant is yielded, including the ones whose draws failed, so
        a consumer can reproduce the inherited clip rate exactly.

        `nested` is the human plant refit pre-registered on 2026-10-23, first for
        the headline plant and then, under "the two plants the first refit left
        standing", for the two that reach the PDF through this loop. A survey
        intersection's respondents are a SUBSET of each single-feature cell's, so
        part of the regressor's sampling error is the regressand's, and the
        committed construction sets that covariance to zero.
        `run_planted_additive.nested_single_draw` is called rather than copied:
        the module header there carries the arithmetic, the one approximation and
        the alternative that was rejected, and a second copy of a construction is
        the defect class this file's own docstring names.

        It applies to the human side only -- generations are not nested, so the
        model side has nothing to refit -- and a model-side call raises rather
        than silently doing nothing. The default leaves the draw sequence
        untouched, so every committed artefact that replays through here
        regenerates byte for byte; `nested=True` takes one extra complement draw
        per single and therefore needs its own stream.

        `shift`, if given, is called as shift(sA, sB, VA, VB, Vpop) and returns
        the single shifts the plant is BUILT from, and the singles' truths move
        with them: the regressors (and the nested single draws) are noised
        copies of Pi(pm + shifted s), not of the measured singles. Centring them
        on the measured singles would hand the fit the measured singles' own
        estimation error on top of the replay's noise. It exists for the
        held-out truths of docs/PILOT.md block F3 (run_planted_curve.py). It
        draws nothing, so it leaves the draw sequence alone, and None is the
        committed path unchanged. VA, VB stay the measured variances.
        """
        if nested and side != "human":
            raise ValueError("nesting is a property of the survey sample; the "
                             "model side has no nested cells to refit")
        pick = plan if callable(plan) else (lambda _k, _i: plan)
        for rep in range(reps):
            for key, item, stem, k, _ma, _mb in self.cells:
                parts = key.split("|")
                skey = "|".join(sorted(parts))
                if side == "model":
                    if item not in self.pop0:
                        continue
                    a, b = (self.d1.get((parts[0], item)),
                            self.d1.get((parts[1], item)))
                    if a is None or b is None:
                        continue
                    pm, pv, r0 = self.pop0[item]
                    if not (len(a[0]) == len(b[0]) == len(pm) == k):
                        continue
                    vA, rA = a[0], a[2]
                    vB, rB = b[0], b[2]
                    pair = self.d2.get((key, item))
                    rP = pair[2] if pair is not None else 1
                    Vpair = (np.asarray(pair[1], float) / max(pair[2], 1)
                             if pair is not None else np.zeros_like(pm, float))
                    # Variance OF THE MEAN, which is what the closed-form correction
                    # subtracts: the measured per-option variance over this cell's own
                    # run count. Not the plant's realised noise -- see realised_* below.
                    VA = np.asarray(a[1], float) / max(a[2], 1)
                    VB = np.asarray(b[1], float) / max(b[2], 1)
                    Vpop = np.asarray(pv, float) / max(r0, 1)
                else:
                    if item not in self.hpop or (skey, item) not in self.h2:
                        continue
                    hA, hB = (self.h1.get((parts[0], item)),
                              self.h1.get((parts[1], item)))
                    if hA is None or hB is None:
                        continue
                    pm, r0 = self.hpop[item]
                    if not (len(hA[0]) == len(hB[0]) == len(pm) == k):
                        continue
                    vA, rA = hA[0], hA[1]
                    vB, rB = hB[0], hB[1]
                    hpair, rP = self.h2[(skey, item)]
                    VA, VB, Vpop = (_multinomial_var(vA, rA),
                                    _multinomial_var(vB, rB),
                                    _multinomial_var(pm, r0))
                    Vpair = _multinomial_var(hpair, rP)

                a_true, b_true = pick(key, item)
                sA, sB = vA - pm, vB - pm
                if shift is not None:
                    sA, sB = shift(sA, sB, VA, VB, Vpop)
                    vA = _simplex_project(pm + sA)[0]
                    vB = _simplex_project(pm + sB)[0]
                p_true, was_clipped = _simplex_project(pm + a_true * sA
                                                       + b_true * sB)

                if side == "model":
                    p_obs = jitter(p_true, self.pool2, k, rP, rng)
                    ra = jitter(vA, self.pool1, k, rA, rng)
                    rb = jitter(vB, self.pool1, k, rB, rng)
                    base = pm if variant == "exact" else jitter(pm, self.pool0, k,
                                                                r0, rng)
                else:
                    p_obs = _draw(p_true, rP, rng)
                    if not nested:
                        ra = _draw(vA, rA, rng)
                        rb = _draw(vB, rB, rng)
                    elif p_obs is None:
                        ra = rb = None
                    else:
                        e_int = p_obs - p_true
                        wa, wb = nested_weight(rP, rA), nested_weight(rP, rB)
                        ra = (None if wa is None
                              else nested_single_draw(vA, e_int, wa, rA, rng))
                        rb = (None if wb is None
                              else nested_single_draw(vB, e_int, wb, rB, rng))
                    base = pm if variant == "exact" else _draw(pm, r0, rng)
                ok = not (p_obs is None or ra is None or rb is None or base is None)
                if not ok:
                    yield Draw(rep, key, item, stem, k, a_true, b_true,
                               bool(was_clipped), False,
                               None, None, None, None, None, None, None, None)
                    continue

                # The realised errors, which is what the correction is TRYING to
                # subtract. du = eps_A - eps_pop by construction, so these five
                # scalars are the realised versions of the five moments of S. The
                # estimator uses VA/VB/Vpop above; reporting both makes the mismatch
                # between the measured variance and the injected noise a number.
                du, dv = (ra - vA) - (base - pm), (rb - vB) - (base - pm)
                dt = (p_obs - p_true) - (base - pm)
                yield Draw(rep, key, item, stem, k, a_true, b_true,
                           bool(was_clipped), True,
                           p_obs - base, ra - base, rb - base, VA, VB, Vpop,
                           (float(du @ du), float(dv @ dv), float(du @ dv),
                            float(du @ dt), float(dv @ dt)), Vpair)

    def fits(self, side, a_true, b_true, variant, reps, rng, nested=False):
        """The per-cell estimator over one planted truth.

        Returns (stems, alpha, beta, clip_rate), unchanged across the 2026-10-06 split
        of the replay out of this function: same draws, same order, same numbers.

        `nested` is passed straight through to `draws`, which documents it.
        """
        stems, al, be, clipped, n_try = [], [], [], 0, 0
        for d in self.draws(side, (a_true, b_true), variant, reps, rng,
                            nested=nested):
            clipped += d.clipped
            n_try += 1
            if not d.ok:
                continue
            got = decompose_with_residual(d.t, d.u, d.v,
                                          collinearity_gate=self.cgate)
            if got is None:
                continue
            stems.append(d.stem)
            al.append(got[0])
            be.append(got[1])
        return stems, al, be, clipped / max(n_try, 1)
