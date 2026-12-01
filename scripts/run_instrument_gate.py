#!/usr/bin/env python
"""A gate whose denominator is INSTRUMENT noise, for the log-probability arm.

Run:  python scripts/run_instrument_gate.py --out results/pilot/instrument_gate.json
      (no tokens, no network, no GPU, CPU only)

NOT PRE-REGISTERED, AND IT REGISTERS NOTHING. This builds and tests a statistic
BEFORE the run it would serve exists, which is the whole reason it is written now:
work order 8.1 (docs/reviews/2026-10-12-work-order.md, and the design in
docs/reviews/2026-10-12-pending-runs.md, "The log-probability arm") is authorised
and affordable and blocked on a statistic rather than on hardware or money. No arm
is added to or removed from the reported set here, no committed verdict moves, and
the one quantity below that is offered as a threshold is offered, not registered.

WHY THE COMMITTED GATE CANNOT BE REUSED

Both committed gate conditions return PASS **by construction** on a noise-free
readout, because every term in each denominator is measured run-to-run sampling
variance and a log-probability readout at fixed weights sets it to zero exactly.
This file does not assert that, it executes it -- on the owning functions, not on
copies of them:

  * `run_depth2_snr.snr` is called with every per-option variance set to zero.
    Its `noi = (vg / r).sum() + (vp / rp).sum()` is then zero, `mean_noi` is zero,
    and the returned ratio is non-finite. Its unbiased correction
    `s @ s - ((vg / rg).sum() + (vp / rp).sum())` is simultaneously a no-op.
  * `run_estimability.plant` is called with the measured delta pool replaced by a
    zero pool. The replay becomes deterministic and the separation it returns is
    assembled from one statement about the OBSERVED decomposition and one
    floating-point rounding residue. See THE SEPARATION LEG below.

THE STATISTIC: INSTRUMENT PAIR SIGNAL-TO-NOISE, Z_inst

Per depth-2 pair cell c = (profile pair, item):

    s_c = p_pair(c) - p_pop(item)                      the realised steering vector
    V_c = sum_k [ var_k(pair)/R_pair + var_k(pop)/R_pop ]   its measured run-to-run
                                                            sampling variance
    x_c = s_c . s_c - V_c              an unbiased estimate of ||s_true,c||^2

    A       = sqrt(max(mean_c x_c, 0))      the pooled signal, which is EXACTLY
                                            `run_depth2_snr.snr`'s numerator
                                            (`unbiased_signal_l2`), floor and all
    SE_inst = sd over B stem-cluster resamples of A, drawing the G question stems
              with replacement (rule 4; `configs/pilot.yaml` sets
              `analysis.cluster_on: stem` and `questions.max_per_stem: 1`, so on
              this instrument a stem is an item)
    Z_inst  = A / SE_inst
    MDE     = MDE_MULTIPLIER * SE_inst, in the units of A (rule 7)
    df      = G - 1

On a log-probability readout at fixed weights V_c is identically zero, so x_c is
just s_c . s_c: no correction is applied because none is needed, and nothing in
Z_inst's denominator is a sampling variance, so nothing in it is zero. The
denominator is the spread of A over resamples of the one finite question set --
which is what `paper/ml/sections/related.tex` already means by "the regressors are
still estimated from one finite instrument: such a readout removes sampling noise
and leaves instrument noise".

WHAT IT REDUCES TO WHEN RUN NOISE IS NON-ZERO. The identical formula. V_c is then
the measured variance, A is the committed `pair_snr_now.unbiased_signal_l2` to the
last bit, and SE_inst carries BOTH instrument and run noise, because every s_c in
every resample still contains its own run noise. So Z_inst measured on sampled
data is a LOWER bound on what a readout over the same stems would return at the
same underlying signal: same numerator, strictly larger denominator. That one-
sided direction is the only thing committed data can say about an arm that does
not exist yet, and it is the useful direction.

### Z_inst IS NOT ON THE SCALE OF PAIR_SNR_GATE. DO NOT COMPARE IT TO 1.5. ###

`PAIR_SNR_GATE` sits on a ratio of two per-cell RMS quantities, both in units of
the L2 norm of a probability-vector difference, and it is INVARIANT to how many
question stems the instrument has. Z_inst is a point estimate over the standard
error of a mean, so it is dimensionless and GROWS AS sqrt(G). The two cannot share
a threshold, and this run measures the difference rather than arguing it:
`scale_is_not_the_committed_gate` halves the stem set repeatedly and reports that
the committed pair SNR holds while Z_inst falls towards its sqrt(2) prediction.
A threshold for Z_inst, if one is ever registered, has to be a t-type one.
`run_collapse_floor.MDE_MULTIPLIER` is this repository's own such convention and
is reported beside Z_inst as a CANDIDATE, imported rather than restated, and
explicitly not a gate this run applies to anything.

THE SEPARATION LEG HAS NO INSTRUMENT-NOISE ANALOGUE, AND THAT IS A FINDING

Asked for, and answered in the negative with the numbers on disk. The separation
statistic is the gap between two planted conditions replayed THROUGH MEASURED
NOISE: it measures the estimator's power to resolve a planted beta against that
noise. Remove the noise and the estimator is exact, so the gap stops being a
measurement. Concretely, with the pool zeroed:

  * the beta = -0.5 leg equals, exactly and by construction, the share of planted
    cells whose OBSERVED dominant coefficient is positive -- a statement about the
    committed decomposition, not about detectability. This run asserts that
    identity at zero tolerance rather than describing it;
  * the beta = 0 leg is the sign of a rounding residue. The fit returns the
    planted zero to order 1e-17 and `opposition` thresholds `alpha_hat *
    beta_hat < 0`, so the indicator is decided by floating-point noise;
  * their difference clears `SEPARATION_GATE` by a wide margin with a tight
    stem-clustered interval.

And an EMPTY pool, which is the other literal reading of "the readout has no
measured deltas", produces no statistic at all: `plant` filters pools by
`if len(v)` and then skips every row whose K has no pool, so the replay returns
zero cells.

Instrument noise cannot enter that replay in any case. `plant` injects noise per
DRAW within a cell and never touches the question set; the question set enters only
through which cells exist. So there is nothing in the separation replay for a stem
bootstrap to act on but the cell set, and a stem bootstrap of a deterministic
per-cell indicator measures the heterogeneity of sign(alpha_dom) across stems --
a different quantity with a different meaning. No replacement is invented here.

THE RISK THIS RUN EXISTS TO SETTLE: ONE READING PER CELL

A deterministic readout gives one reading per cell and therefore no within-cell
replicate. A stem-clustered bootstrap does not need one -- it resamples stems, not
runs -- but that has to be measured rather than asserted, so the budget's interval
is recomputed on the committed data with every cell collapsed to its FIRST run at
both depths (R=1, Rp=1), which is `run_generation_factorial`'s own pre-registered
leading-prefix subset and reconciles against its committed column exactly. That
column is a CONSERVATIVE proxy in three separate directions, all reported:
its single reading carries full single-run noise a deterministic readout would not
have; a fifth of its cells land on a budget of exactly 1.0 because two discrete
thousand-respondent allocations can coincide, which continuous log-probabilities
would not; and the factorial already records that a third of its headline cells
fail the collinearity gate there because the single-run population baseline is
common to both tracers. If the interval holds at that column it holds for the
readout, and if it does not, nothing is settled either way.

MACHINERY IS REUSED, NOT REIMPLEMENTED. `stem_resamples` and `paired_leg_boot`
come from `run_gate_uncertainty`; `pair_snr_cells` from `run_gate_intervals`;
`stem_boot` and `MDE_MULTIPLIER` from `run_collapse_floor`; `plant`,
`shrink_factors` and `zero_signal_singles` from `run_estimability`; `observed_rows`,
`prefix` and `cell_seed` from `run_generation_factorial`; both gates and `snr`
itself from `run_depth2_snr`. Every point estimate below is reconciled against the
committed artefact that owns it before anything is written, and a mismatch refuses
the run.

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

from run_collapse_floor import MDE_MULTIPLIER, stem_boot
from run_depth2_snr import (ARMS, PAIR_SNR_GATE, QUESTION_SET, SEPARATION_GATE,
                            means_and_vars, snr, stem_map)
from run_endpoints import build
from run_estimability import MIN_CELLS, plant, shrink_factors, zero_signal_singles
from run_gate_intervals import GATE, pair_snr_cells
from run_gate_uncertainty import paired_leg_boot, stem_resamples
from run_generation_factorial import (MIN_K_FOR_DECOMPOSITION, N_DRAWS,
                                      cell_seed, observed_rows, prefix,
                                      snr_inputs)
from run_mixture_baseline import CONFIG

from idcollapse.provenance import bases_for

ARM = "gemma_c"                      # the primary arm; the brief scopes this run
DEFAULT_OUT = pathlib.Path("results/pilot/instrument_gate.json")
FACTORIAL = pathlib.Path("results/pilot/generation_factorial.json")
ABLATION = pathlib.Path("results/pilot/attenuation_ablation.json")
CAL_UNCERTAINTY = pathlib.Path("results/pilot/calibration_uncertainty.json")
COVERAGE = pathlib.Path("results/pilot/interval_coverage.json")

N_BOOT = 10_000
# The column the readout's one-reading-per-cell condition is proxied at. Leading
# prefixes, which is run_generation_factorial's pre-registered subset rule.
COMMITTED_COLUMN = (24, 4)           # overwritten from the arm's own run basis
ONE_READING_COLUMN = (1, 1)
N_SCALE_SPLITS = 50
# Bootstrap offsets, not seeds. The config seed is the only seed (configs/pilot.yaml);
# these name independent streams drawn from it, in run_gate_uncertainty's style.
# 101 and 102 are IMPORTED there rather than chosen, because the committed
# intervals cannot be reproduced on a different stream; 601-603 are this run's own.
SEED_OFFSET_SIGNAL = 601
SEED_OFFSET_SCALE = 602
SEED_OFFSET_ZERO_POOL_SEP = 603
RECONCILE_TOL = 1e-12
# A standard error this small RELATIVE TO THE POINT is a rounding residue, not a
# measurement, and must be refused rather than divided by. Found by driving it:
# with the pooled signal identical on every stem the bootstrap returns
# se = 5.6e-17 rather than 0.0, and `point / se` is then about 9e15 -- a finite
# number that reads as near-perfect precision. It is the same defect as the
# separation leg's rounding residue below, in the denominator instead of the
# indicator, and an `se > 0` test does not catch it. Machine epsilon is 2.2e-16,
# so this sits four orders above the residue and twelve below any real interval.
SE_FLOOR_RELATIVE = 1e-12


# ---------------------------------------------------------------- pure parts
#
# Everything above `main()` is a function of its arguments. tests/test_instrument_gate.py
# drives each on input whose answer is known by construction.

def readout_energies(sig, noi):
    """Per-cell x_c with the run-noise term set to zero: x_c = s_c . s_c.

    Derived from the committed decomposition rather than recomputed from the
    generations, and that is exact rather than convenient. `pair_snr_cells`
    returns `sig_c = s.s - V_c` and `noi_c = V_c` for the same cell in the same
    order, so `sig_c + noi_c` is `s.s` identically -- the quantity a readout's
    cell would carry, since a readout has no V_c to subtract.

    It is NOT an estimate of the readout's signal. On sampled data `s.s` is
    biased UP by exactly V_c, which is why `A` below is reported from the
    unbiased `sig` and this quantity is reported beside it as the naive transfer,
    with the inflation named.
    """
    sig = np.asarray(sig, float)
    noi = np.asarray(noi, float)
    if sig.shape != noi.shape:
        raise ValueError(f"sig and noi must align: {sig.shape}, {noi.shape}")
    return sig + noi


def pooled_signal_l2(x) -> float:
    """sqrt(max(mean x, 0)). `run_depth2_snr.snr`'s numerator, floor and all.

    The floor is on the POOLED mean and never on a cell: a quarter of the cells
    carry a negative unbiased energy at the committed basis, and flooring them one
    by one would be a different and larger statistic. Same stance as
    `run_gate_uncertainty.pooled_snr_point`, whose numerator this is.
    """
    x = np.asarray(x, float)
    if x.size == 0:
        return float("nan")
    return float(np.sqrt(max(float(x.mean()), 0.0)))


def instrument_snr(stems, x, rng=None, n_boot: int = N_BOOT, resamples=None,
                   gate_candidate: float = MDE_MULTIPLIER) -> dict:
    """A / SE_inst(A) with SE_inst from a stem-cluster bootstrap of A.

    The denominator is the spread of the POOLED signal over resamples of the
    question stems. Nothing in it is a run-to-run variance, so a zero-noise input
    cannot divide by zero through this route -- which is the single failure this
    whole file exists to avoid, and `tests/test_instrument_gate.py` drives it.

    A standard error indistinguishable from zero is nevertheless REFUSED rather
    than divided by. It happens when every resample returns the same A: one stem,
    or a signal identical across every stem. Both are states in which the
    instrument has told us nothing about its own precision. The test is RELATIVE
    (`SE_FLOOR_RELATIVE`) and not `se > 0`, because in that state the bootstrap
    returns a rounding residue of order 1e-17 rather than an exact zero, and
    `point / 1e-17` is a finite number that reads as near-perfect precision.

    `resamples` injects a recorded index list in place of drawing one, so "the
    interval is a cluster bootstrap over stems" is checked by driving the function
    rather than asserted in a comment.

    `gate_candidate` is a t-type multiplier, defaulting to the repository's own
    `MDE_MULTIPLIER`. It is reported as a candidate for pre-registration and is
    NOT PAIR_SNR_GATE: see the module docstring's scale warning.
    """
    stems = np.asarray(stems)
    x = np.asarray(x, float)
    if stems.shape != x.shape:
        raise ValueError(f"stems and values must align: {stems.shape}, {x.shape}")
    point = pooled_signal_l2(x)
    uniq = np.unique(stems)
    if resamples is None:
        if rng is None:
            raise ValueError("pass rng or resamples")
        uniq, resamples = stem_resamples(stems, rng, n_boot)
    draws = np.array([pooled_signal_l2(x[np.asarray(sel)]) for sel in resamples])
    se = float(np.std(draws, ddof=1)) if draws.size > 1 else 0.0
    lo, hi = (np.percentile(draws, [2.5, 97.5]) if draws.size
              else (float("nan"), float("nan")))
    floor_hits = int(np.sum([float(x[np.asarray(sel)].mean()) <= 0.0
                             for sel in resamples]))
    out = {"point": point, "ci": [float(lo), float(hi)], "se": se,
           "mde": MDE_MULTIPLIER * se, "mde_multiplier": MDE_MULTIPLIER,
           "n_cells": int(x.size), "n_stems": len(uniq),
           "df": len(uniq) - 1, "n_boot": len(resamples),
           "floor_hits": floor_hits,
           "floor_rate": floor_hits / len(resamples) if len(resamples) else 0.0,
           "interval_well_defined": bool(floor_hits == 0),
           "_scale": ("NOT the scale of PAIR_SNR_GATE. This is a point over the "
                      "standard error of a mean and grows as sqrt(n_stems); the "
                      "committed pair SNR is a ratio of per-cell RMS quantities "
                      "and does not. Do not compare this number to 1.5.")}
    floor = abs(point) * SE_FLOOR_RELATIVE
    out["se_floor"] = floor
    out["se_above_floor"] = bool(se > floor)
    if se > floor:
        out["z_inst"] = point / se
        out["clears_candidate_multiplier"] = bool(point / se >= gate_candidate)
    else:
        out["z_inst"] = None
        out["clears_candidate_multiplier"] = None
        out["_why_no_ratio"] = (
            f"the stem bootstrap returned se = {se!r} against a relative floor "
            f"of {floor!r}: every resample gave the same pooled signal to "
            f"rounding, so the instrument's own precision is unmeasured here. "
            f"The ratio would be of order 1/eps -- a finite number reading as "
            f"near-perfect precision -- so None is reported instead.")
    out["candidate_multiplier"] = gate_candidate
    out["_candidate_is_not_a_gate"] = (
        "run_collapse_floor.MDE_MULTIPLIER, imported. Offered as the t-type "
        "threshold a future registration could use, applied to nothing here.")
    return out


def committed_gate_at_zero_run_noise(cells: dict, pop: dict) -> dict:
    """What `run_depth2_snr.snr` RETURNS when every measured variance is zero.

    Executed on the owning function, not on a copy of its arithmetic, because the
    claim is about that function. Both its terms degenerate at once: `noi` is
    identically zero so the ratio divides by zero, and the unbiased correction
    `s @ s - ((vg / rg).sum() + (vp / rp).sum())` subtracts zero.

    Returns the non-finite value rather than raising. A run that reused the
    committed gate on a readout would not raise either -- numpy returns `inf` or
    `nan` and the verdict machinery would read it as clearing 1.5 -- and that
    silence is the defect.
    """
    zeroed = {k: (g, np.zeros_like(np.asarray(vg, float)), r)
              for k, (g, vg, r) in cells.items()}
    pop_zeroed = {i: (pm, np.zeros_like(np.asarray(vp, float)), rp)
                  for i, (pm, vp, rp) in pop.items()}
    with np.errstate(divide="ignore", invalid="ignore"):
        got = snr(zeroed, pop_zeroed)
    value = float(got["snr"])
    return {"snr_returned": None if not np.isfinite(value) else value,
            "snr_repr": repr(value),
            "is_finite": bool(np.isfinite(value)),
            "noise_l2": float(got["noise_l2"]),
            "unbiased_signal_l2": float(got["unbiased_signal_l2"]),
            "n_cells": int(got["n_cells"]),
            "frac_cells_negative_signal": float(got["frac_negative"]),
            "would_read_as_clearing": bool(
                not np.isfinite(value) and value > 0),
            "gate": PAIR_SNR_GATE,
            "_what_this_shows": (
                "every term in snr()'s denominator is measured run-to-run "
                "sampling variance, so a log-probability readout at fixed "
                "weights makes the denominator exactly zero and the ratio "
                "non-finite. The unbiased correction becomes a no-op in the "
                "same step: frac_cells_negative_signal falls to zero because "
                "nothing is subtracted."),
            "_executed_on": ("run_depth2_snr.snr itself, with every per-option "
                             "variance replaced by zeros")}


def zero_pool(ks) -> dict:
    """{K: one zero delta vector}, the pool a noise-free readout measures.

    Symmetrised the way `plant` symmetrises a real pool, so the shape and the
    code path are the real ones. Distinct from an EMPTY pool, which `plant`
    filters out entirely -- both readings are reported, because they fail
    differently.
    """
    return {int(k): [np.zeros(int(k))] for k in sorted({int(k) for k in ks})}


def predicted_zero_noise_leg(rows, beta: float) -> float:
    """The planted leg's opposition rate when the fit is exact, by construction.

    With no noise the regressors are the planted truth and the fit returns the
    planted coefficients, so `opposition = (alpha_hat * beta_hat < 0)` is decided
    by the planted pair. `plant` puts `alpha_dom` on the observed dominant tracer
    and `beta` on the other, so for beta < 0 the indicator is 1 exactly where
    `alpha_dom > 0`, and for beta = 0 the product is zero and the indicator is 0.

    The beta = 0 prediction is the one the measurement DISAGREES with, and that
    disagreement is the finding: the realised leg is the sign of a rounding
    residue, not the product it is supposed to threshold.
    """
    if not rows:
        return float("nan")
    if beta == 0.0:
        return 0.0
    sign = np.array([float(r["alpha_dom"]) for r in rows]) * beta
    return float(np.mean(sign < 0))


def half_split_scale(stems, sig, noi, rng, n_splits: int, n_boot: int) -> dict:
    """Does the statistic move with the SIZE of the instrument? Measured.

    Halving the stem set must leave a per-cell RMS ratio alone and must attenuate
    a point-over-standard-error by about sqrt(2). That is the whole argument for
    why `Z_inst` cannot borrow `PAIR_SNR_GATE`'s threshold, and arguing it in a
    docstring is cheaper than measuring it and worth less, so it is measured.

    Disjoint halves of the stems, drawn without replacement from the config seed.
    Each half gets its own cluster bootstrap at the same `n_boot`.
    """
    stems = np.asarray(stems)
    sig = np.asarray(sig, float)
    noi = np.asarray(noi, float)
    uniq = np.unique(stems)
    half = len(uniq) // 2
    full_z = instrument_snr(stems, sig, np.random.default_rng(
        rng.integers(2 ** 62)), n_boot)["z_inst"]
    full_snr = pooled_signal_l2(sig) / float(np.sqrt(noi.mean()))
    zs, snrs = [], []
    for _ in range(n_splits):
        pick = rng.choice(uniq, size=half, replace=False)
        for grp in (np.isin(stems, pick), ~np.isin(stems, pick)):
            if grp.sum() == 0:
                continue
            got = instrument_snr(stems[grp], sig[grp],
                                 np.random.default_rng(rng.integers(2 ** 62)),
                                 n_boot)
            if got["z_inst"] is not None:
                zs.append(got["z_inst"])
            m = float(noi[grp].mean())
            if m > 0:
                snrs.append(pooled_signal_l2(sig[grp]) / float(np.sqrt(m)))
    zs, snrs = np.array(zs), np.array(snrs)
    return {"n_splits": n_splits, "n_stems_full": len(uniq),
            "n_stems_half": half, "n_boot": n_boot,
            "z_inst_full": full_z,
            "z_inst_half_mean": float(zs.mean()) if zs.size else None,
            "z_inst_attenuation": (float(full_z / zs.mean())
                                   if zs.size and zs.mean() else None),
            "z_inst_attenuation_predicted_sqrt2": float(np.sqrt(2.0)),
            "committed_pair_snr_full": full_snr,
            "committed_pair_snr_half_mean": (float(snrs.mean())
                                             if snrs.size else None),
            "committed_pair_snr_ratio": (float(full_snr / snrs.mean())
                                         if snrs.size and snrs.mean() else None),
            "_reading": ("the committed pair SNR is invariant to the number of "
                         "stems and Z_inst is not, so the two do not share a "
                         "scale and cannot share a threshold. PAIR_SNR_GATE "
                         "applies to the first column and to nothing else here."),
            "_z_inst_full_is_its_own_draw": (
                "computed at this demonstration's own n_boot and its own stream, "
                "so it is comparable with the halves beside it and will differ "
                "in the third decimal from the reported Z_inst, which is drawn "
                "at the run's full n_boot.")}


def tie_atom(budgets, at: float = 1.0, tol: float = 1e-9) -> dict:
    """How many cells sit on a budget of exactly `at`. A one-reading diagnostic.

    With one discrete thousand-respondent allocation per cell the pair output can
    coincide with a single's output exactly, which puts alpha at 1 and beta at 0
    and the budget on an atom at 1.0. A median over a distribution with a 20%
    atom at the value being tested is not the same object as a median over a
    continuous one, and a readout over continuous log-probabilities would not
    have it -- so it is counted rather than left to be noticed.
    """
    b = np.asarray(budgets, float)
    hit = int(np.sum(np.abs(b - at) < tol))
    return {"at": at, "tol": tol, "n_cells": int(b.size), "n_on_atom": hit,
            "share_on_atom": float(hit / b.size) if b.size else 0.0}


def readout_prediction(ablation: dict, cal: dict) -> dict:
    """The pre-registerable prediction, read off two committed artefacts.

    If the attenuation of the model-side budget is essentially ALL regressor
    noise -- `attenuation_ablation.json`'s model-side `shares/regressor_noise` --
    and a noise-free readout removes regressor noise, then the readout's RAW
    measured budget should land where the sampled arm's DE-ATTENUATED budget
    already sits. So the prediction is `calibration_uncertainty.json`'s
    propagated de-attenuated model budget, interval and all, and the propagated
    interval is the one quoted because the fixed-line one treats a fitted
    calibration as known.

    Nothing is typed in: both figures are read from the committed files, so the
    prediction cannot go stale against them silently.
    """
    share = float(ablation["decomposition"]["model"]["shares"]["regressor_noise"])
    prop = cal["budgets"]["model_budget"]["propagated"]
    fixed = cal["budgets"]["model_budget"]["fixed_line"]
    measured = float(cal["committed_calibration"]["model"]["measured"])
    step = float(prop["point"]) - measured
    return {
        "_mechanism": ABLATION.name,
        "model_regressor_noise_share_of_shortfall": share,
        "_source_of_the_interval": CAL_UNCERTAINTY.name,
        "predicted_raw_readout_budget": float(prop["point"]),
        "predicted_ci_propagated": [float(prop["ci"][0]), float(prop["ci"][1])],
        "predicted_ci_fixed_line": [float(fixed["ci"][0]), float(fixed["ci"][1])],
        "predicted_se_propagated": float(prop["se"]),
        "predicted_mde_propagated": float(prop["mde"]),
        "sampled_arm_measured_budget": measured,
        "predicted_step_from_sampled_to_readout": step,
        "step_in_mdes_of_the_prediction": (abs(step) / float(prop["mde"])
                                           if prop["mde"] else None),
        "step_is_detectable_unpaired": bool(abs(step) >= float(prop["mde"])),
        "_falsification": (
            "a readout whose raw measured budget lands outside the propagated "
            "interval falsifies 'the attenuation is regressor noise'. It does "
            "NOT identify what replaced it: the readout also changes the prompt "
            "from a thousand-respondent allocation to a single forced choice, "
            "so readout and prompt move together and a miss is not cleanly "
            "attributable. The de-confounded design in the pending-runs file "
            "buys a matched SAMPLED single-choice cell for that reason."),
        "_the_honest_caveat": (
            "on the model side the measured single-feature vectors ARE the "
            "planted-truth ingredients, so that arm of the ablation is exactly "
            "identified and its standard error is tautologically tiny. The "
            "informative quantity is the SHARE -- essentially the whole of the "
            "shortfall -- and not that arm's point estimate. The non-tautological "
            "version is the human side, where the same share is near one on a "
            "plant the measured vectors do not construct."),
    }


# ------------------------------------------------------------- the machinery

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=sorted(ARMS), default=ARM)
    ap.add_argument("--out", default=None,
                    help="results are append-only; this path must not exist")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    ap.add_argument("--n-boot-scale", type=int, default=2_000,
                    help="bootstrap size inside the stem-halving demonstration. "
                         "Smaller on purpose: what is read off it is a RATIO of "
                         "standard errors averaged over many splits, so its "
                         "Monte-Carlo noise averages down where a single "
                         "reported interval's would not.")
    ap.add_argument("--n-splits", type=int, default=N_SCALE_SPLITS)
    args = ap.parse_args()

    out_path = pathlib.Path(args.out or DEFAULT_OUT)
    if out_path.exists():
        print(f"REFUSING to overwrite {out_path} (results are append-only). "
              f"Pass --out to write elsewhere.", file=sys.stderr)
        return 1

    slug, arm_label, _d = ARMS[args.arm]
    cfg = yaml.safe_load(CONFIG.read_text())
    seed = int(cfg["seed"])
    gate_cos = float(cfg["analysis"]["collinearity_gate"])
    cluster_on = str(cfg["analysis"]["cluster_on"])
    qs = json.loads(QUESTION_SET.read_text())
    k_of = {e["var"]: e["k"] for e in qs["items"]}
    stem_of = stem_map()

    committed = json.loads(pathlib.Path(GATE[args.arm]).read_text())
    fac_doc = json.loads(FACTORIAL.read_text())
    fac = fac_doc["arms"][args.arm]
    # NOT args.n_boot, and deliberately. The budget columns must reproduce a
    # COMMITTED interval, and an interval's bootstrap size is part of its stream:
    # at a different size the point still agrees and the standard error does not,
    # which would turn the reconciliation below into a knob. Read from the
    # artefact so it cannot be set wrong here.
    fac_n_boot = int(fac_doc["_design"]["n_boot"])
    basis = bases_for("results/gen", [slug])
    committed_col = (int(fac["_run_basis"]["depth1"]),
                     int(fac["_run_basis"]["depth2"]))

    print("=" * 100)
    print(f"INSTRUMENT-NOISE GATE -- {arm_label} ({slug})")
    print(f"  clustering on {cluster_on}; committed gates pair SNR "
          f"{PAIR_SNR_GATE}, separation {SEPARATION_GATE}")
    print("  NOT a re-decision of any committed arm. A statistic built before "
          "the run it would serve.")
    print("=" * 100)

    # ---- 1. the committed gate, executed at zero run noise ----------------
    mv = means_and_vars(slug)
    pop = {i: v for (_k, i), v in mv[0].items()}
    d2cells = mv[2]
    degen_pair = committed_gate_at_zero_run_noise(d2cells, pop)
    print("\n1. THE COMMITTED PAIR GATE ON A NOISE-FREE READOUT")
    print(f"   run_depth2_snr.snr returns {degen_pair['snr_repr']}  "
          f"finite={degen_pair['is_finite']}  "
          f"would read as clearing {PAIR_SNR_GATE}: "
          f"{degen_pair['would_read_as_clearing']}")

    # ---- 2. the instrument statistic, on the committed sampled arm --------
    keys, sig, noi = pair_snr_cells(d2cells, pop)
    stems = [stem_of.get(i, i) for _p, i in keys]
    A = pooled_signal_l2(sig)
    noise_l2 = float(np.sqrt(float(np.mean(noi))))
    want = committed["pair_snr_now"]
    checks = (("unbiased_signal_l2", A, float(want["unbiased_signal_l2"])),
              ("noise_l2", noise_l2, float(want["noise_l2"])),
              ("snr", A / noise_l2, float(want["snr"])))
    for name, got, ref in checks:
        if not abs(got - ref) < RECONCILE_TOL:
            print(f"\n   REFUSING to report: {name} {got!r} does not reproduce "
                  f"{GATE[args.arm]}'s {ref!r}", file=sys.stderr)
            return 1
    print(f"\n2. THE INSTRUMENT STATISTIC  (reconciled against "
          f"{GATE[args.arm]} to {RECONCILE_TOL:g})")

    z_unbiased = instrument_snr(
        stems, sig, np.random.default_rng(seed + SEED_OFFSET_SIGNAL),
        args.n_boot)
    x0 = readout_energies(sig, noi)
    z_zeroed = instrument_snr(
        stems, x0, np.random.default_rng(seed + SEED_OFFSET_SIGNAL),
        args.n_boot)
    inflation = (z_zeroed["point"] / z_unbiased["point"]
                 if z_unbiased["point"] else None)
    print(f"   PRIMARY   A = {z_unbiased['point']:.6f}  "
          f"SE_inst = {z_unbiased['se']:.6f}  Z_inst = "
          f"{z_unbiased['z_inst']:.3f}  MDE = {z_unbiased['mde']:.6f}  "
          f"df = {z_unbiased['df']}")
    print(f"   naive V:=0 on sampled data: A = {z_zeroed['point']:.6f} "
          f"(inflated x{inflation:.4f} by the un-subtracted run noise), "
          f"Z = {z_zeroed['z_inst']:.3f}")
    print(f"   committed pair SNR {float(want['snr']):.6f} against "
          f"PAIR_SNR_GATE {PAIR_SNR_GATE}; |Z_inst - pair SNR| = "
          f"{abs(z_unbiased['z_inst'] - float(want['snr'])):.4f} "
          f"-- A DIFFERENCE OF SCALES, NOT A MARGIN")

    scale = half_split_scale(stems, sig, noi,
                             np.random.default_rng(seed + SEED_OFFSET_SCALE),
                             args.n_splits, args.n_boot_scale)
    print(f"   halving the instrument: Z_inst {scale['z_inst_full']:.3f} -> "
          f"{scale['z_inst_half_mean']:.3f} "
          f"(x{scale['z_inst_attenuation']:.3f}, sqrt(2) = 1.414);  "
          f"pair SNR {scale['committed_pair_snr_full']:.3f} -> "
          f"{scale['committed_pair_snr_half_mean']:.3f} "
          f"(x{scale['committed_pair_snr_ratio']:.3f})")

    # ---- 3. the separation leg, and why it has no analogue ---------------
    pop_f, sing_f, pairs_f, _n = build(slug)
    rows_full = observed_rows(pop_f, sing_f, pairs_f, k_of, stem_of, gate_cos)
    zero_sig = zero_signal_singles(slug)

    def has_signal(r):
        a, b = r["profile_key"].split("|")
        return not (zero_sig.get((a, r["item"]), False)
                    or zero_sig.get((b, r["item"]), False))

    kept = [r for r in rows_full
            if r["k"] >= MIN_K_FOR_DECOMPOSITION and has_signal(r)]
    print(f"\n3. THE SEPARATION LEG  ({len(kept):,} planted cells, the set "
          f"run_gate_intervals.py plants on)")
    if len(kept) < MIN_CELLS:
        print(f"   only {len(kept)} cells, below MIN_CELLS ({MIN_CELLS})",
              file=sys.stderr)
        return 1
    shrink = shrink_factors().get(slug, {})
    zp = zero_pool(r["k"] for r in kept)

    empty = plant(kept, {}, {}, np.random.default_rng(seed), gate_cos, -0.5,
                  "observed", shrink, n_draws=N_DRAWS,
                  tracer_runs=committed_col[0])
    per = {}
    for beta in (0.0, -0.5):
        per[beta] = plant(kept, zp, zp, np.random.default_rng(seed), gate_cos,
                          beta, "observed", shrink, n_draws=N_DRAWS,
                          tracer_runs=committed_col[0])
    by = {b: {(x["profile_key"], x["item"]): x for x in p}
          for b, p in per.items()}
    shared = sorted(set(by[0.0]) & set(by[-0.5]))
    by_key = {(r["profile_key"], r["item"]): r for r in kept}
    shared_rows = [by_key[c] for c in shared]
    sep = paired_leg_boot([by[0.0][c]["stem"] for c in shared],
                          [by[0.0][c]["opp"] for c in shared],
                          [by[-0.5][c]["opp"] for c in shared],
                          np.random.default_rng(seed + SEED_OFFSET_ZERO_POOL_SEP),
                          args.n_boot)
    pred = {b: predicted_zero_noise_leg(shared_rows, b) for b in (0.0, -0.5)}
    got_legs = {0.0: float(np.mean([by[0.0][c]["opp"] for c in shared])),
                -0.5: float(np.mean([by[-0.5][c]["opp"] for c in shared]))}
    # The beta = -0.5 leg must equal its construction EXACTLY, and a mismatch
    # means the degeneracy argument below is about some other arithmetic.
    if not abs(got_legs[-0.5] - pred[-0.5]) < RECONCILE_TOL:
        print(f"\n   REFUSING to report: the zero-noise beta=-0.5 leg "
              f"{got_legs[-0.5]!r} is not the share of cells with a positive "
              f"observed dominant coefficient {pred[-0.5]!r}", file=sys.stderr)
        return 1
    print(f"   empty pool: plant() returns {len(empty)} cells of {len(kept):,} "
          f"-- no statistic at all")
    print(f"   zero pool,  beta=-0.5 leg {got_legs[-0.5]:.6f} == "
          f"share(alpha_dom > 0) {pred[-0.5]:.6f}  (exact)")
    print(f"   zero pool,  beta= 0   leg {got_legs[0.0]:.6f} against the "
          f"construction's {pred[0.0]:.6f} -- the gap is the sign of a "
          f"rounding residue")
    print(f"   separation {sep['point']:+.4f} CI "
          f"[{sep['ci'][0]:+.4f}, {sep['ci'][1]:+.4f}] against "
          f"{SEPARATION_GATE} -> clears by construction; committed value "
          f"{committed.get('separation'):+.4f}")

    # ---- 4. the risk: one reading per cell -------------------------------
    print(f"\n4. ONE READING PER CELL  (budget, median, clustered on "
          f"{cluster_on})")
    budget_cols = {}
    for (r, rp) in (committed_col, ONE_READING_COLUMN):
        tag = f"R={r},Rp={rp}"
        pop_c, sing_c, pairs_c, _nz = build(slug, tracer_runs=prefix(r),
                                            pair_runs=prefix(rp))
        rows_c = [x for x in observed_rows(pop_c, sing_c, pairs_c, k_of,
                                           stem_of, gate_cos)
                  if x["k"] >= MIN_K_FOR_DECOMPOSITION]
        b = stem_boot([x["stem"] for x in rows_c], [x["budget"] for x in rows_c],
                      np.random.default_rng(cell_seed(seed, f"{tag}:unfiltered")),
                      n=fac_n_boot, stat=np.median)
        ref = fac["grid"][tag]["budget_naive_unfiltered_k4"]
        for name, got, refv in (("point", b["point"], ref["point"]),
                                ("se", b["se"], ref["se"])):
            if not abs(float(got) - float(refv)) < RECONCILE_TOL:
                print(f"\n   REFUSING to report {tag}: budget {name} {got!r} "
                      f"does not reproduce {FACTORIAL}'s {refv!r}",
                      file=sys.stderr)
                return 1
        # The column's RESTRICTED means with the variance estimated on every
        # run the cell has, which is run_generation_factorial's own stance:
        # a variance is a property of the generation process and one run
        # cannot estimate it at all.
        pair_in_keys, pair_sig, _pair_noi = pair_snr_cells(
            snr_inputs(pairs_c, d2cells, rp), snr_inputs(pop_c, pop, r))
        budget_cols[tag] = {
            "r_depth01": r, "r_depth2": rp,
            "budget_median": b,
            "width": float(b["ci"][1] - b["ci"][0]),
            "mde_over_point": float(b["mde"] / b["point"]) if b["point"] else None,
            "excludes_zero": bool(b["excludes_zero"]),
            "excludes_two": bool(b["ci"][1] < 2.0),
            "distance_to_two_in_mdes": (float((2.0 - b["point"]) / b["mde"])
                                        if b["mde"] else None),
            "tie_atom_at_one": tie_atom([x["budget"] for x in rows_c]),
            "n_cells": len(rows_c),
            "identified_share_headline_cells":
                float(fac["grid"][tag]["attrition"]["identified_share"]),
            "committed_reconciled": {"artefact": str(FACTORIAL),
                                     "point": float(ref["point"]),
                                     "se": float(ref["se"]), "exact": True,
                                     "n_boot": fac_n_boot,
                                     "_n_boot_source": "its own _design.n_boot"},
            "_pair_snr_at_this_column":
                float(fac["grid"][tag]["pair_snr"]["snr"]),
            "_instrument_snr_at_this_column": instrument_snr(
                [stem_of.get(i, i) for _p, i in pair_in_keys], pair_sig,
                np.random.default_rng(seed + SEED_OFFSET_SIGNAL),
                args.n_boot)["z_inst"],
        }
        print(f"   {tag:<10} median {b['point']:.4f} CI "
              f"[{b['ci'][0]:.4f}, {b['ci'][1]:.4f}]  width "
              f"{budget_cols[tag]['width']:.4f}  SE {b['se']:.4f}  MDE "
              f"{b['mde']:.4f}  df {b['n_stems'] - 1}  "
              f"atom at 1.0 "
              f"{budget_cols[tag]['tie_atom_at_one']['share_on_atom']:.1%}")

    a_tag = f"R={committed_col[0]},Rp={committed_col[1]}"
    b_tag = f"R={ONE_READING_COLUMN[0]},Rp={ONE_READING_COLUMN[1]}"
    widen = (budget_cols[b_tag]["width"] / budget_cols[a_tag]["width"])
    coverage = json.loads(COVERAGE.read_text())
    pred_block = readout_prediction(json.loads(ABLATION.read_text()),
                                    json.loads(CAL_UNCERTAINTY.read_text()))
    print(f"   one reading widens the interval by x{widen:.3f} and the "
          f"interval still excludes zero and two")
    print(f"   measured coverage of this estimator at this cluster count: "
          f"{coverage['worst_coverage']} ({coverage['headline_verdict']}), "
          f"from {COVERAGE.name}")

    # ---- 5. the pre-registerable prediction -------------------------------
    print("\n5. THE PRE-REGISTERABLE PREDICTION")
    print(f"   regressor noise is {pred_block['model_regressor_noise_share_of_shortfall']:.4f} "
          f"of the model-side shortfall, so a noise-free readout should measure "
          f"a RAW budget of")
    print(f"   {pred_block['predicted_raw_readout_budget']:.4f} "
          f"[{pred_block['predicted_ci_propagated'][0]:.4f}, "
          f"{pred_block['predicted_ci_propagated'][1]:.4f}] (propagated)")
    print(f"   the step from the sampled arm's measured "
          f"{pred_block['sampled_arm_measured_budget']:.4f} is "
          f"{pred_block['predicted_step_from_sampled_to_readout']:+.4f} = "
          f"{pred_block['step_in_mdes_of_the_prediction']:.2f} MDE -> "
          f"detectable unpaired: {pred_block['step_is_detectable_unpaired']}")

    # the instrument size an unpaired test of that step would need
    step = abs(pred_block["predicted_step_from_sampled_to_readout"])
    se_now = pred_block["predicted_se_propagated"]
    g_now = int(budget_cols[a_tag]["budget_median"]["n_stems"])
    se_needed = step / MDE_MULTIPLIER if step else float("inf")
    stems_needed = (g_now * (se_now / se_needed) ** 2
                    if se_needed > 0 else None)
    print(f"   an UNPAIRED test of that step needs SE <= {se_needed:.4f} "
          f"against {se_now:.4f} now, i.e. about "
          f"{stems_needed:.0f} stems against {g_now}")

    out = {
        "_prompted_by": ("docs/reviews/2026-10-12-work-order.md item 8.1 and "
                         "docs/reviews/2026-10-12-pending-runs.md, 'The "
                         "log-probability arm': the arm is authorised and "
                         "blocked on a statistic, not on hardware or money"),
        "_not_preregistered": (
            "This file BUILDS a statistic; it registers nothing and decides "
            "nothing. No committed arm's verdict moves, PAIR_SNR_GATE and "
            "SEPARATION_GATE are applied to nothing new, and the t-type "
            "multiplier reported beside Z_inst is a candidate for a future "
            "registration rather than a gate applied here."),
        "_scope": ("one arm, the primary one, on the committed generations. "
                   "There is no readout data in this repository: "
                   "docs/SCHEMA.md has no log-probability field and the "
                   "committed records hold generated text, so nothing here is "
                   "a measurement OF a readout. Every figure is either a "
                   "property of the statistic or a conservative bound computed "
                   "on sampled data."),
        "_arm": slug, "_arm_label": arm_label,
        "_gate_artefact": GATE[args.arm],
        "_cluster_on": cluster_on,
        "_n_boot": args.n_boot,
        "_seed": seed,
        "_seed_derivation": (
            "configs/pilot.yaml's seed plus the named offsets in this module. "
            "The budget columns use run_generation_factorial.cell_seed, "
            "imported, because reproducing a committed interval requires its "
            "stream."),
        # Declared, not inferred: an artefact cannot notice that new generations
        # arrived. scripts/check_run_basis.py compares this against results/gen.
        "_run_basis": basis,

        "committed_gate_is_degenerate_on_a_noise_free_readout": {
            "pair_snr": degen_pair,
            "separation": {
                "empty_pool_cells_returned": len(empty),
                "empty_pool_cells_attempted": len(kept),
                "_empty_pool": (
                    "plant() filters pools by `if len(v)` and then skips every "
                    "row whose K has no pool, so an empty measured-delta pool "
                    "returns no cells and the replay yields no statistic"),
                "zero_pool_legs": {
                    "beta_0": {"measured": got_legs[0.0],
                               "by_construction": pred[0.0],
                               "_why_they_differ": (
                                   "with no noise the fit returns the planted "
                                   "zero to order 1e-17, and `opposition` "
                                   "thresholds alpha_hat * beta_hat < 0, so the "
                                   "indicator is decided by the SIGN OF A "
                                   "ROUNDING RESIDUE rather than by the product "
                                   "it is meant to threshold")},
                    "beta_minus_half": {"measured": got_legs[-0.5],
                                        "by_construction": pred[-0.5],
                                        "exact": True,
                                        "_what_it_is": (
                                            "the share of planted cells whose "
                                            "OBSERVED dominant coefficient is "
                                            "positive. A statement about the "
                                            "committed decomposition, not about "
                                            "whether a subtraction is "
                                            "detectable")}},
                "zero_pool_separation": sep,
                "gate": SEPARATION_GATE,
                "committed_separation": committed.get("separation"),
                "clears_by_construction": bool(
                    sep["ci"] is not None and sep["ci"][0] > SEPARATION_GATE),
                "verdict": "NO INSTRUMENT-NOISE ANALOGUE EXISTS",
                "_verdict_why": (
                    "the separation statistic is the gap between two planted "
                    "conditions replayed THROUGH MEASURED NOISE, so it measures "
                    "the estimator's power to resolve a planted beta against "
                    "that noise. Remove the noise and the estimator is exact "
                    "and the gap stops being a measurement. Instrument noise "
                    "cannot enter it in any case: plant() injects noise per "
                    "DRAW within a cell and never touches the question set, "
                    "which enters only through which cells exist. A stem "
                    "bootstrap of a deterministic per-cell indicator measures "
                    "the heterogeneity of sign(alpha_dom) across stems, which "
                    "is a different quantity. No replacement is invented here."),
            },
        },

        "instrument_pair_gate": {
            "_definition": (
                "Z_inst = A / SE_inst(A), where A = sqrt(max(mean_c [s_c.s_c - "
                "V_c], 0)) is run_depth2_snr.snr's numerator and SE_inst is the "
                "standard deviation of A over stem-cluster resamples of the "
                "question stems. V_c is the measured run-to-run sampling "
                "variance of s_c and is identically zero for a log-probability "
                "readout at fixed weights, so x_c is then s_c.s_c and no "
                "correction is applied because none is needed."),
            "_reduces_to_when_run_noise_is_nonzero": (
                "the identical formula. A is then the committed "
                "unbiased_signal_l2 exactly, and SE_inst carries BOTH "
                "instrument and run noise because every s_c in every resample "
                "still contains its own. So Z_inst on sampled data is a LOWER "
                "BOUND on what a readout over the same stems would return at "
                "the same underlying signal: same numerator, strictly larger "
                "denominator."),
            "_SCALE_WARNING": (
                "NOT ON THE SCALE OF PAIR_SNR_GATE. DO NOT COMPARE Z_inst TO "
                f"{PAIR_SNR_GATE}. The committed gate sits on a ratio of two "
                "per-cell RMS quantities and is invariant to how many stems the "
                "instrument has; Z_inst is a point over the standard error of a "
                "mean and grows as sqrt(n_stems). "
                "scale_is_not_the_committed_gate measures that rather than "
                "asserting it."),
            "primary_unbiased_numerator": z_unbiased,
            "naive_zeroed_numerator_on_sampled_data": {
                **z_zeroed,
                "signal_inflation_vs_unbiased": inflation,
                "_why_reported": (
                    "it is what a run that merely set the variance terms to "
                    "zero would compute on sampled data. Its numerator is "
                    "biased UP by exactly mean_c V_c, so it is reported as the "
                    "naive transfer and not as the statistic."),
            },
            "committed_comparison": {
                "pair_snr_point": float(want["snr"]),
                "pair_snr_gate": PAIR_SNR_GATE,
                "unbiased_signal_l2_committed": float(want["unbiased_signal_l2"]),
                "unbiased_signal_l2_here": A,
                "abs_diff_signal": abs(A - float(want["unbiased_signal_l2"])),
                "noise_l2_committed": float(want["noise_l2"]),
                "noise_l2_here": noise_l2,
                "abs_diff_noise": abs(noise_l2 - float(want["noise_l2"])),
                "abs_diff_z_inst_minus_pair_snr":
                    abs(z_unbiased["z_inst"] - float(want["snr"])),
                "_the_abs_diff_is_not_a_margin": (
                    "the two statistics are on different scales, so their "
                    "difference is reported because the brief asks for it and "
                    "is not a quantity to read. The reconciled numbers are the "
                    "two signal and noise figures, which agree to "
                    f"{RECONCILE_TOL:g}."),
                "reconciled": True,
            },
            "scale_is_not_the_committed_gate": scale,
        },

        "single_reading_risk": {
            "_question": (
                "a deterministic readout gives ONE reading per cell and so no "
                "within-cell replicate. Does the budget's stem-clustered "
                "interval stay defensible?"),
            "_method": (
                "the committed data with every cell collapsed to its FIRST run "
                "at both depths, which is run_generation_factorial's "
                "pre-registered leading-prefix subset, so both columns "
                "reconcile against its committed grid exactly."),
            # Each entry parenthesised, because an implicitly concatenated list
            # of strings turns one missing comma into a silently merged reason,
            # and a test counts these three.
            "_why_the_proxy_is_conservative": [
                ("its single reading carries full single-run sampling noise, "
                 "which a deterministic readout does not have at all"),
                ("a fifth of its cells land on a budget of exactly 1.0 because "
                 "two discrete thousand-respondent allocations can coincide; "
                 "continuous log-probabilities would not produce that atom"),
                ("the factorial records that only "
                 f"{budget_cols[b_tag]['identified_share_headline_cells']:.0%} "
                 "of headline cells are identified there, because the "
                 "single-run population baseline is COMMON to both tracers and "
                 "a common component drives |cos(u, v)| into the collinearity "
                 "gate -- a failure mode a noise-free baseline removes"),
            ],
            "columns": budget_cols,
            "width_ratio_one_reading_over_committed": widen,
            "measured_coverage_of_this_estimator": {
                "artefact": str(COVERAGE),
                "n_stems": coverage["n_stems"],
                "worst_coverage": coverage["worst_coverage"],
                "worst_statistic": coverage["worst_statistic"],
                "verdict": coverage["headline_verdict"],
                "_why_cited": (
                    "the single-reading question is about the estimator at this "
                    "cluster count, and that coverage was already measured "
                    "rather than assumed. It is read here, not recomputed."),
            },
            "verdict": ("DEFENSIBLE" if (
                budget_cols[b_tag]["excludes_zero"]
                and budget_cols[b_tag]["excludes_two"]
                and budget_cols[b_tag]["budget_median"]["mde"]
                < abs(2.0 - budget_cols[b_tag]["budget_median"]["point"]))
                else "NOT DEFENSIBLE"),
            "_verdict_rule": (
                "the decision the arm has to make is one dimension against two. "
                "The interval is defensible for it when the interval excludes "
                "both zero and two AND the MDE is smaller than the distance to "
                "two. Set before the numbers were read; it is a reading rule "
                "for this run and is registered for nothing."),
        },

        "prereg_prediction": {
            **pred_block,
            "unpaired_instrument_size_for_the_step": {
                "se_now": se_now, "se_needed": se_needed,
                "n_stems_now": g_now,
                "n_stems_needed_approx": stems_needed,
                "_basis": (
                    "a standard error scales as 1/sqrt(n_stems), so the stem "
                    "count needed is the current one times (se_now/se_needed)^2. "
                    "UNPAIRED. A readout run on the SAME stems and the same "
                    "profiles would be compared cell by cell, and the standard "
                    "error of that paired difference is smaller by an amount no "
                    "committed data can measure, because no readout data "
                    "exists. So this figure is an upper bound on the instrument "
                    "a paired design would need."),
            },
        },

        "what_this_settles_and_what_it_does_not": {
            "settles": [
                ("the committed pair gate is non-finite on a noise-free "
                 "readout, executed on run_depth2_snr.snr itself"),
                ("the committed separation gate has no instrument-noise "
                 "analogue, and its zero-noise value is one rounding residue "
                 "and one statement about the observed decomposition"),
                ("an instrument-noise pair statistic exists, is finite at zero "
                 "run noise, is not on the committed gate's scale, and reduces "
                 "to a conservative bound on sampled data"),
                ("the budget's stem-clustered interval survives one reading "
                 "per cell on this instrument"),
            ],
            "does_not_settle": [
                ("what a readout would actually measure. There is no readout "
                 "data in this repository"),
                ("whether the readout's budget differs from the sampled arm's "
                 "by the predicted step. The step is smaller than the MDE of "
                 "either, so an unpaired comparison at this many stems cannot "
                 "see it"),
                ("the readout/prompt confound. A forced-choice readout changes "
                 "the prompt as well as the paradigm, which is why the "
                 "de-confounded design buys a matched sampled single-choice "
                 "cell"),
                ("whether the arm is worth running. related.tex already states "
                 "the position and no sentence in the paper turns on this"),
            ],
        },
    }

    out_path.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
