"""The composition contest, and the calibration that makes it interpretable.

READ THIS BEFORE USING ANYTHING HERE.

A raw win rate from this contest has NO intrinsic chance level. The "best
single" is a post-hoc maximum over candidates, and where the two single biases
point similarly, run-to-run noise decides the contest at random -- so singles
win well over half of near-parallel cells even under perfect composition.

The chance level cannot be derived a priori. It depends on the geometry of the
model's own biases and the size of its own noise. It must be MEASURED by
replaying the identical contest (post-hoc maximum and all) on synthetic cells
where the truth is known by construction.

Reference endpoints from Rennard & Xypolopoulos (GPT-4o-mini, depth 2):
    additive truth  -> best-single still wins 40.3%
    collapse truth  -> best-single wins 84.3% (not 100%: noise sometimes tips
                       the realised vector toward the sum)
Observed 78.4% therefore rescales to index (78.4-40.3)/(84.3-40.3) = 0.87.

Never report a raw share without its endpoints.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .geometry import cosine, is_degenerate


@dataclass(frozen=True)
class ContestResult:
    collapsed: bool          # best single >= additive
    cos_additive: float
    cos_best_single: float
    winner_index: int        # which single won (the retained feature)
    margin: float            # |cos_single - cos_additive|
    degenerate: bool
    # False when the comparison has no meaning: the realised vector, the
    # additive predictor, or every single has zero norm, so at least one
    # cosine is undefined.
    #
    # This is NOT cosmetic. `c_best >= c_add` with c_add = nan evaluates to
    # False, which scores an UNDEFINED cell as an additive win. Measured on
    # Pew India: three K=3 cells have s_A + s_B exactly zero (two singles
    # pointing exactly opposite), and 64 of 888 K=3 run-to-run noise draws are
    # exactly zero. An undefined cell must be dropped, never awarded.
    defined: bool = True


def run_contest(realised: np.ndarray,
                singles: list[np.ndarray],
                pop_bias: np.ndarray | None = None,
                k: int | None = None) -> ContestResult:
    """Score one cell.

    realised : the realised pair (or triple) bias vector e_AB
    singles  : the model's own measured single-feature biases [e_A, e_B, ...]
    pop_bias : e_pop. If given, uses the CORRECTED additive predictor
               e_A + e_B - e_pop. The uncorrected form assumes e_pop = 0 and
               double-counts the population bias, which flatters additivity.
               The collapse hypothesis (e_AB = e_dom) contains no population
               term, so the correction touches only the additive arm and is
               strictly fairer to additivity.

    Report the uncorrected contest as primary (matching the original) and the
    corrected one as a robustness check. Both should give the same conclusion.
    """
    additive = np.sum(singles, axis=0).astype(float)
    if pop_bias is not None:
        # depth-d correction: subtract (d-1) * e_pop
        additive = additive - (len(singles) - 1) * np.asarray(pop_bias, float)

    c_add = cosine(realised, additive)
    c_singles = [cosine(realised, s) for s in singles]

    if np.isnan(c_add) or all(np.isnan(c) for c in c_singles):
        return ContestResult(
            collapsed=False, cos_additive=c_add, cos_best_single=float("nan"),
            winner_index=-1, margin=float("nan"),
            degenerate=is_degenerate(k) if k is not None else False,
            defined=False)

    best_i = int(np.nanargmax(c_singles))
    c_best = c_singles[best_i]

    return ContestResult(
        collapsed=bool(c_best >= c_add),
        cos_additive=c_add,
        cos_best_single=c_best,
        winner_index=best_i,
        margin=abs(c_best - c_add),
        degenerate=is_degenerate(k) if k is not None else False,
        defined=True,
    )


def calibration_endpoints(single_biases: list[list[np.ndarray]],
                          noise_pool: list[np.ndarray],
                          rng: np.random.Generator,
                          n_synth: int = 20_000,
                          construct_biases: list[list[np.ndarray]] | None = None,
                          ) -> tuple[float, float]:
    """Measure the contest's endpoints on synthetic cells with known truth.

    single_biases    : per-cell lists of the model's measured single biases.
                       These are the SCORING basis -- the tracers the contest
                       compares against, exactly as in the real contest.
    noise_pool       : MEASURED run-to-run deltas between repeated end-to-end
                       runs, scaled by 1/sqrt(2) (a delta carries both runs'
                       noise) and matched on option count K. NOT a noise model
                       -- the noise itself.
    construct_biases : optional second set of tracers, index-aligned with
                       `single_biases` but measured from a DISJOINT set of
                       runs. See below. Default None reproduces the original
                       shared-tracer replay.

    Returns (additive_truth_rate, collapse_truth_rate).

    WHY `construct_biases` EXISTS

    With it left None, each synthetic realised vector is built out of the very
    tracers it is then scored against:

        synth = sum(tracers) + eta      scored against tracers
        synth = dom(tracers)  + eta     scored against tracers

    The tracers' own estimation noise therefore appears identically on both
    sides and cancels in the cosine. The real contest has no such sharing --
    the realised pair is a separate generation that does not contain the
    tracers' noise -- so the synthetic vectors are systematically better
    aligned with their tracers than real ones are. That biases BOTH endpoints.

    Passing tracers measured on disjoint runs removes the sharing. The fix is
    applied SYMMETRICALLY, to the additive and collapse arms alike: fixing only
    one arm would move the index in a direction chosen by the implementer. The
    two arms push the index opposite ways (the additive endpoint rises, the
    collapse endpoint falls), so the net effect is not predictable in advance
    and must not be read as confirming anything.

    If you have not run repeat generations, you cannot call this, and you
    cannot interpret your results. Run the repeats.
    """
    if not noise_pool:
        raise ValueError(
            "empty noise pool: run repeated end-to-end generations first. "
            "Endpoints must come from measured run-to-run variation."
        )
    if construct_biases is not None and len(construct_biases) != len(single_biases):
        raise ValueError(
            f"construct_biases must be index-aligned with single_biases: "
            f"{len(construct_biases)} vs {len(single_biases)}")

    add_wins = add_n = coll_wins = coll_n = 0
    for _ in range(n_synth):
        i = rng.integers(len(single_biases))
        cell = single_biases[i]
        # The truth is built from `build`; the contest scores against `cell`.
        # When they are the same object this is the original shared-tracer
        # replay, kept as the default so existing callers are unchanged.
        build = cell if construct_biases is None else construct_biases[i]
        eta = noise_pool[rng.integers(len(noise_pool))]
        if eta.shape != cell[0].shape or build[0].shape != cell[0].shape:
            continue  # option-count mismatch; matching is the caller's job

        # additive truth
        synth_add = np.sum(build, axis=0) + eta
        res = run_contest(synth_add, cell)
        if res.defined:
            add_n += 1
            add_wins += res.collapsed

        # collapse truth: dominant = larger-norm single, identified on the
        # basis the truth is built from, since that is what "the model used
        # the dominant feature" means here.
        dom = max(build, key=lambda x: np.linalg.norm(x))
        synth_coll = dom + eta
        res = run_contest(synth_coll, cell)
        if res.defined:
            coll_n += 1
            coll_wins += res.collapsed

    if not add_n or not coll_n:
        raise ValueError(
            "no defined synthetic cells: every draw had a zero-norm realised "
            "vector or additive predictor. Endpoints are not measurable here.")
    # Denominators are the DEFINED draws, not n_synth. Dividing by n_synth
    # would quietly deflate both endpoints by the skip rate.
    return add_wins / add_n, coll_wins / coll_n


def collapse_index(observed_rate: float,
                   additive_endpoint: float,
                   collapse_endpoint: float) -> float:
    """Rescale an observed share onto 0 = perfect composition, 1 = pure collapse.

    Raw rates are incomparable across models, paradigms and depths. The index
    is the only thing that should be compared.
    """
    span = collapse_endpoint - additive_endpoint
    if abs(span) < 1e-9:
        raise ValueError("degenerate endpoints; contest carries no information")
    return (observed_rate - additive_endpoint) / span


def random_dimension_null(realised: np.ndarray,
                          unrelated_biases: list[np.ndarray]) -> float:
    """Null floor for cosine similarity.

    Draw the bias of a single profile from a dimension NOT in the pair, on the
    same question. In the original this scores median cosine 0.84 -- a high
    floor that is itself diagnostic, reflecting a shared population-level bias
    present in every conditioned output. Subtracting e_pop from both sides
    collapses the null from 0.84 to 0.28.

    Absolute cosines are uninterpretable without this.
    """
    return float(np.nanmedian([cosine(realised, b) for b in unrelated_biases]))
