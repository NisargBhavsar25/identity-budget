#!/usr/bin/env python
"""Minimal reproduction: the planted-truth replay, on synthetic data, no GPU, no Pew.

Run:  uv run python scripts/reproduce_minimal.py        (no arguments, no network)
Exit: 0 if the self-verification passes, 1 if it fails. Measured runtime: 1.3 s
      wall clock (1.1 s of compute, the rest interpreter start) on an Apple
      M-series laptop, single core, numpy only -- well inside the 30 s budget
      item 8.7 asks for. `tests/test_reproduce_minimal.py` is about 8 s.

WHAT THIS DEMONSTRATES

One mechanism, end to end, and it is the one every budget number in the paper
rests on:

  (a) Regress an ESTIMATED pair vector on two ESTIMATED single-feature vectors
      and least squares returns coefficients pulled toward zero by the noise in
      its own regressors. The pull is errors-in-variables attenuation. It is not
      small, and at one generation per profile it is most of the measurement.
  (b) So a raw budget cannot be read. Plant two truths a whole dimension apart
      -- pure collapse (budget 1) and perfect additivity (budget 2) -- push both
      through the IDENTICAL pipeline, and at a cheap density the two come back
      almost on top of each other. The measurement carries almost no
      information about the truth that produced it. Note WHERE they pile up:
      toward zero under the `exact` baseline, and toward 2/3 under `shared`,
      which is the budget that variant returns from pure noise (t = e_t - e_0,
      u = e_A - e_0, v = e_B - e_0 at equal variances gives alpha = beta = 1/3;
      see run_generation_factorial.py's docstring). "Attenuated toward zero" is
      the right description of the coefficients, not of the printed budget.
  (c) But the attenuation is MEASURABLE, because the truth of a plant is known
      by construction. The two plants give two points of a line; a third,
      HELD-OUT plant at an intermediate budget is then de-attenuated through
      that line and lands back near its own planted truth.

(c) is the whole claim. (a) and (b) are why it is needed.

WHY A THIRD PLANT. Inverting the two plants the line was fitted through is
algebraically exact -- the line passes through them by construction, so
recovering 1.00 and 2.00 proves only that the arithmetic is the arithmetic.
Those two rows are printed, marked `*`, and are a consistency check and nothing
more. The row that can fail is the held-out plant at budget 1.5, which the line
never saw. Its recovery is the assertion this script exits on.

WHAT THE EXIT STATUS CHECKS, and why it is two conditions and not one. See
`verify`. Accuracy within tolerance at the dear density is the headline
condition, but on its own it does not test the inversion at all: mutation
testing showed that disabling de-attenuation entirely left every dear-density
row inside the tolerance. The second condition -- the corrected budget must be
strictly closer to the planted truth than the raw one -- is the one a missing
correction cannot satisfy.

WHAT THIS DOES NOT DEMONSTRATE

It does not reproduce any number in the paper, and it is not evidence for any
claim about any model or about Indian identity categories. The instrument here
is SYNTHESISED: baseline distributions, single-feature steering vectors and the
run-to-run noise pool are all manufactured in this file at a regime chosen to
make the mechanism visible. The paper's numbers come from measured generations
against committed artefacts under `results/`, which the anonymised mirror does
not ship. This script reproduces the paper's MECHANISM on synthetic data where
the truth is known by construction; it does not reproduce the paper's NUMBERS.
Overclaiming that distinction would be worse than this script not existing.

WHAT IS IMPORTED RATHER THAN REIMPLEMENTED

The estimator and the replay loop are the repository's, unmodified:

  planted_replay.ArmReplay.draws / .fits   the replay, both baseline variants
  idcollapse.geometry.decompose_with_residual   the per-cell estimator + gate
  idcollapse.groundtruth._simplex_project       the clip back onto the simplex
  run_planted_additive.two_point_calibration    the committed de-attenuation
  run_planted_additive.{ADDITIVE,COLLAPSE}_TRUTH, PLANTS_BY_TRUTH, LOOSE
                                                the two truths, the (alpha,
                                                beta) each is planted as, and
                                                the pre-registered tolerance
  run_collapse_floor.stem_boot / MDE_MULTIPLIER  stem-clustered CI (rule 4)
                                                 and the MDE scale (rule 7)

`run_planted_additive.jitter` and `_simplex_project` are reached through the
inherited `draws`, which is the point: the noise injection and the simplex clip
are theirs too, not retyped here.

`ArmReplay.__init__` reads committed artefacts -- every generation record plus a
per-cell CSV under `results/` -- so it cannot be constructed here. `SyntheticReplay`
subclasses it and replaces ONLY the constructor, setting the same attribute set
from synthetic inputs, and inherits `draws` and `fits` verbatim. A reproduction
that reimplemented the estimator would prove nothing about this repository.

NO DATA AND NO NETWORK. Nothing here reads `data/raw/` or `results/`. The import
chain's module level is pathlib constants only: the two `pyreadstat.read_sav`
calls it can reach (`run_planted_additive.human_side`,
`run_collapse_floor`) are inside functions this script never calls, and the
human side of the replay is switched off (`hpop`/`h1`/`h2` are None).

WHAT A READER SHOULD CONCLUDE IF IT PASSES

That the de-attenuation in this paper is a measurement and not a fudge factor:
on data where the answer is known, the correction built from two planted truths
recovers a third it was not fitted to, at two noise densities whose corrections
differ by a factor of four (exact) to eight (shared). Nothing about whether the
paper applied it to the right vectors, or about what the real instrument's
attenuation is -- that is what the committed artefacts are for.
"""
from __future__ import annotations

import hashlib
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from planted_replay import ArmReplay
from run_collapse_floor import MDE_MULTIPLIER, stem_boot
from run_planted_additive import (ADDITIVE_TRUTH, COLLAPSE_TRUTH, LOOSE,
                                  PLANTS_BY_TRUTH, two_point_calibration)

from idcollapse.groundtruth import _simplex_project

# ---------------------------------------------------------------------------
# Seeds. One constant; everything else derives from it the way the repository's
# per-record sampler seeds do -- sha256(seed : record_id) -- so a density/variant
# cell draws independently while one number controls the whole run.
# ---------------------------------------------------------------------------
SEED = 20261014


def derive_seed(seed: int, *parts: str) -> int:
    """sha256(seed : part : part ...) as a 63-bit integer. Pure."""
    h = hashlib.sha256(":".join((str(seed),) + parts).encode()).hexdigest()
    return int(h[:16], 16) >> 1


# ---------------------------------------------------------------------------
# The synthetic instrument. SYNTHESISED, not measured -- see the docstring.
#
# The regime is picked analytically, not by trial: a delta drawn at N_EFF has
# per-option sd sqrt(p(1-p)/N_EFF), so with K_OPTIONS near-balanced its norm is
# about sqrt(sum p(1-p) / N_EFF) = 0.051. STEER_NORM is then set to put the
# single-feature SNR at about 0.5 at one generation and about 0.5*sqrt(24) = 2.5
# at twenty-four. Those two numbers are the cheap and dear densities: a regime
# where attenuation dominates, and one where it is a visible but modest
# correction. They are properties of the synthetic instrument, chosen to make
# the mechanism legible; they are not estimates of anything.
# ---------------------------------------------------------------------------
N_STEMS = 10            # synthetic question stems (the bootstrap's clusters)
K_OPTIONS = 5           # response options; >= MIN_K_FOR_DECOMPOSITION = 4
DIM_A_LEVELS = 4        # levels of the first identity dimension
DIM_B_LEVELS = 3        # levels of the second
N_EFF = 300             # effective sample size of ONE synthetic generation
POOL_SIZE = 256         # surrogate run-to-run deltas per depth, per K
STEER_NORM = 0.026      # L2 norm of each single-feature steering vector
BASELINE_CONC = 8.0     # Dirichlet concentration for the population baseline
REPS = 8                # replications of the cell set per planted truth
N_BOOT = 2000           # stem-clustered bootstrap resamples (the repo default)
N_CELLS = N_STEMS * DIM_A_LEVELS * DIM_B_LEVELS

# (name, r_pop, r_single, r_pair): how many generations were bought at each
# depth. The dear row is the paper's committed basis (24 singles, 4 pairs); the
# cheap row is one generation everywhere, the regime of item 17's factorial.
CHEAP = "cheap"
DEAR = "dear"
DENSITIES = ((CHEAP, 1, 1, 1), (DEAR, 24, 24, 4))

# The two committed truths plus one held-out point. The held-out plant walks the
# path run_planted_additive.PLANT_PATH_NOTE names -- alpha fixed at 1, beta swept
# -- which is the path the two-point de-attenuation actually interpolates.
HELDOUT = (1.0, 0.5)
PLANTS = (
    ("collapse", PLANTS_BY_TRUTH[COLLAPSE_TRUTH], COLLAPSE_TRUTH, True),
    ("additive", PLANTS_BY_TRUTH[ADDITIVE_TRUTH], ADDITIVE_TRUTH, True),
    ("held-out", HELDOUT, float(sum(HELDOUT)), False),
)

# TOLERANCE. Imported, not chosen here: run_planted_additive.LOOSE is 0.40, set
# in that file at the width of the committed human budget interval (1.607 to
# 1.818) "rather than chosen to pass". Reusing it means this script is held to
# the same resolution the pre-registration already committed to, and means the
# number cannot have been tuned after seeing this script's output. It applies at
# the DEAR density only: the cheap density is the demonstration that a cheap
# measurement does not identify the budget, so requiring it to recover one would
# be requiring the opposite of the finding.
TOLERANCE = LOOSE

# Below this the two-point line is flat and inversion is division by noise.
# Refusing is the honest answer; a huge recovered budget is not.
MIN_SLOPE = 1e-3


class Instrument:
    """A synthetic instrument, in the shape `ArmReplay.draws` consumes.

    pop0:  {item: (mean, per_option_var, n_runs)}
    d1:    {(level, item): (mean, per_option_var, n_runs)}
    d2:    {(pair_key, item): (mean, per_option_var, n_runs)}
    pools: {depth: {K: array of single-run delta vectors}}
    cells: [(pair_key, item, stem, K, alpha, beta)]
    """

    def __init__(self, pop0, d1, d2, pools, cells):
        self.pop0, self.d1, self.d2 = pop0, d1, d2
        self.pools, self.cells = pools, cells


def synthetic_instrument(seed: int = SEED) -> Instrument:
    """Build the whole instrument from `seed`. Pure: same seed, same arrays.

    The steering vectors are mean-zero directions of fixed norm added to the
    baseline and clipped back with the repository's own `_simplex_project`, so
    the realised steering is exactly what `draws` will recompute as vA - pm.
    """
    rng = np.random.default_rng(derive_seed(seed, "instrument"))
    items = [f"S{i:02d}" for i in range(N_STEMS)]
    a_levels = [f"dimA={i}" for i in range(DIM_A_LEVELS)]
    b_levels = [f"dimB={i}" for i in range(DIM_B_LEVELS)]

    pop0, d1, d2, cells = {}, {}, {}, []
    for item in items:
        pm = rng.dirichlet(np.full(K_OPTIONS, BASELINE_CONC))
        var = pm * (1.0 - pm) / N_EFF          # one generation's per-option var
        pop0[item] = (pm, var, 1)              # n_runs patched per density below
        for lvl in a_levels + b_levels:
            d = rng.normal(size=K_OPTIONS)
            d -= d.mean()                      # steering cannot change the total
            d *= STEER_NORM / np.linalg.norm(d)
            v, _clipped = _simplex_project(pm + d)
            d1[(lvl, item)] = (v, v * (1.0 - v) / N_EFF, 1)
        for la in a_levels:
            for lb in b_levels:
                key = f"{la}|{lb}"
                pair = _simplex_project(pm + (d1[(la, item)][0] - pm)
                                        + (d1[(lb, item)][0] - pm))[0]
                d2[(key, item)] = (pair, pair * (1.0 - pair) / N_EFF, 1)
                cells.append((key, item, item, K_OPTIONS, 0.0, 0.0))

    # The noise pool, built the way run_planted_additive.noise_pool builds the
    # measured one: (run_i - run_j)/sqrt(2), which carries ONE run's variance.
    # Measured there, manufactured here -- this is the synthesis.
    pools = {}
    for depth in (0, 1, 2):
        prng = np.random.default_rng(derive_seed(seed, "pool", str(depth)))
        rows = []
        for _ in range(POOL_SIZE):
            pm = pop0[items[prng.integers(len(items))]][0]
            a = prng.multinomial(N_EFF, pm) / N_EFF
            b = prng.multinomial(N_EFF, pm) / N_EFF
            rows.append((a - b) / np.sqrt(2.0))
        pools[depth] = {K_OPTIONS: np.array(rows)}
    return Instrument(pop0, d1, d2, pools, cells)


class SyntheticReplay(ArmReplay):
    """`ArmReplay` with its artefact-reading constructor replaced, nothing else.

    The inherited `draws` and `fits` are the repository's replay and the
    repository's estimator, used verbatim. Only the attributes they read are
    manufactured. `want_human` has no analogue here, so the human side is None
    and `sides` is model-only.
    """

    def __init__(self, inst: Instrument, density, *, cgate: float = 0.95):
        name, r_pop, r_single, r_pair = density
        self.slug = f"synthetic::{name}"
        self.label = f"synthetic instrument, {name} density"
        self.cells_path = None
        self.cgate = float(cgate)
        self.pop0 = {i: (m, v, r_pop) for i, (m, v, _r) in inst.pop0.items()}
        self.d1 = {k: (m, v, r_single) for k, (m, v, _r) in inst.d1.items()}
        self.d2 = {k: (m, v, r_pair) for k, (m, v, _r) in inst.d2.items()}
        self.pool0, self.pool1, self.pool2 = (inst.pools[0], inst.pools[1],
                                              inst.pools[2])
        self.cells = inst.cells
        self.hpop = self.h1 = self.h2 = None
        self.sides = ["model"]


# ---------------------------------------------------------------------------
# The analysis. Pure functions; unit-tested in tests/test_reproduce_minimal.py
# on input whose answer is known by construction.
# ---------------------------------------------------------------------------

def measure(replay, plant, variant, rng, *, reps=REPS, n_boot=N_BOOT):
    """Median recovered budget over `reps` passes, stem-clustered (rule 4).

    `replay.fits` is the imported loop; everything here is the aggregation.
    """
    a_true, b_true = plant
    stems, al, be, clip = replay.fits("model", a_true, b_true, variant, reps, rng)
    if not al:
        return None
    got = stem_boot(stems, np.asarray(al) + np.asarray(be), rng, n=n_boot,
                    stat=np.median)
    got["clip_rate"] = clip
    got["n_fits"] = len(al)
    return got


def invert(measured: float, cal: dict) -> float | None:
    """De-attenuate: the budget whose measurement is `measured` on line `cal`.

    The inverse of `two_point_calibration`'s line. None when the line is flat,
    because a flat calibration means the measurement did not identify the
    budget and inverting it would manufacture a number.
    """
    slope = float(cal["slope"])
    if not np.isfinite(slope) or abs(slope) < MIN_SLOPE:
        return None
    return (float(measured) - float(cal["intercept"])) / slope


def naive_gap(collapse, additive) -> dict:
    """How far apart two measurements of truths one dimension apart came back.

    `mde` is the minimum detectable gap at MDE_MULTIPLIER (rule 7): a gap below
    it is not distinguishable from no gap at all, which is the claim in (b).
    """
    se = float(np.hypot(collapse["se"], additive["se"]))
    gap = float(additive["point"] - collapse["point"])
    truth_gap = ADDITIVE_TRUTH - COLLAPSE_TRUTH
    return {"gap": gap, "se": se, "mde": MDE_MULTIPLIER * se,
            "truth_gap": truth_gap, "retained": gap / truth_gap,
            "resolved": abs(gap) > MDE_MULTIPLIER * se}


def verify(rows, tol: float = TOLERANCE) -> list:
    """Rows that fail. Empty list means pass. Pure. Two conditions:

    (i)  ACCURACY, at the dear density only: |recovered - truth| <= tol.
    (ii) IMPROVEMENT, at every density: the de-attenuated budget is strictly
         closer to the planted truth than the raw one was.

    (ii) exists because (i) alone does not test the inversion. Mutation-testing
    found this: with `invert` replaced by `return measured` -- no de-attenuation
    whatsoever -- every dear-density row still sat inside tol 0.40 (the worst,
    shared/additive, missed by 0.349), so the script passed while demonstrating
    nothing. At the dear density the attenuation is a modest correction, and a
    tolerance set wide enough to absorb the two-point line's own nonlinearity is
    necessarily wide enough to absorb the correction itself. (ii) is the
    condition the correction cannot satisfy by being absent.

    (ii) is deliberately NOT density-gated. The cheap density is excluded from
    (i) because inverting a slope near 0.1 multiplies the measurement's error
    tenfold and the recovered interval is useless even when the point lands
    close -- which is the paper's own position on cheap budgets. But the
    correction must still HELP there, and it does, by a wide margin.
    """
    bad = []
    for r in rows:
        rec = r["recovered"]
        if rec is None or not np.isfinite(rec):
            bad.append(dict(r, why="no recovered value (flat calibration)"))
            continue
        raw_err, rec_err = abs(r["measured"] - r["truth"]), abs(rec - r["truth"])
        if r["density"] == DEAR and rec_err > tol:
            bad.append(dict(r, why=f"error {rec_err:.4f} > tol {tol:.4f}"))
        elif rec_err >= raw_err:
            bad.append(dict(r, why=f"correction did not help: raw error "
                                   f"{raw_err:.4f}, corrected {rec_err:.4f}"))
    return bad


def run(seed: int = SEED, *, calibrate_fn=two_point_calibration):
    """The whole experiment. Returns (rows, gaps). No I/O of any kind.

    `calibrate_fn` is injected so a test can corrupt the calibration without
    editing this file; it must have `two_point_calibration`'s signature.
    """
    inst = synthetic_instrument(seed)
    rows, gaps = [], {}
    for density in DENSITIES:
        name = density[0]
        replay = SyntheticReplay(inst, density)
        for variant in ("exact", "shared"):
            rng = np.random.default_rng(derive_seed(seed, name, variant))
            meas = {p: measure(replay, plant, variant, rng)
                    for p, plant, _t, _e in PLANTS}
            if any(m is None for m in meas.values()):
                raise RuntimeError(f"no fits survived at {name}/{variant}")
            cal = calibrate_fn(meas["collapse"]["point"],
                               meas["additive"]["point"])
            gaps[(name, variant)] = naive_gap(meas["collapse"], meas["additive"])
            for p, _plant, truth, is_endpoint in PLANTS:
                rows.append({
                    "density": name, "variant": variant, "plant": p,
                    "truth": truth, "measured": meas[p]["point"],
                    "ci": meas[p]["ci"], "mde": meas[p]["mde"],
                    "clip_rate": meas[p]["clip_rate"],
                    "n_fits": meas[p]["n_fits"],
                    "slope": float(cal["slope"]),
                    "intercept": float(cal["intercept"]),
                    "recovered": invert(meas[p]["point"], cal),
                    "endpoint": is_endpoint,
                })
    return rows, gaps


def main(*, seed: int = SEED, calibrate_fn=two_point_calibration,
         tol: float = TOLERANCE, log=print) -> int:
    t0 = time.time()
    rows, gaps = run(seed, calibrate_fn=calibrate_fn)
    log("=" * 72)
    log("MINIMAL REPRODUCTION -- planted-truth replay on a SYNTHETIC instrument")
    log("  imported: ArmReplay.draws/.fits, decompose_with_residual,")
    log("            two_point_calibration, stem_boot  (the estimator is theirs)")
    log("  SYNTHESISED HERE: baseline, steering vectors, run-to-run noise pool")
    log(f"  {N_STEMS} stems x {N_CELLS // N_STEMS} cells x {REPS} reps, "
        f"K={K_OPTIONS}, one generation = n_eff {N_EFF}")
    log("  reproduces the paper's MECHANISM, not any of the paper's NUMBERS")
    log("=" * 72)
    log(f"{'density':<7} {'variant':<7} {'plant':<9} {'truth':>6} "
        f"{'measd':>7} {'slope':>6} {'recovd':>7}  err")
    for r in rows:
        rec = r["recovered"]
        mark = "*" if r["endpoint"] else " "
        got = "   --  " if rec is None else f"{rec:7.3f}"
        err = "  n/a" if rec is None else f"{rec - r['truth']:+.3f}"
        log(f"{r['density']:<7} {r['variant']:<7} {r['plant']:<9} "
            f"{r['truth']:6.2f} {r['measured']:7.3f} {r['slope']:6.3f} "
            f"{got}{mark} {err}")
    log("  * calibration endpoint: inverted exactly by construction, not a test")
    log("naive reading: a raw budget keeps only `retained` of the truth's spread")
    for (name, variant), g in gaps.items():
        verdict = "resolved" if g["resolved"] else "UNRESOLVED vs MDE"
        log(f"  {name:<5} {variant:<7} truths {g['truth_gap']:.2f} apart -> measured "
            f"{g['gap']:+.3f}, retained {g['retained']:5.1%} "
            f"(MDE {g['mde']:.3f}, {verdict})")
    bad = verify(rows, tol)
    log(f"gate: dear-density |recovered - truth| <= {tol:.2f} (LOOSE), and the "
        f"correction must help at both")
    log(f"runtime {time.time() - t0:.1f}s")
    if bad:
        log(f"FAIL -- {len(bad)} row(s) failed verification:")
        for r in bad[:6]:
            log(f"  {r['density']}/{r['variant']}/{r['plant']}: {r['why']}")
        return 1
    log("PASS -- dear-density recovery within tolerance, and the correction "
        "strictly helped at both densities")
    return 0


if __name__ == "__main__":
    sys.exit(main())
