"""Unit tests for the projection x regressor-noise ablation.

The calibration machinery is exactly the kind of code that silently returns
plausible wrong numbers (CLAUDE.md), and this ablation is asked to adjudicate a
reviewer's objection to a published number, so every claim it makes is tested on
synthetic input where the answer is known by construction:

(a) the committed corner of the square -- (projected, noisy) -- returns
    BIT-IDENTICAL stems, values and clip rate to `run_planted_additive.plant_fits`
    given the same generator, on both sides. Without this the ablation is a
    near-copy of the committed replay and nothing it reports about the committed
    number means anything.
(b) an interior planted truth with exact regressors and a noiseless regressand
    recovers the planted budget EXACTLY, including 2.0 for the additive plant.
(c) the drop-if-clipped branch drops exactly the cells constructed to leave the
    simplex, and no others, with the clip and drop rates to match.
(d) the `exact` arm really does not resample the regressors.
(e) the shortfall decomposition is the arithmetic it claims to be, on hand-built
    corner values.

Everything here is synthetic. Nothing reads the Pew microdata or the generations,
so these tests run on a clone that has neither.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

import run_attenuation_ablation as aa
from run_attenuation_ablation import (PROJECTIONS, REGRESSORS, ablation_fits,
                                      ablation_rng, paired_stem_boot,
                                      shortfall_decomposition)
from run_planted_additive import ADDITIVE_TRUTH, PlantSetup, plant_fits

K = 5
ADDITIVE = (1.0, 1.0)


# --------------------------------------------------------------------------
# synthetic setups
# --------------------------------------------------------------------------

def _noise_pool(rng, k=K, n=400):
    """A measured-delta pool of the shape `jitter` expects: mean-zero rows."""
    d = rng.normal(0.0, 0.01, size=(n, k))
    return {k: d - d.mean(axis=1, keepdims=True)}


def _interior_setup(n_cells=12, seed=11, *, off_simplex=0):
    """A PlantSetup whose planted truths are interior, except `off_simplex` cells.

    The steering vectors are small and mean-zero, so pm + sA + sB stays strictly
    positive and `_simplex_project` is a no-op -- which is what makes the budget
    recoverable exactly. The `off_simplex` cells are built DELIBERATELY invalid by
    driving one option far negative, and their keys are returned so the
    drop-if-clipped branch can be checked against a known list.

    Both sides are populated from the same vectors so that the model and human
    limbs of `ablation_fits` are exercised on comparable input.
    """
    rng = np.random.default_rng(seed)
    pm = np.full(K, 1.0 / K)
    cells, d1, h1, h2, clipped_keys = [], {}, {}, {}, []
    pop = {}
    hpop = {}
    for i in range(n_cells):
        item, stem = f"Q{i}", f"S{i % 4}"
        a_key, b_key = f"dimA={i}", f"dimB={i}"
        invalid = i < off_simplex
        if invalid:
            # one option pushed negative by BOTH features at once, which is the
            # real mechanism: two steering vectors agreeing on a direction. They
            # push the SAME option down but different options up, so the pair
            # stays clear of the collinearity gate and the cell is dropped by the
            # clip branch rather than by the fit refusing to identify it.
            sA = np.zeros(K)
            sA[0], sA[1] = -0.15, 0.15
            sB = np.zeros(K)
            sB[0], sB[2] = -0.15, 0.15
        else:
            sA = rng.normal(0.0, 0.02, K)
            sA -= sA.mean()
            sB = rng.normal(0.0, 0.02, K)
            sB -= sB.mean()
            # ORTHOGONALISED, deliberately. Two random mean-zero vectors in K=5
            # occasionally land near-collinear, and then the FIT drops the cell
            # at the gate -- which would make the retained-cell counts these
            # tests assert on depend on the seed rather than on the factor under
            # test. Orthogonal tracers keep the gate far away even once noise is
            # added, so a missing cell can only be a missing cell.
            sB -= (sB @ sA) / (sA @ sA) * sA
        vA, vB = pm + sA, pm + sB
        assert (vA > 0).all() and (vB > 0).all()
        if invalid:
            clipped_keys.append(f"{a_key}|{b_key}|{item}")
            assert (pm + sA + sB).min() < 0
        else:
            assert (pm + sA + sB).min() > 0
        cos = float(np.dot(sA, sB) / (np.linalg.norm(sA) * np.linalg.norm(sB)))
        assert abs(cos) < 0.95, (
            "a near-collinear basis is dropped by the FIT, which would confound "
            "the cell counts these tests assert on", i, cos)
        pop[item] = (pm, np.zeros(K), 4)
        hpop[item] = (pm, 3432.0)
        d1[(a_key, item)] = (vA, np.zeros(K), 24)
        d1[(b_key, item)] = (vB, np.zeros(K), 24)
        h1[(a_key, item)] = (vA, 3432.0)
        h1[(b_key, item)] = (vB, 3432.0)
        h2["|".join(sorted((a_key, b_key))), item] = (None, 90.0)
        cells.append((f"{a_key}|{b_key}", item, stem, K))
    setup = PlantSetup(d1=d1, pool1=_noise_pool(rng), pool2=_noise_pool(rng),
                       R1=24, R2=4, cells=cells, hpop=hpop, h1=h1, h2=h2,
                       cgate=0.95)
    return setup, pop, clipped_keys


# --------------------------------------------------------------------------
# (a) the committed corner IS the committed replay
# --------------------------------------------------------------------------

@pytest.mark.parametrize("side", ["model", "human"])
def test_committed_corner_is_bit_identical(side):
    """(projected, noisy) must be `plant_fits`, draw for draw.

    A second copy of the replay loop is this repository's recorded defect class,
    so the generalisation is only admissible if it collapses EXACTLY onto the
    committed loop at the committed settings -- not approximately, and not up to
    a tolerance. Both generators start from the same seed, so any difference in
    the number or order of draws shows up as a difference in the values.
    """
    setup, pop, _ = _interior_setup(off_simplex=3)
    want = plant_fits(setup, side, pop, ADDITIVE, 3,
                      np.random.default_rng(404))
    got = ablation_fits(setup, side, pop, ADDITIVE, 3,
                        np.random.default_rng(404),
                        projection="projected", regressor="noisy")
    assert got.stems == want[0]
    assert got.values == want[1]
    assert got.clip_rate == want[2]
    assert got.drop_rate == 0.0


@pytest.mark.parametrize("side", ["model", "human"])
def test_committed_corner_is_not_vacuously_identical(side):
    """The bit-identity above must be a real comparison, not two empty lists."""
    setup, pop, _ = _interior_setup(off_simplex=3)
    got = ablation_fits(setup, side, pop, ADDITIVE, 3,
                        np.random.default_rng(404))
    assert len(got.values) == 3 * len(setup.cells)
    assert got.clip_rate == pytest.approx(3 / 12)


# --------------------------------------------------------------------------
# (b) an interior truth with exact regressors comes back exactly
# --------------------------------------------------------------------------

@pytest.mark.parametrize("side", ["model", "human"])
def test_interior_exact_recovers_the_planted_budget(monkeypatch, side):
    """Interior plant + exact regressors + noiseless regressand -> exactly 2.0.

    This is the known-answer test the ablation rests on. With no cell off the
    simplex there is nothing to clip, with exact regressors there is no
    errors-in-variables attenuation, and with the regressand draw replaced by the
    identity there is no sampling noise, so the fit is solving
    a*sA + b*sB ~ alpha*sA + beta*sB with a non-collinear basis. Anything other
    than the planted budget is a bug in the replay, not an estimate.
    """
    monkeypatch.setattr(aa, "_draw", lambda p, n, rng: p)
    monkeypatch.setattr(aa, "jitter", lambda p, pool, k, r, rng: p)
    setup, pop, _ = _interior_setup(off_simplex=0)
    for projection in PROJECTIONS:
        got = ablation_fits(setup, side, pop, ADDITIVE, 1,
                            np.random.default_rng(7),
                            projection=projection, regressor="exact")
        assert len(got.values) == len(setup.cells)
        assert got.values == pytest.approx([ADDITIVE_TRUTH] * len(got.values),
                                           abs=1e-9)


@pytest.mark.parametrize("plant", [(1.0, 0.0), (1.0, 0.5), (0.75, 0.75)])
def test_interior_exact_recovers_any_planted_budget(monkeypatch, plant):
    """Not only 2.0: the identity holds along the whole plant path.

    A loop that happened to return 2 for the additive plant alone would pass the
    test above while mis-scaling every other truth, which is precisely how a
    calibration returns a plausible wrong number.
    """
    monkeypatch.setattr(aa, "_draw", lambda p, n, rng: p)
    setup, pop, _ = _interior_setup(off_simplex=0)
    got = ablation_fits(setup, "human", pop, plant, 1,
                        np.random.default_rng(7), regressor="exact")
    assert got.values == pytest.approx([sum(plant)] * len(got.values), abs=1e-9)


# --------------------------------------------------------------------------
# (c) the drop-if-clipped branch drops exactly the invalid cells
# --------------------------------------------------------------------------

@pytest.mark.parametrize("side", ["model", "human"])
def test_unclipped_drops_exactly_the_off_simplex_cells(side):
    """`unclipped` must retain the complement of the constructed invalid set.

    Four of twelve cells are built so that pm + sA + sB has a negative component.
    The projected arm must score all twelve and the unclipped arm exactly the
    other eight -- identified by stem, since the invalid cells are the first four
    and so carry known stems.
    """
    setup, pop, clipped_keys = _interior_setup(off_simplex=4)
    assert len(clipped_keys) == 4
    full = ablation_fits(setup, side, pop, ADDITIVE, 1,
                         np.random.default_rng(3), projection="projected")
    kept = ablation_fits(setup, side, pop, ADDITIVE, 1,
                         np.random.default_rng(3), projection="unclipped")
    assert len(full.values) == 12
    assert len(kept.values) == 8
    assert full.clip_rate == pytest.approx(4 / 12)
    assert kept.clip_rate == pytest.approx(4 / 12), (
        "the clip RATE is a property of the plant and the cells, so it must not "
        "change when the clipped cells are dropped")
    assert kept.drop_rate == pytest.approx(4 / 12)
    assert full.drop_rate == 0.0
    assert sum(full.clipped_flags) == 4
    assert not any(kept.clipped_flags)
    # the four invalid cells are cells 0..3, whose stems are S0..S3; the kept set
    # must contain the stems of cells 4..11 only, with cell i carrying stem
    # S(i mod 4), so every stem survives but four fits are gone.
    assert sorted(kept.stems) == sorted(f"S{i % 4}" for i in range(4, 12))
    assert set(full.shrinkage) == set(clipped_keys)
    assert all(0.0 < v < 1.0 for v in full.shrinkage.values()), (
        "clipping must shorten the planted effect strictly, which is the whole "
        "mechanism on trial")


def test_no_clipping_means_the_two_projection_arms_are_identical():
    """With every cell interior, the ablation's first factor must do nothing.

    A drop branch that fired on an interior cell would silently shrink the
    unclipped arm's cell set and make the projection component an artefact of
    the filter rather than of clipping.
    """
    setup, pop, clipped = _interior_setup(off_simplex=0)
    assert clipped == []
    a = ablation_fits(setup, "human", pop, ADDITIVE, 2,
                      np.random.default_rng(5), projection="projected")
    b = ablation_fits(setup, "human", pop, ADDITIVE, 2,
                      np.random.default_rng(5), projection="unclipped")
    assert a.values == b.values
    assert a.clip_rate == b.clip_rate == 0.0
    assert b.drop_rate == 0.0
    assert b.shrinkage == {}


# --------------------------------------------------------------------------
# (d) `exact` does not resample the regressors
# --------------------------------------------------------------------------

@pytest.mark.parametrize("side", ["model", "human"])
def test_exact_regressors_are_not_redrawn(monkeypatch, side):
    """Under `exact`, no draw may touch the regressors.

    Checked by counting calls: with the regressand draw stubbed out, an `exact`
    pass must make ZERO calls to either sampler, while the committed `noisy` pass
    makes two per cell. A loop that drew and then discarded would pass a
    value-based test and still move the generator, desynchronising every
    downstream arm.
    """
    calls = {"draw": 0, "jitter": 0}

    def count_draw(p, n, rng):
        calls["draw"] += 1
        return p

    def count_jitter(p, pool, k, r, rng):
        calls["jitter"] += 1
        return p

    monkeypatch.setattr(aa, "_draw", count_draw)
    monkeypatch.setattr(aa, "jitter", count_jitter)
    setup, pop, _ = _interior_setup(off_simplex=0)
    n = len(setup.cells)

    ablation_fits(setup, side, pop, ADDITIVE, 1, np.random.default_rng(1),
                  regressor="exact")
    assert calls["draw"] + calls["jitter"] == n, (
        "exact must draw the REGRESSAND once per cell and nothing else", calls)

    calls["draw"] = calls["jitter"] = 0
    ablation_fits(setup, side, pop, ADDITIVE, 1, np.random.default_rng(1),
                  regressor="noisy")
    assert calls["draw"] + calls["jitter"] == 3 * n, (
        "noisy must draw the regressand and both regressors", calls)


def test_exact_arm_is_invariant_to_the_generator_once_the_regressand_is_fixed(
        monkeypatch):
    """Two different seeds, identical values -- the only randomness left is the
    regressand, and the stub removes it."""
    monkeypatch.setattr(aa, "_draw", lambda p, n, rng: p)
    setup, pop, _ = _interior_setup(off_simplex=2)
    a = ablation_fits(setup, "human", pop, ADDITIVE, 1,
                      np.random.default_rng(1), regressor="exact")
    b = ablation_fits(setup, "human", pop, ADDITIVE, 1,
                      np.random.default_rng(999), regressor="exact")
    assert a.values == b.values


def test_rejects_an_unknown_factor_level():
    setup, pop, _ = _interior_setup()
    for bad in ({"projection": "none"}, {"regressor": "clean"}):
        with pytest.raises(ValueError):
            ablation_fits(setup, "human", pop, ADDITIVE, 1,
                          np.random.default_rng(1), **bad)


# --------------------------------------------------------------------------
# (e) the decomposition arithmetic
# --------------------------------------------------------------------------

def test_decomposition_on_hand_built_corners():
    """Known corners, known components. The interaction must absorb exactly the
    non-additivity and the four parts must sum to the total."""
    pts = {("projected", "noisy"): 1.75, ("projected", "exact"): 1.80,
           ("unclipped", "noisy"): 1.85, ("unclipped", "exact"): 1.92}
    d = shortfall_decomposition(pts)
    assert d["total_shortfall"] == pytest.approx(0.25)
    assert d["projection"] == pytest.approx(1.92 - 1.80)
    assert d["regressor_noise"] == pytest.approx(1.92 - 1.85)
    assert d["residual_unexplained"] == pytest.approx(2.0 - 1.92)
    assert d["projection_at_noisy"] == pytest.approx(1.85 - 1.75)
    assert d["regressor_noise_at_projected"] == pytest.approx(1.80 - 1.75)
    total = (d["projection"] + d["regressor_noise"]
             + d["residual_unexplained"] + d["interaction"])
    assert total == pytest.approx(d["total_shortfall"])
    assert sum(d["shares"][k] for k in ("projection", "regressor_noise",
                                        "residual_unexplained",
                                        "interaction")) == pytest.approx(1.0)


def test_decomposition_is_exact_when_the_factors_do_not_interact():
    """Build an additive square and the interaction must be identically zero."""
    base, proj, reg = 2.0, 0.09, 0.07
    pts = {("unclipped", "exact"): base,
           ("unclipped", "noisy"): base - reg,
           ("projected", "exact"): base - proj,
           ("projected", "noisy"): base - proj - reg}
    d = shortfall_decomposition(pts)
    assert d["interaction"] == pytest.approx(0.0, abs=1e-12)
    assert d["projection"] == pytest.approx(proj)
    assert d["projection_at_noisy"] == pytest.approx(proj)
    assert d["regressor_noise"] == pytest.approx(reg)
    assert d["residual_unexplained"] == pytest.approx(0.0, abs=1e-12)


def test_verdict_gates_are_the_ones_fixed_before_the_run():
    assert (aa.EXPLAINS_SHARE, aa.PARTLY_SHARE) == (0.80, 0.20)
    assert "DOES NOT EXPLAIN" in aa.verdict({"projection": 0.05,
                                             "residual_unexplained": 0.9})["name"]
    assert "PARTLY" in aa.verdict({"projection": 0.4,
                                   "residual_unexplained": 0.5})["name"]
    assert aa.verdict({"projection": 0.9,
                       "residual_unexplained": 0.05})["name"].startswith(
        "PROJECTION EXPLAINS")


# --------------------------------------------------------------------------
# the paired interval
# --------------------------------------------------------------------------

def test_paired_stem_boot_recovers_a_known_constant_offset():
    """Two arms differing by a constant: the contrast interval must be tight on
    that constant and must not inherit the arms' own spread.

    This is the whole point of drawing ONE stem multiset per replicate. If the
    arms were resampled independently the interval would be wide enough to
    contain zero even though the difference is deterministic.
    """
    rng = np.random.default_rng(2)
    stems = [f"S{i % 11}" for i in range(440)]
    base = rng.normal(1.75, 0.4, 440)
    arms = {"a": (stems, list(base)), "b": (stems, list(base + 0.12))}
    got = paired_stem_boot(arms, {"b-a": {"b": 1.0, "a": -1.0}},
                           np.random.default_rng(3), 400)["b-a"]
    assert got["point"] == pytest.approx(0.12, abs=1e-9)
    assert got["ci"][0] == pytest.approx(0.12, abs=1e-6)
    assert got["ci"][1] == pytest.approx(0.12, abs=1e-6)
    assert got["excludes_zero"]


def test_paired_stem_boot_is_wide_when_the_difference_is_noise():
    """The converse: a contrast between two independent samples must NOT come
    back tight, or the estimator would manufacture significance."""
    rng = np.random.default_rng(4)
    stems = [f"S{i % 11}" for i in range(440)]
    arms = {"a": (stems, list(rng.normal(1.75, 0.4, 440))),
            "b": (stems, list(rng.normal(1.75, 0.4, 440)))}
    got = paired_stem_boot(arms, {"b-a": {"b": 1.0, "a": -1.0}},
                           np.random.default_rng(5), 400)["b-a"]
    assert got["ci"][0] < 0.0 < got["ci"][1]


def test_seeds_are_derived_and_distinct_per_arm():
    """One generator per labelled arm, derived from the config seed (CLAUDE.md).

    Distinctness is the property that matters: a shared stream would correlate
    the arms of the square and the contrasts would be measuring the seed.
    """
    seed = 20260916
    firsts = {}
    for side in ("model", "human"):
        for pr in PROJECTIONS:
            for rg in REGRESSORS:
                firsts[(side, pr, rg)] = ablation_rng(seed, side, pr, rg).random()
    assert len(set(firsts.values())) == len(firsts)
    assert ablation_rng(seed, "model", "projected", "noisy").random() == \
        firsts[("model", "projected", "noisy")]
    assert ablation_rng(seed + 1, "model", "projected", "noisy").random() != \
        firsts[("model", "projected", "noisy")]
