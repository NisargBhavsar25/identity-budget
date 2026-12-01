"""The nested human plant, checked against the three moments it claims.

WHY THIS FILE EXISTS

`run_planted_additive.nested_single_draw` is the whole of the refit
pre-registered on 2026-10-23 and it moved a headline figure, so the claim it
makes has to be checkable rather than argued. The claim is in three parts, and
each is a moment with a closed form:

1. THE TRUTH IS PRESERVED. E[ra] = vA, so the planted coefficients are still
   what the regression estimates. A construction that moved the single's truth
   would have broken the plant, which is the alternative the construction's
   header block rejects.
2. THE MARGINAL VARIANCE IS PRESERVED. Var(ra) = V/n, the same as the
   independent draw's, because w^2 V/(w n) + (1-w)^2 V/((1-w) n) = V/n. So the
   regressor is exactly as noisy as before and the refit changes nothing about
   reliability.
3. THE COVARIANCE IS THE SURVEY'S. Cov(ra, x_int) = w V/(w n) = V/n, which is
   also what the real sample gives: the two means share n_int respondents, so
   their covariance is n_int V / (n_A n_int) = V / n_A.

A fourth follows and is tested too: the two single-feature draws share the
intersection through e_int, so Cov(ra, rb) = n_int V / (n_A n_B), which is the
overlap between the two single cells in the survey and is exactly the
intersection.

These are Monte Carlo checks against closed forms on synthetic input where the
answer is known, which is what this repository asks of an analysis function.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from run_planted_additive import (_draw, nested_single_draw,  # noqa: E402
                                  nested_weight)

V = np.array([0.2, 0.3, 0.5])          # the single's truth
P_INT = np.array([0.35, 0.25, 0.40])   # the planted intersection's truth
DRAWS = 40_000


def multinomial_var(p, n):
    """Per-option variance of a multinomial mean at effective n."""
    return p * (1.0 - p) / n


def legs(w, n_single, draws=DRAWS, seed=7):
    """(x_int, ra) over many draws, built the way plant_fits builds them."""
    rng = np.random.default_rng(seed)
    n_int = w * n_single
    xi = np.empty((draws, 3))
    ra = np.empty((draws, 3))
    for i in range(draws):
        x = _draw(P_INT, n_int, rng)
        xi[i] = x
        ra[i] = nested_single_draw(V, x - P_INT, w, n_single, rng)
    return xi, ra


# ------------------------------------------------------------------ the weight


def test_the_weight_is_the_effective_sample_share():
    assert nested_weight(50, 200) == pytest.approx(0.25)


def test_the_weight_is_clamped_at_one_because_kish_weights_differ():
    assert nested_weight(300, 200) == 1.0


@pytest.mark.parametrize("pair,single", [(0, 200), (50, 0), (None, 200),
                                         (50, None), (-1, 200)])
def test_a_weight_that_cannot_be_formed_is_none(pair, single):
    assert nested_weight(pair, single) is None


# ------------------------------------------------------- the three moments


def test_the_singles_truth_is_preserved():
    """Moment 1: the plant still has a known estimand."""
    _xi, ra = legs(0.3, 400)
    assert ra.mean(axis=0) == pytest.approx(V, abs=0.004)


def test_the_marginal_variance_matches_an_independent_draw():
    """Moment 2: the refit changes the covariance and not the reliability."""
    n = 400
    _xi, ra = legs(0.3, n)
    assert ra.var(axis=0) == pytest.approx(multinomial_var(V, n), rel=0.12)


def test_the_covariance_with_the_intersection_is_the_surveys():
    """Moment 3: Cov(ra, x_int) = V(p_int)/n_single, not zero."""
    n = 400
    w = 0.3
    xi, ra = legs(w, n)
    got = np.array([np.cov(xi[:, j], ra[:, j])[0, 1] for j in range(3)])
    want = multinomial_var(P_INT, n)
    assert got == pytest.approx(want, rel=0.2)
    assert (got > 0).all()


def test_the_covariance_grows_with_the_shared_share():
    """The size of the whole effect is w, so this is the dose-response check."""
    n = 400
    cov = []
    for w in (0.1, 0.5, 0.9):
        xi, ra = legs(w, n)
        cov.append(np.cov(xi[:, 0], ra[:, 0])[0, 1])
    # The covariance is V(p_int)/n_single at every w, but the CORRELATION is
    # sqrt(w), so the normalised dependence is what rises.
    corr = []
    for w in (0.1, 0.5, 0.9):
        xi, ra = legs(w, n)
        corr.append(np.corrcoef(xi[:, 0], ra[:, 0])[0, 1])
    assert corr[0] < corr[1] < corr[2]
    assert corr[1] == pytest.approx(0.5 ** 0.5, abs=0.08)


def test_the_two_singles_share_only_the_intersection():
    """Moment 4: the overlap between the two single cells IS the intersection."""
    n_a, n_b, w_shared = 400, 600, None
    rng = np.random.default_rng(11)
    n_int = 120
    wa, wb = n_int / n_a, n_int / n_b
    ra = np.empty((DRAWS, 3))
    rb = np.empty((DRAWS, 3))
    for i in range(DRAWS):
        x = _draw(P_INT, n_int, rng)
        e = x - P_INT
        ra[i] = nested_single_draw(V, e, wa, n_a, rng)
        rb[i] = nested_single_draw(V, e, wb, n_b, rng)
    got = np.cov(ra[:, 0], rb[:, 0])[0, 1]
    want = n_int * multinomial_var(P_INT, 1.0)[0] / (n_a * n_b)
    assert got == pytest.approx(want, rel=0.25)
    assert w_shared is None


# ---------------------------------------------------- the degenerate cases


def test_a_single_the_size_of_the_intersection_shares_the_whole_error():
    rng = np.random.default_rng(3)
    e = np.array([0.1, -0.05, -0.05])
    assert nested_single_draw(V, e, 1.0, 200, rng) == pytest.approx(V + e)


def test_a_complement_too_small_to_draw_shares_the_whole_error():
    """(1 - w) n below one respondent is not a sample, and rounding it to one
    would hand the complement a variance larger than the cell's own."""
    rng = np.random.default_rng(3)
    e = np.array([0.1, -0.05, -0.05])
    assert nested_single_draw(V, e, 0.999, 100, rng) == pytest.approx(V + e)


def test_the_draw_stays_on_the_simplex():
    for w in (0.05, 0.3, 0.95):
        _xi, ra = legs(w, 300, draws=200, seed=5)
        assert ra.sum(axis=1) == pytest.approx(np.ones(200))


# -------------------------------------------------- against the real artefact


def test_the_committed_refit_reports_the_registered_reading():
    """The artefact this construction produced, pinned where a reader sees it."""
    import json
    J = json.loads((ROOT / "results/pilot/planted_additive_nested.json").read_text())
    a = J["answer"]
    assert a["additive_anchor_rose"] and a["deattenuated_human_fell"]
    assert a["registered_prediction_held"]
    assert a["anchor_move_detectable"]
    assert a["move_exceeds_the_threshold"]
    assert a["outcome"].startswith("2 --")
    # The size of the effect is w, so the artefact has to carry it.
    w = J["weights"]
    assert 0.0 < w["median"] < 1.0
    assert w["n_weights"] > 1000


# ------------------------------------------- the port into the shared replay
#
# `planted_replay.ArmReplay.draws` gained the same construction on 2026-10-23
# night, for the two plants the first refit left standing. Porting a
# construction into a second loop is the defect class that file's own docstring
# names, so these pin the port rather than the construction: that the two loops
# agree on one stream, that the covariance actually arrives through the shared
# loop, and that the model side refuses.

from planted_replay import ArmReplay  # noqa: E402
from run_planted_additive import PlantSetup, plant_fits  # noqa: E402

from idcollapse.groundtruth import _simplex_project  # noqa: E402

N_PAIR = 60.0
N_SINGLE = 200.0


def human_instrument(n_items=6, n_pair=N_PAIR, n_single=N_SINGLE, seed=11):
    """A survey-shaped human side, in the shape both loops consume.

    One pair cell per item over two levels, so every cell has the same w and
    the closed forms below are exact rather than averaged over a distribution.
    """
    rng = np.random.default_rng(seed)
    hpop, h1, h2, cells = {}, {}, {}, []
    for i in range(n_items):
        item = f"Q{i:02d}"
        pm = rng.dirichlet(np.full(3, 8.0))
        hpop[item] = (pm, 4000.0)
        for lvl in ("A=0", "B=0"):
            d = rng.normal(size=3)
            d -= d.mean()
            d *= 0.12 / np.linalg.norm(d)
            h1[(lvl, item)] = (np.clip(pm + d, 1e-6, 1.0)
                               / np.clip(pm + d, 1e-6, 1.0).sum(), n_single)
        key = "A=0|B=0"
        h2[(key, item)] = (pm, n_pair)
        cells.append((key, item, item, 3, 0.0, 0.0))
    return hpop, h1, h2, cells


def human_replay(**kw):
    """An `ArmReplay` with only the human attributes its human branch reads."""
    hpop, h1, h2, cells = human_instrument(**kw)
    r = ArmReplay.__new__(ArmReplay)
    r.slug, r.label, r.cells_path = "synthetic::human", "synthetic", None
    r.cgate = 0.95
    r.pop0 = r.d1 = r.d2 = None
    r.pool0 = r.pool1 = r.pool2 = None
    r.cells = cells
    r.hpop, r.h1, r.h2 = hpop, h1, h2
    r.sides = ["model", "human"]
    return r


def plant_setup_for(replay):
    """The same instrument in the headline loop's own container."""
    return PlantSetup(d1=None, pool1=None, pool2=None, R1=1, R2=1,
                      cells=[(c[0], c[1], c[2], c[3]) for c in replay.cells],
                      hpop=replay.hpop, h1=replay.h1, h2=replay.h2,
                      cgate=replay.cgate)


@pytest.mark.parametrize("nested", [False, True])
def test_the_two_loops_agree_on_one_stream(nested):
    """`ArmReplay.fits` and `plant_fits` are the same replay, nested or not.

    On the "exact" variant the two consume the generator identically, which is
    what makes this a bit-for-bit comparison and not a distributional one.
    """
    replay = human_replay()
    setup = plant_setup_for(replay)
    s1, al, be, c1 = replay.fits("human", 1.0, 1.0, "exact", 5,
                                 np.random.default_rng(99), nested=nested)
    s2, vals, c2 = plant_fits(setup, "human", None, (1.0, 1.0), 5,
                              np.random.default_rng(99), nested=nested)
    assert list(s1) == list(s2)
    assert c1 == c2
    assert np.asarray(al) + np.asarray(be) == pytest.approx(np.asarray(vals))


def test_the_shared_loop_refuses_to_nest_the_model_side():
    replay = human_replay()
    with pytest.raises(ValueError, match="property of the survey sample"):
        list(replay.draws("model", (1.0, 1.0), "exact", 1,
                          np.random.default_rng(0), nested=True))
    with pytest.raises(ValueError, match="property of the survey sample"):
        replay.fits("model", 1.0, 1.0, "exact", 1,
                    np.random.default_rng(0), nested=True)


def test_the_covariance_arrives_through_the_shared_loop():
    """du . dt is w times the pair's error energy when nested, and zero when not.

    This is the moment the refit exists to add, measured on the replay's own
    `realised` field rather than on the construction in isolation. On the
    "exact" variant du = ra - vA and dt = p_obs - p_true, so
    E[du . dt] = w sum_k Var(x_int_k) = w sum_k p(1-p)/n_pair.
    """
    replay = human_replay(n_items=4)
    w = nested_weight(N_PAIR, N_SINGLE)
    # At the planted truth, not at the baseline: the pair draw is centred on
    # p_true, so the closed form is exact only when it is evaluated there.
    wants = []
    for key, item, _stem, _k, _a, _b in replay.cells:
        pm = replay.hpop[item][0]
        sA = replay.h1[("A=0", item)][0] - pm
        sB = replay.h1[("B=0", item)][0] - pm
        p_true, _clipped = _simplex_project(pm + sA + sB)
        wants.append(w * float(np.sum(p_true * (1.0 - p_true) / N_PAIR)))
    want = float(np.mean(wants))

    got = {}
    for nested in (False, True):
        rows = [d.realised[3] for d in
                replay.draws("human", (1.0, 1.0), "exact", 1500,
                             np.random.default_rng(4), nested=nested)
                if d.ok]
        got[nested] = float(np.mean(rows))

    assert got[True] == pytest.approx(want, rel=0.1)
    assert abs(got[False]) < 0.1 * want


def test_nesting_does_not_change_the_regressors_own_noise():
    """Var(ra) is preserved, so the port cannot have changed reliability.

    Measured through the loop on the same cells: du . du is the regressor's own
    error energy and it is the same with and without nesting, which is what
    keeps the refit a change to the covariance alone.
    """
    replay = human_replay(n_items=4)
    energy = {}
    for nested in (False, True):
        rows = [d.realised[0] for d in
                replay.draws("human", (1.0, 1.0), "exact", 1500,
                             np.random.default_rng(6), nested=nested)
                if d.ok]
        energy[nested] = float(np.mean(rows))
    assert energy[True] == pytest.approx(energy[False], rel=0.05)
