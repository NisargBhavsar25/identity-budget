"""Validate the machinery on synthetic input where the answer is known.

The point of these tests: the contest + calibration code will happily return a
plausible-looking number when it is wrong. These check it recovers ground truth
it was given.
"""

import numpy as np
import pytest

from idcollapse.contest import calibration_endpoints, collapse_index, run_contest
from idcollapse.geometry import decompose, dominant_share, tv
from idcollapse.noise import analytic_tv_floor, unbiased_sq_distinctiveness


def _mean_zero(rng, k):
    v = rng.normal(size=k)
    return v - v.mean()


def test_tv_bounds():
    p = np.array([0.5, 0.5])
    assert tv(p, p) == pytest.approx(0.0)
    assert tv(np.array([1.0, 0.0]), np.array([0.0, 1.0])) == pytest.approx(1.0)


def test_contest_recovers_pure_collapse():
    """Noiseless collapse truth must score as collapsed."""
    rng = np.random.default_rng(0)
    eA, eB = _mean_zero(rng, 4), _mean_zero(rng, 4)
    res = run_contest(eA.copy(), [eA, eB])
    assert res.collapsed
    assert res.winner_index == 0


def test_contest_recovers_pure_addition():
    """Noiseless additive truth must NOT score as collapsed."""
    rng = np.random.default_rng(1)
    eA, eB = _mean_zero(rng, 4), _mean_zero(rng, 4)
    res = run_contest(eA + eB, [eA, eB])
    assert not res.collapsed
    assert res.cos_additive == pytest.approx(1.0, abs=1e-9)


def test_decompose_recovers_known_coefficients():
    rng = np.random.default_rng(2)
    u, v = _mean_zero(rng, 6), _mean_zero(rng, 6)
    got = decompose(0.7 * u + 0.3 * v, u, v)
    assert got is not None
    assert got[0] == pytest.approx(0.7, abs=1e-9)
    assert got[1] == pytest.approx(0.3, abs=1e-9)


def test_decompose_refuses_collinear_basis():
    """Must return None rather than a meaningless fit."""
    rng = np.random.default_rng(3)
    u = _mean_zero(rng, 5)
    assert decompose(u, u, u * 1.001) is None


def test_dominant_share_endpoints():
    assert dominant_share(1.0, 1.0) == pytest.approx(0.5)   # perfect composition
    assert dominant_share(1.0, 0.0) == pytest.approx(1.0)   # pure collapse


def test_endpoints_are_ordered():
    rng = np.random.default_rng(4)
    cells = [[_mean_zero(rng, 4), _mean_zero(rng, 4)] for _ in range(200)]
    noise = [0.5 * _mean_zero(rng, 4) for _ in range(100)]
    add_ep, coll_ep = calibration_endpoints(cells, noise, rng, n_synth=3000)
    assert 0.0 <= add_ep < coll_ep <= 1.0


def test_endpoints_compress_as_noise_grows():
    """THE load-bearing property, and the reason endpoints must be measured
    per model rather than borrowed.

    Under low noise the contest is nearly clean and endpoints approach (0, 1).
    As noise grows, the additive endpoint rises (noise tips additive truth
    toward a single) and the collapse endpoint falls (noise tips collapse truth
    toward the sum) -- the scale compresses.

    This is exactly the dose-response the original observes: halving target
    noise moved a raw best-single rate 77.8% -> 74.4% while the noise-matched
    index stayed in band. The raw rate tracks the noise dose; the calibrated
    conclusion does not.

    Consequence for us: if our noise regime differs from theirs, our raw shares
    are NOT comparable to their 75-82% and must never be reported as if they
    were. Only the index is comparable.
    """
    rng = np.random.default_rng(7)
    cells = [[_mean_zero(rng, 4), _mean_zero(rng, 4)] for _ in range(200)]

    eps = {}
    for scale in (0.1, 1.0):
        noise = [scale * _mean_zero(rng, 4) for _ in range(100)]
        eps[scale] = calibration_endpoints(cells, noise, rng, n_synth=4000)

    lo_add, lo_coll = eps[0.1]
    hi_add, hi_coll = eps[1.0]
    assert hi_add > lo_add, "additive endpoint must rise with noise"
    assert hi_coll < lo_coll, "collapse endpoint must fall with noise"
    assert (hi_coll - hi_add) < (lo_coll - lo_add), "scale must compress"


def test_collapse_index_maps_endpoints_to_unit_interval():
    assert collapse_index(0.403, 0.403, 0.843) == pytest.approx(0.0)
    assert collapse_index(0.843, 0.403, 0.843) == pytest.approx(1.0)
    # the original's headline
    assert collapse_index(0.784, 0.403, 0.843) == pytest.approx(0.866, abs=0.01)


def test_calibration_requires_measured_noise():
    rng = np.random.default_rng(5)
    with pytest.raises(ValueError, match="noise pool"):
        calibration_endpoints([[np.zeros(3), np.zeros(3)]], [], rng)


def test_analytic_floor_matches_published_scale():
    """Perfect simulator vs an n=20 uniform 4-option cell should be ~0.15,
    and ~0.07 at n=100."""
    p = np.full(4, 0.25)
    assert analytic_tv_floor(p, 20) == pytest.approx(0.15, abs=0.02)
    assert analytic_tv_floor(p, 100) == pytest.approx(0.07, abs=0.02)


def test_unbiased_distinctiveness_is_zero_when_group_is_population():
    """Key property: an identical-to-population group must score ~0 after
    correction, not the positive value raw squared distance would give."""
    rng = np.random.default_rng(6)
    p = np.array([0.34, 0.40, 0.26])
    n_g, n_pop = 200, 10_000
    vals = []
    for _ in range(20_000):
        pg = rng.multinomial(n_g, p) / n_g
        pp = rng.multinomial(n_pop, p) / n_pop
        vals.append(unbiased_sq_distinctiveness(pg, n_g, pp, n_pop))
    assert np.mean(vals) == pytest.approx(0.0, abs=1e-4)


# --- Undefined contests must be dropped, never awarded ---------------------
#
# `c_best >= c_add` with c_add = nan evaluates to False, which scores an
# undefined cell as an ADDITIVE WIN. Measured on Pew India: three K=3 cells
# have s_A + s_B exactly zero, and 64 of 888 K=3 noise draws are exactly zero.
# Silently counting those as additive wins would bias the contest toward
# composition -- against the paper's own hypothesis, but wrong either way.


def test_zero_additive_predictor_is_undefined_not_an_additive_win():
    import numpy as np

    from idcollapse.contest import run_contest

    a = np.array([0.3, -0.1, -0.2])
    res = run_contest(np.array([0.2, 0.0, -0.2]), [a, -a])   # a + (-a) == 0
    assert res.defined is False
    assert np.isnan(res.cos_additive)
    assert res.winner_index == -1


def test_zero_realised_vector_is_undefined():
    import numpy as np

    from idcollapse.contest import run_contest

    res = run_contest(np.zeros(3),
                      [np.array([0.3, -0.1, -0.2]), np.array([0.1, 0.1, -0.2])])
    assert res.defined is False


def test_ordinary_cell_stays_defined():
    import numpy as np

    from idcollapse.contest import run_contest

    res = run_contest(np.array([0.4, -0.2, -0.2]),
                      [np.array([0.3, -0.1, -0.2]), np.array([0.1, 0.1, -0.2])])
    assert res.defined is True
    assert res.winner_index in (0, 1)


def test_endpoints_divide_by_defined_draws_not_n_synth():
    """A skipped draw must not deflate the endpoint.

    Half the noise pool is zero and half the cells cancel, so many draws are
    undefined; the endpoints must still be rates over the draws that counted.
    """
    import numpy as np

    from idcollapse.contest import calibration_endpoints

    rng = np.random.default_rng(0)
    a = np.array([0.3, -0.1, -0.2])
    cells = [[a, -a], [a, np.array([0.1, 0.1, -0.2])]]
    noise = [np.zeros(3), np.array([0.01, -0.01, 0.0])]
    add_ep, coll_ep = calibration_endpoints(cells, noise, rng, n_synth=500)
    assert 0.0 <= add_ep <= 1.0
    assert 0.0 <= coll_ep <= 1.0


def test_shared_tracer_replay_is_the_default_and_is_reproducible():
    """Passing the scoring basis as its own construction basis must be
    identical to passing nothing. Pins the default path against drift when the
    independent-tracer branch is edited."""
    rng = np.random.default_rng(11)
    cells = [[_mean_zero(rng, 4), _mean_zero(rng, 4)] for _ in range(150)]
    noise = [0.4 * _mean_zero(rng, 4) for _ in range(80)]
    a = calibration_endpoints(cells, noise, np.random.default_rng(99),
                              n_synth=2000)
    b = calibration_endpoints(cells, noise, np.random.default_rng(99),
                              n_synth=2000, construct_biases=cells)
    assert a == b


def test_construct_basis_must_be_index_aligned():
    rng = np.random.default_rng(12)
    cells = [[_mean_zero(rng, 3), _mean_zero(rng, 3)] for _ in range(10)]
    noise = [_mean_zero(rng, 3) for _ in range(10)]
    with pytest.raises(ValueError, match="index-aligned"):
        calibration_endpoints(cells, noise, rng, construct_biases=cells[:5])


def test_independent_tracers_compress_the_span_from_both_ends():
    """The pre-registered mechanism of the symmetric replay fix.

    Building the synthetic realised vector out of the SAME tracers it is scored
    against makes it better aligned with them than any real realised vector is,
    because the tracers' own estimation noise cancels in the cosine. Removing
    that sharing must:

        additive endpoint  RISE   (the sum no longer contains its own parts'
                                   noise, so best-single wins more often)
        collapse endpoint  FALL   (dom is no longer scored against itself)

    Both together compress the span, which is why the net effect on the index
    is ambiguous and was pre-registered as such. This test pins the two
    directions, not the net.
    """
    rng = np.random.default_rng(13)
    truth = [[_mean_zero(rng, 5), _mean_zero(rng, 5)] for _ in range(250)]
    tau = 0.35                                   # tracer estimation noise
    score = [[t + tau * _mean_zero(rng, 5) for t in cell] for cell in truth]
    build = [[t + tau * _mean_zero(rng, 5) for t in cell] for cell in truth]
    noise = [0.5 * _mean_zero(rng, 5) for _ in range(120)]

    sh_add, sh_coll = calibration_endpoints(
        score, noise, np.random.default_rng(21), n_synth=8000)
    in_add, in_coll = calibration_endpoints(
        score, noise, np.random.default_rng(21), n_synth=8000,
        construct_biases=build)

    assert in_add > sh_add, "additive endpoint must rise once sharing is removed"
    assert in_coll < sh_coll, "collapse endpoint must fall once sharing is removed"
    assert (in_coll - in_add) < (sh_coll - sh_add), "span must compress"


def test_dominant_is_identified_on_the_construction_basis():
    """'The model used the dominant feature' is a claim about the truth being
    replayed, so the dominant must be picked on the basis the truth is built
    from -- not on the basis used to score it."""
    k = 4
    big, small = np.array([0.6, -0.2, -0.2, -0.2]), np.array([0.05, -0.05, 0.0, 0.0])
    # Scoring basis says index 0 dominates; construction basis says index 1.
    score = [[big, small]]
    build = [[small, big]]
    noise = [np.zeros(k)]
    rng = np.random.default_rng(14)
    _, coll = calibration_endpoints(score, noise, rng, n_synth=200,
                                    construct_biases=build)
    # synth_coll == big (from build), scored against [big, small]: the best
    # single is an exact match, so collapse truth is recovered every time.
    assert coll == pytest.approx(1.0)
