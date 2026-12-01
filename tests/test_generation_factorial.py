"""Item 17's factorial, and the `pair_runs` argument it needed.

TWO JOBS, and the first one is the more important.

1. `run_endpoints.build` gained `pair_runs`. Every committed number in this
   project flows through `build`, so the argument has to be invisible when it is
   not passed. The digests in `BUILD_DIGESTS` were taken on the generations on
   disk BEFORE the argument existed, and they are compared against `build`'s
   output now. That is the proof, not a reading of the diff.

2. The analysis functions are driven on input whose answer is known by
   construction. `run_generation_factorial` inverts a calibration line and then
   applies three pre-registered labels to the interval that comes out, which is
   exactly the sort of arithmetic that returns a plausible wrong number in
   silence -- a budget near 1 is what the paper expects, so a bug that produced
   one would never be noticed by reading the output.
"""
from __future__ import annotations

import hashlib
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

from run_endpoints import build  # noqa: E402
import run_generation_factorial as gf  # noqa: E402

from idcollapse.geometry import decompose_with_residual  # noqa: E402

GEN = ROOT / "results" / "gen"
GEMMA_C = "google_gemma-2-9b-it"
# Ragged depth-2 run counts (6 to 12 per cell), which is what makes the
# drop-never-substitute rule bite rather than being a formality.
GEMMA_B = "google_gemma-2-9b-it__completionprompt"
GEMMA_A = "google_gemma-2-9b"
MISTRAL_B = "mistralai_Mistral-7B-Instruct-v0.3__completionprompt"


def _digest(out) -> str:
    """A stable hash of build()'s four return values.

    Keys are sorted by `repr` and arrays hashed as float64 bytes, so the digest
    moves if any mean, any cell membership or any noise draw moves, and does not
    move merely because a dict's insertion order did.
    """
    pop, singles, pairs, noise = out
    h = hashlib.sha256()
    for name, d in (("pop", pop), ("singles", singles), ("pairs", pairs)):
        h.update(name.encode())
        for k in sorted(d, key=repr):
            h.update(repr(k).encode())
            h.update(np.ascontiguousarray(d[k], dtype=np.float64).tobytes())
    h.update(b"noise")
    for k in sorted(noise):
        h.update(repr(k).encode())
        h.update(np.ascontiguousarray(
            np.asarray(noise[k], dtype=np.float64)).tobytes())
    return h.hexdigest()


# Taken on 2026-10-09 against the generations then on disk, with the `pair_runs`
# argument NOT YET WRITTEN. If one of these fails, either `build`'s default
# behaviour moved -- which moves committed numbers across the whole paper -- or
# new generations landed, in which case check_run_basis.py will be saying so
# too and these are refreshed deliberately rather than quietly.
#
# THE SEVEN GEMMA C DIGESTS WERE RETAKEN 2026-11-26, on the rerun generations
# (docs/PILOT.md, RESULT G): the original ones were lost with the old
# generations, and the rerun replaced them on disk. They were taken with the
# current `build`, so they no longer prove that adding `pair_runs` moved
# nothing -- that proof went with the old data, and the data-independent
# sibling test (`pair_runs=None` against omitting it) is what still carries it.
# What they pin now is `build`'s output on the generations that
# generation_factorial_gemma_c_rerun.json and the other rerun artefacts
# declare in their `_run_basis`, so a code change that moves it fails here.
# The Mistral B and Gemma A entries are untouched: those generations are lost,
# and their cases fail until they are back on disk.
BUILD_DIGESTS = {
    (GEMMA_C, ()): "a1c28f6760e2df63fb256505fb1395d4b25749435ab55dfe7f2198fb30e01257",
    (GEMMA_C, (("noise_depths", (1,)),)):
        "e418d8744f240c71a5bead1508312c487e55b1aa88faa6152e59c7c7d834f121",
    (GEMMA_C, (("noise_depths", (2,)),)):
        "f46ada2858e081246d24c4ba5272b02c157624b5aa7c4136fa601a4271af1755",
    (GEMMA_C, (("tracer_runs", (0, 1)),)):
        "4bbce372a0c528a6768ce7cb86882cb86892ae7c02dba6727763149afd947ff4",
    (GEMMA_C, (("tracer_runs", (0, 1, 2, 3)), ("noise_depths", (1,)))):
        "7053906fcef61ba8f7d70ae5c990a5bf263d648e47bc48f0393470514b3068ef",
    (GEMMA_C, (("unrescaled_only", True),)):
        "472577edaa9d44e8f1fd939cf4d4d1673ced42cdaf242a31dd0735f0532aef89",
    (GEMMA_C, (("feature_order", None),)):
        "d2aae155b42765ce717121931d8820e81f35049832cdc231785e45b80abe4447",
    (MISTRAL_B, ()):
        "a5652cb31f239d82818f6349c1492a42cbc89e4a6173fe3dcc0ec33e74b9a732",
    # REFRESHED 2026-10-09, and the reason matters more than the value. The item
    # 23(a) purchase took this arm's depth-0 from 24 runs to 48, and the digest
    # moved even though `tracer_runs=(0, 1)` pins the tracers to two runs that did
    # not change -- because `build` also returns the NOISE POOL, which is built
    # from every repeat whatever subset the tracers are restricted to. So this one
    # entry is data-dependent and will move again whenever generation is bought
    # for this arm. It is the only base-arm entry in the table, which is why it is
    # the only one that moved; the eight Gemma C and Mistral B digests are
    # untouched, and that is what rules out a code regression here.
    #
    # The table's job is to catch a CODE change. Data movement is
    # scripts/check_run_basis.py's job, and for this arm the no-behaviour-change
    # proof rests on the sibling test that compares `pair_runs=None` against
    # omitting it, which is data-independent.
    (GEMMA_A, (("tracer_runs", (0, 1)),)):
        "85324809b07e4fdfc37f27fb3ec40df7d6eaada360806b96a13dda761674fee4",
}

pytestmark = pytest.mark.skipif(
    not (GEN / GEMMA_C / "depth2").is_dir(),
    reason="no generations on disk; these are data-backed checks")


# ---------------------------------------------------------------------------
# 1. pair_runs changes nothing when it is not passed
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("key", list(BUILD_DIGESTS))
def test_build_default_behaviour_is_byte_identical(key):
    """Omitting `pair_runs` reproduces the digests taken before it existed."""
    slug, kw = key
    assert _digest(build(slug, **dict(kw))) == BUILD_DIGESTS[key]


def test_pair_runs_none_is_the_same_object_graph_as_omitting_it():
    """Passing the default explicitly is the default, not a second code path."""
    assert (_digest(build(GEMMA_C, pair_runs=None))
            == _digest(build(GEMMA_C)))


def test_pair_runs_does_not_touch_depth0_or_depth1():
    """Restricting the pair means must leave the tracers and the baseline alone.

    The factorial crosses the two restrictions, so a `pair_runs` that leaked
    into depth 0 or 1 would make every row a different experiment from the one
    its label claims -- and the leak would be invisible, because the numbers
    would still move in the expected direction.
    """
    pop_a, sing_a, _pairs_a, noise_a = build(GEMMA_C)
    pop_b, sing_b, _pairs_b, noise_b = build(GEMMA_C, pair_runs=(0,))
    assert set(pop_a) == set(pop_b)
    assert set(sing_a) == set(sing_b)
    for k in pop_a:
        assert np.array_equal(pop_a[k], pop_b[k])
    for k in sing_a:
        assert np.array_equal(sing_a[k], sing_b[k])
    # The noise pool is the measured run-to-run variation and is built from
    # every repeat whatever the means are restricted to.
    assert sorted(noise_a) == sorted(noise_b)
    for k in noise_a:
        assert np.array_equal(np.asarray(noise_a[k]), np.asarray(noise_b[k]))


def test_pair_runs_mean_is_the_mean_of_exactly_those_runs():
    """A restricted pair mean equals the mean of the requested runs and no more.

    Checked against a mean rebuilt from the per-run distributions rather than
    against another call to `build`, so the two sides do not share the code
    under test.
    """
    import collections

    from run_endpoints import load

    byrun = collections.defaultdict(dict)
    for r in load(GEMMA_C):
        if not r["parse_ok"] or r["depth"] != 2:
            continue
        c = np.array(r["counts"], float)
        byrun[(r["profile_key"], r["item"])][r["run"]] = c / c.sum()
    assert byrun, "no depth-2 records parsed"

    for runs in ((0,), (0, 1), (0, 1, 2)):
        _p, _s, pairs, _n = build(GEMMA_C, pair_runs=runs)
        assert pairs
        for key, got in list(pairs.items())[:50]:
            want = np.mean([byrun[key][i] for i in runs], axis=0)
            assert np.allclose(got, want)


def test_pair_runs_drops_cells_it_cannot_satisfy_and_never_substitutes():
    """Gemma B's depth-2 cells hold 6 to 12 runs. Asking for 12 must DROP the
    short ones, not average the 6 they have.

    The assertion is structural: every cell retained at `pair_runs=range(12)`
    holds all twelve runs, and the retained set shrinks as the prefix grows.
    """
    import collections

    from run_endpoints import load

    have = collections.defaultdict(set)
    for r in load(GEMMA_B):
        if r["parse_ok"] and r["depth"] == 2:
            have[(r["profile_key"], r["item"])].add(r["run"])
    counts = {len(v) for v in have.values()}
    assert min(counts) < max(counts), "this arm's depth-2 runs are not ragged"

    sizes = []
    for r in (1, 4, 8, 12):
        _p, _s, pairs, _n = build(GEMMA_B, pair_runs=tuple(range(r)))
        sizes.append(len(pairs))
        for key in pairs:
            assert set(range(r)) <= have[key], (
                f"{key} was retained at pair_runs=range({r}) without holding "
                f"every requested run: it holds {sorted(have[key])}")
    assert sizes == sorted(sizes, reverse=True), sizes
    assert sizes[-1] < sizes[0], "no cell was ever dropped; nothing was tested"


def test_prefix_subsets_are_nested():
    """Every cell's data at R is a subset of its data at R+1, by construction.

    This is what makes the factorial a statement about generation count. It is
    asserted on the retained cell SETS, which must shrink monotonically.
    """
    prev = None
    for r in (1, 2, 4, 8, 24):
        _p, sing, pairs, _n = build(GEMMA_C, tracer_runs=gf.prefix(r),
                                    pair_runs=(0,))
        now = set(sing)
        if prev is not None:
            assert now <= prev, f"R={r} retained a cell R={prev} did not"
        prev = now
        assert pairs


# ---------------------------------------------------------------------------
# 2. the analysis functions, on input whose answer is known
# ---------------------------------------------------------------------------

def test_prefix_is_the_leading_run_indices():
    assert gf.prefix(1) == (0,)
    assert gf.prefix(4) == (0, 1, 2, 3)
    with pytest.raises(ValueError):
        gf.prefix(0)


def test_grid_for_drops_counts_the_arm_does_not_have():
    """An arm at 4 depth-1 and 2 depth-2 runs gets {1,2,4} x {1}, never a
    silent fallback to the largest count it holds."""
    assert gf.grid_for(24, 4) == [(1, 1), (1, 4), (2, 1), (2, 4), (4, 1),
                                  (4, 4), (8, 1), (8, 4), (24, 1), (24, 4)]
    assert gf.grid_for(4, 2) == [(1, 1), (2, 1), (4, 1)]
    assert gf.grid_for(16, 12) == [(1, 1), (1, 4), (2, 1), (2, 4), (4, 1),
                                   (4, 4), (8, 1), (8, 4)]
    assert gf.grid_for(0, 0) == []


def test_cell_seed_is_derived_and_distinct_per_cell():
    a = gf.cell_seed(20260916, "R=1,Rp=1:naive")
    b = gf.cell_seed(20260916, "R=1,Rp=4:naive")
    assert a != b
    assert a == gf.cell_seed(20260916, "R=1,Rp=1:naive")
    assert a != gf.cell_seed(20260917, "R=1,Rp=1:naive")


def test_calibration_recovers_a_planted_line_exactly():
    """Plant recovered = 0.5 * truth + 0.1. The line must come back as that."""
    slope, icept = 0.5, 0.1
    cal = gf.calibration(additive_point=slope * 2.0 + icept,
                         collapse_point=slope * 1.0 + icept)
    assert cal["slope"] == pytest.approx(slope)
    assert cal["intercept"] == pytest.approx(icept)
    assert cal["invertible"]


def test_deattenuate_inverts_the_line_it_was_built_from():
    """A measured value produced BY the line must map back to its own truth."""
    slope, icept = 0.37, 0.06
    cal = gf.calibration(slope * 2.0 + icept, slope * 1.0 + icept)
    truths = np.array([1.0, 1.25, 1.5, 1.75, 2.0])
    measured = slope * truths + icept
    assert np.allclose(gf.deattenuate(measured, cal), truths)


def test_deattenuate_refuses_a_non_positive_slope():
    """A flat or inverted calibration maps nothing, and must say so rather than
    dividing by something near zero and returning a huge plausible number."""
    flat = gf.calibration(1.0, 1.0)
    assert not flat["invertible"]
    assert gf.deattenuate([0.9], flat) is None
    inverted = gf.calibration(0.4, 0.9)
    assert not inverted["invertible"]
    assert gf.deattenuate([0.9], inverted) is None


def test_within_calibrated_range():
    cal = gf.calibration(additive_point=1.8, collapse_point=0.9)
    assert gf.within_calibrated_range(0.92, cal)
    assert not gf.within_calibrated_range(0.80, cal)      # below the collapse end
    assert not gf.within_calibrated_range(1.90, cal)      # above the additive end
    assert gf.within_calibrated_range(0.9, cal)           # endpoints count


def test_gate_verdict_quotes_the_committed_gates():
    assert gf.gate_verdict(2.0, 0.2) == "ESTIMABLE"
    assert gf.gate_verdict(1.5, 0.10) == "ESTIMABLE"      # both exactly at gate
    assert gf.gate_verdict(2.0, 0.05).startswith("partial")
    assert gf.gate_verdict(2.0, None).startswith("partial")
    assert gf.gate_verdict(1.4, 0.2) == "NOT ESTIMABLE"
    assert gf.gate_verdict(float("nan"), 0.2) == "NOT ESTIMABLE"


def test_agreement_uninformative_needs_BOTH_truths_inside():
    """The pre-registered prediction. An interval that admits the additive
    answer cannot corroborate the collapsed one -- but only if it admits the
    collapsed one too, so one-sided intervals must not fire this."""
    both = gf.item17_verdicts({"point": 1.5, "ci": [0.8, 2.4]},
                              {"point": 1.5, "ci": [1.4, 1.6]})
    assert "AGREEMENT UNINFORMATIVE" in both["fired"]

    only_additive = gf.item17_verdicts({"point": 2.1, "ci": [1.6, 2.6]},
                                       {"point": 2.1, "ci": [2.0, 2.2]})
    assert "AGREEMENT UNINFORMATIVE" not in only_additive["fired"]

    only_collapse = gf.item17_verdicts({"point": 1.0, "ci": [0.7, 1.3]},
                                       {"point": 1.0, "ci": [0.9, 1.1]})
    assert "AGREEMENT UNINFORMATIVE" not in only_collapse["fired"]


def test_gate_too_strict_needs_both_conditions():
    """Excluding 2.0 is not enough; the interval must also be sharp."""
    sharp_and_excluding = gf.item17_verdicts(
        {"point": 1.0, "ci": [0.9, 1.1]}, {"point": 1.0, "ci": [0.9, 1.1]})
    assert "GATE TOO STRICT" in sharp_and_excluding["fired"]

    wide_and_excluding = gf.item17_verdicts(
        {"point": 2.4, "ci": [2.1, 2.7]}, {"point": 1.0, "ci": [0.9, 1.1]})
    assert "GATE TOO STRICT" not in wide_and_excluding["fired"]   # width 0.6

    sharp_but_containing = gf.item17_verdicts(
        {"point": 1.9, "ci": [1.8, 2.1]}, {"point": 1.9, "ci": [1.8, 2.1]})
    assert "GATE TOO STRICT" not in sharp_but_containing["fired"]


def test_cheap_estimate_misleading_is_the_committed_resolution():
    """0.25 is the threshold, so 0.26 fires and 0.24 does not."""
    fires = gf.item17_verdicts({"point": 1.26, "ci": [1.2, 1.3]},
                               {"point": 1.0, "ci": [0.9, 1.1]})
    assert "CHEAP ESTIMATE MISLEADING" in fires["fired"]
    quiet = gf.item17_verdicts({"point": 1.24, "ci": [1.2, 1.3]},
                               {"point": 1.0, "ci": [0.9, 1.1]})
    assert "CHEAP ESTIMATE MISLEADING" not in quiet["fired"]
    assert quiet["evaluated"]["CHEAP ESTIMATE MISLEADING"]["difference"] == \
        pytest.approx(0.24)


def test_verdicts_report_missing_inputs_rather_than_firing_on_them():
    """A label whose input does not exist is unevaluable, never silently False
    and never silently True."""
    none_at_r1 = gf.item17_verdicts(None, {"point": 1.0, "ci": [0.9, 1.1]})
    assert none_at_r1["fired"] == []
    assert set(none_at_r1["unevaluable"]) == set(gf.VERDICT_LABELS)

    none_at_top = gf.item17_verdicts({"point": 1.5, "ci": [0.8, 2.4]}, None)
    assert none_at_top["unevaluable"] == ["CHEAP ESTIMATE MISLEADING"]
    assert "AGREEMENT UNINFORMATIVE" in none_at_top["fired"]


def test_cheapest_clearing_is_by_total_generations():
    grid = {
        "R=1,Rp=1": {"r_depth01": 1, "r_depth2": 1,
                     "gate_verdict": "NOT ESTIMABLE"},
        "R=8,Rp=1": {"r_depth01": 8, "r_depth2": 1, "gate_verdict": "ESTIMABLE"},
        "R=4,Rp=4": {"r_depth01": 4, "r_depth2": 4, "gate_verdict": "ESTIMABLE"},
        "R=24,Rp=4": {"r_depth01": 24, "r_depth2": 4,
                      "gate_verdict": "ESTIMABLE"},
    }
    assert gf.cheapest_clearing(grid) == "R=4,Rp=4"
    assert gf.cheapest_clearing(
        {k: {**v, "gate_verdict": "NOT ESTIMABLE"} for k, v in grid.items()}
    ) is None


# ---------------------------------------------------------------------------
# 3. the measurement functions, on a hand-built cell set
# ---------------------------------------------------------------------------

def _toy_cells(budget_alpha, budget_beta):
    """One item, four cells, a pair vector planted as alpha*sA + beta*sB.

    K = 4 so `decompose_with_residual` has a residual to report, and the two
    single vectors are deliberately far from collinear so the committed gate
    cannot reject them.
    """
    pm = np.array([0.4, 0.3, 0.2, 0.1])
    sa = np.array([0.10, -0.05, -0.03, -0.02])
    sb = np.array([-0.04, 0.09, -0.02, -0.03])
    pop = {"Q1": pm}
    singles = {("A", "Q1"): pm + sa, ("B", "Q1"): pm + sb}
    pairs = {("A|B", "Q1"): pm + budget_alpha * sa + budget_beta * sb}
    cells = [("A|B", "Q1", "stem1", 4, 0.0, 0.0)]
    return cells, pop, singles, pairs


@pytest.mark.parametrize("alpha,beta", [(1.0, 1.0), (1.0, 0.0), (0.5, 0.25)])
def test_headline_budgets_returns_the_planted_budget(alpha, beta):
    cells, pop, singles, pairs = _toy_cells(alpha, beta)
    stems, budgets, keys, att = gf.headline_budgets(cells, pop, singles,
                                                    pairs, 0.95)
    assert stems == ["stem1"]
    assert budgets[0] == pytest.approx(alpha + beta)
    assert keys == [("A|B", "Q1")]
    assert att["identified"] == 1
    assert att["identified_share"] == 1.0


def test_headline_budgets_counts_every_reason_a_cell_is_lost():
    """The attrition tally is the whole point of the R=1 row, so each branch is
    exercised: a missing baseline, a missing pair, a missing single, and a
    basis the collinearity gate refuses."""
    cells, pop, singles, pairs = _toy_cells(1.0, 1.0)

    _s, b, _k, att = gf.headline_budgets(cells, {}, singles, pairs, 0.95)
    assert len(b) == 0 and att["no_population"] == 1

    _s, b, _k, att = gf.headline_budgets(cells, pop, singles, {}, 0.95)
    assert len(b) == 0 and att["no_pair"] == 1

    _s, b, _k, att = gf.headline_budgets(cells, pop, {}, pairs, 0.95)
    assert len(b) == 0 and att["no_single"] == 1

    # A gate of 0 refuses every basis that is not exactly orthogonal.
    _s, b, _k, att = gf.headline_budgets(cells, pop, singles, pairs, 0.0)
    assert len(b) == 0 and att["unidentified"] == 1
    assert att["identified_share"] == 0.0


def test_headline_budgets_matches_a_direct_decomposition():
    """No separate arithmetic: the same vectors through geometry.decompose."""
    cells, pop, singles, pairs = _toy_cells(0.8, 0.3)
    _stems, budgets, _keys, _att = gf.headline_budgets(cells, pop, singles,
                                                       pairs, 0.95)
    pm = pop["Q1"]
    got = decompose_with_residual(pairs[("A|B", "Q1")] - pm,
                                  singles[("A", "Q1")] - pm,
                                  singles[("B", "Q1")] - pm, 0.95)
    assert budgets[0] == pytest.approx(got[0] + got[1])


def test_observed_rows_marks_the_dominant_coefficient_correctly():
    """`plant` puts the planted alpha on the dominant tracer, so getting
    `dom_is_u` wrong would plant the subtraction on the wrong feature."""
    cells, pop, singles, pairs = _toy_cells(1.0, 0.1)
    del cells
    rows = gf.observed_rows(pop, singles, pairs, {"Q1": 4},
                            {"Q1": "stem1"}, 0.95)
    assert len(rows) == 1
    r = rows[0]
    assert r["dom_is_u"] is True
    assert r["alpha_dom"] == pytest.approx(1.0)
    assert r["budget"] == pytest.approx(1.1)
    assert r["opposition"] == 0.0

    cells, pop, singles, pairs = _toy_cells(0.1, 1.0)
    del cells
    r = gf.observed_rows(pop, singles, pairs, {"Q1": 4},
                         {"Q1": "stem1"}, 0.95)[0]
    assert r["dom_is_u"] is False
    assert r["alpha_dom"] == pytest.approx(1.0)

    cells, pop, singles, pairs = _toy_cells(1.0, -0.4)
    del cells
    r = gf.observed_rows(pop, singles, pairs, {"Q1": 4},
                         {"Q1": "stem1"}, 0.95)[0]
    assert r["opposition"] == 1.0


def test_snr_inputs_keeps_the_restricted_mean_and_the_measured_variance():
    """The mean is what R generations gave; the variance is estimated on every
    run the cell has and then divided by R inside `snr`. Swapping either would
    make the row answer a different question."""
    mean = np.array([0.5, 0.3, 0.2])
    var = np.array([0.01, 0.02, 0.03])
    got = gf.snr_inputs({"Q1": mean}, {"Q1": (mean * 2, var, 24)}, 1)
    assert np.array_equal(got["Q1"][0], mean)
    assert np.array_equal(got["Q1"][1], var)
    assert got["Q1"][2] == 1


def test_snr_inputs_drops_a_cell_with_no_variance_estimate():
    """A cell that only ever produced one run has no measurable variance, and a
    zero stands in for 'noiseless' -- which would be an infinite SNR."""
    mean = np.array([0.5, 0.3, 0.2])
    assert gf.snr_inputs({"Q1": mean}, {}, 1) == {}
    # and a K mismatch is dropped rather than broadcast
    assert gf.snr_inputs({"Q1": mean},
                         {"Q1": (np.array([0.5, 0.5]), np.array([0.1, 0.1]), 4)},
                         1) == {}
