"""The readout arm's analysis, driven on input whose answer is known.

THE THREE CLAIMS THIS FILE EXISTS FOR, because the rest is housekeeping.

1. `cell_vectors` IS `run_endpoints.build`. The readout budget is only
   comparable with the committed one if the per-cell means were assembled by the
   same grouping, averaging and drop-never-substitute rules. A reimplementation
   differing in the fourth decimal would make every comparison in the artefact
   uninterpretable, so the equivalence is DRIVEN on the real records of both
   readout arms, at two run restrictions, and required to be byte-identical --
   not asserted in a comment. The one intended difference, reading `probs`
   instead of `counts`, is driven separately on records where the two differ by
   a known amount.

2. THE THREE CONTRASTS MUST BE DISTINGUISHABLE. The finding in the artefact is
   that a median of per-cell differences is not a difference of medians and is
   the noisier object here. A test that only checked "the function returns three
   numbers" would pass on a version that returned the same number three times.
   So `three_contrasts` is driven on constructed data where the two estimands
   provably differ, on data where pairing provably helps (perfectly correlated
   arms), and on data where it provably does not (independent arms).

3. THE DETERMINISM STATISTIC MUST BE ABLE TO SAY "NOT DETERMINISTIC". The paper
   currently asserts the readout is noise-free. `repeat_determinism` is driven on
   two identical passes, where it must report every cell bit-identical and zero
   total variation, and on a pass perturbed by a known amount, where it must
   report the perturbation and not zero.

The rest: every pure function on constructed input, the permutation-inversion
check driven on a record that is deliberately mis-inverted, and the sizing
arithmetic held against its closed form.
"""
from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import run_readout_budget as rb  # noqa: E402
from run_collapse_floor import MDE_MULTIPLIER  # noqa: E402
from run_endpoints import build, load  # noqa: E402

CANONICAL = rb.READOUT_CANONICAL
REVERSED = rb.READOUT_REVERSED
HAVE_RECORDS = (rb.GEN / CANONICAL).is_dir() and (rb.GEN / REVERSED).is_dir()
needs_records = pytest.mark.skipif(
    not HAVE_RECORDS,
    reason="the readout generations are gitignored; this check needs them local")


# --------------------------------------------------------------- fixtures
#
# A record carries only the fields the functions under test read. Building it
# here rather than loading one keeps the expected answer a matter of
# construction.

def rec(depth, pkey, item, run, probs, counts=None, k=None, mass=None,
        labels=None, order="canonical", perm=None, ok=True):
    k = k if k is not None else len(probs)
    return {"depth": depth, "profile_key": pkey, "item": item, "run": run,
            "probs": list(probs),
            "counts": list(counts if counts is not None
                           else [round(1000 * p) for p in probs]),
            "k": k, "parse_ok": ok, "readout_mass": mass,
            "readout_labels_found": labels,
            "option_order": order,
            "option_permutation": perm if perm is not None else list(range(k)),
            "label_probs": list(probs),
            "dimensions": dict(p.split("=") for p in pkey.split("|")) if pkey
            else {},
            "stem": item}


# ----------------------------------------------------- 1. cell_vectors
#
# The claim: this is run_endpoints.build with one parameter added.

@needs_records
@pytest.mark.parametrize("slug", [CANONICAL, REVERSED])
@pytest.mark.parametrize("tracer,pair", [(None, None), ((0,), (0,))])
def test_cell_vectors_is_run_endpoints_build_on_counts(slug, tracer, pair):
    """Byte-identical to the committed assembler, on the real records.

    This is the test the whole file is for. `counts` is the field `build` reads,
    so with `field="counts"` the two must agree exactly -- same keys, same
    vectors, bit for bit. Anything less and the readout budget is not on the
    committed estimator's basis.
    """
    recs = load(slug, feature_order=None)
    mine = rb.cell_vectors(recs, "counts", tracer, pair)
    theirs = build(slug, tracer_runs=tracer, pair_runs=pair)[:3]
    for got, want in zip(mine, theirs):
        assert set(got) == set(want)
        for key in want:
            assert np.array_equal(got[key], want[key]), key


def test_cell_vectors_groups_and_averages_by_depth():
    """pop, singles and pairs land in the right dict, averaged over runs."""
    recs = [rec(0, "", "Q1", 0, [0.2, 0.8]),
            rec(0, "", "Q1", 1, [0.4, 0.6]),
            rec(1, "religion=Hindu", "Q1", 0, [0.5, 0.5]),
            rec(2, "religion=Hindu|zone=South", "Q1", 0, [0.1, 0.9])]
    pop, singles, pairs = rb.cell_vectors(recs, "probs")
    assert np.allclose(pop["Q1"], [0.3, 0.7])          # mean of the two runs
    assert np.allclose(singles[("religion=Hindu", "Q1")], [0.5, 0.5])
    assert np.allclose(pairs[("religion=Hindu|zone=South", "Q1")], [0.1, 0.9])


def test_cell_vectors_drops_a_cell_missing_a_requested_run():
    """Drop, never substitute. `build`'s rule, and the reason it exists."""
    recs = [rec(1, "religion=Hindu", "Q1", 0, [0.5, 0.5]),
            rec(1, "religion=Sikh", "Q1", 0, [0.2, 0.8]),
            rec(1, "religion=Sikh", "Q1", 1, [0.4, 0.6])]
    _p, singles, _pr = rb.cell_vectors(recs, "probs", tracer_runs=(0, 1))
    assert ("religion=Hindu", "Q1") not in singles
    assert np.allclose(singles[("religion=Sikh", "Q1")], [0.3, 0.7])


def test_cell_vectors_pair_runs_restricts_only_depth_two():
    recs = [rec(1, "religion=Hindu", "Q1", 0, [0.5, 0.5]),
            rec(2, "religion=Hindu|zone=South", "Q1", 1, [0.1, 0.9])]
    _p, singles, pairs = rb.cell_vectors(recs, "probs", pair_runs=(0,))
    assert ("religion=Hindu", "Q1") in singles       # depth 1 untouched
    assert pairs == {}                               # depth 2 dropped


def test_cell_vectors_field_selects_probs_over_quantised_counts():
    """The one intended difference from `build`, on a known quantisation.

    `counts` here is `probs` rounded to the nearest 1/1000, which is what the
    readout runner writes. Reading the two fields must give different vectors,
    differing by exactly the rounding -- otherwise `field` is doing nothing and
    the artefact's "probs, not counts" claim is empty.
    """
    probs = [0.0007550215, 0.9888833152, 0.0103616633]
    r = rec(1, "religion=Hindu", "Q1", 0, probs, counts=[1, 989, 10])
    _p, by_probs, _q = rb.cell_vectors([r], "probs")
    _p, by_counts, _q = rb.cell_vectors([r], "counts")
    v_p = by_probs[("religion=Hindu", "Q1")]
    v_c = by_counts[("religion=Hindu", "Q1")]
    assert not np.array_equal(v_p, v_c)
    assert np.allclose(v_p, probs)
    assert np.allclose(v_c, [1 / 1000, 989 / 1000, 10 / 1000])


def test_cell_vectors_skips_unparsed_and_zero_mass_records():
    recs = [rec(1, "religion=Hindu", "Q1", 0, [0.5, 0.5], ok=False),
            rec(1, "religion=Sikh", "Q1", 0, [0.0, 0.0])]
    _p, singles, _q = rb.cell_vectors(recs, "probs")
    assert singles == {}


# ----------------------------------------------------- 2. tv and spread

def test_tv_is_half_the_l1_distance():
    assert rb.tv([1.0, 0.0], [0.0, 1.0]) == pytest.approx(1.0)
    assert rb.tv([0.5, 0.5], [0.5, 0.5]) == 0.0
    assert rb.tv([0.6, 0.4], [0.4, 0.6]) == pytest.approx(0.2)


def test_tv_refuses_mismatched_shapes():
    with pytest.raises(ValueError):
        rb.tv([0.5, 0.5], [0.3, 0.3, 0.4])


def test_spread_reports_both_percentile_conventions():
    """On a sample with a flat tail the two p95 rules must differ.

    The readout's total variation is zero at the median, so its p95 sits in a
    flat region and the convention matters in the fourth decimal -- which is
    where a hand figure and a scripted one come to disagree.
    """
    v = [0.0] * 95 + [0.01, 0.02, 0.03, 0.04, 0.05]
    got = rb.spread(v)
    assert got["n"] == 100
    assert got["median"] == 0.0
    assert got["max"] == pytest.approx(0.05)
    assert got["p95_order_statistic"] >= got["p95_linear"]
    assert got["p95_order_statistic"] != got["p95_linear"]


def test_spread_on_an_empty_sample_reports_no_statistics():
    assert rb.spread([]) == {"n": 0}


# ----------------------------------------------------- 3. determinism

def test_repeat_determinism_on_two_identical_passes():
    """Identical passes: every cell bit-identical, total variation zero."""
    recs = [rec(1, "religion=Hindu", "Q1", 0, [0.3, 0.7], mass=0.9),
            rec(1, "religion=Hindu", "Q1", 1, [0.3, 0.7], mass=0.9),
            rec(1, "religion=Sikh", "Q1", 0, [0.1, 0.9], mass=0.8),
            rec(1, "religion=Sikh", "Q1", 1, [0.1, 0.9], mass=0.8)]
    got = rb.repeat_determinism(recs, 1)
    assert got["n_paired_cells"] == 2
    assert got["n_bit_identical"] == 2
    assert got["share_bit_identical"] == 1.0
    assert got["total_variation"]["max"] == 0.0
    assert got["readout_mass_abs_diff"]["max"] == 0.0


def test_repeat_determinism_reports_a_known_perturbation():
    """One perturbed cell: the statistic must show it, not average it away."""
    recs = [rec(1, "religion=Hindu", "Q1", 0, [0.3, 0.7], mass=0.90),
            rec(1, "religion=Hindu", "Q1", 1, [0.4, 0.6], mass=0.93),
            rec(1, "religion=Sikh", "Q1", 0, [0.1, 0.9], mass=0.80),
            rec(1, "religion=Sikh", "Q1", 1, [0.1, 0.9], mass=0.80)]
    got = rb.repeat_determinism(recs, 1)
    assert got["n_bit_identical"] == 1
    assert got["share_bit_identical"] == 0.5
    assert got["total_variation"]["median"] == pytest.approx(0.05)
    assert got["total_variation"]["max"] == pytest.approx(0.1)
    assert got["readout_mass_abs_diff"]["max"] == pytest.approx(0.03)


def test_repeat_determinism_ignores_a_depth_with_one_pass():
    recs = [rec(1, "religion=Hindu", "Q1", 0, [0.3, 0.7])]
    got = rb.repeat_determinism(recs, 1)
    assert got["n_paired_cells"] == 0
    assert got["total_variation"] is None
    assert got["share_bit_identical"] is None


def test_sampled_run_to_run_uses_the_named_run_pair_only():
    """A cell missing either named run is skipped, not filled from a third."""
    recs = [rec(1, "religion=Hindu", "Q1", 0, [0.3, 0.7]),
            rec(1, "religion=Hindu", "Q1", 1, [0.3, 0.7]),
            rec(1, "religion=Sikh", "Q1", 0, [0.1, 0.9]),
            rec(1, "religion=Sikh", "Q1", 2, [0.9, 0.1])]
    got = rb.sampled_run_to_run(recs, 1, (0, 1))
    assert got["n_paired_cells"] == 1
    assert got["n_bit_identical"] == 1


# ----------------------------------------------------- 4. the contrasts

def test_three_contrasts_separates_the_two_estimands():
    """A median of differences is not a difference of medians, by construction.

    Arms built so the two disagree in SIGN. Three of five cells have a below b
    by one, which puts the median per-cell difference at -1; the other two put a
    far above b, which lifts a's own median above b's and puts the difference of
    medians at +1. A version that computed one estimand twice would pass a
    weaker test and fail this one.
    """
    a = np.array([10.0, 11.0, 1.0, 2.0, 3.0])
    b = np.array([0.0, 0.0, 2.0, 3.0, 4.0])
    stems = np.array(["s1", "s1", "s2", "s2", "s3"])
    got = rb.three_contrasts(stems, a, b, np.random.default_rng(0), 200)
    cp = got["cluster_paired_difference_of_medians"]
    mp = got["median_of_cell_differences"]
    assert cp["point"] == pytest.approx(float(np.median(a) - np.median(b)))
    assert mp["point"] == pytest.approx(float(np.median(a - b)))
    assert cp["point"] == pytest.approx(1.0)
    assert mp["point"] == pytest.approx(-1.0)
    assert cp["point"] > 0 > mp["point"]


def test_three_contrasts_pairing_helps_when_the_arms_are_identical_plus_shift():
    """Perfectly correlated arms: the per-cell difference is constant.

    Then the median of differences has zero bootstrap spread while each arm's
    own median does not, so pairing must come out as the total win it is. This
    is the regime the registration assumed; the test exists so the artefact's
    claim that the real data is NOT in it rests on a function that can tell the
    difference.

    The ratio is `None` rather than a huge number, because the project's idiom
    for a ratio whose denominator is indistinguishable from zero is to refuse it
    -- `run_instrument_gate.instrument_snr` does the same, for the same reason.
    So the win is asserted on the terms of the ratio instead.
    """
    rng = np.random.default_rng(1)
    b = rng.normal(size=60)
    a = b + 0.5
    stems = np.array([f"s{i % 6}" for i in range(60)])
    got = rb.three_contrasts(stems, a, b, np.random.default_rng(2), 400)
    assert got["per_cell_pearson_correlation"] == pytest.approx(1.0)
    assert got["median_of_cell_differences"]["point"] == pytest.approx(0.5)
    assert got["median_of_cell_differences"]["se"] == pytest.approx(0.0, abs=1e-12)
    assert got["unpaired_quadrature"]["se"] > 0.05
    assert got["se_ratio_unpaired_over_median_of_differences"] is None


def test_three_contrasts_pairing_barely_helps_when_the_arms_are_independent():
    """Independent arms: the quadrature and paired standard errors must agree.

    Not exactly -- one stem resample serves both medians, so a little
    correlation is induced at finite n -- but close, and that is the regime the
    real data turns out to be in.
    """
    rng = np.random.default_rng(3)
    a = rng.normal(size=400)
    b = rng.normal(size=400)
    stems = np.array([f"s{i % 20}" for i in range(400)])
    got = rb.three_contrasts(stems, a, b, np.random.default_rng(4), 500)
    assert got["se_ratio_unpaired_over_paired"] == pytest.approx(1.0, abs=0.15)


def test_three_contrasts_mde_is_the_repository_multiplier():
    a = np.array([1.0, 2.0, 3.0, 4.0])
    b = np.array([0.0, 1.0, 2.0, 3.0])
    stems = np.array(["s1", "s1", "s2", "s2"])
    got = rb.three_contrasts(stems, a, b, np.random.default_rng(5), 100)
    for key in ("cluster_paired_difference_of_medians",
                "median_of_cell_differences"):
        e = got[key]
        assert e["mde"] == pytest.approx(MDE_MULTIPLIER * e["se"])
        assert e["mde_multiplier"] == MDE_MULTIPLIER


def test_three_contrasts_refuses_misaligned_inputs():
    with pytest.raises(ValueError):
        rb.three_contrasts(np.array(["s1", "s2"]), np.array([1.0, 2.0]),
                           np.array([1.0]), np.random.default_rng(6), 10)


# ----------------------------------------------------- 5. sizing and intervals

def test_stems_needed_is_the_registered_closed_form():
    """n * (se_now / target)^2, and halving the target quadruples the stems."""
    assert rb.stems_needed(0.06, 24, 0.03) == pytest.approx(96.0)
    assert rb.stems_needed(0.06, 24, 0.06) == pytest.approx(24.0)
    assert (rb.stems_needed(0.06, 24, 0.015)
            == pytest.approx(4 * rb.stems_needed(0.06, 24, 0.03)))


def test_stems_needed_refuses_a_non_positive_target():
    with pytest.raises(ValueError):
        rb.stems_needed(0.06, 24, 0.0)


def test_inside_is_the_closed_interval():
    assert rb.inside(1.0, 0.9, 1.1)
    assert rb.inside(0.9, 0.9, 1.1)          # endpoints included
    assert rb.inside(1.1, 0.9, 1.1)
    assert not rb.inside(0.89, 0.9, 1.1)


def test_overlaps_distinguishes_failing_to_resolve_from_contradicting():
    # point below the interval, own interval still covers it -> overlaps
    assert rb.overlaps([0.70, 0.95], 0.89, 1.15)
    # entirely below -> no overlap, a real contradiction
    assert not rb.overlaps([0.50, 0.80], 0.89, 1.15)
    assert rb.overlaps([0.89, 0.89], 0.89, 1.15)


def test_disjoint_halves_are_disjoint_and_cover_every_stem():
    stems = [f"Q{i}" for i in range(7)] * 3
    for seed in (None, 12345):
        a, b = rb.disjoint_halves(stems, seed)
        assert not (a & b)
        assert a | b == set(stems)


def test_disjoint_halves_alternating_split_is_a_fixed_function_of_the_stems():
    a1, b1 = rb.disjoint_halves(["Q3", "Q1", "Q2", "Q4"], None)
    a2, b2 = rb.disjoint_halves(["Q4", "Q2", "Q1", "Q3"], None)
    assert (a1, b1) == (a2, b2)          # order of the input cannot change it
    assert a1 == {"Q1", "Q3"} and b1 == {"Q2", "Q4"}


# ----------------------------------------------------- 6. readout mass

def test_mass_summary_buckets_by_depth_and_option_count():
    recs = [rec(1, "religion=Hindu", "Q1", 0, [0.5, 0.5], k=2, mass=0.90,
                labels=["1", "2"]),
            rec(1, "religion=Sikh", "Q1", 0, [0.5, 0.5], k=2, mass=0.10,
                labels=["1"]),
            rec(2, "religion=Hindu|zone=South", "Q2", 0, [0.3, 0.3, 0.4], k=3,
                mass=1.0, labels=["1", "2", "3"])]
    got = rb.mass_summary(recs)
    assert got["by_depth"]["depth1"]["n"] == 2
    assert got["by_depth"]["depth1"]["median"] == pytest.approx(0.5)
    assert got["by_depth"]["depth1"][f"share_below_{rb.LOW_MASS}"] == 0.5
    assert got["by_depth"]["depth2"]["median"] == pytest.approx(1.0)
    assert got["by_option_count"]["2"]["labels_short"] == 1
    assert got["by_option_count"]["3"]["labels_short"] == 0
    assert got["labels_short_total"] == 1
    assert got["n_records"] == 3


def test_mass_summary_skips_records_with_no_mass_field():
    recs = [rec(1, "religion=Hindu", "Q1", 0, [0.5, 0.5], mass=None),
            rec(1, "religion=Sikh", "Q1", 0, [0.5, 0.5], mass=0.7)]
    got = rb.mass_summary(recs)
    assert got["n_records"] == 1


# ----------------------------------------------------- 7. the order control

def _reversed_rec(pkey, item, canonical_probs, label_probs=None):
    """A reversed-order record whose `probs` is correctly inverted by default."""
    k = len(canonical_probs)
    perm = list(range(k - 1, -1, -1))
    lp = (label_probs if label_probs is not None
          else [canonical_probs[i] for i in perm])
    r = rec(2, pkey, item, 0, canonical_probs, k=k, order="reversed", perm=perm)
    r["label_probs"] = list(lp)
    return r


def test_order_agreement_permutation_check_passes_on_a_correct_record():
    can = [rec(2, "religion=Hindu|zone=South", "Q1", 0, [0.2, 0.3, 0.5])]
    rev = [_reversed_rec("religion=Hindu|zone=South", "Q1", [0.2, 0.3, 0.5])]
    got = rb.order_agreement(can, rev)
    assert got["permutation_inversion_check"]["passes"]
    assert got["permutation_inversion_check"]["records_failing"] == 0


def test_order_agreement_permutation_check_catches_a_mis_inversion():
    """A record whose probs were NOT inverted must be flagged.

    This is the check that decides whether the rest of the order block measures
    an order effect or a bug, so it is driven on a deliberately broken record.
    """
    can = [rec(2, "religion=Hindu|zone=South", "Q1", 0, [0.2, 0.3, 0.5])]
    bad = _reversed_rec("religion=Hindu|zone=South", "Q1", [0.2, 0.3, 0.5],
                        label_probs=[0.2, 0.3, 0.5])   # forgot to reverse
    got = rb.order_agreement(can, [bad])
    assert not got["permutation_inversion_check"]["passes"]
    assert got["permutation_inversion_check"]["records_failing"] == 1


def test_order_agreement_tv_and_modal_agreement_are_known():
    can = [rec(2, "religion=Hindu|zone=South", "Q1", 0, [0.2, 0.8]),
           rec(2, "religion=Sikh|zone=South", "Q1", 0, [0.9, 0.1])]
    rev = [_reversed_rec("religion=Hindu|zone=South", "Q1", [0.2, 0.8]),
           _reversed_rec("religion=Sikh|zone=South", "Q1", [0.1, 0.9])]
    got = rb.order_agreement(can, rev)
    assert got["n_matched_cells"] == 2
    assert got["total_variation"]["max"] == pytest.approx(0.8)
    assert got["total_variation"]["min"] == pytest.approx(0.0)
    assert got["modal_option_agreement"] == pytest.approx(0.5)
    assert got["n_bit_identical"] == 1


def test_order_agreement_mean_probability_by_canonical_option():
    can = [rec(2, "a=1|b=2", "Q1", 0, [0.2, 0.8]),
           rec(2, "a=1|b=3", "Q1", 0, [0.4, 0.6])]
    rev = [_reversed_rec("a=1|b=2", "Q1", [0.2, 0.8])]
    got = rb.order_agreement(can, rev)
    assert got["mean_probability_by_canonical_option"]["canonical"]["2"] == \
        pytest.approx([0.3, 0.7])


@needs_records
def test_the_real_reversed_arm_is_correctly_inverted():
    """The schema's checkability promise, driven on every reversed record.

    docs/SCHEMA.md keeps `label_probs` precisely so a mis-inversion is visible
    in the data rather than trusted. If this fails, the committed option-order
    verdict is about a bug.
    """
    got = rb.order_agreement(load(CANONICAL, feature_order=None),
                             load(REVERSED, feature_order=None))
    assert got["permutation_inversion_check"]["records_checked"] > 0
    assert got["permutation_inversion_check"]["records_failing"] == 0


# ----------------------------------------------------- 8. collinearity

def test_collinearity_table_flags_a_near_collinear_basis():
    """Two tracers pointing the same way must land above the gate.

    This is the mechanism behind the artefact's finding that the readout
    identifies fewer cells than the sampled arm, so the function has to be shown
    to detect it on a basis built collinear on purpose.
    """
    cells = [("a=1|b=2", "Q1", "Q1", 3, 0.0, 0.0)]
    pop = {"Q1": np.array([1 / 3, 1 / 3, 1 / 3])}
    singles = {("a=1", "Q1"): np.array([0.6, 0.2, 0.2]),
               ("b=2", "Q1"): np.array([0.7, 0.15, 0.15])}
    got = rb.collinearity_table(cells, pop, singles, 0.95)
    assert got["n_cells"] == 1
    assert got["share_above_gate"] == 1.0
    assert got["abs_cosine"]["median"] > 0.95


def test_collinearity_table_passes_an_orthogonal_basis():
    cells = [("a=1|b=2", "Q1", "Q1", 3, 0.0, 0.0)]
    pop = {"Q1": np.array([1 / 3, 1 / 3, 1 / 3])}
    # u = (1,-1,0)/k and v = (1,1,-2)/k are orthogonal and both mean-zero
    singles = {("a=1", "Q1"): pop["Q1"] + np.array([0.1, -0.1, 0.0]),
               ("b=2", "Q1"): pop["Q1"] + np.array([0.05, 0.05, -0.10])}
    got = rb.collinearity_table(cells, pop, singles, 0.95)
    assert got["share_above_gate"] == 0.0
    assert got["abs_cosine"]["median"] == pytest.approx(0.0, abs=1e-12)


def test_collinearity_table_skips_a_cell_with_a_missing_tracer():
    cells = [("a=1|b=2", "Q1", "Q1", 3, 0.0, 0.0)]
    pop = {"Q1": np.array([1 / 3, 1 / 3, 1 / 3])}
    got = rb.collinearity_table(cells, pop, {("a=1", "Q1"): pop["Q1"]}, 0.95)
    assert got["n_cells"] == 0
    assert got["abs_cosine"] is None


# ----------------------------------------------------- 9. housekeeping

def test_strip_per_cell_removes_only_the_payload():
    block = {"budget": {"point": 1.0}, "_per_cell": {"keys": []}, "field": "probs"}
    got = rb.strip_per_cell(block)
    assert "_per_cell" not in got
    assert got["budget"] == {"point": 1.0} and got["field"] == "probs"


def test_the_committed_gate_is_not_imported_here():
    """No value in this module may be compared to PAIR_SNR_GATE.

    `instrument_gate.json` demonstrates by execution that the committed pair
    gate is non-finite on a noise-free readout and that its separation leg has
    no instrument-noise analogue, and the registration forbids putting this arm
    on that scale. The cheapest way for that to be violated is for someone to
    import the threshold "just to print it", so the module's namespace is
    checked.
    """
    assert not hasattr(rb, "PAIR_SNR_GATE")
    assert not hasattr(rb, "SEPARATION_GATE")
    assert not hasattr(rb, "snr")
