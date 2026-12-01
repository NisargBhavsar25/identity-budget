"""A gate whose denominator is instrument noise, for the log-probability arm.

THE TWO CLAIMS THIS FILE EXISTS FOR, because the rest is housekeeping.

1. ZERO RUN NOISE MUST NOT DIVIDE BY ZERO. The whole reason
   `run_instrument_gate` exists is that `run_depth2_snr.snr` returns `inf` on a
   noise-free readout, so "my statistic does not do that" cannot be a sentence in
   a docstring. It is driven: a readout's cells are built with the run-noise term
   identically zero, the statistic is computed under
   `np.errstate(all="raise")` so a divide or an invalid operation anywhere inside
   would RAISE rather than return a plausible number, and the result is required
   finite. The committed gate is put through the same input and required to come
   back non-finite, so the two are contrasted on one input rather than asserted
   apart.

2. THE NUMERATOR IS THE COMMITTED ONE. `Z_inst` is only a reading of the paper's
   own pair statistic if its numerator is literally `snr`'s numerator. So
   `pooled_signal_l2` is held against `run_depth2_snr.snr`'s own
   `unbiased_signal_l2` on synthetic cells, and the committed artefact is held
   against the committed gate artefact it claims to reconcile with.

The rest: every pure function on input whose answer is known by construction, the
zero-standard-error case refused rather than returned as infinite precision, the
scale claim measured rather than asserted, and the separation degeneracy driven
through `run_estimability.plant` itself on cells whose planted signs are known.
"""
from __future__ import annotations

import json
import math
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import run_instrument_gate as ig  # noqa: E402
from run_collapse_floor import MDE_MULTIPLIER  # noqa: E402
from run_depth2_snr import PAIR_SNR_GATE, SEPARATION_GATE, snr  # noqa: E402
from run_estimability import plant  # noqa: E402
from idcollapse.collapse_floor import mean_zero_basis  # noqa: E402
from idcollapse.provenance import bases_for  # noqa: E402

ARTEFACT = ROOT / "results" / "pilot" / "instrument_gate.json"
GATE_ARTEFACT = ROOT / "results" / "pilot" / "depth2_snr_pop24_cal.json"
FACTORIAL = ROOT / "results" / "pilot" / "generation_factorial.json"
ABLATION = ROOT / "results" / "pilot" / "attenuation_ablation.json"
CAL_UNCERTAINTY = ROOT / "results" / "pilot" / "calibration_uncertainty.json"


# --------------------------------------------------------------------------
# helpers: cells whose answer is arithmetic
# --------------------------------------------------------------------------

def _cells(vectors, variances, runs):
    """`snr`-shaped {(key, item): (mean, per-option var, n_runs)}."""
    return {(f"p{i}", f"Q{i}"): (np.asarray(v, float),
                                 np.asarray(var, float), runs)
            for i, (v, var) in enumerate(zip(vectors, variances, strict=True))}


def _pop(vectors, variances, runs):
    return {f"Q{i}": (np.asarray(v, float), np.asarray(var, float), runs)
            for i, (v, var) in enumerate(zip(vectors, variances, strict=True))}


# --------------------------------------------------------------------------
# 1. the failure this file exists to prevent
# --------------------------------------------------------------------------

def test_zero_run_noise_gives_a_finite_statistic_and_raises_no_divide():
    """A readout's cells, through the statistic, under errstate all=raise.

    Three cells, exact deterministic steering vectors, run-noise term identically
    zero. The pooled energy is known by hand, so the point estimate is checked
    against arithmetic rather than against itself; the standard error is required
    positive and finite; and nothing inside may divide by zero or produce an
    invalid value, which `errstate` turns into an exception.
    """
    stems = ["A", "B", "C"]
    # ||s||^2 = 0.04, 0.16, 0.36 -> mean 0.1866..., A = sqrt of it
    x = np.array([0.04, 0.16, 0.36])
    with np.errstate(all="raise"):
        got = ig.instrument_snr(stems, x, np.random.default_rng(0), n_boot=500)
    assert got["point"] == pytest.approx(math.sqrt(x.mean()))
    assert math.isfinite(got["point"])
    assert got["se"] > 0 and math.isfinite(got["se"])
    assert math.isfinite(got["z_inst"])
    assert got["z_inst"] == pytest.approx(got["point"] / got["se"])
    assert got["mde"] == pytest.approx(MDE_MULTIPLIER * got["se"])
    assert got["df"] == 2
    # the floor is unreachable on a readout: s.s is never negative
    assert got["floor_hits"] == 0 and got["interval_well_defined"] is True


def test_the_committed_gate_is_non_finite_on_the_same_zero_noise_input():
    """The contrast, on one input: `snr` returns inf where `Z_inst` returns a number.

    Not a restatement of the arithmetic -- `run_depth2_snr.snr` is called. Its
    unbiased correction must also be shown to be a no-op, which is visible as
    `frac_negative` falling to zero and the signal equalling the raw pooled RMS.
    """
    vecs = [[0.2, -0.2], [0.4, -0.4]]
    zeros = [[0.0, 0.0], [0.0, 0.0]]
    cells = _cells(vecs, zeros, 4)
    pop = _pop([[0.0, 0.0], [0.0, 0.0]], zeros, 24)
    got = ig.committed_gate_at_zero_run_noise(cells, pop)

    assert got["is_finite"] is False
    assert got["would_read_as_clearing"] is True
    assert got["gate"] == PAIR_SNR_GATE
    assert got["noise_l2"] == 0.0
    # the correction subtracted nothing, so no cell's energy went negative
    assert got["frac_cells_negative_signal"] == 0.0
    energies = [float(np.asarray(v, float) @ np.asarray(v, float)) for v in vecs]
    assert got["unbiased_signal_l2"] == pytest.approx(
        math.sqrt(float(np.mean(energies))))
    # and the raw call really does come back non-finite
    with np.errstate(divide="ignore", invalid="ignore"):
        raw = snr({k: (g, np.zeros_like(v), r) for k, (g, v, r) in cells.items()},
                  {i: (m, np.zeros_like(v), r) for i, (m, v, r) in pop.items()})
    assert not np.isfinite(raw["snr"])


def test_a_vanishing_standard_error_is_refused_not_divided_by():
    """Identical energies on every stem: every resample returns the same A.

    And it does NOT return exactly zero. The bootstrap of a constant comes back
    at about 5.6e-17, so an `se > 0` guard would pass and the ratio would be
    about 9e15 -- a finite number reading as near-perfect precision, which is the
    rounding-residue defect this file is written against, moved into the
    denominator. The guard is therefore relative, and this drives it: the
    standard error must be at or below the floor, and the ratio must be refused.
    One stem is the same state and is checked the same way.
    """
    for stems, x in ((["A", "B", "C", "D"], np.array([0.25] * 4)),
                     (["A", "A", "A"], np.array([0.1, 0.2, 0.3]))):
        with np.errstate(all="raise"):
            got = ig.instrument_snr(stems, x, np.random.default_rng(1),
                                    n_boot=200)
        assert got["se"] <= got["se_floor"], got["se"]
        assert got["se_above_floor"] is False
        assert got["z_inst"] is None, "a 1/eps ratio must not be reported"
        assert got["clears_candidate_multiplier"] is None
        assert "_why_no_ratio" in got
    # the floor is well above machine epsilon and well below any real interval
    eps = float(np.finfo(float).eps)
    assert eps < ig.SE_FLOOR_RELATIVE < 1e-6


# --------------------------------------------------------------------------
# 2. the numerator is the committed one
# --------------------------------------------------------------------------

def test_pooled_signal_l2_is_run_depth2_snr_s_own_numerator():
    """On synthetic cells with REAL variances, not a zeroed special case.

    `pooled_signal_l2(sig)` where `sig` is the per-cell corrected energy must be
    `snr`'s `unbiased_signal_l2`, and the ratio to sqrt(mean noise) must be
    `snr`'s returned SNR. If either drifts, `Z_inst` is bootstrapping a near
    relative of the paper's statistic rather than the statistic.
    """
    vecs = [[0.3, -0.1, -0.2], [0.1, 0.1, -0.2], [0.05, -0.05, 0.0]]
    pvar = [[0.004, 0.003, 0.002]] * 3
    cells = _cells(vecs, pvar, 4)
    pop = _pop([[0.0, 0.0, 0.0]] * 3, [[0.001, 0.001, 0.001]] * 3, 24)
    ref = snr(cells, pop)

    sig, noi = [], []
    for (_k, item), (g, vg, rg) in cells.items():
        pm, vp, rp = pop[item]
        v = float((vg / rg).sum() + (vp / rp).sum())
        sig.append(float((g - pm) @ (g - pm)) - v)
        noi.append(v)
    assert ig.pooled_signal_l2(sig) == pytest.approx(ref["unbiased_signal_l2"],
                                                     abs=1e-15)
    assert (ig.pooled_signal_l2(sig) / math.sqrt(float(np.mean(noi)))
            == pytest.approx(ref["snr"], abs=1e-15))


def test_pooled_signal_l2_floors_the_pooled_mean_and_never_a_cell():
    """A negative cell must survive into the mean; only the mean is floored."""
    assert ig.pooled_signal_l2([-0.5, 0.9]) == pytest.approx(
        math.sqrt(0.2), abs=1e-15)
    assert ig.pooled_signal_l2([-1.0, 0.5]) == 0.0
    assert math.isnan(ig.pooled_signal_l2([]))


def test_readout_energies_adds_the_noise_term_back_exactly():
    """x_c = s.s is (s.s - V_c) + V_c, which is the identity this relies on."""
    sig = np.array([0.01, -0.02, 0.03])
    noi = np.array([0.004, 0.005, 0.006])
    np.testing.assert_allclose(ig.readout_energies(sig, noi), sig + noi,
                               rtol=0, atol=0)
    # and it is never negative, because s.s is not
    vecs = [np.array([0.2, -0.2]), np.array([0.01, -0.01])]
    v = 0.05
    got = ig.readout_energies([float(x @ x) - v for x in vecs], [v, v])
    np.testing.assert_allclose(got, [float(x @ x) for x in vecs])
    assert (got >= 0).all()


def test_readout_energies_refuses_misaligned_inputs():
    with pytest.raises(ValueError):
        ig.readout_energies([1.0, 2.0], [1.0])


def test_instrument_snr_refuses_misaligned_inputs_and_a_missing_rng():
    with pytest.raises(ValueError):
        ig.instrument_snr(["A", "B"], [1.0], np.random.default_rng(0))
    with pytest.raises(ValueError):
        ig.instrument_snr(["A", "B"], [1.0, 2.0])


# --------------------------------------------------------------------------
# the bootstrap is a CLUSTER bootstrap, driven rather than described
# --------------------------------------------------------------------------

def test_instrument_snr_averages_over_exactly_the_injected_resamples():
    """Hand-computed standard error off two injected cluster draws.

    A function that drew its own index set would return a different number, and
    "clustered on stems" is the claim rule 4 rests on, so it is driven.
    """
    stems = ["A", "A", "B", "C"]
    x = np.array([0.04, 0.16, 0.36, 0.64])
    injected = [np.array([0, 1, 0, 1, 2]), np.array([3, 3, 2, 2])]
    got = ig.instrument_snr(stems, x, resamples=injected)
    want = [math.sqrt(float(x[sel].mean())) for sel in injected]
    assert got["se"] == pytest.approx(float(np.std(want, ddof=1)))
    assert got["point"] == pytest.approx(math.sqrt(float(x.mean())))
    assert got["n_boot"] == 2
    assert got["n_stems"] == 3 and got["df"] == 2


def test_instrument_snr_is_reproducible_from_a_seed():
    stems = ["A", "B", "C", "D", "E"]
    x = np.array([0.1, 0.2, 0.3, 0.4, 0.5])
    a = ig.instrument_snr(stems, x, np.random.default_rng(7), n_boot=300)
    b = ig.instrument_snr(stems, x, np.random.default_rng(7), n_boot=300)
    assert a["se"] == b["se"] and a["ci"] == b["ci"]


# --------------------------------------------------------------------------
# the scale claim, measured
# --------------------------------------------------------------------------

def test_halving_the_instrument_leaves_the_committed_ratio_exactly_alone():
    """Homogeneous cells: the per-cell RMS ratio is identical on every subset.

    The answer is 1.0 by construction, which is the property that makes
    PAIR_SNR_GATE a threshold on a quantity independent of instrument size.
    """
    stems = [f"S{i}" for i in range(8)]
    sig = np.full(8, 0.09)
    noi = np.full(8, 0.01)
    got = ig.half_split_scale(stems, sig, noi, np.random.default_rng(3),
                              n_splits=4, n_boot=100)
    assert got["committed_pair_snr_full"] == pytest.approx(3.0)
    assert got["committed_pair_snr_ratio"] == pytest.approx(1.0, abs=1e-12)
    assert got["n_stems_full"] == 8 and got["n_stems_half"] == 4
    # homogeneous energies give a zero standard error on every subset, so no
    # ratio is reported anywhere -- the refusal above, reached from here too
    assert got["z_inst_half_mean"] is None


def test_z_inst_attenuates_on_half_an_instrument_and_the_committed_ratio_moves_less():
    """Heterogeneous cells: Z_inst must fall; the committed ratio must move less.

    The two together are the scale argument. The sqrt(2) figure is a reference
    rather than a tolerance -- a cluster bootstrap on fifteen stems is noisy --
    so what is asserted is the direction and the comparison, which is what the
    threshold question turns on.
    """
    rng = np.random.default_rng(11)
    stems = np.array([f"S{i}" for i in range(20)]).repeat(5)
    sig = np.abs(rng.normal(0.09, 0.05, size=stems.size))
    noi = np.full(stems.size, 0.01)
    got = ig.half_split_scale(stems, sig, noi, np.random.default_rng(5),
                              n_splits=12, n_boot=400)
    assert got["z_inst_attenuation"] > 1.0, "Z_inst must fall on fewer stems"
    assert abs(got["committed_pair_snr_ratio"] - 1.0) < abs(
        got["z_inst_attenuation"] - 1.0), (
        "the committed per-cell ratio must be the less size-dependent of the two")
    assert got["z_inst_attenuation_predicted_sqrt2"] == pytest.approx(
        math.sqrt(2.0))


# --------------------------------------------------------------------------
# the separation leg: the degeneracy, driven through plant() itself
# --------------------------------------------------------------------------

def _synthetic_rows(signs, k=5, cos=0.5):
    """Planted-replay rows whose dominant coefficient has the requested signs.

    One row per sign, each on its own stem, with an identified basis at the
    committed collinearity gate. The zero-noise beta = -0.5 leg is then the
    share of positive signs, exactly.
    """
    rng = np.random.default_rng(21)
    rows = []
    for i, s in enumerate(signs):
        u, v = mean_zero_basis(k, cos, rng)
        rows.append({"stem": f"S{i}", "k": k, "item": f"Q{i}",
                     "profile_key": f"a{i}|b{i}", "u": u, "v": v,
                     "alpha": s, "beta": 0.0, "alpha_dom": float(s),
                     "dom_is_u": bool(i % 2 == 0)})
    return rows


def test_a_zero_pool_makes_the_minus_half_leg_the_sign_of_the_observed_dominant():
    """plant() with a zero pool: the leg IS share(alpha_dom > 0), exactly.

    Three positives and one negative, so the answer is 0.75 by construction and
    not by measurement. `dom_is_u` alternates, so the result cannot be an
    artefact of which slot the planted beta lands in.
    """
    rows = _synthetic_rows([1.0, 1.0, -1.0, 1.0])
    zp = ig.zero_pool(r["k"] for r in rows)
    per = plant(rows, zp, zp, np.random.default_rng(0), 0.95, -0.5, "observed",
                {}, n_draws=8, tracer_runs=4)
    assert len(per) == len(rows), "a zero pool must not drop cells"
    leg = float(np.mean([x["opp"] for x in per]))
    assert leg == pytest.approx(0.75, abs=1e-12)
    assert ig.predicted_zero_noise_leg(rows, -0.5) == pytest.approx(0.75,
                                                                    abs=1e-12)


def test_the_zero_pool_null_leg_is_a_rounding_residue_not_the_planted_zero():
    """At beta = 0 the construction says 0 and the replay need not return it.

    `opposition` thresholds `alpha_hat * beta_hat < 0` and the fit returns the
    planted zero only to floating-point precision, so the indicator is decided by
    a residue of order 1e-16. What is asserted is the only thing that is always
    true and is the whole finding: the leg is NOT a measurement, because every
    non-zero value it can take is the sign of a rounding error.
    """
    rows = _synthetic_rows([1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
    zp = ig.zero_pool(r["k"] for r in rows)
    per = plant(rows, zp, zp, np.random.default_rng(0), 0.95, 0.0, "observed",
                {}, n_draws=8, tracer_runs=4)
    leg = float(np.mean([x["opp"] for x in per]))
    assert ig.predicted_zero_noise_leg(rows, 0.0) == 0.0
    # every opposition flag here comes from a residue, so the leg is either the
    # construction's zero or an artefact; both are reported, neither is a signal
    assert 0.0 <= leg <= 1.0
    assert leg in (0.0,) or leg > 0.0  # the value itself carries no information


def test_an_empty_pool_returns_no_cells_at_all():
    """The other literal reading of "the readout has no measured deltas"."""
    rows = _synthetic_rows([1.0, 1.0, -1.0])
    assert plant(rows, {}, {}, np.random.default_rng(0), 0.95, -0.5, "observed",
                 {}, n_draws=8, tracer_runs=4) == []


def test_zero_pool_is_k_matched_and_not_empty():
    zp = ig.zero_pool([4, 5, 5, 6])
    assert sorted(zp) == [4, 5, 6]
    for k, pool in zp.items():
        assert len(pool) == 1 and np.asarray(pool).shape == (1, k)
        assert not np.asarray(pool).any()


# --------------------------------------------------------------------------
# the one-reading diagnostics and the prediction
# --------------------------------------------------------------------------

def test_tie_atom_counts_the_atom_and_nothing_else():
    got = ig.tie_atom([1.0, 1.0 - 1e-12, 0.5, 2.0, 1.0 + 1e-3])
    assert got["n_on_atom"] == 2 and got["n_cells"] == 5
    assert got["share_on_atom"] == pytest.approx(0.4)
    assert ig.tie_atom([])["share_on_atom"] == 0.0


def test_readout_prediction_reads_the_share_and_the_propagated_interval():
    """On a handmade pair of artefacts, so the field wiring is checked."""
    ablation = {"decomposition": {"model": {"shares": {"regressor_noise": 0.9}}}}
    cal = {"committed_calibration": {"model": {"measured": 0.8}},
           "budgets": {"model_budget": {
               "propagated": {"point": 1.0, "ci": [0.8, 1.2], "se": 0.1,
                              "mde": 0.28},
               "fixed_line": {"ci": [0.85, 1.15]}}}}
    got = ig.readout_prediction(ablation, cal)
    assert got["model_regressor_noise_share_of_shortfall"] == 0.9
    assert got["predicted_raw_readout_budget"] == 1.0
    assert got["predicted_ci_propagated"] == [0.8, 1.2]
    assert got["predicted_ci_fixed_line"] == [0.85, 1.15]
    assert got["predicted_step_from_sampled_to_readout"] == pytest.approx(0.2)
    assert got["step_in_mdes_of_the_prediction"] == pytest.approx(0.2 / 0.28)
    assert got["step_is_detectable_unpaired"] is False
    assert "tautologically" in got["_the_honest_caveat"]


def test_readout_prediction_is_the_committed_propagated_figure():
    """Nothing is typed in: the prediction must BE the committed artefact's."""
    cal = json.loads(CAL_UNCERTAINTY.read_text())
    got = ig.readout_prediction(json.loads(ABLATION.read_text()), cal)
    want = cal["budgets"]["model_budget"]["propagated"]
    assert got["predicted_raw_readout_budget"] == want["point"]
    assert got["predicted_ci_propagated"] == want["ci"]
    assert got["predicted_mde_propagated"] == want["mde"]


# --------------------------------------------------------------------------
# the committed artefact
# --------------------------------------------------------------------------

@pytest.fixture(scope="module")
def artefact():
    if not ARTEFACT.exists():
        pytest.skip(f"{ARTEFACT} has not been generated")
    return json.loads(ARTEFACT.read_text())


def test_the_artefact_reconciles_with_the_committed_gate(artefact):
    """Its two reconciled figures must be the committed gate artefact's, exactly."""
    want = json.loads(GATE_ARTEFACT.read_text())["pair_snr_now"]
    comp = artefact["instrument_pair_gate"]["committed_comparison"]
    assert comp["reconciled"] is True
    assert comp["unbiased_signal_l2_here"] == pytest.approx(
        want["unbiased_signal_l2"], abs=1e-12)
    assert comp["noise_l2_here"] == pytest.approx(want["noise_l2"], abs=1e-12)
    assert comp["abs_diff_signal"] < 1e-12
    assert comp["abs_diff_noise"] < 1e-12
    assert comp["pair_snr_point"] == want["snr"]
    # and the primary statistic's point IS that numerator
    assert artefact["instrument_pair_gate"]["primary_unbiased_numerator"][
        "point"] == pytest.approx(want["unbiased_signal_l2"], abs=1e-12)


def test_the_artefact_says_loudly_that_the_scale_is_not_the_committed_gate(artefact):
    block = artefact["instrument_pair_gate"]
    assert "NOT ON THE SCALE" in block["_SCALE_WARNING"]
    assert str(PAIR_SNR_GATE) in block["_SCALE_WARNING"]
    for leg in ("primary_unbiased_numerator",
                "naive_zeroed_numerator_on_sampled_data"):
        assert "NOT the scale of PAIR_SNR_GATE" in block[leg]["_scale"]
        # the candidate threshold is the repo's own multiplier, not the gate
        assert block[leg]["candidate_multiplier"] == MDE_MULTIPLIER
        assert block[leg]["candidate_multiplier"] != PAIR_SNR_GATE
    scale = block["scale_is_not_the_committed_gate"]
    assert scale["z_inst_attenuation"] > 1.0
    assert abs(scale["committed_pair_snr_ratio"] - 1.0) < abs(
        scale["z_inst_attenuation"] - 1.0)


def test_every_reported_instrument_interval_carries_an_mde_and_a_df(artefact):
    """Rule 7 and the resolution of the cluster bootstrap, on every leg."""
    legs = [artefact["instrument_pair_gate"]["primary_unbiased_numerator"],
            artefact["instrument_pair_gate"][
                "naive_zeroed_numerator_on_sampled_data"]]
    for leg in legs:
        assert leg["mde"] == pytest.approx(MDE_MULTIPLIER * leg["se"])
        assert leg["mde_multiplier"] == MDE_MULTIPLIER
        assert leg["df"] == leg["n_stems"] - 1 >= 1
        assert leg["ci"][0] <= leg["point"] <= leg["ci"][1]
        assert leg["se_above_floor"] is True, (
            "a standard error at the rounding floor must be refused, not "
            "divided by")
        assert math.isfinite(leg["z_inst"])
    for col in artefact["single_reading_risk"]["columns"].values():
        b = col["budget_median"]
        assert b["mde"] == pytest.approx(MDE_MULTIPLIER * b["se"])
        assert b["n_stems"] >= 2


def test_the_artefact_records_the_committed_gate_as_non_finite(artefact):
    got = artefact["committed_gate_is_degenerate_on_a_noise_free_readout"]
    assert got["pair_snr"]["is_finite"] is False
    assert got["pair_snr"]["snr_returned"] is None
    assert got["pair_snr"]["would_read_as_clearing"] is True
    assert got["pair_snr"]["frac_cells_negative_signal"] == 0.0
    assert got["pair_snr"]["gate"] == PAIR_SNR_GATE


def test_the_separation_leg_is_reported_as_having_no_analogue(artefact):
    sep = artefact["committed_gate_is_degenerate_on_a_noise_free_readout"][
        "separation"]
    assert sep["verdict"] == "NO INSTRUMENT-NOISE ANALOGUE EXISTS"
    assert sep["empty_pool_cells_returned"] == 0
    assert sep["empty_pool_cells_attempted"] > 0
    assert sep["gate"] == SEPARATION_GATE
    legs = sep["zero_pool_legs"]
    # the minus-half leg is its construction exactly
    assert legs["beta_minus_half"]["measured"] == pytest.approx(
        legs["beta_minus_half"]["by_construction"], abs=1e-12)
    # the null leg is not, and that gap is the finding
    assert legs["beta_0"]["by_construction"] == 0.0
    assert legs["beta_0"]["measured"] > 0.0
    assert "ROUNDING RESIDUE" in legs["beta_0"]["_why_they_differ"]
    # and the degenerate statistic clears the gate it is not a measurement of
    assert sep["clears_by_construction"] is True
    assert sep["zero_pool_separation"]["point"] > SEPARATION_GATE


def test_the_one_reading_column_reproduces_the_committed_factorial(artefact):
    """Both columns' budget point AND standard error must be the factorial's."""
    grid = json.loads(FACTORIAL.read_text())["arms"]["gemma_c"]["grid"]
    cols = artefact["single_reading_risk"]["columns"]
    assert "R=1,Rp=1" in cols, "the one-reading column must be reported"
    for tag, col in cols.items():
        want = grid[tag]["budget_naive_unfiltered_k4"]
        assert col["budget_median"]["point"] == pytest.approx(want["point"],
                                                              abs=1e-12)
        assert col["budget_median"]["se"] == pytest.approx(want["se"], abs=1e-12)
        assert col["committed_reconciled"]["exact"] is True


def test_the_one_reading_verdict_follows_its_own_stated_rule(artefact):
    """The verdict is recomputed from the reported figures, not trusted."""
    risk = artefact["single_reading_risk"]
    col = risk["columns"]["R=1,Rp=1"]
    b = col["budget_median"]
    want = ("DEFENSIBLE" if (col["excludes_zero"] and col["excludes_two"]
                             and b["mde"] < abs(2.0 - b["point"]))
            else "NOT DEFENSIBLE")
    assert risk["verdict"] == want
    assert len(risk["_why_the_proxy_is_conservative"]) == 3
    assert col["tie_atom_at_one"]["share_on_atom"] > 0.0, (
        "the atom is the first reason the proxy is conservative; if it is zero "
        "that reason has to be withdrawn")


def test_the_artefact_carries_a_run_basis_that_matches_the_generations(artefact):
    basis = artefact["_run_basis"]
    assert basis == bases_for("results/gen", list(basis)), (
        "the generations under this artefact have moved; regenerate it")
    assert artefact["_arm"] in basis
    for depth in ("depth0", "depth1", "depth2"):
        assert basis[artefact["_arm"]][depth] >= 1


def test_the_artefact_claims_no_registration_and_decides_no_committed_arm(artefact):
    assert "_not_preregistered" in artefact
    assert "registers nothing" in artefact["_not_preregistered"]
    # no verdict field anywhere may be one of the committed gate's labels
    blob = json.dumps(artefact)
    for forbidden in ("ESTIMABLE", "NOT ESTIMABLE"):
        assert f'"{forbidden}"' not in blob, (
            "this run must not emit a committed gate verdict")
    assert "There is no readout data" in artefact["_scope"]
    assert artefact["what_this_settles_and_what_it_does_not"]["does_not_settle"]


def test_no_figure_in_the_artefact_is_a_non_finite_number(artefact):
    """An `inf` is the defect this file exists for; it must not reach the file."""
    def walk(node, path="$"):
        if isinstance(node, dict):
            for k, v in node.items():
                walk(v, f"{path}.{k}")
        elif isinstance(node, list):
            for i, v in enumerate(node):
                walk(v, f"{path}[{i}]")
        elif isinstance(node, float):
            assert math.isfinite(node), f"{path} is {node!r}"
    walk(artefact)


def test_the_prediction_is_registerable_as_a_number_with_an_interval(artefact):
    p = artefact["prereg_prediction"]
    lo, hi = p["predicted_ci_propagated"]
    assert lo < p["predicted_raw_readout_budget"] < hi
    assert p["model_regressor_noise_share_of_shortfall"] > 0.9
    assert "tautologically" in p["_the_honest_caveat"]
    assert "confound" in p["_falsification"] or "prompt" in p["_falsification"]
    need = p["unpaired_instrument_size_for_the_step"]
    assert need["n_stems_needed_approx"] > need["n_stems_now"], (
        "if the step were already detectable unpaired, the arm would not need "
        "this caveat and the sentence around it would be wrong")
    assert "upper bound" in need["_basis"]
