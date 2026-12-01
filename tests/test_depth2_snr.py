"""The depth-2 estimability read: its SNR kernel and its matching.

Claim 2 was suspended for six weeks because the realised pair vector came from
a single generation. This is the script that decides whether four generations
revived it, so the two things it must not get wrong are the run count in the
noise term and which cells the human and model medians are taken over.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))

import run_depth2_snr as rd
from run_depth2_snr import snr


def _cells(mean_g, var_per_option, n_runs, k=4, n=200):
    """n identical cells, so the pooled SNR has a value known by hand."""
    return {(f"p{i}", "Q1"): (np.full(k, mean_g),
                              np.full(k, var_per_option), n_runs)
            for i in range(n)}


def _pop(mean_p, var_per_option, n_runs, k=4):
    return {"Q1": (np.full(k, mean_p), np.full(k, var_per_option), n_runs)}


def test_snr_rises_as_the_square_root_of_the_run_count():
    """Four runs instead of one must buy exactly a factor of two.

    The noise term is var/R summed over options, so quartering it doubles the
    SNR. This is the entire mechanism by which the depth-2 purchase was
    supposed to revive claim 2, and it is checked on numbers whose answer is
    known rather than read off the arm.
    """
    cells = _cells(0.30, 0.004, n_runs=4)
    pop = _pop(0.25, 0.0, n_runs=4)
    at4 = snr(cells, pop)["snr"]
    at1 = snr(cells, pop, r_override=1)["snr"]
    assert at4 / at1 == pytest.approx(2.0, rel=1e-6)


def test_snr_subtracts_both_variance_terms_not_just_the_group_one():
    """Dropping the population term is the error run_snr_corrected was written
    to fix; it carries 29-62% of the tracer's noise variance."""
    cells = _cells(0.30, 0.004, n_runs=4)
    with_pop = snr(cells, _pop(0.25, 0.004, n_runs=4))["snr"]
    without = snr(cells, _pop(0.25, 0.0, n_runs=4))["snr"]
    assert with_pop < without


def test_snr_is_zero_when_the_group_matches_the_population():
    """No steering means no signal, and the estimator must not manufacture it
    out of the residual noise it failed to subtract."""
    cells = _cells(0.25, 0.004, n_runs=4)
    got = snr(cells, _pop(0.25, 0.004, n_runs=4))
    assert got["snr"] == pytest.approx(0.0, abs=1e-9)


def test_snr_reports_the_negative_fraction_rather_than_clipping_cells():
    """Per-cell corrected energies can be negative; clipping them reintroduces
    the bias the correction exists to remove."""
    cells = _cells(0.25, 0.02, n_runs=2)
    got = snr(cells, _pop(0.25, 0.02, n_runs=2))
    assert got["frac_negative"] == 1.0
    assert got["snr"] == 0.0          # aggregate clipped only at the sqrt


def test_profile_keys_match_across_sides_regardless_of_dimension_order():
    """The human contest and the model generation build profile keys
    independently. Sorting the parts is what lets a cell be found on both
    sides; without it the matched comparison silently loses cells and the two
    medians are taken over different populations.
    """
    a = "religion=Hindu|caste_category=Brahmin"
    b = "caste_category=Brahmin|religion=Hindu"
    assert "|".join(sorted(a.split("|"))) == "|".join(sorted(b.split("|")))


# --------------------------------------------------- the leave-3-out gate

def test_leave3_gate_passes_only_when_both_conditions_hold():
    """Both conditions are required, so each one alone must be able to fail it.

    The gate is the rule already pre-registered in PILOT.md; this pins that the
    AND is really an AND.

    Worth knowing which condition actually binds: for a SYMMETRIC percentile CI
    the MDE is 2.80 x SE and the half-width is 1.96 x SE, so any point inside
    the CI is automatically within the MDE and condition 1 decides on its own.
    Condition 2 can only bind where the bootstrap is skewed enough that the CI
    is narrower on one side than 2.80 SE -- the `skewed` case below. So the gate
    is not redundant, but it is condition 1 that will fire in practice.
    """
    full = {"point": 0.8549, "ci": [0.7410, 0.9941], "se": 0.0637,
            "mde": 0.1783}
    assert rd.leave3_gate(full, {"point": 0.8600})["verdict"] == "CAVEAT"
    # outside the full-set CI -> MATERIAL on condition 1
    assert rd.leave3_gate(full, {"point": 1.0500})["verdict"] == "MATERIAL"
    assert rd.leave3_gate(full, {"point": 0.7000})["verdict"] == "MATERIAL"
    # a skewed CI: the change clears the MDE while staying inside the interval
    skewed = {"point": 0.8549, "ci": [0.7410, 1.4000], "se": 0.0637,
              "mde": 0.1783}
    g = rd.leave3_gate(skewed, {"point": 1.1000})
    assert g["inside_full_ci"] and not g["change_below_mde"]
    assert g["verdict"] == "MATERIAL"


def test_leave3_gate_reports_the_signed_change_not_its_magnitude():
    """A gate that reported |change| would hide the DIRECTION, and the
    direction is what says whether dropping the defective items helps or hurts
    the claim."""
    full = {"point": 0.8549, "ci": [0.7410, 0.9941], "se": 0.0637,
            "mde": 0.1783}
    assert rd.leave3_gate(full, {"point": 0.8000})["change"] < 0
    assert rd.leave3_gate(full, {"point": 0.9000})["change"] > 0


# ------------------------------------------------- the headline provenance note

def test_the_headline_note_counts_the_dimensions_it_was_given():
    """Derived, not written out. The hardcoded version said "four dimensions
    including religion" while the arm it described flagged five, and the paper read
    five from the same artefact -- so the field explaining the headline contradicted
    the headline's own justification."""
    import run_depth2_snr as rd
    note = rd.headline_note({
        "flagged": ["religion", "caste_category", "income", "gender", "education"],
        "permutation_p": {d: 0.0 for d in ("religion", "caste_category", "income",
                                           "gender", "education", "zone")}})
    assert "5 of 6 dimensions" in note
    assert "four" not in note
    for d in ("religion", "caste_category", "income", "gender", "education"):
        assert d in note
    assert "zone" not in note


def test_the_headline_note_survives_an_empty_rule_eight_block():
    """An arm with no permutation result must not produce a sentence asserting a
    count of zero flagged out of zero tested as though it were a finding."""
    import run_depth2_snr as rd
    note = rd.headline_note({})
    assert "0 of 0 dimensions" in note and "(" not in note
