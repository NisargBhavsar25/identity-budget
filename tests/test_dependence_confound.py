"""Dependence measures for the ascriptiveness confound, on known answers.

The reviewer's rival explanation is that Indian ascriptive factors are strongly
dependent on each other, and that non-additivity in a regression of a pair
vector on its two marginals is what dependence produces. Testing that needs the
dependence measured correctly, so these check the two statistics against cases
whose values are known by construction.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))

from run_dependence_confound import canon, cramers_v, normalised_mi


def test_independent_factors_give_zero_dependence():
    """An outer-product table is independent by construction."""
    px = np.array([0.5, 0.3, 0.2])
    py = np.array([0.6, 0.4])
    tab = np.outer(px, py) * 10_000
    assert cramers_v(tab, 10_000) == pytest.approx(0.0, abs=1e-9)
    assert normalised_mi(tab) == pytest.approx(0.0, abs=1e-12)


def test_a_deterministic_relation_saturates_both_measures():
    """One level of X implies exactly one level of Y: V = 1, NMI = 1."""
    tab = np.array([[400.0, 0.0], [0.0, 600.0]])
    assert cramers_v(tab, 1000) == pytest.approx(1.0, abs=1e-9)
    assert normalised_mi(tab) == pytest.approx(1.0, abs=1e-9)


def test_cramers_v_uses_the_effective_n_it_is_given():
    """Weights inflate chi-square unless the table is rescaled.

    A weighted table summing to the RAW n would report an association inflated
    by the weighting, on exactly the oversampled minority cells this study is
    about. The same argument makes Kish the divisor everywhere else here, so
    the measure has to move when the effective n does.
    """
    tab = np.array([[300.0, 200.0], [150.0, 350.0]])
    big = cramers_v(tab, 1000)
    small = cramers_v(tab, 250)
    assert big == pytest.approx(small, rel=1e-9), (
        "V is a normalised measure: rescaling the table to n_eff must not "
        "change it, only the chi-square it is built from")


def test_cramers_v_rises_with_association():
    weak = np.array([[260.0, 240.0], [240.0, 260.0]])
    strong = np.array([[450.0, 50.0], [50.0, 450.0]])
    assert cramers_v(strong, 1000) > cramers_v(weak, 1000)


def test_canon_joins_pairings_whatever_order_they_were_written_in():
    """The bug this function exists for.

    itertools.combinations yields "education|religion"; run_construct_test
    writes "religion|education". Keyed on the raw string, 8 of 15 pairings
    silently failed to join and the matched contrast disappeared, while a
    verdict was still printed on the 7 that happened to be alphabetical.
    """
    assert canon("religion|education") == canon("education|religion")
    assert canon("religion|education") == "education|religion"
