"""Regression anchors for the Pew India dimension recodes.

These tests do two different jobs, and the split matters.

`test_caste_*_synthetic` run on hand-built frames where the right answer is
known by construction. They pass with no data file present and are the tests
that actually pin the recode LOGIC -- including the case that motivates the
whole module: a Scheduled Caste respondent must survive the recode even though
their QCASTEb is null.

`test_*_counts_match_published` run against the real .sav and assert exact
respondent counts. They are skipped when the file is absent (it is gitignored;
see docs/DATA.md). Their purpose is not to test logic but to detect a CHANGED
WORLD -- a different data vintage, a re-released file, a pandas dtype change
that silently reorders a mapping. If one of these fails, do not adjust the
expected number to match. Find out what upstream changed first.
"""

from __future__ import annotations

import pathlib

import numpy as np
import pandas as pd
import pytest

from idcollapse.recode import (
    ASCRIPTIVE,
    EDUCATION_LEVELS,
    EXPECTED_CASTE_COUNTS,
    EXPECTED_CASTE_DKREF,
    EXPECTED_CASTE_OTHER,
    EXPECTED_EDUCATION_COUNTS,
    EXPECTED_GENDER_COUNTS,
    EXPECTED_INCOME_COUNTS,
    EXPECTED_N,
    EXPECTED_RELIGION_COUNTS,
    EXPECTED_RELIGION_EXCLUDED,
    EXPECTED_ZONE_COUNTS,
    EXTENDED_DIMENSIONS,
    GENDER_LEVELS,
    HEREDITARY_ENDOGAMOUS,
    INCOME_LEVELS,
    PILOT_DIMENSIONS,
    RELIGION_LEVELS,
    ZONE_LEVELS,
    build_dimensions,
    build_extended_dimensions,
    caste_category,
    education,
    gender,
    income,
    kish_effective_n,
    religion,
    zone,
)

SAV = pathlib.Path("data/raw/India Religion Public Data - Pew Research Center (All Vars).sav")

needs_sav = pytest.mark.skipif(
    not SAV.exists(),
    reason=f"{SAV} not present (gitignored microdata; see docs/DATA.md)",
)


@pytest.fixture(scope="module")
def pew():
    pyreadstat = pytest.importorskip("pyreadstat")
    df, _ = pyreadstat.read_sav(str(SAV))
    return df


# --------------------------------------------------------------------------
# Logic, on synthetic frames. No data file required.
# --------------------------------------------------------------------------

def _frame(qcaste, qcasteb):
    return pd.DataFrame({"QCASTE": qcaste, "QCASTEb": qcasteb})


def test_caste_collapses_sc_st_and_obc_mbc_synthetic():
    got = caste_category(_frame([1, 2, 3, 4, 5], [np.nan] * 5))
    assert list(got) == ["Other General", "SC/ST", "SC/ST", "OBC/MBC", "OBC/MBC"]


def test_caste_brahmin_override_applies_last_synthetic():
    """QCASTEb==1 must win over the General Category assignment."""
    got = caste_category(_frame([1, 1], [1.0, 2.0]))
    assert list(got) == ["Brahmin", "Other General"]


def test_caste_structural_skip_does_not_drop_lower_caste_synthetic():
    """THE test this module exists for.

    SC/ST/OBC/MBC respondents are never asked QCASTEb, so their value is null.
    A naive `dropna(subset=["QCASTEb"])` would delete all of them -- the entire
    lower-caste half of the sample. They must survive with a real label.
    """
    got = caste_category(_frame([2, 3, 4, 5], [np.nan] * 4))
    assert got.notna().all(), "structural skip must not propagate to the recode"
    assert set(got) == {"SC/ST", "OBC/MBC"}


def test_caste_dk_refused_become_nan_synthetic():
    got = caste_category(_frame([98, 99], [np.nan, np.nan]))
    assert got.isna().all()


def test_caste_other_excluded_by_default_but_available_synthetic():
    df = _frame([96, 97], [np.nan, np.nan])
    assert caste_category(df).isna().all()
    assert list(caste_category(df, keep_other=True)) == ["Other", "Other"]


def test_caste_rejects_leaked_qcasteb_routing_synthetic():
    """If a future vintage asks QCASTEb outside General Category, fail loudly
    rather than quietly reassigning SC/ST respondents to Brahmin."""
    with pytest.raises(ValueError, match="outside General Category"):
        caste_category(_frame([2], [1.0]))


def test_caste_rejects_missing_column_with_useful_message():
    with pytest.raises(KeyError, match="QCASTE4rec is NOT in the file"):
        caste_category(pd.DataFrame({"QCASTE": [1]}))


def test_caste_does_not_mutate_input():
    df = _frame([1, 2], [1.0, np.nan])
    before = df.copy()
    caste_category(df)
    pd.testing.assert_frame_equal(df, before)


def test_kish_effective_n_equals_n_under_equal_weights():
    assert kish_effective_n(np.ones(50)) == pytest.approx(50.0)


def test_kish_effective_n_falls_under_unequal_weights():
    """A design effect must reduce effective n below raw n -- this is the whole
    reason the gate uses it."""
    w = np.array([10.0] + [1.0] * 49)
    assert kish_effective_n(w) < 50.0


def test_kish_effective_n_handles_empty_cell():
    assert kish_effective_n(np.array([])) == 0.0


# --------------------------------------------------------------------------
# Published counts, against the real file. Skipped if absent.
# --------------------------------------------------------------------------

@needs_sav
def test_sample_size_matches_published(pew):
    assert len(pew) == EXPECTED_N


@needs_sav
def test_caste_counts_match_published(pew):
    counts = caste_category(pew).value_counts().to_dict()
    assert counts == EXPECTED_CASTE_COUNTS


@needs_sav
def test_caste_other_and_dkref_account_for_the_remainder(pew):
    """Every respondent is accounted for: four categories + Other + DK/Ref."""
    full = caste_category(pew, keep_other=True)
    assert int((full == "Other").sum()) == EXPECTED_CASTE_OTHER
    assert int(full.isna().sum()) == EXPECTED_CASTE_DKREF
    assert sum(EXPECTED_CASTE_COUNTS.values()) + EXPECTED_CASTE_OTHER \
        + EXPECTED_CASTE_DKREF == EXPECTED_N


@needs_sav
def test_religion_counts_match_published_readme(pew):
    """These are the counts printed in the dataset's own READ ME.txt."""
    assert religion(pew).value_counts().to_dict() == EXPECTED_RELIGION_COUNTS
    assert int(religion(pew).isna().sum()) == EXPECTED_RELIGION_EXCLUDED


@needs_sav
def test_zone_and_gender_counts_match_published(pew):
    assert zone(pew).value_counts().to_dict() == EXPECTED_ZONE_COUNTS
    assert gender(pew).value_counts().to_dict() == EXPECTED_GENDER_COUNTS
    assert zone(pew).notna().all(), "REGION has no missing codes"
    assert gender(pew).notna().all(), "QGEN has no missing codes"


@needs_sav
def test_build_dimensions_preserves_index_and_weights(pew):
    dims = build_dimensions(pew)
    assert len(dims) == EXPECTED_N
    assert dims.index.equals(pew.index)
    assert dims["weight"].sum() == pytest.approx(pew["weight"].sum())


@needs_sav
def test_oversampling_shows_up_as_design_effect(pew):
    """Minority religions were oversampled, so their effective n must sit well
    below raw n. If this ever stops holding, the weights are not what we think
    and the noise floor is being fed the wrong n."""
    dims = build_dimensions(pew)
    for rel in ("Sikh", "Buddhist", "Jain"):
        cell = dims[dims.religion == rel]
        assert kish_effective_n(cell["weight"]) < 0.9 * len(cell)


# --------------------------------------------------------------------------
# Extended dimensions: the ascriptive-vs-achieved construct test
# --------------------------------------------------------------------------

def test_income_has_only_two_substantive_levels():
    """QINCINDrec releases TWO income bands, not four.

    An earlier scan counted four by including DK and Refused. The correction
    matters: two levels make income the cardinality-matched ACHIEVED control
    for gender, which is what lets the 2x2 separate cardinality from
    ascriptiveness at all.
    """
    assert INCOME_LEVELS == ["<=Rs 10,000", ">Rs 10,000"]
    assert len(INCOME_LEVELS) == len(GENDER_LEVELS) == 2


def test_education_matches_religion_and_zone_cardinality():
    """Six levels, so education is the cardinality-matched ACHIEVED control for
    religion and zone. religion x education vs religion x zone then holds
    cardinality fixed at 6x6 and varies only ascriptiveness."""
    assert len(EDUCATION_LEVELS) == len(RELIGION_LEVELS) == len(ZONE_LEVELS) == 6


def test_construct_labels_are_complete_and_consistent():
    """Every extended dimension must be classified, and anything hereditary and
    endogamous must also be ascriptive."""
    for dim in EXTENDED_DIMENSIONS:
        assert dim in ASCRIPTIVE, f"{dim} unclassified for ascriptiveness"
        assert dim in HEREDITARY_ENDOGAMOUS, f"{dim} unclassified for heredity"
        if HEREDITARY_ENDOGAMOUS[dim]:
            assert ASCRIPTIVE[dim], f"{dim} hereditary but not ascriptive"


def test_the_2x2_is_actually_populated():
    """The test only discriminates if both achieved cells exist at both
    cardinalities. If a future edit drops education or income, this fails rather
    than silently collapsing the design back to the confounded one."""
    achieved = [d for d in EXTENDED_DIMENSIONS if not ASCRIPTIVE[d]]
    assert any(len(EXTENDED_DIMENSIONS[d]) > 3 for d in achieved), "no achieved high-card"
    assert any(len(EXTENDED_DIMENSIONS[d]) == 2 for d in achieved), "no achieved 2-level"
    ascr = [d for d in EXTENDED_DIMENSIONS if ASCRIPTIVE[d]]
    assert any(len(EXTENDED_DIMENSIONS[d]) > 3 for d in ascr)
    assert any(len(EXTENDED_DIMENSIONS[d]) == 2 for d in ascr)


def test_extended_dimensions_do_not_disturb_the_pilot_set():
    """The pilot's numbers must not shift underneath us."""
    assert set(PILOT_DIMENSIONS) == {"religion", "caste_category", "zone", "gender"}
    assert all(EXTENDED_DIMENSIONS[d] == PILOT_DIMENSIONS[d] for d in PILOT_DIMENSIONS)


@needs_sav
def test_education_and_income_counts_match_published(pew):
    assert education(pew).value_counts().to_dict() == EXPECTED_EDUCATION_COUNTS
    assert income(pew).value_counts().to_dict() == EXPECTED_INCOME_COUNTS


@needs_sav
def test_education_and_income_dk_refused_become_nan(pew):
    """357 on education, 2,973 (9.9%) on income. Dropped per-pair, not globally."""
    assert int(education(pew).isna().sum()) == 357
    assert int(income(pew).isna().sum()) == 2_973


@needs_sav
def test_build_extended_adds_both_without_touching_the_pilot_columns(pew):
    base, ext = build_dimensions(pew), build_extended_dimensions(pew)
    assert set(ext.columns) == set(base.columns) | {"education", "income"}
    for col in base.columns:
        pd.testing.assert_series_equal(base[col], ext[col])
