"""The analysis-side filter audit: rule 8, applied to filters rather than
generation failures."""

from __future__ import annotations

import pytest

from idcollapse.audit import WARN_SPREAD, audit_filter, parse_profile_key


def test_parse_profile_key():
    assert parse_profile_key("religion=Muslim|zone=North") == [
        ("religion", "Muslim"), ("zone", "North")]


def test_parse_ignores_depth_zero_and_malformed_terms():
    assert parse_profile_key("_population") == []
    assert parse_profile_key("religion=Hindu|garbage") == [("religion", "Hindu")]


def test_even_filter_has_no_spread():
    before = ["religion=Hindu|zone=North"] * 20 + ["religion=Muslim|zone=North"] * 20
    after = ["religion=Hindu|zone=North"] * 10 + ["religion=Muslim|zone=North"] * 10
    a = audit_filter("half", before, after)
    assert a.retention == pytest.approx(0.5)
    assert a.worst_spread()[1] == pytest.approx(0.0)
    assert not a.selects_on_a_dimension


def test_religion_selected_filter_is_caught():
    """THE case this module exists for: a filter that keeps nearly every Hindu
    cell and few Muslim ones, which is invisible in an overall retention rate."""
    before = (["religion=Hindu|zone=North"] * 100
              + ["religion=Muslim|zone=North"] * 100)
    after = ["religion=Hindu|zone=North"] * 95 + ["religion=Muslim|zone=North"] * 40
    a = audit_filter("halves available", before, after)
    assert a.retention == pytest.approx(0.675)    # looks unremarkable
    dim, spread = a.worst_spread()
    assert dim == "religion"
    assert spread == pytest.approx(0.55)
    assert a.selects_on_a_dimension
    assert "SELECTS ON RELIGION" in a.report()


def test_spread_just_under_the_threshold_does_not_warn():
    n = 1000
    keep_a = int(n * 0.90)
    keep_b = int(n * (0.90 - WARN_SPREAD + 0.01))
    before = ["religion=Hindu"] * n + ["religion=Sikh"] * n
    after = ["religion=Hindu"] * keep_a + ["religion=Sikh"] * keep_b
    assert not audit_filter("borderline", before, after).selects_on_a_dimension


def test_a_dimension_wiped_out_entirely_reports_zero_retention():
    before = ["religion=Hindu|caste_category=Brahmin"] * 10 + \
             ["religion=Jain|caste_category=Brahmin"] * 10
    after = ["religion=Hindu|caste_category=Brahmin"] * 10
    a = audit_filter("gate", before, after)
    assert a.rates()["religion"]["Jain"] == pytest.approx(0.0)
    assert a.rates()["caste_category"]["Brahmin"] == pytest.approx(0.5)
    assert a.worst_spread() == ("religion", pytest.approx(1.0))


def test_empty_before_does_not_divide_by_zero():
    a = audit_filter("nothing", [], [])
    assert a.retention != a.retention        # nan, not a crash
    assert a.worst_spread() == ("", 0.0)
