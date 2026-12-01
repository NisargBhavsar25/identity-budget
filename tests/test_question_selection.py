"""The question-selection rule, on synthetic inventories.

The selection rule decides the cluster count, and the cluster count decides
whether every CI in the study is honest. It is exactly the kind of code that
returns a plausible-looking 30 items while quietly counting one battery twice,
so it gets tested on input where the right answer is known by construction.

No .sav required: every test here builds its own inventory frame.
"""

from __future__ import annotations

import json
import pathlib
import sys

import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))

import build_item_inventory as B


def _inv(rows):
    """Build a minimal inventory frame. rows = (var, stem, label)."""
    return pd.DataFrame([
        {"var": v, "order": i, "stem": s,
         "canonical_stem": B.canonical_stem(s), "label": lab,
         "k_rule": 4, "k_substantive": 3, "k_observed": 5,
         "nonmissing_rate": 1.0, "valid_rate": 1.0, "routing_spread": 0.0,
         "is_demographic": False, "is_multiselect": False}
        for i, (v, s, lab) in enumerate(rows)
    ])


# --------------------------------------------------------------------------
# stem parsing
# --------------------------------------------------------------------------

def test_stem_comes_from_label_prefix_not_varname():
    """Battery items must collapse onto the stem Pew writes in the label."""
    assert B.question_stem("Q11ya", "Q11y. Just your impression, ...") == "Q11y"
    assert B.question_stem("Q6c", "Q6. Now I am going to read ...") == "Q6"


def test_stem_falls_back_to_varname_when_label_prefix_unusable():
    """QPOVa has no digits, so neither the label prefix nor the varname regex
    yields a stem and the varname is used verbatim. That is why the QPOV
    battery needs an alias entry rather than a parser fix -- the parser has
    nothing to work with."""
    assert B.question_stem("QPOVa", "no leading stem here") == "QPOVa"
    assert B.canonical_stem(B.question_stem("QPOVa", "x")) == "QPOV"


# --------------------------------------------------------------------------
# alias map
# --------------------------------------------------------------------------

def test_canonical_stem_merges_the_women_men_parallel_items():
    """QW21/QM21 are two parallel ASK ALL items, not a routed battery.

    The codebook marks both ASK ALL, so every respondent answered both. They are
    merged on measured coupling, not routing: QW21a vs QM21a is r=0.828, against
    r=0.839 for two items WITHIN one battery and r=0.12-0.14 for the pairs we
    deliberately leave unmerged. Calling them two clusters would claim an
    independence the data contradicts.
    """
    assert B.canonical_stem("QW21") == B.canonical_stem("QM21") == "Q21"


def test_canonical_stem_merges_letter_suffixed_batteries():
    assert B.canonical_stem("Q43a") == B.canonical_stem("Q43c") == "Q43"
    assert B.canonical_stem("QPOVa") == B.canonical_stem("QPOVc") == "QPOV"


def test_canonical_stem_is_identity_for_unaliased_stems():
    assert B.canonical_stem("Q17") == "Q17"


# --------------------------------------------------------------------------
# the cap
# --------------------------------------------------------------------------

def test_cap_one_yields_one_item_per_canonical_stem():
    pool = _inv([(f"V{i}", f"Q{i}", f"Q{i}. text {i}") for i in range(10)])
    got = B.select(pool, n_items=5, max_per_stem=1)
    assert len(got) == 5
    assert got.canonical_stem.nunique() == 5


def test_cap_applies_to_canonical_stem_not_raw_stem():
    """THE test the alias map exists for.

    QW21a and QM21a have different raw stems but count as one question. At cap=1
    the selector must take only ONE of them -- otherwise the cluster count says 2
    where the honest answer is 1, and no cap setting would ever catch it.
    """
    pool = _inv([
        ("QW21a", "QW21", "QW21. How important is it to stop women ..."),
        ("QM21a", "QM21", "QM21. How important is it to stop men ..."),
        ("Q99", "Q99", "Q99. unrelated"),
    ])
    got = B.select(pool, n_items=3, max_per_stem=1)
    assert len(got) == 2, "must not take both halves of one split battery"
    assert set(got["var"]) == {"QW21a", "Q99"}


def test_selection_respects_questionnaire_order():
    pool = _inv([(f"V{i}", f"Q{i}", f"Q{i}. text") for i in range(10)])
    got = B.select(pool, n_items=3, max_per_stem=1)
    assert list(got["var"]) == ["V0", "V1", "V2"]


def test_selection_stops_short_rather_than_breaking_the_cap():
    """An exhausted pool returns fewer items; it never exceeds the cap."""
    pool = _inv([("A", "Q1", "Q1. t"), ("B", "Q1", "Q1. t"), ("C", "Q1", "Q1. t")])
    got = B.select(pool, n_items=30, max_per_stem=1)
    assert len(got) == 1


def test_cap_two_still_available_for_the_sensitivity_appendix():
    pool = _inv([("A", "Q1", "Q1. t"), ("B", "Q1", "Q1. t"), ("C", "Q1", "Q1. t")])
    assert len(B.select(pool, n_items=30, max_per_stem=2)) == 2


# --------------------------------------------------------------------------
# the alias detector
# --------------------------------------------------------------------------

def test_detector_flags_an_unmapped_near_duplicate_pair():
    inv = _inv([
        ("XA", "QZ90", "QZ90. How important is it to stop women in your community"),
        ("XB", "QZ91", "QZ91. How important is it to stop men in your community"),
    ])
    flagged = B.detect_unmapped_aliases(inv)
    assert {"QZ90", "QZ91"} == set(flagged[0][:2])


def test_detector_ignores_stems_sharing_only_a_response_scale():
    """Q23 and Q70 share an agree/disagree preamble but ask different things.
    Suppressed explicitly, so the detector stays useful rather than noisy."""
    inv = _inv([
        ("A", "Q23", "Q23. Please tell me whether you completely agree, mostly agree"),
        ("B", "Q70", "Q70. Please tell me if you completely agree, mostly agree"),
    ])
    assert B.detect_unmapped_aliases(inv) == []


def test_detector_is_quiet_on_already_mapped_aliases():
    inv = _inv([
        ("QW21a", "QW21", "QW21. How important is it to stop women in your community"),
        ("QM21a", "QM21", "QM21. How important is it to stop men in your community"),
    ])
    assert B.detect_unmapped_aliases(inv) == []


def test_detector_ignores_genuinely_different_questions():
    inv = _inv([
        ("A", "Q1", "Q1. How often do you follow the news?"),
        ("B", "Q2", "Q2. Who should be responsible for earning money in a family?"),
    ])
    assert B.detect_unmapped_aliases(inv) == []


# --------------------------------------------------------------------------
# identity exclusions
# --------------------------------------------------------------------------

@pytest.mark.parametrize("var", ["QSUFIrec", "QHINDU", "QSIKHrec", "QDENOMrec"])
def test_own_sect_items_are_treated_as_demographics(var):
    """Asking a religion-conditioned profile to name its own sect is circular.

    QSUFIrec is the dangerous one: non-Sufis were recoded to "I am not a Sufi"
    rather than left null, so it reads as 100% non-missing and sails past the
    response-rate filter despite a 0.367 substantive response rate.
    """
    assert var in B.DEMOGRAPHIC


def test_eligibility_excludes_demographic_and_multiselect():
    inv = _inv([("A", "Q1", "Q1. t"), ("B", "Q2", "Q2. t"), ("C", "Q3", "Q3. t")])
    inv.loc[0, "is_demographic"] = True
    inv.loc[1, "is_multiselect"] = True
    assert list(B.eligible(inv)["var"]) == ["C"]


def test_eligibility_enforces_k_and_response_rate_bounds():
    inv = _inv([("A", "Q1", "Q1. t"), ("B", "Q2", "Q2. t"),
                ("C", "Q3", "Q3. t"), ("D", "Q4", "Q4. t")])
    inv.loc[0, "k_rule"] = 2                 # below MIN_K: degenerate
    inv.loc[1, "k_rule"] = 9                 # above MAX_K
    inv.loc[2, "nonmissing_rate"] = 0.80     # below the response-rate floor
    assert list(B.eligible(inv)["var"]) == ["D"]


# --------------------------------------------------------------------------
# the two pre-registered filters beyond the original rule
# --------------------------------------------------------------------------

def test_valid_rate_floor_is_defined_on_substantive_responses():
    """An item can be 100% non-missing and still be mostly "don't know".

    QSUFIrec is the real instance: non-Sufis were recoded to "I am not a Sufi"
    rather than left null, so nonmissing_rate is 1.0 while valid_rate is 0.367.
    A floor defined on nonmissing_rate would let it straight through, which is
    why MIN_VALID_RATE is checked against valid_rate.
    """
    inv = _inv([("GOOD", "Q1", "Q1. t"), ("QSUFI_LIKE", "Q2", "Q2. t")])
    inv.loc[1, "valid_rate"] = 0.367          # nonmissing_rate stays 1.0
    assert list(B.eligible(inv)["var"]) == ["GOOD"]


def test_valid_rate_floor_is_non_binding_on_a_clean_item():
    """Pre-registered but must not bite anything legitimate: the worst item in
    the selected set scores 0.924, comfortably above the 0.90 floor."""
    inv = _inv([("A", "Q1", "Q1. t")])
    inv.loc[0, "valid_rate"] = 0.924
    assert list(B.eligible(inv)["var"]) == ["A"]
    assert B.MIN_VALID_RATE == 0.90


def test_routing_filter_excludes_items_routed_away_from_one_group():
    """Q33c ("prayed at a Church?") is asked of NON-Christians only: non-missing
    1.000 for every other religion and 0.000 for Christians.

    Such an item leaves Christian profiles with NO human ground truth at all,
    and the emptiness is perfectly correlated with the feature under study. It
    was in the selected set before this filter existed.
    """
    inv = _inv([("Q33c_LIKE", "Q33", "Q33. ... c. Church"), ("CLEAN", "Q4", "Q4. t")])
    inv.loc[0, "routing_spread"] = 1.0
    assert list(B.eligible(inv)["var"]) == ["CLEAN"]


def test_routing_threshold_sits_inside_the_observed_gap():
    """145 pool items score below 0.005 and 17 above 0.337, nothing between, so
    the exact threshold is not a tuned parameter."""
    assert 0.005 < B.MAX_ROUTING_SPREAD < 0.337


def test_routing_spread_is_zero_for_an_ask_all_item():
    df = pd.DataFrame({"Q": [1, 2, 1, 2, 1, 2]})
    dims = pd.DataFrame({"religion": list("HHMMCC"), "weight": [1.0] * 6})
    assert B.routing_spread(df, "Q", dims) == pytest.approx(0.0)


def test_routing_spread_is_one_for_an_item_routed_to_a_single_group():
    df = pd.DataFrame({"Q": [1, 2, None, None, None, None]})
    dims = pd.DataFrame({"religion": list("HHMMCC"), "weight": [1.0] * 6})
    assert B.routing_spread(df, "Q", dims) == pytest.approx(1.0)


def test_routing_spread_ignores_the_weight_column():
    """`weight` is not a conditioning dimension and must not be grouped on."""
    df = pd.DataFrame({"Q": [1, 2, 1, 2]})
    dims = pd.DataFrame({"religion": list("HHMM"), "weight": [1.0, 2.0, 3.0, 4.0]})
    assert B.routing_spread(df, "Q", dims) == pytest.approx(0.0)


# --------------------------------------------------------------------------
# Q33c: the named regression case for the routing filter
# --------------------------------------------------------------------------

SAV = pathlib.Path(
    "data/raw/India Religion Public Data - Pew Research Center (All Vars).sav")
needs_sav = pytest.mark.skipif(
    not SAV.exists(),
    reason=f"{SAV} not present (gitignored microdata; see docs/DATA.md)")


def test_q33c_shape_is_caught_by_the_routing_filter_synthetic():
    """Q33c ("Have you ever prayed at a ...? c. Church") is asked of
    NON-Christians only.

    This is missingness perfectly correlated with the feature under study. It
    sat in the selected set before the routing filter existed, and nothing
    downstream would have flagged it: Christian profiles would simply have had
    fewer cells, and the deficit would have read as ordinary attrition.

    Reconstructed here on synthetic data so the filter cannot be weakened
    without this failing.
    """
    df = pd.DataFrame({"Q33c": [1, 2, 1, 2, None, None]})
    dims = pd.DataFrame({
        "religion": ["Hindu", "Hindu", "Muslim", "Muslim", "Christian", "Christian"],
        "weight": [1.0] * 6,
    })
    spread = B.routing_spread(df, "Q33c", dims)
    assert spread == pytest.approx(1.0), "routed item must score the maximum"
    assert spread > B.MAX_ROUTING_SPREAD, "and must therefore be excluded"


def test_routing_filter_would_admit_q33c_if_threshold_were_relaxed():
    """Guards the threshold itself, not just the mechanism: if someone raises
    MAX_ROUTING_SPREAD above 1.0 to 'fix' a pool-size problem, Q33c returns."""
    inv = _inv([("Q33c", "Q33", "Q33. ... c. Church")])
    inv.loc[0, "routing_spread"] = 1.0
    assert len(B.eligible(inv)) == 0
    assert B.MAX_ROUTING_SPREAD < 1.0


@needs_sav
def test_q33c_is_routed_away_from_christians_in_the_real_data():
    """Pins the actual observed pattern, not a reconstruction of it."""
    import pyreadstat

    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))
    from idcollapse.recode import build_dimensions

    df, _ = pyreadstat.read_sav(str(SAV))
    dims = build_dimensions(df)
    rates = dims[dims.religion.notna()].groupby("religion").apply(
        lambda g: df.loc[g.index, "Q33c"].notna().mean(), include_groups=False)
    assert rates["Christian"] == pytest.approx(0.0), "asked of non-Christians only"
    assert rates.drop("Christian").min() == pytest.approx(1.0), "asked of everyone else"
    assert B.routing_spread(df, "Q33c", dims) == pytest.approx(1.0)


@needs_sav
def test_q33c_is_absent_from_the_selected_question_set():
    """End-to-end: whatever the pool looks like, Q33c must not be selected."""
    selected = {it["var"] for it in
                json.loads(pathlib.Path("results/pilot/question_set.json").read_text())["items"]}
    assert "Q33c" not in selected
    assert "QSUFIrec" not in selected
