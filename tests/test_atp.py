"""The ATP cell construction, checked against the rules it claims to copy.

`idcollapse.atp` says it reproduces the source study's cells: option spaces
in code order with Refused last, levels and pairs gated on raw respondents in
the wave, cells gated on raw respondents on the item, weighted distributions
with raw-n gates. Each rule is exercised here on a wave small enough to count
by hand, because a cell builder that is off by one gate returns a different
population without any error.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from idcollapse.atp import (
    DIM_TO_COL,
    DIM_VALUES,
    HUMAN_CONTEST_EXCLUDED,
    IGNORE_VALUES,
    WAVES,
    Wave,
    build_pair_rows,
    generation_items,
    generation_profiles,
    item_options,
    level_masks,
    load_wave,
    weight_column,
)


def test_fifteen_waves_and_his_exclusion():
    assert len(WAVES) == 15
    assert HUMAN_CONTEST_EXCLUDED == {"49"}
    assert set(DIM_TO_COL) == set(DIM_VALUES) == set(IGNORE_VALUES)


def test_item_options_put_refused_last_in_code_order():
    info = pd.DataFrame({
        "key": ["Q1_W1", "Q2_W1", "GONE_W1"],
        "option_mapping": [
            "{2.0: 'B', 99.0: 'Refused', 1.0: 'A'}",
            "{1.0: 'Yes', 2.0: 'No'}",
            "{1.0: 'x'}",
        ],
    })
    out = item_options(info, {"Q1_W1", "Q2_W1"})
    assert out == {"Q1_W1": ["A", "B", "Refused"], "Q2_W1": ["Yes", "No"]}
    assert "GONE_W1" not in out, "an item missing from responses.csv is skipped"


def test_weight_column_prefers_the_waves_own_weight():
    df = pd.DataFrame({"WEIGHT_W25W26": [1.0], "WEIGHT_W26": [1.0]})
    assert weight_column(df, "26") == "WEIGHT_W26"
    df = pd.DataFrame({"weight_w28w29": [1.0]})
    assert weight_column(df, "29") == "weight_w28w29"
    with pytest.raises(ValueError):
        weight_column(pd.DataFrame({"x": [1.0]}), "26")


def test_level_masks_apply_the_wave_gate_and_the_ignore_list():
    df = pd.DataFrame({
        "SEX": ["Male"] * 120 + ["Female"] * 90 + ["Refused"] * 150,
        "POLPARTY": ["Other"] * 360,
    })
    masks = level_masks(df)
    assert set(masks) == {("Gender", "Male")}, \
        "Female is below 100 in the wave, Refused and Other are ignored"


def _wave(n_pair, n_other_pair=150, n_opt_outside=0, n_missing=0):
    """Two dimensions, one item. (Male, 18-29) holds n_pair rows; the other
    three cells hold n_other_pair each; both levels of each dimension clear
    100 in the wave. Some (Male, 18-29) rows can be given a value outside the
    option space or no value at all."""
    sex, age = [], []
    for s, a, n in (("Male", "18-29", n_pair), ("Male", "30-49", n_other_pair),
                    ("Female", "18-29", n_other_pair),
                    ("Female", "30-49", n_other_pair)):
        sex += [s] * n
        age += [a] * n
    n = len(sex)
    rng = np.random.default_rng(0)
    ans = rng.choice(["Yes", "No", "Refused"], size=n, p=[0.5, 0.4, 0.1]).astype(object)
    ans[:n_opt_outside] = "Not asked"
    ans[n_opt_outside:n_opt_outside + n_missing] = np.nan
    df = pd.DataFrame({"SEX": sex, "AGE": age, "WEIGHT_W7": np.ones(n),
                       "Q_W7": ans})
    return Wave(wave="7", df=df, weight_col="WEIGHT_W7",
                options={"Q_W7": ["Yes", "No", "Refused"]})


def test_pair_cells_are_gated_on_respondents_in_the_wave_then_on_the_item():
    rows = build_pair_rows(_wave(n_pair=150))
    assert len(rows) == 4
    rows = build_pair_rows(_wave(n_pair=99))
    assert len(rows) == 3, "a pair of 99 respondents in the wave is dropped"


def test_raw_n_counts_only_values_in_the_option_space():
    """His dist_n: a respondent whose value is outside the option space, or
    missing, is not a respondent on that item. 120 rows, 15 with a foreign
    value and 10 missing, is 95 on the item -- below the gate."""
    rows = build_pair_rows(_wave(n_pair=120, n_opt_outside=15, n_missing=10))
    assert len(rows) == 3
    rows = build_pair_rows(_wave(n_pair=130, n_opt_outside=15, n_missing=10))
    cell = next(r for r in rows if r["profile"].endswith("18-29|Gender=Male")
                or r["profile"] == "Age=18-29|Gender=Male")
    assert cell["n_raw"] == 105
    assert cell["region_n_raw"][0] == 105


def test_refused_is_an_option_and_the_regions_partition_the_item():
    rows = build_pair_rows(_wave(n_pair=150))
    r = rows[0]
    assert len(r["p_pop"]) == 3
    assert r["p_pop"].sum() == pytest.approx(1.0)
    assert r["region_n_raw"].sum() == 600, "four regions cover every respondent on the item"
    assert r["region_w"].sum() == pytest.approx(600.0)
    assert r["n_eff"] == pytest.approx(r["n_raw"]), "equal weights: Kish n is raw n"
    assert r["kish_ratio"] == pytest.approx(1.0)
    assert r["cluster_wave"] == "W7" and r["cluster_item"] == "W7:Q_W7"


def test_unequal_weights_lower_kish_below_raw():
    wv = _wave(n_pair=150)
    wv.df["WEIGHT_W7"] = np.random.default_rng(1).uniform(0.2, 3.0, len(wv.df))
    r = build_pair_rows(wv)[0]
    assert r["n_eff"] < r["n_raw"]
    assert 0 < r["kish_ratio"] < 1


def test_load_wave_reads_the_opinionqa_layout(tmp_path):
    d = tmp_path / "American_Trends_Panel_W7"
    d.mkdir()
    pd.DataFrame({"QKEY": [1, 2, 3], "WEIGHT_W7": [1.0, 2.0, 1.0],
                  "SEX": ["Male", "Female", "Male"],
                  "Q_W7": ["Yes", "No", "Refused"]}).to_csv(d / "responses.csv", index=False)
    pd.DataFrame({"key": ["Q_W7"],
                  "option_mapping": ["{1.0: 'Yes', 2.0: 'No', 99.0: 'Refused'}"]}
                 ).to_csv(d / "info.csv", index=False)
    wv = load_wave(tmp_path, "7")
    assert wv.weight_col == "WEIGHT_W7"
    assert wv.options == {"Q_W7": ["Yes", "No", "Refused"]}
    assert len(wv.df) == 3


def test_generation_items_are_his_item_list_with_question_text():
    info = pd.DataFrame({
        "key": ["Q1_W1", "GONE_W1"],
        "option_mapping": ["{99.0: 'Refused', 2.0: 'B', 1.0: 'A'}", "{1.0: 'x'}"],
        "question": ["Is it A or B?", "Not fielded"],
    })
    assert generation_items(info, {"Q1_W1"}) == [{
        "var": "Q1_W1", "stem": "Q1_W1", "question": "Is it A or B?",
        "options": ["A", "B", "Refused"], "k": 3}]


def test_generation_profiles_gate_levels_and_pairs_and_keep_his_feature_order():
    """Male and Female clear 100 in the wave, 18-29 and 30-49 too; Refused
    is ignored. (Female, 30-49) holds 99 together, so that pair is dropped.
    Age precedes Gender in his FEATURES, so every pair lists Age first."""
    rows = ([("Male", "18-29")] * 150 + [("Male", "30-49")] * 150
            + [("Female", "18-29")] * 150 + [("Female", "30-49")] * 99
            + [("Refused", "18-29")] * 200)
    df = pd.DataFrame(rows, columns=["SEX", "AGE"])
    got = generation_profiles(df)
    assert got[0].key == "_population"
    assert [p.key for p in got if p.depth == 1] == [
        "Age=18-29", "Age=30-49", "Gender=Male", "Gender=Female"]
    assert [p.key for p in got if p.depth == 2] == [
        "Age=18-29|Gender=Male", "Age=18-29|Gender=Female",
        "Age=30-49|Gender=Male"]
