"""The shared attainment path, on populations whose composition is known.

`attainment_at_gate` returns a plausible number on any input. These tests
build populations where the answer is known by construction -- additive, so
attainment must sit at the ceiling; collapsed onto one feature, so it must sit
far below -- and run them through the SAME cell builder and the SAME function
the two survey scripts use. A second group pins the generator-order contract:
`rennard_comparison.json` was produced by an inline loop that this module
replaced, and the Indian figure is not to move.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from idcollapse.atp import Wave, build_pair_rows
from idcollapse.attainment import (
    attainment_at_gate,
    cluster_bootstrap_attainment,
    contest_wins,
    nested_ceilings,
)
from idcollapse.groundtruth import additive_ceiling_nested

OPTIONS = ["Agree", "Neutral", "Disagree", "Refused"]
SEX = ["Male", "Female"]
AGE = ["18-29", "30-49", "50-64", "65+"]


def _mean_zero(rng, k, scale):
    v = rng.normal(size=k) * scale
    return v - v.mean()


def _synthetic_wave(rng, n, n_items, truth, scale=0.08):
    """One fake wave in the OpinionQA layout with two dimensions crossed.

    truth = "additive": p(sex, age) = p_pop + s_sex + s_age
    truth = "collapse": p(sex, age) = p_pop + s_dom, the larger-norm planted
                        single, decided per cell as the source study decides
                        it. Two things bound how far below one such a
                        population can score, and neither is the estimator.
                        Each observed single is a MIXTURE of the planted
                        singles its cells kept, so the contest's predictors
                        are not the planted vectors. And a rule that kept one
                        dimension for a whole item would be no test at all: a
                        feature that does nothing in any cell makes "additive"
                        and "keep the dominant" the same population.
    """
    sex = rng.choice(SEX, size=n)
    age = rng.choice(AGE, size=n, p=[0.2, 0.35, 0.25, 0.2])
    weight = rng.uniform(0.5, 1.5, size=n)
    df = pd.DataFrame({"SEX": sex, "AGE": age, "WEIGHT_W99": weight})
    options = {}
    k = len(OPTIONS)
    for j in range(n_items):
        item = f"Q{j}_W99"
        p_pop = rng.dirichlet(np.full(k, 6.0))
        s_sex = {lvl: _mean_zero(rng, k, scale) for lvl in SEX}
        s_age = {lvl: _mean_zero(rng, k, scale) for lvl in AGE}
        answers = np.empty(n, dtype=object)
        for a in SEX:
            for b in AGE:
                sel = (sex == a) & (age == b)
                if truth == "additive":
                    p = p_pop + s_sex[a] + s_age[b]
                else:
                    dom = (s_sex[a] if np.linalg.norm(s_sex[a])
                           >= np.linalg.norm(s_age[b]) else s_age[b])
                    p = p_pop + dom
                p = np.clip(p, 1e-3, None)
                p /= p.sum()
                answers[sel] = rng.choice(OPTIONS, size=sel.sum(), p=p)
        df[item] = answers
        options[item] = list(OPTIONS)
    return Wave(wave="99", df=df, weight_col="WEIGHT_W99", options=options)


def _attainment(truth, seed, n=6_000, n_items=30):
    rng = np.random.default_rng(seed)
    rows = build_pair_rows(_synthetic_wave(rng, n, n_items, truth))
    rows = [r for r in rows if r["n_raw"] >= 100]
    assert len(rows) >= 150, "the synthetic wave must yield enough pair cells"
    return attainment_at_gate(rows, rng, n_sim=200, n_boot=300,
                              collinearity_gate=0.95, cluster_key="cluster_item")


def test_additive_population_attains_its_ceiling():
    """THE property that makes attainment interpretable. Truth is additive by
    construction, so the real share and the ceiling estimate the same thing
    and their ratio must sit at one, up to the sampling noise of ~200 cells."""
    res = _attainment("additive", seed=100)
    assert res["ceiling_kish_nested"] < 0.99, \
        "cells this size must leave the ceiling visibly below one"
    assert 0.88 < res["attainment"] < 1.12, res


def test_collapsed_population_attains_far_less():
    """A population whose pair cells carry only the dominant feature must score
    well below the additive one through the same function. Measured over four
    seeds while writing this: additive 0.97-1.00, collapsed 0.61-0.67. The
    collapsed figure is bounded below by the mixture effect described in
    `_synthetic_wave`, not by the estimator, so the thresholds sit between the
    two bands rather than near zero."""
    coll = _attainment("collapse", seed=101)
    add = _attainment("additive", seed=100)
    assert coll["attainment"] < 0.75, coll
    assert add["attainment"] - coll["attainment"] > 0.25


def test_interval_brackets_the_point_estimate():
    res = _attainment("additive", seed=102)
    lo, hi = res["ci"]
    assert lo <= res["attainment"] <= hi
    assert res["n_clusters"] == 30


def test_contest_wins_matches_score_pair_convention():
    """Ties go to the single; a pair equal to one single is not additive."""
    p_pop = np.array([0.25, 0.25, 0.25, 0.25])
    s_a = np.array([0.1, -0.1, 0.0, 0.0])
    s_b = np.array([0.0, 0.0, 0.1, -0.1])
    assert contest_wins(p_pop, p_pop + s_a, p_pop + s_b, p_pop + s_a + s_b)
    assert not contest_wins(p_pop, p_pop + s_a, p_pop + s_b, p_pop + s_a)


# --------------------------------------------------------------------------
# the generator-order contract
# --------------------------------------------------------------------------

def _rows_for_contract(rng, n=40):
    rows = []
    for i in range(n):
        p_pop = rng.dirichlet(np.full(4, 6.0))
        p_a = np.clip(p_pop + _mean_zero(rng, 4, 0.05), 1e-3, None)
        p_b = np.clip(p_pop + _mean_zero(rng, 4, 0.05), 1e-3, None)
        region_w = rng.uniform(100, 2000, size=4)
        rows.append({"p_pop": p_pop, "p_a": p_a / p_a.sum(),
                     "p_b": p_b / p_b.sum(), "region_w": region_w,
                     "region_n": region_w * 0.6, "wins": bool(rng.integers(2)),
                     "stem": f"stem{i % 7}"})
    return rows


def _legacy_inline(sub, rng, n_sim, n_boot, gate_arg):
    """The loop run_rennard_comparison.py ran before the code moved into
    idcollapse.attainment, copied literally. If this and the function ever
    disagree on the same seed, the committed Indian figure would move on the
    next regeneration."""
    ceilings = []
    for r in sub:
        c, _off = additive_ceiling_nested(
            r["p_pop"], r["p_a"], r["p_b"], r["region_w"], r["region_n"],
            rng, n_sim=n_sim, collinearity_gate=gate_arg)
        ceilings.append(c)
    real = float(np.mean([r["wins"] for r in sub]))
    ceil = float(np.mean(ceilings))
    att = real / ceil if ceil else float("nan")
    stems = np.array([r["stem"] for r in sub])
    wins = np.array([float(r["wins"]) for r in sub])
    cl = np.array(ceilings)

    def att_stat(idx, w=wins, c=cl):
        return float(w[idx].mean() / c[idx].mean()) if c[idx].mean() else np.nan

    uniq = np.unique(stems)
    index = {s: np.flatnonzero(stems == s) for s in uniq}
    boots = []
    for _ in range(n_boot):
        drawn = rng.choice(uniq, size=len(uniq), replace=True)
        v = att_stat(np.concatenate([index[s] for s in drawn]))
        if np.isfinite(v):
            boots.append(v)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return real, ceil, att, float(lo), float(hi)


def test_shared_function_reproduces_the_legacy_loop_bit_for_bit():
    rows = _rows_for_contract(np.random.default_rng(5))
    legacy = _legacy_inline(rows, np.random.default_rng(20260916), 50, 100, 0.95)
    res = attainment_at_gate(rows, np.random.default_rng(20260916), n_sim=50,
                             n_boot=100, collinearity_gate=0.95, cluster_key="stem")
    assert (res["real_share"], res["ceiling_kish_nested"], res["attainment"],
            res["ci"][0], res["ci"][1]) == legacy


def test_generator_state_after_the_call_matches_the_legacy_loop():
    """The Indian script draws MORE from the same generator after this call
    (its Kish-20 block and the out-of-sample contest), so the state it leaves
    behind matters too."""
    rows = _rows_for_contract(np.random.default_rng(6))
    g1, g2 = np.random.default_rng(1), np.random.default_rng(1)
    _legacy_inline(rows, g1, 30, 50, 0.95)
    attainment_at_gate(rows, g2, n_sim=30, n_boot=50, collinearity_gate=0.95,
                       cluster_key="stem")
    assert g1.random() == g2.random()


def test_nested_ceilings_are_in_row_order_and_reproducible():
    rows = _rows_for_contract(np.random.default_rng(7), n=5)
    a = nested_ceilings(rows, np.random.default_rng(3), 40, 0.95)
    b = nested_ceilings(rows, np.random.default_rng(3), 40, 0.95)
    assert a.shape == (5,)
    assert np.array_equal(a, b)


def test_bootstrap_rejects_misaligned_inputs():
    with pytest.raises(ValueError, match="index-aligned"):
        cluster_bootstrap_attainment(np.ones(3), np.ones(3), np.array(["a", "b"]),
                                     np.random.default_rng(0), 10)


def test_attainment_refuses_an_empty_gate():
    with pytest.raises(ValueError, match="no rows"):
        attainment_at_gate([], np.random.default_rng(0), n_sim=10, n_boot=10,
                           collinearity_gate=0.95)
