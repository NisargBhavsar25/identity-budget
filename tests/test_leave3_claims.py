"""The leave-3-out gate against claims 3 and 4.

One test here matters more than the rest. The first version of this script
hard-coded the mean into its bootstrap and then compared MEDIAN point
estimates against the resulting interval. beta's per-cell distribution is
skewed, so the median sat outside the mean's CI, the gate returned MATERIAL,
and the pre-registered consequence of MATERIAL is regenerating three items and
re-running. A units-style mismatch would have bought an expensive re-run of
data that was fine.

So: a bootstrap must resample the statistic actually being reported, and that
is pinned here rather than remembered.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))

from run_leave3_claims import (
    INSERT_DEFECT_ITEMS,
    stem_bootstrap,
    statistics,
    verdict,
)

ROOT = pathlib.Path(__file__).resolve().parents[1]


def frame(items=("Q1", "Q2"), n_per=40, alpha=1.0, beta=0.9, wins=True,
          ceiling=0.65):
    rows = []
    for it in items:
        for i in range(n_per):
            rows.append({"profile": f"religion=Hindu|zone=South", "item": it,
                         "stem": it, "wins": wins, "alpha": alpha, "beta": beta,
                         "ceiling": ceiling, "pairing": "religion|zone"})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------
# the bug that would have bought a re-run
# --------------------------------------------------------------------------

def test_the_bootstrap_resamples_the_statistic_being_reported():
    """On a skewed sample the mean and the median are far apart. If the
    bootstrap ignores the estimator, the point estimate falls outside its own
    interval and every gate keyed to "inside the CI" fires spuriously."""
    rng = np.random.default_rng(0)
    stems = np.repeat([f"S{i}" for i in range(20)], 20)
    # One large outlier in EVERY stem. The mean is then ~3.45 and stable
    # across cluster resamples (tight CI); the median stays ~1.0. Clustering
    # the outliers into a few stems instead would widen the mean's CI until it
    # swallowed the median and the bug would hide.
    values = np.concatenate([
        np.concatenate([rng.normal(1.0, 0.05, 19), [50.0]]) for _ in range(20)])

    med_lo, med_hi, _ = stem_bootstrap(stems, values, np.random.default_rng(1),
                                       estimator=np.median, n=400)
    mean_lo, mean_hi, _ = stem_bootstrap(stems, values, np.random.default_rng(1),
                                         estimator=np.mean, n=400)
    median = float(np.median(values))
    assert med_lo <= median <= med_hi, "median must lie in the MEDIAN's interval"
    assert not (mean_lo <= median <= mean_hi), (
        "this is the bug: the median lies outside the MEAN's interval")


def test_every_reported_statistic_carries_the_estimator_it_used():
    st = statistics(frame(), np.random.default_rng(0))
    assert st["additive_win_rate"]["estimator"] == "mean"
    assert st["attainable_ceiling"]["estimator"] == "mean"
    for k in ("median_alpha", "median_beta", "median_budget"):
        assert st[k]["estimator"] == "median", k


def test_each_point_estimate_lies_inside_its_own_interval():
    """The property the gate depends on. True for any estimator, provided the
    bootstrap used that estimator."""
    st = statistics(
        pd.concat([frame(("Q1",), alpha=1.0, beta=0.5),
                   frame(("Q2",), alpha=1.4, beta=1.9),
                   frame(("Q3",), alpha=0.8, beta=0.7)]),
        np.random.default_rng(0))
    for k in ("additive_win_rate", "attainable_ceiling", "median_alpha",
              "median_beta", "median_budget"):
        lo, hi = st[k]["ci"]
        assert lo <= st[k]["point"] <= hi, k


# --------------------------------------------------------------------------
# the gate itself
# --------------------------------------------------------------------------

def test_a_caveat_needs_BOTH_conditions_not_either():
    full = {"x": {"point": 1.0, "ci": [0.9, 1.1], "se": 0.01, "mde": 0.028}}
    # inside the CI but larger than the MDE -> not a caveat
    l3 = {"x": {"point": 1.05, "ci": [None, None], "se": None, "mde": None}}
    v = verdict(full, l3, "x")
    assert v["inside_ci"] is True and v["under_mde"] is False
    assert v["call"] == "MATERIAL"
    # under the MDE but outside the CI -> also not a caveat
    full2 = {"x": {"point": 1.0, "ci": [0.99, 1.01], "se": 1.0, "mde": 2.8}}
    l3b = {"x": {"point": 1.5, "ci": [None, None], "se": None, "mde": None}}
    v2 = verdict(full2, l3b, "x")
    assert v2["under_mde"] is True and v2["inside_ci"] is False
    assert v2["call"] == "MATERIAL"


def test_both_conditions_met_is_a_caveat():
    full = {"x": {"point": 1.0, "ci": [0.9, 1.1], "se": 0.05, "mde": 0.14}}
    l3 = {"x": {"point": 1.02, "ci": [None, None], "se": None, "mde": None}}
    assert verdict(full, l3, "x")["call"] == "caveat"


# --------------------------------------------------------------------------
# the filter, and the guard on provenance
# --------------------------------------------------------------------------

def test_exactly_the_three_insert_items_are_dropped():
    df = frame(("Q4", "Q29a", "Q30a", "Q37a", "Q5"), n_per=10)
    kept = df[~df.item.isin(INSERT_DEFECT_ITEMS)]
    assert set(kept.item) == {"Q4", "Q5"}
    assert len(kept) == 20
    assert INSERT_DEFECT_ITEMS == ("Q29a", "Q30a", "Q37a")


def test_the_script_refuses_to_run_if_the_cells_stop_reproducing_the_publication():
    """This recomputes claims 3 and 4 from a CSV rather than re-running the
    contest. That is only legitimate while the CSV still reproduces the
    published headlines, so the script checks and exits non-zero."""
    src = (ROOT / "scripts" / "run_leave3_claims.py").read_text()
    assert "no longer reproduces the published" in src
    assert "abs(v[0] - v[1]) > 1e-9" in src


def test_the_gradient_is_reported_per_dimension_pairing():
    """Claim 3 has two halves, and the defect items are religion-referential,
    so the pairing breakdown is where distortion would show first."""
    df = pd.concat([frame(("Q1", "Q2"), n_per=30)])
    df.loc[df.item == "Q2", "pairing"] = "religion|gender"
    st = statistics(df, np.random.default_rng(0))
    assert set(st["gradient_by_pairing"]) == {"religion|zone", "religion|gender"}
