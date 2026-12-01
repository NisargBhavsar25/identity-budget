"""The prompt-fidelity analysis, on synthetic input where the answer is known.

The calibration machinery is exactly the kind of code that silently returns
plausible wrong numbers, so every function that produces a headline figure here
is exercised against a case whose answer was computed by hand.

The one that matters most is the floor. A between-prompt TV means nothing on
its own -- rule 1 -- and the floor is what turns it into a claim. If the floor
were computed on a different cell set from the comparison, or over a single
arbitrary pair of runs, it would look like a floor and not be one.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))

from run_prompt_fidelity import (
    between_prompt_tv,
    between_run_floor,
    rates,
    rule8,
    stem_bootstrap,
)


def rec(profile="religion=Hindu", item="Q4", *, ok=True, reason=None,
        counts=(500, 500), rescaled=False, ratio=None, stem=None,
        dims=None, authors_ok=True):
    return {
        "profile_key": profile, "item": item, "stem": stem or item,
        "parse_ok": ok, "failure_reason": reason,
        "counts": list(counts) if ok else None,
        "rescaled": rescaled, "rescale_ratio": ratio,
        "authors_parse_ok": authors_ok,
        "dimensions": dims if dims is not None else dict(
            [profile.split("=")]) if "=" in profile else {},
    }


# --------------------------------------------------------------------------
# rates: by MODE, and over the right denominator
# --------------------------------------------------------------------------

def test_failure_modes_are_reported_separately_not_pooled():
    """A single rate averages away the evidence that distinguishes the
    prompt differences: a missing sum constraint predicts bad_sum, a missing
    option count predicts wrong_length."""
    recs = ([rec(ok=False, reason="bad_sum")] * 3
            + [rec(ok=False, reason="wrong_length")] * 1
            + [rec()] * 6)
    got = rates(recs)
    assert got["parse_failure_rate"] == pytest.approx(0.4)
    assert got["failure_counts_by_mode"] == {"bad_sum": 3, "wrong_length": 1}
    assert got["failure_by_mode"]["bad_sum"] == pytest.approx(0.3)


def test_rescale_rate_is_over_parsed_records_not_all_of_them():
    """An unparseable response was never a candidate for rescaling. Dividing
    by n would let a failure-rate difference masquerade as a rescale-rate
    difference -- which is the exact quantity the pre-registered reading
    turns on."""
    recs = ([rec(ok=False, reason="no_json")] * 5
            + [rec(rescaled=True, ratio=1.2)] * 3
            + [rec()] * 2)
    got = rates(recs)
    assert got["n"] == 10
    assert got["parse_failure_rate"] == pytest.approx(0.5)
    assert got["rescale_rate"] == pytest.approx(3 / 5)   # not 3/10
    assert got["median_rescale_magnitude"] == pytest.approx(0.2)


def test_no_failures_gives_an_empty_mode_table_not_a_zero_row():
    got = rates([rec()] * 4)
    assert got["parse_failure_rate"] == 0.0
    assert got["failure_counts_by_mode"] == {}


# --------------------------------------------------------------------------
# rule 8
# --------------------------------------------------------------------------

def test_rule8_finds_the_dimension_failures_select_on():
    """Failures concentrated on one religion and absent on another: a 100%
    spread on religion, nothing on zone."""
    recs = (
        [rec(dims={"religion": "Muslim", "zone": "South"}, ok=False,
             reason="refusal")] * 4
        + [rec(dims={"religion": "Hindu", "zone": "South"})] * 4
    )
    got = rule8(recs)
    assert got["worst_dimension"] == "religion"
    assert got["worst_spread"] == pytest.approx(1.0)
    assert got["by_dimension"]["zone"]["South"] == pytest.approx(0.5)


def test_rule8_reports_no_spread_when_failures_are_even():
    recs = [rec(dims={"religion": r}, ok=(i % 2 == 0), reason="bad_sum")
            for r in ("Hindu", "Muslim") for i in range(4)]
    got = rule8(recs)
    assert got["worst_spread"] == pytest.approx(0.0)


# --------------------------------------------------------------------------
# TV between prompts, and the floor that makes it readable
# --------------------------------------------------------------------------

def test_between_prompt_tv_skips_cells_either_side_failed():
    """A cell one prompt could not answer is not evidence about the other."""
    a = {("p", "Q1"): rec(item="Q1", counts=(1000, 0)),
         ("p", "Q2"): rec(item="Q2", ok=False, reason="no_json")}
    b = {("p", "Q1"): rec(item="Q1", counts=(0, 1000)),
         ("p", "Q2"): rec(counts=(500, 500))}
    vals, stems = between_prompt_tv(a, b)
    assert vals == [pytest.approx(1.0)]
    assert stems == ["Q1"]


def test_floor_averages_over_all_run_pairs_not_one_arbitrary_pair():
    """Three runs give three pairs. Hand-computed: TVs of 0.1, 0.2 and 0.1
    between (0.5,0.5), (0.6,0.4) and (0.4,0.6), mean 2/15."""
    runs = [
        {("p", "Q1"): rec(item="Q1", counts=(500, 500))},
        {("p", "Q1"): rec(item="Q1", counts=(600, 400))},
        {("p", "Q1"): rec(item="Q1", counts=(400, 600))},
    ]
    vals, stems = between_run_floor(runs, {("p", "Q1")})
    assert vals == [pytest.approx((0.1 + 0.2 + 0.1) / 3)]
    assert stems == ["Q1"]


def test_floor_is_restricted_to_the_cells_the_comparison_used():
    """A floor computed on a different cell set is not a floor. The extra
    cell here must not contribute."""
    runs = [
        {("p", "Q1"): rec(item="Q1", counts=(500, 500)), ("p", "Q2"): rec(item="Q2", counts=(0, 1000))},
        {("p", "Q1"): rec(item="Q1", counts=(600, 400)), ("p", "Q2"): rec(item="Q2", counts=(1000, 0))},
    ]
    vals, _ = between_run_floor(runs, {("p", "Q1")})
    assert vals == [pytest.approx(0.1)]


def test_floor_needs_two_parsed_runs_for_a_cell():
    """One run cannot measure run-to-run instability. The cell drops rather
    than contributing a spurious zero, which would drag the floor down and
    manufacture an excess."""
    runs = [
        {("p", "Q1"): rec(item="Q1", counts=(500, 500))},
        {("p", "Q1"): rec(item="Q1", ok=False, reason="bad_sum")},
    ]
    assert between_run_floor(runs, {("p", "Q1")}) == ([], [])


# --------------------------------------------------------------------------
# the bootstrap clusters on stems (rule 4)
# --------------------------------------------------------------------------

def test_bootstrap_clusters_on_stems_not_items():
    """Two stems, perfectly separated values. Clustering on the stem means a
    resample can draw both stems the same way, so the spread is wide. Were it
    resampling items it would concentrate near the grand mean and every CI in
    the study would be silently too narrow."""
    rng = np.random.default_rng(0)
    stems = ["A"] * 50 + ["B"] * 50
    values = [0.0] * 50 + [1.0] * 50
    lo, hi, se = stem_bootstrap(stems, values, rng, n=400)
    assert lo == pytest.approx(0.0, abs=1e-9)
    assert hi == pytest.approx(1.0, abs=1e-9)
    assert se > 0.3


def test_bootstrap_of_a_constant_has_no_width():
    rng = np.random.default_rng(0)
    lo, hi, se = stem_bootstrap(["A", "B", "C"], [0.25] * 3, rng, n=200)
    assert lo == pytest.approx(0.25)
    assert hi == pytest.approx(0.25)
    assert se == pytest.approx(0.0, abs=1e-12)
