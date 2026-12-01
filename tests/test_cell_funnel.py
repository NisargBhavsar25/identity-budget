"""The cell funnel's arithmetic, on a synthetic cell set whose stage losses are
known by construction.

WHY A SYNTHETIC SET AND NOT THE REAL ONE

`run_cell_funnel.py` refuses to report unless it reproduces three committed artefacts
and its five stages intersect to exactly the committed matched set, so the real run is
already checked against the data. What is NOT checked by that is the arithmetic: a
sequential decomposition, three competing attributions and a Shapley average are
exactly the kind of code that returns plausible wrong numbers. So the stages here are
built so that every count -- sequential, first-applied, last-applied and Shapley -- can
be read off by hand.

THE FIXTURE

Twelve cells, keyed (profile, item). Two stages, A and B, overlap on purpose, because
the whole point of the order sensitivity is that they do not commute.
"""

from __future__ import annotations

import pathlib
import sys

import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from run_cell_funnel import (DOMINANCE, coverage_verdict, dimensions_of,
                             extremes, first_applied_marginals,
                             last_applied_marginals, level_of,
                             retention_by_level, sequential_funnel,
                             shapley_loss, spread)


# ---------------------------------------------------------------------------
# key helpers
# ---------------------------------------------------------------------------

def test_level_of_and_dimensions_of():
    key = "religion=Muslim|zone=North"
    assert level_of(key, "religion") == "Muslim"
    assert level_of(key, "caste_category") is None
    assert dimensions_of(key) == {"religion", "zone"}


def test_dimensions_of_ignores_depth_zero_key():
    assert dimensions_of("_population") == set()


# ---------------------------------------------------------------------------
# the funnel fixture: twelve cells, three stages, hand-countable losses
# ---------------------------------------------------------------------------

def fixture():
    """Twelve cells and three stages with known, deliberately overlapping losses.

    Cells are numbered 1..12 and carried as ("religion=X", "Qn").

      COV   drops 7..12                                 -> removes 6 applied first
      GATE  drops 5, 6, 9, 10                           -> removes 4 applied first
      K4    drops 3, 6, 11                              -> removes 3 applied first

    Survivors of all three: 1, 2, 4, 7? no -- 7 is dropped by COV. The intersection is
    {1, 2, 4}, so the total loss is 9.

    Sequential in the order COV, GATE, K4:
      COV  12 -> 6   removes 6   (7..12)
      GATE  6 -> 4   removes 2   (5, 6)
      K4    4 -> 3   removes 1   (3)
    """
    cells = [(f"religion=R{(i - 1) % 3}", f"Q{i}") for i in range(1, 13)]
    idx = {c: i + 1 for i, c in enumerate(cells)}
    cov = {c for c in cells if idx[c] <= 6}
    gate = {c for c in cells if idx[c] not in (5, 6, 9, 10)}
    k4 = {c for c in cells if idx[c] not in (3, 6, 11)}
    return cells, {"COV": cov, "GATE": gate, "K4": k4}, idx


def test_sequential_funnel_counts_are_exact():
    cells, sets, idx = fixture()
    rows = sequential_funnel(cells, sets, ("COV", "GATE", "K4"))
    assert [r["stage"] for r in rows] == ["COV", "GATE", "K4"]
    assert [r["n_before"] for r in rows] == [12, 6, 4]
    assert [r["n_after"] for r in rows] == [6, 4, 3]
    assert [r["removed"] for r in rows] == [6, 2, 1]
    # the loss is 9, so the shares are 6/9, 2/9, 1/9 and they sum to one
    assert [r["share_of_loss"] for r in rows] == pytest.approx(
        [6 / 9, 2 / 9, 1 / 9])
    assert sum(r["share_of_loss"] for r in rows) == pytest.approx(1.0)


def test_sequential_funnel_depends_on_the_order():
    """THE property that makes the order sensitivity necessary rather than decorative."""
    cells, sets, _idx = fixture()
    first = sequential_funnel(cells, sets, ("COV", "GATE", "K4"))
    second = sequential_funnel(cells, sets, ("GATE", "K4", "COV"))
    by_stage_first = {r["stage"]: r["removed"] for r in first}
    by_stage_second = {r["stage"]: r["removed"] for r in second}
    assert by_stage_first != by_stage_second
    assert by_stage_first["COV"] == 6 and by_stage_second["COV"] == 3
    # but the end point does not move, which is what makes the sets a decomposition
    assert first[-1]["n_after"] == second[-1]["n_after"] == 3


def test_first_and_last_applied_marginals_bracket_the_sequential_loss():
    cells, sets, _idx = fixture()
    first = first_applied_marginals(cells, sets)
    last = last_applied_marginals(cells, sets)
    assert first == {"COV": 6, "GATE": 4, "K4": 3}
    # applied last, each stage is credited only with cells no other stage takes:
    # after COV and K4 the survivors are {1,2,4,5}; GATE then removes only 5.
    # after COV and GATE the survivors are {1,2,3,4}; K4 then removes only 3.
    # after GATE and K4 the survivors are {1,2,4,7,8,12}; COV then removes 7,8,12.
    assert last == {"COV": 3, "GATE": 1, "K4": 1}
    for name in sets:
        assert last[name] <= first[name]


def test_shapley_sums_to_the_loss_and_lies_inside_the_bounds():
    cells, sets, _idx = fixture()
    shap = shapley_loss(cells, sets)
    first = first_applied_marginals(cells, sets)
    last = last_applied_marginals(cells, sets)
    assert sum(shap.values()) == pytest.approx(9.0)
    for name in sets:
        assert last[name] - 1e-9 <= shap[name] <= first[name] + 1e-9


def test_shapley_is_order_free():
    """Permuting the dict's insertion order cannot move a Shapley value."""
    cells, sets, _idx = fixture()
    a = shapley_loss(cells, sets)
    reordered = {k: sets[k] for k in ("K4", "COV", "GATE")}
    b = shapley_loss(cells, reordered)
    assert a == pytest.approx(b)


def test_a_stage_that_removes_nothing_is_credited_nothing():
    """The Kish stage's real behaviour: it retains every cell, so its blame is zero
    under every attribution rule. A decomposition that credited it anything would be
    reproducing the paper's error."""
    cells, sets, _idx = fixture()
    sets = dict(sets, KISH=set(cells))
    rows = sequential_funnel(cells, sets, ("COV", "KISH", "GATE", "K4"))
    kish = next(r for r in rows if r["stage"] == "KISH")
    assert kish["removed"] == 0
    assert kish["retention"] == pytest.approx(1.0)
    assert first_applied_marginals(cells, sets)["KISH"] == 0
    assert last_applied_marginals(cells, sets)["KISH"] == 0
    assert shapley_loss(cells, sets)["KISH"] == pytest.approx(0.0)


def test_stage_sets_intersect_to_the_funnel_end_point():
    cells, sets, idx = fixture()
    end = set(cells)
    for keep in sets.values():
        end &= keep
    assert {idx[c] for c in end} == {1, 2, 4}


# ---------------------------------------------------------------------------
# retention by level: the quantity the paper's sentence is about
# ---------------------------------------------------------------------------

def test_retention_by_level_excludes_cells_without_the_dimension():
    before = [("religion=Hindu|zone=North", "Q1"),
              ("religion=Hindu|zone=South", "Q1"),
              ("caste_category=SC/ST|zone=North", "Q1")]
    after = [("religion=Hindu|zone=North", "Q1")]
    tbl = retention_by_level(before, after, "religion")
    assert tbl == {"Hindu": {"kept": 1, "total": 2, "retention": 0.5}}


def test_retention_by_level_recovers_a_known_ordering():
    before = ([("religion=Muslim|zone=North", f"Q{i}") for i in range(10)]
              + [("religion=Jain|zone=North", f"Q{i}") for i in range(10)])
    after = ([("religion=Muslim|zone=North", f"Q{i}") for i in range(2)]
             + [("religion=Jain|zone=North", f"Q{i}") for i in range(9)])
    tbl = retention_by_level(before, after, "religion")
    assert tbl["Muslim"]["retention"] == pytest.approx(0.2)
    assert tbl["Jain"]["retention"] == pytest.approx(0.9)
    assert spread(tbl) == pytest.approx(0.7)
    assert extremes(tbl) == (["Muslim"], ["Jain"])


def test_extremes_returns_ties_whole():
    tbl = {"A": {"kept": 1, "total": 2, "retention": 0.5},
           "B": {"kept": 1, "total": 2, "retention": 0.5},
           "C": {"kept": 2, "total": 2, "retention": 1.0}}
    assert extremes(tbl) == (["A", "B"], ["C"])


# ---------------------------------------------------------------------------
# the pre-registered verdict
# ---------------------------------------------------------------------------

def test_verdict_threshold_is_strictly_more_than_half():
    assert coverage_verdict(DOMINANCE + 1e-9) == "FUNNEL DOMINATED BY COVERAGE"
    assert coverage_verdict(DOMINANCE) == "FUNNEL NOT DOMINATED BY COVERAGE"
    assert coverage_verdict(0.756) == "FUNNEL DOMINATED BY COVERAGE"
    assert coverage_verdict(0.356) == "FUNNEL NOT DOMINATED BY COVERAGE"
