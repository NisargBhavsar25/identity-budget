"""One item basis for every reported arm: the pure functions, on known answers.

WHAT THESE TESTS ARE FOR

The artefact's whole job is a comparison, and a comparison is the kind of code
that silently returns a plausible wrong number. Three failure modes are worth
the test rows:

  (a) An item filter that drifts from the repository's. `run_common_item_basis`
      asserts its own leave-3-out filter against `planted_replay.headline_cells`
      at build time; the tests below pin the filter itself on synthetic items.

  (b) A count in the wrong unit. Items, stems and cells are three units, and the
      instrument's `max_per_stem: 1` puts items and stems in bijection TODAY,
      which means a units bug is invisible on the real data. So the synthetic
      fixtures deliberately put several items on one stem, where the three counts
      are all different and a confusion cannot hide.

  (c) An MDE for a null that is too generous. The change between two nested
      bases is bootstrapped AS A CHANGE, on one resample of the stems evaluated
      under both bases, because the two medians are strongly positively
      correlated and either side's own MDE is much larger. The test asserts the
      inequality that makes that worth doing.

The verdict logic is pinned on constructed interval triples, where whether a
figure moves outside its own interval is true by construction rather than by
whatever the data happened to do.
"""

from __future__ import annotations

import json
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from run_common_item_basis import (
    BASES,
    COMMITTED,
    COMMON_RULES,
    OUT,
    OWN_PUBLISHED,
    QUANTITIES,
    agreement,
    availability,
    change_boot,
    common_cell_set,
    counts,
    derive_seed,
    halves,
    measure,
    move_verdict,
    on_basis,
    quantity_boot,
    reproduction,
    value,
    verdict,
)

from planted_replay import ARMS

ROOT = pathlib.Path(__file__).resolve().parents[1]


# --------------------------------------------------------------------------
# fixtures. Items and stems are deliberately NOT in bijection here.
# --------------------------------------------------------------------------

def cell(profile, item, stem, model, human, defect=0, k=5):
    return {"profile_key": profile, "item": item, "stem": stem, "k": k,
            "model_alpha": float(model) / 2.0, "model_beta": float(model) / 2.0,
            "model_budget": float(model), "human_budget": float(human),
            "insert_defect_item": int(defect),
            "has_signal_both_singles": 1}


def fixture(n_profiles=6, model=1.0, human=2.0):
    """Four items over two stems, so n_items != n_stems != n_cells.

    Q29a carries the insert defect, so `leave_3_out` drops it. Its per-cell
    values are deliberately extreme, which makes a dropped-or-not-dropped
    mistake move the median rather than hide inside it.
    """
    rows = []
    for p in range(n_profiles):
        prof = f"religion=Hindu|zone=Z{p}"
        rows.append(cell(prof, "A1", "SA", model, human))
        rows.append(cell(prof, "A2", "SA", model, human))
        rows.append(cell(prof, "B1", "SB", model, human))
        rows.append(cell(prof, "Q29a", "SQ29", model + 5.0, human + 5.0,
                         defect=1))
    return rows


# --------------------------------------------------------------------------
# (b) three units, three counts
# --------------------------------------------------------------------------

def test_counts_keep_cells_items_and_stems_in_their_own_units():
    """24 cells over 4 items over 3 stems. All three differ by construction."""
    got = counts(fixture(n_profiles=6))
    assert got == {"n_cells": 24, "n_items": 4, "n_stems": 3}


def test_the_leave_3_out_basis_drops_items_not_stems():
    """Dropping Q29a removes one ITEM and, here, one stem -- but A1 and A2 share
    stem SA, so dropping either leaves the stem count alone. A filter that
    confused the two units would fail one of these two assertions."""
    rows = fixture(n_profiles=6)
    l3 = on_basis(rows, BASES["leave_3_out"])
    assert counts(l3) == {"n_cells": 18, "n_items": 3, "n_stems": 2}
    one_item = on_basis(rows, ("A1",))
    assert counts(one_item) == {"n_cells": 18, "n_items": 3, "n_stems": 3}


def test_the_budget_column_is_the_per_cell_estimators_two_coefficients():
    """`build` refuses a CSV whose model_budget is not model_alpha +
    model_beta, because aggregating anything else would make "the
    repository's estimator, reused" a false claim. Checked on the committed
    CSVs here, which is where it has to hold."""
    from run_common_item_basis import load_cells
    for arm, spec in ARMS.items():
        for c in load_cells(spec[2]):
            assert c["model_budget"] == pytest.approx(
                c["model_alpha"] + c["model_beta"], abs=1e-12), f"{arm}"


def test_bases_are_item_rules_and_leave_3_out_is_the_repositorys_three():
    from run_leave3_claims import INSERT_DEFECT_ITEMS
    assert BASES["all_items"] == ()
    assert BASES["leave_3_out"] == tuple(INSERT_DEFECT_ITEMS)


# --------------------------------------------------------------------------
# the per-cell value: the gap is PAIRED, not a difference of medians
# --------------------------------------------------------------------------

def test_the_gap_is_paired_per_cell_and_not_a_difference_of_medians():
    """Constructed so the two readings differ. Model and human budgets are
    perfectly negatively associated across cells, so the median of the paired
    differences is not the difference of the medians."""
    rows = [cell("p", "A1", "SA", 0.0, 10.0), cell("p", "A2", "SA", 1.0, 2.0),
            cell("p", "B1", "SB", 2.0, 3.0), cell("p", "B2", "SB", 3.0, 4.0)]
    paired = np.median([value(c, "gap_human_minus_model") for c in rows])
    of_medians = (np.median([c["human_budget"] for c in rows])
                  - np.median([c["model_budget"] for c in rows]))
    assert paired == pytest.approx(1.0)        # gaps 10, 1, 1, 1
    assert of_medians == pytest.approx(2.0)    # 3.5 - 1.5
    assert paired != pytest.approx(of_medians)


# --------------------------------------------------------------------------
# the bootstrap clusters on stems (rule 4)
# --------------------------------------------------------------------------

def test_the_bootstrap_clusters_on_stems_and_not_on_cells():
    """One stem's cells all carry the same value, so a stem-clustered resample
    can only ever return one of three values and the interval is wide. A
    cell-level bootstrap over 60 identical-within-stem cells would be far
    tighter. The n_stems the bootstrap reports is the cluster count."""
    rows = []
    for s, v in (("SA", 0.0), ("SB", 1.0), ("SC", 5.0)):
        for p in range(20):
            rows.append(cell(f"p{p}", f"{s}i", s, v, v))
    got = quantity_boot(rows, "model_budget", np.random.default_rng(0), 500)
    assert got["n"] == 60
    assert got["n_stems"] == 3
    assert set(np.round([got["ci"][0], got["ci"][1]], 6)) <= {0.0, 1.0, 5.0,
                                                              0.5, 3.0, 2.5}


def test_measure_reports_every_quantity_and_the_three_counts():
    got = measure(fixture(), lambda q: np.random.default_rng(1), n_boot=200)
    for q in QUANTITIES:
        assert set(("point", "ci", "se", "mde", "n", "n_stems")) <= set(got[q])
    assert got["n_cells"] == 24 and got["n_items"] == 4 and got["n_stems"] == 3


# --------------------------------------------------------------------------
# (c) the change's own MDE is the binding one
# --------------------------------------------------------------------------

def test_the_change_is_zero_when_the_dropped_items_do_not_move_the_median():
    """Every kept cell carries the same value, so dropping an item cannot move
    the median and the bootstrapped change is identically zero with a zero
    interval. A change bootstrap that resampled the two bases INDEPENDENTLY
    would return a non-degenerate interval here."""
    rows = fixture(model=1.0, human=2.0, n_profiles=8)
    for c in rows:
        if c["item"] == "Q29a":
            c["model_budget"] = 1.0        # no longer extreme: medians coincide
    got = change_boot(rows, BASES["all_items"], BASES["leave_3_out"],
                      "model_budget", np.random.default_rng(3), 300)
    assert got["point"] == pytest.approx(0.0)
    assert got["ci"] == [pytest.approx(0.0), pytest.approx(0.0)]
    assert got["se"] == pytest.approx(0.0)
    assert got["resolved_against_its_own_mde"] is False


def test_the_change_mde_is_smaller_than_either_sides_own_mde():
    """The point of bootstrapping the change as a change (rule 7).

    The two bases are nested cell sets over the same stems, so their medians
    move together under a cluster resample and the standard error of the
    difference is much smaller than either standard error. If this inequality
    failed, reporting a null against either side's own MDE would be as good --
    and it is not.
    """
    rng = np.random.default_rng(11)
    rows = []
    for s in range(14):
        base = rng.normal(1.0, 0.6)
        for p in range(8):
            rows.append(cell(f"p{p}", f"i{s}", f"S{s}", base + rng.normal(0, 0.3),
                             base + 0.8 + rng.normal(0, 0.3)))
        rows.append(cell("pX", "Q29a", f"S{s}", base + 2.0, base + 2.0,
                         defect=1))
    own = measure(rows, lambda q: np.random.default_rng(5), n_boot=600)
    ch = change_boot(rows, BASES["all_items"], BASES["leave_3_out"],
                     "model_budget", np.random.default_rng(6), 600)
    assert ch["mde"] < own["model_budget"]["mde"]


def test_a_resample_that_empties_a_basis_is_discarded_and_counted():
    """One stem holds every non-defect cell, so a resample drawing only the
    defect stem leaves `leave_3_out` empty. Those draws must be dropped and
    counted, not silently turned into a nan that poisons the percentiles."""
    rows = [cell(f"p{p}", "A1", "SA", 1.0, 2.0) for p in range(5)]
    rows += [cell(f"p{p}", "Q29a", "SQ", 9.0, 9.0, defect=1) for p in range(5)]
    got = change_boot(rows, BASES["all_items"], BASES["leave_3_out"],
                      "model_budget", np.random.default_rng(7), 400)
    assert got["n_draws_discarded"] > 0
    assert got["n_draws"] + got["n_draws_discarded"] == 400
    assert np.isfinite(got["ci"]).all()


# --------------------------------------------------------------------------
# the verdict: does a figure move outside its OWN interval
# --------------------------------------------------------------------------

def stat(point, lo, hi, mde):
    return {"point": point, "ci": [lo, hi], "se": mde / 2.8, "mde": mde,
            "n": 100, "n_stems": 10, "excludes_zero": bool(lo > 0 or hi < 0)}


def test_a_figure_inside_its_own_interval_and_below_its_mde_is_presentational():
    got = move_verdict(stat(1.00, 0.90, 1.10, 0.15),
                       stat(1.02, 0.91, 1.12, 0.15), None)
    assert got["moves_outside_own_interval"] is False
    assert got["change_below_own_mde"] is True
    assert got["verdict"] == "PRESENTATIONAL"
    assert got["change"] == pytest.approx(0.02)


def test_a_figure_outside_its_own_interval_is_substantive():
    got = move_verdict(stat(1.00, 0.90, 1.10, 0.40),
                       stat(1.30, 1.20, 1.40, 0.40), None)
    assert got["moves_outside_own_interval"] is True
    assert got["change_below_own_mde"] is True      # wide MDE absorbs it
    assert got["verdict"] == "SUBSTANTIVE"


def test_both_conditions_are_required_so_a_wide_mde_cannot_rescue_a_move():
    """The failure this guards: an arm with a huge MDE passes the change test
    while its point estimate has left its own confidence interval. Either
    condition failing must be SUBSTANTIVE, which is PILOT.md's rule."""
    inside_but_over_mde = move_verdict(stat(1.00, 0.50, 1.50, 0.05),
                                       stat(1.20, 0.70, 1.70, 0.05), None)
    assert inside_but_over_mde["common_point_inside_own_ci"] is True
    assert inside_but_over_mde["change_below_own_mde"] is False
    assert inside_but_over_mde["verdict"] == "SUBSTANTIVE"


def test_the_sign_of_the_gap_is_reported_as_an_invariance():
    kept = move_verdict(stat(0.84, 0.70, 0.98, 0.15),
                        stat(0.83, 0.69, 0.97, 0.15), None)
    assert kept["excludes_zero_own"] and kept["excludes_zero_common"]
    assert kept["excludes_zero_unchanged"] is True
    lost = move_verdict(stat(0.84, 0.70, 0.98, 0.15),
                        stat(0.83, -0.10, 1.70, 0.90), None)
    assert lost["excludes_zero_unchanged"] is False


def test_both_containment_directions_are_reported():
    """Containment is not symmetric: a tight common interval can exclude the
    own point while the wide own interval contains the common point. Reporting
    only one direction would be a silent choice."""
    got = move_verdict(stat(1.00, 0.50, 1.50, 0.50),
                       stat(1.40, 1.38, 1.42, 0.02), None)
    assert got["common_point_inside_own_ci"] is True
    assert got["own_point_inside_common_ci"] is False


# --------------------------------------------------------------------------
# rule 5: disjoint halves of the question set
# --------------------------------------------------------------------------

def test_halves_are_disjoint_in_stems_and_exhaust_the_cells():
    rows = fixture(n_profiles=5)
    a, b = halves(rows)
    sa = set(c["stem"] for c in a)
    sb = set(c["stem"] for c in b)
    assert not (sa & sb)
    assert sa | sb == set(c["stem"] for c in rows)
    assert len(a) + len(b) == len(rows)


def test_halves_split_on_stems_and_never_split_a_stem():
    """A stem's cells must all land in one half, or the clusters the bootstrap
    assumes are independent would straddle both halves."""
    rows = fixture(n_profiles=7)
    a, b = halves(rows)
    for stem in set(c["stem"] for c in rows):
        in_a = sum(1 for c in a if c["stem"] == stem)
        in_b = sum(1 for c in b if c["stem"] == stem)
        assert in_a == 0 or in_b == 0


def test_agreement_is_mutual_containment_and_has_no_invented_tolerance():
    near = agreement(stat(1.00, 0.80, 1.20, 0.2), stat(1.05, 0.85, 1.25, 0.2))
    assert near["agree"] is True
    far = agreement(stat(1.00, 0.98, 1.02, 0.02), stat(1.50, 1.48, 1.52, 0.02))
    assert far["agree"] is False
    assert far["a_inside_b_ci"] is False and far["b_inside_a_ci"] is False
    one_way = agreement(stat(1.00, 0.10, 1.90, 0.9),
                        stat(1.50, 1.48, 1.52, 0.02))
    assert one_way["b_inside_a_ci"] is True
    assert one_way["a_inside_b_ci"] is False
    assert one_way["agree"] is False


# --------------------------------------------------------------------------
# availability: the item intersection, and the cell difference beside it
# --------------------------------------------------------------------------

def test_availability_detects_identical_item_sets_across_arms():
    per_arm = {"x": fixture(n_profiles=4), "y": fixture(n_profiles=4)}
    got = availability(per_arm)
    assert got["items_are_identical_across_arms"] is True
    assert got["stems_are_identical_across_arms"] is True
    assert got["intersection"]["n_items"] == 4
    assert got["intersection"]["n_stems"] == 3


def test_availability_names_the_items_an_arm_does_not_share():
    per_arm = {"x": fixture(n_profiles=4),
               "y": [c for c in fixture(n_profiles=4) if c["item"] != "B1"]}
    got = availability(per_arm)
    assert got["items_are_identical_across_arms"] is False
    assert got["per_arm"]["x"]["items_not_in_every_arm"] == ["B1"]
    assert got["per_arm"]["y"]["items_not_in_every_arm"] == []
    assert got["intersection"]["n_items"] == 3


def test_availability_separates_a_shared_item_set_from_a_shared_cell_set():
    """The finding this artefact rests on: arms can agree on every item and
    still not share a cell. Nothing in the item accounting would reveal it, so
    the cell accounting is carried beside it."""
    x = fixture(n_profiles=4)
    y = [dict(c, profile_key=c["profile_key"] + "|other")
         for c in fixture(n_profiles=4)]
    got = availability({"x": x, "y": y})
    assert got["items_are_identical_across_arms"] is True
    assert got["cells_are_identical_across_arms"] is False
    assert got["intersection"]["n_cells"] == 0
    assert common_cell_set({"x": x, "y": y}) == set()


# --------------------------------------------------------------------------
# the verdict roll-up
# --------------------------------------------------------------------------

def _arm_stub(*, moves=False, level_bad_on=(), change_bad=False,
              change_both_null=False):
    own = stat(1.00, 0.90, 1.10, 0.15)
    common = stat(1.40, 1.20, 1.60, 0.15) if moves else stat(1.02, 0.92, 1.12,
                                                             0.15)
    ch = {"point": 0.02, "ci": [-0.01, 0.05], "se": 0.01, "mde": 0.03,
          "n_draws": 10, "n_draws_discarded": 0, "excludes_zero": False,
          "resolved_against_its_own_mde": False}
    per = {q: move_verdict(own, common, ch) for q in QUANTITIES}
    per.update({"shared_basis": "leave_3_out", "own_published_basis":
                "all_items", "is_a_change": True,
                "any_figure_moves_outside_its_own_interval": moves,
                "verdict": "SUBSTANTIVE" if moves else "PRESENTATIONAL"})
    ag = {}
    for basis in BASES:
        ag[basis] = {}
        for q in QUANTITIES:
            bad = (basis, q) in level_bad_on or q in level_bad_on
            ag[basis][q] = agreement(
                stat(1.00, 0.98, 1.02, 0.02),
                stat(1.50, 1.48, 1.52, 0.02) if bad
                else stat(1.00, 0.98, 1.02, 0.02))
    cag = {rule: {q: {
        "half_a": ch, "half_b": ch, "a_inside_b_ci": not change_bad,
        "b_inside_a_ci": not change_bad, "agree": not change_bad,
        "same_sign": True,
        "both_unresolved_against_own_mde": change_both_null,
        "difference_below_the_larger_half_mde": change_both_null,
        "agree_as_two_nulls": change_both_null} for q in QUANTITIES}
        for rule in COMMON_RULES}
    return {"common_minus_own": {rule: per for rule in COMMON_RULES},
            "split_half": {"agreement": ag, "change_agreement": cag}}


def _avail_stub(identical=True):
    return {"items_are_identical_across_arms": identical,
            "stems_are_identical_across_arms": identical}


def test_verdict_is_presentational_when_nothing_leaves_its_own_interval():
    got = verdict({"a": _arm_stub()}, _avail_stub())
    assert got["any_figure_moves_outside_its_own_interval"] is False
    assert got["basis_change_is"] == "PRESENTATIONAL"
    assert got["common_basis_is_a_constraint"] is False


def test_verdict_is_substantive_as_soon_as_one_figure_leaves_its_interval():
    got = verdict({"a": _arm_stub(), "b": _arm_stub(moves=True)},
                  _avail_stub())
    assert got["any_figure_moves_outside_its_own_interval"] is True
    assert got["basis_change_is"] == "SUBSTANTIVE"
    assert any(t.startswith("b/") for t in
               got["figures_moving_outside_their_own_interval"])
    assert not any(t.startswith("a/") for t in
                   got["figures_moving_outside_their_own_interval"])


def test_verdict_separates_a_level_failure_on_every_basis_from_a_basis_effect():
    """A level that fails on BOTH bases is rule 5 failing for that figure, not
    evidence about the basis. Conflating the two would blame the re-basing for a
    figure that does not replicate either way."""
    got = verdict({"a": _arm_stub(level_bad_on=("model_budget",))},
                  _avail_stub())
    assert got["split_halves_agree_on_every_level"] is False
    assert got["split_half_level_disagreements_on_every_basis"] == \
        ["a/model_budget"]


def test_a_level_failure_on_one_basis_only_is_not_called_basis_independent():
    got = verdict({"a": _arm_stub(level_bad_on=(("leave_3_out",
                                                 "model_budget"),))},
                  _avail_stub())
    assert got["split_halves_agree_on_every_level"] is False
    assert got["split_half_level_disagreements_on_every_basis"] == []


def test_two_nulls_that_fail_mutual_containment_are_not_a_disagreement():
    """The exemption must require BOTH halves to be unresolved; a resolved half
    that fails containment is a real disagreement and must stay one."""
    both_null = verdict({"a": _arm_stub(change_bad=True,
                                        change_both_null=True)},
                        _avail_stub())
    assert both_null["split_half_change_disagreements"]
    assert both_null["split_halves_agree_on_the_basis_change"] is True
    not_null = verdict({"a": _arm_stub(change_bad=True,
                                       change_both_null=False)},
                       _avail_stub())
    assert not_null["split_halves_agree_on_the_basis_change"] is False


def test_verdict_reports_the_arms_needing_a_rebase_per_rule():
    """Two shared-basis rules disagree, so "which arms need re-basing" has no
    single answer. Collapsing it to one list made every arm look mis-based."""
    got = verdict({"a": _arm_stub()}, _avail_stub())
    assert set(got["arms_whose_printed_basis_is_not_the_shared_basis"]) == \
        set(COMMON_RULES)


def test_verdict_calls_the_common_basis_a_constraint_only_when_items_differ():
    got = verdict({"a": _arm_stub()}, _avail_stub(identical=False))
    assert got["common_basis_is_a_constraint"] is True


# --------------------------------------------------------------------------
# seeds
# --------------------------------------------------------------------------

def test_derived_seeds_are_deterministic_and_distinct_per_scope():
    assert derive_seed(1, "a", "b") == derive_seed(1, "a", "b")
    assert derive_seed(1, "a", "b") != derive_seed(2, "a", "b")
    assert derive_seed(1, "a", "b") != derive_seed(1, "a", "c")
    assert derive_seed(1, "a", "b") != derive_seed(1, "ab")
    assert 0 <= derive_seed(1, "a") < 2 ** 63


# --------------------------------------------------------------------------
# the committed artefact. These are the rows that say it is about the paper's
# numbers and not about some near-copy of them.
# --------------------------------------------------------------------------

@pytest.mark.skipif(not OUT.exists(), reason="artefact not built")
def test_the_committed_artefact_reproduces_every_published_matched_block():
    doc = json.loads(OUT.read_text())
    for arm, block in doc["arms"].items():
        for basis, rep in block["reproduction"].items():
            assert rep["committed_block_present"], f"{arm}/{basis}"
            assert rep["exact"], f"{arm}/{basis}: {rep['diffs']}"


TRACE = ROOT / "paper" / "generated" / "numbers.trace.json"

# The macro that carries each arm's model budget in the headline table, and the
# basis its trace path must name. If the paper re-bases an arm, this fails and
# OWN_PUBLISHED has to be updated -- which is the point: "the arm's own
# published basis" is a fact about the paper, not a constant to be remembered.
BUDGET_MACRO = {"gemma_c": "ModelBudget", "gemma_b": "ModelBudgetB"}


@pytest.mark.skipif(not TRACE.exists(), reason="paper not built")
def test_own_published_basis_matches_what_the_papers_trace_actually_says():
    figures = json.loads(TRACE.read_text())["figures"]
    from run_common_item_basis import COMMITTED_LABEL
    for arm, macro in BUDGET_MACRO.items():
        path = figures[macro]["path"]
        assert path == f"matched/{COMMITTED_LABEL[OWN_PUBLISHED[arm]]}/" \
                       "model_budget/point", f"{arm}: trace says {path}"
    # Mistral B's budget is DERIVED in the trace, so there is no path to read.
    # Its basis is pinned instead by the committed artefact's own figure: the
    # macro's raw value must equal the full-item matched point and must NOT
    # equal the leave-3-out one.
    raw = figures["ModelBudgetMistralBMatched"]["raw"]
    snr = json.loads(COMMITTED["mistral_b"].read_text())["matched"]
    assert raw == pytest.approx(snr["UNFILTERED"]["model_budget"]["point"])
    assert raw != pytest.approx(
        snr["UNFILTERED, leave-3-out"]["model_budget"]["point"])
    assert OWN_PUBLISHED["mistral_b"] == "all_items"


@pytest.mark.skipif(not TRACE.exists(), reason="paper not built")
def test_the_arms_really_are_printed_on_different_bases():
    """The reviewer's complaint, as a test. If this ever passes trivially --
    every arm on one basis -- this whole artefact is obsolete and should say so
    rather than keep printing a comparison of a basis against itself."""
    assert len(set(OWN_PUBLISHED.values())) > 1


@pytest.mark.skipif(not OUT.exists(), reason="artefact not built")
def test_the_committed_artefact_covers_exactly_the_reported_arms():
    # The script's arms are the ones it has a committed artefact for.
    # planted_replay.ARMS is the registry of every replayable arm and is larger.
    doc = json.loads(OUT.read_text())
    assert set(doc["arms"]) == set(COMMITTED)
    assert set(OWN_PUBLISHED) == set(COMMITTED)
    assert set(COMMITTED) <= set(ARMS)


@pytest.mark.skipif(not OUT.exists(), reason="artefact not built")
def test_the_committed_artefact_carries_both_bases_for_every_arm():
    """The reviewer asked for one basis for all arms "with the alternative as a
    supplementary column". Both columns must exist for every arm, or the
    supplementary column is missing for whichever arm already printed it."""
    doc = json.loads(OUT.read_text())
    for arm, block in doc["arms"].items():
        for basis in BASES:
            m = block["bases"][basis]
            assert m is not None, f"{arm}/{basis}"
            for q in QUANTITIES:
                assert m[q]["point"] is not None


@pytest.mark.skipif(not OUT.exists(), reason="artefact not built")
def test_the_committed_artefact_keeps_items_and_stems_as_separate_counts():
    doc = json.loads(OUT.read_text())
    for block in doc["arms"].values():
        for m in block["bases"].values():
            assert {"n_cells", "n_items", "n_stems"} <= set(m)
    lab = doc["item_count_labelling"]
    assert lab["instrument"]["n_items"] >= \
        lab["per_basis_on_matched_cells"]["all_items"]["n_items"]


@pytest.mark.skipif(not OUT.exists(), reason="artefact not built")
def test_the_committed_artefact_declares_its_provenance():
    doc = json.loads(OUT.read_text())
    for key in ("_what", "_basis", "_run_basis", "_artefacts_read", "_seed",
                "_seed_derivation", "_n_boot", "_mde", "_clustering"):
        assert doc.get(key), key
    assert set(doc["_run_basis"]) == {ARMS[arm][0] for arm in doc["arms"]}
    for path in doc["_artefacts_read"]:
        assert (ROOT / path).exists(), path


@pytest.mark.skipif(not OUT.exists(), reason="artefact not built")
def test_the_committed_artefact_reports_an_mde_for_every_null():
    """Rule 7. A PRESENTATIONAL verdict is a null and must carry the MDE of the
    change itself, not only the arm's own MDE -- and the change's MDE must be
    the smaller of the two, or reporting it bought nothing."""
    doc = json.loads(OUT.read_text())
    for arm, block in doc["arms"].items():
        for rule, ch in block["common_minus_own"].items():
            if not ch.get("is_a_change"):
                continue
            for q in QUANTITIES:
                v = ch[q]
                assert v["own_mde"] > 0, f"{arm}/{rule}/{q}"
                assert v["change_mde_bootstrapped_as_a_change"] > 0
                assert v["change_mde_bootstrapped_as_a_change"] < v["own_mde"]
