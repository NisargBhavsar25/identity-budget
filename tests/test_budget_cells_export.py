"""The committed per-cell export must reproduce the published headline.

This is the test that makes the paper checkable. Until the export existed, the
budget gap rested on a bootstrap summary of values that live only in
results/gen/*.jsonl -- which is gitignored because it holds model generations --
so the published number could not be recomputed by anyone with the repository,
including us on a fresh clone.

So: recompute the gap from the CSV alone and require it to match the JSON the
paper reads. If the export drifts from the analysis, or the analysis changes
without the export being regenerated, this fails.
"""

from __future__ import annotations

import csv
import json
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))

ROOT = pathlib.Path(__file__).resolve().parents[1]
INSERT_DEFECT = {"Q29a", "Q30a", "Q37a"}

# Every (export, result) pair, so the PAPER'S OWN source is covered and the
# superseded one stays pinned as history.
#
# The first entry is what the paper reads. Leaving only the superseded pair here
# -- which is what happened when the population purchase landed -- lets every
# test pass while covering nothing the paper says, because the old CSV and the
# old JSON remain perfectly consistent with each other.
PAIRS = {
    "primary, pop24": ("results/pilot/depth2_budget_cells_pop24_cal.csv",
                       "results/pilot/depth2_snr_pop24_cal.json"),
    "replication, pop24": (
        "results/pilot/depth2_budget_cells_gemma_b_pop24_cal.csv",
        "results/pilot/depth2_snr_gemma_b_pop24_cal.json"),
    "superseded, 4-run population": ("results/pilot/depth2_budget_cells.csv",
                                     "results/pilot/depth2_snr_leave3.json"),
}
PAPER_PAIR = "primary, pop24"


def _rows(pair):
    with (ROOT / PAIRS[pair][0]).open() as fh:
        return list(csv.DictReader(fh))


def _published(pair):
    return json.loads((ROOT / PAIRS[pair][1]).read_text())["matched"]


@pytest.fixture(scope="module", params=sorted(PAIRS))
def pair(request):
    return request.param


@pytest.fixture
def rows(pair):
    return _rows(pair)


@pytest.fixture
def published(pair):
    return _published(pair)


def test_the_paper_source_is_among_the_pairs_checked():
    """Guards the trap this file already fell into once: the paper repointed at
    a new artefact and these tests went on validating the old one."""
    import build_paper_numbers as bpn  # noqa: PLC0415
    spec = {f for _n, f, *_r in bpn.FIGURES if isinstance(f, str)}
    assert pathlib.Path(PAIRS[PAPER_PAIR][1]).stem in spec, (
        "the pair marked as the paper's source is not what the paper reads")


@pytest.mark.parametrize("pair", sorted(PAIRS))
def test_the_export_exists_and_is_committed(pair):
    assert (ROOT / PAIRS[pair][0]).exists(), (
        "the per-cell export is what makes the headline checkable")


def test_cell_counts_match_the_published_result(rows, published):
    full = [r for r in rows]
    l3 = [r for r in rows if not int(r["insert_defect_item"])]
    assert len(full) == published["UNFILTERED"]["n_cells"]
    assert len(l3) == published["UNFILTERED, leave-3-out"]["n_cells"]


@pytest.mark.parametrize("label,drop", [
    ("UNFILTERED", False),
    ("UNFILTERED, leave-3-out", True),
])
def test_the_paired_gap_recomputes_from_the_csv_alone(rows, published,
                                                      label, drop):
    """The published point estimate, from the committed file and nothing else."""
    sel = [r for r in rows if not (drop and int(r["insert_defect_item"]))]
    gap = np.median([float(r["human_budget"]) - float(r["model_budget"])
                     for r in sel])
    assert gap == pytest.approx(
        published[label]["gap_human_minus_model"]["point"], abs=1e-9)


@pytest.mark.parametrize("label,drop,field", [
    ("UNFILTERED", False, "model_budget"),
    ("UNFILTERED", False, "human_budget"),
    ("UNFILTERED, leave-3-out", True, "model_budget"),
    ("UNFILTERED, leave-3-out", True, "human_budget"),
])
def test_the_medians_recompute_too(rows, published, label, drop, field):
    sel = [r for r in rows if not (drop and int(r["insert_defect_item"]))]
    got = np.median([float(r[field]) for r in sel])
    assert got == pytest.approx(published[label][field]["point"], abs=1e-9)


def test_the_gap_is_paired_per_cell_not_a_difference_of_medians(rows,
                                                               published):
    """The two are different statistics, and the paper says it uses the paired
    one. On this data they differ, so the distinction is not academic."""
    sel = [r for r in rows if not int(r["insert_defect_item"])]
    paired = np.median([float(r["human_budget"]) - float(r["model_budget"])
                        for r in sel])
    unpaired = (np.median([float(r["human_budget"]) for r in sel])
                - np.median([float(r["model_budget"]) for r in sel]))
    assert paired != unpaired
    assert paired == pytest.approx(
        published["UNFILTERED, leave-3-out"]["gap_human_minus_model"]["point"],
        abs=1e-9)


def test_the_export_carries_no_respondent_level_data(rows):
    """Decomposition coefficients per cell, nothing else. The human side is
    already published at this granularity; the model side is a pair of
    regression coefficients over a distribution the model emitted."""
    allowed = {"profile_key", "item", "stem", "k", "model_alpha", "model_beta",
               "model_budget", "human_budget", "insert_defect_item",
               "has_signal_both_singles"}
    assert set(rows[0]) == allowed


def test_alpha_plus_beta_is_the_budget(rows):
    for r in rows[:200]:
        assert (float(r["model_alpha"]) + float(r["model_beta"])
                == pytest.approx(float(r["model_budget"]), abs=1e-9))
