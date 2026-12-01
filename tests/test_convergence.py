"""The convergence test for item 9's condition.

Two tests here are the ones that matter, and they are the ones that make the
result mean anything: fed runs that ARE mean-zero and independent, the slope
must come back at -0.5; fed runs carrying a per-cell component that averaging
cannot remove, it must come back shallower. A test that cannot distinguish
those two cannot support "the condition fails".

The third is a regression guard. The first version of this script scaled the
multinomial null by R, which asks "does averaging R runs buy a draw of
n = 1000*R?" -- a stricter and different question from the one item 9
prescribes. The tell was the ratio RISING with R.
"""

from __future__ import annotations

import math
import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))

from idcollapse.geometry import normalise
import run_convergence
from run_convergence import (N_RUNS, R_VALUES, analyse, disjoint_pairs,
                             tv_at_R)

ROOT = pathlib.Path(__file__).resolve().parents[1]


def cells_from(runs_per_cell, stems):
    return {(f"religion=Hindu", f"Q{i}"): {"stem": stems[i], "runs": r}
            for i, r in enumerate(runs_per_cell)}


def independent_cells(n_cells=60, k=4, n=1000, scale=3.0, seed=0, heavy=0.0):
    """`scale`x-noisier independent multinomial draws per run.

    `heavy`: probability that a run takes a large excursion instead. That makes
    the per-run deviation heavy-tailed at R=1 and Gaussian by R=12, which is
    what bends the slope. An offset alternating with the run index does NOT
    work -- it averages out inside a block of consecutive runs.
    """
    rng = np.random.default_rng(seed)
    out, stems = [], []
    for c in range(n_cells):
        p = rng.dirichlet(np.ones(k) * 3)
        runs = []
        for _ in range(N_RUNS):
            eff = max(int(n / scale ** 2), 5)
            if heavy and rng.random() < heavy:
                eff = max(eff // 25, 2)        # a far-out run
            runs.append(normalise(rng.multinomial(eff, p).astype(float)))
        out.append(runs)
        stems.append(f"S{c % 10}")
    return cells_from(out, stems)


# --------------------------------------------------------------------------
# disjointness -- the design's load-bearing property
# --------------------------------------------------------------------------

def test_groups_within_a_pair_never_share_a_run():
    """Overlap correlates the two averages and would flatter convergence."""
    order = list(range(N_RUNS))
    for R in R_VALUES:
        for ga, gb in disjoint_pairs(order, R):
            assert not set(ga) & set(gb), R
            assert len(ga) == len(gb) == R


def test_R_12_uses_all_24_runs_as_exactly_one_disjoint_pair():
    """This is why 24 runs were bought instead of 18."""
    pairs = disjoint_pairs(list(range(24)), 12)
    assert len(pairs) == 1
    ga, gb = pairs[0]
    assert sorted(ga + gb) == list(range(24))


def test_18_runs_could_not_have_tested_R_12():
    assert disjoint_pairs(list(range(18)), 12) == []
    assert len(disjoint_pairs(list(range(18)), 9)) == 1


# --------------------------------------------------------------------------
# can the slope test tell the two worlds apart?
# --------------------------------------------------------------------------

def test_mean_zero_independent_runs_recover_a_slope_of_minus_one_half():
    """If this fails, a -0.44 on real data means nothing."""
    got = analyse(independent_cells(seed=1), 7, "independent")
    assert got["slope"] == pytest.approx(-0.5, abs=0.05)
    assert got["slope_ci"][0] <= -0.5 <= got["slope_ci"][1]


def test_a_heavy_tailed_run_component_makes_the_slope_shallower():
    """The mechanism the real data's -0.44 is attributed to, and the reason an
    alternating offset does NOT work: it averages out inside a block.

    TV is E|delta| = sigma * c(shape). sigma falls as 1/sqrt(R) whatever the
    shape, but a heavy-tailed delta has a SMALLER c than a Gaussian one, and c
    rises toward the Gaussian value as averaging does its work. TV therefore
    falls more slowly than 1/sqrt(R), which is a shallower slope."""
    base = analyse(independent_cells(seed=2), 7, "independent")
    heavy = analyse(independent_cells(seed=2, heavy=0.15), 7, "heavy-tailed")
    assert heavy["slope"] > base["slope"] + 0.02
    assert heavy["slope"] > -0.5


# --------------------------------------------------------------------------
# the null that item 9 actually prescribes
# --------------------------------------------------------------------------

def test_the_null_is_fixed_at_n_1000_and_does_not_scale_with_R():
    """Item 9 prescribes averaging R runs so a sample behaves like the n the
    PROMPT asks for. Scaling the null by R asks a different question, and its
    symptom is a ratio that RISES with R -- averaging more runs cannot move
    you further from a fixed target."""
    cells = independent_cells(n_cells=30, seed=3)
    _tv1, nulls1, _ = tv_at_R(cells, 1, np.random.default_rng(0))
    _tv12, nulls12, _ = tv_at_R(cells, 12, np.random.default_rng(0))
    assert float(np.mean(nulls1)) == pytest.approx(float(np.mean(nulls12)))

    src = (ROOT / "scripts" / "run_convergence.py").read_text()
    assert "analytic_tv_floor(p_bar, N_PROMPT)" in src
    assert "N_PROMPT * R" not in src


def test_the_ratio_falls_monotonically_with_R_on_independent_data():
    got = analyse(independent_cells(seed=4), 7, "independent")
    ratios = [got["by_R"][R]["ratio_to_multinomial"] for R in R_VALUES]
    assert all(a >= b - 1e-9 for a, b in zip(ratios, ratios[1:])), ratios


# --------------------------------------------------------------------------
# the post-hoc fit is labelled as such
# --------------------------------------------------------------------------

def test_the_floor_fit_is_marked_post_hoc_and_gates_nothing():
    from run_convergence import irreducible_floor

    got = irreducible_floor(independent_cells(n_cells=30, seed=5), 7)
    assert "NOT pre-registered" in got["_posthoc"]
    assert "verdict" not in got
    src = (ROOT / "scripts" / "run_convergence.py").read_text()
    assert "POST-HOC, NOT PRE-REGISTERED" in src


# --------------------------------------------------------------------------
# the provenance gate, and the rule-8 audit added for the second arm
# --------------------------------------------------------------------------

def _runs(n, sha="abc", seeds=None, counts=None):
    """n runs of one cell, well-formed unless an argument says otherwise."""
    key = ("religion=Hindu", "Q4")
    seeds = seeds if seeds is not None else list(range(n))
    counts = counts if counts is not None else [[500 + i, 500 - i]
                                                for i in range(n)]
    shas = sha if isinstance(sha, list) else [sha] * n
    return ({key: None},
            [{key: {"prompt_sha256": shas[i], "seed": seeds[i],
                    "counts": counts[i]}} for i in range(n)])


def test_provenance_passes_on_well_formed_runs():
    cells, per_run = _runs(run_convergence.N_RUNS)
    assert run_convergence.provenance(cells, per_run)["ok"]


def test_provenance_fails_when_the_prompt_drifted_between_runs():
    """The failure that would make every number below it meaningless.

    If the prompt changed at run 4, part of the measured run-to-run spread is a
    prompt difference, and the slope is not about sampling at all.
    """
    n = run_convergence.N_RUNS
    cells, per_run = _runs(n, sha=["abc"] * 4 + ["def"] * (n - 4))
    p = run_convergence.provenance(cells, per_run)
    assert not p["ok"] and not p["one_prompt_hash_per_cell"]


def test_provenance_fails_when_runs_share_a_sampler_seed():
    """Records before c714a03 ran under one engine seed (docs/SCHEMA.md).

    Runs that share a seed are not independent draws, so averaging them cannot
    behave like averaging, and the convergence curve would be measuring
    something else.
    """
    n = run_convergence.N_RUNS
    cells, per_run = _runs(n, seeds=[7] * n)
    p = run_convergence.provenance(cells, per_run)
    assert not p["ok"] and p["min_distinct_seeds_per_cell"] == 1


def test_provenance_fails_when_every_run_returns_the_same_thing():
    n = run_convergence.N_RUNS
    cells, per_run = _runs(n, counts=[[500, 500]] * n)
    p = run_convergence.provenance(cells, per_run)
    assert not p["ok"] and p["cells_with_varying_output"] == 0


def _keys(drop_muslim_frac=0.0):
    """Cells, as (profile_key, item) -- the unit the audit must use."""
    cells, kept = [], set()
    rng = np.random.default_rng(0)
    for religion in ("Hindu", "Muslim"):
        for i in range(200):
            c = (f"religion={religion}|zone=North", f"Q{i}")
            cells.append(c)
            if religion == "Muslim" and rng.random() < drop_muslim_frac:
                continue
            kept.add(c)
    return cells, kept


def test_rule8_retention_counts_cells_not_profiles():
    """The bug this audit shipped with, pinned so it cannot come back.

    Every Muslim CELL is dropped, but the profile key is identical across the
    200 items. Keyed on profiles, one survivor would mark the profile retained
    and the spread would be 0.000 no matter how bad the attrition was.
    """
    cells, kept = _keys(1.0)
    r = run_convergence.rule8_retention(cells, kept, seed=1)
    rates = r["retention_by_dimension"]["religion"]
    assert rates["Hindu"] == 1.0 and rates["Muslim"] == 0.0
    assert "religion" in r["flagged"]


def test_rule8_retention_is_flat_when_nothing_is_dropped():
    keys, kept = _keys(0.0)
    r = run_convergence.rule8_retention(keys, kept, seed=1)
    assert r["flagged"] == []
    assert r["permutation_p"]["religion"] > 0.5


def test_rule8_retention_catches_a_dimension_selecting_filter():
    """Rule 8's whole purpose: attrition that tracks the sensitive dimension.

    Half the Muslim cells are dropped and no Hindu ones. A raw spread would not
    prove that is beyond chance; the permutation null does.
    """
    keys, kept = _keys(0.5)
    r = run_convergence.rule8_retention(keys, kept, seed=1)
    assert "religion" in r["flagged"]
    assert r["permutation_p"]["religion"] < 0.01


def test_rule8_retention_is_reproducible_across_calls():
    """Its generator is its own and seeded, so a 0.05 threshold is not decided
    by wherever the bootstrap left the shared stream."""
    keys, kept = _keys(0.12)
    a = run_convergence.rule8_retention(keys, kept, seed=3)
    b = run_convergence.rule8_retention(keys, kept, seed=3)
    assert a["permutation_p"] == b["permutation_p"]


def test_the_second_arms_R_is_not_testable_at_this_run_count():
    """Pre-registered, and pinned so it cannot quietly be claimed later.

    Verifying R needs two DISJOINT groups of R runs. Gemma B's derived R is 25,
    so it would need 50. The second arm buys the SLOPE; its R stays derived.
    """
    assert 2 * run_convergence.ARMS["gemma_b"]["r_item9"] > run_convergence.N_RUNS
    assert 2 * run_convergence.ARMS["gemma_c"]["r_item9"] <= run_convergence.N_RUNS
    assert (run_convergence.ARMS["gemma_b"]["out"]
            != run_convergence.ARMS["gemma_c"]["out"])
