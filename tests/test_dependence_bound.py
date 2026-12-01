"""The dependence bound, on synthetic joints where the answer is known.

The reviewer's objection is that marginal steering vectors on a dependent joint
double-count what the features share, so a human budget near two could be
dependence rather than additive composition. The script answers by planting an
additive and a one-feature population on the survey's own joint and reading the
budget each returns through the same marginal vectors. That machinery is
exactly the kind that returns a plausible wrong number in silence, so every
piece is checked here against a value derived by hand.

Noise-free plants (rng=None) are used where exactness is claimed, because the
answer is then known to machine precision. The noisy path is checked
separately for closeness at a large effective n.
"""

from __future__ import annotations

import pathlib
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "scripts"))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from run_dependence_bound import (
    MISSING,
    VERDICTS,
    additive_population,
    budget_statistics,
    collapse_population,
    draw_population,
    fit_additive_effects,
    joint_cells_for_item,
    paired_difference_bootstrap,
    parse_profile,
    read_verdict,
    score_pair_cells,
    weakest_pairings,
)

# Three fixed zero-sum directions in a K=4 response space (mean-zero subspace is
# 3-dimensional, so these can be independent). Unit norm.
G = np.array([1.0, -1.0, 0.0, 0.0]) / np.sqrt(2)
H = np.array([0.0, 0.0, 1.0, -1.0]) / np.sqrt(2)
U = np.array([1.0, 1.0, -1.0, -1.0]) / 2.0
MU4 = np.array([0.30, 0.30, 0.20, 0.20])


def zero_sum(effects: dict, marginal_w: dict) -> dict:
    """Re-centre a dict {level: vector} to weighted zero sum under marginal_w."""
    total = sum(marginal_w.values())
    mean = sum(marginal_w[l] * np.asarray(v) for l, v in effects.items()) / total
    return {l: np.asarray(v) - mean for l, v in effects.items()}


def two_dim_joint(W: np.ndarray, mu, e_a: dict, e_b: dict):
    """Joint cells over a 2-D table W (rows A, cols B) with additive truth.

    Returns (P, W_flat, labels, level_index, pairs) with P the ADDITIVE
    population, so fit_additive_effects has a known answer to recover.
    """
    La, Lb = W.shape
    P, Wf, la, lb = [], [], [], []
    for a in range(La):
        for b in range(Lb):
            if W[a, b] <= 0:
                continue
            P.append(mu + e_a[a] + e_b[b])
            Wf.append(W[a, b])
            la.append(a)
            lb.append(b)
    labels = [np.array(la), np.array(lb)]
    level_index = [{f"a{a}": a for a in range(La)}, {f"b{b}": b for b in range(Lb)}]
    pairs = [((0, f"a{a}"), (1, f"b{b}")) for a in range(La) for b in range(Lb)]
    return np.array(P), np.array(Wf), labels, level_index, pairs


def budgets(coefs):
    return np.array([c[0] + c[1] for c in coefs if c is not None])


# --------------------------------------------------------------------------
# (a) an INDEPENDENT joint: additive returns two, collapse returns one
# --------------------------------------------------------------------------

def independent_case():
    """A 3 x 3 independent joint. Dimension A dominates at levels a0 and a1,
    B dominates at a2, so the collapse plant keeps A in six cells and B in
    three. Effects are weighted zero sum under the marginals. A's small
    component lies along U and B's effects in span(G, H), so no synthetic
    basis is near-collinear and every cell is identified."""
    wa = np.array([0.5, 0.3, 0.2])
    wb = np.array([0.4, 0.35, 0.25])
    W = np.outer(wa, wb)
    e_a = {0: 0.10 * G,
           1: -(0.10 * wa[0] / wa[1]) * G - (0.01 * wa[2] / wa[1]) * U,
           2: 0.01 * U}
    e_b = zero_sum({0: 0.03 * H, 1: 0.03 * (G + H) / np.sqrt(2), 2: -0.02 * H},
                   {b: wb[b] for b in range(3)})
    assert np.allclose(sum(wa[a] * e_a[a] for a in range(3)), 0.0)
    for b in range(3):
        assert 0.01 < np.linalg.norm(e_b[b]) < 0.10, np.linalg.norm(e_b[b])
    return two_dim_joint(W, MU4, e_a, e_b), e_a, e_b


def test_fit_recovers_the_conditional_effects_exactly():
    (P, W, labels, _li, _pairs), e_a, e_b = independent_case()
    mu, eff, r2 = fit_additive_effects(P, W, labels)
    assert mu == pytest.approx(MU4, abs=1e-10)
    for a in range(3):
        assert eff[0][a] == pytest.approx(e_a[a], abs=1e-10)
    for b in range(3):
        assert eff[1][b] == pytest.approx(e_b[b], abs=1e-10)
    assert r2 == pytest.approx(1.0, abs=1e-10)


def test_independent_joint_additive_returns_two_and_collapse_returns_one():
    """Additive: (1, 1) on every cell. Collapse: (1, 0) on every cell whose
    kept feature is kept across its whole level, so the median is one.

    The three minority-kept cells pin a property of the plant worth knowing:
    through marginal vectors a one-feature composer OVER-spends on the feature
    it rarely keeps. Under independence the rebuilt baseline is
    w_a0 e_A[a0] + w_a1 e_A[a1], the B marginal is w_a2 e_B[b], and the pair
    vector is s_A + (1 / w_a2) s_B exactly, so the cell returns (1, 1 / w_a2).
    """
    (P, W, labels, li, pairs), _e_a, _e_b = independent_case()
    wa2 = 0.2
    mu, eff, _ = fit_additive_effects(P, W, labels)
    p_add, clipped_add = additive_population(mu, eff, labels)
    p_col, clipped_col, kept = collapse_population(mu, eff, labels)
    assert clipped_add == 0 and clipped_col == 0
    assert p_add == pytest.approx(P, abs=1e-12)
    # six cells keep A (a0, a1), three keep B (a2)
    assert list(kept) == [0, 0, 0, 0, 0, 0, 1, 1, 1]

    add = score_pair_cells(pairs, p_add, W, labels, li)
    col = score_pair_cells(pairs, p_col, W, labels, li)
    assert all(c is not None for c in add)
    assert budgets(add) == pytest.approx(np.full(9, 2.0), abs=1e-9)
    assert all(c is not None for c in col)
    for c in col[:6]:
        assert c[0] == pytest.approx(1.0, abs=1e-9)
        assert c[1] == pytest.approx(0.0, abs=1e-9)
    for c in col[6:]:
        assert c[0] == pytest.approx(1.0, abs=1e-9)
        assert c[1] == pytest.approx(1.0 / wa2, abs=1e-9)
    assert np.median(budgets(col)) == pytest.approx(1.0, abs=1e-9)


def test_noisy_additive_plant_at_large_n_stays_near_two():
    (P, W, labels, li, pairs), _, _ = independent_case()
    mu, eff, _ = fit_additive_effects(P, W, labels)
    p_add, _ = additive_population(mu, eff, labels)
    rng = np.random.default_rng(7)
    drawn = draw_population(p_add, np.full(len(W), 2e6), rng)
    assert drawn != pytest.approx(p_add, abs=0.0)       # noise was applied
    add = score_pair_cells(pairs, drawn, W, labels, li)
    assert np.median(budgets(add)) == pytest.approx(2.0, abs=0.05)


def test_noise_free_draw_returns_the_population_itself():
    P = np.array([[0.5, 0.3, 0.2], [0.1, 0.1, 0.8]])
    out = draw_population(P, np.array([5.0, 5.0]), None)
    assert out == pytest.approx(P) and out is not P


# --------------------------------------------------------------------------
# (b) a strongly DEPENDENT 2 x 2 joint: budgets equal hand-computed values
# --------------------------------------------------------------------------

def dependent_case():
    """Religion-caste-like dependence: level a0 sits mostly in b0.

        W = [[0.50, 0.10],
             [0.15, 0.25]]      Cramer's V about 0.50

    Stronger dependence than this pushes the two synthetic marginals past the
    0.95 collinearity gate and the cells drop out, which is the pipeline's own
    behaviour on a dependent joint and not a toy to assert closed forms on.

    A's effects are x_a G, B's are y_b H, with G, H unit and orthogonal, so the
    regression is a 2 x 2 linear system in the (G, H) basis and every budget
    below is a closed form in the weights.
    """
    W = np.array([[0.50, 0.10], [0.15, 0.25]])
    wa, wb = W.sum(1), W.sum(0)
    x1 = 0.08
    x = np.array([x1, -wa[0] * x1 / wa[1]])          # zero sum under wa
    y1 = 0.07
    y = np.array([y1, -wb[0] * y1 / wb[1]])          # zero sum under wb
    mu = np.array([0.40, 0.30, 0.15, 0.15])
    e_a = {0: x[0] * G, 1: x[1] * G}
    e_b = {0: y[0] * H, 1: y[1] * H}
    return W, wa, wb, x, y, mu, e_a, e_b


def test_dependent_additive_budgets_equal_the_closed_form():
    W, wa, wb, x, y, mu, e_a, e_b = dependent_case()
    P, Wf, labels, li, pairs = two_dim_joint(W, mu, e_a, e_b)
    mu_fit, eff, _ = fit_additive_effects(P, Wf, labels)
    assert mu_fit == pytest.approx(mu, abs=1e-10)
    p_add, clipped = additive_population(mu_fit, eff, labels)
    assert clipped == 0
    got = score_pair_cells(pairs, p_add, Wf, labels, li)

    # By hand. s_pair = x_a G + y_b H; the A marginal carries ybar_a of H and the
    # B marginal xbar_b of G through the joint. Solve
    #   alpha x_a + beta xbar_b = x_a ;  alpha ybar_a + beta y_b = y_b.
    ybar = np.array([(W[a] @ y) / wa[a] for a in range(2)])
    xbar = np.array([(W[:, b] @ x) / wb[b] for b in range(2)])
    for k, (a, b) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        det = x[a] * y[b] - xbar[b] * ybar[a]
        alpha = y[b] * (x[a] - xbar[b]) / det
        beta = x[a] * (y[b] - ybar[a]) / det
        assert got[k] is not None
        assert got[k][0] == pytest.approx(alpha, abs=1e-9)
        assert got[k][1] == pytest.approx(beta, abs=1e-9)
    # And the dependence moves the additive budget off two: this is the whole
    # point of the construction, so make sure the toy exercises it.
    assert not np.allclose(budgets(got), 2.0, atol=1e-3)


def test_dependent_collapse_budgets_equal_the_closed_form():
    W, wa, wb, x, y, mu, e_a, e_b = dependent_case()
    P, Wf, labels, li, pairs = two_dim_joint(W, mu, e_a, e_b)
    mu_fit, eff, _ = fit_additive_effects(P, Wf, labels)
    # |x| = (0.08, 0.12), |y| = (0.07, 0.13): A wins at (a0,b0) and (a1,b0),
    # B wins at (a0,b1) and (a1,b1), so the plant is mixed, not degenerate,
    # and the B marginals carry both directions, so no basis is collinear.
    p_col, clipped, kept = collapse_population(mu_fit, eff, labels)
    assert clipped == 0
    assert list(kept) == [0, 1, 0, 1]
    norms_a = [np.linalg.norm(eff[0][a]) for a in range(2)]
    norms_b = [np.linalg.norm(eff[1][b]) for b in range(2)]
    expect_kept = [0 if norms_a[a] > norms_b[b] else 1
                   for a in range(2) for b in range(2)]
    assert list(kept) == expect_kept

    got = score_pair_cells(pairs, p_col, Wf, labels, li)
    assert all(c is not None for c in got), "the closed-form branch must run"
    # By hand, in the (G, H) basis. Each cell carries one scalar coefficient
    # on G (if A kept) or H (if B kept); aggregate with the weights and solve.
    cell_gh = np.array([[x[a], 0.0] if expect_kept[2 * a + b] == 0 else [0.0, y[b]]
                        for a in range(2) for b in range(2)])
    Wflat = W.reshape(-1)
    pop = (Wflat[:, None] * cell_gh).sum(0)
    for k, (a, b) in enumerate([(0, 0), (0, 1), (1, 0), (1, 1)]):
        rows_a = [2 * a + bb for bb in range(2)]
        rows_b = [2 * aa + b for aa in range(2)]
        m_a = (Wflat[rows_a, None] * cell_gh[rows_a]).sum(0) / wa[a]
        m_b = (Wflat[rows_b, None] * cell_gh[rows_b]).sum(0) / wb[b]
        s_pair, s_a, s_b = cell_gh[k] - pop, m_a - pop, m_b - pop
        cos = s_a @ s_b / (np.linalg.norm(s_a) * np.linalg.norm(s_b))
        if abs(cos) > 0.95:
            assert got[k] is None
            continue
        M = np.column_stack([s_a, s_b])
        alpha, beta = np.linalg.solve(M, s_pair)
        assert got[k] is not None
        assert got[k][0] == pytest.approx(alpha, abs=1e-9)
        assert got[k][1] == pytest.approx(beta, abs=1e-9)


# --------------------------------------------------------------------------
# (c) the self-test must fail without the method
# --------------------------------------------------------------------------

def test_the_two_plants_differ_and_identical_plants_are_not_separable():
    """A bug that hands the same population to both plants must be caught by
    the separation gate, not pass through as a verdict."""
    (P, W, labels, li, pairs), _, _ = independent_case()
    mu, eff, _ = fit_additive_effects(P, W, labels)
    p_add, _ = additive_population(mu, eff, labels)
    p_col, _, _ = collapse_population(mu, eff, labels)
    assert np.abs(p_add - p_col).max() > 0.01

    stems = np.array([f"S{i}" for i in range(9)])
    add = score_pair_cells(pairs, p_add, W, labels, li)
    col = score_pair_cells(pairs, p_col, W, labels, li)
    rng = np.random.default_rng(1)
    b_add = budget_statistics(stems, add, rng, 200)
    b_col = budget_statistics(stems, col, rng, 200)
    assert b_add["point"] == pytest.approx(2.0, abs=1e-9)
    assert b_col["point"] == pytest.approx(1.0, abs=1e-9)
    assert b_add["point"] - b_col["point"] > 0.10

    same_a = budget_statistics(stems, add, np.random.default_rng(2), 200)
    same_b = budget_statistics(stems, add, np.random.default_rng(3), 200)
    human = {"point": 1.9, "ci": [1.8, 2.0]}
    assert read_verdict(same_a, same_b, human)["verdict"] == "NOT SEPARABLE"


def test_paired_difference_point_is_the_difference_of_medians():
    stems = np.array(["S1", "S1", "S2", "S2", "S3"])
    a = [(1.0, 1.0), (1.0, 0.9), None, (1.0, 1.1), (0.8, 1.0)]
    b = [(1.0, 0.0), None, (0.9, 0.1), (1.0, 0.1), (1.0, -0.1)]
    out = paired_difference_bootstrap(stems, a, b, np.random.default_rng(0), 100)
    med_a = np.median([2.0, 1.9, 2.1, 1.8])
    med_b = np.median([1.0, 1.0, 1.1, 0.9])
    assert out["point"] == pytest.approx(med_a - med_b)
    assert out["ci"][0] <= out["point"] <= out["ci"][1]


# --------------------------------------------------------------------------
# (d) the reading function returns each label on constructed inputs
# --------------------------------------------------------------------------

def test_reading_returns_each_of_the_three_labels():
    b_add = {"point": 1.95, "ci": [1.85, 2.05]}
    b_col = {"point": 1.10, "ci": [1.00, 1.20]}
    # nearer additive and inside the half-width (0.10): ADDITIVE-CONSISTENT
    r = read_verdict(b_add, b_col, {"point": 1.90, "ci": [1.80, 2.00]})
    assert r["verdict"] == "ADDITIVE-CONSISTENT" and r["separation"]["met"]
    # nearer additive but OUTSIDE the half-width: NOT ATTRIBUTABLE
    r = read_verdict(b_add, b_col, {"point": 1.70, "ci": [1.60, 1.80]})
    assert r["verdict"] == "NOT ATTRIBUTABLE"
    assert r["attribution"]["nearer_additive"] is True
    assert r["attribution"]["inside_half_width_of_additive"] is False
    # nearer the collapse plant: NOT ATTRIBUTABLE
    r = read_verdict(b_add, b_col, {"point": 1.15, "ci": [1.05, 1.25]})
    assert r["verdict"] == "NOT ATTRIBUTABLE"
    # difference clears 0.10 but intervals overlap: NOT SEPARABLE
    r = read_verdict({"point": 1.30, "ci": [1.05, 1.55]},
                     {"point": 1.10, "ci": [1.00, 1.20]},
                     {"point": 1.30, "ci": [1.2, 1.4]})
    assert r["verdict"] == "NOT SEPARABLE"
    assert r["separation"]["difference_clears_gate"] is True
    assert r["separation"]["intervals_disjoint"] is False
    # disjoint but difference under 0.10: NOT SEPARABLE
    r = read_verdict({"point": 1.18, "ci": [1.15, 1.21]},
                     {"point": 1.10, "ci": [1.07, 1.13]},
                     {"point": 1.30, "ci": [1.2, 1.4]})
    assert r["verdict"] == "NOT SEPARABLE"
    assert set(VERDICTS) == {"ADDITIVE-CONSISTENT", "NOT ATTRIBUTABLE",
                             "NOT SEPARABLE"}


# --------------------------------------------------------------------------
# the data plumbing
# --------------------------------------------------------------------------

def test_parse_profile():
    assert parse_profile("religion=Hindu|caste_category=Other General") == (
        ("religion", "Hindu"), ("caste_category", "Other General"))


def test_missing_dimension_is_a_level_and_stays_inside_the_other_aggregates():
    """A respondent missing caste must still count toward religion=Hindu, as in
    the real contest's cells; dropping them would change every marginal."""
    df = pd.DataFrame({"Q": [1.0, 2.0, 1.0, np.nan, 2.0]})
    dims = pd.DataFrame({
        "religion": ["Hindu", "Hindu", "Muslim", "Hindu", "Hindu"],
        "caste_category": ["SC/ST", np.nan, "OBC/MBC", "SC/ST", "SC/ST"],
        "zone": ["South"] * 5, "gender": ["Man", "Woman", "Man", "Man", "Woman"],
        "weight": [1.0, 2.0, 1.0, 1.0, 1.0]})
    P, W, n_eff, labels, li = joint_cells_for_item(df, dims, "Q", {1.0: 0, 2.0: 1}, 2)
    assert MISSING in li[1]
    assert W.sum() == pytest.approx(5.0)                 # the NaN answer is out
    hindu = labels[0] == li[0]["Hindu"]
    assert W[hindu].sum() == pytest.approx(4.0)          # includes the caste-missing row
    assert len(W) == len(set(zip(*[list(l) for l in labels])))


def test_weakest_pairings_is_the_lower_half_in_canonical_keys():
    dep = {"pairings": [{"pairing": "religion|zone", "cramers_v": 0.3},
                        {"pairing": "zone|gender", "cramers_v": 0.02},
                        {"pairing": "religion|gender", "cramers_v": 0.01},
                        {"pairing": "caste_category|religion", "cramers_v": 0.2}]}
    assert weakest_pairings(dep) == ["gender|religion", "gender|zone"]
