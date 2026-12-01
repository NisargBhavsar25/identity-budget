"""run_us_planting's statistics, on input whose answer is known by construction."""
from __future__ import annotations

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import run_us_planting as up
from run_density_calibration import planted_at

POP = np.array([0.25, 0.25, 0.25, 0.25])
A = np.array([0.40, 0.20, 0.20, 0.20])
B = np.array([0.20, 0.40, 0.20, 0.20])


def _row(profile, p_pair, p_b=B, n_raw=150):
    return {"profile": profile, "item": "Q1", "n_raw": n_raw, "n_eff": 90.0,
            "p_pop": POP, "p_a": A, "p_b": p_b, "p_pair": p_pair}


def test_survey_budget_known_and_key_sorted():
    additive = POP + (A - POP) + (B - POP)
    rows = [_row("Race=White|Age=18-29", additive),
            _row("Race=Black|Age=18-29", A),                     # collapse
            _row("Race=Asian|Age=18-29", A, p_b=POP + 2 * (A - POP)),  # collinear
            _row("Race=Other|Age=18-29", additive, n_raw=99)]    # below his gate
    got = up.survey_cells(rows, 0.95)
    assert set(got) == {("Age=18-29|Race=White", "Q1"),
                        ("Age=18-29|Race=Black", "Q1"),
                        ("Age=18-29|Race=Asian", "Q1")}
    assert abs(got[("Age=18-29|Race=White", "Q1")]["budget"] - 2.0) < 1e-12
    assert abs(got[("Age=18-29|Race=Black", "Q1")]["budget"] - 1.0) < 1e-12
    assert got[("Age=18-29|Race=Asian", "Q1")]["budget"] is None
    assert got[("Age=18-29|Race=White", "Q1")]["k"] == 4


def test_copy_forces_budget_one_and_survives_mean_rounding():
    # The pair's 4-run mean equals single A's 24-run mean; float rounding of
    # the 24-run mean must not hide the copy.
    x = np.array([0.1, 0.3, 0.3, 0.3])
    a24 = np.array([x] * 24).mean(axis=0)
    means = {(0, "_pop", "Q1"): POP, (0, "_pop", "Q2"): POP,
             (1, "Race=White", "Q1"): a24, (1, "Age=18-29", "Q1"): B,
             (2, "Race=White|Age=18-29", "Q1"): np.array([x] * 4).mean(axis=0),
             (1, "Race=White", "Q2"): A, (1, "Age=18-29", "Q2"): B,
             (2, "Race=White|Age=18-29", "Q2"): POP + (A - POP) + (B - POP)}
    cells = [("Race=White|Age=18-29", q, q, 4, np.nan, np.nan)
             for q in ("Q1", "Q2")]
    human = {("Age=18-29|Race=White", "Q1"): 1.8,
             ("Age=18-29|Race=White", "Q2"): 1.6}
    stems, bud, hum, cop, _keys, att = up.measure(cells, means, human, 0.95)
    assert att["identified"] == 2 and list(stems) == ["Q1", "Q2"]
    assert list(cop) == [True, False]
    assert abs(bud[0] - 1.0) < 1e-9 and abs(bud[1] - 2.0) < 1e-9
    assert np.allclose(hum, [1.8, 1.6])
    out = up.summarise(stems, bud, hum, cop,
                       lambda q: np.random.default_rng(0), 200)
    assert out["copy_share"] == 0.5 and out["n_copies"] == 1
    assert abs(out["model_budget_without_copies"]["point"] - 2.0) < 1e-9


def test_replay_without_noise_returns_the_planted_truths():
    # Zero measured deltas: the shared-baseline replay must return exactly
    # alpha + beta = 1 (one feature) and 2 (two features) at any run count.
    mv = {0: {}, 1: {}, 2: {}}
    cells = []
    for q in ("Q1", "Q2", "Q3"):
        mv[0][("_pop", q)] = (POP, np.zeros(4), 24)
        mv[1][("Race=White", q)] = (A, np.zeros(4), 24)
        mv[1][("Age=18-29", q)] = (B, np.zeros(4), 24)
        mv[2][("Race=White|Age=18-29", q)] = (POP, np.zeros(4), 4)
        cells.append(("Race=White|Age=18-29", q, q, 4, np.nan, np.nan))
    zero = {4: np.zeros((3, 4))}
    replay = up.SlugReplay(cells, 0.95, mv, (zero, zero, zero))
    full = (dict(replay.pop0), dict(replay.d1), dict(replay.d2))
    for r, rp in ((None, None), (1, 1)):
        got = planted_at(replay, full, None, r, rp, 7,
                         lambda q: np.random.default_rng(1), 100)
        assert got["n_cells_replayed"] == 3
        assert abs(got["one_feature"]["point"] - 1.0) < 1e-9
        assert abs(got["two_feature"]["point"] - 2.0) < 1e-9
        assert got["one_feature"]["n"] == 3 * up.REPS


def test_failure_tally_counts_each_parser_by_level():
    def rec(depth, dims, ours_ok, his_ok, reason=None):
        return {"depth": depth, "dimensions": dims, "parse_ok": ours_ok,
                "authors_counts": [1, 2, 3] if his_ok else None,
                "failure_reason": reason}
    records = [rec(0, {}, False, False, "empty"),
               rec(1, {"Race": "White"}, True, True),
               rec(1, {"Race": "Black"}, False, True, "no_json"),
               rec(2, {"Race": "White", "Age": "65+"}, False, False, "refusal"),
               rec(2, {"Race": "Black", "Age": "65+"}, True, True)]
    got = up.failure_tally(records)
    ours, his = got["ours"], got["his"]
    assert ours["overall_by_depth"]["depth0"] == {"rate": 1.0, "n": 1}
    assert ours["depth1"]["Race"]["levels"]["Black"]["rate"] == 1.0
    assert ours["depth1"]["Race"]["spread"] == 1.0
    assert ours["depth1_2"]["Race"]["levels"]["White"] == {"rate": 0.5, "n": 2}
    assert ours["depth2"]["Age"]["levels"]["65+"] == {"rate": 0.5, "n": 2}
    assert his["depth1_2"]["Race"]["levels"]["Black"]["rate"] == 0.0
    assert his["depth2"]["Race"]["spread"] == 1.0
    assert ours["by_reason"] == {"empty": 1, "no_json": 1, "refusal": 1}
    assert "by_reason" not in his
