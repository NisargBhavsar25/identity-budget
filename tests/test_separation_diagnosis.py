"""The separation diagnosis must reproduce what it claims to explain.

Three reproductions carry the whole argument, and each is a place the
decomposition could be wrong without looking wrong:

  - the shrink formula here must equal run_snr_corrected.py's, or the "stale
    shrink" leg is measuring a difference in formulas rather than in run counts;
  - step A must give the separation published before the population purchase;
  - step V must give the separation published after it.

Without the first, the defect is not established. Without the other two, the
decomposition is an unanchored set of five numbers.
"""

from __future__ import annotations

import json
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
DIAG = ROOT / "results/pilot/separation_diagnosis.json"
COMMITTED = ROOT / "results/pilot/snr_corrected.json"
# What each arm published before and after the purchase, as the gate was read.
PUBLISHED = {
    "gemma_c": ("results/pilot/depth2_snr_leave3.json",
                "results/pilot/depth2_snr_pop24.json"),
    "gemma_b": ("results/pilot/depth2_snr_gemma_b.json",
                "results/pilot/depth2_snr_gemma_b_pop24.json"),
}
STEP_A = "A old kept, R0=4, committed shrink"
STEP_V = "V new kept, R0=24, committed shrink -- reproduces published"


@pytest.fixture(scope="module")
def diag():
    if not DIAG.exists():
        pytest.skip("diagnosis has not been run in this checkout")
    return json.loads(DIAG.read_text())["arms"]


@pytest.mark.parametrize("arm", sorted(PUBLISHED))
def test_the_shrink_formula_reproduces_the_committed_file(diag, arm):
    """R1=4, R0=4 must give the committed factors to the last digit.

    This is what makes "the committed factors are stale" a measurement rather
    than an assertion: they are exactly what the current formula returns when
    both run counts are held at four, which is what was on disk on 2026-09-17.
    """
    sf = diag[arm]["shrink_factors"]
    got = sf["recomputed at R1=4, R0=4 -- should match the committed file"]
    want = sf["committed (snr_corrected.json, written 2026-09-17)"]
    assert set(got) == set(want) and want
    for k in want:
        assert got[k] == pytest.approx(want[k], abs=1e-12), f"K={k}"


@pytest.mark.parametrize("arm", sorted(PUBLISHED))
def test_the_committed_factors_are_the_ones_the_gate_was_read_with(diag, arm):
    """Guard against the diagnosis quietly reading a refreshed file instead."""
    want = diag[arm]["shrink_factors"][
        "committed (snr_corrected.json, written 2026-09-17)"]
    live = json.loads(COMMITTED.read_text())["results"]
    slug = diag[arm]["_arm"]
    for k, v in live[slug]["by_k"].items():
        o, u = v["observed_signal_l2"], v["unbiased_signal_l2"]
        if k in want:
            assert want[k] == pytest.approx((u / o) if o > 0 else 0.0, abs=1e-12)


@pytest.mark.parametrize("arm,step,which", [
    (a, s, w) for a in sorted(PUBLISHED)
    for s, w in ((STEP_A, 0), (STEP_V, 1))
])
def test_the_anchor_steps_reproduce_the_published_separation(diag, arm, step,
                                                            which):
    published = json.loads((ROOT / PUBLISHED[arm][which]).read_text())
    got = diag[arm]["steps"][step]
    assert got["separation"] == pytest.approx(published["separation"], abs=5e-4)
    assert got["n_cells"] == published["n_cells_with_signal"]


@pytest.mark.parametrize("arm", sorted(PUBLISHED))
def test_the_refreshed_figure_is_the_one_the_verdict_is_read_on(diag, arm):
    """The pre-registration binds the verdict to the refreshed figure."""
    r = diag[arm]
    assert r["refreshed_separation"] == pytest.approx(
        r["steps"]["E new kept, R0=24, refreshed shrink"]["separation"])
    assert r["refreshed_clears_gate"] == (
        r["refreshed_separation"] >= json.loads(DIAG.read_text())["separation_gate"])
