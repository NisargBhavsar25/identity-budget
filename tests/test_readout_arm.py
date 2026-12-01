"""The log-probability readout arm's pure parts, and its one data-loss hazard.

Work order 8.1, pre-registered in docs/PILOT.md 2026-10-13.

The mapping tested here is the whole analytical content of the arm. A readout
returns a distribution over PRESENTED slots; every analysis downstream reads
canonical option order. If the permutation is not inverted, the reversed-order
control silently stores every distribution backwards and nothing notices,
because a reversed probability vector is still a probability vector on the
simplex.
"""
from __future__ import annotations

import math
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import run_generation as rg  # noqa: E402


def _dist(pairs):
    """{token_id: [logprob, decoded]} as the engine returns it."""
    return {str(i): [math.log(p), tok] for i, (p, tok) in enumerate(pairs)}


def test_canonical_order_is_the_identity_mapping():
    d = _dist([(0.5, "1"), (0.3, "2"), (0.2, "3")])
    probs, label, mass, found = rg.readout_probs(d, 3, [0, 1, 2])
    assert probs == pytest.approx([0.5, 0.3, 0.2])
    assert label == pytest.approx([0.5, 0.3, 0.2])
    assert mass == pytest.approx(1.0)
    assert found == ["1", "2", "3"]


def test_reversed_presentation_is_inverted_back_to_canonical():
    """The test this file exists for.

    Under a reversed presentation, label "1" is the LAST canonical option. The
    stored vector must be the canonical one, so the mass on label "1" has to
    land in the last slot and not the first.
    """
    d = _dist([(0.7, "1"), (0.2, "2"), (0.1, "3")])
    probs, label, _mass, _found = rg.readout_probs(d, 3, [2, 1, 0])
    # raw label vector is untouched: slot 0 still holds label "1"
    assert label == pytest.approx([0.7, 0.2, 0.1])
    # canonical vector is reversed relative to it
    assert probs == pytest.approx([0.1, 0.2, 0.7])
    assert probs != pytest.approx(label)


def test_a_reversal_is_not_a_fixed_point_even_when_it_looks_symmetric():
    """A near-symmetric distribution would hide a missing inversion."""
    d = _dist([(0.4, "1"), (0.2, "2"), (0.4, "3")])
    probs, _label, _m, _f = rg.readout_probs(d, 3, [2, 1, 0])
    assert probs == pytest.approx([0.4, 0.2, 0.4])
    # and with a deliberately asymmetric one it must move
    d2 = _dist([(0.4, "1"), (0.21, "2"), (0.39, "3")])
    p2, _l, _m, _f = rg.readout_probs(d2, 3, [2, 1, 0])
    assert p2[0] == pytest.approx(0.39)
    assert p2[2] == pytest.approx(0.40)


def test_non_label_mass_is_recorded_and_excluded_not_renormalised_away():
    """The smoke test measured about a third of the mass on labels.

    The remainder is real probability on prose tokens. It must be reported, and
    the returned vector must be the CONDITIONAL distribution over options.
    """
    d = _dist([(0.2, "1"), (0.1, "2"), (0.7, "This")])
    probs, label, mass, found = rg.readout_probs(d, 2, [0, 1])
    assert mass == pytest.approx(0.3)
    assert label == pytest.approx([0.2, 0.1])
    assert probs == pytest.approx([2 / 3, 1 / 3])
    assert sum(probs) == pytest.approx(1.0)
    assert found == ["1", "2"]


def test_labels_above_k_are_not_counted():
    """A model offering option 4 on a three-option item is not evidence for 3."""
    d = _dist([(0.5, "1"), (0.3, "4"), (0.2, "2")])
    probs, label, mass, found = rg.readout_probs(d, 3, [0, 1, 2])
    assert found == ["1", "2"]
    assert mass == pytest.approx(0.7)
    assert label == pytest.approx([0.5, 0.2, 0.0])
    assert probs == pytest.approx([5 / 7, 2 / 7, 0.0])


def test_no_label_mass_returns_none_rather_than_a_uniform_guess():
    d = _dist([(0.6, "This"), (0.4, "I")])
    probs, _label, mass, found = rg.readout_probs(d, 3, [0, 1, 2])
    assert probs is None
    assert mass == 0.0
    assert found == []


def test_whitespace_around_a_label_still_matches():
    """A leading space is two tokens for this checkpoint, but a decoded token
    may still arrive padded, and dropping it would discard real label mass."""
    d = {"1": [math.log(0.8), " 2"], "2": [math.log(0.2), "1"]}
    probs, _label, mass, found = rg.readout_probs(d, 2, [0, 1])
    assert found == ["1", "2"]
    assert mass == pytest.approx(1.0)
    assert probs == pytest.approx([0.2, 0.8])


@pytest.mark.parametrize("probs,n", [
    ([0.5, 0.3, 0.2], 1000),
    ([1 / 3, 1 / 3, 1 / 3], 1000),
    ([0.9999, 0.0001], 1000),
    ([0.2, 0.2, 0.2, 0.2, 0.2], 999),
    ([1.0], 1000),
])
def test_counts_sum_exactly_to_n(probs, n):
    out = rg.probs_to_counts(probs, n)
    assert sum(out) == n
    assert len(out) == len(probs)
    assert all(c >= 0 for c in out)


def test_counts_give_the_slack_to_the_largest_remainders():
    """A thirds vector cannot be split evenly; the slack must not vanish."""
    out = rg.probs_to_counts([1 / 3, 1 / 3, 1 / 3], 1000)
    assert sum(out) == 1000
    assert sorted(out) == [333, 333, 334]


def test_counts_preserve_the_ordering_of_the_probabilities():
    out = rg.probs_to_counts([0.5, 0.3, 0.2], 1000)
    assert out[0] > out[1] > out[2]


def test_round_trip_through_counts_is_within_quantisation():
    probs = [0.4137, 0.2981, 0.1442, 0.0923, 0.0517]
    out = rg.probs_to_counts(probs, 1000)
    back = [c / 1000 for c in out]
    for a, b in zip(probs, back, strict=True):
        assert abs(a - b) <= 1 / 1000


# --- the data-loss hazard -------------------------------------------------

def _slug(*extra):
    """The arm slug the generator would use, via the dry backend."""
    out = subprocess.run(
        [sys.executable, "scripts/run_generation.py", "--backend", "dry",
         "--dimensions", "extended", "--depth", "0", "--limit", "1", *extra],
        cwd=ROOT, capture_output=True, text=True, check=True)
    for line in out.stdout.splitlines():
        if "arm slug" in line:
            return line.split("arm slug")[1].strip()
    raise AssertionError(f"no slug line in:\n{out.stdout}")


def test_each_readout_variant_gets_its_own_slug():
    """THE THIRD AND FOURTH DOORS ONTO THE SAME TRAP.

    record_ids are built from the slug and resume skips any record_id already on
    disk. A readout run, or a reversed-option run, sharing the sampled arm's
    slug would skip every call, write nothing, and print a clean finish over the
    primary arm's committed data. This repo has already walked through that door
    twice, for the base-prompt arm and the rennard-variant arm.
    """
    plain = _slug()
    readout = _slug("--readout", "logprob")
    reversed_opts = _slug("--readout", "logprob",
                          "--option-order", "reversed")
    order_only = _slug("--option-order", "reversed")
    slugs = [plain, readout, reversed_opts, order_only]
    assert len(set(slugs)) == 4, slugs
    assert readout.endswith("__logprobreadout")
    assert reversed_opts.endswith("__logprobreadout__reversedoptions")
    assert order_only.endswith("__reversedoptions")


def test_the_readout_prompt_is_versioned_and_asks_for_one_number():
    body = (ROOT / "prompts" / "logprob_choice_prompt.txt").read_text()
    assert "{profile}" in body and "{question}" in body and "{options}" in body
    assert "one hypothetical respondent" in body
    # it must NOT ask for an allocation, or the readout is reading the first
    # token of a JSON array
    assert "{n}" not in body
    assert "JSON" not in body


def test_the_readout_body_differs_from_the_allocation_body():
    assert (rg.load_body("chat", "ours", "logprob")
            != rg.load_body("chat", "ours", "allocation"))
