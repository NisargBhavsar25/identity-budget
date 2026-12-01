"""The loader's refusal to hand a mixture downstream.

WHY THIS FILE EXISTS

`docs/PILOT.md` carried this as an open item from 2026-10-14: the Phase D
paraphrase tranche duplicates `(depth, profile, item, run)` keys with the main
tranche, `build` and `means_and_vars` resolve a duplicate last-writer-wins, and
the whole thing is invisible only because `run_endpoints.load` filters on the
canonical paraphrase by default. A guard refusing such a load was named and not
written. The round-2 reviewer's answer on D1 said to write it and record the
hazard as a ledger row rather than leaving it recorded and unfixed.

The subtlety that kept it hidden, and the reason the first version of the guard
was wrong: the colliding records do NOT collide on `record_id`, which carries
the paraphrase as a fifth field. The ids look unique while the cells they land
in are not, so a guard keyed on the id passes on the very data the hazard is in.
"""

from __future__ import annotations

import json
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import run_endpoints as ep  # noqa: E402


def rec(profile="p1", item="Q1", run=0, depth=1, paraphrase="canonical",
        feature_order="canonical"):
    return {"record_id": f"slug:{profile}:{item}:{run}:{paraphrase}",
            "profile_key": profile, "item": item, "run": run, "depth": depth,
            "paraphrase": paraphrase, "feature_order": feature_order}


def arm(tmp_path, records, slug="arm") -> pathlib.Path:
    d = tmp_path / slug / "depth1"
    d.mkdir(parents=True)
    (d / "run0.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records))
    return tmp_path


# ------------------------------------------------------- the pure key function


def test_distinct_cells_are_not_duplicates():
    assert ep.duplicate_cell_keys([rec(item="Q1"), rec(item="Q2"),
                                   rec(run=1)]) == {}


def test_the_key_ignores_the_paraphrase_and_the_record_id():
    """The hazard in one assertion: different ids, one cell."""
    pair = [rec(paraphrase="canonical"), rec(paraphrase="v0")]
    assert len({r["record_id"] for r in pair}) == 2
    assert ep.duplicate_cell_keys(pair) == {(1, "p1", "Q1", 0): 2}


def test_depth_is_part_of_the_key():
    assert ep.duplicate_cell_keys([rec(depth=1), rec(depth=2)]) == {}


# --------------------------------------------------------------- the refusal


def test_a_filter_admitting_two_paraphrases_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(ep, "GEN", arm(tmp_path, [rec(paraphrase="canonical"),
                                                  rec(paraphrase="v0")]))
    with pytest.raises(SystemExit) as caught:
        ep.load("arm", paraphrase=None)
    assert "last-writer-wins" in str(caught.value)
    assert "(depth, profile, item, run)" in str(caught.value)


def test_the_default_filter_loads_the_same_records_as_before(tmp_path, monkeypatch):
    """The guard must not change what a current caller gets."""
    monkeypatch.setattr(ep, "GEN", arm(tmp_path, [rec(paraphrase="canonical"),
                                                  rec(paraphrase="v0")]))
    got = ep.load("arm")
    assert [r["paraphrase"] for r in got] == ["canonical"]


def test_the_opt_in_returns_the_mixture(tmp_path, monkeypatch):
    monkeypatch.setattr(ep, "GEN", arm(tmp_path, [rec(paraphrase="canonical"),
                                                  rec(paraphrase="v0")]))
    got = ep.load("arm", paraphrase=None, allow_duplicate_ids=True)
    assert len(got) == 2
    assert ep.duplicate_cell_keys(got)


def test_records_predating_the_fields_are_canonical(tmp_path, monkeypatch):
    bare = {"record_id": "slug:p1:Q1:0", "profile_key": "p1", "item": "Q1",
            "run": 0, "depth": 1}
    monkeypatch.setattr(ep, "GEN", arm(tmp_path, [bare]))
    assert len(ep.load("arm")) == 1


# ------------------------------------------------- against the committed data


def test_the_real_tranche_collides_and_the_committed_filter_does_not():
    """The hazard measured on disk, so the fixture above cannot drift from it.

    The primary arm holds the Phase D variants. Loaded as every analysis loads
    it, the keys are unique; loaded across paraphrases, thousands collide.
    """
    clean = ep.load("google_gemma-2-9b-it")
    assert ep.duplicate_cell_keys(clean) == {}
    mixed = ep.load("google_gemma-2-9b-it", paraphrase=None,
                    allow_duplicate_ids=True)
    collisions = ep.duplicate_cell_keys(mixed)
    assert len(collisions) > 1000
    assert len({r["record_id"] for r in mixed}) == len(mixed)
