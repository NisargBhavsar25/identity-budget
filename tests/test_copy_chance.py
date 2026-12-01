"""run_copy_chance's classifier and chance draw, on records whose answer is known."""
from __future__ import annotations

import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))

import run_copy_chance as cc

A_VEC = [700, 100, 100, 100]
B_VEC = [100, 700, 100, 100]
BASE = [250, 250, 250, 250]
# Distinct from A_VEC, B_VEC and BASE, and from each other.
REPERTOIRE = [[400, 300, 200, 100], [500, 300, 100, 100], [300, 300, 300, 100],
              [600, 200, 100, 100], [200, 200, 300, 300], [450, 450, 50, 50],
              [100, 100, 400, 400], [350, 350, 150, 150]]


def _rec(depth, key, item, run, counts, ok=True):
    dims = dict(p.split("=") for p in key.split("|")) if depth else {}
    return {"depth": depth, "profile_key": key, "dimensions": dims,
            "item": item, "run": run, "counts": counts, "parse_ok": ok}


def _arm(n_items, unrelated_runs, n_pair=10, n_copy=3, rng=None, dims3=("z",)):
    """Pairs of d1 x d2 copy A in their first n_copy runs, the rest come from
    the repertoire; unrelated singles' generations are `unrelated_runs(rng)`."""
    recs, headline = [], []
    for q in range(n_items):
        item = f"Q{q}"
        recs += [_rec(0, "_population", item, r, BASE) for r in range(6)]
        for x in ("x1", "x2"):
            # half of A's runs rescaled: same allocation, other sum
            recs += [_rec(1, f"d1={x}", item, r,
                          A_VEC if r % 2 else [v // 2 for v in A_VEC])
                     for r in range(6)]
        for y in ("y1", "y2"):
            recs += [_rec(1, f"d2={y}", item, r, B_VEC) for r in range(6)]
        for d in dims3:
            for z in ("1", "2", "3"):
                recs += [_rec(1, f"{d}={d}{z}", item, r, v)
                         for r, v in enumerate(unrelated_runs(rng))]
        for x in ("x1", "x2"):
            for y in ("y1", "y2"):
                key = f"d1={x}|d2={y}"
                headline.append((key, item, f"S{q // 2}", 4, 0.0, 0.0))
                for r in range(n_pair):
                    v = (A_VEC if r < n_copy else
                         REPERTOIRE[rng.integers(len(REPERTOIRE))] if rng
                         else REPERTOIRE[r % 6])
                    recs.append(_rec(2, key, item, r, v))
    return recs, headline


def _classify(recs, headline, seed=0):
    gens, dim_of = cc.generations(recs, headline)
    unrel = cc.draw_unrelated(headline, gens, dim_of, np.random.default_rng(seed))
    return gens, dim_of, unrel, cc.classify(headline, gens, unrel)


def test_known_copy_rate_and_full_repertoire_chance():
    # The unrelated single holds the six repertoire vectors the non-copies use,
    # so every non-copy is a chance match: chance = 1 - copy rate exactly.
    recs, headline = _arm(20, lambda _r: REPERTOIRE[:6])
    _g, _d, unrel, cls = _classify(recs, headline)
    assert all(u.startswith("z=") for u, _k in unrel.values())
    counts = cc.class_counts(cls)
    assert counts["n_pair_generations"] == 20 * 4 * 10
    assert counts["exclusive_combinations"] == {"A": 240, "none": 560}
    assert counts["marginal"] == {"A": 240, "B": 0, "baseline": 0, "chance": 560}
    got = cc.rates(cls, np.random.default_rng(1), 200)
    assert abs(got["a_or_b"]["point"] - 0.3) < 1e-12
    assert abs(got["chance"]["point"] - 0.7) < 1e-12
    assert abs(got["difference"]["point"] + 0.4) < 1e-12
    assert abs(got["ratio"]["point"] - 3 / 7) < 1e-12
    assert abs(got["per_single"]["point"] - 0.15) < 1e-12
    # every cell is identical, so the stem bootstrap cannot move the rates
    assert got["difference"]["ci"] == [got["difference"]["point"]] * 2
    assert got["ratio"]["excludes_one"]


def test_chance_from_a_repertoire_draw():
    # Unrelated singles: six generations drawn with replacement from eight
    # vectors; a non-copy pair generation (uniform on the eight) is matched with
    # probability 1 - (7/8)^6.
    rng = np.random.default_rng(7)
    recs, headline = _arm(
        200, lambda r: [REPERTOIRE[i] for i in r.integers(8, size=6)], rng=rng)
    _g, _d, _u, cls = _classify(recs, headline)
    got = cc.rates(cls, np.random.default_rng(1), 200)
    assert abs(got["a_or_b"]["point"] - 0.3) < 1e-12
    expect = 0.7 * (1 - (7 / 8) ** 6)
    assert abs(got["chance"]["point"] - expect) < 0.02
    lo, hi = got["chance"]["ci"]
    assert lo < expect < hi


def test_a_and_b_overlap_is_multi_label_and_counted_once():
    recs, headline = _arm(2, lambda _r: REPERTOIRE[:6])
    # single B of Q0 now also produces A's allocation
    recs = [dict(r, counts=A_VEC) if r["depth"] == 1 and r["item"] == "Q0"
            and r["profile_key"].startswith("d2=") else r for r in recs]
    _g, _d, _u, cls = _classify(recs, headline)
    counts = cc.class_counts(cls)
    assert counts["exclusive_combinations"] == {"A": 12, "A+B": 12, "none": 56}
    assert counts["a_or_b"] == 24


def test_unrelated_is_matched_to_a_count_and_outside_the_pair():
    # 12 unrelated generations against A's 6: six kept, distinct, its own runs.
    recs, headline = _arm(30, lambda _r: REPERTOIRE + REPERTOIRE[:4],
                          dims3=("z", "w"))
    gens, dim_of, unrel, _c = _classify(recs, headline, seed=3)
    seen = set()
    for (pkey, item), (u, kept) in unrel.items():
        assert dim_of[u] in {"z", "w"}
        assert len(kept) == 6 and len(set(kept)) == 6
        assert set(kept) <= set(gens[(1, u, item)])
        seen.add(dim_of[u])
    assert seen == {"z", "w"}
    # fewer than A: all kept
    recs, headline = _arm(2, lambda _r: REPERTOIRE[:4])
    _g, _d, unrel, _c = _classify(recs, headline)
    assert all(kept == [0, 1, 2, 3] for _u, kept in unrel.values())


def test_draw_is_reproducible_on_its_stream():
    recs, headline = _arm(10, lambda _r: REPERTOIRE + REPERTOIRE[:4],
                          dims3=("z", "w"))
    assert _classify(recs, headline, 5)[2] == _classify(recs, headline, 5)[2]
    assert _classify(recs, headline, 5)[2] != _classify(recs, headline, 6)[2]


def test_failed_generations_are_not_classed():
    recs, headline = _arm(1, lambda _r: REPERTOIRE[:6])
    recs = [dict(r, parse_ok=False) if r["depth"] == 2 and r["run"] == 0 else r
            for r in recs]
    _g, _d, _u, cls = _classify(recs, headline)
    assert cls["A"].size == 4 * 9 and cls["A"].sum() == 4 * 2


def test_chance_share_skips_cells_without_a_run():
    vec = {"k1": (0.5, 0.5), "k2": (0.2, 0.8), "k3": (0.5, 0.5)}
    unrel = {"k1": (0.5, 0.5), "k2": (0.5, 0.5), "k3": None}
    share, n, missing = cc.chance_share(["k1", "k2", "k3"], vec.get, unrel.get)
    assert (share, n, missing) == (0.5, 2, 1)
