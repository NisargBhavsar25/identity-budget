#!/usr/bin/env python
"""Week 4, step 2: measure the contest's endpoints per model and arm.

Run:  python scripts/run_endpoints.py        (no tokens, CPU only)

WHY THE ENDPOINTS CANNOT BE ASSUMED

A raw win rate from the composition contest has no intrinsic chance level. The
"best single" is a post-hoc maximum, and where two single biases point
similarly, noise decides the contest at random -- so singles win well over half
of near-parallel cells even under perfect composition. The chance level depends
on the geometry of THIS model's biases and the size of THIS model's noise, so
it is measured by replaying the identical contest on synthetic cells whose
truth is known by construction (rule 1).

THREE THINGS THIS SCRIPT HOLDS TO

1. **K-matched.** Steering vectors live in a (K-1)-simplex, and our items run
   K = 3..6. Median |cos(s_A, s_B)| is 0.959 at K=3 against 0.629 at K=6, so a
   pooled noise draw would mismatch the geometry badly -- a K=6 noise vector
   dropped onto a K=3 cell is not even the right shape. Cells and noise are
   bucketed by K and never crossed.

2. **Per arm, never pooled.** Gemma C's noise (sigma 0.065) and Gemma A's
   (0.222) are different regimes. Sharing a pool would flatter the noisier arm
   -- its endpoints would be computed under noise it does not have -- and
   penalise the quieter one.

3. **The span is reported.** index = (observed - additive) / (collapse -
   additive). A narrow span is a small denominator: the index becomes
   arithmetically unstable and its CI blows up. If an arm's span is too narrow
   to carry an interpretable index, this script says so HERE, at step 2, rather
   than letting it through into the contest.

The noise pool is the MEASURED run-to-run delta between repeat generations,
scaled by 1/sqrt(2) because a delta carries both runs' noise. It is not a
noise model.
"""

from __future__ import annotations

import collections
import json
import pathlib
import sys

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from idcollapse.contest import calibration_endpoints

GEN = pathlib.Path("results/gen")
CONFIG = pathlib.Path("configs/pilot.yaml")
QUESTION_SET = pathlib.Path("results/pilot/question_set.json")
OUT = pathlib.Path("results/pilot/endpoints.json")

# SEVEN ARMS: the three Mistral-7B arms, the three Gemma-2-9B arms, and the
# Gemma-2-27B instruct+chat arm. The seventh was added 2026-10-24 (round-5 work
# order P2.4 / O2a) after it cleared both gate conditions at four depth-2
# repeats -- docs/PILOT.md, "RESULT: the 27B arm is ESTIMABLE at four repeats".
# Its family is "Gemma", the same as the 9B arms, because the registry counts
# families from this field; its arm label carries "27B" so that "Gemma 27B C
# instruct+chat" does not collide with the 9B arm's "Gemma C instruct+chat".
# Every record it carries has `gpu: "H100"`.
ARMS = [
    ("mistralai_Mistral-7B-Instruct-v0.3", "Mistral", "C instruct+chat"),
    ("mistralai_Mistral-7B-Instruct-v0.3__completionprompt", "Mistral", "B instruct+base"),
    ("mistralai_Mistral-7B-v0.3", "Mistral", "A base+base"),
    ("google_gemma-2-9b-it", "Gemma", "C instruct+chat"),
    ("google_gemma-2-9b-it__completionprompt", "Gemma", "B instruct+base"),
    ("google_gemma-2-9b", "Gemma", "A base+base"),
    ("google_gemma-2-27b-it", "Gemma", "27B C instruct+chat"),
]

N_SYNTH = 20_000
# Below this the index denominator is too small to carry an interpretation.
# Fixed here, before any endpoint is seen.
MIN_SPAN = 0.15


def load(slug: str, feature_order: str | None = "canonical",
         paraphrase: str | None = "canonical",
         allow_duplicate_ids: bool = False) -> list[dict]:
    """Every record for an arm, FILTERED TO ONE FEATURE ORDER by default.

    The filter is not cosmetic. `record_id` is `slug:profile:item:run` and does
    NOT encode the feature order, so a reversed-order run writes records whose
    ids collide with the canonical ones, into the same arm directory. Resume is
    per-file and so generates them correctly, but this loader globs the whole
    arm -- and without a filter it would hand every downstream analysis a
    silent mixture of two prompt orders, including the one that produces the
    headline gap.

    Defaulting to "canonical" keeps every existing caller's behaviour exactly:
    all 122,138 records generated before the feature-order control are
    canonical. `feature_order=None` returns everything, for the control itself.

    Records predating the field are treated as canonical, which they are.

    `paraphrase` is the same mechanism for the Phase D paraphrase-variance arm, and it
    exists for the same reason: those records sit in the same arm directory and would
    otherwise be averaged into every mean this project computes. Defaulting to
    "canonical" is what keeps every existing analysis blind to them.

    DUPLICATE CELL KEYS ARE REFUSED, 2026-10-23. `means_and_vars` keys on
    (depth, profile_key, item) and then on run, so (depth, profile_key, item,
    run) is the key a collision happens in, and a collision there is resolved
    last-writer-wins by every mean this project computes. The Phase D paraphrase
    tranche collides with the main tranche on 4,128 of those keys per variant.
    It does NOT collide on `record_id`, which carries the paraphrase as a fifth
    field, and that is exactly why nothing noticed: the ids look unique while the
    cells they land in are not. Nothing is wrong today, because every caller
    passes a concrete filter value; the hazard was that one changed filter would
    matter in silence. It now raises instead. `allow_duplicate_ids=True` is the
    opt-in for a caller that means to hold a mixture and separates the records
    itself, and no caller needs it yet.
    """
    out = []
    for f in sorted((GEN / slug).rglob("*.jsonl")):
        with f.open() as fh:
            for line in fh:
                if not line.strip():
                    continue
                rec = json.loads(line)
                if (feature_order is not None
                        and rec.get("feature_order", "canonical") != feature_order):
                    continue
                if (paraphrase is not None
                        and rec.get("paraphrase", "canonical") != paraphrase):
                    continue
                out.append(rec)
    if not allow_duplicate_ids:
        repeated = duplicate_cell_keys(out)
        if repeated:
            worst = sorted(repeated.items(), key=lambda kv: -kv[1])[:3]
            raise SystemExit(
                f"run_endpoints.load({slug!r}, feature_order={feature_order!r}, "
                f"paraphrase={paraphrase!r}) returns {len(repeated)} duplicated "
                f"(depth, profile, item, run) key(s), e.g. {worst}. That is the "
                f"key means_and_vars groups on, so every mean downstream would "
                f"resolve the collision last-writer-wins while the record_ids "
                f"still look unique. Narrow the filter, or pass "
                f"allow_duplicate_ids=True if the caller separates them itself")
    return out


def duplicate_cell_keys(records: list[dict]) -> dict[tuple, int]:
    """{(depth, profile, item, run): count} for the keys appearing more than once.

    Pure, and separate from `load` so a caller holding a mixture on purpose can
    ask the same question of it.
    """
    missing = [f for f in ("depth", "profile_key", "item", "run")
               if records and f not in records[0]]
    if missing:
        raise SystemExit(
            f"a generation record is missing {', '.join(missing)}, so the cell "
            f"key it lands in cannot be formed and a collision in it cannot be "
            f"seen. Every record written since schema_version 1 carries all "
            f"four; a record without them is malformed, not old")
    counts = collections.Counter(
        (r["depth"], r["profile_key"], r["item"], r["run"]) for r in records)
    return {k: n for k, n in counts.items() if n > 1}


def mean_dist(runs: dict[int, np.ndarray]) -> np.ndarray:
    return np.mean([runs[i] for i in sorted(runs)], axis=0)


def build(slug: str, unrescaled_only: bool = False,
          tracer_runs: tuple[int, ...] | None = None,
          noise_depths: tuple[int, ...] | None = None,
          feature_order: str | None = "canonical",
          pair_runs: tuple[int, ...] | None = None):
    """Return (pop by item, singles by (profile,item), pairs, noise pool by K).

    tracer_runs : restrict the depth-0 and depth-1 MEANS to these run indices.
                  Default None averages all four repeats, which is what the
                  real contest uses. Passing a disjoint subset (e.g. (0, 1) and
                  (2, 3)) yields two independent tracer sets, which is how the
                  replay gets a construction basis that does not share noise
                  with the scoring basis -- see calibration_endpoints.

                  Depth-2 pairs and the noise pool are NOT restricted by this
                  argument: the pool is the measured run-to-run variation and
                  needs every repeat. Use `pair_runs` for the depth-2 means.
    noise_depths : restrict the noise pool to deltas measured at these depths.
                  Default None pools every depth that has repeats, which since
                  the depth-2 repeat sample landed means the pool is ~20%
                  depth-2 deltas. That is arguably more faithful for a replay
                  whose realised vector IS a depth-2 generation, but it is a
                  mixture, so anything that needs depth-2 noise specifically
                  (e.g. a residual-fraction noise floor) must say so.
    pair_runs   : the same mechanism as `tracer_runs`, for the depth-2 MEANS.
                  Added for item 17's generation-count factorial (docs/PILOT.md,
                  "PRE-REGISTERED: items 17-23", item 17), which crosses
                  depth-0/1 run counts with depth-2 run counts and so needs the
                  pair vector restricted the same way the tracers already are.

                  It behaves IDENTICALLY to `tracer_runs`, and the part that
                  matters is the part that looks like a missing feature: a cell
                  that does not hold every requested run is DROPPED, never
                  averaged over whatever subset it does have. Substituting
                  would hand the caller a pair vector based on a different
                  number of generations from its neighbours -- which is the one
                  thing a factorial over generation counts cannot tolerate,
                  because the cell would then answer a different question from
                  the row it sits in. Depth-2 run counts are ragged in this
                  project (parse failures cost individual runs, so one arm's
                  cells hold 6 to 12 repeats), so the drop is not hypothetical.

                  The noise pool is NOT restricted, for the same reason
                  `tracer_runs` does not restrict it.

                  Default None reproduces every pre-existing caller exactly;
                  `tests/test_generation_factorial.py` pins that against
                  digests taken before this argument existed.
    """
    recs = [r for r in load(slug, feature_order) if r["parse_ok"]]
    if unrescaled_only:
        recs = [r for r in recs if not r["rescaled"]]

    byrun = collections.defaultdict(dict)
    for r in recs:
        c = np.array(r["counts"], float)
        byrun[(r["depth"], r["profile_key"], r["item"])][r["run"]] = c / c.sum()

    pop, singles, pairs = {}, {}, {}
    noise = collections.defaultdict(list)
    for (depth, pkey, item), runs in byrun.items():
        # The noise pool is the measured run-to-run variation and is built from
        # EVERY repeat, whatever subset the tracers are restricted to.
        if noise_depths is None or depth in noise_depths:
            ordered = [runs[i] for i in sorted(runs)]
            for i, a in enumerate(ordered):
                for b in ordered[i + 1:]:
                    noise[len(a)].append((a - b) / np.sqrt(2))

        use = runs
        if tracer_runs is not None and depth in (0, 1):
            # A tracer built from a different run subset than its peers would
            # not be independent of the other basis. Drop it, never substitute.
            if not set(tracer_runs) <= set(runs):
                continue
            use = {i: runs[i] for i in tracer_runs}
        # A separate `if`, not an `elif`: the two restrictions cover disjoint
        # depths and neither is conditional on the other being absent.
        if pair_runs is not None and depth == 2:
            # Identical rule, identical reason: a pair vector averaged over a
            # different number of generations than the row it is reported in
            # would make the factorial a statement about which runs landed
            # rather than about how many were bought. Drop, never substitute.
            if not set(pair_runs) <= set(runs):
                continue
            use = {i: runs[i] for i in pair_runs}
        mean = mean_dist(use)
        if depth == 0:
            pop[item] = mean
        elif depth == 1:
            singles[(pkey, item)] = mean
        else:
            pairs[(pkey, item)] = mean
    return pop, singles, pairs, noise


def main() -> int:
    cfg = yaml.safe_load(CONFIG.read_text())
    rng = np.random.default_rng(cfg["seed"])
    qs = json.loads(QUESTION_SET.read_text())
    k_of = {e["var"]: e["k"] for e in qs["items"]}

    print(f"{'arm':<26} {'K':>3} {'cells':>6} {'additive':>9} {'collapse':>9} "
          f"{'span':>7}  flag")
    print("-" * 78)
    summary = {}
    for slug, fam, arm in ARMS:
        pop, singles, pairs, noise = build(slug)
        if not pop:
            print(f"{fam + ' ' + arm:<26}  no population baseline -- skipped")
            continue

        # Assemble the per-cell single-bias lists the contest replays on,
        # bucketed by K so noise is never drawn across option counts.
        cells_by_k = collections.defaultdict(list)
        for (pkey, item), p_pair in pairs.items():
            if item not in pop:
                continue
            parts = pkey.split("|")
            if len(parts) != 2:
                continue
            sa, sb = singles.get((parts[0], item)), singles.get((parts[1], item))
            if sa is None or sb is None:
                continue
            k = k_of.get(item)
            if k is None or len(p_pair) != k:
                continue
            # Model steering vectors, against the model's OWN population.
            cells_by_k[k].append([sa - pop[item], sb - pop[item]])

        arm_entry = {"family": fam, "arm": arm, "by_k": {}}
        for k in sorted(cells_by_k):
            cells, pool = cells_by_k[k], noise.get(k, [])
            if len(cells) < 30 or len(pool) < 30:
                print(f"{fam + ' ' + arm:<26} {k:>3} {len(cells):>6,} "
                      f"  too few cells/noise draws -- skipped")
                continue
            add_ep, coll_ep = calibration_endpoints(
                cells, pool, rng, n_synth=N_SYNTH)
            span = coll_ep - add_ep
            flag = "" if span >= MIN_SPAN else "NARROW"
            print(f"{fam + ' ' + arm:<26} {k:>3} {len(cells):>6,} "
                  f"{add_ep:>9.3f} {coll_ep:>9.3f} {span:>7.3f}  {flag}")
            arm_entry["by_k"][k] = {
                "n_cells": len(cells), "n_noise": len(pool),
                "additive_endpoint": add_ep, "collapse_endpoint": coll_ep,
                "span": span, "narrow": span < MIN_SPAN,
            }
        summary[slug] = arm_entry
        print()

    print("=" * 78)
    print("SPAN SUMMARY  (index denominator; narrow means a fragile index)")
    print("-" * 78)
    narrow = []
    for slug, e in summary.items():
        spans = {k: v["span"] for k, v in e["by_k"].items()}
        if not spans:
            continue
        worst_k = min(spans, key=spans.get)
        tag = "  <-- NARROW" if spans[worst_k] < MIN_SPAN else ""
        print(f"  {e['family'] + ' ' + e['arm']:<26} "
              + "  ".join(f"K{k}={v:.3f}" for k, v in sorted(spans.items()))
              + tag)
        narrow += [(e["family"], e["arm"], k) for k, v in spans.items()
                   if v < MIN_SPAN]

    if narrow:
        print(f"\n{len(narrow)} (arm, K) combination(s) have span < {MIN_SPAN}.")
        print("  The index denominator there is too small to interpret: a few")
        print("  points of observed rate move the index a long way, and the CI")
        print("  will span it. Report the raw rate and the endpoints for these,")
        print("  NOT an index. Said here, at step 2, not after the contest.")
    else:
        print(f"\nEvery (arm, K) span clears {MIN_SPAN}. Indices are interpretable.")

    OUT.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
