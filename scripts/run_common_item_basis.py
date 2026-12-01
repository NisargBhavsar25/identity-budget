#!/usr/bin/env python
"""Every reported arm on ONE item basis, with its own published basis beside it.

Run:  uv run python scripts/run_common_item_basis.py     (no tokens, no network,
      no GPU; reads committed per-cell CSVs only. Measured 9.2 s wall clock on
      an Apple M-series laptop, single core. Deterministic in the config seed:
      a rebuild is byte-identical.)

WHY THIS EXISTS

`docs/reviews/2026-10-22-external-review.md`, smaller points: "the Mistral B
headline is on a different item basis (full items) than the Gemma arms", and
under Strengthening: "Report Table 3 on one item basis for all arms with the
alternative as a supplementary column." `docs/reviews/2026-10-22-triage.md`
confirms it. The macro trace agrees to the path:

    ModelBudget                 matched/UNFILTERED, leave-3-out/...   Gemma C
    ModelBudgetB                matched/UNFILTERED, leave-3-out/...   Gemma B
    ModelBudgetMistralBMatched  matched/UNFILTERED/...                Mistral B

So two arms are printed on the leave-3-out basis and one on the full-item basis,
and a reader comparing the per-arm columns of the headline table is comparing
across bases without being handed the cost of that choice. This artefact puts
every reported arm on each basis, prints the difference, and asks the only question
that decides whether the defect is presentational or substantive: does any
figure move outside its OWN published interval.

WHAT A "BASIS" IS HERE, AND WHAT IT IS NOT

A basis is a rule over ITEMS, applied to an arm's committed matched cell set:

    all_items     every item in the matched set
    leave_3_out   drop the three insert-defect items (run_leave3_claims.
                  INSERT_DEFECT_ITEMS: Q29a, Q30a, Q37a), the paper's primary

THE COMMON BASIS IS NOT A CONSTRAINT, IT IS A CHOICE -- which is the first
finding. The reported arms' matched cell sets span the IDENTICAL item set and the
IDENTICAL stem set (checked, and the artefact's text follows the check), so the
intersection of items available to every reported arm is the whole of it, and
both bases are equally available to every arm.
Nothing forced the arms apart; a reporting decision did. Two defensible rules
pick two different shared bases, so both are computed and both are named:

    by_availability    the intersection of items available to every arm, which
                       is `all_items` -- the literal reading of "common basis"
    by_paper_primary   `leave_3_out`, the basis the Gemma arms already print and
                       the one that excludes a known text defect

Neither is asserted to be the right one. The orchestrator chooses; this file
makes the choice visible and priced.

WHAT IS REUSED RATHER THAN RETYPED, because a second copy of an estimator is how
this repository's recorded defects happen:

  planted_replay.ARMS               the REPORTED arms and each one's
                                    committed per-cell CSV -- the registry, so
                                    this file cannot disagree with the replay
                                    about which arms report a budget
  planted_replay.headline_cells     asserted against this file's own filter, so
                                    the K floor and the defect drop cannot drift
  run_collapse_floor.stem_boot      the cluster bootstrap (rule 4)
  run_collapse_floor.MDE_MULTIPLIER the 2.80 x SE scale (rule 7)
  run_collapse_floor.N_BOOT         the resample count the published figures used
  run_leave3_claims.INSERT_DEFECT_ITEMS   the three defect items
  run_mixture_baseline.MIN_K_FOR_DECOMPOSITION  the K floor
  idcollapse.inference.split_sample  disjoint halves of the question set (rule 5)
  idcollapse.provenance.bases_for    the recorded run basis

NO PER-CELL ESTIMATOR RUNS HERE. `decompose_with_residual` already ran: its
per-cell alpha and beta are committed in the CSVs, and `run_depth2_snr.py`'s own
`_recompute` note says the headline is rebuilt from that file alone. So the
per-cell layer is read, the aggregation is `stem_boot`, and the `reproduction`
block proves it: every published own-basis figure comes back bit-identical,
including the three literal rng offsets `run_depth2_snr.py` used. An artefact
that could not reproduce the numbers it claims to re-base would not be evidence
about them.

NOTHING HERE IS DE-ATTENUATED. Every quantity is on the measured scale. That is
deliberate: the budget is an errors-in-variables statistic, and a calibration is
fitted per arm, so de-attenuating would mix a basis change with a calibration
change and neither could be read off the difference. The de-attenuated columns
of the headline table are out of scope for this comparison and are named as such.

RULE 1 AND RULE 2 DO NOT BIND HERE, and saying so is cheaper than leaving a
reader to wonder. There is no win rate and no cosine in this file: every figure
is a median budget, or a per-cell paired median difference, both on the measured
scale, and every one carries a stem-clustered interval and an MDE. A null in
this artefact ("the basis does not move the figure") is reported with the MDE of
the change itself -- bootstrapped as a change, on one resample of the stems
evaluated under both bases, not approximated by either side's own MDE.

TWO THINGS THIS TURNED UP THAT THE REVIEWER DID NOT ASK ABOUT, and both are
bigger than the basis question. They are reported, not fixed, because the files
that would carry them are owned elsewhere:

  1. A shared item basis does not make the arms comparable. They differ in
     CELLS -- each arm's cells are what its own gate run produced -- and in
     generations per cell, and the budget is an errors-in-variables statistic
     whose attenuation moves with the latter. `common_cell_basis` reports the
     comparison on the cells every arm shares; `arms_differ_beyond_item_
     basis` reports the run counts. No basis choice can fix the second.
  2. One arm's model budget does not survive rule 5 on EITHER basis. See
     `verdict/split_half_level_disagreements_on_every_basis`. That is rule 5
     failing for that figure outright, and re-basing neither causes nor cures
     it; it is a separate finding from this artefact's own verdict, and the
     verdict keeps the two apart deliberately.

ITEMS AND STEMS ARE DIFFERENT UNITS and are never compared across units here.
Both counts are carried for every basis, on every cell set, separately. The
instrument's own counts (30 items, 30 stems, `results/pilot/question_set.json`)
are carried too, and they are NOT the basis's counts -- see
`item_count_labelling` in the output, which is a finding and not a fix.
"""

from __future__ import annotations

import csv
import hashlib
import json
import pathlib
import sys

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from planted_replay import ARMS, headline_cells
from run_collapse_floor import MDE_MULTIPLIER, N_BOOT, stem_boot
from run_leave3_claims import INSERT_DEFECT_ITEMS
from run_mixture_baseline import MIN_K_FOR_DECOMPOSITION

from idcollapse.inference import split_sample
from idcollapse.provenance import bases_for

CONFIG = pathlib.Path("configs/pilot.yaml")
QUESTION_SET = pathlib.Path("results/pilot/question_set.json")
GEN = pathlib.Path("results/gen")
# Results files are append-only. The three-arm artefact stays on disk at
# results/pilot/common_item_basis.json as the record of the 2026-10-22 reading;
# the four-arm rebuild (the 27B arm promoted 2026-10-24) lands under its own
# name, and the tests pin THIS path, since the artefact must cover exactly the
# reported arms. `--out` writes elsewhere.
OUT = pathlib.Path("results/pilot/common_item_basis_4arms.json")

# The committed artefact each arm's published figures are read from, so the
# reproduction check compares against the file the paper's macros trace to.
# 2026-11-26: both Gemma chat arms are rerun and stand in (docs/PILOT.md,
# RESULT G); each reads its own rerun's artefact.
COMMITTED = {
    "gemma_c": pathlib.Path("results/pilot/depth2_snr_gemma_c_rerun.json"),
    "gemma_b": pathlib.Path("results/pilot/depth2_snr_gemma_b_pop24_cal.json"),
    "mistral_b": pathlib.Path("results/pilot/depth2_snr_mistral_b.json"),
    "gemma27_c": pathlib.Path("results/pilot/depth2_snr_gemma27_c_rerun.json"),
}
# planted_replay.ARMS has since grown past the four arms this artefact covers.
ARMS = {k: v for k, v in ARMS.items() if k in COMMITTED}

# Which basis each arm is PRINTED on today. Established from
# paper/generated/numbers.trace.json, not assumed: ModelBudget and ModelBudgetB
# trace to "matched/UNFILTERED, leave-3-out", ModelBudgetMistralBMatched to
# "matched/UNFILTERED".
OWN_PUBLISHED = {
    "gemma_c": "leave_3_out",
    "gemma_b": "leave_3_out",
    "mistral_b": "all_items",
    # Not yet printed anywhere: entered on the paper's primary basis, the one
    # the other Gemma arms carry, so the headline table does not acquire a
    # second mixed-basis row. If the registry prints the arm on the full-item
    # basis instead, this entry has to follow it.
    "gemma27_c": "leave_3_out",
}

# A basis is a tuple of items to DROP. Empty means every item in the cell set.
BASES = {"all_items": (), "leave_3_out": tuple(INSERT_DEFECT_ITEMS)}

# The label the same basis carries inside the committed depth2_snr artefacts.
COMMITTED_LABEL = {"all_items": "UNFILTERED",
                   "leave_3_out": "UNFILTERED, leave-3-out"}

# The two rules that each pick one shared basis. Both are reported.
COMMON_RULES = {"by_availability": "all_items",
                "by_paper_primary": "leave_3_out"}

QUANTITIES = ("model_budget", "human_budget", "gap_human_minus_model")

# The literal rng offsets run_depth2_snr.py:532-539 passed to stem_boot for the
# matched block. Reproducing the committed lines bit-for-bit requires the stream
# that wrote them, so these are used in the `reproduction` block ONLY; every new
# statistic in this file draws from a derived seed instead.
LITERAL_OFFSET = {"model_budget": 13, "human_budget": 14,
                  "gap_human_minus_model": 15}

# Both conditions required, the shape PILOT.md's leave-3-out gate already fixed.
MOVE_RULE = ("a basis change is PRESENTATIONAL only if BOTH hold: the "
             "common-basis point estimate lies inside the arm's own published "
             "95% CI, AND the change is smaller than the arm's own published "
             "MDE (2.80 x SE). Either failing makes it SUBSTANTIVE. This is the "
             "two-condition shape of PILOT.md's 'THE LEAVE-3-OUT GATE' "
             "(2026-09-23), reused rather than re-chosen.")


# --------------------------------------------------------------------------
# seeds. One config seed; everything derives from it (CLAUDE.md).
# --------------------------------------------------------------------------

def derive_seed(seed: int, *parts: str) -> int:
    """sha256(seed : part : part ...) as a 63-bit integer. Pure."""
    h = hashlib.sha256(":".join((str(seed),) + parts).encode()).hexdigest()
    return int(h[:16], 16) >> 1


def derived_rngs(seed: int, *parts: str):
    """A quantity -> Generator factory, one independent stream per quantity."""
    return lambda q: np.random.default_rng(derive_seed(seed, *parts, q))


def literal_rngs(seed: int):
    """The streams run_depth2_snr.py used. For the reproduction block only."""
    return lambda q: np.random.default_rng(seed + LITERAL_OFFSET[q])


# --------------------------------------------------------------------------
# the cell layer. Pure from here down, except `load_cells`, which is the I/O.
# --------------------------------------------------------------------------

def load_cells(path) -> list[dict]:
    """One committed matched-cell CSV, typed. The only read of per-cell data."""
    out = []
    for r in csv.DictReader(open(path)):
        out.append({
            "profile_key": r["profile_key"], "item": r["item"],
            "stem": r["stem"], "k": int(r["k"]),
            "model_alpha": float(r["model_alpha"]),
            "model_beta": float(r["model_beta"]),
            "model_budget": float(r["model_budget"]),
            "human_budget": float(r["human_budget"]),
            "insert_defect_item": int(r["insert_defect_item"]),
            "has_signal_both_singles": int(r["has_signal_both_singles"]),
        })
    return out


def on_basis(cells: list[dict], drop) -> list[dict]:
    """The cells a basis keeps. Pure."""
    drop = set(drop)
    return [c for c in cells if c["item"] not in drop]


def counts(cells: list[dict]) -> dict:
    """Cells, ITEMS and STEMS, as three separate counts in three units. Pure.

    They are reported side by side and never divided into one another. Under
    `configs/pilot.yaml` `max_per_stem: 1` the instrument's items and stems
    happen to be in bijection, so the two counts coincide today; that is a
    property of one config value with a committed cap=2 sensitivity, not a
    licence to treat one count as the other.
    """
    return {"n_cells": len(cells),
            "n_items": len(set(c["item"] for c in cells)),
            "n_stems": len(set(c["stem"] for c in cells))}


def value(cell: dict, quantity: str) -> float:
    """The per-cell value a quantity is the median of. Pure.

    The gap is PAIRED PER CELL -- human minus model within the cell, then the
    median -- which is what run_depth2_snr.py computes and is not the difference
    of the two medians.
    """
    if quantity == "gap_human_minus_model":
        return cell["human_budget"] - cell["model_budget"]
    return cell[quantity]


def quantity_boot(cells: list[dict], quantity: str, rng, n_boot: int) -> dict:
    """Median of `quantity` with a stem-clustered percentile CI (rule 4). Pure
    given the generator: `stem_boot` is the repository's, unmodified."""
    return stem_boot([c["stem"] for c in cells],
                     [value(c, quantity) for c in cells],
                     rng, n=n_boot, stat=np.median)


def measure(cells: list[dict], rng_of, n_boot: int = N_BOOT) -> dict:
    """Every reported quantity on one cell set, plus that set's three counts."""
    out = dict(counts(cells))
    for q in QUANTITIES:
        out[q] = quantity_boot(cells, q, rng_of(q), n_boot)
    return out


def change_boot(cells: list[dict], drop_from, drop_to, quantity: str, rng,
                n_boot: int = N_BOOT) -> dict:
    """Cluster bootstrap of the CHANGE in the median when the basis changes.

    THIS IS THE MDE THE NULL NEEDS (rule 7), and it is why neither side's own
    MDE will do. The two bases are nested cell sets over the same stems, so
    their medians are strongly positively correlated and the standard error of
    the DIFFERENCE is far smaller than either standard error alone. Approximating
    it by either side's MDE -- which is what a gate keyed to the full-set MDE
    does -- makes the null easy to pass. Here one resample of the stems is drawn
    and BOTH bases are evaluated on that same resample, so the correlation is
    carried and the interval is on the change itself.

    A resample that empties either basis is discarded and counted, rather than
    contributing a nan: with 22 to 24 clusters that is possible in principle,
    and silently dropping it would change the resample count without saying so.
    Pure given the generator.
    """
    stems = np.array([c["stem"] for c in cells])
    uniq = np.unique(stems)
    idx = {s: np.flatnonzero(stems == s) for s in uniq}
    vals = np.array([value(c, quantity) for c in cells], float)
    keep_from = np.array([c["item"] not in set(drop_from) for c in cells])
    keep_to = np.array([c["item"] not in set(drop_to) for c in cells])
    if not keep_from.any() or not keep_to.any():
        return None
    point = float(np.median(vals[keep_to]) - np.median(vals[keep_from]))
    draws = []
    discarded = 0
    for _ in range(n_boot):
        drawn = rng.choice(uniq, size=len(uniq), replace=True)
        sel = np.concatenate([idx[s] for s in drawn])
        f, t = vals[sel][keep_from[sel]], vals[sel][keep_to[sel]]
        if f.size == 0 or t.size == 0:
            discarded += 1
            continue
        draws.append(float(np.median(t) - np.median(f)))
    if not draws:
        return None
    lo, hi = np.percentile(draws, [2.5, 97.5])
    se = float(np.std(draws, ddof=1))
    return {"point": point, "ci": [float(lo), float(hi)], "se": se,
            "mde": MDE_MULTIPLIER * se, "n_draws": len(draws),
            "n_draws_discarded": discarded,
            "excludes_zero": bool(lo > 0 or hi < 0),
            "resolved_against_its_own_mde": bool(abs(point) > MDE_MULTIPLIER * se)}


def move_verdict(own: dict, common: dict, change: dict | None) -> dict:
    """Does the common-basis figure move outside the arm's OWN interval? Pure.

    The question the reviewer's point turns on. Both directions of the
    containment test are reported, because the relation is not symmetric and
    reporting one of them would be a choice made silently.
    """
    delta = float(common["point"] - own["point"])
    inside = bool(own["ci"][0] <= common["point"] <= own["ci"][1])
    below = bool(abs(delta) < own["mde"])
    out = {
        "own_point": own["point"], "own_ci": own["ci"], "own_mde": own["mde"],
        "common_point": common["point"], "common_ci": common["ci"],
        "common_mde": common["mde"],
        "change": delta,
        "common_point_inside_own_ci": inside,
        "own_point_inside_common_ci": bool(
            common["ci"][0] <= own["point"] <= common["ci"][1]),
        "change_below_own_mde": below,
        "moves_outside_own_interval": not inside,
        "verdict": "PRESENTATIONAL" if (inside and below) else "SUBSTANTIVE",
    }
    if "excludes_zero" in own and "excludes_zero" in common:
        out["excludes_zero_own"] = own["excludes_zero"]
        out["excludes_zero_common"] = common["excludes_zero"]
        out["excludes_zero_unchanged"] = bool(
            own["excludes_zero"] == common["excludes_zero"])
    if change is not None:
        out["change_mde_bootstrapped_as_a_change"] = change["mde"]
        out["change_ci_bootstrapped_as_a_change"] = change["ci"]
        out["change_resolved_against_that_mde"] = \
            change["resolved_against_its_own_mde"]
    return out


# --------------------------------------------------------------------------
# rule 5: disjoint halves of the question set
# --------------------------------------------------------------------------

def halves(cells: list[dict]) -> tuple[list[dict], list[dict]]:
    """Disjoint halves of the question set, by stem. Pure.

    `split_sample` splits the sorted unique cluster ids by index parity, so the
    split is deterministic and carries no seed. The caveat it documents applies
    here too: the halves are disjoint in QUESTIONS and not in respondents, so
    this shows stability across question sets and not respondent independence.
    """
    stems = [c["stem"] for c in cells]
    a, b = split_sample(stems)
    return ([c for c, m in zip(cells, a) if m],
            [c for c, m in zip(cells, b) if m])


def agreement(a: dict, b: dict) -> dict:
    """Do two halves agree on one quantity? Pure.

    AGREEMENT IS A CONTAINMENT TEST, NOT A DISTANCE. Two halves of 11 or 12
    stems each carry intervals roughly sqrt(2) wider than the full set's, so a
    tolerance on the gap between their point estimates would have to be invented
    here, and inventing a threshold inside an analysis is exactly what this
    repository's pre-registration discipline exists to stop. Mutual containment
    uses only intervals the halves compute themselves.
    """
    return {
        "half_a": a["point"], "half_a_ci": a["ci"], "half_a_n_stems": a["n_stems"],
        "half_b": b["point"], "half_b_ci": b["ci"], "half_b_n_stems": b["n_stems"],
        "difference": float(b["point"] - a["point"]),
        "a_inside_b_ci": bool(b["ci"][0] <= a["point"] <= b["ci"][1]),
        "b_inside_a_ci": bool(a["ci"][0] <= b["point"] <= a["ci"][1]),
        "agree": bool(b["ci"][0] <= a["point"] <= b["ci"][1]
                      and a["ci"][0] <= b["point"] <= a["ci"][1]),
    }


def split_half_block(cells: list[dict], seed: int, arm: str,
                     n_boot: int = N_BOOT) -> dict:
    """Every basis and every quantity, recomputed on both halves (rule 5)."""
    ha, hb = halves(cells)
    out = {
        "_split": ("stems in sorted order, by index parity "
                   "(idcollapse.inference.split_sample); disjoint in questions, "
                   "NOT in respondents"),
        "half_a": {}, "half_b": {}, "agreement": {}, "change_agreement": {},
    }
    per_half = {}
    for name, half in (("half_a", ha), ("half_b", hb)):
        per_half[name] = {}
        for basis, drop in BASES.items():
            sel = on_basis(half, drop)
            if not sel:
                out[name][basis] = None
                per_half[name][basis] = None
                continue
            m = measure(sel, derived_rngs(seed, "split", arm, name, basis),
                        n_boot)
            out[name][basis] = m
            per_half[name][basis] = m
    for basis in BASES:
        a, b = per_half["half_a"][basis], per_half["half_b"][basis]
        if a is None or b is None:
            out["agreement"][basis] = None
            continue
        out["agreement"][basis] = {q: agreement(a[q], b[q]) for q in QUANTITIES}

    # The headline of THIS artefact is the CHANGE of basis, so rule 5 applies to
    # the change and not only to the levels.
    own = BASES[OWN_PUBLISHED[arm]]
    for rule, basis in COMMON_RULES.items():
        if basis == OWN_PUBLISHED[arm]:
            out["change_agreement"][rule] = {
                "_note": "own published basis IS this shared basis; no change"}
            continue
        per = {}
        for q in QUANTITIES:
            ca = change_boot(ha, own, BASES[basis], q,
                             np.random.default_rng(
                                 derive_seed(seed, "split_change", arm, rule,
                                             "half_a", q)), n_boot)
            cb = change_boot(hb, own, BASES[basis], q,
                             np.random.default_rng(
                                 derive_seed(seed, "split_change", arm, rule,
                                             "half_b", q)), n_boot)
            per[q] = None if (ca is None or cb is None) else {
                "half_a": ca, "half_b": cb,
                "a_inside_b_ci": bool(cb["ci"][0] <= ca["point"] <= cb["ci"][1]),
                "b_inside_a_ci": bool(ca["ci"][0] <= cb["point"] <= ca["ci"][1]),
                "agree": bool(cb["ci"][0] <= ca["point"] <= cb["ci"][1]
                              and ca["ci"][0] <= cb["point"] <= ca["ci"][1]),
                "same_sign": bool(ca["point"] * cb["point"] >= 0.0),
                # Mutual containment is strict, and two NULLS can fail it: a
                # half whose change is a hair from zero has a tight interval
                # that excludes the other half's slightly larger but equally
                # unresolved change, and when both changes are inside noise
                # their SIGNS are arbitrary -- which is why the sign is reported
                # and is NOT part of the test below. Rule 7 applies to a half as
                # much as to the whole: the agreement question for two nulls is
                # whether they differ by more than either half could resolve.
                # No threshold is invented; both MDEs come from the halves.
                "both_unresolved_against_own_mde": bool(
                    not ca["resolved_against_its_own_mde"]
                    and not cb["resolved_against_its_own_mde"]),
                "difference_below_the_larger_half_mde": bool(
                    abs(ca["point"] - cb["point"])
                    < max(ca["mde"], cb["mde"])),
                "agree_as_two_nulls": bool(
                    not ca["resolved_against_its_own_mde"]
                    and not cb["resolved_against_its_own_mde"]
                    and abs(ca["point"] - cb["point"])
                    < max(ca["mde"], cb["mde"])),
            }
        out["change_agreement"][rule] = per
    return out


# --------------------------------------------------------------------------
# the item and cell availability accounting
# --------------------------------------------------------------------------

def availability(per_arm: dict[str, list[dict]]) -> dict:
    """What each arm's matched cell set covers, and what every arm shares.

    The reviewer's complaint is about ITEMS, so items are the headline here --
    but the cell accounting is carried beside it because that is where the arms
    actually differ, and the brief asked for any non-item-basis difference that
    makes the comparison unsound. Pure.
    """
    items = {a: set(c["item"] for c in cs) for a, cs in per_arm.items()}
    stems = {a: set(c["stem"] for c in cs) for a, cs in per_arm.items()}
    cells = {a: set((c["profile_key"], c["item"]) for c in cs)
             for a, cs in per_arm.items()}
    common_items = set.intersection(*items.values())
    common_stems = set.intersection(*stems.values())
    common_cells = set.intersection(*cells.values())
    union_cells = set.union(*cells.values())
    return {
        "per_arm": {a: {
            "n_items": len(items[a]), "n_stems": len(stems[a]),
            "n_cells": len(cells[a]),
            "items_not_in_every_arm": sorted(items[a] - common_items),
            "stems_not_in_every_arm": sorted(stems[a] - common_stems),
            "n_cells_not_in_every_arm": len(cells[a] - common_cells),
            "share_of_own_cells_shared": len(cells[a] & common_cells)
                                         / max(len(cells[a]), 1),
        } for a in sorted(per_arm)},
        "intersection": {
            "n_items": len(common_items), "n_stems": len(common_stems),
            "n_cells": len(common_cells),
            "items": sorted(common_items), "stems": sorted(common_stems)},
        "union": {"n_cells": len(union_cells),
                  "n_items": len(set.union(*items.values())),
                  "n_stems": len(set.union(*stems.values()))},
        "items_are_identical_across_arms": bool(
            all(items[a] == common_items for a in items)),
        "stems_are_identical_across_arms": bool(
            all(stems[a] == common_stems for a in stems)),
        "cells_are_identical_across_arms": bool(
            all(cells[a] == common_cells for a in cells)),
        "share_of_union_cells_shared_by_all": len(common_cells)
                                              / max(len(union_cells), 1),
        "_reading": ("items and stems are counted separately and are never "
                     "divided into one another; n_cells is a third unit again"),
    }


def common_cell_set(per_arm: dict[str, list[dict]]) -> set:
    """The (profile, item) cells every reported arm has. Pure."""
    return set.intersection(*[
        set((c["profile_key"], c["item"]) for c in cs)
        for cs in per_arm.values()])


# --------------------------------------------------------------------------
# reproduction: the published figures must come back bit-identical
# --------------------------------------------------------------------------

def reproduction(cells: list[dict], committed: dict, seed: int,
                 n_boot: int = N_BOOT) -> dict:
    """Recompute each committed matched block and diff it. Pure given inputs.

    If this does not come back at 0.0 then everything else in the file is about
    some other numbers than the paper's.
    """
    out = {}
    for basis, drop in BASES.items():
        label = COMMITTED_LABEL[basis]
        want = committed.get("matched", {}).get(label)
        got = measure(on_basis(cells, drop), literal_rngs(seed), n_boot)
        if want is None:
            out[basis] = {"committed_block_present": False}
            continue
        diffs = {"n_cells": float(got["n_cells"] - want["n_cells"])}
        for q in QUANTITIES:
            diffs[f"{q}/point"] = abs(got[q]["point"] - want[q]["point"])
            diffs[f"{q}/ci_lo"] = abs(got[q]["ci"][0] - want[q]["ci"][0])
            diffs[f"{q}/ci_hi"] = abs(got[q]["ci"][1] - want[q]["ci"][1])
            diffs[f"{q}/se"] = abs(got[q]["se"] - want[q]["se"])
            diffs[f"{q}/n_stems"] = float(got[q]["n_stems"] - want[q]["n_stems"])
        out[basis] = {
            "committed_block_present": True,
            "committed_label": label,
            "max_abs_diff": max(abs(v) for v in diffs.values()),
            "exact": all(v == 0.0 for v in diffs.values()),
            "diffs": diffs,
        }
    return out


# --------------------------------------------------------------------------
# the arm block
# --------------------------------------------------------------------------

def arm_block(arm: str, cells: list[dict], committed: dict, seed: int,
              n_boot: int = N_BOOT) -> dict:
    """One arm on every basis, with the difference against its own. Pure."""
    own_basis = OWN_PUBLISHED[arm]
    slug, label, cells_path = ARMS[arm]
    bases = {}
    for basis, drop in BASES.items():
        sel = on_basis(cells, drop)
        bases[basis] = measure(
            sel, derived_rngs(seed, "basis", arm, basis), n_boot) if sel else None

    changes = {}
    for rule, basis in COMMON_RULES.items():
        if basis == own_basis:
            changes[rule] = {
                "_note": ("this arm is already printed on this shared basis, so "
                          "the change is identically zero and nothing is tested"),
                "shared_basis": basis, "own_published_basis": own_basis,
                "is_a_change": False}
            continue
        per = {}
        for q in QUANTITIES:
            ch = change_boot(cells, BASES[own_basis], BASES[basis], q,
                             np.random.default_rng(
                                 derive_seed(seed, "change", arm, rule, q)),
                             n_boot)
            per[q] = move_verdict(bases[own_basis][q], bases[basis][q], ch)
        per["_counts"] = {
            "own": {k: bases[own_basis][k] for k in
                    ("n_cells", "n_items", "n_stems")},
            "common": {k: bases[basis][k] for k in
                       ("n_cells", "n_items", "n_stems")}}
        per["shared_basis"] = basis
        per["own_published_basis"] = own_basis
        per["is_a_change"] = True
        per["any_figure_moves_outside_its_own_interval"] = bool(any(
            per[q]["moves_outside_own_interval"] for q in QUANTITIES))
        per["verdict"] = ("SUBSTANTIVE" if any(
            per[q]["verdict"] == "SUBSTANTIVE" for q in QUANTITIES)
            else "PRESENTATIONAL")
        changes[rule] = per

    return {
        "_slug": slug, "_label": label, "_cells": cells_path,
        "own_published_basis": own_basis,
        "own_published_basis_committed_label": COMMITTED_LABEL[own_basis],
        "_own_basis_established_from": (
            "paper/generated/numbers.trace.json: the arm's budget macro traces "
            "to matched/" + COMMITTED_LABEL[own_basis]),
        "bases": bases,
        "common_minus_own": changes,
        "reproduction": reproduction(cells, committed, seed, n_boot),
        "split_half": split_half_block(cells, seed, arm, n_boot),
    }


def common_cells_block(per_arm: dict[str, list[dict]], seed: int,
                       n_boot: int = N_BOOT) -> dict:
    """Every arm on the cells every arm has, under each basis. Pure.

    Not what the reviewer asked for, and reported anyway: a shared ITEM basis
    still leaves the arms on different CELL sets, because each arm's
    cells are what its own gate run produced. This block is the version of the
    comparison in which nothing differs but the arm.
    """
    shared = common_cell_set(per_arm)
    out = {
        "_what": (f"the (profile, item) cells present in all {len(per_arm)} "
                  "reported arms' matched sets, so the arms differ in nothing but the "
                  "arm -- a diagnostic for the non-item-basis difference, not "
                  "the reviewer's requested basis"),
        "_keyed_on": "(profile_key, item), as the matched CSVs are keyed",
        "n_cells_shared": len(shared),
        "per_arm": {},
    }
    for arm, cells in sorted(per_arm.items()):
        sel = [c for c in cells if (c["profile_key"], c["item"]) in shared]
        out["per_arm"][arm] = {
            basis: (measure(on_basis(sel, drop),
                            derived_rngs(seed, "commoncells", arm, basis),
                            n_boot) if on_basis(sel, drop) else None)
            for basis, drop in BASES.items()}
    return out


def item_count_labelling(per_arm: dict[str, list[dict]], n_items_instrument: int,
                         n_stems_instrument: int) -> dict:
    """The instrument's item count is not the basis's item count. Pure.

    REPORTED, NOT FIXED. `scripts/build_paper_tables.py` and `paper/` are not
    this file's to edit; this block states the counts so whoever owns them can.
    """
    # Item and stem counts per basis are a property of the basis and are the
    # same for every arm (asserted, not assumed); CELL counts are not, so they
    # are reported per arm rather than from whichever arm happened to be first.
    per_arm_items = {a: set(c["item"] for c in cs) for a, cs in per_arm.items()}
    if len(set(map(frozenset, per_arm_items.values()))) != 1:
        raise RuntimeError(
            "the arms do not share one item set, so there is no single "
            "per-basis item count: " + repr({a: sorted(v) for a, v
                                             in per_arm_items.items()}))
    sample = per_arm[sorted(per_arm)[0]]
    per_basis = {
        b: {"n_items": len(set(c["item"] for c in on_basis(sample, d))),
            "n_stems": len(set(c["stem"] for c in on_basis(sample, d))),
            "n_cells_per_arm": {a: len(on_basis(cs, d))
                                for a, cs in sorted(per_arm.items())}}
        for b, d in BASES.items()}
    return {
        "instrument": {"n_items": n_items_instrument,
                       "n_stems": n_stems_instrument,
                       "_source": str(QUESTION_SET)},
        "per_basis_on_matched_cells": per_basis,
        "_per_basis_note": ("n_items and n_stems are properties of the basis "
                            "and are identical across arms (asserted at build "
                            "time); n_cells is not, so it is per arm"),
        "items_in_instrument_not_reaching_any_matched_cell": sorted(
            set(_instrument_items()) - set(c["item"] for c in sample)),
        "insert_defect_items": list(INSERT_DEFECT_ITEMS),
        "insert_defect_items_reaching_matched_cells": sorted(
            set(INSERT_DEFECT_ITEMS) & set(c["item"] for c in sample)),
        "_finding": (
            "the leave-3-out basis is "
            f"{per_basis['leave_3_out']['n_items']} items and "
            f"{per_basis['leave_3_out']['n_stems']} stems on the matched cells, "
            "not instrument_n_items minus three. Only "
            f"{len(set(INSERT_DEFECT_ITEMS) & set(c['item'] for c in sample))} "
            "of the three insert-defect items reach a matched cell at all, and "
            f"{n_items_instrument - per_basis['all_items']['n_items']} items of "
            "the instrument reach none. An item count taken over the instrument "
            "therefore does not describe the basis a column is computed on."),
        "_not_fixed_here": (
            "scripts/build_paper_tables.py and paper/ are owned elsewhere. This "
            "block reports the counts; it changes nothing."),
    }


def _instrument_items() -> list[str]:
    """The committed item selection. Small I/O helper, kept out of the pure core."""
    return [i["var"] for i in json.loads(QUESTION_SET.read_text())["items"]]


# --------------------------------------------------------------------------
# the verdict
# --------------------------------------------------------------------------

def verdict(arms: dict, avail: dict) -> dict:
    """What the artefact concludes, applied by code rather than by eye. Pure."""
    moved, substantive = [], []
    for arm, block in arms.items():
        for rule, ch in block["common_minus_own"].items():
            if not ch.get("is_a_change"):
                continue
            for q in QUANTITIES:
                if ch[q]["moves_outside_own_interval"]:
                    moved.append(f"{arm}/{rule}/{q}")
                if ch[q]["verdict"] == "SUBSTANTIVE":
                    substantive.append(f"{arm}/{rule}/{q}")
    # Two kinds of split-half failure, kept apart because they mean different
    # things. A LEVEL disagreement says the arm's own figure does not replicate
    # across disjoint question halves, which is rule 5 failing for that figure
    # and has nothing to do with which basis it is printed on. A CHANGE
    # disagreement says the basis re-basing itself does not replicate.
    level_bad, per_arm_bases = [], {}
    for arm, block in arms.items():
        per_arm_bases[arm] = {}
        for basis, ag in block["split_half"]["agreement"].items():
            if ag is None:
                level_bad.append(f"{arm}/{basis}/EMPTY-HALF")
                continue
            for q, a in ag.items():
                per_arm_bases[arm].setdefault(q, []).append(a["agree"])
                if not a["agree"]:
                    level_bad.append(f"{arm}/{basis}/{q}")
    basis_independent = sorted(
        f"{arm}/{q}" for arm, qs in per_arm_bases.items()
        for q, oks in qs.items() if oks and not any(oks))

    change_bad, change_bad_but_both_null = [], []
    for arm, block in arms.items():
        for rule, per in block["split_half"]["change_agreement"].items():
            for q, a in per.items():
                if q.startswith("_") or a is None:
                    continue
                if a["agree"]:
                    continue
                tag = f"{arm}/{rule}/{q}"
                change_bad.append(tag)
                if a["agree_as_two_nulls"]:
                    change_bad_but_both_null.append(tag)

    arms_needing_a_rebase = {
        rule: sorted(a for a, b in arms.items()
                     if b["common_minus_own"][rule].get("is_a_change"))
        for rule in COMMON_RULES}
    return {
        "figures_moving_outside_their_own_interval": moved,
        "any_figure_moves_outside_its_own_interval": bool(moved),
        "substantive_changes": substantive,
        "basis_change_is": "SUBSTANTIVE" if substantive else "PRESENTATIONAL",
        "split_half_level_disagreements": level_bad,
        "split_half_level_disagreements_on_every_basis": basis_independent,
        "split_half_change_disagreements": change_bad,
        "split_half_change_disagreements_where_both_halves_are_null":
            change_bad_but_both_null,
        "split_halves_agree_on_every_level": not level_bad,
        "split_halves_agree_on_the_basis_change": not [
            t for t in change_bad if t not in change_bad_but_both_null],
        "_split_half_reading": (
            "a LEVEL disagreement listed under "
            "split_half_level_disagreements_on_every_basis appears on BOTH "
            "bases, so it is not about the basis: it is rule 5 failing for that "
            "arm's figure outright, and re-basing neither causes nor cures it. "
            "A CHANGE disagreement listed under "
            "split_half_change_disagreements_where_both_halves_are_null fails "
            "mutual containment while neither half resolves the change against "
            "its own MDE AND the two halves differ by less than the larger of "
            "their MDEs. That is two nulls of different widths, not two "
            "different findings. A change that sits inside noise has an "
            "arbitrary sign, so the sign is reported and is deliberately not "
            "part of that test"),
        "arms_whose_printed_basis_is_not_the_shared_basis":
            arms_needing_a_rebase,
        "common_basis_is_a_constraint": not (
            avail["items_are_identical_across_arms"]
            and avail["stems_are_identical_across_arms"]),
        "_how_the_null_is_referenced": (
            "every PRESENTATIONAL verdict carries the arm's own published MDE "
            "AND an MDE bootstrapped on the change itself "
            "(change_mde_bootstrapped_as_a_change). The second is the smaller "
            "and the binding one, because the two bases are nested cell sets "
            "over the same stems."),
        "_what_this_does_not_settle": (
            "the arms also differ in depth-2 generations per cell and in which "
            "cells survived their own gate run (see "
            "arms_differ_beyond_item_basis and common_cell_basis). A shared "
            "item basis makes the columns comparable in items; it does not make "
            "them comparable in attenuation, because the budget is an "
            "errors-in-variables statistic and its attenuation moves with "
            "generations per cell."),
    }


# --------------------------------------------------------------------------

def build(seed: int, n_boot: int = N_BOOT, log=print) -> dict:
    """The whole artefact. One I/O layer, then pure functions."""
    per_arm = {arm: load_cells(spec[2]) for arm, spec in ARMS.items()}

    # The filter cannot drift from the repository's. headline_cells applies the
    # K floor and the insert-defect drop, which is the leave_3_out basis; if
    # this file's own filter disagreed, every number below would be about a
    # different cell set than the replay's.
    for arm, spec in ARMS.items():
        theirs = {(k, i) for k, i, _s, _k, _a, _b in headline_cells(spec[2])}
        mine = {(c["profile_key"], c["item"])
                for c in on_basis(per_arm[arm], BASES["leave_3_out"])
                if c["k"] >= MIN_K_FOR_DECOMPOSITION}
        if theirs != mine:
            raise RuntimeError(
                f"{arm}: this file's leave-3-out filter disagrees with "
                f"planted_replay.headline_cells on {len(theirs ^ mine)} cells")
        # The budget column this file aggregates must be the SUM of the per-cell
        # estimator's two coefficients, or the aggregation is over something
        # other than decompose_with_residual's output and "the repository's
        # estimator, reused" would be a false claim.
        worst = max((abs(c["model_budget"] - c["model_alpha"] - c["model_beta"])
                     for c in per_arm[arm]), default=0.0)
        if worst > 1e-12:
            raise RuntimeError(
                f"{arm}: model_budget is not model_alpha + model_beta "
                f"(worst {worst:.3e}); this file is not aggregating the "
                "per-cell estimator's output")
        below_k = [c for c in per_arm[arm]
                   if c["k"] < MIN_K_FOR_DECOMPOSITION]
        if below_k:
            raise RuntimeError(
                f"{arm}: {len(below_k)} committed matched cells are below the "
                f"K floor {MIN_K_FOR_DECOMPOSITION}; the matched export was "
                "assumed to be post-floor and is not")

    qset = json.loads(QUESTION_SET.read_text())
    avail = availability(per_arm)
    arms = {}
    for arm in sorted(ARMS):
        log(f"  {arm}: {len(per_arm[arm]):,} matched cells")
        arms[arm] = arm_block(arm, per_arm[arm],
                              json.loads(COMMITTED[arm].read_text()),
                              seed, n_boot)

    out = {
        "_what": ("every reported arm's budget and human-minus-model gap on ONE "
                  "shared item basis, with the arm's own published basis beside "
                  "it, the difference, and whether any figure moves outside its "
                  "own interval"),
        "_prompted_by": (
            "docs/reviews/2026-10-22-external-review.md, Weaknesses 7 ('the "
            "Mistral B headline is on a different item basis (full items) than "
            "the Gemma arms') and Strengthening ('Report Table 3 on one item "
            "basis for all arms with the alternative as a supplementary "
            "column'); confirmed in docs/reviews/2026-10-22-triage.md, W7"),
        "_basis": (
            "a basis is a rule over ITEMS applied to each arm's committed "
            "matched cell set: all_items keeps every item in that set, "
            "leave_3_out drops run_leave3_claims.INSERT_DEFECT_ITEMS. Every "
            "figure is on the MEASURED scale; nothing here is de-attenuated"),
        "_bases": {b: {"drops": list(d),
                       "committed_label": COMMITTED_LABEL[b]}
                   for b, d in BASES.items()},
        "_common_basis_rules": {
            "by_availability": (
                "the intersection of items available to every reported arm. "
                + ("That intersection is the WHOLE item set -- all "
                   f"{len(ARMS)} arms span the identical items and the "
                   "identical stems -- so this rule selects all_items, which "
                   "is Mistral B's printed basis"
                   if avail["items_are_identical_across_arms"]
                   and avail["stems_are_identical_across_arms"] else
                   f"The arms do NOT span identical items: the intersection "
                   f"holds {avail['intersection']['n_items']} items over "
                   f"{avail['intersection']['n_stems']} stems against a union "
                   f"of {avail['union']['n_items']} items, so all_items is a "
                   "per-arm set and this rule's literal reading differs per "
                   "arm; see `availability`")),
            "by_paper_primary": (
                "the basis "
                f"{sum(1 for b in OWN_PUBLISHED.values() if b == 'leave_3_out')} "
                f"of the {len(ARMS)} arms already print, leave_3_out, "
                "which is also the only basis that excludes a known text defect"),
            "_both_reported_because": (
                "the two rules disagree, and choosing one inside this file "
                "would hide the choice. Neither is asserted to be correct"),
            "resolves_to": dict(COMMON_RULES),
        },
        "_units": (
            "n_cells, n_items and n_stems are three different units, carried "
            "separately for every basis and every cell set, and never divided "
            "into one another or compared across units. The bootstrap clusters "
            "on STEMS (rule 4, configs/pilot.yaml analysis.cluster_on)"),
        "_estimator": (
            "no per-cell estimator runs here: decompose_with_residual's alpha "
            "and beta are committed per cell in the matched CSVs, and "
            "run_depth2_snr.py's own _recompute note rebuilds the headline from "
            "that file alone. Aggregation is run_collapse_floor.stem_boot, "
            "unmodified; the reproduction block proves the published figures "
            "come back bit-identical"),
        "_imports_not_reimplementations": [
            "planted_replay.ARMS (the reported-arm registry and each arm's CSV)",
            "planted_replay.headline_cells (asserted against this file's filter)",
            "run_collapse_floor.stem_boot / MDE_MULTIPLIER / N_BOOT",
            "run_leave3_claims.INSERT_DEFECT_ITEMS",
            "run_mixture_baseline.MIN_K_FOR_DECOMPOSITION",
            "idcollapse.inference.split_sample",
            "idcollapse.provenance.bases_for",
        ],
        "_no_raw_rates": (
            "rules 1 and 2 have nothing to bind to here: there is no win rate "
            "and no cosine in this artefact. Every figure is a median budget or "
            "a per-cell paired median difference on the measured scale, each "
            "with a stem-clustered 95 percent percentile CI and an MDE"),
        "_not_de_attenuated": (
            "deliberately. The calibration is fitted per arm, so de-attenuating "
            "would mix a basis change with a calibration change and neither "
            "could be read off the difference. The headline table's "
            "de-attenuated and IV columns are out of this artefact's scope"),
        "_move_rule": MOVE_RULE,
        "_seed": seed,
        "_seed_derivation": (
            "every new statistic: sha256(config_seed : scope : arm : ... ) as a "
            "63-bit integer, the derivation CLAUDE.md fixes for per-record "
            "sampler seeds. The `reproduction` block ALONE uses the literal "
            "offsets config_seed + 13 / 14 / 15 that run_depth2_snr.py passed to "
            "stem_boot for the matched block, because reproducing the committed "
            "lines bit-for-bit requires the stream that wrote them"),
        "_n_boot": n_boot,
        "_committed_n_boot": N_BOOT,
        "_why_not_the_config_n_boot": (
            "configs/pilot.yaml analysis.n_boot is 10000, but every published "
            "matched figure this compares against was written through "
            "stem_boot at its default N_BOOT. Bootstrapping the two sides of a "
            "comparison at different resample counts would charge part of the "
            "interval-width change to the resample count"),
        "_mde": MDE_MULTIPLIER,
        "_clustering": "canonical question stems (rule 4), on each cell set",
        "_artefacts_read": sorted(
            [str(QUESTION_SET), str(CONFIG)]
            + [spec[2] for spec in ARMS.values()]
            + [str(p) for p in COMMITTED.values()]),
        "_run_basis": bases_for(GEN, [spec[0] for spec in ARMS.values()]),
        "_nothing_is_re_decided": (
            "no gate moves, no threshold is chosen, no arm joins or leaves the "
            "reported set. The reported set is read from planted_replay.ARMS "
            "and the move rule is PILOT.md's leave-3-out gate reused"),
        "arms_differ_beyond_item_basis": {
            "_why_this_is_here": (
                "the brief asked for any dimension other than item basis that "
                "makes the comparison unsound, and there are two"),
            "generations_per_cell": bases_for(
                GEN, [spec[0] for spec in ARMS.values()]),
            "_generations_caveat": (
                "the budget is an errors-in-variables statistic whose "
                "attenuation moves with generations per cell, and the "
                f"{len(ARMS)} arms were bought at different depth-1 and depth-2 "
                "run counts. "
                "A shared item basis makes the columns comparable in items. It "
                "does not put them on a common attenuation scale, and no basis "
                "choice can"),
            "cell_sets_differ": {
                "n_cells_per_arm": {a: len(c) for a, c in
                                    sorted(per_arm.items())},
                "n_cells_shared_by_all": avail["intersection"]["n_cells"],
                "n_cells_union": avail["union"]["n_cells"],
                "share_of_union_shared_by_all":
                    avail["share_of_union_cells_shared_by_all"],
                "_reading": (
                    "each arm's cells are what its own gate run produced, so "
                    "the arms differ in cells even on one item basis. "
                    "common_cell_basis reports the comparison in which they "
                    "do not"),
            },
        },
        "item_availability": avail,
        "item_count_labelling": item_count_labelling(
            per_arm, int(qset["n_selected"]), int(qset["n_stems"])),
        "arms": arms,
        "common_cell_basis": common_cells_block(per_arm, seed, n_boot),
    }
    out["verdict"] = verdict(arms, avail)
    return out


def report(doc: dict, log=print) -> None:
    """Print the artefact the way a reader would want to read it."""
    av = doc["item_availability"]
    log("=" * 96)
    log("ONE ITEM BASIS FOR EVERY REPORTED ARM")
    log("=" * 96)
    log(f"items shared by every reported arm: {av['intersection']['n_items']}"
        f"   stems: {av['intersection']['n_stems']}"
        f"   (items identical across arms: "
        f"{av['items_are_identical_across_arms']})")
    for b, c in doc["item_count_labelling"]["per_basis_on_matched_cells"].items():
        log(f"  basis {b:<12} {c['n_items']:>3} items  {c['n_stems']:>3} stems")
    log("")
    for arm, block in doc["arms"].items():
        log(f"{block['_label']}  (printed on: {block['own_published_basis']})")
        for basis, m in block["bases"].items():
            if m is None:
                continue
            mark = "  <- printed" if basis == block["own_published_basis"] else ""
            log(f"  {basis:<12} {m['n_cells']:>5} cells "
                f"{m['n_items']:>3} items {m['n_stems']:>3} stems{mark}")
            for q in QUANTITIES:
                g = m[q]
                log(f"      {q:<24} {g['point']:+.4f} "
                    f"[{g['ci'][0]:+.4f}, {g['ci'][1]:+.4f}]  "
                    f"MDE {g['mde']:.4f}")
        for rule, ch in block["common_minus_own"].items():
            if not ch.get("is_a_change"):
                log(f"  {rule}: already on this basis, no change")
                continue
            log(f"  {rule} -> {ch['shared_basis']}: {ch['verdict']}")
            for q in QUANTITIES:
                v = ch[q]
                log(f"      {q:<24} {v['own_point']:+.4f} -> "
                    f"{v['common_point']:+.4f}  change {v['change']:+.4f}  "
                    f"own MDE {v['own_mde']:.4f}  change MDE "
                    f"{v.get('change_mde_bootstrapped_as_a_change', float('nan')):.4f}"
                    f"  {'OUTSIDE own CI' if v['moves_outside_own_interval'] else 'inside own CI'}")
        rep = block["reproduction"]
        log("  reproduction of the committed matched blocks: "
            + ", ".join(f"{b}={'exact' if v.get('exact') else 'DIFFERS'}"
                        for b, v in rep.items()))
        sh = block["split_half"]
        bad = [f"{b}/{q}" for b, ag in sh["agreement"].items() if ag
               for q, a in ag.items() if not a["agree"]]
        log(f"  split halves ({sh['half_a']['all_items']['n_stems']} and "
            f"{sh['half_b']['all_items']['n_stems']} stems), levels: "
            + ("agree on every quantity and basis" if not bad
               else "DISAGREE on " + ", ".join(bad)))
        cbad = [f"{r}/{q}" for r, per in sh["change_agreement"].items()
                for q, a in per.items()
                if not q.startswith("_") and a is not None and not a["agree"]]
        cnull = [f"{r}/{q}" for r, per in sh["change_agreement"].items()
                 for q, a in per.items()
                 if not q.startswith("_") and a is not None and not a["agree"]
                 and a["agree_as_two_nulls"]]
        log("  split halves, the basis CHANGE: "
            + ("agree" if not cbad else "mutual containment fails on "
               + ", ".join(cbad)
               + (f" -- both halves null and within one MDE of each other on "
                  f"{', '.join(cnull)}" if cnull else "")))
        log("")
    ccb = doc["common_cell_basis"]
    log(f"on the {ccb['n_cells_shared']:,} cells every arm has:")
    for arm, per in ccb["per_arm"].items():
        for basis, m in per.items():
            if m is None:
                continue
            log(f"  {arm:<10} {basis:<12} model "
                f"{m['model_budget']['point']:.4f} "
                f"[{m['model_budget']['ci'][0]:.4f}, "
                f"{m['model_budget']['ci'][1]:.4f}]   gap "
                f"{m['gap_human_minus_model']['point']:+.4f} "
                f"[{m['gap_human_minus_model']['ci'][0]:+.4f}, "
                f"{m['gap_human_minus_model']['ci'][1]:+.4f}]")
    v = doc["verdict"]
    log("")
    log(f"VERDICT: the basis change is {v['basis_change_is']}")
    log(f"  figures moving outside their own interval: "
        f"{v['figures_moving_outside_their_own_interval'] or 'none'}")
    log(f"  split halves agree on the basis change: "
        f"{v['split_halves_agree_on_the_basis_change']}")
    log(f"  split halves agree on every level: "
        f"{v['split_halves_agree_on_every_level']}")
    log(f"    levels failing on BOTH bases (not about the basis): "
        f"{v['split_half_level_disagreements_on_every_basis'] or 'none'}")
    log(f"  a common item basis is forced by availability: "
        f"{v['common_basis_is_a_constraint']}")
    for rule, who in v["arms_whose_printed_basis_is_not_the_shared_basis"].items():
        log(f"  under {rule}, the arms needing a re-base: {who or 'none'}")


def main(argv=None, log=print) -> int:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None,
                    help="write elsewhere; the committed path is the default")
    args = ap.parse_args(argv)
    out = pathlib.Path(args.out or OUT)
    cfg = yaml.safe_load(CONFIG.read_text())
    doc = build(int(cfg["seed"]), N_BOOT, log=log)
    report(doc, log=log)
    # Deterministic in the config seed: every generator in `build` is derived
    # from it, so rebuilding overwrites this file with its own bytes rather than
    # mutating a record. The append-only rule governs the generation JSONL under
    # results/gen, which nothing here writes and nothing here reads.
    out.write_text(json.dumps(doc, indent=1, sort_keys=False) + "\n")
    log(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
