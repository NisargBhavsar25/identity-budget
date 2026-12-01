#!/usr/bin/env python
"""How precisely do we know the two gate statistics ACROSS the generation grid?

Run:  python scripts/run_gate_uncertainty.py --out results/pilot/gate_uncertainty.json

WHAT WAS MISSING. `scripts/run_gate_intervals.py` puts a stem-clustered interval on
both gate statistics at each arm's single COMMITTED basis. `generation_factorial.json`
sweeps the same two statistics over a grid of generation counts and reports a point per
cell with no interval on either, and then derives `cheapest_gate_clearing_cell` from
those points: "R=4,Rp=4" on the primary arm, verdict ESTIMABLE. The paper's prose
instead prices measurability at twenty-four generations. Four clears the pair SNR gate
by +0.063 and the separation gate by +0.003. Nothing in the grid says whether either
margin is larger than the noise in it, so nothing in the grid can tell the two readings
apart. This script measures that.

THE GATE DECISION IS NOT RE-MADE HERE, and this run inherits that stance verbatim from
run_gate_intervals.py's docstring: the purchases were sized and stopped against the
POINT estimate, which is what the 2026-09-25 pre-registration specified, so re-deciding
them against an interval nobody pre-registered would be choosing a decision rule after
seeing the outcome. These intervals are a DISCLOSURE ABOUT PRECISION. Nothing is added
to or removed from the reported set, and `cheapest_gate_clearing_cell` keeps its
pre-registered meaning -- cheapest cell whose POINTS clear. What is added is a field
saying whether that cell's intervals clear too, which is the claim the prose turns on.

THE MACHINERY IS REUSED, NOT REIMPLEMENTED. `_stem_boot_pooled` is imported from
run_gate_intervals; the per-cell pair SNR arithmetic mirrors `run_depth2_snr.snr`'s own
loop and is asserted against it; the separation replay calls the same
`run_estimability.plant` with the same `n_draws` and the same config seed that both
run_gate_intervals and run_generation_factorial.separation_at use. A bootstrap that
differed in the fourth decimal would make the comparison with the committed values
uninterpretable, so the committed column is RECONCILED against both artefacts rather
than assumed to agree: its points against generation_factorial.json and its two
intervals against gate_intervals.json, to 1e-12.

THE SEPARATION IS A DIFFERENCE OF TWO LEGS AND IS BOOTSTRAPPED AS ONE. Each grid cell
carries `beta_0` and `beta_minus_half`, each with its own stem-clustered SE, and the
difference of their points is the gate statistic. Quadrature on those two SEs assumes
the legs are independent; they are not, because both legs replay THE SAME cells with
the same planted tracers and differ only in the planted beta. So the stems are resampled
ONCE per replicate and both legs are recomputed on that one resample, exactly as
run_gate_intervals.py does it. The correlation that buys is reported per cell beside
the quadrature figure it replaces -- and at the four-generation cell the quadrature
figure turns out to be the OPTIMISTIC one, so correcting it does not rescue the margin.

MINIMUM DETECTABLE EFFECT, rule 7. "The margin is not established" is a null, so every
statistic carries MDE = 2.80 * SE on the same multiplier run_collapse_floor.py uses.

CLUSTERING, rule 4. On canonical question stems. `configs/pilot.yaml` sets
`questions.max_per_stem: 1`, so on this instrument a stem is an item: 30 clusters for
the pair SNR and 24 for the separation, which is the resolution every interval here has.

Append-only: writes to --out, never mutates an existing artefact.
"""
from __future__ import annotations

import argparse
import ast
import json
import pathlib
import sys

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from run_collapse_floor import MDE_MULTIPLIER
from run_depth2_snr import (ARMS, PAIR_SNR_GATE, QUESTION_SET, SEPARATION_GATE,
                            means_and_vars, snr, stem_map)
from run_endpoints import build
from run_estimability import MIN_CELLS, plant, shrink_factors, zero_signal_singles
from run_gate_intervals import _stem_boot_pooled, label
from run_generation_factorial import (MIN_K_FOR_DECOMPOSITION, N_DRAWS,
                                      observed_rows, prefix, snr_inputs)
from run_mixture_baseline import CONFIG

from idcollapse.provenance import bases_for

GEN = pathlib.Path("results/gen")
FACTORIAL = pathlib.Path("results/pilot/generation_factorial.json")
TABLES_SRC = pathlib.Path("scripts/build_paper_tables.py")
DEFAULT_OUT = pathlib.Path("results/pilot/gate_uncertainty.json")
# The committed-basis artefact this run reconciles its top column against. Both
# intervals there were computed by run_gate_intervals.py on the same arm.
COMMITTED_INTERVALS = {"gemma_c": "results/pilot/gate_intervals.json"}
N_BOOT = 10_000
# run_gate_intervals.py's offsets, reused rather than chosen: the committed column
# must reproduce that artefact bit for bit, and it cannot if the stream differs.
# Applied at EVERY column, which is run_generation_factorial's own documented
# stance -- common random numbers, so a difference between columns is the run
# count and not the draw.
SEED_OFFSET_PAIR_SNR = 101
SEED_OFFSET_SEPARATION = 102
RECONCILE_TOL = 1e-12


# ---------------------------------------------------------------- pure parts
#
# Everything to `main()` is a function of its arguments. tests/test_gate_uncertainty.py
# drives each on input whose answer is known by construction.

def read_grid_columns(src: pathlib.Path = TABLES_SRC):
    """`GRID_COLUMNS` as the paper's table reads it. Imported, else parsed.

    The column list is NOT restated here. It is the paper's, and a second copy is
    how this artefact would come to put intervals on cells the table does not
    print. The import is tried first; if `build_paper_tables` cannot be imported
    at all -- it pulls in build_paper_numbers, which reads the committed results
    -- the literal is lifted from the source with `ast`, which is still the one
    definition. Which path was taken is recorded in the artefact, because an
    interval against the wrong column would otherwise be silent.
    """
    try:
        from build_paper_tables import GENERATION_ARM, GRID_COLUMNS
        return [tuple(c) for c in GRID_COLUMNS], GENERATION_ARM, "imported"
    except Exception as exc:                                  # pragma: no cover
        tree = ast.parse(src.read_text())
        found: dict = {}
        for node in tree.body:
            if not isinstance(node, ast.Assign):
                continue
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id in ("GRID_COLUMNS",
                                                        "GENERATION_ARM"):
                    found[t.id] = ast.literal_eval(node.value)
        if "GRID_COLUMNS" not in found or "GENERATION_ARM" not in found:
            raise RuntimeError(
                f"neither import nor parse recovered GRID_COLUMNS/GENERATION_ARM "
                f"from {src}: {exc}") from exc
        return ([tuple(c) for c in found["GRID_COLUMNS"]],
                found["GENERATION_ARM"], f"parsed ({type(exc).__name__})")


def resolve_columns(raw, rp_committed: int):
    """GRID_COLUMNS' `None` depth-2 slot filled with the arm's committed count.

    build_paper_tables.generation_table does exactly this -- `(r, rp if p is None
    else p)` with `rp = arm["_run_basis"]["depth2"]` -- so the keys here are the
    keys the table prints and not a parallel set that happens to coincide.
    """
    cols = [(int(r), int(rp_committed if p is None else p)) for r, p in raw]
    return cols, [f"R={r},Rp={p}" for r, p in cols]


def pair_snr_cells_at(pair_in: dict, pop_in: dict):
    """Per-cell (key, corrected signal, noise variance) for the pooled pair SNR.

    `run_depth2_snr.snr`'s loop, kept per cell so the cells can be resampled.
    Both inputs are `run_generation_factorial.snr_inputs` tables, which is what
    makes this the factorial's statistic and not a near relative of it: the mean
    is restricted to the generations the column is about, the variance comes from
    every run the cell has, and the run count in the denominator is the column's.

    `snr` floors only the POOLED mean signal, never a cell, so the per-cell value
    is returned signed -- a third of them are negative at four generations and
    flooring them one by one would be a different and larger statistic.
    """
    keys, sig, noi = [], [], []
    for (pkey, item), (g, vg, rg) in pair_in.items():
        if item not in pop_in:
            continue
        pm, vp, rp = pop_in[item]
        if len(g) != len(pm):
            continue
        s = g - pm
        v = float((vg / rg).sum() + (vp / rp).sum())
        sig.append(float(s @ s) - v)
        noi.append(v)
        keys.append((pkey, item))
    return keys, sig, noi


def pooled_snr_point(sig, noi) -> float:
    """sqrt(max(mean signal, 0)) / sqrt(mean noise). `snr`'s floor, verbatim."""
    sig, noi = np.asarray(sig, float), np.asarray(noi, float)
    if sig.size == 0:
        return float("nan")
    return float(np.sqrt(max(float(sig.mean()), 0.0))
                 / np.sqrt(float(noi.mean())))


def stem_resamples(stems, rng, n_boot: int):
    """The cluster bootstrap's index sets: stems drawn with replacement.

    Factored out so the resample is an OBJECT. The separation needs one resample
    shared by two legs, and a function that draws its own inside each leg cannot
    be shown to have shared it; this one can be recorded and injected, which is
    what tests/test_gate_uncertainty.py does.
    """
    s = np.asarray(stems)
    uniq = np.unique(s)
    idx = {c: np.flatnonzero(s == c) for c in uniq}
    return uniq, [np.concatenate([idx[c] for c in
                                  rng.choice(uniq, size=len(uniq), replace=True)])
                  for _ in range(n_boot)]


def pooled_floor_rate(stems, sig, rng, n_boot: int) -> dict:
    """How often the pooled signal mean hits `snr`'s floor across the resamples.

    Requirement, and not decoration. The pair SNR statistic is
    sqrt(max(mean signal, 0)) / sqrt(mean noise), and that `max` is a boundary: if
    a material share of resamples land on it, the bootstrap distribution has an
    atom at zero, the percentile interval's lower end is a boundary value rather
    than a quantile of a smooth distribution, and the SE is a mixture whose units
    are not those of the statistic. At a cell where that happens the interval must
    not be reported as though it were an ordinary one. The rng is consumed exactly
    as `_stem_boot_pooled` consumes it, so this counts THAT interval's own draws.
    """
    _uniq, sel = stem_resamples(stems, rng, n_boot)
    sig = np.asarray(sig, float)
    hits = int(sum(1 for s in sel if float(sig[s].mean()) <= 0.0))
    return {"floor_hits": hits, "floor_rate": hits / n_boot if n_boot else 0.0,
            "interval_well_defined": bool(hits == 0),
            "_floor": ("sqrt(max(mean signal, 0)) / sqrt(mean noise): a resample "
                       "on the floor contributes a boundary value, not a draw "
                       "from a smooth distribution")}


def paired_leg_boot(stems, leg_a, leg_b, rng=None, n_boot: int = N_BOOT,
                    resamples=None, record: list | None = None) -> dict:
    """Interval on (leg_b - leg_a) with ONE stem resample shared by both legs.

    `leg_a` and `leg_b` are the two planted conditions' per-cell oppositions, on
    the SAME cells in the same order, already paired on (profile_key, item). The
    stems are drawn once per replicate and both legs are averaged over that one
    index set, so the legs' correlation is carried rather than assumed away. The
    difference-of-means and the mean-of-differences are the same number on a
    shared resample, by linearity; computing both legs anyway is what lets the
    correlation be measured and reported.

    `resamples` injects a recorded index list in place of drawing one, and
    `record` collects, per replicate, the single index set both legs saw. Those
    two arguments exist for the test: "the legs share the resample" is a property
    of this function, so it is checked by driving it, not asserted in a comment.

    A single cluster is REFUSED rather than reported. With one stem every resample
    is the same multiset, every replicate returns the same number, and the
    percentile interval collapses to a zero-width interval around the point --
    which reads as infinite precision and is in fact no information at all.
    """
    stems = np.asarray(stems)
    a = np.asarray(leg_a, float)
    b = np.asarray(leg_b, float)
    if not (a.shape == b.shape == stems.shape):
        raise ValueError(f"legs and stems must align: {a.shape}, {b.shape}, "
                         f"{stems.shape}")
    uniq = np.unique(stems)
    if len(uniq) < 2:
        return {"point": float((b - a).mean()) if a.size else float("nan"),
                "ci": None, "se": None, "mde": None,
                "n_cells_paired": int(a.size), "n_stems": int(len(uniq)),
                "degenerate_single_cluster": True,
                "_why": ("a cluster bootstrap on one cluster resamples the same "
                         "multiset every replicate, so its percentile interval "
                         "has zero width by construction and is not a "
                         "measurement of anything")}
    if resamples is None:
        if rng is None:
            raise ValueError("pass rng or resamples")
        _u, resamples = stem_resamples(stems, rng, n_boot)
    boot_a, boot_b, boot_d = [], [], []
    for sel in resamples:
        sel = np.asarray(sel)
        ma, mb = float(a[sel].mean()), float(b[sel].mean())
        boot_a.append(ma)
        boot_b.append(mb)
        boot_d.append(float((b - a)[sel].mean()))
        if record is not None:
            record.append({"sel": sel, "leg_a": ma, "leg_b": mb})
    boot_a = np.asarray(boot_a)
    boot_b = np.asarray(boot_b)
    boot_d = np.asarray(boot_d)
    lo, hi = np.percentile(boot_d, [2.5, 97.5])
    se = float(np.std(boot_d, ddof=1))
    se_a, se_b = float(np.std(boot_a, ddof=1)), float(np.std(boot_b, ddof=1))
    corr = (float(np.corrcoef(boot_a, boot_b)[0, 1])
            if se_a > 0 and se_b > 0 else None)
    indep = float(np.hypot(se_a, se_b))
    return {"point": float((b - a).mean()), "ci": [float(lo), float(hi)],
            "se": se, "mde": MDE_MULTIPLIER * se,
            "n_cells_paired": int(a.size), "n_stems": int(len(uniq)),
            "n_boot": len(boot_d), "degenerate_single_cluster": False,
            "legs": {"beta_0": {"point": float(a.mean()), "se": se_a},
                     "beta_minus_half": {"point": float(b.mean()), "se": se_b}},
            "correlation_between_legs": corr,
            "se_if_legs_independent": indep,
            "se_naive_over_se_paired": (indep / se) if se > 0 else None,
            "_quadrature_is_optimistic": bool(se > indep),
            "_why_paired": ("both legs replay the same cells and differ only in "
                            "the planted beta, so quadrature on their separate "
                            "SEs prices a correlation that is there; this SE is "
                            "the difference bootstrapped whole")}


def gate_row(point: float, ci, gate: float, se=None) -> dict:
    """Margin against a gate, and whether the WHOLE interval is on one side.

    `interval_wholly_one_side` is the field the paper's claim turns on: a point
    that clears by +0.003 and an interval that straddles the threshold are not
    the same finding, and only the boolean distinguishes them. A missing interval
    gives None, never False -- "not established" and "not measured" are different
    states and collapsing them would read as a result.
    """
    margin = float(point) - float(gate)
    out = {"gate": float(gate), "point": float(point), "margin": margin,
           "ci": None if ci is None else [float(ci[0]), float(ci[1])],
           "se": None if se is None else float(se),
           "mde": None if se is None else MDE_MULTIPLIER * float(se),
           "margin_over_se": (abs(margin) / float(se)
                              if se not in (None, 0) else None)}
    if ci is None:
        out.update({"label": None, "interval_wholly_one_side": None,
                    "side": None, "margin_established": None,
                    "_why": "no interval was computed at this cell"})
        return out
    lab = label([float(ci[0]), float(ci[1])], float(gate))
    out.update({"label": lab,
                "interval_wholly_one_side": bool(lab != "BORDERLINE"),
                "side": {"CLEARS": "above", "FAILS": "below"}.get(lab),
                "margin_established": bool(lab != "BORDERLINE")})
    return out


def cheapest_established(columns: dict) -> dict:
    """Cheapest column whose BOTH gate intervals sit wholly above their gates.

    Cheapest by R + Rp, the same cost ordering `cheapest_clearing` uses, so this
    is comparable with `cheapest_gate_clearing_cell` and not a second ranking.
    """
    ok = []
    for tag, c in columns.items():
        rows = (c.get("pair_snr") or {}), (c.get("separation") or {})
        if all(r.get("side") == "above" for r in rows):
            ok.append((c["r_depth01"] + c["r_depth2"], tag))
    return {"cell": min(ok)[1] if ok else None,
            "_rule": ("cheapest cell, by R + Rp, where BOTH gate intervals lie "
                      "wholly above their gates"),
            "_not_a_new_gate": ("reported beside cheapest_gate_clearing_cell, "
                                "which keeps its pre-registered meaning: "
                                "cheapest cell whose POINTS clear")}


# ------------------------------------------------------------- the machinery

def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=sorted(ARMS), default=None,
                    help="default: build_paper_tables.GENERATION_ARM")
    ap.add_argument("--out", default=None,
                    help="results are append-only; this path must not exist")
    ap.add_argument("--n-boot", type=int, default=N_BOOT)
    args = ap.parse_args()

    out_path = pathlib.Path(args.out or DEFAULT_OUT)
    if out_path.exists():
        print(f"REFUSING to overwrite {out_path} (results are append-only). "
              f"Pass --out to write elsewhere.", file=sys.stderr)
        return 1

    raw_cols, table_arm, how = read_grid_columns()
    arm_key = args.arm or table_arm
    slug, arm_label, _d = ARMS[arm_key]

    cfg = yaml.safe_load(CONFIG.read_text())
    seed = int(cfg["seed"])
    gate_cos = float(cfg["analysis"]["collinearity_gate"])
    qs = json.loads(QUESTION_SET.read_text())
    k_of = {e["var"]: e["k"] for e in qs["items"]}
    stem_of = stem_map()

    fac = json.loads(FACTORIAL.read_text())
    if arm_key not in fac["arms"]:
        print(f"{FACTORIAL} holds no arm {arm_key!r}", file=sys.stderr)
        return 1
    farm = fac["arms"][arm_key]
    cols, keys = resolve_columns(raw_cols, int(farm["_run_basis"]["depth2"]))
    absent = [k for k in keys if k not in farm["grid"]]
    if absent:
        print(f"{FACTORIAL} holds no {absent} for {arm_key}: an interval would "
              f"name a cell that was never computed", file=sys.stderr)
        return 1

    print("=" * 100)
    print(f"GATE UNCERTAINTY ACROSS THE GENERATION GRID -- {arm_label} ({slug})")
    print(f"  columns: GRID_COLUMNS from {TABLES_SRC} ({how}) -> "
          f"{', '.join(keys)}")
    print(f"  pair SNR gate {PAIR_SNR_GATE}   separation gate "
          f"{SEPARATION_GATE}   MDE multiplier {MDE_MULTIPLIER}")
    print("  DISCLOSURE, NOT A NEW GATE: the purchases were sized against the "
          "point estimate")
    print("=" * 100)

    # ---- the fixed, full-data objects every column reuses -----------------
    mv = means_and_vars(slug)
    pop_full = {i: v for (_k, i), v in mv[0].items()}
    d2_full = mv[2]
    _a, _b, _c, pool1 = build(slug, noise_depths=(1,))
    _a, _b, _c, pool2 = build(slug, noise_depths=(2,))
    shrink = shrink_factors().get(slug, {})
    zero = zero_signal_singles(slug)
    pop_f, sing_f, pairs_f, _n = build(slug)
    rows_full = observed_rows(pop_f, sing_f, pairs_f, k_of, stem_of, gate_cos)

    def has_signal(r):
        a, b = r["profile_key"].split("|")
        return not (zero.get((a, r["item"]), False)
                    or zero.get((b, r["item"]), False))

    kept_full = [r for r in rows_full
                 if r["k"] >= MIN_K_FOR_DECOMPOSITION and has_signal(r)]
    if len(kept_full) < MIN_CELLS:
        print(f"only {len(kept_full)} planted cells; below MIN_CELLS "
              f"({MIN_CELLS})", file=sys.stderr)
        return 1
    print(f"\n  planted-truth cell set: {len(kept_full):,} cells, held FIXED "
          f"across columns (the replay scales noise, never the truth)")

    columns: dict = {}
    for (r, rp), tag in zip(cols, keys, strict=True):
        want = farm["grid"][tag]
        pop, _sing, pairs, _nz = build(slug, tracer_runs=prefix(r),
                                       pair_runs=prefix(rp))

        # ---- pooled pair SNR, bootstrapped over stem clusters ------------
        pair_in = snr_inputs(pairs, d2_full, rp)
        pop_in = snr_inputs(pop, pop_full, r)
        pkeys, sig, noi = pair_snr_cells_at(pair_in, pop_in)
        point = pooled_snr_point(sig, noi)
        # Two reconciliations, both fatal. The per-cell decomposition must pool
        # back to run_depth2_snr.snr's own return on the same inputs, and that in
        # turn must be the number the factorial committed for this cell. Either
        # failing means this script is bootstrapping a statistic that is not the
        # one the paper reports.
        ref = snr(pair_in, pop_in)
        want_snr = float(want["pair_snr"]["snr"])
        for name, got in (("run_depth2_snr.snr", float(ref["snr"])),
                          (f"{FACTORIAL}[{tag}]", want_snr)):
            if not abs(point - got) < RECONCILE_TOL:
                print(f"\n  REFUSING to report {tag}: pooled pair SNR "
                      f"{point!r} does not reproduce {name} {got!r}",
                      file=sys.stderr)
                return 1
        if int(ref["n_cells"]) != int(want["pair_snr"]["n_cells"]):
            print(f"\n  REFUSING to report {tag}: {ref['n_cells']} cells "
                  f"against the committed {want['pair_snr']['n_cells']}",
                  file=sys.stderr)
            return 1
        stems = [stem_of.get(i, i) for _p, i in pkeys]
        b_snr = _stem_boot_pooled(stems, sig, noi,
                                  np.random.default_rng(seed + SEED_OFFSET_PAIR_SNR),
                                  args.n_boot)
        floor = pooled_floor_rate(
            stems, sig, np.random.default_rng(seed + SEED_OFFSET_PAIR_SNR),
            args.n_boot)
        snr_row = gate_row(point, b_snr["ci"], PAIR_SNR_GATE, b_snr["se"])
        snr_row.update({"committed_point": want_snr, "agrees_with_committed": True,
                        "n_cells": int(ref["n_cells"]),
                        "n_stems": b_snr["n_stems"], "n_boot": b_snr["n_boot"],
                        "frac_cells_negative_signal":
                            float(want["pair_snr"]["frac_negative"]),
                        **floor,
                        "_basis": (f"measured at R={r} depth-0/1 and Rp={rp} "
                                   f"depth-2 generations; pooled over "
                                   f"{ref['n_cells']} pair cells, clustered on "
                                   f"{b_snr['n_stems']} question stems")})
        if not floor["interval_well_defined"]:
            snr_row["label"] = None
            snr_row["interval_wholly_one_side"] = None
            snr_row["side"] = None
            snr_row["margin_established"] = None
            snr_row["_withheld"] = (
                f"{floor['floor_hits']} of {args.n_boot} resamples land on the "
                f"statistic's floor at zero, so this percentile interval is not "
                f"a quantile of a smooth distribution and no side-of-gate claim "
                f"is made from it. What is defensible at this cell is the point "
                f"estimate and the floor rate, both reported.")

        # ---- separation, both legs on ONE stem resample ------------------
        scaled2 = {k: np.asarray(v, float) / np.sqrt(rp)
                   for k, v in pool2.items()}
        per = {}
        for beta in (0.0, -0.5):
            per[beta] = plant(kept_full, pool1, scaled2,
                              np.random.default_rng(seed), gate_cos, beta,
                              "observed", shrink, n_draws=N_DRAWS,
                              tracer_runs=r)
        by = {beta: {(x["profile_key"], x["item"]): x for x in p}
              for beta, p in per.items()}
        shared = sorted(set(by[0.0]) & set(by[-0.5]))
        dropped = {str(beta): len(by[beta]) - len(shared) for beta in by}
        sep_stems = [by[0.0][c]["stem"] for c in shared]
        leg_a = [by[0.0][c]["opp"] for c in shared]
        leg_b = [by[-0.5][c]["opp"] for c in shared]
        sep = paired_leg_boot(sep_stems, leg_a, leg_b,
                              np.random.default_rng(seed + SEED_OFFSET_SEPARATION),
                              args.n_boot)
        want_sep = float(want["separation"]["separation"])
        if not abs(sep["point"] - want_sep) < RECONCILE_TOL:
            print(f"\n  REFUSING to report {tag}: separation {sep['point']!r} "
                  f"does not reproduce {FACTORIAL}'s {want_sep!r}",
                  file=sys.stderr)
            return 1
        sep_row = gate_row(sep["point"], sep["ci"], SEPARATION_GATE, sep["se"])
        sep_row.update({
            "committed_point": want_sep, "agrees_with_committed": True,
            "n_cells_paired": sep["n_cells_paired"], "n_stems": sep["n_stems"],
            "n_boot": sep["n_boot"], "n_dropped_unpaired": dropped,
            "legs": {
                leg: {"point": sep["legs"][leg]["point"],
                      "se_on_shared_resample": sep["legs"][leg]["se"],
                      "committed_point": float(want["separation"][leg]["point"]),
                      "committed_se_own_bootstrap":
                          float(want["separation"][leg]["se"])}
                for leg in ("beta_0", "beta_minus_half")},
            "correlation_between_legs": sep["correlation_between_legs"],
            "se_paired": sep["se"],
            "se_if_legs_independent": sep["se_if_legs_independent"],
            "se_quadrature_of_committed_leg_ses": float(np.hypot(
                float(want["separation"]["beta_0"]["se"]),
                float(want["separation"]["beta_minus_half"]["se"]))),
            "quadrature_is_optimistic": sep["_quadrature_is_optimistic"],
            "_pairing": ("per cell on (profile_key, item); the stems are "
                         "resampled ONCE per replicate and both planted "
                         "conditions are recomputed on that one resample, so "
                         "their correlation is carried"),
            "_basis": (f"replayed at R={r} tracer runs and Rp={rp} depth-2 "
                       f"runs on the fixed planted cell set; "
                       f"{sep['n_cells_paired']} paired cells, clustered on "
                       f"{sep['n_stems']} question stems")})

        columns[tag] = {
            "r_depth01": r, "r_depth2": rp,
            "total_generations_per_profile": r + rp,
            "committed_gate_verdict": want["gate_verdict"],
            "pair_snr": snr_row, "separation": sep_row,
            "both_intervals_clear": bool(
                snr_row.get("side") == "above"
                and sep_row.get("side") == "above"),
            "gate_decision_established": bool(
                snr_row.get("interval_wholly_one_side")
                and sep_row.get("interval_wholly_one_side")),
        }
        print(f"\n  {tag}   (committed verdict {want['gate_verdict']})")
        print(f"    pair SNR   {point:.4f} "
              f"[{b_snr['ci'][0]:.4f}, {b_snr['ci'][1]:.4f}]  margin "
              f"{snr_row['margin']:+.4f}  SE {b_snr['se']:.4f}  MDE "
              f"{MDE_MULTIPLIER * b_snr['se']:.4f}  -> "
              f"{snr_row['label'] or 'WITHHELD'}  (floor hits "
              f"{floor['floor_hits']}/{args.n_boot})")
        print(f"    separation {sep['point']:+.4f} "
              f"[{sep['ci'][0]:+.4f}, {sep['ci'][1]:+.4f}]  margin "
              f"{sep_row['margin']:+.4f}  SE {sep['se']:.4f}  MDE "
              f"{MDE_MULTIPLIER * sep['se']:.4f}  -> {sep_row['label']}")
        print(f"      legs r={sep['correlation_between_legs']:+.4f}; paired SE "
              f"{sep['se']:.6f} against quadrature "
              f"{sep['se_if_legs_independent']:.6f} -- quadrature is "
              f"{'OPTIMISTIC' if sep['_quadrature_is_optimistic'] else 'conservative'}")
        print(f"    GATE DECISION AT THIS CELL: "
              f"{'ESTABLISHED' if columns[tag]['gate_decision_established'] else 'INSIDE THE NOISE'}")

    # ---- reconcile the committed column against gate_intervals.json -------
    #
    # The top column IS this arm's committed basis -- tests/test_paper_tables.py
    # pins that -- so gate_intervals.json already holds both of its intervals.
    # Reproducing them is a free correctness check on the code above and it is
    # taken rather than skipped: a bootstrap that differed in the fourth decimal
    # would make every cheaper column's comparison with the committed values
    # uninterpretable.
    top = keys[-1]
    check = {"_top_column": top,
             "_top_of_grid_is_committed_basis":
                 bool(farm.get("_top_of_grid_is_committed_basis")),
             "_against": COMMITTED_INTERVALS.get(arm_key)}
    src = COMMITTED_INTERVALS.get(arm_key)
    if src and pathlib.Path(src).exists() and farm.get(
            "_top_of_grid_is_committed_basis"):
        gi = json.loads(pathlib.Path(src).read_text())
        mine = columns[top]
        for name, got, ref_doc in (
                ("pair_snr", mine["pair_snr"], gi["pair_snr"]),
                ("separation", mine["separation"], gi["separation"])):
            deltas = {
                "point": abs(got["point"] - float(ref_doc["point"])),
                "ci_lo": abs(got["ci"][0] - float(ref_doc["ci"][0])),
                "ci_hi": abs(got["ci"][1] - float(ref_doc["ci"][1])),
                "se": abs(got["se"] - float(ref_doc["se"])),
            }
            check[name] = {
                "committed": {"point": float(ref_doc["point"]),
                              "ci": [float(ref_doc["ci"][0]),
                                     float(ref_doc["ci"][1])],
                              "se": float(ref_doc["se"]),
                              "label": ref_doc["label"]},
                "reproduced": {"point": got["point"], "ci": got["ci"],
                               "se": got["se"], "label": got["label"]},
                "max_abs_delta": max(deltas.values()),
                "deltas": deltas,
                "reproduces": bool(max(deltas.values()) < RECONCILE_TOL),
                "label_agrees": bool(got["label"] == ref_doc["label"]),
            }
        check["reproduces_committed_intervals"] = bool(
            check["pair_snr"]["reproduces"] and check["separation"]["reproduces"]
            and check["pair_snr"]["label_agrees"]
            and check["separation"]["label_agrees"])
    else:
        check["reproduces_committed_intervals"] = None
        check["_why"] = (
            f"no committed-interval artefact for {arm_key}, or its top grid "
            f"column is not the committed basis "
            f"({farm.get('_top_of_grid_is_committed_basis')!r}); the free "
            f"correctness check is unavailable and is reported as absent "
            f"rather than as passed")
    print("\n" + "-" * 100)
    print(f"  RECONCILIATION of column {top} against {src}: "
          f"{check['reproduces_committed_intervals']}")
    for name in ("pair_snr", "separation"):
        if name in check:
            print(f"    {name:<11} max |delta| "
                  f"{check[name]['max_abs_delta']:.3e}   label "
                  f"{check[name]['reproduced']['label']} against committed "
                  f"{check[name]['committed']['label']}")
    if check["reproduces_committed_intervals"] is False:
        print("\n  DISAGREEMENT: this script does not reproduce the committed "
              "intervals at the basis they were computed on. That is a defect, "
              "not a reading, and the cheaper columns cannot be compared with "
              "the committed values until it is resolved.", file=sys.stderr)

    cheapest = cheapest_established(columns)
    committed_cheapest = farm.get("cheapest_gate_clearing_cell")
    mde_summary = {
        tag: {"pair_snr": c["pair_snr"]["mde"],
              "separation": c["separation"]["mde"],
              "pair_snr_margin": c["pair_snr"]["margin"],
              "separation_margin": c["separation"]["margin"],
              "pair_snr_margin_over_mde":
                  (c["pair_snr"]["margin"] / c["pair_snr"]["mde"]
                   if c["pair_snr"]["mde"] else None),
              "separation_margin_over_mde":
                  (c["separation"]["margin"] / c["separation"]["mde"]
                   if c["separation"]["mde"] else None)}
        for tag, c in columns.items()}

    out = {
        "_what": ("stem-clustered intervals on BOTH gate statistics at each of "
                  "the four generation-grid columns the paper's table prints, "
                  "with the margin against each gate and whether the whole "
                  "interval lies on one side of it"),
        "_prompted_by": (
            "generation_factorial.json derives cheapest_gate_clearing_cell from "
            "POINT estimates and names R=4,Rp=4 ESTIMABLE on this arm, clearing "
            "the pair SNR gate by +0.063 and the separation gate by +0.003, "
            "while the paper's prose prices measurability at twenty-four "
            "generations. Neither reading is checkable without an interval"),
        "_not_a_new_gate": (
            "inherited verbatim from scripts/run_gate_intervals.py: the "
            "purchases were sized and stopped against the POINT estimate, as "
            "pre-registered on 2026-09-25, so re-deciding them against an "
            "interval nobody pre-registered would be choosing a decision rule "
            "after seeing the outcome. These intervals DISCLOSE PRECISION. "
            "cheapest_gate_clearing_cell keeps its pre-registered meaning and "
            "no cell is added to or removed from anything because of this file"),
        "_preregistration": {
            "inherits": ("docs/PILOT.md, 'intervals on the gate statistics' "
                         "(2026-10-06), via scripts/run_gate_intervals.py -- "
                         "the same two statistics, the same bootstrap, the same "
                         "disclosure-not-decision stance, evaluated at three "
                         "cheaper generation counts as well as the committed one"),
            "new_entry": None,
            "_note": ("no new threshold and no new decision rule is introduced "
                      "here, which is why this run does not need one: it "
                      "re-decides nothing. The pre-registered gates "
                      "(1.5 and 0.10) and the pre-registered MDE multiplier "
                      "(2.80) are imported from the code that owns them")},
        "_arm": slug, "_arm_label": arm_label, "_arm_key": arm_key,
        "_grid_artefact": str(FACTORIAL),
        "_column_source": {
            "module": str(TABLES_SRC), "symbol": "GRID_COLUMNS", "how": how,
            "raw": [list(c) for c in raw_cols],
            "resolved": [list(c) for c in cols], "keys": keys,
            "generation_arm_symbol": table_arm,
            "_rp_none_resolution": (
                f"GRID_COLUMNS' None depth-2 slot is filled with this arm's "
                f"committed depth-2 count ({farm['_run_basis']['depth2']}) "
                f"from generation_factorial's _run_basis, exactly as "
                f"build_paper_tables.generation_table fills it")},
        "_run_basis": bases_for(GEN, [slug]),
        "_seed": seed,
        "_seed_offsets": {"pair_snr": SEED_OFFSET_PAIR_SNR,
                          "separation": SEED_OFFSET_SEPARATION,
                          "plant": 0,
                          "_why": ("run_gate_intervals.py's own offsets, so the "
                                   "committed column reproduces that artefact "
                                   "bit for bit. Applied unchanged at every "
                                   "column -- common random numbers, which is "
                                   "run_generation_factorial's documented "
                                   "stance: a difference between columns is the "
                                   "run count, not the draw")},
        "_n_boot": args.n_boot, "_n_draws": N_DRAWS,
        "_mde_multiplier": MDE_MULTIPLIER,
        "_gates": {"pair_snr": PAIR_SNR_GATE, "separation": SEPARATION_GATE},
        "_clustering": {
            "unit": "canonical question stem (rule 4)",
            "n_stems_pair_snr": columns[keys[0]]["pair_snr"]["n_stems"],
            "n_stems_separation": columns[keys[0]]["separation"]["n_stems"],
            "_note": ("configs/pilot.yaml sets questions.max_per_stem: 1, so on "
                      "this instrument a stem IS an item. The separation has "
                      "fewer clusters than the pair SNR because its cell set is "
                      "filtered to K>=4 with signal on both singles")},
        "_method": {
            "pair_snr": ("per-cell corrected signal and noise from "
                         "run_depth2_snr.snr's own loop, pooled as "
                         "sqrt(max(mean signal, 0))/sqrt(mean noise) and "
                         "bootstrapped whole by run_gate_intervals."
                         "_stem_boot_pooled -- a ratio of two separately "
                         "bootstrapped intervals would be a different quantity"),
            "separation": ("the two planted conditions paired per cell on "
                           "(profile_key, item), stems resampled ONCE per "
                           "replicate and both legs recomputed on that one "
                           "resample, so the legs' correlation is carried "
                           "rather than assumed away"),
            "measured_vs_replayed": ("the pair SNR is MEASURED at each column's "
                                     "run counts; the separation is REPLAYED on "
                                     "a fixed planted cell set with only the "
                                     "injected noise scaled, per "
                                     "run_generation_factorial's split")},
        "columns": columns,
        "committed_basis_check": check,
        "minimum_detectable_effect": {
            "_rule": (f"MDE = {MDE_MULTIPLIER} * SE, the multiplier "
                      f"run_collapse_floor.py uses (rule 7). Read against the "
                      f"margin: a margin far below the MDE is a cell at which "
                      f"this design could not have established the gate "
                      f"decision either way"),
            "by_column": mde_summary},
        "cheapest_cell_with_both_intervals_clearing": cheapest,
        "committed_cheapest_gate_clearing_cell": committed_cheapest,
        "_committed_cheapest_is_established": (
            columns[committed_cheapest]["gate_decision_established"]
            if committed_cheapest in columns else None),
    }

    print("\n" + "=" * 100)
    print(f"  cheapest_gate_clearing_cell (points, pre-registered): "
          f"{committed_cheapest}")
    print(f"  cheapest cell with BOTH intervals wholly above their gates: "
          f"{cheapest['cell']}")
    if committed_cheapest in columns:
        print(f"  the gate decision at {committed_cheapest} is "
              f"{'ESTABLISHED' if columns[committed_cheapest]['gate_decision_established'] else 'INSIDE THE NOISE'}")
    print("=" * 100)

    if out_path.exists():
        print(f"\n  REFUSING to overwrite {out_path} -- results are append-only",
              file=sys.stderr)
        return 1
    out_path.write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"\nwrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
