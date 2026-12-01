#!/usr/bin/env python
"""Does his prompt change what the models do? The pre-registered reading.

Run:  python scripts/run_prompt_fidelity.py       (no tokens, reads JSONL)

WHAT THIS ANSWERS, and what it was written before seeing

Pre-registered in PILOT.md under "PROMPT FIDELITY" (2026-09-23) and amended
under "AMENDED PRE-REGISTRATION: the fidelity arm's exemplars are Indian".
Both readings were fixed in advance and are reproduced verbatim in the verdict
below, so this script cannot quietly choose the threshold that suits its data.

THREE PROMPTS, TWO CONTRASTS

  ours        the reconstruction all six arms ran on
  rennard_us  his prompt ENTIRELY, exemplars included, slots renamed
  rennard     his structure with Pew India exemplars

  ours vs rennard_us  isolates HIS STRUCTURE, exemplars held fixed
  rennard_us vs rennard  isolates THE EXEMPLARS, structure held fixed

The second contrast moves exemplar locale and exemplar provenance together --
his are American and apparently invented, ours Indian and measured. That limit
is on the record in PILOT.md, not discovered here.

PRIMARY OUTCOME: failure and rescale rates BY MODE

Not an overall rate. Differences 1, 2 and 7 in the comparison table predict
DIFFERENT modes -- a missing sum constraint predicts bad_sum and rescaling, a
missing option count predicts wrong_length, missing Markdown/zero instructions
predict no_json -- so a single rate would average away the evidence that
distinguishes them.

SECONDARY OUTCOME: TV between prompts, AGAINST A RUN-TO-RUN FLOOR

Amendment 2. At one run per cell the between-prompt TV contains the prompt
effect AND run-to-run instability, which item 9 proposes as this project's
largest model-side effect. Reading it as a prompt effect would be rule 1 all
over again: an uncalibrated number. The floor costs nothing -- the `ours` side
has four depth-1 runs -- so every between-prompt TV is reported beside the
between-run TV of the same prompt on the same cells, and counts as a prompt
effect only where the excess clears its own MDE.

RULE 8 runs on every arm here, not just the new ones. Failure rates by
dimension and level, with the worst spread called out: if his prompt fails
more often on some religions than others, the cells it produces are selected on
the dimension under study.
"""

from __future__ import annotations

import collections
import json
import pathlib
import re
import sys

import numpy as np
import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from idcollapse.audit import audit_filter, report_all
from idcollapse.geometry import normalise, tv

CONFIG = pathlib.Path("configs/pilot.yaml")
GEN = pathlib.Path("results/gen")
OUT = pathlib.Path("results/pilot/prompt_fidelity.json")

N_BOOT = 2000
MDE_MULTIPLIER = 2.80        # rule 7
PRIMARY_RUN = 0              # "1 run per cell", as pre-registered

# (arm label, family+arm, {variant: slug}). Gemma A carries all three prompts;
# Gemma C carries two, because his chat template has no exemplars to vary.
ARMS = [
    ("Gemma C instruct+chat", {
        "ours": "google_gemma-2-9b-it",
        "rennard": "google_gemma-2-9b-it__rennardprompt"}),
    ("Gemma A base+base", {
        "ours": "google_gemma-2-9b",
        "rennard_us": "google_gemma-2-9b__rennard_usprompt",
        "rennard": "google_gemma-2-9b__rennardprompt"}),
]

# The pre-registered reading, quoted so the verdict cannot drift from it.
READING = (
    "if his prompt cuts the base-prompt rescale rate by more than half, "
    "'prompt format dominates the level' is WITHDRAWN and replaced with 'our "
    "reconstruction's missing generation-point constraint dominates the "
    "level'. If it cuts it by less than a quarter, the original conclusion "
    "STANDS and is strengthened. Between those, it is reported as PARTIALLY "
    "ATTRIBUTABLE with both numbers given."
)


def load_run(slug: str, run: int) -> dict:
    """{(profile_key, item): record} for one depth-1 run of one arm."""
    path = GEN / slug / "depth1" / f"run{run}_canonical.jsonl"
    if not path.exists():
        return {}
    out = {}
    with path.open() as fh:
        for line in fh:
            if not line.strip():
                continue
            r = json.loads(line)
            out[(r["profile_key"], r["item"])] = r
    return out


def rates(records: list[dict]) -> dict:
    """Failure and rescale rates, broken down by MODE."""
    n = len(records)
    by_reason = collections.Counter(
        r["failure_reason"] for r in records if not r["parse_ok"])
    ok = [r for r in records if r["parse_ok"]]
    rescaled = [r for r in ok if r.get("rescaled")]
    ratios = [abs(float(r["rescale_ratio"]) - 1.0) for r in rescaled
              if r.get("rescale_ratio") is not None]
    return {
        "n": n,
        "parse_failure_rate": (n - len(ok)) / n if n else float("nan"),
        "failure_by_mode": {k: v / n for k, v in sorted(by_reason.items())},
        "failure_counts_by_mode": dict(sorted(by_reason.items())),
        # Rescale rate is over PARSED records: an unparseable response was
        # never a candidate for rescaling, so dividing by n would let a
        # failure rate difference masquerade as a rescale rate difference.
        "rescale_rate": len(rescaled) / len(ok) if ok else float("nan"),
        "median_rescale_magnitude": float(np.median(ratios)) if ratios else 0.0,
        "authors_parse_failure_rate": (
            sum(1 for r in records if not r["authors_parse_ok"]) / n
            if n else float("nan")),
    }


def rule8(records: list[dict], rng=None, n_perm: int = 5000) -> dict:
    """Failure rate by dimension and level, the worst spread, and ITS NULL.

    A raw spread is not interpretable -- rule 1. Each depth-1 level holds 30
    records, so a spread across six levels has a great deal of room to move by
    chance, and the runner's fixed 5% warning threshold fires on almost
    anything at this n. A guard that cries wolf is one people stop believing.

    The null shuffles the failure flags across levels WITHIN a dimension,
    holding the overall failure rate and the level sizes fixed, and asks how
    often chance matches the observed spread. That is the only version of this
    number that can support "failures do not select on the sensitive
    dimension".
    """
    by_dim: dict[str, dict[str, list[bool]]] = collections.defaultdict(
        lambda: collections.defaultdict(list))
    for r in records:
        for dim, level in r["dimensions"].items():
            by_dim[dim][level].append(not r["parse_ok"])
    out, worst, worst_dim, pvals = {}, 0.0, "", {}
    for dim, levels in by_dim.items():
        rs = {lv: float(np.mean(v)) for lv, v in levels.items()}
        out[dim] = rs
        spread = max(rs.values()) - min(rs.values()) if len(rs) > 1 else 0.0
        if len(rs) > 1 and rng is not None:
            names = sorted(levels)
            flags = np.array([f for lv in names for f in levels[lv]], float)
            idx = np.array([i for i, lv in enumerate(names)
                            for _ in levels[lv]])
            def sp(f):
                m = [f[idx == i].mean() for i in range(len(names))]
                return max(m) - min(m)
            null = np.array([sp(rng.permutation(flags))
                             for _ in range(n_perm)])
            pvals[dim] = float((null >= spread).mean())
        if spread > worst:
            worst, worst_dim = spread, dim
    return {"by_dimension": out, "worst_dimension": worst_dim,
            "worst_spread": worst, "permutation_p": pvals,
            "worst_spread_p": pvals.get(worst_dim)}


def roundness(records: list[dict]) -> dict:
    """How round are the emitted counts, and how often do they sum to 1000?

    The mechanism that turned out to matter, and it was not on the
    pre-registered list. A base checkpoint completing a document copies the
    STYLE of the exemplar numbers, not only their format. Exemplars that are
    all multiples of 10 teach "emit multiples of 10", and multiples of 10 hit
    1000 exactly far more often -- so the rescale rate is downstream of
    exemplar roundness rather than of prompt structure.

    Also a measurement note in its own right: a model emitting multiples of 10
    has quantised its distribution to 1% granularity, which is a floor under
    every distance computed from it.
    """
    ok = [r for r in records if r["parse_ok"]]
    if not ok:
        return {}
    vals = [v for r in ok for v in r["counts"]]
    sums = np.array([r["raw_sum"] for r in ok
                     if r.get("raw_sum") is not None], float)
    return {
        "n_parsed": len(ok),
        "share_of_values_multiple_of_10": float(np.mean([v % 10 == 0
                                                         for v in vals])),
        "share_raw_sum_exactly_1000": float(np.mean(sums == 1000)),
        "median_abs_sum_error": float(np.median(np.abs(sums - 1000))),
    }


def length_anchoring(records: list[dict]) -> dict:
    """Integers returned vs integers asked for, per K.

    His CHAT template never restates the option count and its worked example
    is `[150, 250, 500, 100]` -- four integers. If a model is anchoring on the
    example rather than counting the options, the damage lands on every K
    except 4, and hardest at K=3. That is a prediction with a shape, so it is
    tabulated rather than asserted.
    """
    tab: dict[str, int] = collections.Counter()
    for r in records:
        first = r["raw_response"].split("\n")[0]
        tab[f"K{r['k']}_returned{len(re.findall(r'-?[0-9]+', first))}"] += 1
    return dict(sorted(tab.items()))


def stem_bootstrap(stems, values, rng, n=N_BOOT):
    """Percentile CI and SE, clustered on question stems (rule 4).

    One instrument, so the cluster is the stem, not the wave. Returns
    (lo, hi, se); the MDE is built from the SE.
    """
    stems, values = np.asarray(stems), np.asarray(values, float)
    uniq = np.unique(stems)
    idx = {c: np.flatnonzero(stems == c) for c in uniq}
    draws = []
    for _ in range(n):
        drawn = rng.choice(uniq, size=len(uniq), replace=True)
        sel = np.concatenate([idx[c] for c in drawn])
        draws.append(float(np.mean(values[sel])))
    lo, hi = np.percentile(draws, [2.5, 97.5])
    return float(lo), float(hi), float(np.std(draws, ddof=1))


def between_prompt_tv(a: dict, b: dict) -> tuple[list, list]:
    """Per-cell TV between two prompts, on cells BOTH parsed. Returns
    (values, stems) so the bootstrap can cluster."""
    vals, stems = [], []
    for key in sorted(set(a) & set(b)):
        ra, rb = a[key], b[key]
        if not (ra["parse_ok"] and rb["parse_ok"]):
            continue
        vals.append(tv(normalise(np.asarray(ra["counts"], float)),
                       normalise(np.asarray(rb["counts"], float))))
        stems.append(ra["stem"])
    return vals, stems


def between_run_floor(runs: list[dict], keys: set) -> tuple[list, list]:
    """Per-cell TV between RUNS OF THE SAME PROMPT -- the floor.

    Averaged over all pairs of the available runs for each cell, so the floor
    is an estimate of run-to-run instability rather than of one arbitrary pair.
    Restricted to `keys`, the cells the between-prompt comparison actually
    used, because a floor computed on a different cell set is not a floor.
    """
    vals, stems = [], []
    for key in sorted(keys):
        ps = [normalise(np.asarray(r[key]["counts"], float))
              for r in runs if key in r and r[key]["parse_ok"]]
        if len(ps) < 2:
            continue
        pair_tvs = [tv(ps[i], ps[j])
                    for i in range(len(ps)) for j in range(i + 1, len(ps))]
        vals.append(float(np.mean(pair_tvs)))
        stems.append(next(r[key]["stem"] for r in runs if key in r))
    return vals, stems


def main() -> int:
    cfg = yaml.safe_load(CONFIG.read_text())
    rng = np.random.default_rng(cfg["seed"])
    results, audits, missing = {}, [], []

    for arm, slugs in ARMS:
        loaded = {v: load_run(s, PRIMARY_RUN) for v, s in slugs.items()}
        for v, recs in loaded.items():
            if not recs:
                missing.append(f"{arm} / {v} ({slugs[v]})")
        if any(not r for r in loaded.values()):
            continue

        entry = {"slugs": slugs, "by_variant": {}, "contrasts": {}}

        # --- primary: rates by mode, and rule 8, per variant ---------------
        for v, recs in loaded.items():
            rl = list(recs.values())
            entry["by_variant"][v] = {
                **rates(rl), "rule8": rule8(rl, rng),
                "roundness": roundness(rl),
                "length_anchoring": length_anchoring(rl)}

        # --- the cell sets must be aligned before anything is compared -----
        common = set.intersection(*(set(r) for r in loaded.values()))
        for v, recs in loaded.items():
            audits.append(audit_filter(
                f"{arm} / {v}: cells present in every variant",
                [f"{p}:{i}" for p, i in recs],
                [f"{p}:{i}" for p, i in common]))

        # --- secondary: TV, against the run-to-run floor -------------------
        ours_runs = [load_run(slugs["ours"], r) for r in range(4)]
        ours_runs = [r for r in ours_runs if r]
        for v in [x for x in loaded if x != "ours"]:
            vals, stems = between_prompt_tv(loaded["ours"], loaded[v])
            if not vals:
                continue
            keys = {k for k in common
                    if loaded["ours"][k]["parse_ok"] and loaded[v][k]["parse_ok"]}
            fvals, fstems = between_run_floor(ours_runs, keys)
            lo, hi, se = stem_bootstrap(stems, vals, rng)
            flo, fhi, fse = stem_bootstrap(fstems, fvals, rng) if fvals else (
                float("nan"),) * 3
            excess = float(np.mean(vals)) - (float(np.mean(fvals))
                                             if fvals else float("nan"))
            # The excess is a difference of two means over overlapping cells,
            # so its SE is bounded above by the sum. Conservative on purpose:
            # this is the quantity a claim would rest on.
            mde = MDE_MULTIPLIER * float(np.hypot(se, fse))
            entry["contrasts"][f"ours_vs_{v}"] = {
                "n_cells": len(vals),
                "mean_tv": float(np.mean(vals)),
                "median_tv": float(np.median(vals)),
                "tv_ci": [lo, hi], "tv_se": se,
                "n_floor_cells": len(fvals),
                "run_to_run_floor_mean": (float(np.mean(fvals)) if fvals
                                          else float("nan")),
                "run_to_run_floor_ci": [flo, fhi],
                "excess_over_floor": excess,
                "mde": mde,
                "clears_mde": bool(np.isfinite(excess) and excess > mde),
            }
        results[arm] = entry

    if missing:
        print("MISSING ARMS -- these have not been generated:")
        for m in missing:
            print("  " + m)
        if not results:
            print("\nNothing to report. Run scripts/run_generation.py first.")
            return 1
        print()

    # ---------------------------------------------------------------- report
    print("=" * 104)
    print("PRIMARY: FAILURE AND RESCALE RATES BY MODE")
    print("  rescale rate is over PARSED records -- an unparseable response")
    print("  was never a candidate for rescaling.")
    print("-" * 104)
    print(f"{'arm':<24} {'variant':<11} {'n':>5} {'fail':>7} {'rescale':>8} "
          f"{'|ratio-1|':>10} {'authors':>8}  failure modes")
    for arm, e in results.items():
        for v, r in e["by_variant"].items():
            modes = ", ".join(f"{k}={n}" for k, n in
                              r["failure_counts_by_mode"].items()) or "-"
            print(f"{arm:<24} {v:<11} {r['n']:>5} {r['parse_failure_rate']:>7.1%} "
                  f"{r['rescale_rate']:>8.1%} {r['median_rescale_magnitude']:>10.3f} "
                  f"{r['authors_parse_failure_rate']:>8.1%}  {modes}")
        print()

    print("=" * 104)
    print("RULE 8: DO FAILURES SELECT ON THE DIMENSION UNDER STUDY?")
    print("-" * 104)
    for arm, e in results.items():
        for v, r in e["by_variant"].items():
            r8 = r["rule8"]
            pv = r8.get("worst_spread_p")
            flag = ("  <-- SELECTS ON THIS DIMENSION"
                    if pv is not None and pv < 0.05 else "  within chance")
            ptxt = "n/a" if pv is None else f"{pv:.3f}"
            print(f"{arm:<24} {v:<11} worst: {r8['worst_dimension'] or '-':<16} "
                  f"spread {r8['worst_spread']:>6.1%}  perm p={ptxt}{flag}")
    print()

    print("=" * 104)
    print("MECHANISM: EXEMPLAR ROUNDNESS, WHICH WAS NOT ON THE PRE-REGISTERED LIST")
    print("  a base checkpoint copies the STYLE of the exemplar numbers, and")
    print("  multiples of 10 hit 1000 exactly far more often.")
    print("-" * 104)
    print(f"{'arm':<24} {'variant':<11} {'values x10':>11} {'sum==1000':>10} "
          f"{'med |sum-1000|':>15} {'rescale':>8}")
    for arm, e in results.items():
        for v, r in e["by_variant"].items():
            rd = r.get("roundness") or {}
            if not rd:
                continue
            print(f"{arm:<24} {v:<11} "
                  f"{rd['share_of_values_multiple_of_10']:>11.1%} "
                  f"{rd['share_raw_sum_exactly_1000']:>10.1%} "
                  f"{rd['median_abs_sum_error']:>15.0f} "
                  f"{r['rescale_rate']:>8.1%}")
    print()

    print("=" * 104)
    print("SECONDARY: TV BETWEEN PROMPTS, AGAINST THE RUN-TO-RUN FLOOR")
    print("  a between-prompt TV below the floor is not a prompt effect --")
    print("  it is what the same prompt does to itself between runs.")
    print("-" * 104)
    print(f"{'arm':<24} {'contrast':<20} {'n':>5} {'TV':>7} {'95% CI':>15} "
          f"{'floor':>7} {'excess':>8} {'MDE':>7}  verdict")
    for arm, e in results.items():
        for name, c in e["contrasts"].items():
            verdict = ("PROMPT EFFECT" if c["clears_mde"]
                       else "within run-to-run noise")
            print(f"{arm:<24} {name:<20} {c['n_cells']:>5} "
                  f"{c['mean_tv']:>7.4f} "
                  f"[{c['tv_ci'][0]:.4f},{c['tv_ci'][1]:.4f}] "
                  f"{c['run_to_run_floor_mean']:>7.4f} "
                  f"{c['excess_over_floor']:>+8.4f} {c['mde']:>7.4f}  {verdict}")
    print()

    # ---------------------------------------------------------------- verdict
    print("=" * 104)
    print("VERDICT ON THE PRE-REGISTERED READING")
    print("-" * 104)
    print(f"  {READING}")
    print()
    verdict = {}
    base = results.get("Gemma A base+base")
    if base and "ours" in base["by_variant"]:
        ours_r = base["by_variant"]["ours"]["rescale_rate"]
        for v in ("rennard_us", "rennard"):
            if v not in base["by_variant"]:
                continue
            his_r = base["by_variant"][v]["rescale_rate"]
            cut = (ours_r - his_r) / ours_r if ours_r else float("nan")
            if cut > 0.50:
                call = ("WITHDRAWN: 'our reconstruction's missing "
                        "generation-point constraint dominates the level'")
            elif cut < 0.25:
                call = "STANDS and is strengthened"
            else:
                call = "PARTIALLY ATTRIBUTABLE"
            verdict[v] = {"ours_rescale_rate": ours_r,
                          "his_rescale_rate": his_r,
                          "fractional_cut": float(cut), "call": call}
            print(f"  ours {ours_r:.1%} -> {v} {his_r:.1%}  "
                  f"= a {cut:+.1%} cut  ->  {call}")
        if {"rennard_us", "rennard"} <= set(verdict):
            s_cut = verdict["rennard_us"]["fractional_cut"]
            e_cut = verdict["rennard"]["fractional_cut"] - s_cut
            print()
            print(f"  DECOMPOSED: his STRUCTURE accounts for {s_cut:+.1%} of "
                  f"the cut,")
            print(f"              his EXEMPLARS for a further {e_cut:+.1%}.")
            print("  The exemplar term moves locale and provenance together.")
            verdict["_decomposition"] = {"structure": float(s_cut),
                                         "exemplars": float(e_cut)}
    else:
        print("  Gemma A has not been generated under every variant yet.")
    print("=" * 104)

    print("\n" + report_all(audits))

    OUT.write_text(json.dumps({
        "_preregistered_reading": READING,
        "_primary": "failure and rescale rates by MODE",
        "_secondary": ("TV between prompts, referenced to the run-to-run TV "
                       "floor of the same prompt on the same cells"),
        "_primary_run": PRIMARY_RUN,
        "_limit": ("rennard_us vs rennard moves exemplar locale and exemplar "
                   "provenance together; see PILOT.md"),
        "missing_arms": missing,
        "verdict": verdict,
        "filter_audits": [a.to_dict() for a in audits],
        "results": results,
    }, indent=2, default=float) + "\n")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
