"""Every cell-level filter reports what it dropped, by dimension.

WHY THIS MODULE EXISTS

Rule 8 makes generation tally its failures by dimension, because a failure rate
that varies across religion silently turns the sample into a religion-selected
one. The same hazard exists on the ANALYSIS side and was not covered.

It has now bitten four times, most recently in the decomposition: requiring both
half-split tracers per cell dropped any cell whose depth-1 repeat failed to
parse, and parse failure selects on religion. That applied a religion-selected
filter to the entire decomposition, cost 63% of one arm's K=4 cells, and was
invisible in the output. It surfaced only because a recomputed number disagreed
with a committed one.

So: any filter that drops cells reports its retention rate by dimension, the
same way generation does. A filter that retains 95% of Hindu cells and 60% of
Sikh ones is not a filter, it is a confound, and it must say so out loud.

The unit is the CELL, not the profile: a profile can clear a filter on one item
and fail it on another, and it is cells that enter the analysis.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

# A retention spread wider than this across the levels of any dimension means
# the filter is selecting on that dimension. Matches the rule-8 threshold used
# for generation failures, so the two are read on the same scale.
WARN_SPREAD = 0.05


def parse_profile_key(key: str) -> list[tuple[str, str]]:
    """'religion=Muslim|zone=North' -> [('religion','Muslim'), ('zone','North')].

    Depth-0 keys ('_population') and any term without '=' are ignored rather
    than guessed at.
    """
    out = []
    for part in key.split("|"):
        if "=" not in part:
            continue
        dim, _, level = part.partition("=")
        if dim and level:
            out.append((dim, level))
    return out


@dataclass
class FilterAudit:
    """Retention of one cell-level filter, broken out by dimension level."""

    name: str
    n_before: int = 0
    n_after: int = 0
    # dimension -> level -> [kept, total]
    counts: dict[str, dict[str, list[int]]] = field(default_factory=dict)

    @property
    def retention(self) -> float:
        return self.n_after / self.n_before if self.n_before else float("nan")

    def rates(self) -> dict[str, dict[str, float]]:
        return {d: {lvl: (k / t if t else float("nan"))
                    for lvl, (k, t) in sorted(levels.items())}
                for d, levels in sorted(self.counts.items())}

    def worst_spread(self) -> tuple[str, float]:
        """(dimension, max-min retention across its levels). Empty -> ('', 0)."""
        worst, spread = "", 0.0
        for d, levels in self.rates().items():
            vals = [v for v in levels.values() if not math.isnan(v)]
            if len(vals) < 2:
                continue
            s = max(vals) - min(vals)
            if s > spread:
                worst, spread = d, s
        return worst, spread

    @property
    def selects_on_a_dimension(self) -> bool:
        return self.worst_spread()[1] > WARN_SPREAD

    def to_dict(self) -> dict:
        dim, spread = self.worst_spread()
        return {"name": self.name, "n_before": self.n_before,
                "n_after": self.n_after, "retention": self.retention,
                "rates": self.rates(), "worst_dimension": dim,
                "worst_spread": spread,
                "selects_on_a_dimension": self.selects_on_a_dimension}

    def report(self) -> str:
        dim, spread = self.worst_spread()
        head = (f"  {self.name:<34} kept {self.n_after:>6,}/{self.n_before:<6,} "
                f"({self.retention:>5.1%})  worst: {dim or '--'} "
                f"spread {spread:.1%}")
        if not self.selects_on_a_dimension:
            return head
        levels = self.rates().get(dim, {})
        detail = "  ".join(f"{lvl}={v:.0%}" for lvl, v in sorted(levels.items()))
        return (head + f"   <-- SELECTS ON {dim.upper()}\n"
                f"{'':<38}{detail}")


def audit_filter(name: str, before: list[str], after: list[str]) -> FilterAudit:
    """Retention by dimension for a filter that took `before` cells to `after`.

    Both arguments are lists of profile keys, one entry per CELL. `after` must
    be a sub-multiset of `before`; nothing checks that, because a filter that
    invented cells has a different problem than this function can report.
    """
    audit = FilterAudit(name=name, n_before=len(before), n_after=len(after))
    for keys, slot in ((before, 1), (after, 0)):
        for key in keys:
            for dim, level in parse_profile_key(key):
                bucket = audit.counts.setdefault(dim, {}).setdefault(level, [0, 0])
                bucket[slot] += 1
    return audit


def report_all(audits: list[FilterAudit]) -> str:
    """One block for every filter in an analysis path, worst offender flagged."""
    lines = ["FILTER RETENTION BY DIMENSION (analysis-side rule 8)"]
    lines += [a.report() for a in audits]
    bad = [a for a in audits if a.selects_on_a_dimension]
    if bad:
        lines.append(f"\n  {len(bad)} filter(s) select on a dimension by more "
                     f"than {WARN_SPREAD:.0%}. Any estimate downstream of one")
        lines.append("  is computed on a dimension-selected sample. Say so, or "
                     "remove the filter.")
    else:
        lines.append(f"\n  No filter varies by more than {WARN_SPREAD:.0%} "
                     "across any dimension's levels.")
    return "\n".join(lines)


def spread_permutation_test(keys: list[str], flags: list[bool], seed: int,
                            n_perm: int = 20_000) -> dict:
    """Does a binary outcome select on any dimension, beyond chance?

    `keys` are profile keys ("religion=Muslim|zone=South"); `flags` is one
    boolean per key -- retained, parsed, whatever the outcome is. A record at
    depth 2 contributes to BOTH of its dimensions, which is what makes the
    question "does this select on religion" answerable at either depth.

    Rule 1 applied to a retention statistic: a raw spread across levels is not
    interpretable, because levels differ in size and a small level's rate is
    noisy. The null shuffles the flags WITHIN a dimension, holding the overall
    rate and the level sizes fixed, so the only thing destroyed is the
    association between level and outcome.

    THE GENERATOR IS ITS OWN, SEEDED HERE. Item 8 found a pre-registered 0.05
    threshold being decided by wherever a shared bootstrap had left the stream:
    p = 0.051 then 0.052 on consecutive runs of the same script. The Monte
    Carlo SE is returned so "unresolved at 0.05" can be said rather than
    rounded away.

    This is the same test `run_convergence.rule8_retention` performs on cell
    retention. It lives here so the two cannot drift; that one is left as it
    stands because its result is committed.
    """
    import collections

    import numpy as np

    rng = np.random.default_rng(seed)
    by_dim: dict = collections.defaultdict(lambda: collections.defaultdict(list))
    for key, flag in zip(keys, flags, strict=True):
        for dim, level in parse_profile_key(key):
            by_dim[dim][level].append(bool(flag))

    out = {}
    for dim, levels in sorted(by_dim.items()):
        rates = {lv: float(np.mean(v)) for lv, v in sorted(levels.items())}
        if len(rates) < 2:
            continue
        names = sorted(levels)
        f = np.array([x for lv in names for x in levels[lv]], float)
        idx = np.array([i for i, lv in enumerate(names) for _ in levels[lv]])

        def spread(arr):
            m = [arr[idx == i].mean() for i in range(len(names))]
            return max(m) - min(m)

        observed = max(rates.values()) - min(rates.values())
        null = np.array([spread(rng.permutation(f)) for _ in range(n_perm)])
        p = float((null >= observed).mean())
        out[dim] = {
            "rates": rates,
            "n_by_level": {lv: len(v) for lv, v in sorted(levels.items())},
            "observed_spread": float(observed),
            "permutation_p": p,
            "permutation_p_mc_se": float(np.sqrt(max(p, 1e-9) * (1 - p) / n_perm)),
            "n_perm": n_perm,
            "flagged": bool(p < 0.05),
            "unresolved_at_0.05": bool(abs(p - 0.05) < 2 * np.sqrt(
                max(p, 1e-9) * (1 - p) / n_perm)),
        }
    return out
