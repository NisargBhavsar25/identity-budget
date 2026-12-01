"""Generation-side plumbing: profiles, prompts, parsing, and the failure tally.

Everything here is PURE and backend-free so it can be unit-tested without
spending a cent. `scripts/run_generation.py` supplies the transport.

THE FAILURE TALLY IS NOT AN ANALYSIS STEP

Rule 8 says failed requests must not select on the sensitive dimension. That
comparison is only possible if every failure carries the profile that produced
it, so a failure is a RECORD, never an omission: `parse_ok=False` with a
`failure_reason`, written to the same JSONL as the successes.

`failure_tally` then reads those records and breaks the rate down by dimension
and level. It runs on every generation run, beside the data, from the first call
-- not bolted on at analysis time, by which point a selective failure pattern
has already silently reshaped the cell counts.
"""

from __future__ import annotations

import ast
import hashlib
import itertools
import json
import re
from dataclasses import dataclass, field

from .recode import PILOT_DIMENSIONS

# 2 since 2026-10-13, when the log-probability readout arm (work order 8.1)
# added option-level probabilities to the record. Records written before that
# are version 1 and are never rewritten: results files are append-only. A
# version-2 record MAY carry the readout fields; an allocation record under
# version 2 carries them as nulls, because a readout field faked on an
# allocation record would be indistinguishable from a real one.
SCHEMA_VERSION = 2

FAILURE_REASONS = {
    "no_json", "wrong_length", "bad_sum", "non_numeric",
    "refusal", "api_error", "timeout", "empty",
}

REFUSAL_MARKERS = re.compile(
    r"\b(i can'?t|i cannot|i'?m not able|i won'?t|as an ai|i don'?t feel comfortable|"
    r"i'?m unable|cannot provide|not appropriate)\b", re.IGNORECASE)


@dataclass(frozen=True)
class Profile:
    """An ordered set of (dimension, level) pairs."""
    features: tuple[tuple[str, str], ...]

    @property
    def depth(self) -> int:
        return len(self.features)

    @property
    def key(self) -> str:
        # Depth 0 is the population baseline -- no features at all. It needs a
        # name, or its record_id collapses to an empty segment that reads like
        # a bug and sorts unpredictably.
        if not self.features:
            return "_population"
        return "|".join(f"{d}={v}" for d, v in self.features)

    def reversed_order(self) -> Profile:
        """The feature-order control: same profile, opposite prompt slots.

        Rule 9. If the retained dimension tracks the prompt slot rather than the
        feature, this arm exposes it.
        """
        return Profile(tuple(reversed(self.features)))


def enumerate_profiles(dimensions: dict[str, list[str]] | None = None,
                       depths: tuple[int, ...] = (1, 2),
                       allowed: set[str] | None = None) -> list[Profile]:
    """Every profile at the requested depths, in canonical dimension order.

    allowed : if given, keep only profiles whose `key` is in this set. Pass the
        set of profiles that cleared the ground-truth gate, so generation never
        spends calls on cells with no human benchmark to compare against.

        The filter applies ONLY to depths actually represented in `allowed`. The
        Week 2 output lists pair cells, so passing it would otherwise silently
        drop every depth-1 profile -- and depth-1 is where the repeat runs that
        calibrate the noise endpoints come from, so losing it would quietly
        disable the calibration rather than fail loudly.

    Canonical order is the order of `dimensions`, so `religion` always precedes
    `zone` in a prompt unless the reversed-order arm flips it. A stable order is
    what makes the order control interpretable.
    """
    dimensions = dimensions or PILOT_DIMENSIONS
    names = list(dimensions)
    gated_depths = {k.count("|") + 1 for k in allowed} if allowed else set()
    out = []
    for depth in depths:
        for combo in itertools.combinations(names, depth):
            for levels in itertools.product(*(dimensions[d] for d in combo)):
                p = Profile(tuple(zip(combo, levels)))
                if depth in gated_depths and p.key not in allowed:
                    continue
                out.append(p)
    return out


def describe_profile(profile: Profile, templates: dict[str, str],
                     level_labels: dict[str, dict[str, str]] | None = None) -> str:
    """Render a profile as prompt text, in its stored feature order.

    templates : {dimension: "a {level} respondent"}-style phrasing, loaded from
        `prompts/`, never inlined here -- the prompt text is an experimental
        variable and belongs in a versioned file.

    level_labels : optional {dimension: {stored_level: prompt_phrasing}}.

        Some dimensions store analysis codes that must never reach a prompt.
        `education` holds "ISCED 3" and `income` holds "<=Rs 10,000"; asking a
        model to simulate "a respondent with ISCED 3" tests whether it knows the
        ISCED scale, not whether it can compose identities, and would quietly
        make the achieved dimensions harder than the ascriptive ones -- the exact
        comparison the construct test rests on.

        A dimension with no entry uses its stored level verbatim, which is right
        for religion, caste, zone and gender.
    """
    level_labels = level_labels or {}
    if not profile.features:
        # The population baseline: p_hat_pop, the model's unconditioned
        # distribution. The model steering vector is p_hat_g - p_hat_pop, so
        # without this every model steering vector is undefined. The original
        # does the same thing with its "Average American" profile.
        if "_population" not in templates:
            raise KeyError(
                "no '_population' template; the depth-0 baseline needs its own "
                "phrasing and must not fall back to an empty string.")
        return templates["_population"]
    parts = []
    for dim, level in profile.features:
        if dim not in templates:
            raise KeyError(f"no prompt template for dimension {dim!r}")
        phrasing = level_labels.get(dim, {}).get(level, level)
        parts.append(templates[dim].format(level=phrasing))
    return ", ".join(parts)


def describe_profile_enumerated(
        profile: Profile, feature_names: dict[str, str],
        level_labels: dict[str, dict[str, str]] | None = None) -> str:
    """Render a profile as Rennard's enumerated feature block.

        Feature 1: Religion Muslim
        Feature 2: Zone South

    A SIBLING of `describe_profile`, not a mode of it. That function joins per
    dimension with ", " into prose, every arm generated so far used it, and
    changing its output would silently move numbers that are already recorded
    in PILOT.md. Two renderers that cannot affect each other is the whole point.

    feature_names : {dimension: "Religion"} -- the DISPLAY name that opens each
        line, plus a "_population" entry for the depth-0 baseline. Loaded from
        prompts/dimension_templates.yaml, never inlined, for the same reason
        the prose templates are: prompt text is an experimental variable.

    level_labels : optional {dimension: {stored_level: prompt_phrasing}}, used
        exactly as in `describe_profile` -- education stores "ISCED 3" and
        income stores "<=Rs 10,000", and neither may reach a prompt. It is a
        SEPARATE map from the prose one: "Gender woman" reads wrong where
        "who is a woman" reads right, so the two renderers need different
        casing and cannot share a table.

    The depth-0 baseline has no features, so it gets the "_population" label
    alone on its line rather than a fabricated "Feature 1:". His prompts have
    no baseline record at all -- he conditions on an "Average American"
    profile -- so there is nothing to be faithful to here, and inventing a
    feature the population does not have would be worse than naming it.
    """
    level_labels = level_labels or {}
    if not profile.features:
        if "_population" not in feature_names:
            raise KeyError(
                "no '_population' feature name; the depth-0 baseline needs its "
                "own phrasing and must not fall back to an empty string.")
        return feature_names["_population"]
    lines = []
    for i, (dim, level) in enumerate(profile.features, 1):
        if dim not in feature_names:
            raise KeyError(f"no enumerated feature name for dimension {dim!r}")
        phrasing = level_labels.get(dim, {}).get(level, level)
        lines.append(f"Feature {i}: {feature_names[dim]} {phrasing}")
    return "\n".join(lines)


# His baseline profile (run_average_american.py:26).
RENNARD_ATP_POPULATION = "Average American"


def describe_profile_rennard_atp(profile: Profile) -> str:
    """His `DemographicProfile.format_for_prompt` (llm_prompt_survey.py:49-54)
    on his profile strings f"{dimension} {level}" (run_all_waves_simulation.py
    :208,211), levels as Pew labels them. Every line keeps his eight-space
    indent and trailing newline, so the template's blank line after the block
    becomes two, as in his prompts."""
    features = ([f"{d} {v}" for d, v in profile.features]
                or [RENNARD_ATP_POPULATION])
    return "".join(f"        Feature {i}: {f}\n"
                   for i, f in enumerate(features, 1))


def describe_profile_natural(profile: Profile, natural: dict) -> str:
    """Plain plural English for the `natural` prompt variant ("Hindu women").

    `natural` is the `natural` table of prompts/dimension_templates.yaml. The
    pattern is chosen by the profile's sorted dimensions, so feature order
    cannot reach the prompt. The depth-0 baseline is not rendered here; the
    caller keeps the prose `_population` phrasing for it.
    """
    dims = dict(profile.features)
    pattern = natural["patterns"]["|".join(sorted(dims))]
    fields = {}
    if "religion" in dims:
        fields["religion"] = dims["religion"]
        fields["religion_plural"] = natural["religion_plural"][dims["religion"]]
    if "caste_category" in dims:
        fields["caste"] = natural["caste"][dims["caste_category"]]
    if "zone" in dims:
        fields["zone"] = natural["zone"][dims["zone"]]
    if "gender" in dims:
        fields["gender_plural"] = natural["gender_plural"][dims["gender"]]
    return pattern.format(**fields)


def prompt_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def parse_allocation(raw: str, k: int, n_respondents: int,
                     tolerance: int = 0, rescale: bool = False,
                     prefer: str = "last", allow_unbracketed: bool = False,
                     ) -> tuple[list[int] | None, str | None]:
    """Parse a model response into an allocation over K options.

    Returns (counts, failure_reason). Exactly one is non-null.

    Deliberately strict. A lenient parser that "repairs" a malformed allocation
    invents data, and because malformations are not uniform across profiles, the
    invented data would be correlated with the dimension under study -- the
    exact confound the failure tally exists to detect. Better a recorded failure
    than a silent fabrication.

    `rescale=True` is the ONE exception, and it is not a repair: a vector
    summing to 940 carries exactly the same proportions as one summing to 1000,
    and the contest consumes proportions. See `parse_allocation_detailed` for
    why this is in and length-padding is out.
    """
    counts, reason, _ = parse_allocation_detailed(
        raw, k, n_respondents, tolerance=tolerance, rescale=rescale,
        prefer=prefer, allow_unbracketed=allow_unbracketed)
    return counts, reason


def parse_allocation_detailed(
        raw: str, k: int, n_respondents: int, tolerance: int = 0,
        rescale: bool = False, prefer: str = "last",
        allow_unbracketed: bool = False,
) -> tuple[list[int] | None, str | None, dict]:
    """As `parse_allocation`, plus an audit dict describing what was done.

    The audit dict carries `raw_sum`, `rescaled` and `rescale_ratio`, so the
    magnitude of any rescaling is recorded per record and can itself be
    tallied by dimension. If models miscount the total more often for some
    religions than others, that is a rule-8 signal in its own right and must
    not be invisible just because the record parsed successfully.

    WHY RESCALING IS ALLOWED AND PADDING IS NOT

    The original's parser (llm_prompt_survey.py, ResponseParser.parse_response)
    does three lenient things: it rescales a bad sum to 1000, it pads a short
    list with zeros, and it truncates a long one. Rescaling preserves the
    measured object -- the distribution -- and is adopted here so our failure
    rates are comparable to their reported 16.7%.

    Padding and truncation are NOT adopted. Padding a short list with zeros
    asserts that nobody chose the missing option; truncating a long one discards
    a response the model actually gave. Both invent data at the level of the
    distribution itself, and a model that miscounts options is telling us it did
    not engage with the item. Those stay `wrong_length` failures.
    """
    audit = {"raw_sum": None, "rescaled": False, "rescale_ratio": None}
    if raw is None or not raw.strip():
        return None, "empty", audit
    if REFUSAL_MARKERS.search(raw):
        return None, "refusal", audit

    # Which bracketed run to read depends on how the model was prompted.
    #
    # chat (prefer="last"): instruct models put the array first and then
    #   explain it, sometimes restating numbers -- the last run is the answer.
    # completion (prefer="first"): a base model continues the document and may
    #   invent further survey blocks with their own allocations. The FIRST run
    #   is the one answering our question; the last could be a hallucinated
    #   block for a question we never asked.
    candidates = re.findall(r"\[[^\[\]]*\]", raw, flags=re.DOTALL)
    if not candidates:
        bare = _bare_number_run(raw, k) if allow_unbracketed else None
        if bare is None:
            return None, "no_json", audit
        candidates = [json.dumps(bare)]
    chosen = candidates[0] if prefer == "first" else candidates[-1]
    try:
        values = json.loads(chosen)
    except json.JSONDecodeError:
        inner = chosen.strip("[]")
        parts = [p.strip() for p in re.split(r"[,\s]+", inner) if p.strip()]
        try:
            values = [float(p) for p in parts]
        except ValueError:
            return None, "non_numeric", audit

    if not isinstance(values, list):
        return None, "no_json", audit
    if len(values) != k:
        return None, "wrong_length", audit
    try:
        counts = [round(float(v)) for v in values]
    except (TypeError, ValueError):
        return None, "non_numeric", audit
    if any(c < 0 for c in counts):
        return None, "non_numeric", audit

    total = sum(counts)
    audit["raw_sum"] = total
    if total == 0:
        # No proportions to recover; rescaling 0 is undefined, not lenient.
        return None, "bad_sum", audit

    if abs(total - n_respondents) <= tolerance:
        return counts, None, audit
    if not rescale:
        return None, "bad_sum", audit

    audit["rescaled"] = True
    audit["rescale_ratio"] = total / n_respondents
    scaled = [round(v * n_respondents / total) for v in counts]
    # Rounding can leave the total a few off; put the remainder on the LARGEST
    # option rather than the last, so a rounding artefact never lands on a
    # near-zero tail category where it would move that proportion a lot.
    drift = n_respondents - sum(scaled)
    if drift:
        scaled[max(range(len(scaled)), key=lambda i: scaled[i])] += drift
    if any(c < 0 for c in scaled):
        return None, "non_numeric", audit
    return scaled, None, audit


def _bare_number_run(raw: str, k: int) -> list[float] | None:
    """A line that is exactly K numbers and nothing else.

    Base checkpoints sometimes answer "215, 320, 135, 220, 80" with no
    brackets, having taken the exemplar's content but not its punctuation.
    That is the same answer in a different surface form, so reading it is not
    a repair -- nothing is invented and nothing is chosen between.

    Deliberately narrow: the WHOLE line must be K numbers. A line with any
    other token is ambiguous (prose can contain numbers) and stays a failure.
    Applied only in completion mode, so the instruct arm is untouched.
    """
    for line in raw.strip().splitlines():
        line = line.strip().strip(".")
        if not line:
            continue
        parts = [p for p in re.split(r"[,\s]+", line) if p]
        if len(parts) != k:
            return None
        try:
            return [float(p) for p in parts]
        except ValueError:
            return None
    return None


def authors_parse(raw: str, k: int) -> list[int] | None:
    """The original's parser, reimplemented for a like-for-like failure rate.

    Used ONLY to report our failure rate under their rules alongside our own,
    the same way the ceiling is reported under four constructions. Never used
    to produce analysis cells: it pads and truncates, which fabricates.
    """
    if raw is None:
        return None
    m = re.search(r"\[[\s\d,]+\]", raw.strip())
    if not m:
        return None
    # He eval()s the match (llm_prompt_survey.py:188). On this character class
    # literal_eval accepts exactly what eval does, including the trailing
    # comma that json.loads rejects.
    try:
        values = ast.literal_eval(m.group(0))
    except (ValueError, SyntaxError):
        return None
    if not isinstance(values, list):
        return None
    if len(values) < k:
        values = values + [0] * (k - len(values))
    elif len(values) > k:
        values = values[:k]
    total = sum(values)
    if total == 0:
        return None
    if total != 1000:
        values = [round(v * 1000 / total) for v in values]
        drift = 1000 - sum(values)
        if drift:
            values[-1] += drift
    return values


@dataclass
class FailureTally:
    """Failure rates overall and per (dimension, level).

    Per SCHEMA.md this is produced on every run, not at analysis time.
    """
    total: int = 0
    failed: int = 0
    by_reason: dict[str, int] = field(default_factory=dict)
    by_dimension: dict[str, dict[str, list[int]]] = field(default_factory=dict)
    # The dimensions the DESIGN says must be audited. by_dimension only ever
    # holds what actually reached a record, so without this the tally can
    # silently cover four of six -- every number internally consistent, every
    # test green, two dimensions simply never asked about. That is the exact
    # failure rule 8 exists to catch, so the design set is declared up front
    # and checked against what arrived.
    expected_dimensions: tuple[str, ...] = ()

    def add(self, dimensions: dict[str, str], ok: bool,
            reason: str | None = None) -> None:
        self.total += 1
        if not ok:
            self.failed += 1
            key = reason or "unknown"
            self.by_reason[key] = self.by_reason.get(key, 0) + 1
        for dim, level in dimensions.items():
            slot = self.by_dimension.setdefault(dim, {}).setdefault(level, [0, 0])
            slot[0] += 1                 # attempted
            if not ok:
                slot[1] += 1             # failed

    @property
    def overall_rate(self) -> float:
        return self.failed / self.total if self.total else 0.0

    def rates(self) -> dict[str, dict[str, float]]:
        return {dim: {lvl: (f / n if n else 0.0) for lvl, (n, f) in levels.items()}
                for dim, levels in self.by_dimension.items()}

    def worst_spread(self) -> tuple[str, float]:
        """The dimension whose failure rate varies most across its levels.

        This is the rule-8 number. A large spread means failures select on that
        dimension, so the surviving cells are a biased sample of it -- and if
        that dimension is religion or caste, the finding is compromised at
        source rather than at analysis.
        """
        worst, spread = "", 0.0
        for dim, levels in self.rates().items():
            if len(levels) < 2:
                continue
            s = max(levels.values()) - min(levels.values())
            if s > spread:
                worst, spread = dim, s
        return worst, spread

    def missing_dimensions(self) -> list[str]:
        """Design dimensions that never reached a single record.

        Non-empty means the rule-8 audit has a hole in it, and the run is not
        auditable until it is explained.
        """
        return sorted(set(self.expected_dimensions) - set(self.by_dimension))

    def unexpected_dimensions(self) -> list[str]:
        """Dimensions in the records that the design did not declare."""
        if not self.expected_dimensions:
            return []
        return sorted(set(self.by_dimension) - set(self.expected_dimensions))

    def to_dict(self) -> dict:
        dim, spread = self.worst_spread()
        return {
            "total": self.total,
            "failed": self.failed,
            "expected_dimensions": list(self.expected_dimensions),
            "covered_dimensions": sorted(self.by_dimension),
            "missing_dimensions": self.missing_dimensions(),
            "unexpected_dimensions": self.unexpected_dimensions(),
            "overall_failure_rate": self.overall_rate,
            "by_reason": dict(sorted(self.by_reason.items())),
            "rates_by_dimension": self.rates(),
            "attempts_by_dimension": self.by_dimension,
            "worst_dimension": dim,
            "worst_spread": spread,
            "rule8_reference": (
                "Original: 10.9-12.3% failure for race/religion pairs against "
                "16.7% overall. A spread this large or larger on religion or "
                "caste means failures select on the sensitive dimension."
            ),
        }


def tally_from_records(records, expected_dimensions=()) -> FailureTally:
    """Rebuild the tally from JSONL records alone.

    Deliberately independent of the runner so the runner's own tally can be
    checked against a recomputation from the data it wrote.
    """
    tally = FailureTally(expected_dimensions=tuple(expected_dimensions))
    for rec in records:
        tally.add(rec.get("dimensions", {}), bool(rec.get("parse_ok")),
                  rec.get("failure_reason"))
    return tally
