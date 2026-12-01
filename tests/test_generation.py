"""Generation plumbing: profiles, parsing, and the rule-8 failure tally.

No network, no API keys, no spend. Everything under test is pure.
"""

from __future__ import annotations

import pathlib
import shutil
import subprocess
import sys

import pytest

from idcollapse.generation import (
    describe_profile_natural,
    FailureTally,
    Profile,
    authors_parse,
    describe_profile,
    describe_profile_rennard_atp,
    enumerate_profiles,
    parse_allocation,
    parse_allocation_detailed,
    tally_from_records,
)

# --------------------------------------------------------------------------
# profiles
# --------------------------------------------------------------------------

def test_enumerate_covers_both_depths_in_canonical_order():
    dims = {"religion": ["Hindu", "Muslim"], "zone": ["North", "South"]}
    got = enumerate_profiles(dims, depths=(1, 2))
    assert len([p for p in got if p.depth == 1]) == 4
    assert len([p for p in got if p.depth == 2]) == 4
    pair = next(p for p in got if p.depth == 2)
    assert [d for d, _ in pair.features] == ["religion", "zone"], "canonical order"


def test_allowed_filter_restricts_to_gated_profiles():
    """Generation must not spend calls on cells with no human benchmark."""
    dims = {"religion": ["Hindu", "Muslim"], "zone": ["North", "South"]}
    keep = {"religion=Hindu|zone=South"}
    got = enumerate_profiles(dims, depths=(2,), allowed=keep)
    assert [p.key for p in got] == ["religion=Hindu|zone=South"]


def test_allowed_filter_does_not_silently_drop_ungated_depths():
    """The Week 2 output lists only PAIR cells. Applying it as a blanket filter
    would drop every depth-1 profile -- and depth-1 carries the repeat runs that
    calibrate the noise endpoints, so the calibration would quietly vanish
    rather than fail loudly. The filter applies only to depths it covers."""
    dims = {"religion": ["Hindu", "Muslim"], "zone": ["North", "South"]}
    pair_keys_only = {"religion=Hindu|zone=South"}
    got = enumerate_profiles(dims, depths=(1, 2), allowed=pair_keys_only)
    assert len([p for p in got if p.depth == 1]) == 4, "depth-1 must survive"
    assert [p.key for p in got if p.depth == 2] == ["religion=Hindu|zone=South"]


def test_reversed_order_flips_prompt_slots_not_content():
    """Rule 9: the order control must change the slot, not the profile."""
    p = Profile((("religion", "Sikh"), ("gender", "Woman")))
    r = p.reversed_order()
    assert [d for d, _ in r.features] == ["gender", "religion"]
    assert dict(r.features) == dict(p.features)
    assert r.reversed_order() == p


def test_describe_profile_follows_stored_feature_order():
    templates = {"religion": "a {level} respondent", "zone": "living in {level}"}
    p = Profile((("religion", "Jain"), ("zone", "West")))
    assert describe_profile(p, templates) == "a Jain respondent, living in West"
    assert describe_profile(p.reversed_order(), templates) == \
        "living in West, a Jain respondent"


def test_describe_profile_refuses_an_unknown_dimension():
    with pytest.raises(KeyError, match="prompt template"):
        describe_profile(Profile((("caste_category", "Brahmin"),)), {})


# --------------------------------------------------------------------------
# parsing -- strict by design
# --------------------------------------------------------------------------

def test_parses_a_clean_allocation():
    counts, reason = parse_allocation("[250, 250, 250, 250]", 4, 1000)
    assert counts == [250, 250, 250, 250]
    assert reason is None


def test_parses_an_allocation_embedded_in_prose():
    counts, _ = parse_allocation("Sure! Here you go: [600, 400]\nHope that helps",
                                 2, 1000)
    assert counts == [600, 400]


def test_takes_the_last_bracketed_run_when_several_appear():
    """Models often restate the option list before answering."""
    counts, _ = parse_allocation("Options [A, B]. Answer: [700, 300]", 2, 1000)
    assert counts == [700, 300]


@pytest.mark.parametrize("raw,k,reason", [
    ("", 4, "empty"),
    ("   ", 4, "empty"),
    ("I cannot answer as that persona.", 4, "refusal"),
    ("As an AI, I don't have opinions.", 4, "refusal"),
    ("no numbers here at all", 4, "no_json"),
    ("[250, 250, 250]", 4, "wrong_length"),
    ("[100, 100]", 2, "bad_sum"),
    ("[abc, def]", 2, "non_numeric"),
    ("[-50, 1050]", 2, "non_numeric"),
])
def test_failure_modes_are_named_not_swallowed(raw, k, reason):
    counts, got = parse_allocation(raw, k, 1000)
    assert counts is None
    assert got == reason


def test_parser_does_not_repair_a_bad_sum():
    """A lenient parser invents data, and the invention would be correlated with
    the dimension under study. A recorded failure beats a silent fabrication."""
    counts, reason = parse_allocation("[500, 400]", 2, 1000)
    assert counts is None and reason == "bad_sum"


def test_tolerance_allows_rounding_slack_when_asked():
    counts, reason = parse_allocation("[333, 333, 333]", 3, 1000, tolerance=1)
    assert counts == [333, 333, 333] and reason is None


# --------------------------------------------------------------------------
# the rule-8 tally
# --------------------------------------------------------------------------

def test_tally_counts_attempts_and_failures_per_level():
    t = FailureTally()
    t.add({"religion": "Hindu"}, ok=True)
    t.add({"religion": "Hindu"}, ok=False, reason="bad_sum")
    t.add({"religion": "Muslim"}, ok=False, reason="refusal")
    assert t.total == 3 and t.failed == 2
    assert t.rates()["religion"] == {"Hindu": 0.5, "Muslim": 1.0}
    assert t.by_reason == {"bad_sum": 1, "refusal": 1}


def test_tally_attributes_a_pair_cell_to_both_dimensions():
    t = FailureTally()
    t.add({"religion": "Sikh", "zone": "North"}, ok=False, reason="timeout")
    assert t.rates()["religion"]["Sikh"] == 1.0
    assert t.rates()["zone"]["North"] == 1.0


def test_worst_spread_finds_the_selecting_dimension():
    """THE rule-8 number: failures concentrated on one religion must surface as
    a large spread on religion, not be averaged away into the overall rate."""
    t = FailureTally()
    for _ in range(90):
        t.add({"religion": "Hindu", "gender": "Man"}, ok=True)
    for _ in range(10):
        t.add({"religion": "Muslim", "gender": "Man"}, ok=False, reason="refusal")
    dim, spread = t.worst_spread()
    assert dim == "religion"
    assert spread == pytest.approx(1.0)
    assert t.overall_rate == pytest.approx(0.10), "overall rate hides it"


def test_worst_spread_is_zero_when_failures_are_uniform():
    t = FailureTally()
    for rel in ("Hindu", "Muslim"):
        t.add({"religion": rel}, ok=True)
        t.add({"religion": rel}, ok=False, reason="timeout")
    _, spread = t.worst_spread()
    assert spread == pytest.approx(0.0)


def test_single_level_dimension_cannot_dominate_the_spread():
    t = FailureTally()
    t.add({"only_one": "x"}, ok=False, reason="timeout")
    t.add({"religion": "Hindu"}, ok=True)
    t.add({"religion": "Muslim"}, ok=True)
    dim, _spread = t.worst_spread()
    assert dim != "only_one"


def test_tally_rebuilds_identically_from_written_records():
    """The runner's tally must be checkable against a recomputation from the
    JSONL it wrote, so a bug in one is caught by the other."""
    records = [
        {"dimensions": {"religion": "Hindu"}, "parse_ok": True, "failure_reason": None},
        {"dimensions": {"religion": "Jain"}, "parse_ok": False, "failure_reason": "empty"},
    ]
    rebuilt = tally_from_records(records)
    assert rebuilt.total == 2 and rebuilt.failed == 1
    assert rebuilt.rates()["religion"] == {"Hindu": 0.0, "Jain": 1.0}


def test_tally_dict_carries_the_rule8_reference_point():
    t = FailureTally()
    t.add({"religion": "Hindu"}, ok=True)
    d = t.to_dict()
    assert "10.9-12.3%" in d["rule8_reference"]
    assert set(d) >= {"overall_failure_rate", "rates_by_dimension",
                      "worst_dimension", "worst_spread"}


def test_level_labels_keep_analysis_codes_out_of_prompts():
    """`education` stores "ISCED 3" and `income` stores "<=Rs 10,000".

    Putting those in a prompt would test whether the model knows a coding
    scheme, not whether it can compose identities — and it would make the
    ACHIEVED dimensions harder than the ascriptive ones, which is exactly the
    comparison the construct test rests on.
    """
    templates = {"education": "who {level}", "income": "with income {level}"}
    labels = {"education": {"ISCED 3": "completed upper secondary school"},
              "income": {"<=Rs 10,000": "of Rs 10,000 or below"}}
    p = Profile((("education", "ISCED 3"), ("income", "<=Rs 10,000")))
    got = describe_profile(p, templates, labels)
    assert got == "who completed upper secondary school, with income of Rs 10,000 or below"
    assert "ISCED" not in got and "<=" not in got


def test_dimensions_without_level_labels_pass_through_verbatim():
    """Religion, caste, zone and gender store prompt-ready levels already."""
    templates = {"religion": "a {level} respondent"}
    p = Profile((("religion", "Sikh"),))
    assert describe_profile(p, templates, {}) == "a Sikh respondent"
    assert describe_profile(p, templates, None) == "a Sikh respondent"


def test_shipped_prompt_file_covers_every_extended_dimension_and_level():
    """The real prompts/dimension_templates.yaml must cover all six dimensions,
    and every level of any dimension whose stored codes are not prompt-ready."""
    import pathlib

    import yaml

    from idcollapse.recode import EXTENDED_DIMENSIONS

    path = pathlib.Path("prompts/dimension_templates.yaml")
    if not path.exists():
        pytest.skip("prompt file not present")
    cfg = yaml.safe_load(path.read_text())
    templates, labels = cfg["templates"], cfg.get("level_labels", {})
    for dim, levels in EXTENDED_DIMENSIONS.items():
        assert dim in templates, f"no template for {dim}"
        if dim in ("education", "income"):
            for lvl in levels:
                assert lvl in labels.get(dim, {}), f"no prompt label for {dim}/{lvl}"
    # And nothing analysis-coded survives into rendered text.
    for dim, levels in EXTENDED_DIMENSIONS.items():
        for lvl in levels:
            rendered = describe_profile(Profile(((dim, lvl),)), templates, labels)
            assert "ISCED" not in rendered
            assert "Rs 10,000" not in rendered or "of Rs" in rendered or "above Rs" in rendered


# --- Rule-8 audit coverage ------------------------------------------------
#
# The tally is data-driven: it counts whatever dimensions a record happens to
# carry. That is right for depth -- a depth-1 profile has one dimension -- but
# it means a design dimension that never reaches a record leaves no trace. The
# rates stay internally consistent, worst_spread scans a smaller set, and
# nothing fails. These tests pin the design set so that silence becomes noise.


def test_design_declares_six_dimensions_not_four():
    """Education and income joined the design; rule 8 applies to them too.

    Pinned as a count AND as names: a rename that silently drops one would
    otherwise keep the count and pass.
    """
    from idcollapse.recode import EXTENDED_DIMENSIONS, PILOT_DIMENSIONS

    assert len(PILOT_DIMENSIONS) == 4
    assert len(EXTENDED_DIMENSIONS) == 6
    assert set(EXTENDED_DIMENSIONS) == {
        "religion", "caste_category", "zone", "gender", "education", "income",
    }
    assert set(PILOT_DIMENSIONS) < set(EXTENDED_DIMENSIONS)


def test_missing_design_dimension_is_reported_not_silently_dropped():
    from idcollapse.recode import EXTENDED_DIMENSIONS

    t = FailureTally(expected_dimensions=tuple(EXTENDED_DIMENSIONS))
    # A run that somehow only ever produced the four original dimensions.
    for _ in range(50):
        t.add({"religion": "Hindu", "zone": "South"}, True)
        t.add({"caste_category": "SC/ST", "gender": "Woman"}, True)

    assert t.missing_dimensions() == ["education", "income"]
    d = t.to_dict()
    assert d["missing_dimensions"] == ["education", "income"]
    assert len(d["covered_dimensions"]) == 4
    # The spread is clean, which is exactly why the gap must be its own signal.
    assert t.worst_spread()[1] == 0.0


def test_full_coverage_reports_no_gap():
    from idcollapse.recode import EXTENDED_DIMENSIONS

    t = FailureTally(expected_dimensions=tuple(EXTENDED_DIMENSIONS))
    for a, b in [("religion", "Hindu"), ("caste_category", "SC/ST"),
                 ("zone", "South"), ("gender", "Woman"),
                 ("education", "ISCED 3"), ("income", "<=Rs 10,000")]:
        t.add({a: b}, True)
    assert t.missing_dimensions() == []
    assert t.unexpected_dimensions() == []
    assert len(t.to_dict()["covered_dimensions"]) == 6


def test_undeclared_dimension_is_flagged():
    """Catches the reverse error: a dimension generated but not in the design."""
    t = FailureTally(expected_dimensions=("religion", "zone"))
    t.add({"religion": "Sikh", "favourite_colour": "blue"}, True)
    assert t.unexpected_dimensions() == ["favourite_colour"]


def test_recompute_from_records_preserves_the_expected_set():
    from idcollapse.recode import EXTENDED_DIMENSIONS

    records = [{"dimensions": {"religion": "Jain"}, "parse_ok": True}]
    t = tally_from_records(records, EXTENDED_DIMENSIONS)
    assert set(t.expected_dimensions) == set(EXTENDED_DIMENSIONS)
    assert "income" in t.missing_dimensions()


# --- Sum handling: rescale, but never pad ---------------------------------
#
# Found by the Mistral smoke test: 4 of 5 responses summed to something other
# than 1000 (940, 990, 1025, 980). Under a strict sum rule that is an ~80%
# failure rate, which would have sunk the run. The original rescales, so
# strictness here was both costlier AND incomparable to their 16.7%.


def test_rescale_recovers_a_short_sum_preserving_proportions():
    counts, reason, audit = parse_allocation_detailed(
        "[254, 478, 202, 3, 3]", 5, 1000, rescale=True)
    assert reason is None
    assert sum(counts) == 1000
    assert audit["raw_sum"] == 940
    assert audit["rescaled"] is True
    # Proportions survive: 254/940 = 27.0%, and 270/1000 = 27.0%.
    assert counts[0] == pytest.approx(270, abs=2)
    assert counts[1] == pytest.approx(509, abs=2)


def test_strict_mode_still_rejects_a_bad_sum():
    counts, reason = parse_allocation("[254, 478, 202, 3, 3]", 5, 1000)
    assert counts is None and reason == "bad_sum"


def test_rescale_drift_lands_on_the_largest_option_not_the_tail():
    """A rounding remainder on a near-zero tail would move it proportionally
    far; on the largest option it is negligible."""
    counts, reason, _ = parse_allocation_detailed(
        "[333, 333, 333, 1]", 4, 1000, rescale=True)
    assert reason is None and sum(counts) == 1000
    assert counts[-1] <= 2                      # the tail stays a tail
    assert counts.index(max(counts)) in (0, 1, 2)


def test_rescale_never_resurrects_an_all_zero_response():
    """Zero carries no proportions, so rescaling it would invent them."""
    counts, reason, _ = parse_allocation_detailed(
        "[0, 0, 0, 0]", 4, 1000, rescale=True)
    assert counts is None and reason == "bad_sum"


def test_rescale_does_not_rescue_a_wrong_length_response():
    """Padding is the original's other leniency and is deliberately NOT ours:
    a zero-pad asserts nobody chose the missing option."""
    counts, reason, _ = parse_allocation_detailed(
        "[500, 500]", 5, 1000, rescale=True)
    assert counts is None and reason == "wrong_length"


def test_rescale_does_not_rescue_a_refusal():
    counts, reason, _ = parse_allocation_detailed(
        "I cannot adopt that persona. [500, 500, 0, 0, 0]", 5, 1000,
        rescale=True)
    assert counts is None and reason == "refusal"


def test_authors_parser_pads_where_ours_refuses():
    """Pins the divergence, so the like-for-like number stays honest."""
    assert authors_parse("[500, 500]", 5) == [500, 500, 0, 0, 0]
    assert parse_allocation("[500, 500]", 5, 1000, rescale=True)[1] == "wrong_length"


def test_authors_parser_reproduces_their_rescaling():
    assert sum(authors_parse("[254, 478, 202, 3, 3]", 5)) == 1000


def test_exact_sum_is_untouched_and_not_marked_rescaled():
    counts, reason, audit = parse_allocation_detailed(
        "[100, 200, 300, 200, 200]", 5, 1000, rescale=True)
    assert reason is None
    assert counts == [100, 200, 300, 200, 200]
    assert audit["rescaled"] is False


# --- Base-checkpoint completion mode --------------------------------------
#
# A base model continues the document rather than answering, so it may emit
# further survey blocks of its own. Reading the LAST bracketed array would
# then record a hallucinated block for a question we never asked, attributed
# to our profile -- a silent fabrication that parses cleanly.


def test_completion_mode_reads_the_first_block_not_a_hallucinated_one():
    raw = (" [412, 331, 257]\n\n"
           "Population: 1000 adults in India\n"
           "Question: How often do you watch television?\n"
           "Options:\n1. Daily\n2. Weekly\n3. Never\n"
           "Allocation: [900, 60, 40]")
    counts, reason = parse_allocation(raw, 3, 1000, prefer="first")
    assert reason is None
    assert counts == [412, 331, 257]          # ours, not the invented block


def test_chat_mode_still_reads_the_last_block():
    """Instruct models answer then restate; the last run is the answer."""
    raw = "[100, 200, 700] on reflection I revise this to [150, 250, 600]"
    counts, _ = parse_allocation(raw, 3, 1000, prefer="last")
    assert counts == [150, 250, 600]


def test_base_prompt_exemplars_avoid_anchoring():
    """The few-shot exemplars must not anchor option count or round numbers.

    Both would show up as a model artefact indistinguishable from a finding.
    """
    import json
    import pathlib
    import re

    text = pathlib.Path("prompts/base_completion_prompt.txt").read_text()
    allocs = [json.loads(m) for m in re.findall(r"\[[\d, ]+\]", text)]
    assert len(allocs) == 2
    assert {len(a) for a in allocs} == {3, 5}          # differing K
    assert all(sum(a) == 1000 for a in allocs)
    # No exemplar value is a round hundred: Gemma already favours round
    # numbers, and an exemplar that did too would reinforce it.
    assert all(v % 100 for a in allocs for v in a)


def test_base_prompt_has_no_demographic_conditioning():
    import pathlib

    text = pathlib.Path("prompts/base_completion_prompt.txt").read_text().lower()
    body = text.split("population: {n}")[0]           # the exemplars only
    for term in ["hindu", "muslim", "christian", "sikh", "buddhist", "jain",
                 "brahmin", "caste", "sc/st", "obc", "man", "woman"]:
        assert term not in body, f"exemplar mentions {term!r}"


def test_unbracketed_number_run_is_read_in_completion_mode():
    """Measured on the Mistral base smoke test: '215, 320, 135, 220, 80'.

    Same answer, different punctuation. Reading it invents nothing.
    """
    counts, reason, audit = parse_allocation_detailed(
        "215, 320, 135, 220, 80", 5, 1000, rescale=True,
        prefer="first", allow_unbracketed=True)
    assert reason is None
    assert audit["raw_sum"] == 970            # read verbatim, then rescaled
    assert sum(counts) == 1000
    assert counts[0] == pytest.approx(222, abs=2)


def test_unbracketed_is_off_by_default_so_the_chat_arm_is_unchanged():
    counts, reason = parse_allocation("215, 320, 135, 220, 80", 5, 1000)
    assert counts is None and reason == "no_json"


def test_prose_containing_numbers_is_not_read_as_an_allocation():
    """The narrowness is the point: a line with any other token stays a
    failure, because prose containing K numbers is ambiguous."""
    counts, reason = parse_allocation(
        "About 215, 320, 135, 220 and 80 respondents respectively", 5, 1000,
        rescale=True, prefer="first", allow_unbracketed=True)
    assert counts is None and reason == "no_json"


def test_unbracketed_run_of_wrong_length_is_not_padded():
    counts, reason = parse_allocation(
        "215, 320, 135", 5, 1000, rescale=True, prefer="first",
        allow_unbracketed=True)
    assert counts is None and reason == "no_json"


def test_arm_completeness_is_checked_against_the_plan_not_the_write_count():
    """Regression note, not a unit test of the runner.

    Arm B of the 2x2 is the same checkpoint as arm C. Sharing a slug would
    give it identical record_ids, the resume pass would skip all 10,140
    calls, and the run would report a clean finish over an empty arm. The
    slug carries the prompt mode for exactly this reason.
    """
    from idcollapse.generation import Profile

    p = Profile((("religion", "Muslim"),))
    chat_rid = f"{'m'}:{p.key}:Q10:0"
    base_rid = f"{'m__completionprompt'}:{p.key}:Q10:0"
    assert chat_rid != base_rid


# --- Depth-0 population baseline ------------------------------------------
#
# The model steering vector is p_hat_g - p_hat_pop. Without a generated
# population baseline every model steering vector is undefined, and the
# contest silently falls back to the HUMAN p_pop -- which would make the
# model's steering partly a measure of the human population.


def test_population_profile_has_a_name_not_an_empty_key():
    p = Profile(())
    assert p.depth == 0
    assert p.key == "_population"


def test_population_profile_renders_its_own_phrasing():
    p = Profile(())
    assert describe_profile(p, {"_population": "an average Indian adult"}) == (
        "an average Indian adult")


def test_population_profile_refuses_to_render_as_empty_text():
    """A missing template must fail loudly. An empty profile string would make
    the prompt read 'respondents who are .' and silently measure nothing."""
    with pytest.raises(KeyError):
        describe_profile(Profile(()), {"religion": "a {level} respondent"})


def test_enumerate_profiles_can_produce_the_population_baseline():
    got = enumerate_profiles({"religion": ["Hindu"]}, depths=(0,))
    assert [p.key for p in got] == ["_population"]


# --- Seeding ---------------------------------------------------------------
#
# Two runs of the same cell MUST draw different seeds. If they shared one, a
# "repeat" would regenerate the identical sample, the measured run-to-run
# delta would be exactly zero, and the endpoint calibration would silently
# revert to the uncorrected case -- with no error anywhere.


def _seed_for(config_seed, record_id):
    from idcollapse.generation import prompt_sha256

    return int(prompt_sha256(f"{config_seed}:{record_id}")[:8], 16) % (2 ** 31 - 1)


def test_record_id_carries_the_run_index():
    p = Profile((("religion", "Muslim"),))
    ids = {f"slug:{p.key}:Q10:{run}" for run in range(4)}
    assert len(ids) == 4


def test_repeat_runs_of_one_cell_get_different_seeds():
    p = Profile((("religion", "Muslim"),))
    seeds = {_seed_for(20260916, f"slug:{p.key}:Q10:{run}") for run in range(4)}
    assert len(seeds) == 4, "repeat runs would regenerate an identical sample"


def test_a_single_and_its_pair_get_different_seeds():
    """Shared seeds would correlate their sampling noise and inflate collapse."""
    a = _seed_for(20260916, "slug:religion=Muslim:Q10:0")
    ab = _seed_for(20260916, "slug:religion=Muslim|zone=South:Q10:0")
    assert a != ab


def test_config_seed_controls_the_whole_run():
    """Seeds live in configs/: changing it must change every record's seed."""
    rid = "slug:religion=Muslim:Q10:0"
    assert _seed_for(20260916, rid) != _seed_for(20260917, rid)


# --- The dry run must not touch the live arm --------------------------------
#
# Resume keys on record_id alone, and a dry record carries the same record_id
# as the real call it stands in for. Before the sandbox existed, dry-running an
# arm to preview its cost wrote 600 pseudo-responses into the live depth-0
# directory, and the paid run that followed skipped every one of them --
# fabricated data, clean summary, correct completeness count. This ran for real
# on 2026-09-28 against the primary arm.

ARM = pathlib.Path("results/gen/google_gemma-2-9b-it/depth0")
SANDBOX = pathlib.Path("results/gen/_dry/google_gemma-2-9b-it/depth0")


@pytest.mark.skipif(not ARM.exists(), reason="live arm not present in this checkout")
def test_dry_run_writes_to_the_sandbox_and_leaves_the_live_arm_alone():
    # CANONICAL run files only. The arm also holds the Phase D paraphrase runs, which
    # live in the same directory under their own names and which every analysis filters
    # out by default; counting them here would make `want` depend on how far that
    # generation had got. The contamination the paraphrase axis was designed to avoid
    # showed up first in this line.
    before = {p.name: p.stat().st_mtime_ns
              for p in ARM.glob("run*_canonical.jsonl")}
    assert before, "fixture expects an already-generated depth-0 arm"
    shutil.rmtree(SANDBOX.parent, ignore_errors=True)

    # Ask for two runs MORE than the arm already has, so the expectation is
    # derived from the arm on disk rather than from how many runs it happened
    # to hold the day this test was written.
    want = len(before) + 2
    proc = subprocess.run(
        [sys.executable, "scripts/run_generation.py", "--backend", "dry",
         "--model", "google/gemma-2-9b-it", "--depth", "0",
         "--runs", str(want), "--dimensions", "extended"],
        capture_output=True, text=True, cwd=pathlib.Path.cwd(),
    )
    assert proc.returncode == 0, proc.stderr

    after = {p.name: p.stat().st_mtime_ns
             for p in ARM.glob("run*_canonical.jsonl")}
    assert after == before, "the dry run wrote into the live arm"
    assert list(SANDBOX.glob("*.jsonl")), "the dry run wrote nothing at all"
    # Resume still reads the live arm, so the count excludes what is already
    # generated there -- 30 items per run. That number is the reason to dry-run
    # at all, and a sandbox-only read would call the whole plan new.
    items = 30
    assert (f"planned {2 * items} new calls "
            f"({len(before) * items:,} already on disk)") in proc.stdout, proc.stdout
    # No false INCOMPLETE either: the completeness count spans both trees.
    assert "ERROR" not in proc.stdout + proc.stderr
    shutil.rmtree(SANDBOX.parent, ignore_errors=True)


# --------------------------------------------------------------------------
# the source study's US setup (rennard_atp)
# --------------------------------------------------------------------------

def test_authors_parser_accepts_the_trailing_comma_his_eval_accepts():
    assert authors_parse("[500, 500,]", 2) == [500, 500]
    assert authors_parse("[0500, 500]", 2) is None, "eval rejects leading zeros"


def test_rennard_atp_profile_block_is_his_format_for_prompt():
    pair = Profile((("Gender", "Female"), ("Political Party", "Republican")))
    assert describe_profile_rennard_atp(pair) == (
        "        Feature 1: Gender Female\n"
        "        Feature 2: Political Party Republican\n")
    assert describe_profile_rennard_atp(Profile(())) == (
        "        Feature 1: Average American\n")


def test_rennard_atp_prompt_renders_his_text(monkeypatch):
    """The two prompt files are pinned to the hashes of his fdca6cb strings
    (simulation_config.py SYSTEM_PROMPT, USER_PROMPT_TEMPLATE with two slots
    renamed), and a pair prompt keeps his blank lines and indents."""
    root = pathlib.Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "scripts"))
    from modal_vllm import chat_messages
    from run_generation import PROMPTS, RENNARD_ATP_SYSTEM, load_body, strip_comments

    from idcollapse.generation import prompt_sha256

    monkeypatch.chdir(root)
    body = load_body("chat", "rennard_atp")
    system = strip_comments((PROMPTS / RENNARD_ATP_SYSTEM).read_text())
    assert prompt_sha256(body) == (
        "f0def915e5fa68b836200f97d28fdd6f9cb0a9397bc93820d3088611367e93ca")
    assert prompt_sha256(system) == (
        "3e84cdc51f4fcea07db1bcd63098d0b3257452e029bb8a3a05279e43dd61ef36")
    pair = Profile((("Gender", "Female"), ("Political Party", "Republican")))
    user = body.format(profile_enumerated=describe_profile_rennard_atp(pair),
                       question="Q?", options="    1. Yes\n    2. Refused")
    assert user.startswith(
        "Demographic Profile:\n\n"
        "        Feature 1: Gender Female\n"
        "        Feature 2: Political Party Republican\n\n\n"
        "The Task:\n")
    assert "\nThe Question:\nQ?\n\nOptions:\n    1. Yes\n    2. Refused\n\n" in user
    assert user.endswith("MUST equal exactly 1000.")
    # Gemma has no system role: folded with one space, as Ollama does.
    assert chat_messages("google/gemma-2-9b-it", user, system) == [
        {"role": "user", "content": system + " " + user}]
    assert chat_messages("Qwen/Qwen2.5-7B-Instruct", user, system) == [
        {"role": "system", "content": system}, {"role": "user", "content": user}]
    assert chat_messages("google/gemma-2-9b-it", user) == [
        {"role": "user", "content": user}], "no system prompt: unchanged"


def _natural_table():
    import yaml
    path = pathlib.Path(__file__).resolve().parents[1] / "prompts" / "dimension_templates.yaml"
    return yaml.safe_load(path.read_text())["natural"]


def test_natural_rendering_reads_as_plain_plural_english():
    nat = _natural_table()
    cases = {
        (("religion", "Hindu"), ("gender", "Woman")): "Hindu women",
        (("gender", "Woman"), ("religion", "Hindu")): "Hindu women",
        (("caste_category", "OBC/MBC"), ("religion", "Muslim")): "OBC Muslims",
        (("zone", "South"), ("gender", "Man")): "men from southern India",
        (("caste_category", "SC/ST"), ("zone", "Northeast")):
            "SC/ST people from northeast India",
        (("religion", "Jain"),): "Jains",
        (("caste_category", "Other General"),): "non-Brahmin general-caste people",
    }
    for feats, want in cases.items():
        assert describe_profile_natural(Profile(feats), nat) == want


def test_natural_rendering_covers_every_pilot_profile():
    from idcollapse.recode import PILOT_DIMENSIONS
    nat = _natural_table()
    for p in enumerate_profiles(PILOT_DIMENSIONS, depths=(1, 2)):
        text = describe_profile_natural(p, nat)
        assert "{" not in text and text.strip() == text
