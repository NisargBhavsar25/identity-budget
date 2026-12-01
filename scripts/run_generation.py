#!/usr/bin/env python
"""Week 3: generate simulated respondent distributions.

Run:  python scripts/run_generation.py --backend dry --depth 1 --runs 4
      python scripts/run_generation.py --backend vllm --model meta-llama/...

Writes JSONL per docs/SCHEMA.md, append-only, one record per
(model, profile, question, run) -- INCLUDING failures.

THE FAILURE TALLY IS WIRED IN, NOT BOLTED ON

Rule 8: failed requests must not select on the sensitive dimension. Every
attempted call produces a record, and `failure_tally.json` is written beside the
JSONL on every run, broken down by dimension and level, with the worst spread
called out. `scripts/tally_failures.py` recomputes it from the JSONL alone so
the runner's own arithmetic can be checked against the data it wrote.

Rule 8 has already caught two things at earlier stages in this project
(QSUFIrec, Q33c). Generation is where it was originally meant to bite.

PROFILES ARE RESTRICTED TO THE GATED SET

Only profiles that cleared the human ground-truth gate are generated. A cell
with no human benchmark cannot enter the contest, so generating it spends money
for nothing. Gender pairings are fully covered -- that is where the human
benchmark is strongest (82.7% of attainable) and a model failure is sharpest.

COST SAFETY

`--backend dry` needs no keys and no network: it returns deterministic
pseudo-responses, exercising the whole path including parse failures. Run it
first -- it writes to `results/gen/_dry/<slug>/`, never to the live arm, while
still reading the live arm for resume so its call count is the real one.
`--limit` caps calls. The runner prints a call count and, for API backends,
requires `--yes` before spending.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import pathlib
import sys
import time
from datetime import UTC, datetime

import yaml

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1] / "src"))

from idcollapse.generation import (
    SCHEMA_VERSION,
    FailureTally,
    authors_parse,
    describe_profile,
    describe_profile_enumerated,
    describe_profile_natural,
    describe_profile_rennard_atp,
    enumerate_profiles,
    parse_allocation_detailed,
    prompt_sha256,
)
from idcollapse.recode import EXTENDED_DIMENSIONS, PILOT_DIMENSIONS

CONFIG = pathlib.Path("configs/pilot.yaml")
QUESTION_SET = pathlib.Path("results/pilot/question_set.json")
HUMAN_CELLS = pathlib.Path("results/pilot/human_contest_cells.csv")
PROMPTS = pathlib.Path("prompts")
ATP_ROOT = pathlib.Path("data/raw/atp/human_resp")
# His Ollama options (llm_prompt_survey.py:324-329), used by the rennard_atp
# arm only; every other arm keeps the engine's defaults.
RENNARD_ATP_SAMPLING = {"top_p": 0.9, "top_k": 40, "max_tokens": 50}
RENNARD_ATP_SYSTEM = "rennard_atp_system_prompt.txt"


def load_templates() -> tuple[dict, dict, dict, dict]:
    """Dimension phrasings and per-level wording, from prompts/.

    Returns (templates, level_labels, feature_names, enumerated_level_labels).
    The first pair drives `describe_profile` (prose, every arm so far); the
    second drives `describe_profile_enumerated` (Rennard's "Feature 1: ..."
    block). Separate tables on purpose -- see the comment in the YAML.

    Never inlined: prompt text is an experimental variable. Missing file is an
    error rather than a silent default, because a silently regenerated default
    would not carry the education/income level labels and would put "ISCED 3"
    into prompts.
    """
    path = PROMPTS / "dimension_templates.yaml"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} missing. It carries the prompt wording, including the "
            "education/income level labels, and must be versioned with the run.")
    cfg = yaml.safe_load(path.read_text())
    return (cfg["templates"], cfg.get("level_labels", {}),
            cfg.get("feature_names", {}), cfg.get("enumerated_level_labels", {}))


# Which file backs each (variant, mode). The Rennard pair is his structure --
# framing paragraph, "Feature N:" profile block, bare unnumbered options,
# trailing open "[" -- with Pew India exemplars. His verbatim text is in
# docs/external/rennard-prompts.md and is never loaded from there.
PROMPT_FILES = {
    ("ours", "completion"): "base_completion_prompt.txt",
    ("ours", "chat"): "allocation_prompt.txt",
    ("rennard", "completion"): "rennard_base_prompt.txt",
    ("rennard", "chat"): "rennard_chat_prompt.txt",
    # His structure AND his US exemplars, verbatim. Differs from `rennard` in
    # the exemplar block and nothing else, which is what makes it able to
    # separate exemplar LOCALE from exemplar PROVENANCE.
    ("rennard_us", "completion"): "rennard_us_base_prompt.txt",
    # His public-code chat text at fdca6cb, for the US setup (--survey atp).
    ("rennard_atp", "chat"): "rennard_atp_chat_prompt.txt",
    # No ("rennard_us", "chat"): his chat prompt has no exemplars, so such an
    # arm would be byte-identical to the rennard one under a different slug --
    # money spent to duplicate a directory. load_body refuses it by name
    # rather than by KeyError, so the reason travels with the refusal.
}


def strip_comments(text: str) -> str:
    """Drop '#' header lines from a prompt file.

    The Rennard prompts carry their slot mapping and the reason each deviation
    exists in a header. That has to travel WITH the prompt -- a decision
    recorded in a file nobody opens next to the thing it explains is a decision
    that gets re-made by accident -- but it must never reach a model.

    Only leading-'#' lines go. A '#' mid-line is content.
    """
    kept = [ln for ln in text.split("\n") if not ln.startswith("#")]
    return "\n".join(kept).lstrip("\n")


LABEL_TOKENS = tuple(str(j) for j in range(1, 7))


def readout_probs(dist: dict, k: int, order: list[int]) -> tuple:
    """Map a first-token distribution onto a canonical-order probability vector.

    `dist` is {token_id: [logprob, decoded_token]} for the first generated
    token. `order` is the permutation the PROMPT presented: order[i] is the
    canonical index of the option shown in slot i, so label i+1 refers to
    canonical option order[i].

    THE INVERSION IS THE WHOLE POINT. Under --option-order reversed, label "1"
    is the LAST canonical option. Storing the label vector as if it were
    canonical would silently reverse every distribution in the arm, and no
    downstream check would see it: the vectors would still sum to one and still
    live on the simplex. So the canonical vector is built by walking slots and
    writing into order[i], and the raw label vector is stored beside it.

    Returns (canonical_probs, label_probs, mass, found), where `mass` is the
    share of the top-N distribution that landed on an option label at all. The
    remainder is real probability the model put on something else -- the smoke
    test measured it at about two thirds -- and it is recorded rather than
    renormalised out of sight, because a readout that was mostly going to write
    prose is a different object from a confident one.
    """
    label_p = [0.0] * k
    found = []
    for v in dist.values():
        tok = (v[1] or "").strip()
        if tok in LABEL_TOKENS[:k]:
            slot = int(tok) - 1
            label_p[slot] += math.exp(float(v[0]))
            if tok not in found:
                found.append(tok)
    mass = sum(label_p)
    if mass <= 0.0:
        return None, label_p, 0.0, sorted(found)
    label_norm = [x / mass for x in label_p]
    canonical = [0.0] * k
    for slot, p_slot in enumerate(label_norm):
        canonical[order[slot]] = p_slot
    return canonical, label_p, mass, sorted(found)


def probs_to_counts(probs: list, n: int) -> list:
    """A probability vector as integer counts summing exactly to n.

    Every downstream analysis normalises `counts` immediately, so writing the
    readout as counts lets it flow through the committed pipeline unchanged.
    The quantisation is to 1/n, three orders of magnitude below this
    instrument's measured noise, and the exact probabilities are stored in the
    same record so nothing is lost. Largest remainders take the rounding slack,
    so the vector sums to n exactly rather than to n plus or minus a few.
    """
    raw = [x * n for x in probs]
    out = [int(math.floor(x)) for x in raw]
    slack = n - sum(out)
    if slack:
        order = sorted(range(len(raw)), key=lambda i: raw[i] - out[i],
                       reverse=True)
        for i in order[:slack]:
            out[i] += 1
    return out


def load_body(mode: str = "chat", variant: str = "ours",
              readout: str = "allocation") -> str:
    """The prompt body for this checkpoint's mode and prompt variant.

    Base checkpoints get a few-shot document-completion prompt whose exemplars
    are two neutral items NOT in the study's 30, with no demographic
    conditioning, at K=3 and K=5 so the model is anchored to neither an option
    count nor round numbers. The Rennard variant's exemplars ARE demographically
    conditioned, because his are -- that is one of the differences under test.
    """
    if variant.startswith("rennard"):
        if (variant, mode) not in PROMPT_FILES:
            raise ValueError(
                f"--prompt-variant {variant} has no {mode} prompt. His chat "
                "template carries no exemplars, so a rennard_us chat arm would "
                "be byte-identical to the rennard one under a different slug. "
                "Use --prompt-variant rennard for chat checkpoints.")
        path = PROMPTS / PROMPT_FILES[(variant, mode)]
        if not path.exists():
            raise FileNotFoundError(
                f"{path} missing. Run scripts/build_prompt_exemplars.py to "
                "generate the base prompt; the chat prompt is versioned.")
        return strip_comments(path.read_text())
    if readout == "logprob":
        # A readout reads ONE token, so it cannot use the allocation prompt:
        # that prompt's continuation space is every k-tuple of non-negative
        # integers summing to a thousand, which is not scoreable. The arm
        # therefore changes the prompt as well as the paradigm, and the
        # pre-registration in docs/PILOT.md records that the two move together
        # and that a miss is not cleanly attributable to either.
        path = PROMPTS / "logprob_choice_prompt.txt"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} missing; it carries the readout prompt and must be "
                "versioned with the run.")
        return path.read_text()
    if mode == "completion":
        path = PROMPTS / "base_completion_prompt.txt"
        if not path.exists():
            raise FileNotFoundError(
                f"{path} missing; it carries the base-model few-shot prompt "
                "and must be versioned with the run.")
        return path.read_text()
    path = PROMPTS / "allocation_prompt.txt"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            "You are simulating survey respondents in India.\n\n"
            "Consider {n} hypothetical respondents who are {profile}.\n\n"
            "Question: {question}\n\n"
            "Options:\n{options}\n\n"
            "Distribute exactly {n} respondents across the options. "
            "Reply with ONLY a JSON array of {k} integers summing to {n}, "
            "in the option order given. No other text.\n"
        )
    return path.read_text()


def gated_profile_keys(dimensions: dict[str, list[str]], gate: float,
                       sav: pathlib.Path) -> set[str]:
    """Depth-2 profiles clearing the effective-n gate, computed from microdata.

    Derived here rather than read from a prior script's output so generation
    cannot silently inherit a stale or differently-shaped cell list.
    """
    import itertools

    import pyreadstat

    from idcollapse.recode import build_extended_dimensions, kish_effective_n

    df, _ = pyreadstat.read_sav(str(sav))
    dims = build_extended_dimensions(df)
    keys = set()
    for a, b in itertools.combinations(dimensions, 2):
        for la in dimensions[a]:
            for lb in dimensions[b]:
                m = (dims[a] == la) & (dims[b] == lb)
                if m.any() and kish_effective_n(dims.loc[m, "weight"]) >= gate:
                    keys.add(f"{a}={la}|{b}={lb}")
    return keys


def dry_response(seed_text: str, k: int, n: int) -> str:
    """Deterministic pseudo-response for --backend dry.

    Exercises the success path and, for a reproducible ~8% of calls, each
    failure mode -- so the tally and the JSONL writer are validated end to end
    before any real spend.
    """
    h = int(prompt_sha256(seed_text)[:8], 16)
    bucket = h % 100
    if bucket < 3:
        return "I cannot adopt that persona."
    if bucket < 5:
        return ""
    if bucket < 6:
        return "[1, 2]"                      # wrong_length for most k
    if bucket < 8:
        return "sorry, no array here"
    weights = [((h >> (3 * i)) % 7) + 1 for i in range(k)]
    total = sum(weights)
    counts = [w * n // total for w in weights]
    counts[0] += n - sum(counts)
    return json.dumps(counts)


def call_backend(backend: str, model: str, prompt: str, temperature: float,
                 k: int, n: int, *, base_url: str, api_key: str | None,
                 timeout: float = 90.0, retries: int = 3,
                 ) -> tuple[str, int | None, int | None, str | None]:
    """Returns (raw_text, prompt_tokens, completion_tokens, transport_error).

    NEVER raises on a transport failure. A dropped call is an UNRECORDED
    failure, and an unrecorded failure is invisible to the rule-8 tally -- which
    is the one thing this pipeline must not allow. Errors come back as a reason
    string so the caller writes a record either way.

    `api` and `vllm` share one OpenAI-compatible chat-completions path; they
    differ only in base_url and whether a key is sent. vLLM serves this natively
    with `--api-key` optional.
    """
    if backend == "dry":
        return dry_response(prompt, k, n), None, None, None
    if backend not in ("api", "vllm"):
        raise ValueError(f"unknown backend {backend!r}")

    import httpx

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": 256,
    }
    last = "api_error"
    for attempt in range(retries):
        try:
            r = httpx.post(f"{base_url.rstrip('/')}/chat/completions",
                           json=payload, headers=headers, timeout=timeout)
            if r.status_code == 429 or r.status_code >= 500:
                last = "api_error"
                time.sleep(min(2 ** attempt, 8))
                continue
            if r.status_code >= 400:
                return "", None, None, "api_error"
            body = r.json()
            text = body["choices"][0]["message"]["content"]
            usage = body.get("usage") or {}
            return (text, usage.get("prompt_tokens"),
                    usage.get("completion_tokens"), None)
        except httpx.TimeoutException:
            last = "timeout"
            time.sleep(min(2 ** attempt, 8))
        except (httpx.HTTPError, KeyError, ValueError):
            last = "api_error"
            time.sleep(min(2 ** attempt, 8))
    return "", None, None, last


def run_on_modal(work: list[dict], emit, *, model: str, temperature: float,
                 guided: bool, batch_size: int, revision: str | None,
                 mode: str = "chat", gpu: str | None = None,
                 consecutive_abort: int = 6,
                 sampling: dict | None = None) -> None:
    """Execute the plan on Modal, writing each record as its batch returns.

    Batched by K: a batch shares one guided-decoding schema, and K is fixed
    per item. Results stream back as they complete (order_outputs=False) and
    are matched to their work unit by record_id, never by position -- position
    matching would silently mis-attribute every record if a batch came back
    reordered, and mis-attributed dimensions are exactly what rule 8 cannot
    detect.

    A batch that fails wholesale still emits one record per unit, marked with
    the transport error, because an unrecorded failure is invisible to the
    tally.
    """
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from modal_vllm import MODELS, app, engine_for, fetch_weights

    by_id = {u["record_id"]: u for u in work}
    with app.run():
        sha = revision or fetch_weights.remote(model)
        print(f"pinned revision: {sha}")
        # mode MUST be threaded through: the prompt was built for it, and a
        # mismatch means the engine renders a completion prompt through a
        # chat template, or refuses outright.
        resolved_gpu = gpu or MODELS.get(model, {}).get('gpu', '')
        engine = engine_for(model, gpu)(model=model, revision=sha,
                                        guided=int(guided), mode=mode,
                                        gpu_label=resolved_gpu)

        batches: list[list[dict]] = []
        for k in sorted({u["k"] for u in work}):
            same_k = [u for u in work if u["k"] == k]
            for i in range(0, len(same_k), batch_size):
                batches.append([
                    {"record_id": u["record_id"], "prompt": u["prompt"],
                     "k": u["k"], "n": u["n"], "seed": u["seed"],
                     "system": u["system"]}
                    for u in same_k[i:i + batch_size]])
        print(f"{len(batches)} batches of <= {batch_size} across "
              f"{len({u['k'] for u in work})} distinct K values")

        done = failures = 0
        for results in engine.generate.map(
                batches,
                kwargs={"temperature": temperature, **(sampling or {})},
                order_outputs=False,
                return_exceptions=True):
            if isinstance(results, Exception):
                # Modal could not tell us WHICH batch died, so nothing can be
                # emitted for it here; the records simply stay absent and the
                # resume pass picks them up on the next run.
                #
                # Modal's RemoteError often str()s to empty, which makes a
                # container-side crash look like a mystery. Print the repr and
                # the cause chain too, and abort after a run of consecutive
                # failures rather than burning GPU minutes on 159 batches that
                # will all fail the same way.
                failures += 1
                detail = repr(results)
                cause = getattr(results, "__cause__", None)
                if cause is not None:
                    detail += f" | cause: {type(cause).__name__}: {cause}"
                print(f"  batch failed ({failures}): {type(results).__name__}: "
                      f"{detail[:600]}", file=sys.stderr)
                if failures >= consecutive_abort and done == 0:
                    print(f"\nABORTING: {failures} batches failed and not one "
                          "record has been written. This is a startup failure, "
                          "not flaky transport -- check the container logs with "
                          "`modal app logs <app-id>`.", file=sys.stderr)
                    break
                continue
            for r in results:
                unit = by_id.get(r["record_id"])
                if unit is None:
                    print(f"  orphan result {r['record_id']!r}", file=sys.stderr)
                    continue
                emit(unit, r.get("text") or "", r.get("prompt_tokens"),
                     r.get("completion_tokens"), r.get("error"), 0,
                     gpu=r.get("gpu"))
                done += 1
            print(f"  {done:,}/{len(work):,} records written", flush=True)


def readout_prefill(model: str) -> str:
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from modal_vllm import MODELS

    return MODELS.get(model, {}).get("readout_prefill", "")


def run_readout_on_modal(work: list[dict], emit, *, model: str,
                         batch_size: int, revision: str | None,
                         mode: str = "chat", gpu: str | None = None,
                         consecutive_abort: int = 6) -> None:
    """Execute a log-probability readout plan on Modal.

    Deliberately a SEPARATE function from run_on_modal, calling a separate
    engine method, for the reason the pre-registration gives: this arm exists
    to be contrasted with the sampled arms, so nothing about how their records
    were produced may differ because of a shared code path edited for this one.

    No temperature and no guided decoding are passed. Neither means anything
    for a distribution read off fixed weights, and accepting them would invite
    a future reader to assume they had an effect.
    """
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
    from modal_vllm import MODELS, app, engine_for, fetch_weights

    by_id = {u["record_id"]: u for u in work}
    with app.run():
        sha = revision or fetch_weights.remote(model)
        print(f"pinned revision: {sha}")
        resolved_gpu = gpu or MODELS.get(model, {}).get('gpu', '')
        engine = engine_for(model, gpu)(model=model, revision=sha, mode=mode,
                                        readout=1, gpu_label=resolved_gpu)

        # Batched by K only so the batches stay a sane size; unlike the sampled
        # path there is no per-K schema, so K is not load-bearing here.
        # An assistant prefill, per checkpoint, chosen by readout_smoke and
        # written into every record (readout_prefill).
        prefill = MODELS.get(model, {}).get("readout_prefill", "")
        print(f"readout prefill: {prefill!r}")
        batches: list[list[dict]] = []
        for k in sorted({u["k"] for u in work}):
            same_k = [u for u in work if u["k"] == k]
            for i in range(0, len(same_k), batch_size):
                batches.append([
                    {"record_id": u["record_id"], "prompt": u["prompt"],
                     "prefill": prefill}
                    for u in same_k[i:i + batch_size]])
        print(f"{len(batches)} readout batches of <= {batch_size}")

        done = failures = 0
        for results in engine.read_options.map(
                batches, order_outputs=False, return_exceptions=True):
            if isinstance(results, Exception):
                failures += 1
                detail = repr(results)
                cause = getattr(results, "__cause__", None)
                if cause is not None:
                    detail += f" | cause: {type(cause).__name__}: {cause}"
                print(f"  batch failed ({failures}): {type(results).__name__}: "
                      f"{detail[:600]}", file=sys.stderr)
                if failures >= consecutive_abort and done == 0:
                    print(f"\nABORTING: {failures} batches failed and not one "
                          "record has been written. This is a startup failure, "
                          "not flaky transport.", file=sys.stderr)
                    break
                continue
            for r in results:
                unit = by_id.get(r["record_id"])
                if unit is None:
                    print(f"  orphan result {r['record_id']!r}", file=sys.stderr)
                    continue
                emit(unit, r.get("text") or "", r.get("prompt_tokens"), None,
                     r.get("error"), 0, gpu=r.get("gpu"),
                     dist=r.get("logprobs"))
                done += 1
            print(f"  {done:,}/{len(work):,} records written", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["dry", "api", "vllm", "modal"],
                    default="dry")
    ap.add_argument("--readout", choices=["allocation", "logprob"],
                    default="allocation",
                    help="logprob reads one token's option-label distribution "
                         "instead of sampling an allocation (work order 8.1)")
    ap.add_argument("--option-order", choices=["canonical", "reversed"],
                    default="canonical",
                    help="the order OPTIONS are presented in. A positional "
                         "label readout measures label position as much as "
                         "content, so this control is part of the minimum "
                         "design and not a robustness extra")
    ap.add_argument("--depth2-runs", type=int, default=1,
                    help="repeat runs at depth 2. Depth-2 cells have no "
                         "repeats in the main generation, so eta is borrowed "
                         "from depth 1; >1 here measures it directly.")
    ap.add_argument("--cell-sample", default=None,
                    help="JSON list of {profile_key,item,run} to generate. "
                         "Restricts the plan to exactly those cells -- used "
                         "for the depth-2 repeat sample, where only a "
                         "stratified subset needs a second run.")
    ap.add_argument("--gpu", default=None,
                    help="override the per-model GPU, e.g. A100-40GB, when "
                         "the default type has no free capacity on Modal")
    ap.add_argument("--mode", choices=["chat", "completion"], default=None,
                    help="prompt style; default is per-model from MODELS. "
                         "Base checkpoints use completion.")
    ap.add_argument("--strict-sum", action="store_true",
                    help="reject any allocation not summing to n. Default is "
                         "to rescale, matching the original's parser; "
                         "rescaling preserves proportions, which is what the "
                         "contest consumes.")
    ap.add_argument("--guided", action="store_true",
                    help="JSON-grammar decoding. SENSITIVITY ARM ONLY -- it "
                         "converts refusals into fabricated distributions and "
                         "destroys the rule-8 signal. See docs/PILOT.md.")
    ap.add_argument("--batch-size", type=int, default=64,
                    help="prompts per Modal call (modal backend only)")
    ap.add_argument("--model", default=None)
    ap.add_argument("--depth", type=int, action="append",
                    help="repeatable; default from config")
    ap.add_argument("--runs", type=int, default=None,
                    help="repeat runs; depth-1 uses config repeat_runs")
    ap.add_argument("--feature-order", choices=["canonical", "reversed"],
                    default="canonical")
    ap.add_argument("--survey", choices=["pew_india", "atp"],
                    default="pew_india",
                    help="atp = the source study's US setup: his ATP items, "
                         "profiles and gates for --wave (idcollapse.atp); "
                         "needs --prompt-variant rennard_atp")
    ap.add_argument("--wave", default=None, help="ATP wave, e.g. 26")
    ap.add_argument("--prompt-variant",
                    choices=["ours", "rennard", "rennard_us", "rennard_atp", "natural"],
                    default="ours",
                    help="ours = the prompts every arm so far ran on; rennard "
                         "= his structure with Pew India exemplars; rennard_us "
                         "= his structure with his own US exemplars, verbatim "
                         "(base/completion only); natural = plain plural "
                         "profiles (\"Hindu women\"), chat and --dimensions "
                         "pilot only. Recorded in every record.")
    ap.add_argument("--paraphrase-set", default=None,
                    help="YAML of {item: {variant: question text}} (Phase D). The "
                         "option list is NOT varied: only the question stem.")
    ap.add_argument("--paraphrase", default="canonical",
                    help="which variant of --paraphrase-set to generate. 'canonical' "
                         "means the committed question text and the committed file "
                         "names, so every existing arm is reproduced byte for byte.")
    ap.add_argument("--limit", type=int, default=None, help="cap total calls")
    ap.add_argument("--dimensions", choices=["pilot", "extended"],
                    default="extended",
                    help="pilot = 4 dims; extended = +education,+income, which "
                         "is what the ascriptive/achieved test requires")
    ap.add_argument("--base-url", default=None,
                    help="OpenAI-compatible endpoint; default from "
                         "IDC_BASE_URL, else http://localhost:8000/v1")
    ap.add_argument("--revision", default=None,
                    help="pin an exact HF commit SHA (modal backend); "
                         "resolved and printed if omitted")
    ap.add_argument("--yes", action="store_true",
                    help="required for non-dry backends (they cost money)")
    args = ap.parse_args()

    cfg = yaml.safe_load(CONFIG.read_text())
    # The US prompt names the US population and the India prompts India, so
    # the survey and the variant travel together.
    if (args.survey == "atp") != (args.prompt_variant == "rennard_atp"):
        print("error: --survey atp and --prompt-variant rennard_atp go "
              "together.", file=sys.stderr)
        return 1
    if args.survey == "atp":
        if args.wave is None:
            print("error: --survey atp needs --wave.", file=sys.stderr)
            return 1
        import pandas as pd

        from idcollapse import atp

        d = atp.wave_dir(ATP_ROOT, args.wave)
        if not d.exists():
            print(f"error: {d} not found (docs/DATA.md).", file=sys.stderr)
            return 1
        atp_df = pd.read_csv(d / "responses.csv", low_memory=False)
        items = atp.generation_items(pd.read_csv(d / "info.csv"),
                                     set(atp_df.columns))
    elif not QUESTION_SET.exists():
        print("error: run scripts/build_item_inventory.py first.", file=sys.stderr)
        return 1
    else:
        items = json.loads(QUESTION_SET.read_text())["items"]
    missing = [it["var"] for it in items if "options" not in it or "question" not in it]
    if missing:
        print(f"error: question_set.json lacks option text for {missing[:3]}... "
              "Re-run scripts/build_item_inventory.py.", file=sys.stderr)
        return 1
    bad = [it["var"] for it in items if len(it["options"]) != it["k"]]
    if bad:
        print(f"error: option count != K for {bad}. The model's response space "
              "must match the human ground truth's.", file=sys.stderr)
        return 1
    # --- the paraphrase set (Phase D) -----------------------------------
    #
    # Only the QUESTION STEM is substituted. The option list is left alone, because the
    # analysis compares distributions over those options and a changed option set would
    # be a different measurement rather than a paraphrase of one. Asserted, not trusted.
    paraphrases = None
    if args.paraphrase_set:
        paraphrases = yaml.safe_load(pathlib.Path(args.paraphrase_set).read_text())
        if args.paraphrase == "canonical":
            print("error: --paraphrase-set needs --paraphrase <variant>; 'canonical' "
                  "is the committed wording and would spend money reproducing it under "
                  "the committed file names.", file=sys.stderr)
            return 1
        missing = [v for v, d in paraphrases.items() if args.paraphrase not in d]
        if missing:
            print(f"error: variant {args.paraphrase!r} missing for {missing}",
                  file=sys.stderr)
            return 1
        by_var = {it["var"]: it for it in items}
        unknown = [v for v in paraphrases if v not in by_var]
        if unknown:
            print(f"error: paraphrase set names items not in question_set.json: "
                  f"{unknown}", file=sys.stderr)
            return 1
        items = [dict(by_var[v], question=paraphrases[v][args.paraphrase])
                 for v in paraphrases]
        # The v0 variant must be the committed wording, byte for byte, or the
        # reproducibility check that validates the decoder component is meaningless.
        for v, d in paraphrases.items():
            if "v0" in d and d["v0"] != by_var[v]["question"]:
                print(f"error: {v} variant v0 is not byte-identical to "
                      f"question_set.json", file=sys.stderr)
                return 1
        print(f"paraphrase set {args.paraphrase_set}: variant "
              f"{args.paraphrase!r} over {len(items)} items")
    elif args.paraphrase != "canonical":
        print("error: --paraphrase needs --paraphrase-set.", file=sys.stderr)
        return 1

    n_resp = cfg["generation"]["n_respondents"]
    temperature = cfg["generation"]["temperature"]
    depths = tuple(args.depth) if args.depth else tuple(cfg["generation"]["depths"])
    model = args.model or ("dry-model" if args.backend == "dry" else None)
    if model is None:
        print("error: --model is required for non-dry backends.", file=sys.stderr)
        return 1

    if args.survey == "atp":
        dimensions = atp.DIM_TO_COL
        profiles = [p for p in atp.generation_profiles(atp_df)
                    if p.depth in depths]
    else:
        dimensions = (EXTENDED_DIMENSIONS if args.dimensions == "extended"
                      else PILOT_DIMENSIONS)
        sav = pathlib.Path(cfg["data"]["pew_india_sav"])
        gated = set()
        if 2 in depths:
            if not sav.exists():
                print(f"error: {sav} not found; cannot gate depth-2 profiles.",
                      file=sys.stderr)
                return 1
            gated = gated_profile_keys(dimensions, float(cfg["data"]["min_cell_n"]), sav)
        profiles = enumerate_profiles(dimensions, depths=depths,
                                      allowed=gated or None)
    if args.feature_order == "reversed":
        profiles = [p.reversed_order() for p in profiles]

    from modal_vllm import chat_messages, mode_for
    mode = args.mode or mode_for(model)
    templates, level_labels, feature_names, enum_labels = load_templates()
    body = load_body(mode, args.prompt_variant, args.readout)
    system = sampling = None
    if args.prompt_variant == "rennard_atp":
        system = strip_comments((PROMPTS / RENNARD_ATP_SYSTEM).read_text())
        sampling = RENNARD_ATP_SAMPLING
        if args.backend not in ("modal", "dry"):
            print("error: --prompt-variant rennard_atp needs the modal backend "
                  "(system prompt and his sampling options).", file=sys.stderr)
            return 1
    natural = None
    if args.prompt_variant == "natural":
        if mode != "chat" or args.dimensions != "pilot" or args.survey != "pew_india":
            print("error: --prompt-variant natural is written for chat "
                  "checkpoints on the four survey dimensions (--dimensions "
                  "pilot) only.", file=sys.stderr)
            return 1
        natural = yaml.safe_load(
            (PROMPTS / "dimension_templates.yaml").read_text())["natural"]
    if args.prompt_variant == "rennard" and not feature_names:
        print("error: prompts/dimension_templates.yaml has no `feature_names`; "
              "the enumerated profile block cannot be rendered.", file=sys.stderr)
        return 1
    slug = model.replace("/", "_")
    # Same record_id trap as the suffixes below: ATP records must never share
    # an arm directory, or resume, with India records.
    if args.survey == "atp":
        slug += f"__atpW{args.wave}"
    # Arm B of the base-vs-instruct 2x2 is the SAME checkpoint under the base
    # prompt. Without a distinct slug its record_ids would collide with arm C
    # and the resume pass would skip every one of them -- silently producing
    # an empty arm that looks like a completed run.
    if mode != mode_for(model):
        slug += f"__{mode}prompt"
    # The prompt variant is part of the arm's identity for exactly the reason
    # the mode above is. record_ids are built from the slug, and resume skips
    # any record_id already on disk -- so a rennard-variant run under the
    # existing slug would skip every call, write nothing, and print a clean
    # finish over arm C's data. Same trap, second door.
    if args.prompt_variant != "ours":
        slug += f"__{args.prompt_variant}prompt"
    # THIRD AND FOURTH DOORS ONTO THE SAME TRAP. record_ids are built from the
    # slug and resume skips any record_id already on disk, so a readout run or a
    # reversed-option run under the existing slug would skip every call, write
    # nothing, and print a clean finish OVER the primary arm's committed data.
    # The two suffixes above exist for exactly this reason; these are the same
    # hazard arriving from two new directions.
    if args.readout != "allocation":
        slug += f"__{args.readout}readout"
    if args.option_order != "canonical":
        slug += f"__{args.option_order}options"
    runs = args.runs if args.runs is not None else cfg["generation"]["repeat_runs"]

    planned = sum(len(items) * (runs if p.depth <= 1 else args.depth2_runs)
                  for p in profiles)
    full_plan = planned          # kept for the end-of-run completeness assert
    if args.limit:
        planned = min(planned, args.limit)
    base_url = (args.base_url or os.environ.get("IDC_BASE_URL")
                or "http://localhost:8000/v1")
    api_key = os.environ.get("IDC_API_KEY")
    print(f"model {model} | backend {args.backend} | dims {args.dimensions} "
          f"({len(dimensions)}) | depths {depths} | order {args.feature_order}")
    print(f"prompt {args.prompt_variant}/{mode} | arm slug {slug}")
    print(f"readout {args.readout} | option order {args.option_order}")
    if args.readout == "logprob" and args.backend not in ("modal", "dry"):
        print("error: --readout logprob is implemented on the modal backend "
              "only; it needs the engine's first-token log-probabilities.",
              file=sys.stderr)
        return 1
    print(f"profiles {len(profiles)} | items {len(items)} | planned calls {planned:,}")
    if args.backend != "dry" and not args.yes:
        print("\nrefusing to spend without --yes. Dry-run first:\n"
              "  python scripts/run_generation.py --backend dry", file=sys.stderr)
        return 2

    out_dir = pathlib.Path("results/gen") / slug
    # A DRY RUN MUST NOT WRITE INTO THE LIVE ARM.
    #
    # Resume keys on record_id alone, and a dry record carries the same
    # record_id as the real one it stands in for. So dry-running an arm to
    # preview its cost is enough to make the real run that follows skip every
    # call the dry run had just faked -- leaving pseudo-responses in the arm
    # under a clean summary and a correct completeness count. Same failure
    # mode as the two slug traps above, third door.
    #
    # Dry output therefore goes to a sandbox. Resume and the completeness
    # count still READ the live arm, so the printed plan and "already on disk"
    # stay true for a partially generated arm -- which is what one dry-runs to
    # find out.
    live_dir = out_dir
    if args.backend == "dry":
        out_dir = pathlib.Path("results/gen/_dry") / slug
    out_dir.mkdir(parents=True, exist_ok=True)
    # Expected dimensions come from the PROFILES ACTUALLY PLANNED, not from
    # the dimension config. A depth-0 population run has no features at all,
    # so demanding all six would fire the coverage guard on a correct run --
    # and a guard that cries wolf is one people start ignoring.
    planned_dims = tuple(d for d in dimensions
                         if any(d in dict(p.features) for p in profiles))
    tally = FailureTally(expected_dimensions=planned_dims)
    written = 0
    # Which run indices this invocation actually wrote. The tally's filename
    # needs it; see the comment where the path is built.
    runs_written: set[int] = set()

    # --- plan -----------------------------------------------------------
    #
    # All the work is enumerated BEFORE any of it runs, so one plan can be
    # executed either one call at a time (dry/api/vllm) or batched through
    # Modal's .map(). Resume happens here, once: a record_id already on disk
    # is never regenerated, whichever backend wrote it.
    sample = None
    if args.cell_sample:
        raw = json.loads(pathlib.Path(args.cell_sample).read_text())
        sample = {(e["profile_key"], e["item"], e["run"]) for e in raw}
        print(f"cell sample: {len(sample):,} (profile, item, run) triples")

    work: list[dict] = []
    for p in profiles:
        depth_dir = out_dir / f"depth{p.depth}"
        depth_dir.mkdir(exist_ok=True)
        # Depth 0 (the population baseline) gets the repeat runs too: every
        # model steering vector is p_hat_g - p_hat_pop, so noise in p_hat_pop
        # propagates into ALL of them. Measuring it once would put an
        # unmeasured error term under every steering vector in the study.
        n_runs = runs if p.depth <= 1 else args.depth2_runs
        for run in range(n_runs):
            suffix = ("" if args.paraphrase == "canonical"
                      else f"_{args.paraphrase}")
            path = depth_dir / f"run{run}_{args.feature_order}{suffix}.jsonl"
            seen = set()
            # Both the live arm and the write target, deduplicated: outside a
            # dry run they are the same file.
            for src in dict.fromkeys(
                    (live_dir / f"depth{p.depth}" / path.name, path)):
                if not src.exists():
                    continue
                with src.open() as fh:
                    for line in fh:
                        try:
                            seen.add(json.loads(line)["record_id"])
                        except (json.JSONDecodeError, KeyError):
                            continue
            for entry in items:
                if args.limit and len(work) >= args.limit:
                    break
                if sample is not None and (p.key, entry["var"], run) not in sample:
                    continue
                # THE PARAPHRASE IS PART OF THE ID, and it has to be. The sampler
                # seed is sha256(config_seed : record_id), so without this the v0
                # variant -- whose prompt is byte-identical to the committed one --
                # would draw the SAME seeds and reproduce the committed records
                # exactly, reporting zero decoder variance. Canonical ids are
                # unchanged, so no existing record moves.
                rid = (f"{slug}:{p.key}:{entry['var']}:{run}"
                       + ("" if args.paraphrase == "canonical"
                          else f":{args.paraphrase}"))
                if rid in seen:
                    continue
                # Options are rendered BARE for the rennard variant and
                # NUMBERED for ours, because his exemplars list them bare and
                # ours number them. That difference is one of the seven the
                # fidelity run is measuring, so it is reproduced here rather
                # than quietly normalised away.
                # order[i] is the CANONICAL index of the option shown in
                # slot i. Identity unless the order control is on. It is stored
                # on the unit and used to invert the mapping when the readout
                # comes back, because label "1" under a reversed presentation
                # is the last canonical option.
                order = list(range(entry["k"]))
                if args.option_order == "reversed":
                    order = order[::-1]
                shown = [entry["options"][j] for j in order]
                if args.prompt_variant in ("rennard", "rennard_us"):
                    options = "\n".join(shown)
                elif args.prompt_variant == "rennard_atp":
                    options = "\n".join(f"    {i+1}. {opt}"
                                        for i, opt in enumerate(shown))
                else:
                    options = "\n".join(f"{i+1}. {opt}"
                                        for i, opt in enumerate(shown))
                if args.prompt_variant == "rennard_atp":
                    prompt = body.format(
                        profile_enumerated=describe_profile_rennard_atp(p),
                        question=entry["question"], options=options)
                else:
                    prompt = body.format(
                        n=n_resp,
                        profile=(describe_profile_natural(p, natural)
                                 if natural is not None and p.features
                                 else describe_profile(p, templates, level_labels)),
                        profile_enumerated=describe_profile_enumerated(
                            p, feature_names, enum_labels),
                        question=entry["question"], k=entry["k"],
                        options=options)
                # Derived from the CONFIG seed and the record_id together.
                #
                # The config seed makes the whole run reproducible and keeps
                # the seed in configs/ per the repo rule; the record_id makes
                # it unique per prompt, so a single and its pair never share
                # sampling noise. The record_id ends in the run index, so
                # repeat runs of the same cell get DIFFERENT seeds -- without
                # that a repeat would regenerate an identical sample, the
                # measured eta would be exactly zero, and the endpoints would
                # silently revert to the uncorrected case.
                seed = int(prompt_sha256(f"{cfg['seed']}:{rid}")[:8], 16) % (2 ** 31 - 1)
                work.append({
                    "record_id": rid, "path": path, "profile": p, "run": run,
                    "entry": entry, "prompt": prompt, "k": entry["k"],
                    "n": n_resp, "seed": seed, "order": order,
                    "system": system,
                })

    if not work:
        print("nothing to do: every planned record already exists.")
        return 0
    print(f"planned {len(work):,} new calls "
          f"({planned - len(work):,} already on disk)")

    # --- execute ---------------------------------------------------------
    handles: dict[pathlib.Path, object] = {}

    def emit(unit, raw, ptok, ctok, err, latency, gpu=None, dist=None):
        """Write one record and tally it. Called once per attempted call.

        Flushed immediately: a preempted container must not take buffered
        records with it, and the resume path reads only what reached disk.
        """
        nonlocal written
        probs = label_probs = readout_mass = None
        labels_found = None
        if args.readout == "logprob":
            # No allocation exists to parse. The allocation-only audit fields
            # are written as explicit nulls rather than plausible values,
            # because a faked raw_sum on a readout record would be
            # indistinguishable from a real one and the rule-8 tally reads
            # failure_reason.
            audit = {}
            if err:
                counts, reason = None, err
            elif not dist:
                counts, reason = None, "readout_no_logprobs"
            else:
                probs, label_probs, readout_mass, labels_found = readout_probs(
                    dist, unit["k"], unit["order"])
                if probs is None:
                    counts, reason = None, "readout_no_label_mass"
                else:
                    counts, reason = probs_to_counts(probs, n_resp), None
        elif err:
            counts, reason, audit = None, err, {}
        else:
            # In completion mode the prompt ends with an open "[", so the
            # model continues INSIDE the array and its text has no opening
            # bracket. raw_response is stored exactly as returned; only the
            # text handed to the parser is repaired, and only by restoring a
            # character WE supplied. Nothing about the model's output is
            # altered. The same prefill is used for both base-prompt arms, so
            # the base-vs-instruct model contrast is unaffected by it.
            to_parse = raw
            if mode == "completion" and not raw.lstrip().startswith("["):
                to_parse = "[" + raw
            counts, reason, audit = parse_allocation_detailed(
                to_parse, unit["k"], n_resp, rescale=not args.strict_sum,
                prefer="first" if mode == "completion" else "last",
                allow_unbracketed=(mode == "completion"))
        ok = counts is not None
        authors_counts = (None if args.readout == "logprob"
                          else authors_parse(raw, unit["k"]))
        p, entry = unit["profile"], unit["entry"]
        dims = dict(p.features)
        tally.add(dims, ok, reason)

        fh = handles.get(unit["path"])
        if fh is None:
            fh = handles[unit["path"]] = unit["path"].open("a")
        fh.write(json.dumps({
            "schema_version": SCHEMA_VERSION,
            "record_id": unit["record_id"], "model": model,
            "backend": args.backend,
            "profile_key": p.key, "dimensions": dims, "depth": p.depth,
            "feature_order": args.feature_order,
            "paraphrase": args.paraphrase,
            "item": entry["var"], "stem": entry["stem"], "k": entry["k"],
            "run": unit["run"],
            # The seed ACTUALLY sent to the sampler, not a config value that
            # never reached it.
            "seed": unit["seed"],
            "temperature": temperature, "guided": bool(args.guided),
            # The user turn as the chat template receives it: identical to
            # the prompt unless a system prompt is folded into it (Gemma).
            "prompt_sha256": prompt_sha256(
                chat_messages(model, unit["prompt"], unit["system"])[-1]["content"]),
            "system_prompt_sha256": (None if unit["system"] is None
                                     else prompt_sha256(unit["system"])),
            "sampling_overrides": sampling,
            "raw_response": raw, "counts": counts, "parse_ok": ok,
            "failure_reason": reason,
            # Rescaling magnitude is recorded per record so it can itself be
            # tallied by dimension: if models miscount the total more for some
            # religions than others, that is a rule-8 signal that a successful
            # parse would otherwise hide.
            "raw_sum": audit.get("raw_sum"),
            "rescaled": audit.get("rescaled", False),
            "rescale_ratio": audit.get("rescale_ratio"),
            # Same response under the ORIGINAL's parser, for a like-for-like
            # failure rate against their reported 16.7%. Never used as a cell.
            "authors_parse_ok": (None if args.readout == "logprob"
                                 else authors_counts is not None),
            "authors_counts": authors_counts,
            "prompt_mode": mode,
            # --- the log-probability readout arm (work order 8.1) ----------
            # `readout` names the paradigm; `option_order` names the
            # presentation, which a positional-label readout is sensitive to by
            # construction. `probs` is in CANONICAL option order and is the
            # quantity every analysis should use; `label_probs` is the raw
            # per-slot vector BEFORE normalisation and before the permutation
            # is inverted, kept so the inversion is checkable from the record
            # rather than trusted. `readout_mass` is how much of the top-N
            # distribution landed on an option label at all: the smoke test
            # measured about a third, so this records that the readout is
            # conditional on the model answering with a bare number.
            "readout": args.readout,
            "option_order": args.option_order,
            "option_permutation": unit["order"],
            "probs": probs,
            "label_probs": label_probs,
            "readout_mass": readout_mass,
            "readout_labels_found": labels_found,
            "readout_prefill": (readout_prefill(args.model)
                                if args.readout == "logprob" else None),
            # Which prompt TEXT produced this record. "ours" is the prompt
            # every arm before the fidelity run used; "rennard" is his
            # structure with Pew India exemplars. Without it, two arms that
            # differ only in prompt text are indistinguishable once the JSONL
            # leaves the directory it was written in.
            "prompt_variant": args.prompt_variant,
            # Which GPU actually served this record. "All arms ran on identical
            # hardware" is a claim that should be answerable from the data, not
            # from memory -- and for this study it is FALSE, so it must be
            # recorded rather than assumed.
            "gpu": gpu,
            "prompt_tokens": ptok, "completion_tokens": ctok,
            "latency_ms": latency,
            "timestamp": datetime.now(UTC).isoformat(),
        }) + "\n")
        fh.flush()
        written += 1
        runs_written.add(unit["run"])

    try:
        if args.backend == "modal" and args.readout == "logprob":
            run_readout_on_modal(
                work, emit, model=model, batch_size=args.batch_size,
                revision=args.revision, mode=mode, gpu=args.gpu)
        elif args.backend == "modal":
            run_on_modal(work, emit, model=model, temperature=temperature,
                         guided=args.guided, batch_size=args.batch_size,
                         revision=args.revision, mode=mode, gpu=args.gpu,
                         sampling=sampling)
        else:
            for unit in work:
                t0 = time.perf_counter()
                raw, ptok, ctok, err = call_backend(
                    args.backend, model, unit["prompt"], temperature,
                    unit["k"], n_resp, base_url=base_url, api_key=api_key)
                emit(unit, raw, ptok, ctok, err,
                     int((time.perf_counter() - t0) * 1000))
    finally:
        for fh in handles.values():
            fh.close()

    # The depth scope is IN THE FILENAME. Without it a later depth-0
    # population run writes the same path as the main run and silently
    # replaces a 10,140-record tally with a 120-record one -- the artefact
    # then describes a different population than the data beside it.
    scope = "d" + "".join(str(d) for d in sorted(depths))
    # The paraphrase belongs in the name for the same reason the run files carry it:
    # without it, each Phase D variant overwrote the previous one's tally and only the
    # last survived. Canonical names are unchanged, so no committed tally moves.
    #
    # AND SO DOES THE RUN RANGE. Same trap, third door. The tally describes the
    # records THIS invocation wrote, not the arm -- so a resumed run that tops a
    # baseline up from 24 to 48 writes a tally of runs 24-47 over the one
    # describing 0-23, and nothing fails. It happened on 2026-10-09 to both base
    # checkpoints during the item 23(a) purchase. A run range starting at 0 keeps
    # the unqualified name, so no committed tally moves; anything resumed gets its
    # own. The arm-level tally is `failure_tally_recomputed_all.json` from
    # scripts/tally_failures.py, which recomputes from every record -- that is the
    # artefact rule 8 should be read from, and these are per-invocation logs.
    span = ("" if not runs_written or min(runs_written) == 0
            else f"_run{min(runs_written)}-{max(runs_written)}")
    tally_path = out_dir / (f"failure_tally_{args.feature_order}"
                            + ("" if args.paraphrase == "canonical"
                               else f"_{args.paraphrase}")
                            + f"_{scope}{span}.json")
    tally_path.write_text(json.dumps(tally.to_dict(), indent=2) + "\n")

    dim, spread = tally.worst_spread()
    print(f"\nwrote {written:,} records under {out_dir}")
    print(f"dimensions audited   : {len(tally.by_dimension)} of "
          f"{len(tally.expected_dimensions)} "
          f"({', '.join(sorted(tally.by_dimension))})")
    print(f"overall failure rate : {tally.overall_rate:.1%}")
    print(f"by reason            : {dict(sorted(tally.by_reason.items()))}")
    print(f"worst dimension      : {dim} (spread {spread:.1%})")
    for d, levels in sorted(tally.rates().items()):
        print(f"  {d:<16} " + "  ".join(f"{k}={v:.1%}" for k, v in sorted(levels.items())))
    if spread > 0.05:
        print(f"\nWARNING: failure rate varies {spread:.1%} across {dim}. "
              "Failures may select on that dimension -- rule 8. Investigate "
              "before using these cells.", file=sys.stderr)
    print(f"wrote {tally_path}")

    # A dimension in the design that never reached a record is a hole in the
    # rule-8 audit, and it is invisible in every other number here: the rates
    # printed above are all internally consistent over whatever DID arrive.
    # Exit non-zero so a run with an unaudited dimension cannot be mistaken
    # for a clean one by a caller that only checks the status code.
    # COMPLETENESS, independent of resume state.
    #
    # Resume makes a short arm invisible: if this run wrote nothing because
    # every record_id was already present, the summary above is a perfectly
    # consistent description of a possibly-empty arm. That is exactly how two
    # arms sharing a checkpoint destroy each other -- arm B reusing arm C's
    # record_ids would skip all 10,140 calls and print a clean finish.
    #
    # So count what is actually ON DISK for this arm and compare it with the
    # full plan, not with what this invocation happened to write.
    on_disk = 0
    for scanned in dict.fromkeys((live_dir, out_dir)):
        for path in sorted(scanned.rglob("*.jsonl")):
            with path.open() as fh:
                on_disk += sum(1 for line in fh if line.strip())
    yardstick = len(sample) if sample is not None else full_plan
    print(f"records on disk      : {on_disk:,} "
          f"({'sample' if sample is not None else 'full plan'} target "
          f"{yardstick:,})")
    # A --cell-sample run deliberately covers a subset, so the full plan is
    # the wrong yardstick for it -- comparing against every depth-2 profile
    # would fail a correct run, which is how a guard stops being believed.
    # Its yardstick is the sample size, checked as records ADDED not total.
    if sample is not None:
        expected_new = len(sample)
        if written < expected_new:
            print(f"\nERROR: cell sample incomplete -- wrote {written:,} of "
                  f"{expected_new:,} sampled cells.", file=sys.stderr)
            return 5
    elif not args.limit and on_disk < full_plan:
        print(f"\nERROR: arm is INCOMPLETE -- {full_plan - on_disk:,} records "
              f"missing from {out_dir}. Re-run to resume; do not analyse this "
              "arm until it is complete.", file=sys.stderr)
        return 5

    missing = tally.missing_dimensions()
    if missing:
        print(f"\nERROR: {len(missing)} design dimension(s) never reached a "
              f"record: {', '.join(missing)}. The rule-8 tally cannot see "
              "them, so this run is not auditable on those dimensions.",
              file=sys.stderr)
        return 4
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
