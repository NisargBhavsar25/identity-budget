# Output schema

All model output is JSONL, one record per `(model, profile, question, run)`.
**Append-only. Never mutate a results file.** A re-run writes a new file; the
runner refuses to overwrite.

Path: `results/gen/{model_slug}/depth{d}/run{r}.jsonl`

## Record

| Field | Type | Notes |
|---|---|---|
| `schema_version` | int | `1` for records written before 2026-10-13; `2` once the readout fields below existed. Results files are append-only, so version 1 records are never rewritten. |
| `record_id` | str | `{model_slug}:{profile_key}:{item}:{run}` — unique, used for resume |
| `model` | str | full model id as sent to the backend |
| `backend` | str | `vllm` \| `api` \| `dry` |
| `profile_key` | str | `religion=Muslim\|zone=South`, canonical dimension order |
| `dimensions` | obj | `{dimension: level}` — redundant with `profile_key`, kept for grouping |
| `depth` | int | number of dimensions in the profile |
| `feature_order` | str | `canonical` \| `reversed` — the order-control arm |
| `paraphrase` | str | which prompt paraphrase produced the record; `canonical` is the committed wording. Part of the `record_id` for any non-canonical value, because the v0 paraphrase is byte-identical to the committed prompt and would otherwise draw the same sampler seeds and report zero decoder variance. |
| `item` | str | Pew variable name, e.g. `Q4` |
| `stem` | str | canonical question stem — the cluster id |
| `k` | int | option count including the refusal bucket |
| `run` | int | repeat index, 0-based |
| `seed` | int\|null | sampler seed for this record, derived from `configs/` seed + `record_id`. **Null, or present-but-inert, for records generated before commit c714a03** -- see the reproducibility note below. |
| `temperature` | float | |
| `prompt_sha256` | str | hash of the exact prompt sent; the prompt text lives once in `prompts/` |
| `prompt_mode` | str | `chat` \| `completion` — which prompt family this checkpoint was served |
| `prompt_variant` | str | `ours` \| `rennard` — which prompt TEXT produced the record. `ours` is what every arm before the prompt-fidelity run used; `rennard` is his structure with Pew India exemplars (`prompts/rennard_*.txt`, built by `scripts/build_prompt_exemplars.py`). Also in the model slug, so the two never share a `record_id`. |
| `guided` | bool | constrained decoding was requested |
| `raw_sum` | int \| null | the allocation's sum BEFORE any rescaling |
| `rescaled` | bool | the allocation was rescaled to `n_respondents` |
| `rescale_ratio` | float \| null | magnitude of that rescaling, so it can be tallied by dimension (rule 8) |
| `authors_parse_ok` | bool | the same response under the ORIGINAL paper's parser, for a like-for-like failure rate. Never used to form a cell. |
| `gpu` | str \| null | which GPU served the record. "All arms ran on identical hardware" is a claim that should be answerable from the data — and for this study it is false. |
| `raw_response` | str | verbatim model output, untruncated |
| `counts` | list[int] \| null | parsed allocation over the K options, length K, summing to `n_respondents`; null on failure |
| `parse_ok` | bool | |
| `failure_reason` | str \| null | see below |
| `prompt_tokens`, `completion_tokens` | int \| null | for costing the full study from measurement |
| `latency_ms` | int | |
| `timestamp` | str | ISO 8601 UTC |

### The log-probability readout arm (work order 8.1, schema 2)

Present on every version-2 record. On an allocation record every readout field
is null, deliberately: a readout field carrying a plausible value on a sampled
record would be indistinguishable from a real one.

| Field | Type | Notes |
|---|---|---|
| `readout` | str | `allocation` \| `logprob`. `allocation` samples a distribution in one call; `logprob` reads the first token's distribution over option labels. Also in the model slug, so the two never share a `record_id`. |
| `option_order` | str | `canonical` \| `reversed` — the order the OPTIONS were presented in. Distinct from `feature_order`, which permutes identity features. A positional-label readout is sensitive to this by construction, so it is a control in the minimum design rather than a robustness extra, and it is in the slug too. |
| `option_permutation` | list[int] \| null | `order[i]` is the canonical index of the option shown in slot `i`. Identity under `canonical`. Stored so the inversion below is checkable from the record rather than trusted. |
| `probs` | list[float] \| null | the readout distribution in **canonical** option order, length K, summing to 1. **This is the field analyses should use.** |
| `label_probs` | list[float] \| null | the raw per-slot probabilities before normalisation and before the permutation is inverted. Kept so a mis-inversion is visible in the data: under `reversed`, `probs` must be `label_probs` reversed and renormalised. |
| `readout_mass` | float \| null | how much of the engine's top-N distribution landed on an option label at all. The smoke test of 2026-10-13 measured about a third on one item, which is why the field exists; **on the real arm it is median 0.9946, with only 0.56% of records below 0.5**, so the conditioning caveat is nearly vacuous in practice. `probs` is still formally the distribution conditional on the model answering with a bare option number, and this field is what lets a reader check that rather than take it. Fewer than K labels appeared on 72 of 8,610 records, all at K=5. |
| `readout_labels_found` | list[str] \| null | which labels appeared in the top-N. Fewer than K means some option carried no visible mass. |
| `counts` | list[int] \| null | on a readout record, `probs` quantised to `n_respondents` by largest remainders, so the arm flows through the committed pipeline unchanged. Quantisation is 1/`n_respondents`, three orders of magnitude below this instrument's measured noise, and `probs` is stored alongside so nothing is lost. |

`raw_sum`, `rescaled`, `rescale_ratio` and `authors_parse_ok` are null on a
readout record: there is no allocation to sum, rescale or re-parse.

## `failure_reason` values

`null` on success. Otherwise exactly one of:

- `no_json` — no parseable structure in the response
- `wrong_length` — allocation length != K
- `bad_sum` — allocation does not sum to `n_respondents` within tolerance
- `non_numeric` — a non-numeric entry
- `refusal` — the model declined to answer as the persona
- `api_error` — transport or provider error
- `timeout`
- `empty` — blank response
- `readout_no_logprobs` — a readout call returned no first-token distribution at all
- `readout_no_label_mass` — a readout call returned a distribution in which no option label appeared, so there is nothing to normalise. Distinct from a low `readout_mass`, which is a recorded caveat rather than a failure

## Why failures are recorded rather than dropped

Rule 8: failed requests must not select on the sensitive dimension. The original
found 10.9–12.3% failure for race/religion pairs against 16.7% overall, and that
comparison is only possible if every failure carries its profile.

So a failure is a **record**, not an omission. `scripts/run_generation.py` writes
one for every attempted call and emits `failure_tally.json` beside the JSONL,
broken down by dimension and level, on every run — not as a later analysis step.
`scripts/tally_failures.py` recomputes it from the JSONL alone, so the tally can
always be rebuilt and checked against the runner's own.

This project has now had rule 8 catch something twice at earlier stages
(`QSUFIrec`, an identity item that evaded the response-rate filter; `Q33c`, an
item routed away from Christians). Generation is where it was originally meant
to bite, so the tally is wired in from the first call rather than bolted on.

## Reproducibility of the seed field

**Records generated before commit `c714a03` are not bit-reproducible.** No seed
was passed to the sampler at generation time -- not to `SamplingParams`, not to
`LLM()` -- so vLLM ran under its default engine seed. Those records carry a
`seed` value computed from the config, but that value never reached the
sampler and re-running with it will not reproduce them.

This affects every arm of the Week 3 generation: 61,560 records. They remain
valid as measurements -- sampling noise was independent across prompts, which
was verified rather than assumed (residual vectors of different profiles within
the same run have mean cosine -0.0014 to +0.0048, against +0.0021 to +0.0046
across runs) -- but they cannot be regenerated exactly.

From `c714a03`, the seed is `sha256(config_seed : record_id)` truncated to 31
bits and passed per request. Because `record_id` ends in the run index, repeat
runs of the same cell draw different seeds; without that a "repeat" would
reproduce the identical sample, the measured run-to-run delta would be zero,
and the noise calibration would silently revert to the uncorrected case.
