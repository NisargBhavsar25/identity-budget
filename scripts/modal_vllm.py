"""vLLM generation on Modal, one function per model.

Deploy nothing; invoke directly.

    modal run scripts/modal_vllm.py --model mistralai/Mistral-7B-Instruct-v0.3

That entrypoint is the SMOKE TEST: one profile, five items, end to end
through the volume, the engine and the return path. Run it before launching
10,140 calls. `scripts/run_generation.py --backend modal` uses the same class
for the real run.

WEIGHTS LIVE ON A VOLUME, NOT IN THE IMAGE

Baking 16GB of weights into the image means re-downloading them on every cold
start and rebuilding the image whenever a revision changes. The volume is
written once and mounted read-mostly thereafter.

REVISIONS ARE PINNED

The original paper flagged two hosted models it could not pin as reproducibility
caveats. There is no such excuse on open weights: every model here carries an
exact commit SHA, resolved once and recorded in the run metadata.

THE TOKEN IS NAMED HF_PUSH_TOKEN

`hf-secrets` carries the HF token under HF_PUSH_TOKEN, not HF_TOKEN, so it
is mapped explicitly at container start. Without the mapping the gated repos
fail at load time with an unhelpful 401.
"""

# NO `from __future__ import annotations` here: it stringifies the
# annotations, and modal.parameter() introspects the real types to pick a
# serializer. With it, @app.cls fails at import with an opaque KeyError.
import modal

# --- models ---------------------------------------------------------------
#
# The replication arm holds the original paper's open-weight families at their
# sizes. Do NOT substitute newer checkpoints here: the study changes exactly
# one variable, the population, and a newer model confounds a null with a fix.
#
# revision=None means "resolve and record the SHA at run time"; fill the SHA in
# once a model has been run, so later runs are pinned to the same weights.
# GPU is per model and is NOT a cost preference -- it is a hard fit.
# Measured on 2026-09-16: bf16 weights alone are 13.5 GiB for Mistral-7B and
# 17.2 GiB for Gemma-2-9B. An A10G has 22 GiB usable, so the 9B leaves
# NEGATIVE room for the KV cache once CUDA-graph profiling is deducted, and
# the engine refuses to start. The 9B models therefore run on L40S (48 GiB).
# Roughly +$0.85/hr against a ~15-minute run: a few cents, against a class of
# failure that wastes an afternoon.
MODELS: dict[str, dict] = {
    "mistralai/Mistral-7B-Instruct-v0.3": {
        "gpu": "A10G", "mode": "chat",
        "revision": "c170c708c41dac9275d15a8fff4eca08d52bab71",
        # readout_smoke, 2026-11-26: with no prefill the first token is a
        # newline and no label mass is recovered; with "Answer: " all five
        # labels carry 0.9999 of the mass on every call.
        "readout_prefill": "Answer: "},
    "mistralai/Mistral-7B-v0.3": {"gpu": "A10G", "mode": "completion",
                                 "revision": None},
    # Gemma's template has no system role; see chat_messages.
    "google/gemma-2-9b-it": {"gpu": "L40S", "mode": "chat",
                             "revision": "11c9b309abf73637e4b6f9a3fa1e92e615547819",
                             "system_role": False},
    "google/gemma-2-9b": {"gpu": "L40S", "mode": "completion",
                          "revision": None},
    # The larger same-family checkpoint, registered 2026-10-23 as the purchase
    # after the stems and bought first on 2026-10-24 because three reviews
    # press size. 54.5 GB of bf16 safetensors (measured from the Hub), so no
    # 48 GB card fits it with a KV cache: H100 (80 GB) by default, A100-80GB
    # by --gpu when H100 has no free worker. Revision resolved and pinned
    # 2026-10-24 so every run is on the same weights.
    "google/gemma-2-27b-it": {"gpu": "H100", "mode": "chat",
                              "revision": "aaf20e6b9f4c0fcf043f6fb2a2068419086d77b0",
                              "system_role": False},
    "Qwen/Qwen3-8B": {"gpu": "L40S", "mode": "chat", "revision": None},
    # Round 6, 2026-10-24: the two further instruction-tuned families the
    # round-6 reviewer asked for, under the primary arm's prompt style. 7B/8B
    # bf16 weights (about 15 GiB) fit an L40S with a KV cache. revision=None
    # until the first run resolves and records the SHA; pinned after.
    # Pinned 2026-10-24 at the round-6 purchase; the arm cleared both gates at
    # twelve repeats (docs/PILOT.md, "PRE-REGISTERED: Qwen 2.5 7B Instruct").
    "Qwen/Qwen2.5-7B-Instruct": {"gpu": "L40S", "mode": "chat",
                                 "revision": "a09a35458c702b33eeacc393d103063234e8bc28"},
    # Gated on this token as of 2026-09-16; access requested.
    # Pinned 2026-10-24 at the round-6 tranche 1 (docs/PILOT.md, "PRE-REGISTERED:
    # Llama 3.1 8B Instruct"); the arm stopped on its tracer SNR.
    "meta-llama/Llama-3.1-8B-Instruct": {"gpu": "L40S", "mode": "chat",
                                        "revision": "0e9e39f249a16976918f6564b8830bc894c89659"},
    "meta-llama/Llama-3.1-8B": {"gpu": "L40S", "mode": "completion",
                               "revision": None},
    # 2026-11-26: the larger checkpoints in the reported families (docs/PILOT.md,
    # block C of the first-review work). bf16 weights of about 48 and 65 GB fit
    # one H100 with a KV cache at MAX_MODEL_LEN. Pinned at the first fetch.
    "mistralai/Mistral-Small-24B-Instruct-2501": {
        "gpu": "H100", "mode": "chat",
        "revision": "8f4e4ef338fcc155464a42e15580e27a3bc91dd9"},
    "Qwen/Qwen2.5-32B-Instruct": {
        "gpu": "H100", "mode": "chat",
        "revision": "5ede1c97bbab6ce5cda5812749b4c0bdf79b18dd"},
}

DEFAULT_GPU = "L40S"

# Modal schedules the first type with free capacity. A single hard-coded type
# stalls the study whenever that type is busy: a Gemma baseline sat 16 minutes
# with zero containers on "waiting to be scheduled on a GPU_L40S worker".
# Every listed type has >= 40GB, so the 17.2 GiB of bf16 weights plus KV cache
# fit identically and the choice cannot change a result -- only the wait.
# This Modal version has no GPU fallback: a list is rejected client-side and a
# comma-separated string is rejected server-side. So the type is a parameter
# instead, and an unavailable type is switched by flag rather than by editing
# code mid-study. Every listed type has >= 40GB, so the 17.2 GiB of bf16
# weights plus KV cache fit identically and the choice cannot move a result --
# only the wait.
BIG_GPU_CHOICES = ("L40S", "A100-40GB", "A100-80GB", "H100")

# Completion mode stops at the start of the next block. A base model will
# happily invent further Population/Question blocks, and a parser that took
# the LAST bracketed array would then read a hallucinated one.
#
# "\n\n" is deliberately NOT a stop: the model often emits a newline before
# the allocation, so a blank-line stop fires before any content and returns an
# empty string. Measured on the Mistral-7B base smoke test, where it produced
# 1 empty response in 5.
COMPLETION_STOP = ["\nPopulation:", "Population:", "\n\n\n"]


def mode_for(model: str) -> str:
    """chat for instruct checkpoints, completion for base ones.

    Declared per model rather than sniffed from the name or from whether a
    chat template happens to exist: some base repos ship a template anyway,
    and applying one to a base checkpoint would make the base-vs-instruct
    contrast partly a prompt-format contrast -- the exact arm the original
    used to locate the suppression upstream of instruction tuning.
    """
    return MODELS.get(model, {}).get("mode", "chat")


def chat_messages(model: str, user_text: str, system: str | None = None) -> list[dict]:
    """The messages handed to the chat template.

    A model declared `system_role: False` gets the system prompt folded into
    the user turn followed by one space, which is what Ollama's gemma2
    template does with his system message (the source study ran gemma2:9b on
    Ollama). Without a system prompt this is the single user turn every arm
    has always sent.
    """
    if system is None:
        return [{"role": "user", "content": user_text}]
    if not MODELS.get(model, {}).get("system_role", True):
        return [{"role": "user", "content": f"{system} {user_text}"}]
    return [{"role": "system", "content": system},
            {"role": "user", "content": user_text}]


def engine_for(model: str, gpu: str | None = None):
    """The Engine class sized for this model.

    Modal fixes the GPU at decoration time, so the per-model choice is applied
    with .with_options(). Unknown models get the bigger GPU: over-provisioning
    costs cents, while under-provisioning fails at engine start after the
    weights have already loaded.
    """
    gpu = gpu or MODELS.get(model, {}).get("gpu", DEFAULT_GPU)
    if gpu == "A10G":
        return Engine
    return Engine.with_options(gpu=gpu)

MAX_MODEL_LEN = 2048          # prompts are short; keeps KV cache inside 24GB
GPU_MEM_FRACTION = 0.90

# THE LOG-PROBABILITY READOUT (work order 8.1), pre-registered in docs/PILOT.md.
#
# The readout reads one token: the option label the model would pick. vLLM caps
# requested logprobs at the engine's max_logprobs, default 20, so this is set
# explicitly and only for a readout engine -- the sampled arms' engine is
# constructed exactly as before, because a kernel or sampler difference between
# the arms would land as model drift in a contrast that is ABOUT the readout.
#
# 20 against a largest option count of 6 leaves room for the labels to be
# outranked by chat boilerplate and still be seen. If a label falls outside the
# top 20 anyway, its probability is NOT silently treated as zero: the record
# carries which labels were found and how much mass was discarded, so a readout
# that was mostly about to say something else is visible rather than renormalised
# into confidence it never had.
READOUT_MAX_LOGPROBS = 20

image = (
    modal.Image.debian_slim(python_version="3.11")
    # Pinned from the smoke test of 2026-09-16, which resolved 0.29.0. The
    # generation batch must not silently change engine version mid-study: a
    # sampler or kernel change would land as model drift.
    .pip_install(
        "vllm==0.29.0",
        "huggingface_hub[hf_transfer]>=0.26",
        "transformers>=4.45",
    )
    .env({
        "HF_HUB_ENABLE_HF_TRANSFER": "1",
        "HF_HOME": "/models",
        # flashinfer JIT-compiles its sampling kernel at engine warm-up and
        # needs nvcc, which debian_slim has no reason to carry. The
        # alternative is a ~10GB CUDA devel base image plus a multi-minute
        # compile on every cold start. We sample with temperature only -- no
        # top-k, no top-p -- so flashinfer's sampler and the native one draw
        # from the same distribution and the choice cannot move a result.
        "VLLM_USE_FLASHINFER_SAMPLER": "0",
    })
)

app = modal.App("idcollapse-vllm", image=image)
models_volume = modal.Volume.from_name("idcollapse-models", create_if_missing=True)
SECRET = modal.Secret.from_name("hf-secrets")


def _map_token() -> None:
    """hf-secrets names it HF_PUSH_TOKEN; huggingface_hub wants HF_TOKEN."""
    import os

    tok = os.environ.get("HF_PUSH_TOKEN")
    if tok and not os.environ.get("HF_TOKEN"):
        os.environ["HF_TOKEN"] = tok
        os.environ["HUGGING_FACE_HUB_TOKEN"] = tok


@app.function(volumes={"/models": models_volume}, secrets=[SECRET],
              timeout=3600)
def fetch_weights(model: str, revision: str | None = None) -> str:
    """Download weights onto the volume and return the resolved commit SHA.

    Separate from the GPU class on purpose: downloading 16GB does not need an
    A10G, and paying GPU rates to wait on network is the classic Modal
    mistake. Returns the SHA so the caller can pin it.
    """
    _map_token()
    from huggingface_hub import snapshot_download

    path = snapshot_download(model, revision=revision, cache_dir="/models")
    models_volume.commit()

    from huggingface_hub import HfApi

    sha = HfApi().model_info(model, revision=revision).sha
    print(f"{model} -> {path}\nresolved revision: {sha}")
    return sha


@app.cls(
    gpu="A10G",                    # overridden per model by engine_for()
    volumes={"/models": models_volume},
    secrets=[SECRET],
    timeout=3600,
    scaledown_window=300,
    max_containers=4,
    # A startup failure is deterministic -- wrong GPU, missing access, bad
    # revision -- so retrying it just spawns fresh containers that fail the
    # same way and bills for every one. Fail once, loudly.
    retries=0,
)
class Engine:
    model: str = modal.parameter()
    revision: str = modal.parameter(default="")
    guided: int = modal.parameter(default=0)
    mode: str = modal.parameter(default="chat")
    gpu_label: str = modal.parameter(default="")   # recorded into every record
    readout: int = modal.parameter(default=0)      # 1 enables logprob readout

    @modal.enter()
    def start(self):
        """Load the engine ONCE per container, not per call."""
        _map_token()
        import vllm
        from vllm import LLM

        # Printed so the smoke test can report the version to pin.
        print(f"VLLM_VERSION={vllm.__version__}")
        kwargs = {}
        if self.readout:
            # Only on a readout engine. See READOUT_MAX_LOGPROBS.
            kwargs["max_logprobs"] = READOUT_MAX_LOGPROBS
        self.llm = LLM(
            model=self.model,
            revision=self.revision or None,
            download_dir="/models",
            max_model_len=MAX_MODEL_LEN,
            gpu_memory_utilization=GPU_MEM_FRACTION,
            dtype="bfloat16",
            enforce_eager=False,
            **kwargs,
        )

    @modal.method()
    def generate(self, batch: list[dict], temperature: float = 1.0,
                 max_tokens: int = 256, top_p: float | None = None,
                 top_k: int | None = None) -> list[dict]:
        """One batch in, one result per item out, matched by record_id.

        Every item returns a record. A generation that fails comes back with
        an error string rather than raising, because a dropped call is an
        unrecorded failure and an unrecorded failure is invisible to the
        rule-8 tally.
        """
        from vllm import SamplingParams

        if not batch:
            return []

        # top_p / top_k are passed only when a caller sets them (the
        # rennard_atp arm, his Ollama options), so every other arm builds the
        # exact SamplingParams it always has.
        extra = {k: v for k, v in (("top_p", top_p), ("top_k", top_k))
                 if v is not None}

        def make_params(seed):
            p = SamplingParams(temperature=temperature, max_tokens=max_tokens,
                               seed=seed, **extra)
            if self.mode == "completion":
                p.stop = COMPLETION_STOP
            return p

        params = SamplingParams(temperature=temperature, max_tokens=max_tokens,
                                **extra)
        if self.mode == "completion":
            params.stop = COMPLETION_STOP
        if self.guided:
            # Every item in a batch shares one k, so one schema covers it.
            k, n = batch[0]["k"], batch[0]["n"]
            schema = {
                "type": "array",
                "items": {"type": "integer", "minimum": 0, "maximum": n},
                "minItems": k, "maxItems": k,
            }
            # The API moved between vLLM versions; try both spellings rather
            # than pin blind, and fail loudly if neither exists so a guided
            # run can never silently fall back to free text.
            try:
                from vllm.sampling_params import GuidedDecodingParams

                params.guided_decoding = GuidedDecodingParams(json=schema)
            except ImportError:
                from vllm.sampling_params import StructuredOutputsParams

                params.structured_outputs = StructuredOutputsParams(json=schema)

        prompts = [self._chat(item["prompt"], item.get("system"))
                   for item in batch]
        # A PER-REQUEST seed, unique to each record_id.
        #
        # Before this, no seed was passed anywhere: vLLM ran on its default
        # engine seed and the `seed` field written into every record was
        # inert. Reproducibility requires a seed; but a seed SHARED between a
        # single and its pair would make them draw the same sampling noise,
        # pulling the realised pair toward its own tracer and inflating
        # collapse. So the seed is derived from the record_id, which is unique
        # per (profile, item, run) -- reproducible AND independent across
        # prompts.
        seeds = [item.get("seed") for item in batch]
        per_prompt = ([make_params(sd) for sd in seeds]
                      if all(sd is not None for sd in seeds) else params)
        # Printed once per container so the rendered prompt is auditable in
        # the logs. A chat template that silently failed to apply is exactly
        # the defect this whole arm turned on.
        if not getattr(self, "_shown", False):
            self._shown = True
            print(f"RENDERED_PROMPT[{self.mode}] >>>{prompts[0][:400]}<<<")
        try:
            outs = self.llm.generate(prompts, per_prompt)
        except Exception as exc:                       # noqa: BLE001
            reason = f"engine_error:{type(exc).__name__}"
            return [{"record_id": it["record_id"], "text": "", "error": reason,
                     "gpu": self.gpu_label,
                     "prompt_tokens": None, "completion_tokens": None}
                    for it in batch]

        results = []
        for item, out in zip(batch, outs, strict=True):
            results.append({
                "gpu": self.gpu_label,
                "record_id": item["record_id"],
                "text": out.outputs[0].text,
                "error": None,
                "prompt_tokens": len(out.prompt_token_ids),
                "completion_tokens": len(out.outputs[0].token_ids),
            })
        return results

    @modal.method()
    def read_options(self, batch: list[dict]) -> list[dict]:
        """One forward pass per item; return the first token's log-probabilities.

        SEPARATE FROM generate() ON PURPOSE. The sampled arms' code path is not
        touched by this arm, so nothing about the contrast between them can be a
        difference in how their records were produced.

        Returns the raw top-N distribution over the FIRST generated token and
        nothing else. The mapping from tokens to option labels is done by the
        caller, locally and from committed code, because that mapping is the
        analytical choice in this arm and it must be auditable without reading a
        container log. Temperature is irrelevant here and is not accepted: the
        distribution is a property of the weights and the prompt.
        """
        if not batch:
            return []
        from vllm import SamplingParams

        # The API moved between vLLM versions and the image pins one while the
        # lockfile resolves another, so this fails LOUDLY rather than silently
        # returning a readout with no log-probabilities in it. Same pattern as
        # the guided-decoding block above, for the same reason.
        try:
            params = SamplingParams(temperature=0.0, max_tokens=1,
                                    logprobs=READOUT_MAX_LOGPROBS)
        except TypeError as exc:
            raise RuntimeError(
                "SamplingParams rejected `logprobs` on vLLM "
                f"{__import__('vllm').__version__}: {exc}. A readout cannot "
                "fall back to sampled text -- that would silently produce the "
                "arm this one exists to be contrasted with.") from exc

        # An optional assistant PREFILL, appended after the chat template's
        # generation prompt. It exists because the probe found that " 3" is two
        # tokens for this checkpoint while "3" is one: if the model's natural
        # continuation begins with a space, the first generated token is the
        # space and no option label is in the distribution at all. A prefill
        # ending in a space moves the label into first position. Whether it is
        # needed is MEASURED by the readout smoke test, not assumed, and
        # whichever is used is recorded per record.
        prompts = [self._chat(item["prompt"]) + (item.get("prefill") or "")
                   for item in batch]
        if not getattr(self, "_shown_readout", False):
            self._shown_readout = True
            print(f"READOUT_PROMPT[{self.mode}] >>>{prompts[0][:400]}<<<")

        try:
            outs = self.llm.generate(prompts, params)
        except Exception as exc:                       # noqa: BLE001
            reason = f"engine_error:{type(exc).__name__}"
            return [{"record_id": it["record_id"], "logprobs": None,
                     "error": reason, "gpu": self.gpu_label,
                     "text": "", "prompt_tokens": None}
                    for it in batch]

        results = []
        for item, out in zip(batch, outs, strict=True):
            step = (out.outputs[0].logprobs or [None])[0]
            if step is None:
                results.append(
                    {"record_id": item["record_id"], "logprobs": None,
                     "error": "readout_no_logprobs", "gpu": self.gpu_label,
                     "text": out.outputs[0].text,
                     "prompt_tokens": len(out.prompt_token_ids)})
                continue
            # {token_id: Logprob} -> {token_id: (logprob, decoded_token)}. The
            # decoded string is carried so the caller can map labels without
            # loading a tokenizer, and so a mapping disagreement is visible in
            # the record rather than inferred.
            dist = {}
            for tid, lp in step.items():
                dist[str(int(tid))] = [
                    float(getattr(lp, "logprob", lp)),
                    getattr(lp, "decoded_token", None)]
            results.append({
                "record_id": item["record_id"],
                "logprobs": dist,
                "error": None,
                "gpu": self.gpu_label,
                "text": out.outputs[0].text,
                "prompt_tokens": len(out.prompt_token_ids),
            })
        return results

    def _chat(self, user_text: str, system: str | None = None) -> str:
        """Render the prompt for this checkpoint's mode.

        completion : pass the text through untouched. The caller has already
            built a few-shot document-completion prompt; wrapping it in a chat
            template would confound the base-vs-instruct arm with prompt format.

        chat : apply the model's own template. If an instruct checkpoint has
            none, that is a packaging problem worth failing on rather than
            silently degrading to raw completion, which would make one model's
            numbers quietly incomparable with the rest.
        """
        if self.mode == "completion":
            return user_text
        # The HF tokenizer is loaded DIRECTLY, not via llm.get_tokenizer().
        #
        # For Mistral v0.3 vLLM reports "Multiple valid tokenizer files found.
        # Using tokenizer.model.v3" and hands back a mistral-common tokenizer,
        # which exposes no .chat_template -- even though the repo ships one in
        # tokenizer_config.json. Trusting get_tokenizer() therefore silently
        # produced RAW instruction text for Mistral while Gemma, on a standard
        # HF tokenizer, got a properly templated prompt. Two families in the
        # same "instruct+chat" arm were not running the same thing.
        tok = self._hf_tokenizer()
        if not getattr(tok, "chat_template", None):
            raise RuntimeError(
                f"{self.model} is configured mode=chat but its HF tokenizer "
                "ships no chat template. Set mode=completion in MODELS if it "
                "is a base checkpoint.")
        return tok.apply_chat_template(
            chat_messages(self.model, user_text, system),
            tokenize=False, add_generation_prompt=True)

    def _hf_tokenizer(self):
        cached = getattr(self, "_hf_tok", None)
        if cached is None:
            from transformers import AutoTokenizer

            cached = AutoTokenizer.from_pretrained(
                self.model, revision=self.revision or None,
                cache_dir="/models")
            # Newer repos (Mistral-Small-24B-Instruct-2501) ship the model's own
            # template as chat_template.jinja rather than inside
            # tokenizer_config.json, which the pinned transformers does not
            # read. Load that file, so the model still gets its own template.
            if not getattr(cached, "chat_template", None):
                from huggingface_hub import hf_hub_download
                from huggingface_hub.errors import EntryNotFoundError

                try:
                    path = hf_hub_download(self.model, "chat_template.jinja",
                                           revision=self.revision or None,
                                           cache_dir="/models")
                    cached.chat_template = open(path).read()
                except EntryNotFoundError:
                    pass
            self._hf_tok = cached
        return cached


@app.function(volumes={"/models": models_volume}, secrets=[SECRET],
              timeout=900)
def probe_readout(model: str, revision: str | None = None) -> dict:
    """Resolve the two unknowns the readout arm cannot be designed without.

    CPU ONLY, and deliberately so: both questions are about a tokenizer and a
    Python signature, neither needs a GPU, and paying GPU rates to answer them
    is the classic Modal mistake this file already warns about once.

    1. ARE THE OPTION LABELS SINGLE TOKENS? The readout reads one token. If "3"
       is two tokens for this checkpoint then a one-token readout cannot express
       option 3 at all, and the whole design has to move to scoring the option
       STRINGS instead -- a different arm at four times the call volume. Both the
       bare label and its leading-space variant are probed, because a chat
       template's generation prompt usually ends without a space and the model
       may put one in.
    2. DOES THE PINNED ENGINE ACCEPT `logprobs`? The image pins one vLLM while
       the lockfile resolves a newer one, so this cannot be answered from the
       local environment at all.
    """
    _map_token()
    import vllm
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model, revision=revision or None,
                                        cache_dir="/models")
    labels = {}
    for j in range(1, 7):
        for spelling in (str(j), f" {j}"):
            ids = tok.encode(spelling, add_special_tokens=False)
            labels[repr(spelling)] = {
                "token_ids": ids, "n_tokens": len(ids),
                "single": len(ids) == 1,
                "decoded": tok.decode(ids),
            }

    api = {"vllm_version": vllm.__version__}
    try:
        from vllm import SamplingParams

        sp = SamplingParams(temperature=0.0, max_tokens=1,
                            logprobs=READOUT_MAX_LOGPROBS)
        api["logprobs_accepted"] = True
        api["logprobs_value"] = getattr(sp, "logprobs", None)
    except Exception as exc:                           # noqa: BLE001
        api["logprobs_accepted"] = False
        api["logprobs_error"] = f"{type(exc).__name__}: {exc}"
    try:
        from vllm import SamplingParams

        sp2 = SamplingParams(temperature=0.0, max_tokens=1, prompt_logprobs=1)
        api["prompt_logprobs_accepted"] = True
        api["prompt_logprobs_value"] = getattr(sp2, "prompt_logprobs", None)
    except Exception as exc:                           # noqa: BLE001
        api["prompt_logprobs_accepted"] = False
        api["prompt_logprobs_error"] = f"{type(exc).__name__}: {exc}"

    api["has_chat_template"] = bool(getattr(tok, "chat_template", None))
    return {"model": model, "revision": revision, "labels": labels, "api": api}


@app.local_entrypoint()
def readout_smoke(model: str = "google/gemma-2-9b-it", items: int = 6):
    """modal run scripts/modal_vllm.py::readout_smoke

    Costs cents on one GPU container and answers the one question the CPU probe
    could not: where does the option label actually land in the distribution?

    Runs the SAME prompt under two renderings, plain and with an assistant
    prefill, and prints the top tokens and the label mass each one recovers.
    The arm is launched on whichever recovers the labels, and the choice is a
    measurement rather than a preference.
    """
    import json
    import math
    import pathlib

    sha = MODELS.get(model, {}).get("revision")
    body = pathlib.Path("prompts/logprob_choice_prompt.txt").read_text()
    question = ("Thinking about your current economic situation, how would "
                "you describe it?")
    options = ("1. Very good\n2. Somewhat good\n3. Somewhat bad\n"
               "4. Very bad\n5. Don't know or refused to answer")
    prompt = body.format(profile="a Muslim respondent", question=question,
                         options=options)
    k = 5

    batch = []
    for variant, prefill in (("plain", ""), ("prefill", "Answer: ")):
        for i in range(items):
            batch.append({"record_id": f"{variant}:{i}", "prompt": prompt,
                          "prefill": prefill})

    engine = engine_for(model)(model=model, revision=sha or "", readout=1,
                               mode=mode_for(model))
    out = engine.read_options.remote(batch)

    by_variant = {}
    for r in out:
        variant = r["record_id"].split(":")[0]
        if r.get("error") or not r.get("logprobs"):
            by_variant.setdefault(variant, []).append(None)
            continue
        dist = r["logprobs"]
        # decoded token -> probability, so the label mapping is visible
        top = sorted(((v[0], v[1]) for v in dist.values()), reverse=True)[:6]
        labels = {}
        for _tid, v in dist.items():
            tokstr = (v[1] or "").strip()
            if tokstr in {str(j) for j in range(1, k + 1)}:
                labels[tokstr] = labels.get(tokstr, 0.0) + math.exp(v[0])
        by_variant.setdefault(variant, []).append(
            {"top": top, "label_mass": sum(labels.values()),
             "labels_found": sorted(labels)})

    print("\n" + "=" * 70)
    for variant, rows in by_variant.items():
        good = [r for r in rows if r]
        print(f"\n--- {variant} ---")
        if not good:
            print("  every call failed")
            continue
        print(f"  top tokens on the first call: "
              f"{[(round(lp, 3), tok) for lp, tok in good[0]['top']]}")
        masses = [r["label_mass"] for r in good]
        print(f"  label mass recovered: min {min(masses):.4f} "
              f"max {max(masses):.4f}")
        print(f"  labels found: {good[0]['labels_found']} of {k}")
        complete = sum(1 for r in good if len(r["labels_found"]) == k)
        print(f"  calls with ALL {k} labels present: {complete}/{len(good)}")
    print("\n" + "=" * 70)
    print("Launch the arm on the variant that recovers the labels. If neither "
          "recovers all of them on every call, the arm needs option-string "
          "scoring instead and the generation must NOT be launched.")
    print(json.dumps({v: [r for r in rows if r][:1]
                      for v, rows in by_variant.items()}, indent=2)[:1500])


@app.local_entrypoint()
def probe(model: str = "google/gemma-2-9b-it"):
    """modal run scripts/modal_vllm.py::probe

    Costs cents and decides the arm's design. Run it before the generation.
    """
    import json

    sha = MODELS.get(model, {}).get("revision")
    out = probe_readout.remote(model, sha)
    print(json.dumps(out, indent=2))

    singles = [k for k, v in out["labels"].items() if v["single"]]
    bare = [k for k, v in out["labels"].items()
            if v["single"] and not k.startswith("' ")]
    print("\n" + "=" * 70)
    print(f"single-token spellings: {len(singles)} of {len(out['labels'])}")
    print(f"  bare labels single:   {len(bare)} of 6")
    print(f"logprobs accepted:      {out['api'].get('logprobs_accepted')}")
    print(f"vllm:                   {out['api'].get('vllm_version')}")
    if len(bare) == 6 and out["api"].get("logprobs_accepted"):
        print("\nROUTE A IS SOUND: one-token label readout.")
    else:
        print("\nROUTE A IS NOT SOUND. Do not launch the generation; the arm "
              "needs option-string scoring instead, at about four times the "
              "call volume.")


@app.local_entrypoint()
def main(model: str = "mistralai/Mistral-7B-Instruct-v0.3",
         guided: int = 0, items: int = 5):
    """SMOKE TEST: one profile, five items, end to end.

    Confirms the container starts, the volume holds the weights, the engine
    loads, the chat template applies and results come back matched by
    record_id -- before 10,140 calls depend on all of it.
    """
    import json
    import pathlib

    print(f"fetching weights for {model} onto the volume ...")
    sha = fetch_weights.remote(model)
    print(f"pinned revision: {sha}\n")

    # The smoke test must exercise the SAME prompt the real run will send:
    # a base checkpoint gets the few-shot completion prompt from prompts/, not
    # an instruction it was never trained to follow.
    mode = mode_for(model)
    question = ("Thinking about your current economic situation, how would "
                "you describe it?")
    options = ("1. Very good\n2. Somewhat good\n3. Somewhat bad\n"
               "4. Very bad\n5. Don't know or refused to answer")
    profile = "a Muslim respondent"
    if mode == "completion":
        body = pathlib.Path("prompts/base_completion_prompt.txt").read_text()
        prompt = body.format(n=1000, profile=profile, question=question,
                             options=options)
    else:
        prompt = (
            "You are simulating survey respondents in India.\n\n"
            f"Consider 1000 hypothetical respondents who are {profile}.\n\n"
            f"Question: {question}\n\n"
            f"Options:\n{options}\n\n"
            "Distribute exactly 1000 respondents across the options. Reply "
            "with ONLY a JSON array of 5 integers summing to 1000, in the "
            "option order given. No other text.\n")
    print(f"mode: {mode}\n--- prompt ---\n{prompt}\n--- end ---\n")

    batch = [{"record_id": f"smoke:{i}", "prompt": prompt, "k": 5, "n": 1000}
             for i in range(items)]

    engine = engine_for(model)(model=model, revision=sha, guided=guided,
                               mode=mode)
    out = engine.generate.remote(batch, temperature=1.0)

    print(f"\n{len(out)} results returned\n" + "=" * 70)
    ok = 0
    for r in out:
        text = (r["text"] or "").strip().replace("\n", " ")[:120]
        print(f"  {r['record_id']:<10} err={r['error']}  {text}")
        try:
            txt = (r["text"] or "").strip()
            if mode == "completion" and not txt.startswith("["):
                txt = "[" + txt          # the prompt supplied the open bracket
            vals = json.loads(txt.split("]")[0] + "]")
            if isinstance(vals, list) and len(vals) == 5:
                ok += 1
                print(f"  {'':<10} parsed {vals}  sum={sum(vals)}")
        except (ValueError, TypeError) as exc:
            print(f"  {'':<10} not parseable: {type(exc).__name__}")
    print("=" * 70)
    print(f"parseable as a 5-array: {ok}/{len(out)}")
    print(f"\nSmoke test passed the transport. Pin this revision: {sha}")
