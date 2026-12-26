"""The generation engine: one code path for streaming and non-streaming.

A Generation object bridges the SDK's synchronous token callback (invoked
from inside the blocking GenieDialog_query C call, on a worker thread) into
an asyncio.Queue that both the SSE generator and the sync collector consume.

Responsibilities handled here, in order, all under the target slot's lock:
lock acquisition (abort-aware), watchdog, dialog reset, per-request SDK
parameters (max tokens / stop sequences / grammar / sampling), prefix-cache
routing, query, and finish_reason determination.
"""

import asyncio
import logging
import threading
import time
from dataclasses import dataclass

from . import capi, grammar as grammar_mod
from .capi import GenieLib, make_sampler_params
from .prefix_cache import PrefixCache
from .slots import Slot

logger = logging.getLogger(__name__)


@dataclass
class GenParams:
    """Per-request generation parameters (OpenAI names/semantics)."""
    max_tokens: int | None = None
    stop: list[str] | None = None
    temperature: float | None = None
    top_p: float | None = None
    top_k: int | None = None
    seed: int | None = None
    # response_format / structured_outputs, already parsed. None: the
    # bundle's own grammar, if it has one.
    grammar: "grammar_mod.RequestGrammar | None" = None
    # The resolved budget may include a server-supplied default. Prompt
    # scoring sets a required step count directly.
    max_tokens_defaulted: bool = False


def check_sampler_update(params: GenParams, failed: set[str], *required: str) -> None:
    """The SDK layer warns on every failure. Only requested keys and
    settings essential to the selected mode must stop generation."""
    if not failed:
        return
    keys = set(required)
    if params.temperature is not None:
        keys.add("temp")
        if params.temperature == 0:
            keys.add("top-k")  # greedy is implemented as top-k=1
    if params.top_k is not None:
        keys.add("top-k")
    if params.top_p is not None:
        keys.add("top-p")
    if params.seed is not None:
        keys.add("seed")
    rejected = keys.intersection(failed)
    if rejected:
        raise RuntimeError("Failed to apply sampler settings: " + ", ".join(sorted(rejected)))


@dataclass
class QueryPlan:
    """What to feed GenieDialog_query, including the prefix-cache split."""
    full_prompt: str
    query_prompt: str = ""   # remainder after the cached prefix
    cache_key: str | None = None
    cacheable: bool = False


def _apply_basic_sampler(lib: GenieLib, slot: Slot, params: GenParams | None = None,
                         *, logprobs: dict[str, str] | None = None) -> None:
    """Select basic under slot.lock. Omit params when restoring after a query."""
    p = params or GenParams()
    settings = make_sampler_params(slot.sampler_defaults, p.temperature, p.top_p,
                                   p.top_k, p.seed)
    if logprobs:
        settings.update(logprobs)
    failed = lib.apply_sampler_params(slot.handle, settings)
    if "type" not in failed:
        slot.needs_basic_sampler = False
    if params is None:
        # Cleanup cannot invalidate the completed query. The next request
        # must confirm basic before sampling without a custom collector.
        if slot.needs_basic_sampler:
            logger.warning(f"[{slot.name}] Failed to restore the basic sampler")
        return
    required = set(logprobs or ())
    if slot.needs_basic_sampler:
        required.add("type")
    check_sampler_update(params, failed, *required)


def ensure_logprobs_sampler(lib: GenieLib, slot: Slot) -> None:
    """Registers this slot's custom sampler callback (once per process).
    The registered trampoline dispatches to whatever LogprobsCollector is
    currently active on the slot — collectors are per-request, set under
    slot.lock by _locked_query."""
    if slot.logprobs_registered:
        return

    def on_logits(logits_addr, n_floats, num_tokens):
        collector = slot.active_collector
        if collector is None:
            logger.error(f"[{slot.name}] custom sampler fired with no collector")
            return [0]
        return collector.on_logits(logits_addr, n_floats, num_tokens)

    lib.register_custom_sampler(slot.sampler_callback_name, on_logits)
    slot.logprobs_registered = True


def native_logprobs_params(top_n: int | None) -> dict[str, str]:
    """The sampler keys that switch the SDK's logprobs callback on, with top_n
    (>= 0) alternatives per token, or off (None). QAIRT 2.52+. Sampler state
    persists across requests on a dialog, so a request that turned them on
    turns them off again."""
    if top_n is None:
        return {"logprobs": "false", "top-logprobs": "0"}
    return {"logprobs": "true", "top-logprobs": str(max(int(top_n), 0))}


# Set once the deprecated custom-sampler logprobs path has been used (warn once).
legacy_logprobs_warned = threading.Event()


class SlotChangedError(RuntimeError):
    """The slot's model, LoRA adapter or handle changed while the request
    waited for the slot lock; what it was planned against is gone (HTTP 409)."""


class Generation:
    """One in-flight generation and its thread/asyncio bridge."""

    def __init__(self, request_id: str, slot, lib: GenieLib,
                 epoch: int | None = None):
        self.request_id = request_id
        self.slot = slot
        # The slot's epoch when the request was planned. Callers that plan
        # from the slot's model (template, cache key, max_tokens) pass the
        # value they read BEFORE planning; the default reads it now.
        self.epoch = slot.epoch if epoch is None else epoch
        # Set when the slot changed between planning and running.
        self.slot_changed = False
        self._lib = lib
        self._loop = asyncio.get_running_loop()
        self.queue: asyncio.Queue = asyncio.Queue()
        self.done = threading.Event()
        self.aborted = threading.Event()
        self.client_aborted = False
        # Set only while OUR GenieDialog_query is running on this slot.
        # abort() checks it so that a client disconnecting while still WAITING
        # for the slot lock can never signal-abort someone else's generation
        # in flight on the same slot.
        self.query_active = threading.Event()
        self.finish_reason = "stop"
        self.error: str | None = None
        # Set by the watchdog when it fires, whatever the query was doing at
        # that moment. The SDK reports a watchdog abort exactly as it reports
        # a client's, so this flag is what tells them apart -- but on its own
        # it is not the verdict: the timer can also fire during setup, or
        # just after the query has already finished normally.
        self.timed_out = False
        # The verdict, decided once by the engine (_locked_query) from
        # timed_out plus what the query actually returned. True means the
        # output is incomplete because of the timeout; error then says so.
        # Both the sync and the streaming path read this, never timed_out.
        self.timeout_error = False
        # The request field whose grammar the SDK refused, so the query
        # never ran: a client error (400), not a server one.
        self.grammar_error: str | None = None
        # A SENTENCE_ABORT reached the token callback: the SDK itself says
        # the query was cut short, whatever status it returns.
        self.abort_seen = False
        # Set when a logprobs request emitted a token without the custom
        # sampler's logits callback having run (see _locked_query).
        self.logprobs_unsupported = False
        # Owned by this response even after another dialog adopts the slot.
        self.logprobs_decoder = None
        self.completion_tokens = 0
        self.cache_state = "NONE"
        self.query_started_at: float | None = None
        self.ttft_logged = False

    def put_threadsafe(self, item) -> None:
        try:
            if not self._loop.is_closed():
                self._loop.call_soon_threadsafe(self.queue.put_nowait, item)
        except RuntimeError:
            pass

    def abort(self) -> None:
        """Client went away: stop waiting for the lock, and abort the query
        only if it is actually ours and running."""
        self.client_aborted = True
        self._request_abort()

    def _request_abort(self) -> None:
        self.aborted.set()
        if self.query_active.is_set() and getattr(self.slot, "handle", None) is not None:
            ret = self._lib.signal_abort(self.slot.handle)
            if ret != capi.STATUS_SUCCESS:
                logger.warning(f"GenieDialog_signal failed [{self.request_id}]: {ret}")

    def abort_on_timeout(self) -> None:
        """Watchdog: the query ran past inference_timeout_s."""
        self.timed_out = True
        self._request_abort()

    def on_token(self, token: str, code: int,
                 got_bytes: bool | None = None) -> None:
        """SDK token callback (worker thread, inside GenieDialog_query).
        got_bytes: whether the SDK's callback carried bytes (see
        GenieLib.query); None, from a caller that passes text only, means
        a non-empty token."""
        try:
            if code == capi.SENTENCE_ABORT:
                self.abort_seen = True
                return
            # Counted by callback, not by visible text: a token whose bytes
            # end mid-character arrives as "", and completion_tokens is
            # what finish_reason="length" is inferred from.
            if bool(token) if got_bytes is None else got_bytes:
                self.completion_tokens += 1
            if token:
                if not self.ttft_logged and self.query_started_at is not None:
                    ms = (time.perf_counter() - self.query_started_at) * 1000
                    logger.info(f"TTFT [{self.request_id}] slot={self.slot.name} "
                                f"cache={self.cache_state:4s} {ms:.1f}ms")
                    self.ttft_logged = True
                self.put_threadsafe(token)
        except Exception as e:
            logger.error(f"Exception in token callback [{self.request_id}]: {e}")

    async def collect_text(self, timeout_s: float) -> str:
        """Drain the queue and return the text only if the worker succeeded."""
        chunks: list[str] = []
        deadline = time.monotonic() + timeout_s
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError(f"Inference timed out [{self.request_id}]")
            try:
                item = await asyncio.wait_for(self.queue.get(), timeout=remaining)
            except asyncio.TimeoutError:
                raise TimeoutError(f"Inference timed out [{self.request_id}]") from None
            if item is None:
                break
            chunks.append(item)
        if self.slot_changed:
            raise SlotChangedError(self.error or "slot changed")
        if self.timeout_error:
            # Whatever arrived is a truncated output, not a completion.
            raise TimeoutError(f"Inference timed out [{self.request_id}]")
        if self.grammar_error:
            raise grammar_mod.GrammarRequestError(self.error, self.grammar_error)
        if self.error is not None:
            raise RuntimeError(self.error)
        return "".join(chunks)


def start_generation(
    lib: GenieLib,
    slot: Slot,
    plan: QueryPlan,
    params: GenParams,
    generation: Generation,
    prefix_cache: PrefixCache | None,
    inference_timeout_s: float,
    collector=None,
) -> None:
    """Kicks off one text generation on a worker thread. Tokens (and a final
    None sentinel) arrive on generation.queue; generation.finish_reason /
    .error are final once the sentinel is queued.

    A collector records SDK logprobs or drives the custom sampler.
    Restore model defaults before releasing the slot lock."""

    def worker() -> None:
        try:
            # Abort-aware lock wait: give up promptly if the client is gone.
            acquired = False
            while not generation.aborted.is_set():
                if slot.lock.acquire(timeout=0.2):
                    acquired = True
                    break
            if not acquired:
                logger.info(f"Client disconnected before lock [{generation.request_id}]")
                return
            try:
                if slot.handle is None or slot.epoch != generation.epoch:
                    # A model switch or LoRA change took the lock first. The
                    # prompt, max_tokens and prefix-cache key were all derived
                    # from the old state, so running them now could restore
                    # another model's or adapter's KV. Refuse instead.
                    generation.slot_changed = True
                    generation.error = (
                        f"Slot '{slot.name}' changed (model switch or LoRA "
                        "update) while this request waited for it; resend the "
                        "request.")
                    logger.warning(f"{generation.error} [{generation.request_id}]")
                    return
                _locked_query(lib, slot, plan, params, generation,
                              prefix_cache, inference_timeout_s, collector)
                if (collector is not None and not generation.error
                        and not generation.logprobs_unsupported and not generation.client_aborted):
                    # HF tokenizers live as long as this reference. A switch
                    # explicitly frees a Genie tokenizer, so copy the distinct
                    # pieces before unlocking. Render the JSON outside the lock.
                    decoder = slot.tokenizer
                    if isinstance(decoder, capi.GenieTokenizer):
                        decoder = decoder.snapshot(collector.token_ids())
                    generation.logprobs_decoder = decoder
            finally:
                slot.lock.release()
        except Exception as e:
            logger.error(f"Exception in inference worker [{generation.request_id}]: {e}")
            generation.error = str(e)
        finally:
            generation.put_threadsafe(None)
            generation.done.set()

    threading.Thread(target=worker, daemon=True).start()


def reset_dialog(lib: GenieLib, slot: Slot) -> None:
    """Both generation and prefix warmup require a clean dialog."""
    ret = lib.reset(slot.handle)
    if ret != capi.STATUS_SUCCESS:
        raise RuntimeError(f"GenieDialog_reset failed with status {ret}")


def _clear_query_profile(lib: GenieLib, slot: Slot) -> None:
    """Clear previous events before both generation and prefix prefill."""
    if getattr(slot, "profile", None) is not None and lib.has_profile_clear:
        ret = lib.clear_profile(slot.profile)
        if ret != capi.STATUS_SUCCESS:
            logger.warning(f"GenieProfile_clear failed [{slot.name}]: {ret}")


def _locked_query(lib: GenieLib, slot: Slot, plan: QueryPlan, params: GenParams,
                  generation: Generation, prefix_cache: PrefixCache | None,
                  inference_timeout_s: float, collector=None) -> None:
    """The actual SDK sequence, with slot.lock held."""
    watchdog = threading.Timer(inference_timeout_s, generation.abort_on_timeout)
    watchdog.start()
    native_sampler = None
    try:
        _clear_query_profile(lib, slot)
        # Before the reset: the SDK stores a new seed but seeds its random
        # generator with it only on the next reset. Set after, this request's
        # seed would drive the next request instead.
        if collector is None:
            _apply_basic_sampler(lib, slot, params)
        elif collector.native:
            # Logprobs request on QAIRT 2.52+: the SDK samples exactly as it
            # would without logprobs, and its logprobs callback records each
            # accepted token. The finally block turns both off again.
            sampler_h = lib.get_sampler(slot.handle)
            if sampler_h is None:
                generation.error = "GenieDialog_getSampler failed; logprobs unavailable"
                generation.logprobs_unsupported = True
                return
            native_sampler = sampler_h
            _apply_basic_sampler(lib, slot, params,
                                 logprobs=native_logprobs_params(collector.top_n))
            ret = lib.register_logprobs_callback(sampler_h, collector.on_native)
            if ret != capi.STATUS_SUCCESS:
                generation.error = f"GenieSampler_registerLogprobsCallback failed: {ret}"
                generation.logprobs_unsupported = True
                return
        reset_dialog(lib, slot)
        limit_status = lib.set_max_tokens(slot.handle, params.max_tokens)
        if (limit_status != capi.STATUS_SUCCESS and params.max_tokens is not None
                and not params.max_tokens_defaulted):
            raise RuntimeError(f"GenieDialog_setMaxNumTokens failed: {limit_status}")
        stop_status = lib.set_stop_sequences(slot.handle, params.stop or None)
        if stop_status != capi.STATUS_SUCCESS and params.stop is not None:
            raise RuntimeError(f"GenieDialog_setStopSequence failed: {stop_status}")
        # Before the prefix restore: the SDK refuses a restore while a
        # grammar has accepted tokens. The reset above cleared those.
        grammar_failure = grammar_mod.apply_to_slot(
            lib, slot, params.grammar, generation.request_id)
        if grammar_failure is not None:
            if params.grammar is not None:
                generation.grammar_error = params.grammar.param
            generation.error = grammar_failure
            return
        if collector is not None and not collector.native:
            # Logprobs request on a pre-2.52 libGenie, or prompt scoring:
            # sampling moves into the collector (custom sampler).
            # temperature/top_p/top_k/seed are honored by the collector
            # itself, not the SDK sampler. After the reset, which does not
            # support a custom sampler.
            if collector.forced_tokens is None and not legacy_logprobs_warned.is_set():
                legacy_logprobs_warned.set()
                logger.warning(
                    "logprobs through the custom sampler are deprecated: this "
                    "libGenie predates the native logprobs callback (QAIRT "
                    "2.52.0). Sampling runs on the host, without the SDK's "
                    "penalties.")
            ensure_logprobs_sampler(lib, slot)
            slot.active_collector = collector
            # A partially applied custom configuration also needs cleanup.
            slot.needs_basic_sampler = True
            failed = lib.apply_sampler_params(slot.handle, {
                "type": "custom",
                "callback-name": slot.sampler_callback_name,
            })
            check_sampler_update(params, failed, "type", "callback-name")

        # Prefix cache routing. A slot on the SDK prefix cache (QAIRT 2.52+)
        # needs nothing here: the SDK finds the system turn in the full
        # prompt itself. An entry the server's own cache holds still wins.
        actual, sentence_code = plan.full_prompt, capi.SENTENCE_COMPLETE
        if getattr(slot, "sdk_prefix_cache", None):
            generation.cache_state = "SDK"
        if plan.cacheable and plan.cache_key and prefix_cache is not None:
            if prefix_cache.exists(plan.cache_key):
                # A failed restore may already have changed the dialog's
                # position. Never send the full prompt into that state.
                if not prefix_cache.restore(lib, slot.handle, plan.cache_key,
                                            timings=slot.host_measured):
                    generation.error = "GenieDialog_restore failed for the cached prefix"
                    return
                actual, sentence_code = plan.query_prompt, capi.SENTENCE_END
                generation.cache_state = "HIT"
                # start_generation's epoch check, under this same lock, makes
                # the slot's namespace the one the key was computed from.
                prefix_cache.note_namespace(plan.cache_key, slot.cache_namespace)
            else:
                logger.info(f"Prefix MISS key={plan.cache_key[:8]} "
                            f"[{generation.request_id}]")
                generation.cache_state = "MISS"

        if generation.aborted.is_set():
            # Either the client left while we were setting up, or the
            # watchdog fired before the query started (a slow reset or
            # prefix restore). Only the second is an error anyone reads.
            if generation.timed_out:
                _fail_on_timeout(generation, inference_timeout_s,
                                 "before the query started")
            return

        on_token = generation.on_token
        if collector is not None:
            on_token = _logits_checked_on_token(lib, slot, generation, collector)

        generation.query_started_at = time.perf_counter()
        generation.query_active.set()
        try:
            ret = lib.query(slot.handle, actual, sentence_code, on_token)
        finally:
            generation.query_active.clear()
        # Taken the moment the query returns: a timer that fires after this
        # found the query already finished, and must not turn a complete
        # output into a timeout.
        # The shared aborted event can also be set by a late watchdog.
        # Only a client cancellation can excuse an otherwise unexplained abort.
        client_aborted = generation.client_aborted
        timed_out_during_query = generation.timed_out
        sdk_aborted = ret == capi.WARNING_ABORTED or generation.abort_seen

        # finish_reason is determined here, BEFORE the sentinel is queued, so
        # consumers can never observe a stale value.
        if generation.logprobs_unsupported:
            # The missing callback made us signal an abort. Keep the 400.
            return
        if collector is not None and collector.scoring_error:
            generation.error = collector.scoring_error
        elif ret < capi.STATUS_SUCCESS:
            logger.error(f"GenieDialog_query failed [{generation.request_id}]: {ret}")
            generation.error = f"GenieDialog_query failed with status {ret}"
        elif timed_out_during_query and sdk_aborted:
            # Our watchdog cut the query short. Report it as a failure: a
            # partial output labeled finish_reason "stop" would be scored as
            # a finished sample. The abort is recognised by either signal the
            # SDK gives -- the WARNING_ABORTED status or a SENTENCE_ABORT
            # callback -- since which one a given runtime uses is not
            # something this server has measured on every version. A timer
            # that fired but lost the race to a normal finish (SUCCESS, no
            # abort callback) is not a timeout.
            _fail_on_timeout(generation, inference_timeout_s, "and was aborted")
        elif sdk_aborted and not client_aborted:
            generation.error = "GenieDialog_query aborted unexpectedly"
            logger.error(f"{generation.error} [{generation.request_id}]")
        else:
            if ret > capi.STATUS_SUCCESS:
                logger.warning(f"GenieDialog_query warning [{generation.request_id}]: {ret}")
            # Only WARNING_CONTEXT_EXCEEDED means "length" — ABORTED/
            # BOUND_HANDLE/PAUSED must not be mislabeled as a token limit.
            generation.finish_reason = capi.status_to_finish_reason(ret, "stop")
            # The SDK reports hitting setMaxNumTokens as a plain successful
            # stop; detect it ourselves for OpenAI's finish_reason="length".
            if (limit_status == capi.STATUS_SUCCESS and generation.finish_reason == "stop"
                    and params.max_tokens
                    and generation.completion_tokens >= params.max_tokens):
                generation.finish_reason = "length"
    finally:
        if native_sampler is not None:
            # Before anyone else can touch this dialog (still under
            # slot.lock): the callback points into this request's collector.
            ret = lib.register_logprobs_callback(native_sampler, None)
            if ret != capi.STATUS_SUCCESS:
                logger.warning(f"unregistering the logprobs callback failed: {ret}")
            _apply_basic_sampler(lib, slot, logprobs=native_logprobs_params(None))
        elif collector is not None and slot.active_collector is collector:
            # Restore the basic sampler with model defaults before anyone
            # else can touch this dialog (still under slot.lock).
            slot.active_collector = None
            _apply_basic_sampler(lib, slot)
        watchdog.cancel()
        watchdog.join()


def _fail_on_timeout(generation: Generation, inference_timeout_s: float,
                     when: str) -> None:
    """Records the engine's verdict that this generation timed out."""
    logger.error(f"Inference exceeded {inference_timeout_s:g}s {when} "
                 f"[{generation.request_id}]")
    generation.timeout_error = True
    generation.error = (f"Inference timed out after {inference_timeout_s:g}s "
                        f"{when}; the output is incomplete")


def _logits_checked_on_token(lib: GenieLib, slot: Slot, generation: Generation,
                             collector):
    """Token callback for a logprobs request that stops the query as soon as
    a token arrives without the logits callback having run.

    Some QAIRT runtimes (2.46 on the IQ-9075 Ubuntu packages) accept the
    custom sampler config but never call its hook, and the SDK samples on its
    own. Waiting for the whole generation to learn that would hold the slot
    for up to max_tokens steps, so the first token decides. The result is
    remembered on the slot, and later requests fail before they queue."""

    def on_token(token: str, code: int, got_bytes: bool | None = None) -> None:
        if generation.logprobs_unsupported or generation.error is not None:
            return
        if collector.scoring_error:
            generation.error = collector.scoring_error
        elif ((token or got_bytes) and code != capi.SENTENCE_ABORT
              and collector.step == 0):
            logger.error(f"[{slot.name}] logits callback was not invoked before "
                         f"the first token; logprobs are unsupported by this "
                         f"runtime [{generation.request_id}]")
            generation.logprobs_unsupported = True
            if collector.native:
                slot.native_logprobs_unsupported = True
            else:
                slot.logits_callback_unsupported = True
        else:
            generation.on_token(token, code, got_bytes)
            return

        # Signal once, from our own query's callback. Discard any later
        # tokens even on a runtime that cannot stop the query immediately.
        ret = lib.signal_abort(slot.handle)
        if ret != capi.STATUS_SUCCESS:
            logger.warning(f"GenieDialog_signal failed [{generation.request_id}]: {ret}")

    return on_token


def warm_up_prefix(lib: GenieLib, slot: Slot, prefix_prompt: str, cache_key: str,
                   prefix_cache: PrefixCache, status: dict) -> bool:
    """Feeds a system prefix with SENTENCE_BEGIN (prefill without
    generating), then saves the populated KV cache. Must be called with
    slot.lock held. Updates status[slot.name] for /v1/server/status polling."""
    token_count = 0
    abort_seen = False

    def on_token(token: str, code: int, got_bytes: bool | None = None) -> None:
        nonlocal token_count, abort_seen
        if code == capi.SENTENCE_ABORT:
            abort_seen = True
            return
        if bool(token) if got_bytes is None else got_bytes:
            token_count += 1
            status[slot.name]["detail"] = f"{token_count} tokens"

    status[slot.name] = {"phase": "prefilling prefix", "detail": "0 tokens"}
    _clear_query_profile(lib, slot)
    ret = lib.query(slot.handle, prefix_prompt, capi.SENTENCE_BEGIN, on_token)
    # A truncated prefix cannot be reused: a hit sends only the remainder.
    if ret != capi.STATUS_SUCCESS or abort_seen:
        logger.error(f"[{slot.name}] Warmup query failed: {ret} abort={abort_seen}")
        return False
    status[slot.name] = {"phase": "saving KV cache", "detail": "writing to disk…"}
    return prefix_cache.save(lib, slot.handle, cache_key,
                             namespace=slot.cache_namespace, timings=slot.host_measured)


def default_max_tokens(context_size: int | None, prompt_tokens: int,
                       max_tokens: int | None, extra_cap: int) -> int | None:
    """When the client doesn't specify max_tokens, bound generation by the
    model's remaining context window (context size - prompt tokens) instead
    of leaving it fully unbounded — matching Qualcomm's qai-appbuilder
    reference server (ApplyOutputSizeBudget). An explicit client value is
    always respected. extra_cap (env_config.json's DEFAULT_MAX_TOKENS) adds
    an optional additional ceiling for deployments whose model is prone to
    runaway generation."""
    if max_tokens is not None:
        return max_tokens
    if context_size:
        remaining = max(context_size - prompt_tokens, 1)
        return min(remaining, extra_cap) if extra_cap > 0 else remaining
    return extra_cap if extra_cap > 0 else None
