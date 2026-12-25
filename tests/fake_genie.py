"""A fake GenieLib with the same method surface as genie_server.capi.GenieLib.

Custom-sampler (logprobs) support: register_custom_sampler stores the
handler, and query() in custom mode builds a real ctypes float32 logits
buffer per step (vocab=512, planned token boosted to +50) and lets the
handler choose the emitted token — exercising the genuine
LogprobsCollector/teacher-forcing paths without an NPU. Assign a
FakeTokenizer to `lib.tokenizer` so the fake can plan token ids.

Lets the whole HTTP layer, engine, templates, and tool-calling logic run
offline (no Hexagon NPU, no libGenie.so). The scripted response depends on
the prompt so tests can exercise specific paths:

  - prompt contains "TOOLCALL"  -> response contains a <tool_call> block
  - prompt contains "MANGLED"   -> a correct call body whose <tool_call> marker
                                   came out as Cyrillic, the way
                                   qwen3_4b_instruct_2507 w4a16 does on the
                                   board (F25)
  - prompt contains "ERROR"     -> query returns a negative status
  - otherwise                   -> "Hello world from Genie!" in 5 chunks
"""

import json
from pathlib import Path

from genie_server import capi


class FakeHandle:
    def __init__(self, ident: int):
        self.value = ident  # non-null, like a real ctypes handle


class FakeGenieLib:
    N_VOCAB = 512         # fake logits width (token ids must stay below this)
    PLANNED_BOOST = 50.0  # softmax(50 vs 0) ~ 1.0 => deterministic sampling

    def __init__(self):
        self.tokenizer = None       # assigned by tests (FakeTokenizer)
        self.custom_samplers = {}   # name -> on_logits handler
        self._next_handle = 1
        self.freed: list = []
        self.max_tokens: dict = {}
        self.stop_sequences: dict = {}
        self.sampler_params: dict = {}
        self.reset_count = 0
        self.abort_signals = 0
        self.applied_lora: dict = {}
        self.lora_strengths: list = []   # (handle, engine, tensor, alpha)
        self.lora_strength_status = 0    # set non-zero to fake an SDK failure
        self.fail_create = False         # set True to fake a failed model load
        self.queries = []                # every prompt query() was given
        self.canned_response = None      # set to answer with exactly this
        self.performance_policy: dict = {}
        self.saved_states: dict = {}
        self.validator_flag_resets = 0
        self.bound_profiles: list = []
        self.freed_profiles: list = []
        self.bound_loggers: list = []    # one entry per create_dialog call
        self.created_loggers: list = []  # levels passed to create_logger
        self.freed_loggers: list = []
        # GenieDialog_setGrammar: has_set_grammar fakes an older libGenie
        # when False; set_grammar_status a refusal (a library without the
        # backend, an uncompilable grammar). Each call is recorded as
        # (handle, kind, file content or None).
        self.has_set_grammar = True
        self.set_grammar_status = 0
        self.grammar_calls: list = []
        self.grammar: dict = {}          # handle -> (kind, content) in force
        # The Genie API this fake reports. 1.21 = QAIRT 2.51 (the legacy,
        # deprecated runtime); set api_minor = 22 to fake QAIRT 2.52, which
        # turns on everything the 2.52-only properties below report.
        self.api_minor = 21
        self.dialog_configs: list = []     # parsed config JSON per create_dialog
        self.logprobs_callbacks: dict = {}  # dialog handle value -> callback
        self.flushed_prefix_caches: list = []
        self.cleared_profiles: list = []
        self.created_tokenizers: list = []

    @property
    def cdll(self):
        raise RuntimeError("FakeGenieLib has no CDLL (VLM not supported in tests)")

    # ------------------------------------------------------------ lifecycle

    def create_dialog(self, config_json: bytes, profile=None,
                      log_handle=None) -> FakeHandle:
        if self.fail_create:
            raise RuntimeError("GenieDialog_create failed: -1")
        h = FakeHandle(self._next_handle)
        self._next_handle += 1
        self.dialog_configs.append(json.loads(config_json))
        self.bound_profiles.append(profile)
        self.bound_loggers.append(log_handle)
        return h

    # ------------------------------------------------------------ logging

    def create_logger(self, level: str) -> FakeHandle:
        from genie_server.capi import LOG_LEVELS
        if level not in LOG_LEVELS:
            raise ValueError(f"Unknown Genie log level {level!r}")
        self.created_loggers.append(level)
        h = FakeHandle(2000 + self._next_handle)
        self._next_handle += 1
        return h

    def free_logger(self, log_handle) -> None:
        if log_handle is not None and log_handle.value:
            self.freed_loggers.append(log_handle.value)

    # ------------------------------------------------------------ profiling

    def create_profile(self) -> FakeHandle:
        h = FakeHandle(1000 + self._next_handle)
        self._next_handle += 1
        return h

    def get_profile_json(self, profile) -> str:
        """Shaped like Profile.cpp's output: KPIs as {value, unit} under a
        per-component stat object."""
        return json.dumps({"profile": {"dialog": [{
            "type": "GenieDialog_query", "duration": 1234567,
            "time-to-first-token": {"value": 50000, "unit": "MICROSEC"},
            "prompt-processing-rate": {"value": 2700.5, "unit": "TPS"},
            "num-prompt-tokens": {"value": 33, "unit": "NONE"},
            "token-generation-rate": {"value": 68.8, "unit": "TPS"},
            "token-generation-time": {"value": 900000, "unit": "MICROSEC"},
            "num-generated-tokens": {"value": 64, "unit": "NONE"},
        }]}})

    def free_profile(self, profile) -> None:
        self.freed_profiles.append(profile)

    def reset_dialog_validator_flags(self) -> None:
        self.validator_flag_resets += 1

    def free_dialog(self, handle) -> None:
        if handle is not None and handle.value:
            self.freed.append(handle.value)

    # ------------------------------------------------------------ inference

    def _response_for(self, text: str) -> str:
        if self.canned_response is not None:
            return self.canned_response
        if "MANGLED" in text:
            return ('\u0424\u0420\u0410\u0413\u041c\u0415\u041d\u0422\n'
                    '{"name": "get_weather", "arguments": {"city": "Tokyo"}}\n'
                    '\u0424\u0420\u0410\u0413\u041c\u0415\u041d\u0422')
        if "TOOLCALL" in text:
            return ('I will check that.\n<tool_call>\n'
                    '{"name": "get_weather", "arguments": {"city": "Tokyo"}}\n'
                    '</tool_call>')
        return "Hello world from Genie!"

    def query(self, handle, text: str, sentence_code: int, on_token) -> int:
        self.queries.append(text)
        if "ERROR" in text:
            return -1
        if sentence_code == capi.SENTENCE_BEGIN:  # prefix warmup: prefill only
            on_token("", capi.SENTENCE_END)
            return 0
        params = self.sampler_params.get(handle.value, {})
        if params.get("type") == "custom":
            return self._query_custom(handle, text,
                                      params["callback-name"], on_token)
        if params.get("logprobs") == "true" and handle.value in self.logprobs_callbacks:
            return self._query_native_logprobs(handle, text, params, on_token)
        response = self._response_for(text)
        # Split into ~word chunks like a real token stream.
        chunks = [w + " " for w in response.split(" ")]
        chunks[-1] = chunks[-1].rstrip()
        limit = self.max_tokens.get(handle.value, capi.MAX_NUM_TOKENS_UNLIMITED)
        for chunk in chunks[:limit]:
            on_token(chunk, capi.SENTENCE_CONTINUE)
        on_token("", capi.SENTENCE_END)
        return 0

    def _query_custom(self, handle, text: str, cb_name: str, on_token) -> int:
        """Per-step logits -> registered handler -> emitted token. The step
        count follows max_tokens when it is small/explicit (forced scoring,
        max_tokens caps), else the planned response length (mimicking EOS)."""
        import ctypes

        handler = self.custom_samplers[cb_name]
        planned = self.tokenizer.encode(self._response_for(text)).ids
        limit = self.max_tokens.get(handle.value, capi.MAX_NUM_TOKENS_UNLIMITED)
        steps = limit if limit <= 256 else min(limit, len(planned))
        for i in range(steps):
            logits = (ctypes.c_float * self.N_VOCAB)()
            target = planned[i] if i < len(planned) else 0
            if target >= self.N_VOCAB:  # vocab grew past the fake width
                target = 0
            logits[target] = self.PLANNED_BOOST
            ids = handler(ctypes.addressof(logits), self.N_VOCAB, 1)
            tok = int(ids[0])
            piece = self.tokenizer.decode([tok])
            on_token(piece + (" " if i < steps - 1 else ""), capi.SENTENCE_CONTINUE)
        on_token("", capi.SENTENCE_END)
        return 0

    def _query_native_logprobs(self, handle, text: str, params: dict, on_token) -> int:
        """QAIRT 2.52's basic sampler with the logprobs callback on: the SDK
        picks each planned token itself and reports it (logprob -0.25, and
        top-logprobs alternatives at -1, -2, ... after it) before the text."""
        cb = self.logprobs_callbacks[handle.value]
        planned = self.tokenizer.encode(self._response_for(text)).ids
        limit = self.max_tokens.get(handle.value, capi.MAX_NUM_TOKENS_UNLIMITED)
        n_top = int(params.get("top-logprobs", "0"))
        steps = min(limit, len(planned))
        for i in range(steps):
            tok = planned[i]
            # Out of order on purpose: the SDK's come out of a heap.
            top = [((tok + k) % self.N_VOCAB, -float(k)) for k in range(n_top, 0, -1)]
            cb(tok, -0.25, top)
            piece = self.tokenizer.decode([tok])
            on_token(piece + (" " if i < steps - 1 else ""), capi.SENTENCE_CONTINUE)
        on_token("", capi.SENTENCE_END)
        return 0

    def register_custom_sampler(self, name: str, on_logits) -> None:
        self.custom_samplers[name] = on_logits

    def reset(self, handle) -> int:
        self.reset_count += 1
        return 0

    def signal_abort(self, handle) -> int:
        self.abort_signals += 1
        return 0

    def save_state(self, handle, path: str) -> int:
        self.saved_states[path] = True
        with open(path, "wb") as f:
            f.write(b"fake-kv-state")
        return 0

    def restore_state(self, handle, path: str) -> int:
        # A completed save can be renamed before it is restored.
        try:
            return 0 if Path(path).read_bytes() == b"fake-kv-state" else -1
        except OSError:
            return -1

    # ------------------------------------------------------------ parameters

    def set_max_tokens(self, handle, max_tokens) -> int:
        self.max_tokens[handle.value] = \
            int(max_tokens) if max_tokens else capi.MAX_NUM_TOKENS_UNLIMITED
        return capi.STATUS_SUCCESS

    def set_stop_sequences(self, handle, stop) -> int:
        self.stop_sequences[handle.value] = stop
        return capi.STATUS_SUCCESS

    def apply_sampler_params(self, handle, params) -> set[str]:
        self.sampler_params[handle.value] = params
        return set()

    def apply_sampler_params_to_handle(self, sampler_h, params) -> set[str]:
        return set()

    # ------------------------------------------------------------ grammar

    def set_grammar(self, handle, kind, path) -> int:
        content = None
        if path is not None:
            with open(path, encoding="utf-8") as f:
                content = f.read()
        self.grammar_calls.append((handle.value, kind, content))
        if self.set_grammar_status != 0:
            return self.set_grammar_status
        if kind is None:
            self.grammar.pop(handle.value, None)
        else:
            self.grammar[handle.value] = (kind, content)
        return 0

    def api_version(self) -> str:
        return f"1.{self.api_minor}.0"

    def api_version_tuple(self):
        return (1, self.api_minor, 0)

    @property
    def legacy_runtime(self) -> bool:
        return self.api_minor < 22

    # ------------------------------------------------------------ 2.52 additions

    @property
    def has_native_logprobs(self) -> bool:
        return not self.legacy_runtime

    @property
    def has_sdk_prefix_cache(self) -> bool:
        return not self.legacy_runtime

    @property
    def has_profile_clear(self) -> bool:
        return not self.legacy_runtime

    @property
    def has_standalone_tokenizer(self) -> bool:
        return not self.legacy_runtime

    def get_sampler(self, handle):
        return FakeHandle(5000 + handle.value)

    def register_logprobs_callback(self, sampler_h, on_logprobs) -> int:
        dialog = sampler_h.value - 5000
        if on_logprobs is None:
            self.logprobs_callbacks.pop(dialog, None)
        else:
            self.logprobs_callbacks[dialog] = on_logprobs
        return 0

    def flush_prefix_cache(self, handle) -> int:
        self.flushed_prefix_caches.append(handle.value)
        return 0

    def clear_profile(self, profile) -> int:
        self.cleared_profiles.append(profile)
        return 0

    def create_tokenizer(self, tokenizer_path: str):
        self.created_tokenizers.append(tokenizer_path)
        if self.tokenizer is None:
            raise RuntimeError("GenieTokenizer_create failed: -1")
        return self.tokenizer

    # ------------------------------------------------------------ introspection

    def get_value_string(self, handle, key) -> str:
        return ""

    def get_context_occupancy(self, handle) -> int:
        return 0

    def get_applied_lora(self, handle) -> str:
        return self.applied_lora.get(handle.value, "")

    # ------------------------------------------------------------ LoRA

    def apply_lora(self, handle, engine: str, adapter: str) -> int:
        self.applied_lora[handle.value] = adapter
        return 0

    def set_lora_strength(self, handle, engine: str, tensor: str, alpha: float) -> int:
        self.lora_strengths.append((handle.value, engine, tensor, alpha))
        return self.lora_strength_status

    def release_lora_memory(self, handle, engine: str, adapter: str) -> int:
        self.applied_lora.pop(handle.value, None)
        return 0

    # ------------------------------------------------------------ performance

    def set_performance_policy(self, handle, policy_value: int) -> int:
        self.performance_policy[handle.value] = policy_value
        return 0

    def get_performance_policy(self, handle) -> int:
        return self.performance_policy.get(handle.value, 40)


class FakeVLMNode:
    """Stands in for genie_node.Node so VLMSlot can be built and exercised
    with no libGenie.so and no ctypes — records what vlm.py sends it
    (set_buffer/set_text/set_text_callback) instead of touching the NPU."""

    def __init__(self, config, log_handle=None):
        self.config = config
        self.log_handle = log_handle
        self.buffers: dict = {}
        self.texts: list = []
        self.text_callback = None
        self.freed = False

    def set_text(self, io_name, text):
        self.texts.append((io_name, text))

    def set_buffer(self, io_name, buf):
        self.buffers[io_name] = buf

    def set_text_callback(self, io_name, fn):
        self.text_callback = (io_name, fn)

    def get_sampler(self):
        return FakeHandle(1)

    def reset(self):
        pass

    def free(self):
        self.freed = True


class FakeVLMPipeline:
    """Stands in for genie_node.Pipeline — records add()/connect() calls so
    a test can check a VLMSlot wired the nodes the way its BundleLayout
    said to, without a real GeniePipeline handle."""

    def __init__(self, config_json=None, log_handle=None):
        self.log_handle = log_handle
        self.nodes: list = []
        self.connections: list = []
        self.executed = 0
        self.freed = False

    def add(self, node):
        self.nodes.append(node)

    def connect(self, producer, producer_io, consumer, consumer_io):
        self.connections.append((producer, producer_io, consumer, consumer_io))

    def execute(self):
        self.executed += 1

    def reset(self):
        pass

    def free(self):
        self.freed = True


class FakeTokenizer:
    """Whitespace 'tokenizer' with the two methods the server uses."""

    class _Encoding:
        def __init__(self, ids):
            self.ids = ids

    def __init__(self):
        self._vocab = {}
        self._rev = {}

    def encode(self, text: str):
        ids = []
        for w in text.split():
            if w not in self._vocab:
                self._vocab[w] = len(self._vocab) + 1
                self._rev[self._vocab[w]] = w
            ids.append(self._vocab[w])
        return self._Encoding(ids)

    def decode(self, ids, skip_special_tokens=False) -> str:
        return " ".join(self._rev.get(i, f"<unk{i}>") for i in ids)
