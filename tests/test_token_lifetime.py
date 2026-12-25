"""Token budgets, logprobs and the lifetime of a slot's tokenizer."""

import ctypes
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from genie_server import app, capi
from genie_server.slots import ModelAssets

CHAT = "/v1/chat/completions"
RAW = "/v1/completions"
MESSAGES = [{"role": "user", "content": "hello there"}]


def _switch(state, slot, *, context=None, tokenizer=None, unload_first=True):
    model = slot.model_root / "next"
    dialog = {"context": context or {"bos-token": 7}}
    assets = ModelAssets(state.lib.create_dialog(b"{}"), b"{}", dialog, tokenizer,
                         "chatml", slot.tool_format, model, cache_fingerprint="next")
    state.manager.load_model = lambda *args: assets
    with slot.lock:
        state.manager.switch_model(slot, model, unload_first=unload_first)


@pytest.mark.parametrize("path,body", [(CHAT, {"messages": MESSAGES}), (RAW, {"prompt": "one two"})])
@pytest.mark.parametrize("stream", [False, True])
def test_one_count_for_check_limit_and_usage(state, client, path, body, stream):
    slot, = state.manager.slots
    slot.dialog_cfg["context"] = {"size": 10, "bos-token": 0}
    slot.tokenizer.encode = Mock(return_value=SimpleNamespace(ids=[1, 2, 3]))
    response = client.post(path, json={**body, "stream": stream,
                                       "stream_options": {"include_usage": True}})
    assert response.status_code == 200
    slot.tokenizer.encode.assert_called_once()
    assert state.lib.max_tokens[slot.handle.value] == 6
    if stream:
        usage, = [json.loads(line[6:])["usage"] for line in response.text.splitlines()
                  if line.startswith("data: {") and json.loads(line[6:]).get("usage")]
    else:
        usage = response.json()["usage"]
    assert usage["prompt_tokens"] == 4


def test_entire_batch_is_planned_before_the_first_query(state, client):
    slot, = state.manager.slots
    first = state.lib.query

    def run(*args):
        assert slot.tokenizer.encode.call_count == 2
        return first(*args)

    state.lib.query = run
    slot.tokenizer.encode = Mock(wraps=slot.tokenizer.encode)
    result = client.post(RAW, json={"prompt": ["one", "two three"]})
    assert result.status_code == 200
    assert slot.tokenizer.encode.call_count == 2
    assert result.json()["usage"]["prompt_tokens"] == 3


@pytest.mark.parametrize("mode", ["raw", "chat", "scoring"])
@pytest.mark.parametrize("sdk_tokenizer", [False, True])
def test_switch_after_collection_keeps_answering_vocabulary(
        state, client, tmp_path, monkeypatch, mode, sdk_tokenizer):
    state.lib.api_minor = 22
    state.prompt_logprobs_enabled = True
    slot, = state.manager.slots
    old = slot.tokenizer
    if sdk_tokenizer:
        native = SimpleNamespace(GenieTokenizer_free=Mock(return_value=0))
        tok = capi.GenieTokenizer(native, ctypes.c_void_p(1), str(tmp_path / "tokenizer.json"))
        tok.encode = old.encode

        def spellings(ids):
            assert tok._handle is not None
            return [old.decode([i]) for i in ids]

        tok.subwords = spellings
        slot.tokenizer = tok

    original = app._collect_or_raise

    async def switch(*args, **kwargs):
        text = await original(*args, **kwargs)
        _switch(state, slot)
        return text

    monkeypatch.setattr(app, "_collect_or_raise", switch)
    if mode == "chat":
        result = client.post(CHAT, json={"messages": MESSAGES, "logprobs": True,
                                         "top_logprobs": 2, "max_tokens": 1})
    else:
        result = client.post(RAW, json={"prompt": "one two", "logprobs": 2,
                                        "echo": mode == "scoring", "max_tokens": 1})
    assert result.status_code == 200, result.text
    data = result.json()
    assert data["model"] == "qwen3-test" and slot.active_model_id == "next"
    if sdk_tokenizer:
        native.GenieTokenizer_free.assert_called_once()
    lp = data["choices"][0]["logprobs"]
    if mode == "chat":
        first = lp["content"][0]
        assert first["token"] == "Hello" and first["bytes"] == list(b"Hello")
        assert len(first["top_logprobs"]) == 2
    else:
        assert data["usage"]["prompt_tokens"] == 2
        if mode == "scoring":
            assert lp["tokens"][:2] == ["one", "two"]
        else:
            assert lp["tokens"] == ["Hello"]


def test_chat_logprobs_decode_once_per_chosen_token_and_alternative():
    from genie_server.logprobs import chat_logprobs

    decoded = []
    words = {1: "日", 2: " hello", 3: "<end>", 4: ""}

    def decode(ids, skip_special_tokens=True):
        assert not skip_special_tokens
        decoded.extend(ids)
        return words[ids[0]]

    result = chat_logprobs(SimpleNamespace(decode=decode), [
        (1, -0.123456789, [(2, -1.5), (3, -2.0)]), (4, 0.0, [])])
    assert result == {"content": [
        {"token": "日", "logprob": -0.12345679, "bytes": [230, 151, 165],
         "top_logprobs": [
             {"token": " hello", "logprob": -1.5, "bytes": list(b" hello")},
             {"token": "<end>", "logprob": -2.0, "bytes": list(b"<end>")}]},
        {"token": "", "logprob": 0.0, "bytes": [], "top_logprobs": []}]}
    assert sorted(decoded) == [1, 2, 3, 4]


def test_chat_logprobs_keeps_distinct_partial_bytes_for_identical_display_text():
    from genie_server.logprobs import chat_logprobs

    decoder = capi.TokenBytes({3: b"\xe6\x97", 4: b"\xa5"})
    result = chat_logprobs(decoder, [(3, -0.25, [(4, -1.0)])])
    assert result == {"content": [
        {"token": "�", "logprob": -0.25, "bytes": [230, 151],
         "top_logprobs": [{"token": "�", "logprob": -1.0, "bytes": [165]}]}]}


def test_sdk_snapshot_preserves_partial_utf8_and_deduplicates_ids(tmp_path):
    path = tmp_path / "tokenizer.json"
    path.write_text('{"decoder":{"type":"ByteLevel"}}')
    tok = capi.GenieTokenizer(None, None, str(path))
    tok.subwords = Mock(return_value=["æĹ", "¥"])
    decoder = tok.snapshot([3, 4, 3])
    tok.subwords.assert_called_once_with([3, 4])
    assert decoder.token_bytes(3) == b"\xe6\x97"
    assert decoder.decode([3]) == "�"
    assert decoder.decode([3, 4]) == "日"


@pytest.mark.parametrize("operation", ["encode", "decode"])
def test_free_waits_for_native_call_and_stale_calls_never_enter_sdk(tmp_path, operation):
    entered, release, closing = threading.Event(), threading.Event(), threading.Event()
    events = []

    class Native:
        def call(self, *args):
            events.append("start")
            entered.set()
            assert release.wait(3)
            events.append("end")
            return -7

        GenieTokenizer_encode = GenieTokenizer_decodeToSubWords = call

        def GenieTokenizer_free(self, handle):
            events.append("free")
            return 0

    tok = capi.GenieTokenizer(Native(), ctypes.c_void_p(1), str(tmp_path / "tokenizer.json"))

    def close():
        closing.set()
        tok.free()

    with ThreadPoolExecutor(max_workers=2) as pool:
        call = pool.submit(tok.encode, "x") if operation == "encode" else pool.submit(tok.decode, [1])
        try:
            assert entered.wait(3)
            done = pool.submit(close)
            assert closing.wait(3)
            assert not done.done()
        finally:
            release.set()
        with pytest.raises(RuntimeError, match="failed: -7"):
            call.result(timeout=3)
        done.result(timeout=3)
    tok.free()
    with pytest.raises(capi.TokenizerClosedError):
        tok.encode("x")
    with pytest.raises(capi.TokenizerClosedError):
        tok.decode([1])
    assert events == ["start", "end", "free"]


@pytest.mark.parametrize("prompt", ["hello", [1]])
def test_retired_tokenizer_during_planning_returns_conflict(client, state, tmp_path, prompt):
    slot, = state.manager.slots
    slot.tokenizer = capi.GenieTokenizer(None, None, str(tmp_path / "tokenizer.json"))
    response = client.post(RAW, json={"prompt": prompt})
    assert response.status_code == 409
    assert response.json()["error"]["param"] == "slot"
    assert not state.lib.queries


@pytest.mark.parametrize("extra,bos,expected", [(0, None, 200), (1, None, 400),
                                                (0, 0, 400), (1, 0, 400)])
def test_prompt_scoring_context_includes_bos_and_optional_step(
        state, client, extra, bos, expected):
    state.prompt_logprobs_enabled = True
    state.manager.slots[0].dialog_cfg["context"] = {"size": 3, "bos-token": bos}
    result = client.post(RAW, json={"prompt": ["a b", "one two three"], "logprobs": 1,
                                     "echo": True, "max_tokens": extra})
    assert result.status_code == expected
    if expected == 400:
        assert result.json()["error"]["code"] == "context_length_exceeded"
        assert not state.lib.queries


@pytest.fixture
def hf_bos_slot(state):
    from tokenizers import Tokenizer, models, pre_tokenizers, processors

    tok = Tokenizer(models.WordLevel({"<s>": 0, "one": 1, "two": 2}))
    tok.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tok.post_processor = processors.TemplateProcessing(
        single="<s> $A", special_tokens=[("<s>", 0)])
    assert tok.encode("one two").ids == [0, 1, 2]
    slot, = state.manager.slots
    slot.tokenizer = tok
    slot.dialog_cfg["context"] = {"size": 3, "bos-token": 0, "n-vocab": 3}
    return slot


@pytest.mark.parametrize("prompt", [[1, 2], "one two"])
@pytest.mark.parametrize("extra", [0, 1])
def test_scoring_counts_only_sdk_bos(state, client, hf_bos_slot, prompt, extra):
    state.prompt_logprobs_enabled = True
    result = client.post(RAW, json={"prompt": prompt, "echo": True, "logprobs": 1,
                                    "max_tokens": extra})
    if extra:
        assert result.status_code == 400
        assert result.json()["error"]["code"] == "context_length_exceeded"
        assert "4 tokens" in result.json()["error"]["message"]
        assert not state.lib.queries
    else:
        assert result.status_code == 200, result.text
        assert state.lib.queries == ["one"]
        assert result.json()["usage"]["prompt_tokens"] == 2


def test_hf_bos_leaves_room_for_generation(state, client, hf_bos_slot):
    result = client.post(RAW, json={"prompt": "one"})
    assert result.status_code == 200, result.text
    assert result.json()["usage"]["prompt_tokens"] == 2
    assert state.lib.max_tokens[hf_bos_slot.handle.value] == 1


def test_explicit_bos_is_still_an_input_id(state, client, hf_bos_slot):
    state.prompt_logprobs_enabled = True
    result = client.post(RAW, json={"prompt": [0, 1], "echo": True, "logprobs": 1,
                                    "max_tokens": 0})
    assert result.status_code == 200, result.text
    assert state.lib.queries == ["<s>"]
    assert result.json()["usage"]["prompt_tokens"] == 2


def test_vlm_counts_one_bos_per_text_segment(hf_bos_slot):
    from genie_server.vlm import VLMSlot, count_prompt_tokens

    slot = VLMSlot.__new__(VLMSlot)
    slot.spec = SimpleNamespace(vision_tokens_per_step=16)
    slot.tokenizer = hf_bos_slot.tokenizer
    slot.text_encoder_bos = 0
    segments = [("text", "one"), ("step", (0,)), ("text", "two")]
    assert count_prompt_tokens(slot, segments) == 2 + 16 + 2


def test_scoring_rejects_split_utf8_before_any_query(state, client):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers

    tok = Tokenizer(models.BPE(vocab={c: i for i, c in enumerate("xæĹ¥ï¿½")}, merges=[]))
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    ids = tok.encode("日").ids
    assert tok.decode(ids) == "日" and tok.decode(ids[:1]) == "\ufffd"
    state.prompt_logprobs_enabled = True
    state.manager.slots[0].tokenizer = tok
    params = {"echo": True, "logprobs": 1, "max_tokens": 0}
    result = client.post(RAW, json={**params, "prompt": [[0, 0], ids]})
    assert result.status_code == 400
    assert result.json()["error"]["param"] == "prompt"
    assert "first token" in result.json()["error"]["message"]
    # A single ID has no score unless a trailing token was requested.
    assert client.post(RAW, json={**params, "prompt": ids[:1]}).status_code == 200
    trailing = client.post(RAW, json={**params, "prompt": ids[:1], "max_tokens": 1})
    assert trailing.status_code == 400
    assert not state.lib.queries


@pytest.mark.parametrize("seed", ["two pieces", "two", "\x00"])
def test_scoring_checks_reencoded_seed(state, client, seed):
    state.prompt_logprobs_enabled = True
    slot, = state.manager.slots
    slot.dialog_cfg["context"].pop("size")
    text = "\x00 two" if seed == "\x00" else "one two"
    ids = slot.tokenizer.encode(text).ids
    slot.tokenizer.decode = lambda *args, **kwargs: seed
    result = client.post(RAW, json={"prompt": ids, "logprobs": 1,
                                    "echo": True, "max_tokens": 0})
    assert result.status_code == 400 and not state.lib.queries


@pytest.mark.parametrize("prompt,scoring", [
    (["one", "two " * 3000], False), ([[1], [5]], False),
    ([[1], [5]], True), ([[1], [2]], True),
])
def test_switch_during_batch_planning_is_a_conflict(state, client, prompt, scoring):
    from fake_genie import FakeTokenizer

    state.prompt_logprobs_enabled = True
    slot, = state.manager.slots
    slot.dialog_cfg["context"]["n-vocab"] = 512
    op = "encode" if isinstance(prompt[0], str) else "decode"
    original = getattr(slot.tokenizer, op)

    def switch(*args, **kwargs):
        result = original(*args, **kwargs)
        _switch(state, slot, context={"size": 2048, "n-vocab": 4},
                tokenizer=FakeTokenizer(), unload_first=False)
        return result

    setattr(slot.tokenizer, op, switch)
    options = {"echo": True, "logprobs": 1, "max_tokens": 0} if scoring else {}
    response = client.post(RAW, json={"prompt": prompt, **options})
    assert slot.active_model_id == "next"
    assert response.status_code == 409, response.text
    assert response.json()["error"]["param"] == "slot"
    assert not state.lib.queries


@pytest.mark.parametrize("missing_native", [False, True])
def test_missing_callback_affects_only_that_path_and_dialog(state, client, missing_native):
    state.lib.api_minor = 22
    state.prompt_logprobs_enabled = True
    slot, = state.manager.slots
    name = "_query_native_logprobs" if missing_native else "_query_custom"
    original = getattr(state.lib, name)

    def silent(handle, text, params, emit):
        emit("x", capi.SENTENCE_CONTINUE)
        return 0

    setattr(state.lib, name, silent)
    body = {"prompt": "one two", "logprobs": 1, "max_tokens": 1}
    bad = dict(body, echo=not missing_native)
    assert client.post(RAW, json=bad).status_code == 400
    assert client.post(RAW, json=dict(body, echo=missing_native)).status_code == 200
    assert client.post(RAW, json=bad).status_code == 400
    assert len(state.lib.queries) == 2
    setattr(state.lib, name, original)
    _switch(state, slot)
    slot.tokenizer = state.lib.tokenizer
    assert client.post(RAW, json=bad).status_code == 200
