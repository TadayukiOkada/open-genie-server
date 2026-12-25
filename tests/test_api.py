"""Offline HTTP API tests (FakeGenieLib — no NPU, no libGenie.so)."""

import json
import threading
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from genie_server import capi
from genie_server.app import create_app
from genie_server.prefix_cache import PrefixCache

FAKE_RESPONSE = "Hello world from Genie!"


def sse_events(body: str) -> list:
    events = []
    for line in body.splitlines():
        if line.startswith("data: "):
            payload = line[len("data: "):]
            events.append(payload if payload == "[DONE]" else json.loads(payload))
    return events


# ---------------------------------------------------------------- basics

def test_health(client):
    for path in ("/health", "/v1/health"):
        r = client.get(path)
        assert r.status_code == 200
        assert r.json() == {"status": "ok"}


def test_models_list(client):
    for path in ("/v1/models", "/models"):
        r = client.get(path)
        assert r.status_code == 200
        data = r.json()
        assert data["object"] == "list"
        ids = [m["id"] for m in data["data"]]
        assert "genie-local" in ids
        assert "qwen3-test" in ids


def test_retrieve_model(client):
    r = client.get("/v1/models/anything-goes")
    assert r.status_code == 200
    assert r.json()["id"] == "anything-goes"


def test_bad_json_body_is_openai_error(client):
    r = client.post("/v1/chat/completions", content=b"{not json",
                    headers={"content-type": "application/json"})
    assert r.status_code == 400
    err = r.json()["error"]
    assert err["type"] == "invalid_request_error"


@pytest.mark.parametrize("path,body,field", [
    ("/v1/completions", {"prompt": "hi", "model": ["name"]}, "model"),
    ("/completions", {"prompt": "hi", "slot": False}, "slot"),
    ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}],
                              "slot": "default", "model": {}}, "model"),
    ("/chat/completions", {"messages": [{"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:,x"}}]}], "slot": []}, "slot"),
    ("/v1/prefix/warmup", {"system_prompt": "hi", "model": None}, "model"),
    ("/v1/lora/apply", {"slot": ["default"]}, "slot"),
    ("/v1/lora/strength", {"model": 1}, "model"),
    ("/v1/lora/release", {"slot": {}}, "slot"),
    ("/v1/server/performance_policy", {"model": False}, "model"),
])
def test_invalid_slot_selector(state, client, path, body, field):
    r = client.post(path, json=body)
    assert r.status_code == 400, r.text
    assert r.json()["error"]["param"] == field
    assert not state.lib.queries and not state.lib.reset_count


# ---------------------------------------------------------------- chat

@pytest.mark.parametrize("bad,path", [
    (None, "messages[1]"),
    (["hello"], "messages[1]"),
    ({"role": [], "content": "hi"}, ".role"),
    ({"role": "user", "content": {}}, ".content"),
    ({"role": "system", "content": None}, ".content"),
    ({"role": "user", "content": [None]}, ".content[0]"),
    ({"role": "user", "content": [{"type": []}]}, ".content[0].type"),
    ({"role": "user", "content": [{"type": "unsupported"}]}, ".content[0].type"),
    ({"role": "user", "content": [{"type": "text", "text": 7}]}, ".content[0].text"),
    ({"role": "user", "content": [{"type": "image_url", "image_url": "x"}]},
     ".content[0].image_url"),
    ({"role": "user", "content": [{"type": "video_url", "video_url": {"url": []}}]},
     ".content[0].video_url.url"),
    ({"role": "user", "content": [
        {"type": "image_url", "image_url": {"url": "data:,x"}}, False]}, ".content[1]"),
    ({"role": "assistant", "content": None, "tool_calls": {}}, ".tool_calls"),
    ({"role": "assistant", "content": None, "tool_calls": [None]}, ".tool_calls[0]"),
    ({"role": "assistant", "tool_calls": [{"function": "f"}]}, ".tool_calls[0].function"),
])
def test_invalid_chat_message_before_routing(state, client, bad, path):
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}, bad], "stream": True})
    assert r.status_code == 400, r.text
    error = r.json()["error"]
    assert error["type"] == "invalid_request_error" and error["param"] == "messages"
    assert path in error["message"]
    assert not state.lib.queries and not state.lib.reset_count


def test_chat_accepts_extra_fields_and_null_tool_call_content(state, client):
    r = client.post("/v1/chat/completions", json={
        "metadata": {"client": True},
        "messages": [
            {"role": "user", "extra": 1, "content": [
                {"type": "text", "text": "weather?", "extra": [1]}]},
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": "c", "function": {"name": "f", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c", "content": "sunny"}]})
    assert r.status_code == 200, r.text
    assert "weather?" in state.lib.queries[-1] and "sunny" in state.lib.queries[-1]


def test_chat_completion_sync(client):
    r = client.post("/v1/chat/completions", json={
        "model": "genie-local",
        "messages": [{"role": "user", "content": "hi"}],
    })
    assert r.status_code == 200
    data = r.json()
    assert data["object"] == "chat.completion"
    choice = data["choices"][0]
    assert choice["message"]["role"] == "assistant"
    assert choice["message"]["content"] == FAKE_RESPONSE
    assert choice["finish_reason"] == "stop"
    usage = data["usage"]
    assert usage["prompt_tokens"] > 0
    assert usage["completion_tokens"] == 4  # fake emits 4 word-chunks
    assert usage["total_tokens"] == usage["prompt_tokens"] + usage["completion_tokens"]


def test_chat_completion_content_parts_array(client, state):
    """Open WebUI-style parts-array content must be flattened, not repr()'d."""
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user",
                      "content": [{"type": "text", "text": "hello there"}]}],
    })
    assert r.status_code == 200
    # The rendered prompt must contain the flattened text, not "[{'type': ..."
    assert state.lib.reset_count == 1


def test_chat_completion_stream(client):
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}],
        "stream": True,
        "stream_options": {"include_usage": True},
    })
    assert r.status_code == 200
    events = sse_events(r.text)
    assert events[-1] == "[DONE]"
    # First chunk carries the assistant role delta.
    assert events[0]["choices"][0]["delta"]["role"] == "assistant"
    text = "".join(
        e["choices"][0]["delta"].get("content", "")
        for e in events[:-1] if isinstance(e, dict) and e.get("choices"))
    assert text == FAKE_RESPONSE
    finals = [e for e in events[:-1]
              if isinstance(e, dict) and e.get("choices")
              and e["choices"][0].get("finish_reason")]
    assert finals[-1]["choices"][0]["finish_reason"] == "stop"
    usage_events = [e for e in events[:-1] if isinstance(e, dict) and e.get("usage")]
    assert len(usage_events) == 1
    assert usage_events[0]["usage"]["completion_tokens"] == 4


def test_chat_max_tokens_length_finish(client):
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}],
        "max_tokens": 2,
    })
    assert r.status_code == 200
    choice = r.json()["choices"][0]
    assert choice["finish_reason"] == "length"
    assert r.json()["usage"]["completion_tokens"] == 2


def test_chat_query_error_is_500(client):
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "ERROR please"}],
    })
    assert r.status_code == 500
    assert "GenieDialog_query" in r.json()["error"]["message"]


@pytest.mark.parametrize("path,body", [
    ("/v1/chat/completions", {"messages": [{"role": "user", "content": "go"}]}),
    ("/v1/completions", {"prompt": "go"}),
])
@pytest.mark.parametrize("status,terminal", [
    (-1, capi.SENTENCE_END),
    (capi.WARNING_ABORTED, capi.SENTENCE_END),
    (capi.STATUS_SUCCESS, capi.SENTENCE_ABORT),
    (capi.WARNING_CONTEXT_EXCEEDED, capi.SENTENCE_ABORT),
    (capi.WARNING_CONTEXT_EXCEEDED, capi.SENTENCE_END),
])
def test_query_verdict_after_output(state, client, path, body, status, terminal):
    def query(handle, text, sentence_code, on_token):
        on_token("fragment", capi.SENTENCE_CONTINUE)
        on_token("", terminal)
        return status

    state.lib.query = query
    response = client.post(path, json=body)
    if status == capi.WARNING_CONTEXT_EXCEEDED and terminal != capi.SENTENCE_ABORT:
        assert response.status_code == 200
        assert response.json()["choices"][0]["finish_reason"] == "length"
    else:
        assert response.status_code == 500
        assert "error" in response.json() and "choices" not in response.json()


@pytest.mark.parametrize("status", [-1, capi.WARNING_ABORTED])
def test_failed_stream_discards_pending_tools_and_usage(client, state, status):
    real_query = state.lib.query

    def fail_at_end(*args):
        real_query(*args)
        return status

    state.lib.query = fail_at_end
    response = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "TOOLCALL weather"}],
        "tools": [{"type": "function", "function": {"name": "get_weather"}}],
        "stream": True, "stream_options": {"include_usage": True},
    })
    events = sse_events(response.text)
    assert events[-1] == "[DONE]"
    assert events[-2]["error"]["type"] == "server_error"
    for event in events[:-2]:
        assert "usage" not in event
        choice = event["choices"][0]
        assert choice["finish_reason"] is None
        assert "tool_calls" not in choice["delta"]


def test_chat_rejects_n_gt_1(client):
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}], "n": 2})
    assert r.status_code == 400
    assert r.json()["error"]["param"] == "n"


def test_chat_rejects_tool_choice_required(client):
    """"required" guarantees a call in OpenAI's semantics. Silently treating
    it as "auto" hands the caller prose where their code reads tool_calls."""
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"type": "function", "function": {"name": "f"}}],
        "tool_choice": "required"})
    assert r.status_code == 400
    err = r.json()["error"]
    assert err["param"] == "tool_choice"
    assert "auto" in err["message"]


def test_chat_rejects_tool_choice_named_function(client):
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [{"type": "function", "function": {"name": "get_weather"}}],
        "tool_choice": {"type": "function",
                        "function": {"name": "get_weather"}}})
    assert r.status_code == 400
    err = r.json()["error"]
    assert err["param"] == "tool_choice"
    assert "get_weather" in err["message"]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("extra,param", [
    ({"tool_choice": {"type": "function", "function": "weather"}}, "tool_choice"),
    ({"tools": {"type": "function", "function": {"name": "weather"}}}, "tools"),
    ({"tools": {}}, "tools"),
    ({"tools": False}, "tools"),
    ({"tools": [None]}, "tools"),
    ({"tools": [{"function": "weather"}]}, "tools"),
    ({"tools": [{"function": {}}]}, "tools"),
    ({"tools": [{"function": {"name": ""}}]}, "tools"),
    ({"tools": [{"function": {"name": " "}}]}, "tools"),
    ({"tools": [{"type": None, "function": {"name": "weather"}}]}, "tools"),
    ({"tools": [{"type": [], "name": "weather"}]}, "tools"),
    ({"tools": [{"function": {"name": 1}}]}, "tools"),
    ({"tools": {"name": "weather"}, "tool_choice": "none"}, "tools"),
    ({"tools": [{"function": {"name": "weather", "parameters": []}}]}, "tools"),
    ({"chat_template_kwargs": False}, "chat_template_kwargs"),
    ({"chat_template_kwargs": []}, "chat_template_kwargs"),
    ({"chat_template_kwargs": ""}, "chat_template_kwargs"),
    ({"chat_template_kwargs": 0}, "chat_template_kwargs"),
])
def test_bad_chat_options_fail_before_inference_or_streaming(client, state, stream, extra, param):
    r = _chat(client, stream=stream, **extra)
    assert r.status_code == 400, r.text
    error = r.json()["error"]
    assert (error["type"], error["param"]) == ("invalid_request_error", param)
    assert not state.lib.reset_count and not state.lib.queries


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("template", ["chatml", "gemma4", "qwen3_5"])
@pytest.mark.parametrize("tool,path", [
    ({"type": "function", "function": {"name": "weather", "parameters": "object"}},
     "function.parameters"),
    ({"type": "custom", "function": {"name": "weather"}}, "type"),
])
def test_bad_tool_declaration_rejected_before_rendering(client, state, template, stream, tool, path):
    from genie_server import tool_formats

    slot = state.manager.slots[0]
    slot.chat_template = template
    slot.tool_format = tool_formats.get(tool_formats.detect(template))
    r = _chat(client, stream=stream, tools=[{"function": {"name": "first"}}, tool])
    assert r.status_code == 400, r.text
    error = r.json()["error"]
    assert error["param"] == "tools"
    assert f"tools[1].{path}" in error["message"]
    assert not state.lib.reset_count and not state.lib.queries


@pytest.mark.parametrize("tools,kwargs", [
    (None, None),
    ([], {}),
    ([{"type": "function", "function": {"name": "weather", "parameters": None}}], {}),
])
def test_optional_chat_options_keep_null_and_empty_containers(client, state, tools, kwargs):
    r = _chat(client, tools=tools, chat_template_kwargs=kwargs)
    assert r.status_code == 200, r.text
    assert ("weather" in state.lib.queries[-1]) == bool(tools)


def test_chat_accepts_supported_tool_choice(client):
    for choice in ("auto", "none"):
        r = client.post("/v1/chat/completions", json={
            "messages": [{"role": "user", "content": "hi"}],
            "tools": [{"type": "function", "function": {"name": "f"}}],
            "tool_choice": choice})
        assert r.status_code == 200, (choice, r.json())


def test_chat_tool_choice_none_suppresses_tool_calls(client):
    """The prompt that makes the fake emit a tool call must come back as
    plain text once tool injection is disabled."""
    body = {"messages": [{"role": "user", "content": "TOOLCALL what is the weather"}],
            "tools": [{"type": "function", "function": {
                "name": "get_weather", "description": "Get weather",
                "parameters": {"type": "object",
                               "properties": {"city": {"type": "string"}}}}}]}
    r = client.post("/v1/chat/completions", json={**body, "tool_choice": "none"})
    assert r.status_code == 200
    choice = r.json()["choices"][0]
    assert choice["finish_reason"] != "tool_calls"
    assert not choice["message"].get("tool_calls")


def test_completions_ignores_tool_choice(client):
    """tool_choice is a chat-only field; /v1/completions must not start
    rejecting requests that happen to carry it."""
    r = client.post("/v1/completions", json={"prompt": "a", "tool_choice": "required"})
    assert r.status_code == 200


def test_chat_rejects_logprobs_with_stream(client):
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}],
        "logprobs": True, "stream": True})
    assert r.status_code == 400
    assert r.json()["error"]["param"] == "logprobs"


def test_chat_rejects_bad_max_tokens(client):
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}], "max_tokens": 0})
    assert r.status_code == 400


def test_chat_sampling_params_reach_sdk(client, state):
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": 0.0,
    })
    assert r.status_code == 200
    handle_id = state.manager.slots[0].handle.value
    params = state.lib.sampler_params[handle_id]
    # temperature=0 => greedy via top-k=1 (SDK cannot take temp=0 at runtime)
    assert params["top-k"] == "1"


def test_chat_stop_sequences_reach_sdk(client, state):
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}],
        "stop": ["###", "\n\n"],
    })
    assert r.status_code == 200
    handle_id = state.manager.slots[0].handle.value
    assert state.lib.stop_sequences[handle_id] == ["###", "\n\n"]


# ---------------------------------------------------------------- logprobs

FAKE_WORDS = FAKE_RESPONSE.split()


def test_chat_logprobs_sync(client):
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}],
        "logprobs": True, "top_logprobs": 2, "temperature": 0,
    })
    assert r.status_code == 200
    choice = r.json()["choices"][0]
    assert choice["message"]["content"] == FAKE_RESPONSE
    content = choice["logprobs"]["content"]
    assert [e["token"] for e in content] == FAKE_WORDS
    for e in content:
        assert e["logprob"] <= 0
        assert len(e["top_logprobs"]) == 2
        # greedy: the chosen token is the top-1 alternative
        assert e["top_logprobs"][0]["token"] == e["token"]
        assert e["bytes"] == list(e["token"].encode())


def test_completions_logprobs_sync(client):
    r = client.post("/v1/completions", json={
        "prompt": "Say hi", "logprobs": 2, "temperature": 0,
    })
    assert r.status_code == 200
    choice = r.json()["choices"][0]
    assert choice["text"] == FAKE_RESPONSE
    lp = choice["logprobs"]
    assert lp["tokens"] == FAKE_WORDS
    assert len(lp["token_logprobs"]) == len(FAKE_WORDS)
    assert all(isinstance(v, float) and v <= 0 for v in lp["token_logprobs"])
    assert all(len(d) == 2 for d in lp["top_logprobs"])
    assert lp["text_offset"][0] == 0
    assert lp["text_offset"] == sorted(lp["text_offset"])


def test_logprobs_runtime_without_logits_callback(client, state):
    """Some runtimes accept custom sampling but never call its logits hook."""
    from genie_server import capi

    def no_logits(handle, text, cb_name, on_token):
        on_token("Hello", capi.SENTENCE_CONTINUE)
        on_token("", capi.SENTENCE_END)
        return 0

    state.lib._query_custom = no_logits
    requests = [
        ("/v1/chat/completions", {
            "messages": [{"role": "user", "content": "hi"}],
            "logprobs": True}),
        ("/v1/completions", {"prompt": "hi", "logprobs": 1}),
    ]
    client.post("/v1/server/prompt_logprobs", json={"enabled": True})
    requests.append(("/v1/completions", {
        "prompt": "a b c", "echo": True, "logprobs": 1, "max_tokens": 0}))
    queries_before = len(state.lib.queries)
    for path, body in requests:
        response = client.post(path, json=body)
        assert response.status_code == 400
        error = response.json()["error"]
        assert error["code"] == "logprobs_not_supported"
        assert error["param"] == "logprobs"
        assert "logits callback" in error["message"]
    # The first request stops at its first token; the slot remembers the
    # result, so the later requests never reach the runtime.
    assert len(state.lib.queries) == queries_before + 1
    assert state.lib.abort_signals == 1


@pytest.mark.parametrize("status", [-1, capi.WARNING_ABORTED])
def test_logprobs_missing_callback_with_failing_query(client, state, status):
    """A query that fails after emitting tokens must not return 200 with
    empty logprobs arrays."""
    from genie_server import capi

    def no_logits_then_fail(handle, text, cb_name, on_token):
        on_token("Hello", capi.SENTENCE_CONTINUE)
        return status

    state.lib._query_custom = no_logits_then_fail
    response = client.post("/v1/completions", json={
        "prompt": "hi", "logprobs": 1})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "logprobs_not_supported"


@pytest.fixture
def outside_logits(state):
    # A real tokenizer ID that round-trips but exceeds the sampler's logits
    # width. This mismatch is only observable once the callback runs.
    tok = state.manager.slots[0].tokenizer
    ids = tok.encode(" ".join(f"t{i}" for i in range(state.lib.N_VOCAB))).ids
    assert ids[-1] == state.lib.N_VOCAB
    return ids[-1]


@pytest.mark.parametrize("position", [0, 1, 2])
def test_invalid_scoring_id_fails_only_that_score(state, client, position, outside_logits):
    state.prompt_logprobs_enabled = True
    params = {"echo": True, "logprobs": 1, "max_tokens": 1}
    prompt = [1, 2, 3]
    prompt[position] = outside_logits
    response = client.post("/v1/completions", json={
        **params, "prompt": prompt})
    assert response.status_code == 500
    assert "out of vocabulary" in response.json()["error"]["message"]
    assert state.lib.abort_signals == 1
    # A scoring failure says nothing about callback support on this slot.
    retry = client.post("/v1/completions", json={**params, "prompt": [1, 2]})
    assert retry.status_code == 200
    assert len(retry.json()["choices"][0]["logprobs"]["tokens"]) == 3


def test_invalid_first_id_is_checked_even_with_only_a_greedy_step(state, client, outside_logits):
    state.prompt_logprobs_enabled = True
    response = client.post("/v1/completions", json={
        "prompt": [outside_logits], "echo": True, "logprobs": 1, "max_tokens": 1})
    assert response.status_code == 500
    assert "out of vocabulary" in response.json()["error"]["message"]


@pytest.mark.parametrize("prompt", [[True], [-1], [[2**31]], [512]])
def test_bad_prompt_ids_fail_before_decode_even_without_scoring_steps(
        state, client, prompt):
    state.prompt_logprobs_enabled = True
    state.manager.slots[0].dialog_cfg["context"]["n-vocab"] = state.lib.N_VOCAB
    params = {"echo": True, "logprobs": 1, "max_tokens": 0}
    response = client.post("/v1/completions", json={**params, "prompt": prompt})
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "prompt"
    valid = client.post("/v1/completions", json={**params, "prompt": [0]})
    assert valid.json()["choices"][0]["logprobs"]["token_logprobs"] == [None]
    assert not state.lib.queries


def test_missing_tokenizer_id_is_not_silently_dropped(state, client):
    from tokenizers import Tokenizer, models

    state.prompt_logprobs_enabled = True
    state.manager.slots[0].tokenizer = Tokenizer(models.WordLevel({"ok": 0}))
    response = client.post("/v1/completions", json={
        "prompt": [1], "echo": True, "logprobs": 1, "max_tokens": 0})
    assert response.status_code == 400
    assert response.json()["error"]["param"] == "prompt"
    assert not state.lib.queries


def test_prompt_scoring_checks_ids_even_when_the_step_count_matches(
        client, state, monkeypatch):
    from genie_server.logprobs import LogprobsCollector

    original = LogprobsCollector.on_logits

    def wrong_score(self, *args):
        ids = original(self, *args)
        token, score, top = self.results[-1]
        self.results[-1] = (token + 1, score, top)
        return ids

    monkeypatch.setattr(LogprobsCollector, "on_logits", wrong_score)
    state.prompt_logprobs_enabled = True
    response = client.post("/v1/completions", json={
        "prompt": "one two", "echo": True, "logprobs": 1, "max_tokens": 0})
    assert response.status_code == 500
    assert "mismatch" in response.json()["error"]["message"]


def test_prompt_scoring_rejects_partial_logits_callbacks(client, state):
    """Scores pair with prompt tokens by position, so a runtime that calls the
    logits callback for only some steps must fail rather than shift them."""
    import ctypes
    from genie_server import capi

    def partial_logits(handle, text, cb_name, on_token):
        handler = state.lib.custom_samplers[cb_name]
        logits = (ctypes.c_float * state.lib.N_VOCAB)()
        tok = int(handler(ctypes.addressof(logits), state.lib.N_VOCAB, 1)[0])
        on_token(state.lib.tokenizer.decode([tok]), capi.SENTENCE_CONTINUE)
        on_token("x", capi.SENTENCE_CONTINUE)   # sampled without the hook
        on_token("", capi.SENTENCE_END)
        return 0

    state.lib._query_custom = partial_logits
    client.post("/v1/server/prompt_logprobs", json={"enabled": True})
    response = client.post("/v1/completions", json={
        "prompt": "a b c d", "echo": True, "logprobs": 1, "max_tokens": 0})
    assert response.status_code == 500
    assert "prompt scoring stopped after 1 of" in response.json()["error"]["message"]


def test_completions_logprobs_rejected_with_stream(client):
    r = client.post("/v1/completions", json={
        "prompt": "hi", "logprobs": 1, "stream": True})
    assert r.status_code == 400


def test_prompt_scoring_disabled_by_default(client):
    r = client.post("/v1/completions", json={
        "prompt": "The capital of Japan is Tokyo",
        "echo": True, "logprobs": 1})
    assert r.status_code == 400
    assert "prompt_logprobs" in r.json()["error"]["message"]


def test_prompt_logprobs_toggle(client):
    r = client.get("/v1/server/prompt_logprobs")
    assert r.json()["enabled"] is False
    r = client.post("/v1/server/prompt_logprobs", json={"enabled": True})
    assert r.status_code == 200
    r = client.get("/v1/server/prompt_logprobs")
    assert r.json()["enabled"] is True
    r = client.post("/v1/server/prompt_logprobs", json={"enabled": "yes"})
    assert r.status_code == 400


def test_prompt_scoring_end_to_end(client, state):
    # lm_eval loglikelihood shape: token-id prompt + echo + logprobs.
    client.post("/v1/server/prompt_logprobs", json={"enabled": True})
    tok = state.manager.slots[0].tokenizer
    ids = tok.encode("the quick brown fox jumps").ids
    r = client.post("/v1/completions", json={
        "prompt": [ids], "echo": True, "logprobs": 1, "max_tokens": 0,
    })
    assert r.status_code == 200
    choice = r.json()["choices"][0]
    lp = choice["logprobs"]
    assert len(lp["tokens"]) == len(ids)
    assert lp["token_logprobs"][0] is None      # first token: undefined
    assert lp["top_logprobs"][0] is None
    assert all(isinstance(v, float) for v in lp["token_logprobs"][1:])
    assert all(isinstance(d, dict) and len(d) == 1
               for d in lp["top_logprobs"][1:])
    assert choice["finish_reason"] == "length"
    assert r.json()["usage"]["completion_tokens"] == 0
    assert r.json()["usage"]["prompt_tokens"] == len(ids)


def test_prompt_scoring_rejects_max_tokens(client):
    client.post("/v1/server/prompt_logprobs", json={"enabled": True})
    r = client.post("/v1/completions", json={
        "prompt": "a b c", "echo": True, "logprobs": 1, "max_tokens": 5})
    assert r.status_code == 400


def test_prompt_scoring_accepts_lm_eval_max_tokens_1(client, state):
    """lm_eval's loglikelihood sends max_tokens=1 with echo, then drops the
    last entry (`token_logprobs[ctxlen:-1]`). One real generated token has to
    be there, or every score loses its final continuation token."""
    client.post("/v1/server/prompt_logprobs", json={"enabled": True})
    prompt = "a b c"
    n_prompt = len(state.manager.slots[0].tokenizer.encode(prompt).ids)

    r = client.post("/v1/completions", json={
        "prompt": prompt, "echo": True, "logprobs": 1, "max_tokens": 1})

    assert r.status_code == 200
    body = r.json()
    lp = body["choices"][0]["logprobs"]
    # prompt tokens (first logprob null) + exactly one generated token
    assert len(lp["tokens"]) == n_prompt + 1
    assert lp["token_logprobs"][0] is None
    assert all(x is not None for x in lp["token_logprobs"][1:])
    # what lm_eval actually scores: everything after the context, minus the
    # trailing generated token
    ctxlen = 1
    assert len(lp["token_logprobs"][ctxlen:-1]) == n_prompt - ctxlen
    assert body["usage"]["prompt_tokens"] == n_prompt
    assert body["usage"]["completion_tokens"] == 1
    assert body["choices"][0]["text"].startswith(prompt)
    assert len(body["choices"][0]["text"]) > len(prompt)


def test_prompt_scoring_max_tokens_0_has_no_generated_token(client, state):
    client.post("/v1/server/prompt_logprobs", json={"enabled": True})
    prompt = "a b c"
    n_prompt = len(state.manager.slots[0].tokenizer.encode(prompt).ids)

    r = client.post("/v1/completions", json={
        "prompt": prompt, "echo": True, "logprobs": 1, "max_tokens": 0})

    assert r.status_code == 200
    lp = r.json()["choices"][0]["logprobs"]
    assert len(lp["tokens"]) == n_prompt
    assert r.json()["usage"]["completion_tokens"] == 0


# ---------------------------------------------------------------- tools

def test_chat_tool_calls_sync(client):
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "TOOLCALL what is the weather"}],
        "tools": [{"type": "function", "function": {
            "name": "get_weather", "description": "Get weather",
            "parameters": {"type": "object",
                           "properties": {"city": {"type": "string"}}}}}],
    })
    assert r.status_code == 200
    choice = r.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    tcs = choice["message"]["tool_calls"]
    assert len(tcs) == 1
    assert tcs[0]["function"]["name"] == "get_weather"
    assert json.loads(tcs[0]["function"]["arguments"]) == {"city": "Tokyo"}
    assert "tool_call" not in (choice["message"]["content"] or "")


def test_chat_tool_calls_stream(client):
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "TOOLCALL weather"}],
        "tools": [{"type": "function", "function": {
            "name": "get_weather", "parameters": {}}}],
        "stream": True,
    })
    assert r.status_code == 200
    events = sse_events(r.text)
    streamed_text = "".join(
        e["choices"][0]["delta"].get("content", "")
        for e in events[:-1] if isinstance(e, dict) and e.get("choices"))
    assert "<tool_call>" not in streamed_text  # held back, never leaked
    tool_events = [e for e in events[:-1]
                   if isinstance(e, dict) and e.get("choices")
                   and e["choices"][0]["delta"].get("tool_calls")]
    assert len(tool_events) == 1
    tc = tool_events[0]["choices"][0]["delta"]["tool_calls"][0]
    assert tc["function"]["name"] == "get_weather"
    finals = [e for e in events[:-1]
              if isinstance(e, dict) and e.get("choices")
              and e["choices"][0].get("finish_reason")]
    assert finals[-1]["choices"][0]["finish_reason"] == "tool_calls"


# ---------------------------------------------------------------- completions

def test_completions_sync(client):
    r = client.post("/v1/completions", json={"prompt": "Once upon a time"})
    assert r.status_code == 200
    data = r.json()
    assert data["object"] == "text_completion"
    assert data["choices"][0]["text"] == FAKE_RESPONSE
    assert data["choices"][0]["finish_reason"] == "stop"


def test_completions_echo(client):
    r = client.post("/v1/completions", json={"prompt": "Say hi", "echo": True})
    assert r.json()["choices"][0]["text"] == "Say hi" + FAKE_RESPONSE


def test_completions_batch_prompts(client):
    r = client.post("/v1/completions", json={"prompt": ["one", "two"]})
    assert r.status_code == 200
    choices = r.json()["choices"]
    assert [c["index"] for c in choices] == [0, 1]
    assert all(c["text"] == FAKE_RESPONSE for c in choices)


def test_completions_token_id_prompt(client, state):
    tok = state.manager.slots[0].tokenizer
    ids = tok.encode("hello world").ids
    r = client.post("/v1/completions", json={"prompt": [ids]})
    assert r.status_code == 200
    assert r.json()["choices"][0]["text"] == FAKE_RESPONSE


def test_completions_stream(client):
    r = client.post("/v1/completions", json={"prompt": "hi", "stream": True})
    events = sse_events(r.text)
    assert events[-1] == "[DONE]"
    text = "".join(e["choices"][0]["text"] for e in events[:-1]
                   if isinstance(e, dict))
    assert FAKE_RESPONSE in text


def test_completions_rejects_suffix(client):
    r = client.post("/v1/completions", json={"prompt": "a", "suffix": "b"})
    assert r.status_code == 400


# ---------------------------------------------------------------- management

def test_server_status(client):
    r = client.get("/v1/server/status")
    assert r.status_code == 200
    data = r.json()
    assert data["phase"] == "idle"
    assert data["slots"][0]["name"] == "default"
    assert data["slots"][0]["loaded"] is True


def test_server_idle(client):
    r = client.get("/v1/server/idle")
    assert r.status_code == 200
    assert r.json()["status"] == "idle"


def test_unknown_slot_404(client):
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}], "slot": "nope"})
    assert r.status_code == 404
    assert "Unknown slot" in r.json()["error"]["message"]


def test_lora_apply_and_current(client):
    r = client.post("/v1/lora/apply", json={"lora_adapter_name": "my-adapter"})
    assert r.status_code == 200
    assert r.json()["lora_adapter_name"] == "my-adapter"
    r = client.get("/v1/lora/current")
    assert r.json()["lora_adapter_name"] == "my-adapter"


def test_lora_strength_reaches_the_sdk(state, client):
    """The only path that sets a LoRA blend weight — alpha must arrive as a
    float on the named tensor, on the slot the request selected."""
    r = client.post("/v1/lora/strength",
                    json={"tensor_name": "layer0.q_proj", "alpha": 0.5})
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "applied"
    assert body["slot"] == "default"
    assert body["engine"] == "primary"          # the default engine role
    assert (body["tensor_name"], body["alpha"]) == ("layer0.q_proj", 0.5)
    handle, engine, tensor, alpha = state.lib.lora_strengths[-1]
    assert (engine, tensor) == ("primary", "layer0.q_proj")
    assert isinstance(alpha, float) and alpha == 0.5


def test_lora_strength_accepts_alpha_zero(state, client):
    """0.0 is a meaningful strength (adapter off), not a missing value."""
    r = client.post("/v1/lora/strength",
                    json={"tensor_name": "layer0.q_proj", "alpha": 0})
    assert r.status_code == 200
    assert state.lib.lora_strengths[-1][3] == 0.0


def test_lora_strength_passes_a_non_default_engine_role(state, client):
    r = client.post("/v1/lora/strength", json={
        "engine": "draft", "tensor_name": "layer0.q_proj", "alpha": 1.0})
    assert r.status_code == 200
    assert r.json()["engine"] == "draft"
    assert state.lib.lora_strengths[-1][1] == "draft"


def test_lora_strength_requires_tensor_name_and_alpha(client):
    for body in ({"alpha": 0.5}, {"tensor_name": "layer0.q_proj"}, {}):
        r = client.post("/v1/lora/strength", json=body)
        assert r.status_code == 400, body
        assert "'tensor_name' and 'alpha' are required." \
            in r.json()["error"]["message"]


def test_lora_strength_reports_an_sdk_failure(state, client):
    state.lib.lora_strength_status = 3
    r = client.post("/v1/lora/strength",
                    json={"tensor_name": "layer0.q_proj", "alpha": 0.5})
    assert r.status_code == 500
    assert "GenieDialog_setLoraStrength failed: 3" in r.json()["error"]["message"]


def test_lora_strength_releases_the_slot_lock_after_a_failure(state, client):
    """The SDK call is wrapped in try/finally — a failed call must not leave
    the slot locked for every later request."""
    state.lib.lora_strength_status = 3
    client.post("/v1/lora/strength",
                json={"tensor_name": "layer0.q_proj", "alpha": 0.5})
    state.lib.lora_strength_status = 0
    assert state.manager.slots[0].lock.acquire(timeout=0.1)
    state.manager.slots[0].lock.release()
    r = client.post("/v1/lora/strength",
                    json={"tensor_name": "layer0.q_proj", "alpha": 0.5})
    assert r.status_code == 200


def test_lora_strength_routes_an_unknown_model_to_the_primary_slot(state, client):
    """SlotManager.select falls back to the primary slot by design (lm_eval
    sends a fixed placeholder name), so the LoRA endpoints inherit that —
    an unfamiliar "model" is not an error here."""
    r = client.post("/v1/lora/strength", json={
        "model": "no-such-model", "tensor_name": "t", "alpha": 1.0})
    assert r.status_code == 200
    assert r.json()["slot"] == "default"
    assert state.lib.lora_strengths[-1][2] == "t"


# ------------------------------------------------------ gemma4 tool dialect

def _gemma4_client(state):
    """A slot whose model renders gemma4 turns, so it speaks gemma4 tools."""
    from fastapi.testclient import TestClient
    from genie_server import tool_formats
    from genie_server.app import create_app

    slot = state.manager.slots[0]
    slot.chat_template = "gemma4"
    slot.tool_format = tool_formats.Gemma4ToolFormat
    return TestClient(create_app(state))


def test_a_gemma4_slot_declares_tools_with_its_own_tokens(state):
    """End to end: the declarations that reach the model are gemma4's, not
    the Hermes <tools> block."""
    client = _gemma4_client(state)

    client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "weather in Tokyo?"}],
        "tools": _WEATHER_TOOL})

    prompt = state.lib.queries[-1]
    assert "<|tool>declaration:get_weather{" in prompt
    assert "<tools>" not in prompt


@pytest.mark.parametrize("parameters,path", [
    ({"properties": ["city"]}, "properties"),
    ({"properties": {"city": "string"}}, "properties.city"),
    ({"properties": {"city": {"oneOf": "string"}}}, "properties.city.oneOf"),
    ({"properties": {"city": {"anyOf": []}}}, "properties.city.anyOf"),
    ({"properties": {"city": {"anyOf": [{"type": "null"}, {"type": 1}]}}},
     "properties.city.anyOf[1].type"),
    ({"required": True}, "required"),
    ({"required": ["city", 1]}, "required"),
    ({"properties": {"city": {"type": "object", "required": 1}}}, "properties.city.required"),
    ({"properties": {"days": {"type": "array", "items": {"type": 1}}}},
     "properties.days.items.type"),
])
@pytest.mark.parametrize("stream", [False, True])
def test_bad_tool_schema_fields_fail_before_inference(state, parameters, path, stream):
    r = _chat(_gemma4_client(state), stream=stream, tools=[
        {"type": "function", "function": {"name": "weather", "parameters": parameters}}])
    assert r.status_code == 400, r.text
    error = r.json()["error"]
    assert error["param"] == "tools"
    assert f"tools[0].function.parameters.{path}" in error["message"]
    assert not state.lib.reset_count and not state.lib.queries


def _tool_history(args):
    return [
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": None, "tool_calls": [{
            "type": "function", "id": "c", "function": {"name": "weather", "arguments": args}}]},
        {"role": "tool", "content": "sunny", "tool_call_id": "c"},
    ]


@pytest.mark.parametrize("template", ["chatml", "gemma4", "qwen3_5"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("args", [
    '{"city":"Tokyo","city":"Osaka"}',
    '{"data":[{"x":1,"x":true}]}',
    '{"data":[1e999]}',
    '{"data":NaN}',
])
def test_conflicting_tool_history_rejected_before_inference(client, state, template, stream, args):
    from genie_server import tool_formats

    slot = state.manager.slots[0]
    slot.chat_template = template
    slot.tool_format = tool_formats.get(tool_formats.detect(template))
    r = client.post("/v1/chat/completions", json={"messages": _tool_history(args), "stream": stream})
    assert r.status_code == 400, r.text
    error = r.json()["error"]
    assert error["param"] == "messages"
    assert "messages[1].tool_calls[0].function.arguments" in error["message"]
    assert not state.lib.reset_count and not state.lib.queries


@pytest.mark.parametrize("args", ['{"d":[{"x":1,"x":2}]}', '{"d":[1e999]}'])
def test_raw_history_argument_object_checks_nested_values(client, state, args):
    # Send the object verbatim. Building a Python dict would already drop a duplicate key.
    raw = json.dumps({"messages": _tool_history("PLACEHOLDER")}).replace('"PLACEHOLDER"', args)
    r = client.post("/v1/chat/completions", content=raw, headers={"Content-Type": "application/json"})
    assert r.status_code == 400, r.text
    assert r.json()["error"]["param"] == "messages"
    assert not state.lib.queries


@pytest.mark.parametrize("template", ["chatml", "gemma4", "qwen3_5"])
@pytest.mark.parametrize("args", ['{"city":"Tokyo","city":"Tokyo"}', {"city": "Tokyo"}])
def test_consistent_tool_history_preserves_arguments(client, state, template, args):
    from genie_server import tool_formats

    slot = state.manager.slots[0]
    slot.chat_template = template
    slot.tool_format = tool_formats.get(tool_formats.detect(template))
    r = client.post("/v1/chat/completions", json={"messages": _tool_history(args)})
    assert r.status_code == 200, r.text
    assert state.lib.queries[-1].count("Tokyo") == 1


@pytest.mark.parametrize("template,status", [("chatml", 200), ("gemma4", 400), ("qwen3_5", 400)])
def test_only_hermes_can_replay_raw_non_json_history(client, state, template, status):
    from genie_server import tool_formats

    slot = state.manager.slots[0]
    slot.chat_template = template
    slot.tool_format = tool_formats.get(tool_formats.detect(template))
    r = client.post("/v1/chat/completions", json={"messages": _tool_history("{incomplete")})
    assert r.status_code == status, r.text
    if status == 200:
        assert '"arguments": "{incomplete"' in state.lib.queries[-1]
    else:
        assert r.json()["error"]["param"] == "messages"
        assert not state.lib.queries


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("template", ["chatml", "gemma4", "qwen3_5"])
@pytest.mark.parametrize("field,change", [
    ("function.name", {"function": {}}),
    *(("function.name", {"function": {"name": name}}) for name in (None, "", " \t", 7)),
    ("type", {"type": "custom"}), ("id", {"id": 42}), ("id", {"id": " "}),
])
def test_invalid_history_call_identity(client, state, stream, template, field, change):
    from genie_server import tool_formats

    slot = state.manager.slots[0]
    slot.chat_template = template
    slot.tool_format = tool_formats.get(tool_formats.detect(template))
    messages = _tool_history({})
    messages[1]["tool_calls"][0].update(change)
    r = client.post("/v1/chat/completions", json={"messages": messages, "stream": stream})
    assert r.status_code == 400, r.text
    error = r.json()["error"]
    assert error["param"] == "messages"
    assert f"messages[1].tool_calls[0].{field}" in error["message"]
    assert not state.lib.reset_count and not state.lib.queries


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("separate_turn", [False, True])
def test_rejects_duplicate_pending_call_ids(state, stream, separate_turn):
    messages = _tool_history({})
    other = {"id": "c", "function": {"name": "clock", "arguments": {}}}
    if separate_turn:
        messages.insert(2, {"role": "assistant", "tool_calls": [other]})
        path = "messages[2].tool_calls[0].id"
    else:
        messages[1]["tool_calls"].append(other)
        path = "messages[1].tool_calls[1].id"
    r = _gemma4_client(state).post("/v1/chat/completions",
                                  json={"messages": messages, "stream": stream})
    assert r.status_code == 400, r.text
    error = r.json()["error"]
    assert error["param"] == "messages" and path in error["message"]
    assert not state.lib.reset_count and not state.lib.queries


def test_gemma4_matches_parallel_results_and_allows_reuse_after_result(state):
    messages = _tool_history({})
    messages[1]["tool_calls"].append({"id": "b", "function": {"name": "clock"}})
    messages.insert(2, {"role": "tool", "tool_call_id": "b", "content": "noon"})
    messages.extend([
        {"role": "assistant", "tool_calls": [{"id": "c", "function": {"name": "city"}}]},
        {"role": "tool", "tool_call_id": "c", "content": "Tokyo"},
        {"role": "assistant", "tool_calls": [{"function": {"name": "country"}}]},
        {"role": "tool", "name": "country", "content": "Japan"},
    ])
    r = _gemma4_client(state).post("/v1/chat/completions", json={"messages": messages})
    assert r.status_code == 200, r.text
    prompt = state.lib.queries[-1]
    for result in ("clock{noon}", "weather{sunny}", "city{Tokyo}", "country{Japan}"):
        assert "response:" + result in prompt


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("types", [("string", "integer"), ("integer", "string")])
def test_same_tool_name_with_conflicting_declarations(client, state, stream, types):
    from genie_server import tool_formats

    slot = state.manager.slots[0]
    slot.chat_template = "qwen3_5"
    slot.tool_format = tool_formats.get("qwen3_xml")
    tools = [{"function": {"name": "lookup", "parameters": {
        "properties": {"code": {"type": kind}}}}} for kind in types]
    r = _chat(client, stream=stream, tools=tools)
    assert r.status_code == 400, r.text
    error = r.json()["error"]
    assert error["param"] == "tools" and "tools[1].function.name" in error["message"]
    assert not state.lib.reset_count and not state.lib.queries


def test_same_tool_name_with_identical_declarations(state):
    fn = {"name": "lookup", "parameters": {"properties": {"code": {"type": "string"}}}}
    r = _chat(_gemma4_client(state), tools=[
        {"function": fn}, {"type": "function", "function": dict(reversed(fn.items()))}])
    assert r.status_code == 200, r.text
    assert state.lib.queries[-1].count("declaration:lookup{") == 1


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("before,after,param,path", [
    ('"id":"c"', '"id":"b","id":"c"', "messages", "messages[1].tool_calls[0].id"),
    ('"function":', '"function":{"name":"clock"},"function":',
     "messages", "messages[1].tool_calls[0].function"),
    ('"function":', '"function":{"name":"clock","name":"weather","arguments":{}},"function":',
     "messages", "messages[1].tool_calls[0].function"),
    ('"tool_calls":', '"tool_calls":[],"tool_calls":', "messages", "messages[1].tool_calls"),
    ('"tool_call_id":"c"', '"tool_call_id":"b","tool_call_id":"c"',
     "messages", "messages[2].tool_call_id"),
    ('"name":"weather"', '"name":"clock","name":"weather"',
     "messages", "messages[1].tool_calls[0].function.name"),
    ('"type":"function"', '"type":"custom","type":"function"',
     "messages", "messages[1].tool_calls[0].type"),
    ('"name":"lookup"', '"name":"clock","name":"lookup"', "tools", "tools[0].function.name"),
    ('"type":"string"', '"type":"integer","type":"string"', "tools", "tools[0].function.parameters"),
])
def test_conflicting_raw_tool_fields(client, state, stream, before, after, param, path):
    declaration = {"function": {"name": "lookup", "parameters": {
        "properties": {"code": {"type": "string"}}}}}
    raw = json.dumps({"messages": _tool_history({}), "stream": stream,
                      "tools": [declaration]}, separators=(",", ":"))
    assert before in raw
    r = client.post("/v1/chat/completions", content=raw.replace(before, after, 1),
                    headers={"Content-Type": "application/json"})
    assert r.status_code == 400, r.text
    error = r.json()["error"]
    assert error["param"] == param and path in error["message"]
    assert not state.lib.reset_count and not state.lib.queries


def test_identical_raw_tool_fields_keep_the_history(state):
    raw = json.dumps({"messages": _tool_history({})}).replace('"id": "c"', '"id": "c","id": "c"')
    r = _gemma4_client(state).post("/v1/chat/completions", content=raw,
                                  headers={"Content-Type": "application/json"})
    assert r.status_code == 200, r.text
    assert "response:weather{sunny}" in state.lib.queries[-1]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("name", ["clock", "  "])
def test_gemma4_rejects_inconsistent_tool_result_name(state, stream, name):
    messages = _tool_history({})
    messages[-1]["name"] = name
    r = _gemma4_client(state).post("/v1/chat/completions",
                                  json={"messages": messages, "stream": stream})
    assert r.status_code == 400, r.text
    assert r.json()["error"]["param"] == "messages"
    assert not state.lib.reset_count and not state.lib.queries


def test_gemma4_accepts_matching_tool_result_name_and_id(state):
    messages = _tool_history({})
    messages[-1]["name"] = "weather"
    r = _gemma4_client(state).post("/v1/chat/completions", json={"messages": messages})
    assert r.status_code == 200, r.text
    assert "response:weather{sunny}" in state.lib.queries[-1]


def test_gemma4_still_accepts_flat_tool_declarations(state):
    r = _chat(_gemma4_client(state), tools=[{"name": "weather", "parameters": {}}])
    assert r.status_code == 200, r.text
    assert "<|tool>declaration:weather{" in state.lib.queries[-1]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("template,raw", [
    ("gemma4", '<|tool_call>call:weather{city:}<tool_call|>'),
    ("gemma4", '<|tool_call>call:weather{days:1,days:2}<tool_call|>'),
    ("chatml", '<tool_call>{"name":"weather","arguments":{"days":1,"days":2}}</tool_call>'),
    ("chatml", '<tool_call>{"name":null,"arguments":{"days":1}}</tool_call>'),
])
def test_ambiguous_tool_calls_return_text_and_stop(state, client, template, raw, stream):
    if template == "gemma4":
        client = _gemma4_client(state)
    state.lib.canned_response = raw
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "weather?"}], "stream": stream,
        "tools": [{"type": "function", "function": {"name": "weather"}}]})
    assert r.status_code == 200
    if stream:
        assert r.text.rstrip().endswith("data: [DONE]")
        choices = [json.loads(line[6:])["choices"][0] for line in r.iter_lines()
                   if line.startswith("data: {")]
        assert all(not c["delta"].get("tool_calls") for c in choices)
        assert "".join(c["delta"].get("content") or "" for c in choices) == raw
        assert choices[-1]["finish_reason"] == "stop"
    else:
        choice, = r.json()["choices"]
        assert choice["finish_reason"] == "stop"
        assert choice["message"]["content"] == raw
        assert not choice["message"].get("tool_calls")


@pytest.mark.parametrize("stream", [False, True])
def test_hermes_preserves_literal_closing_tag_between_other_calls(client, state, stream):
    args = [{"city": city} for city in ("Tokyo", "literal </tool_call> here", "Paris")]
    state.lib.canned_response = "".join(
        "<tool_call>" + json.dumps({"name": "weather", "arguments": arg}) + "</tool_call>"
        for arg in args)
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "weather?"}], "stream": stream,
        "tools": [{"function": {"name": "weather"}}]})
    assert r.status_code == 200, r.text
    if stream:
        events = sse_events(r.text)
        assert events[-1] == "[DONE]"
        choices = [event["choices"][0] for event in events[:-1]]
        assert choices[-1]["finish_reason"] == "tool_calls"
        assert all(not c["delta"].get("content") for c in choices)
        calls = [call for c in choices for call in c["delta"].get("tool_calls", [])]
    else:
        choice, = r.json()["choices"]
        assert choice["finish_reason"] == "tool_calls"
        assert not choice["message"]["content"]
        calls = choice["message"]["tool_calls"]
    assert [json.loads(call["function"]["arguments"]) for call in calls] == args


@pytest.mark.parametrize("template", ["chatml", "qwen3_5"])
@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("ending", ["open", "text", "call"])
@pytest.mark.parametrize("literal", [None, "argument", "multiline", "unfinished", "year"])
def test_thought_examples_are_never_issued_as_tool_calls(
        client, state, template, stream, ending, literal):
    """Reasoning ends at the first closing tag. An example after a literal one
    is therefore a call, whatever surrounds the tag."""
    from genie_server import tool_formats

    slot = state.manager.slots[0]
    slot.chat_template = template
    slot.tool_format = tool_formats.get(tool_formats.detect(template))

    def lookup(city):
        return slot.tool_format.format_tool_call_for_prompt(
            {"function": {"name": "weather", "arguments": {"city": city}}})

    thought = "<think>\n\n  Example:\n"
    if literal == "argument":
        thought += lookup("literal </think> here") + "\n"
    elif literal == "multiline":
        thought += '"first\n</think>\nlast" and "second\nthird"\n'
    elif literal == "year":
        thought += '"最初\n</think>\n最後"と書く。\n年は"2024"です。\n'
    thought += lookup("Tokyo")
    if literal == "unfinished":
        thought += '\nNote "unfinished'
    if ending != "open":
        thought += "\n</think>"
        if literal == "unfinished":
            thought += '\n\nSearching for a "27" monitor".'
    reply = thought + {"open": "", "text": "No lookup needed.", "call": lookup("Paris")}[ending]
    args = [{"city": "Paris"}] if ending == "call" else []
    expected = reply.removesuffix(lookup("Paris"))
    if literal in ("argument", "multiline", "year"):
        head, _, rest = expected.partition("</think>")
        expected = head + "</think>" + rest.replace(lookup("Tokyo"), "")
        args.insert(0, {"city": "Tokyo"})
        if not stream:
            expected = expected.strip()
    # The Qwen3.5 template has already supplied the opening tag.
    state.lib.canned_response = reply.removeprefix("<think>\n") if template == "qwen3_5" else reply
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "weather?"}], "stream": stream,
        "enable_thinking": True, "tools": [{"function": {"name": "weather"}}]})
    assert r.status_code == 200, r.text
    if stream:
        events = sse_events(r.text)
        assert events[-1] == "[DONE]"
        choices = [event["choices"][0] for event in events[:-1]]
        parts = [choice["delta"] for choice in choices]
    else:
        choices = r.json()["choices"]
        parts = [choices[0]["message"]]
    assert "".join(part.get("content") or "" for part in parts) == expected
    calls = [tc for part in parts for tc in part.get("tool_calls") or []]
    assert [json.loads(call["function"]["arguments"]) for call in calls] == args
    assert choices[-1]["finish_reason"] == ("tool_calls" if args else "stop")


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("quote", ['<|"|>', "'"])
def test_gemma4_only_its_own_delimiter_protects_an_example(state, stream, quote):
    client = _gemma4_client(state)
    example = "<|tool_call>call:get_weather{city:1}<tool_call|>"
    raw = ("<|tool_call>call:f{bad note:" + quote + "dogs <tool_call|>"
           + example + quote + ",bad note:1}<tool_call|>")
    state.lib.canned_response = raw
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "Example?"}],
        "tools": _WEATHER_TOOL, "stream": stream})
    assert r.status_code == 200
    if stream:
        events = sse_events(r.text)
        assert events[-1] == "[DONE]"
        choices = [event["choices"][0] for event in events[:-1]]
        parts = [choice["delta"] for choice in choices]
    else:
        choices = r.json()["choices"]
        parts = [choices[0]["message"]]
    issued = quote == "'"
    assert "".join(part.get("content") or "" for part in parts) == (
        raw.replace(example, "") if issued else raw)
    assert len([c for part in parts for c in part.get("tool_calls") or []]) == issued
    assert choices[-1]["finish_reason"] == ("tool_calls" if issued else "stop")


def _speaking(state, template):
    """A client for a slot with this template, and a call in its dialect."""
    from genie_server import tool_formats

    slot = state.manager.slots[0]
    slot.chat_template = template
    slot.tool_format = tool_formats.get(tool_formats.detect(template))

    def call(city):
        return slot.tool_format.format_tool_call_for_prompt(
            {"function": {"name": "get_weather", "arguments": {"city": city}}})

    return TestClient(create_app(state)), call


def _generate(state, chunks, status=0):
    """Make the model emit exactly these chunks."""
    def query(handle, text, sentence_code, on_token):
        state.lib.queries.append(text)
        for chunk in chunks:
            on_token(chunk, capi.SENTENCE_CONTINUE)
        on_token("", capi.SENTENCE_END)
        return status
    state.lib.query = query


def _ask(client, stream, **fields):
    """The content, the tool calls and the finish reason of a reply."""
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "weather?"}], "tools": _WEATHER_TOOL,
        "stream": stream, **fields})
    assert r.status_code == 200, r.text
    if not stream:
        choice, = r.json()["choices"]
        return (choice["message"]["content"], choice["message"].get("tool_calls") or [],
                choice["finish_reason"])
    events = sse_events(r.text)
    assert events[-1] == "[DONE]"
    choices = [event["choices"][0] for event in events[:-1]]
    assert all(choice["finish_reason"] is None for choice in choices[:-1])
    return ("".join(c["delta"].get("content") or "" for c in choices),
            [tc for c in choices for tc in c["delta"].get("tool_calls") or []],
            choices[-1]["finish_reason"])


_DIALECTS = pytest.mark.parametrize("template", ["chatml", "qwen3_5", "gemma4"])


@_DIALECTS
@pytest.mark.parametrize("size", [1, 7, 1000])
def test_only_a_stream_keeps_the_whitespace_around_a_reply(state, template, size):
    client, call = _speaking(state, template)
    raw = "  hello  " + call("Tokyo") + "\n" + call("Paris")
    _generate(state, [raw[i:i + size] for i in range(0, len(raw), size)])
    for stream, expected in ((True, "  hello  \n"), (False, "hello")):
        content, calls, reason = _ask(client, stream, enable_thinking=False)
        assert content == expected
        assert [json.loads(c["function"]["arguments"]) for c in calls] == [
            {"city": "Tokyo"}, {"city": "Paris"}]
        assert not stream or [c["index"] for c in calls] == [0, 1]
        assert reason == "tool_calls"


@_DIALECTS
def test_a_failure_after_text_publishes_no_call(state, template):
    client, call = _speaking(state, template)
    _generate(state, ["Checking. ", call("Tokyo"), "\n"], status=-1)
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "weather?"}], "tools": _WEATHER_TOOL,
        "stream": True, "stream_options": {"include_usage": True}})
    *events, error, done = sse_events(r.text)
    assert done == "[DONE]" and error["error"]["type"] == "server_error"
    choices = [event["choices"][0] for event in events]
    assert "".join(c["delta"].get("content") or "" for c in choices) == "Checking. \n"
    assert not any("usage" in event for event in events)
    assert not any("tool_calls" in c["delta"] or c["finish_reason"] for c in choices)


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("split", range(1, len("</think>")))
def test_reasoning_opened_by_the_template_ends_in_a_split_tag(state, stream, split):
    """The template supplied <think>, so the model sends only the closing tag."""
    client, call = _speaking(state, "qwen3_5")
    raw = "Check.</think>\n\n" + call("Tokyo")
    cut = len("Check.") + split
    _generate(state, [raw[:cut], raw[cut:]])
    content, calls, reason = _ask(client, stream, enable_thinking=True)
    assert content == "<think>\nCheck.</think>" + ("\n\n" if stream else "")
    assert len(calls) == 1 and reason == "tool_calls"

    # The next turn drops the reasoning and keeps the call.
    _generate(state, ["Sunny."])
    messages = [{"role": "user", "content": "weather?"},
                {"role": "assistant", "content": content, "tool_calls": calls},
                {"role": "tool", "tool_call_id": calls[0]["id"], "content": "sunny"},
                {"role": "user", "content": "Thanks."}]
    assert _ask(client, False, messages=messages, enable_thinking=False)[0] == "Sunny."
    assert "Check." not in state.lib.queries[-1]
    assert "<|im_start|>assistant\n" + call("Tokyo") + "<|im_end|>" in state.lib.queries[-1]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("template,raw", [
    ("chatml", '<tool_call>{"name":"get_weather","arguments":{"city":"%s"}}</tool_call>'),
    ("qwen3_5", "<tool_call><function=get_weather><parameter=other>[\"%s\"]</parameter>"
                "</function></tool_call>"),
])
def test_half_a_surrogate_pair_is_no_argument(state, stream, template, raw):
    """It cannot be encoded. The escape itself can stay in the text."""
    client, _ = _speaking(state, template)
    _generate(state, [raw % r"\ud800"])
    assert _ask(client, stream, enable_thinking=False) == (raw % r"\ud800", [], "stop")
    _generate(state, [raw % r"\ud83d\ude00"])
    content, (call,), reason = _ask(client, stream, enable_thinking=False)
    assert "\N{GRINNING FACE}" in call["function"]["arguments"] and reason == "tool_calls"


@pytest.mark.parametrize("stream", [False, True])
def test_a_call_with_unescaped_quotes_stays_in_the_text(state, stream):
    """The JSON is broken, so nothing tells an example in it from a call."""
    client, call = _speaking(state, "chatml")
    raw = ('<tool_call>{"name":"outer","arguments":{"text":"例: '
           '<tool_call>{"name":"f","arguments":{}}</tool_call>"}}</tool_call>')
    _generate(state, list(raw))
    assert _ask(client, stream) == (raw, [], "stop")
    _generate(state, [raw, call("Tokyo")])
    content, calls, reason = _ask(client, stream)
    assert (content, reason) == (raw, "tool_calls")
    assert [c["function"]["name"] for c in calls] == ["get_weather"]


def test_a_gemma4_slot_parses_its_own_call_format(state):
    """A reply in gemma4's format comes back as OpenAI tool_calls rather than
    as prose with raw markers in it."""
    client = _gemma4_client(state)
    state.lib.canned_response = (
        '<|tool_call>call:get_weather{city:<|"|>Tokyo<|"|>}<tool_call|>')

    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "weather in Tokyo?"}],
        "tools": _WEATHER_TOOL})

    choice = r.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["tool_calls"][0]["function"]["name"] == "get_weather"
    assert "<|tool_call>" not in (choice["message"]["content"] or "")


def test_a_hermes_slot_is_unaffected(state, client):
    """The default slot keeps declaring and parsing Hermes."""
    client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "weather?"}],
        "tools": _WEATHER_TOOL})
    prompt = state.lib.queries[-1]
    assert "<tools>" in prompt and "<|tool>declaration" not in prompt


# ------------------------------------------------------- model switch config

def _bundle(tmp_path, name, config_file="genie_config.json"):
    d = tmp_path / name
    d.mkdir()
    (d / config_file).write_text(json.dumps({"dialog": {"context": {"size": 4096}}}))
    return d


def test_switch_rejects_a_bundle_without_the_slots_config_file(tmp_path, client):
    """The slot's config_file is what will be read, so the check that runs
    before the swap has to look for that name — not always
    genie_config.json."""
    other = _bundle(tmp_path, "other", config_file="some-model-htp.json")

    r = client.post("/v1/models/switch", json={"model_dir": str(other)})

    assert r.status_code == 404
    assert "genie_config.json" in r.json()["error"]["message"]
    assert "config_file" in r.json()["error"]["message"]


def test_switch_accepts_a_config_file_for_the_new_bundle(state, tmp_path, client):
    """A bundle that names its dialog config after the model is reachable
    without reconfiguring the server: name it in the switch."""
    other = _bundle(tmp_path, "other", config_file="some-model-htp.json")

    r = client.post("/v1/models/switch", json={
        "model_dir": str(other), "config_file": "some-model-htp.json"})

    assert r.status_code == 200, r.json()
    # It stays with the slot, so the next switch to a bundle named the same
    # way needs no repeat.
    assert state.manager.slots[0].config_file == "some-model-htp.json"


def test_a_failed_switch_leaves_the_config_file_alone(state, tmp_path, client):
    """A slot must not advertise a config file it is not running: the
    rollback covers this the way it covers the model itself."""
    state.lib.fail_create = True
    other = _bundle(tmp_path, "other", config_file="some-model-htp.json")
    try:
        r = client.post("/v1/models/switch", json={
            "model_dir": str(other), "config_file": "some-model-htp.json"})
    finally:
        state.lib.fail_create = False

    assert r.status_code == 500
    assert state.manager.slots[0].config_file == "genie_config.json"


# ------------------------------------------------------- multi-slot routing

def _add_second_slot(state, name="second", model_root=None):
    """A second text slot holding the SAME model directory as the first.

    That is the configuration where 'model' cannot tell the two apart —
    reindex() keeps the later one — so it is the one that decides whether
    'slot' is honoured.
    """
    from genie_server.slots import Slot
    from pathlib import Path

    first = state.manager.slots[0]
    slot = Slot(name=name, device_id=1,
                model_root=Path(model_root) if model_root else first.model_root)
    slot.handle = state.lib.create_dialog(b"{}")
    slot.dialog_cfg = first.dialog_cfg
    slot.chat_template = first.chat_template
    slot.tokenizer = first.tokenizer
    state.manager.slots.append(slot)
    state.manager.status[slot.name] = {"phase": "idle", "detail": ""}
    state.manager._by_name[slot.name] = slot
    state.manager.reindex()
    return slot


@pytest.mark.parametrize("fields,param", [
    ({"model": "model-b"}, "model"),
    ({"model": "typo"}, "model"),
    ({"model": None}, "model"),
    ({"model": "model-b", "slot": "default"}, "model"),
    ({"slot": []}, "slot"),
    ({"slot": 7}, "slot"),
    ({"slot": ""}, "slot"),
    ({"model_dir": ["bad"]}, "model_dir"),
    ({"config_file": {}}, "config_file"),
    ({"config_file": ""}, "config_file"),
])
def test_invalid_switch_leaves_both_slots_intact(state, client, tmp_path, fields, param):
    _add_second_slot(state, model_root=tmp_path / "model-b")
    handles = [s.handle for s in state.manager.slots]
    r = client.post("/v1/models/switch", json={
        "model_dir": str(_bundle(tmp_path, "other")), **fields})
    assert r.status_code == 400, r.text
    assert r.json()["error"]["param"] == param
    if param == "model":
        assert "slot" in r.json()["error"]["message"]
    assert [s.handle for s in state.manager.slots] == handles
    assert not state.lib.freed


def test_switch_unknown_slot_never_falls_back(state, client, tmp_path):
    r = client.post("/v1/models/switch", json={
        "slot": "missing", "model_dir": str(_bundle(tmp_path, "other"))})
    assert r.status_code == 404
    assert r.json()["error"]["param"] == "slot"
    assert not state.lib.freed


@pytest.mark.parametrize("target", [0, 1])
def test_switch_slot_selection_with_duplicate_model_ids(state, client, tmp_path, target):
    second = _add_second_slot(state)
    first = state.manager.slots[0]
    assert state.manager.select(first.active_model_id) is second
    other = state.manager.slots[1 - target]
    original = other.handle
    body = {"model_dir": str(_bundle(tmp_path, "new-model"))}
    if target:
        body["slot"] = second.name
    r = client.post("/v1/models/switch", json=body)
    assert r.status_code == 200, r.text
    assert r.json()["slot"] == state.manager.slots[target].name
    assert state.manager.slots[target].active_model_id == "new-model"
    assert other.handle is original


def test_lora_endpoints_address_a_slot_by_name(state, client):
    """Two slots, one model directory: 'model' routing cannot reach the
    second one, so every LoRA endpoint has to honour 'slot' the way the chat
    endpoints do."""
    second = _add_second_slot(state)

    r = client.post("/v1/lora/apply", json={
        "slot": second.name, "lora_adapter_name": "a"})
    assert r.status_code == 200 and r.json()["slot"] == second.name

    r = client.post("/v1/lora/strength", json={
        "slot": second.name, "tensor_name": "t", "alpha": 0.5})
    assert r.status_code == 200 and r.json()["slot"] == second.name

    r = client.get("/v1/lora/current", params={"slot": second.name})
    assert r.status_code == 200 and r.json()["slot"] == second.name

    r = client.post("/v1/lora/release", json={
        "slot": second.name, "lora_adapter_name": "a"})
    assert r.status_code == 200 and r.json()["slot"] == second.name


def test_lora_apply_reaches_the_named_slots_handle(state, client):
    """Not just the reported name: the adapter has to be applied to that
    slot's own dialog handle."""
    second = _add_second_slot(state)

    client.post("/v1/lora/apply", json={"slot": second.name,
                                        "lora_adapter_name": "a"})

    assert second.active_lora_adapter == "a"
    assert state.manager.slots[0].active_lora_adapter == ""


def test_lora_endpoints_reject_an_unknown_slot(state, client):
    """An unknown slot name is a client error, not a silent fallback to the
    primary — the same as everywhere else 'slot' is accepted."""
    _add_second_slot(state)
    for path, body in (("/v1/lora/apply", {"lora_adapter_name": "a"}),
                       ("/v1/lora/strength", {"tensor_name": "t", "alpha": 1.0}),
                       ("/v1/lora/release", {"lora_adapter_name": "a"})):
        r = client.post(path, json={"slot": "nope", **body})
        assert r.status_code == 404, path
    assert client.get("/v1/lora/current",
                      params={"slot": "nope"}).status_code == 404


def test_lora_without_a_slot_still_routes_by_model(state, client):
    """The old behaviour is unchanged where 'slot' is absent: 'model' routes,
    and a name nobody loaded lands on the primary slot."""
    _add_second_slot(state)

    r = client.post("/v1/lora/strength", json={
        "model": "no-such-model", "tensor_name": "t", "alpha": 1.0})
    assert r.status_code == 200 and r.json()["slot"] == "default"


def test_a_busy_slot_times_out_after_inference_timeout(state, client):
    """INFERENCE_TIMEOUT is the lock-acquire budget for the LoRA endpoints —
    a slot busy generating answers 503 rather than blocking forever."""
    import dataclasses
    state.config = dataclasses.replace(state.config, inference_timeout_s=0.05)
    state.manager.slots[0].lock.acquire()
    try:
        r = client.post("/v1/lora/strength",
                        json={"tensor_name": "t", "alpha": 1.0})
    finally:
        state.manager.slots[0].lock.release()
    assert r.status_code == 503
    assert "busy" in r.json()["error"]["message"]


def test_performance_policy_roundtrip(client):
    r = client.post("/v1/server/performance_policy", json={"policy": "burst"})
    assert r.status_code == 200
    r = client.get("/v1/server/performance_policy")
    assert r.json()["policy"] == "burst"


def test_performance_policy_invalid(client):
    r = client.post("/v1/server/performance_policy", json={"policy": "warp-speed"})
    assert r.status_code == 400


@pytest.mark.parametrize("path,body", [
    ("/v1/completions", {"prompt": "go", "logprobs": 1}),
    ("/v1/prefix/warmup", {"system_prompt": "instructions"}),
])
def test_failed_reset_stops_before_query_or_save(client, state, path, body):
    state.lib.reset = lambda handle: -1
    response = client.post(path, json=body)
    assert response.status_code == 500
    assert "GenieDialog_reset" in response.json()["error"]["message"]
    assert not state.lib.queries and not state.lib.saved_states
    assert not state.lib.sampler_params


@pytest.mark.parametrize("status,terminal", [
    (capi.WARNING_ABORTED, capi.SENTENCE_END),
    (capi.WARNING_CONTEXT_EXCEEDED, capi.SENTENCE_END),
    (capi.STATUS_SUCCESS, capi.SENTENCE_ABORT),
])
def test_incomplete_warmup_never_saves(client, state, status, terminal):
    def interrupted(handle, text, code, emit):
        assert code == capi.SENTENCE_BEGIN
        emit("", terminal)
        return status

    state.lib.query = interrupted
    response = client.post("/v1/prefix/warmup", json={"system_prompt": "be brief"})
    assert response.status_code == 500
    assert not state.lib.saved_states and not state.prefix_cache.list_entries()


@pytest.mark.parametrize("directory", [False, True])
@pytest.mark.parametrize("failure", ["status", "exception"])
def test_warmup_only_publishes_completed_saves(client, state, directory, failure):
    cache = state.prefix_cache
    attempts = []

    def save(handle, path):
        entry = Path(path)
        if directory:
            entry.mkdir()
            entry /= "kv"
        entry.write_bytes(b"part")
        attempts.append(entry)
        assert not cache.list_entries()
        if len(attempts) == 1:
            if failure == "exception":
                raise OSError("write failed")
            return -1
        entry.write_bytes(b"complete")
        return 0

    state.lib.save_state = save
    body = {"system_prompt": "be brief"}
    assert client.post("/v1/prefix/warmup", json=body).status_code == 500
    assert not list(cache._dir.iterdir())
    result = client.post("/v1/prefix/warmup", json=body)
    assert result.json()["status"] == "cached"
    [entry] = cache.list_entries()
    path = Path(entry["path"])
    assert (path / "kv" if directory else path).read_bytes() == b"complete"
    assert entry["kind"] == ("directory" if directory else "file")
    assert entry["size_bytes"] == len(b"complete")
    assert entry["namespace"] == state.manager.slots[0].cache_namespace


@pytest.mark.parametrize("output", ["missing", "file", "directory"])
def test_success_without_saved_state_is_a_warmup_failure(state, client, output):
    def save(handle, path):
        if output == "file":
            Path(path).touch()
        if output == "directory":
            Path(path).mkdir()
        return 0

    state.lib.save_state = save
    response = client.post("/v1/prefix/warmup", json={"system_prompt": "be brief"})
    assert response.status_code == 500
    assert not list(state.prefix_cache._dir.iterdir())


def test_background_warmup_hides_partial_state(state, client, monkeypatch):
    writing, release = threading.Event(), threading.Event()
    monkeypatch.setattr(type(state.config), "warmup_join_timeout_s", 0.05)

    def save(handle, path):
        Path(path).write_bytes(b"part")
        writing.set()
        assert release.wait(5)
        Path(path).write_bytes(b"complete")
        return 0

    state.lib.save_state = save
    try:
        response = client.post("/v1/prefix/warmup", json={"system_prompt": "be brief"})
        assert response.status_code == 202
        assert writing.wait(5)
        key = response.json()["key"]
        assert not state.prefix_cache.exists(key)
        assert not client.get("/v1/prefix/cache").json()["entries"]
        assert client.delete(f"/v1/prefix/cache/{key}").status_code == 409
    finally:
        release.set()
    with state.manager.slots[0].lock:
        assert state.prefix_cache.exists(key)


def test_concurrent_warmups_save_once(state, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    cache = state.prefix_cache
    exists = cache.exists
    misses = []
    both_waiting = threading.Event()

    def lookup(key):
        present = exists(key)
        if not present:
            misses.append(key)
            if len(misses) == 2:
                both_waiting.set()
        return present

    monkeypatch.setattr(cache, "exists", lookup)
    with TestClient(create_app(state)) as client, ThreadPoolExecutor(2) as pool:
        with state.manager.slots[0].lock:
            requests = [pool.submit(client.post, "/v1/prefix/warmup",
                                    json={"system_prompt": "be brief"}) for _ in range(2)]
            assert both_waiting.wait(5)
        results = [req.result(timeout=5).json() for req in requests]
    assert sorted(r["status"] for r in results) == ["already_cached", "cached"]
    assert results[0]["key"] == results[1]["key"]
    assert len(state.lib.saved_states) == 1


def test_failed_restore_never_queries_a_partly_restored_dialog(client, state):
    system = "Use one sentence."
    warmup = client.post("/v1/prefix/warmup", json={"system_prompt": system})
    assert warmup.status_code == 200
    state.lib.queries.clear()
    key = warmup.json()["key"]
    Path(state.prefix_cache._path(key)).write_bytes(b"broken")
    chat = {"messages": [{"role": "system", "content": system},
                         {"role": "user", "content": "go"}]}
    response = client.post("/v1/chat/completions", json=chat)
    assert response.status_code == 500
    assert "GenieDialog_restore" in response.json()["error"]["message"]
    retry = client.post("/v1/prefix/warmup", json={"system_prompt": system})
    assert retry.json()["status"] == "already_cached"
    assert client.post("/v1/chat/completions", json=chat).status_code == 500
    assert not state.lib.queries

    # Remove just this key. The same request now gets the full prompt.
    assert client.delete(f"/v1/prefix/cache/{key}").status_code == 200
    response = client.post("/v1/chat/completions", json=chat)
    assert response.status_code == 200
    assert system in state.lib.queries[0]
    rebuilt = client.post("/v1/prefix/warmup", json={"system_prompt": system})
    assert rebuilt.json()["status"] == "cached" and rebuilt.json()["key"] == key
    assert client.post("/v1/chat/completions", json=chat).status_code == 200
    assert system not in state.lib.queries[-1]


@pytest.mark.parametrize("body", [
    {}, {"system_prompt": None}, {"system_prompt": ""},
    {"system_prompt": 123}, {"system_prompt": True},
    {"system_prompt": ["instructions"]}, {"system_prompt": {"text": "instructions"}},
])
def test_warmup_requires_a_nonempty_string(client, state, body):
    r = client.post("/v1/prefix/warmup", json=body)
    assert r.status_code == 400, r.text
    error = r.json()["error"]
    assert error["type"] == "invalid_request_error" and error["param"] == "system_prompt"
    assert not state.lib.reset_count and not state.lib.queries
    assert client.get("/v1/prefix/cache").json()["entries"] == []


def test_warmup_rejects_a_number_even_if_the_string_is_cached(client, state):
    path = "/v1/prefix/warmup"
    cached = client.post(path, json={"system_prompt": "123"}).json()
    assert cached["status"] == "cached"
    r = client.post(path, json={"system_prompt": 123})
    assert r.status_code == 400 and r.json()["error"]["param"] == "system_prompt"
    again = client.post(path, json={"system_prompt": "123"}).json()
    assert again["status"] == "already_cached" and again["key"] == cached["key"]
    assert len(state.lib.queries) == 1


def test_prefix_warmup_and_cache(client):
    r = client.post("/v1/prefix/warmup", json={"system_prompt": "You are helpful."})
    assert r.status_code == 200
    assert r.json()["status"] == "cached"
    key = r.json()["key"]

    r = client.get("/v1/prefix/cache")
    keys = [e["key"] for e in r.json()["entries"]]
    assert key in keys

    # Second warmup: already cached
    r = client.post("/v1/prefix/warmup", json={"system_prompt": "You are helpful."})
    assert r.json()["status"] == "already_cached"

    r = client.delete(f"/v1/prefix/cache/{key}")
    assert r.status_code == 200

    r = client.delete(f"/v1/prefix/cache/{key}")
    assert r.status_code == 404


# ---------------------------------------------------------------- profiling

def test_profile_endpoint_is_409_when_disabled(client):
    """GENIE_PROFILE is off by default; the profiler binds to the dialog at
    creation, so this cannot be turned on at runtime — say so instead of
    returning empty data."""
    r = client.get("/v1/server/profile")

    assert r.status_code == 409
    assert "GENIE_PROFILE" in r.json()["error"]["message"]


def test_profile_endpoint_returns_sdk_kpis(client, state):
    state.manager.slots[0].profile = state.lib.create_profile()

    r = client.get("/v1/server/profile")

    assert r.status_code == 200
    body = r.json()
    assert body["slot"] == "default"
    # flattened, in familiar units
    assert body["summary"] == {
        "ttft_ms": 50.0, "prefill_tokens_per_s": 2700.5, "prompt_tokens": 33.0,
        "decode_tokens_per_s": 68.8, "generation_ms": 900.0, "generated_tokens": 64.0}
    # and the SDK's own JSON is passed through untouched
    assert body["profile"]["profile"]["dialog"][0]["type"] == "GenieDialog_query"
    # nothing host-measured yet: no prefix cache save or restore has run
    assert body["host_measured"] == {}


@pytest.mark.parametrize("engine,lora", [
    ("apply-engine-state", "lora-adapter-switching-time"),
    ("apply-engine-state-time", "lora-adapter-switch-time"),
])
def test_profile_engine_and_lora_times(client, state, engine, lora):
    slot, = state.manager.slots
    slot.profile = state.lib.create_profile()
    raw = {"components": [{"events": [
        {"type": "GenieDialog_query", engine: {"value": 2500, "unit": "MICROSEC"}},
        {"type": "GenieDialog_applyLora", lora: {"value": 750, "unit": "MICROSEC"}},
    ]}]}
    state.lib.get_profile_json = lambda handle: json.dumps(raw)
    response = client.get("/v1/server/profile")
    assert response.status_code == 200
    body = response.json()
    assert body["profile"] == raw
    assert body["summary"] == {"apply_engine_state_ms": 2.5, "lora_switch_ms": 0.75}


def test_profile_reports_host_measured_prefix_cache_cost(client, state):
    """The SDK profiles neither GenieDialog_save nor _restore, so the server
    times them itself — reported apart from the SDK's own numbers."""
    state.manager.slots[0].profile = state.lib.create_profile()
    sys_prompt = "You are terse."
    client.post("/v1/prefix/warmup", json={"system_prompt": sys_prompt})
    client.post("/v1/chat/completions", json={
        "messages": [{"role": "system", "content": sys_prompt},
                     {"role": "user", "content": "hi"}]})

    host = client.get("/v1/server/profile").json()["host_measured"]

    assert host["save_state_ms"] >= 0 and host["restore_state_ms"] >= 0
    assert "restore_state_ms" not in client.get(
        "/v1/server/profile").json()["summary"]


def test_host_timings_belong_to_the_slot_and_model(state, client, tmp_path):
    first = state.manager.slots[0]
    second = _with_an_empty_second_slot(state)
    second.handle = state.lib.create_dialog(b"{}")
    first.profile = state.lib.create_profile()
    second.profile = state.lib.create_profile()

    def profile(slot):
        r = client.get("/v1/server/profile", params={"slot": slot.name})
        assert r.status_code == 200, r.text
        return r.json()["host_measured"]

    system = "Be concise."
    assert client.post("/v1/prefix/warmup", json={"system_prompt": system}).status_code == 200
    assert set(profile(first)) == {"save_state_ms"}
    assert profile(second) == {}
    r = client.post("/v1/chat/completions", json={"messages": [
        {"role": "system", "content": system}, {"role": "user", "content": "Hi"}]})
    assert r.status_code == 200
    measured = profile(first)
    assert set(measured) == {"save_state_ms", "restore_state_ms"}
    assert profile(second) == {}
    # Each field reflects the latest such operation, even after a cache miss.
    assert client.post("/v1/completions", json={"prompt": "hello"}).status_code == 200
    assert profile(first) == measured
    assert client.post("/v1/models/switch", json={
        "model_dir": str(_bundle(tmp_path, "replacement"))}).status_code == 200
    assert profile(first) == {}


@pytest.mark.parametrize("unload_first", [True, False])
def test_switch_binds_a_fresh_profile_and_releases_it_on_failure(
        state, client, tmp_path, unload_first):
    slot, = state.manager.slots
    old = slot.profile = state.lib.create_profile()
    request = {"model_dir": str(_bundle(tmp_path, "new")), "unload_first": unload_first}
    state.lib.fail_create = True
    assert client.post("/v1/models/switch", json=request).status_code == 500
    failed, = state.lib.freed_profiles
    assert failed is not old
    assert client.get("/v1/server/profile").status_code == (503 if unload_first else 200)
    state.lib.fail_create = False
    assert client.post("/v1/models/switch", json=request).status_code == 200
    assert state.lib.bound_profiles[-1] is slot.profile
    assert slot.profile is not old and slot.profile is not failed
    assert state.lib.freed_profiles == [failed, old]


@pytest.mark.parametrize("unload_first", [True, False])
def test_profile_creation_failure_preserves_loaded_dialog(
        state, client, tmp_path, monkeypatch, unload_first):
    slot, = state.manager.slots
    old_handle = slot.handle
    old_profile = slot.profile = state.lib.create_profile()
    slot.host_measured["save_state_ms"] = 1.25
    epoch = slot.epoch

    def fail():
        raise RuntimeError("profile creation failed")

    monkeypatch.setattr(state.lib, "create_profile", fail)
    r = client.post("/v1/models/switch", json={
        "model_dir": str(_bundle(tmp_path, "new")), "unload_first": unload_first})
    assert r.status_code == 500
    assert client.get("/ready").status_code == 200
    assert slot.handle is old_handle and slot.profile is old_profile
    assert slot.epoch == epoch and not state.lib.freed and not state.lib.freed_profiles
    assert client.get("/v1/server/profile").json()["host_measured"] == {"save_state_ms": 1.25}


@pytest.mark.parametrize("unload_first", [True, False])
def test_switch_frees_dialog_before_profile(state, client, tmp_path, monkeypatch, unload_first):
    slot, = state.manager.slots
    old = slot.handle
    profile = slot.profile = state.lib.create_profile()
    freed = []
    monkeypatch.setattr(state.lib, "free_dialog",
                        lambda h: freed.append(("dialog", h)) if h is not None else None)
    monkeypatch.setattr(state.lib, "free_profile", lambda p: freed.append(("profile", p)))
    r = client.post("/v1/models/switch", json={
        "model_dir": str(_bundle(tmp_path, "new")), "unload_first": unload_first})
    assert r.status_code == 200
    assert freed == [("dialog", old), ("profile", profile)]


def test_profile_bad_sdk_json_is_server_error(state, client, monkeypatch):
    slot, = state.manager.slots
    slot.profile = state.lib.create_profile()
    monkeypatch.setattr(state.lib, "get_profile_json", lambda handle: "{")
    r = client.get("/v1/server/profile")
    assert r.status_code == 500
    assert r.json()["error"]["type"] == "server_error"
    assert "profile" in r.json()["error"]["message"].lower()
    assert not slot.lock.locked()


@pytest.mark.parametrize("api_minor", [21, 22])
def test_profile_clear_before_warmup_query_only(state, client, api_minor, monkeypatch):
    slot, = state.manager.slots
    state.lib.api_minor = api_minor
    slot.profile = state.lib.create_profile()
    events = []
    original = state.lib.query

    def query(*args, **kwargs):
        events.append("query")
        return original(*args, **kwargs)

    monkeypatch.setattr(state.lib, "query", query)
    monkeypatch.setattr(state.lib, "clear_profile", lambda p: events.append("clear") or 0)
    assert client.post("/v1/completions", json={"prompt": "hello"}).status_code == 200
    for expected in ("cached", "already_cached"):
        r = client.post("/v1/prefix/warmup", json={"system_prompt": "short"})
        assert r.json()["status"] == expected
    assert events == (["clear", "query"] if api_minor == 22 else ["query"]) * 2


def test_profile_waits_for_short_lock(state):
    from concurrent.futures import ThreadPoolExecutor

    slot, = state.manager.slots
    slot.profile = state.lib.create_profile()
    slot.lock = _WatchedLock()
    with TestClient(create_app(state)) as http, ThreadPoolExecutor(1) as pool:
        with slot.lock:
            read = pool.submit(http.get, "/v1/server/profile")
            assert slot.lock.waiting.wait(2)
            assert http.get("/health").status_code == 200
            time.sleep(0.1)
        assert read.result(3).status_code == 200


@pytest.mark.parametrize("path", ["/v1/server/profile?slot=second", "/v1/prefix/cache"])
def test_reads_unaffected_by_idle_waiters(state, path):
    import asyncio
    from concurrent.futures import ThreadPoolExecutor

    first, = state.manager.slots
    first.lock = _WatchedLock()
    other = _with_an_empty_second_slot(state)
    other.handle = state.lib.create_dialog(b"{}")
    other.profile = state.lib.create_profile()

    async def one_worker():
        asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(1))

    with TestClient(create_app(state)) as http, ThreadPoolExecutor(2) as pool:
        http.portal.call(one_worker)
        with first.lock:
            idle = pool.submit(http.get, "/v1/server/idle?slot=default")
            assert first.lock.waiting.wait(2)
            read = pool.submit(http.get, path)
            assert read.result(3).status_code == 200
        assert idle.result(3).status_code == 200


def test_profile_queue_expires_without_late_sdk_read(state, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor

    slot, = state.manager.slots
    slot.profile = state.lib.create_profile()
    started, release = threading.Event(), threading.Event()
    original = state.lib.get_profile_json
    calls = []

    def blocked(handle):
        calls.append(handle)
        started.set()
        assert release.wait(5)
        return original(handle)

    monkeypatch.setattr(state.lib, "get_profile_json", blocked)
    with TestClient(create_app(state)) as http, ThreadPoolExecutor(1) as pool:
        first = pool.submit(http.get, "/v1/server/profile")
        try:
            assert started.wait(2)
            assert http.get("/v1/server/profile").status_code == 503
        finally:
            release.set()
        assert first.result(3).status_code == 200
        assert http.get("/v1/server/profile").status_code == 200
        assert len(calls) == 2


@pytest.mark.parametrize("op,body", [
    ("apply", {"lora_adapter_name": "a"}),
    ("strength", {"tensor_name": "alpha", "alpha": 0.5}),
    ("release", {"lora_adapter_name": "a"}),
])
def test_lora_change_resets_host_timings(state, client, op, body):
    slot, = state.manager.slots
    slot.profile = state.lib.create_profile()
    if op != "apply":
        assert client.post("/v1/lora/apply", json={"lora_adapter_name": "a"}).status_code == 200
    assert client.post("/v1/prefix/warmup", json={"system_prompt": "short"}).status_code == 200
    assert "save_state_ms" in client.get("/v1/server/profile").json()["host_measured"]
    assert client.post("/v1/lora/" + op, json=body).status_code == 200
    assert client.get("/v1/server/profile").json()["host_measured"] == {}


def test_profile_read_uses_the_slot_lock_off_the_event_loop(state):
    slot, = state.manager.slots
    slot.profile = state.lib.create_profile()
    original = state.lib.get_profile_json
    with TestClient(create_app(state)) as http:
        def read(handle):
            import asyncio

            assert slot.lock.locked()
            with pytest.raises(RuntimeError):
                asyncio.get_running_loop()
            return original(handle)

        state.lib.get_profile_json = read
        assert http.get("/v1/server/profile").status_code == 200
        with slot.lock:
            assert http.get("/v1/server/profile").status_code == 503


def test_profile_endpoint_unknown_slot_is_404(client, state):
    state.manager.slots[0].profile = state.lib.create_profile()

    assert client.get("/v1/server/profile", params={"slot": "nope"}).status_code == 404


def test_chat_response_shape_is_untouched_by_profiling(client, state):
    """The OpenAI contract must not grow fields because profiling is on —
    that is why the KPIs live on /v1/server/profile instead."""
    body = {"messages": [{"role": "user", "content": "hi"}]}
    without = client.post("/v1/chat/completions", json=body).json()

    state.manager.slots[0].profile = state.lib.create_profile()
    with_profiling = client.post("/v1/chat/completions", json=body).json()

    assert set(with_profiling) == set(without)
    assert set(with_profiling["usage"]) == set(without["usage"])
    assert not any("profile" in k for k in with_profiling)


def test_warmup_keys_match_the_no_think_variant(client, state):
    """enable_thinking=false appends /no_think to the system turn, so warming
    the raw prompt and then sending that flag used to be a permanent silent
    MISS. Warmup takes the same flag and caches what the chat path will ask
    for."""
    sys_prompt = "You are terse."

    plain = client.post("/v1/prefix/warmup", json={"system_prompt": sys_prompt})
    no_think = client.post("/v1/prefix/warmup",
                           json={"system_prompt": sys_prompt, "enable_thinking": False})

    assert plain.status_code == 200 and no_think.status_code == 200
    # different prefixes => different keys, both now warmable
    assert plain.json()["key"] != no_think.json()["key"]

    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "system", "content": sys_prompt},
                     {"role": "user", "content": "hi"}],
        "enable_thinking": False})
    assert r.status_code == 200
    keys = {e["key"] for e in client.get("/v1/prefix/cache").json()["entries"]}
    assert no_think.json()["key"] in keys


# ------------------------------------------------- context_length_exceeded

def test_chat_rejects_a_prompt_that_fills_the_context(client, state):
    """A prompt at or past the context window used to return HTTP 200 with an
    empty string (max_tokens clamped to 1, nothing generated, plain "length"
    stop). Open WebUI 0.11's 34 built-in tool definitions land exactly there.
    OpenAI answers with a 400 context_length_exceeded, and so do we."""
    state.manager.slots[0].dialog_cfg = {"context": {"size": 64}}

    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "word " * 200}]})

    assert r.status_code == 400
    err = r.json()["error"]
    assert err["code"] == "context_length_exceeded"
    assert err["param"] == "messages"
    assert "64 tokens" in err["message"]


def test_completions_rejects_a_prompt_that_fills_the_context(client, state):
    state.manager.slots[0].dialog_cfg = {"context": {"size": 64}}

    r = client.post("/v1/completions", json={"prompt": "word " * 200})

    assert r.status_code == 400
    assert r.json()["error"]["code"] == "context_length_exceeded"


def test_a_prompt_that_fits_is_untouched(client, state):
    state.manager.slots[0].dialog_cfg = {"context": {"size": 4096}}

    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}]})

    assert r.status_code == 200
    assert r.json()["choices"][0]["message"]["content"]


def test_tools_count_towards_the_context_limit(client, state):
    """The tools block is rendered into the prompt, so it has to count — that
    is the whole reason Open WebUI 0.11 hit this."""
    state.manager.slots[0].dialog_cfg = {"context": {"size": 128}}
    tools = [{"type": "function", "function": {
        "name": f"tool_{i}", "description": "x " * 40,
        "parameters": {"type": "object", "properties": {}}}} for i in range(20)]

    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}], "tools": tools})

    assert r.status_code == 400
    assert r.json()["error"]["code"] == "context_length_exceeded"


# ------------------------------------------- unmarked tool-call recovery (F25)

_WEATHER_TOOL = [{"type": "function", "function": {
    "name": "get_weather", "parameters": {
        "type": "object", "properties": {"city": {"type": "string"}}}}}]


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("other", [False, True])
@pytest.mark.parametrize("opening", ["", "<tool_call>"])
def test_recovery_accepts_flat_declarations(client_recovery_on, state, stream, other, opening):
    declarations = [_WEATHER_TOOL[0]["function"]]
    if other:
        declarations.append({"function": {"name": "clock"}})
    state.lib.canned_response = opening + '{"name":"get_weather","arguments":{"city":"Paris"}}'
    r = client_recovery_on.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "weather?"}],
        "tools": declarations, "stream": stream})
    assert r.status_code == 200, r.text
    if stream:
        choices = [e["choices"][0] for e in sse_events(r.text)[:-1]]
        parts = [choice["delta"] for choice in choices]
    else:
        choices = r.json()["choices"]
        parts = [choices[0]["message"]]
    assert choices[-1]["finish_reason"] == "tool_calls"
    call, = [call for part in parts for call in part.get("tool_calls", [])]
    assert call["function"]["name"] == "get_weather"
    assert json.loads(call["function"]["arguments"]) == {"city": "Paris"}


@pytest.mark.parametrize("stream", [False, True])
def test_recovered_and_tagged_calls_in_generation_order(client_recovery_on, state, stream):
    first, second = [json.dumps({"name": "get_weather", "arguments": {"city": city}})
                     for city in ("Tokyo", "Paris")]
    state.lib.canned_response = first + "\n<tool_call>" + second + "</tool_call>"
    r = client_recovery_on.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "weather?"}],
        "tools": _WEATHER_TOOL, "stream": stream})
    assert r.status_code == 200, r.text
    if stream:
        events = sse_events(r.text)
        assert events[-1] == "[DONE]"
        choices = [event["choices"][0] for event in events[:-1]]
        assert choices[-1]["finish_reason"] == "tool_calls"
        assert all(not (c["delta"].get("content") or "").strip() for c in choices)
        calls = [call for c in choices for call in c["delta"].get("tool_calls", [])]
        assert [call["index"] for call in calls] == [0, 1]
    else:
        choice, = r.json()["choices"]
        assert choice["finish_reason"] == "tool_calls"
        assert not choice["message"]["content"]
        calls = choice["message"]["tool_calls"]
    assert [json.loads(call["function"]["arguments"])["city"] for call in calls] == [
        "Tokyo", "Paris"]


def test_chat_recovers_a_mangled_tool_call(client_recovery_on):
    """On the board qwen3_4b_instruct_2507 replaces the <tool_call> token with
    Cyrillic on half its calls; the caller used to get that as prose with
    finish_reason "stop" while their code read message.tool_calls."""
    r = client_recovery_on.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "MANGLED what is the weather"}],
        "tools": _WEATHER_TOOL,
    })
    assert r.status_code == 200
    choice = r.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    tcs = choice["message"]["tool_calls"]
    assert len(tcs) == 1 and tcs[0]["function"]["name"] == "get_weather"
    assert json.loads(tcs[0]["function"]["arguments"]) == {"city": "Tokyo"}
    assert not (choice["message"]["content"] or "")


def test_chat_recovers_a_mangled_tool_call_streaming(client_recovery_on):
    r = client_recovery_on.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "MANGLED weather"}],
        "tools": _WEATHER_TOOL, "stream": True,
    })
    assert r.status_code == 200
    events = sse_events(r.text)
    streamed = "".join(
        e["choices"][0]["delta"].get("content") or ""
        for e in events[:-1] if isinstance(e, dict) and e.get("choices"))
    assert "get_weather" not in streamed   # the body never leaked as content
    tool_events = [e for e in events[:-1]
                   if isinstance(e, dict) and e.get("choices")
                   and e["choices"][0]["delta"].get("tool_calls")]
    assert len(tool_events) == 1
    assert tool_events[0]["choices"][0]["delta"]["tool_calls"][0][
        "function"]["name"] == "get_weather"
    finals = [e for e in events[:-1]
              if isinstance(e, dict) and e.get("choices")
              and e["choices"][0].get("finish_reason")]
    assert finals[-1]["choices"][0]["finish_reason"] == "tool_calls"


def test_chat_recovery_is_off_by_default(client):
    """The strict tags-only parse is what a plain install does.

    A bundle that mangles its own <tool_call> marker returns prose with
    finish_reason "stop" — which is what it emitted. Recovering it silently
    would make the bundle measure as though the marker were intact, and only
    on /v1/chat/completions: /v1/completions has no recovery to apply.
    """
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "MANGLED weather"}],
        "tools": _WEATHER_TOOL,
    })
    assert r.status_code == 200
    choice = r.json()["choices"][0]
    assert choice["finish_reason"] == "stop"
    assert not choice["message"].get("tool_calls")
    assert "get_weather" in choice["message"]["content"]


def test_chat_recovery_ignores_a_tool_the_caller_did_not_declare(client_recovery_on):
    """The declared-name match is the whole discriminator: the same reply with
    a different tool in the request must stay prose."""
    r = client_recovery_on.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "MANGLED weather"}],
        "tools": [{"type": "function",
                   "function": {"name": "send_email", "parameters": {}}}],
    })
    assert r.status_code == 200
    choice = r.json()["choices"][0]
    assert choice["finish_reason"] == "stop"
    assert not choice["message"].get("tool_calls")


# ------------------------------------------- the response names the real model

def test_chat_reports_the_loaded_model_not_the_requested_alias(client):
    """A client that routes with an alias — lm_eval sends one fixed placeholder
    for every request — used to get its own string echoed back, so two runs
    against two different models were indistinguishable in the response. That
    is how a model swap across a restart got mistaken for the same model
    decoding nondeterministically."""
    r = client.post("/v1/chat/completions", json={
        "model": "genie-local",
        "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8})
    assert r.status_code == 200
    assert r.json()["model"] == "qwen3-test"


def test_completions_reports_the_loaded_model(client):
    r = client.post("/v1/completions", json={
        "model": "genie-local", "prompt": "hi", "max_tokens": 8})
    assert r.status_code == 200
    assert r.json()["model"] == "qwen3-test"


def test_streaming_chunks_report_the_loaded_model(client):
    r = client.post("/v1/chat/completions", json={
        "model": "genie-local", "stream": True,
        "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8})
    assert r.status_code == 200
    models = {e["model"] for e in sse_events(r.text)
              if isinstance(e, dict) and e.get("model")}
    assert models == {"qwen3-test"}


def test_the_alias_still_routes(client):
    """Reporting the resolved model must not change which slot answers: the
    requested string is still what selects it."""
    for requested in ("genie-local", "qwen3-test"):
        r = client.post("/v1/chat/completions", json={
            "model": requested,
            "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8})
        assert r.status_code == 200, requested
        assert r.json()["model"] == "qwen3-test"

    unknown = client.post("/v1/chat/completions", json={
        "model": "no-such-model",
        "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8})
    assert unknown.status_code == 200          # unknown ids fall back to slot 0
    assert unknown.json()["model"] == "qwen3-test"


class _WatchedLock:
    """threading.Lock that records when someone starts waiting on it, so a
    test can tell a request is queued on the slot instead of sleeping."""

    def __init__(self):
        self._lock = threading.Lock()
        self.waiting = threading.Event()

    def acquire(self, blocking=True, timeout=-1):
        if self._lock.acquire(blocking=False):
            return True
        if not blocking:
            return False
        self.waiting.set()
        return self._lock.acquire(timeout=timeout)

    def release(self):
        self._lock.release()

    def locked(self):
        return self._lock.locked()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self.release()


def _hold_slot_and_queue(state, client, path, body):
    """Holds the primary slot's lock, sends `path` from another thread, and
    returns once that request is waiting on the lock. The caller releases
    the lock and joins the thread."""
    slot = state.manager.slots[0]
    slot.lock = _WatchedLock()
    slot.lock.acquire()
    result = {}
    t = threading.Thread(
        target=lambda: result.update(r=client.post(path, json=body)))
    t.start()
    assert slot.lock.waiting.wait(5), f"{path} never waited on the slot lock"
    return slot, t, result


@pytest.mark.parametrize("path,body", [
    ("/v1/lora/apply", {"lora_adapter_name": "a"}),
    ("/v1/server/performance_policy", {"policy": "burst"}),
    ("/v1/models/switch", None),         # needs a bundle; built below
])
def test_waiting_for_a_slot_lock_does_not_block_the_event_loop(
        state, tmp_path, path, body):
    """A management call queued behind a busy slot must not freeze /health
    (H-1): the lock wait runs on a worker thread, not the event loop."""
    if body is None:
        body = {"model_dir": str(_bundle(tmp_path, "other"))}
    # `with` shares one event loop across requests, as uvicorn does.
    with TestClient(create_app(state)) as c:
        slot, t, result = _hold_slot_and_queue(state, c, path, body)
        try:
            t0 = time.monotonic()
            assert c.get("/health").status_code == 200
            assert time.monotonic() - t0 < 1.0
        finally:
            slot.lock.release()
        t.join(timeout=5)
        assert result["r"].status_code == 200, result["r"].json()


def test_a_slot_emptied_while_waiting_is_rechecked_under_the_lock(state):
    """require_loaded passed before the wait, but a failed unload_first
    switch emptied the slot during it: the call must answer 503, not hand a
    null handle to the SDK."""
    handles = []
    orig = state.lib.apply_lora
    state.lib.apply_lora = lambda h, e, a: handles.append(h) or orig(h, e, a)
    with TestClient(create_app(state), raise_server_exceptions=False) as c:
        slot, t, result = _hold_slot_and_queue(
            state, c, "/v1/lora/apply", {"lora_adapter_name": "a"})
        slot.handle = None      # what a failed unload_first switch leaves
        slot.lock.release()
        t.join(timeout=5)
    assert "r" in result, "the queued request never answered"
    assert result["r"].status_code == 503, result["r"].text
    assert result["r"].json()["error"]["code"] == "model_not_loaded"
    assert handles == []


def test_a_switch_still_reaches_an_empty_slot(state, tmp_path, client):
    """The recheck must not apply to the switch itself: loading a model is
    how a slot a failed switch left empty gets one back."""
    state.manager.slots[0].handle = None
    r = client.post("/v1/models/switch",
                    json={"model_dir": str(_bundle(tmp_path, "other"))})
    assert r.status_code == 200, r.json()
    assert state.manager.slots[0].handle is not None


def test_a_status_read_behind_a_busy_slot_reports_not_live(state):
    """GET /v1/lora/current waits a second at most, then answers from the
    cached value rather than stalling behind a generation."""
    slot = state.manager.slots[0]
    with TestClient(create_app(state)) as c:
        slot.lock.acquire()
        try:
            r = c.get("/v1/lora/current")
        finally:
            slot.lock.release()
    assert r.status_code == 200
    assert r.json()["live"] is False


def test_a_request_whose_client_left_does_not_run_once_it_gets_the_lock(state):
    """Starlette does not cancel a plain request's handler on disconnect and
    a thread cannot be cancelled, so the wait itself has to notice the client
    is gone — otherwise a switch the client gave up on runs minutes later."""
    import asyncio
    from concurrent.futures import ThreadPoolExecutor

    from genie_server.app import ClientGoneError, run_with_slot_lock

    class _Gone:
        async def is_disconnected(self):
            return True

    slot = state.manager.slots[0]
    ran = []
    executor = ThreadPoolExecutor(max_workers=1)

    async def main():
        slot.lock.acquire()
        try:
            with pytest.raises(ClientGoneError):
                await run_with_slot_lock(
                    slot, lambda: ran.append(1), timeout=5,
                    executor=executor, request=_Gone())
        finally:
            slot.lock.release()

    asyncio.run(main())
    executor.shutdown(wait=True)   # the worker has now had the lock
    assert ran == []
    assert not slot.lock.locked()


def _stall_after_partial_output(state, abort_status=None, abort_code=None):
    """Makes the fake SDK emit 'partial ' and then hang until signalled.

    By default an abort returns WARNING_ABORTED, as the runtimes measured so
    far do. abort_status/abort_code model a runtime that instead reports it
    through the callback (SENTENCE_ABORT) and returns SUCCESS."""
    from genie_server import capi

    released = threading.Event()
    lib = state.lib

    def query(handle, text, sentence_code, on_token):
        on_token("partial ", capi.SENTENCE_CONTINUE)
        released.wait(5)
        if abort_code is not None:
            on_token("", abort_code)
        return capi.WARNING_ABORTED if abort_status is None else abort_status

    def signal_abort(handle):
        lib.abort_signals += 1
        released.set()
        return 0

    lib.query = query
    lib.signal_abort = signal_abort
    return released


def _short_timeout_client(state, timeout_s=0.2):
    """A client whose app was built with a short inference_timeout_s (the app
    captures the config at creation, so it cannot be changed afterwards)."""
    import dataclasses

    state.config = dataclasses.replace(state.config, inference_timeout_s=timeout_s)
    return TestClient(create_app(state))


def _slow(lib, name, seconds, only=None):
    """Makes lib.<name> sleep first, e.g. to let the watchdog fire during
    setup or teardown rather than during the query."""
    orig = getattr(lib, name)

    def slow(*args):
        if only is None or only(*args):
            time.sleep(seconds)
        return orig(*args)

    setattr(lib, name, slow)


CHAT = {"messages": [{"role": "user", "content": "hi"}]}


def test_inference_timeout_is_an_error_not_a_stop(state):
    """H-2: a watchdog abort used to come back as 200 / finish_reason "stop"
    with the truncated text."""
    client = _short_timeout_client(state)
    _stall_after_partial_output(state)
    r = client.post("/v1/chat/completions", json=CHAT)
    assert r.status_code == 504
    assert "timed out" in r.json()["error"]["message"]


def test_inference_timeout_mid_stream_emits_an_error_event(state):
    client = _short_timeout_client(state)
    _stall_after_partial_output(state)
    r = client.post("/v1/chat/completions", json={**CHAT, "stream": True})
    body = r.text
    assert '"error"' in body and "timed out" in body
    assert '"finish_reason": "stop"' not in body


def test_a_timeout_reported_through_the_callback_is_still_a_timeout(state):
    """A runtime may signal the abort with a SENTENCE_ABORT callback and
    return SUCCESS instead of WARNING_ABORTED. Both paths must still see a
    timeout — before, the stream said "stop" there."""
    from genie_server import capi

    client = _short_timeout_client(state)

    def stall():   # a fresh stall per request: the first one's is spent
        _stall_after_partial_output(state, abort_status=capi.STATUS_SUCCESS,
                                    abort_code=capi.SENTENCE_ABORT)

    stall()
    assert client.post("/v1/chat/completions", json=CHAT).status_code == 504
    stall()
    r = client.post("/v1/chat/completions", json={**CHAT, "stream": True})
    assert '"error"' in r.text and "timed out" in r.text
    assert '"finish_reason": "stop"' not in r.text


@pytest.mark.parametrize("stream", [False, True])
def test_a_timeout_before_the_query_starts_is_an_error_on_both_paths(state, stream):
    """The watchdog can fire during setup (a slow reset or prefix restore).
    The sync path answered 504 but the stream sent an empty "stop"."""
    client = _short_timeout_client(state)
    _slow(state.lib, "reset", 0.5)
    r = client.post("/v1/chat/completions", json={**CHAT, "stream": stream})
    if stream:
        assert '"error"' in r.text and "timed out" in r.text
        assert '"finish_reason": "stop"' not in r.text
    else:
        assert r.status_code == 504
    assert state.lib.queries == []          # the query never ran


def test_a_timer_that_fires_after_a_normal_finish_is_not_a_timeout(state):
    """The query finished; the timer went off while the engine was still
    restoring the basic sampler (before it cancels the watchdog). The output
    is complete, so the answer is a 200, not a 504. (The delay stays under
    the sync path's overall wait, 2x inference_timeout_s.)"""
    client = _short_timeout_client(state, timeout_s=0.5)
    _slow(state.lib, "apply_sampler_params", 0.8,
          only=lambda handle, params: params.get("type") == "basic")
    r = client.post("/v1/chat/completions", json={**CHAT, "logprobs": True})
    assert r.status_code == 200, r.json()
    assert r.json()["choices"][0]["finish_reason"] in ("stop", "length")


@pytest.mark.parametrize("stream", [False, True])
def test_late_watchdog_cannot_hide_an_unexpected_abort(state, client, monkeypatch, stream):
    from genie_server import app

    fired = []

    class LateTimer(app.Generation):
        @property
        def timed_out(self):
            # Fire between reading the timeout flag and deciding the verdict.
            snapshot = self._timed_out
            if self.query_started_at is not None and not self.query_active.is_set() and not fired:
                fired.append(True)
                self.abort_on_timeout()
            return snapshot

        @timed_out.setter
        def timed_out(self, value):
            self._timed_out = value

    def interrupted(handle, text, code, emit):
        emit('<tool_call>{"name":"lookup","arguments":{}}</tool_call>',
             capi.SENTENCE_CONTINUE)
        return capi.WARNING_ABORTED

    monkeypatch.setattr(app, "Generation", LateTimer)
    state.lib.query = interrupted
    response = client.post("/v1/chat/completions", json={
        **CHAT, "stream": stream,
        "tools": [{"type": "function", "function": {"name": "lookup"}}],
    })
    assert fired and state.lib.abort_signals == 0
    assert '"tool_calls"' not in response.text
    if stream:
        events = sse_events(response.text)
        assert events[-1] == "[DONE]"
        assert "aborted unexpectedly" in events[-2]["error"]["message"]
    else:
        assert response.status_code == 500
        assert "aborted unexpectedly" in response.json()["error"]["message"]


def test_a_client_abort_is_not_reported_as_a_timeout(state):
    """Only the watchdog's abort is a failure. A client abort ends the query
    with the same WARNING_ABORTED, and must leave no timeout verdict."""
    import asyncio

    from genie_server import engine

    _stall_after_partial_output(state)
    slot = state.manager.slots[0]

    async def main():
        gen = engine.Generation("req-client-abort", slot, state.lib)
        engine.start_generation(state.lib, slot, engine.QueryPlan(full_prompt="hi"),
                                engine.GenParams(), gen, None,
                                inference_timeout_s=10)
        first = await asyncio.wait_for(gen.queue.get(), 5)
        gen.abort()                         # the client, not the watchdog
        rest = await gen.collect_text(5)
        return gen, first + rest

    gen, text = asyncio.run(main())
    assert text == "partial "
    assert not gen.timed_out and not gen.timeout_error
    assert gen.error is None


def test_every_system_message_reaches_the_sdk(state, client):
    """H-3: [system A, user, assistant, system B, user] lost system B."""
    r = client.post("/v1/chat/completions", json={"messages": [
        {"role": "system", "content": "SYS-A"},
        {"role": "user", "content": "q1"},
        {"role": "assistant", "content": "a1"},
        {"role": "system", "content": "SYS-B"},
        {"role": "user", "content": "q2"}]})
    assert r.status_code == 200
    prompt = state.lib.queries[-1]
    assert "SYS-A" in prompt and "SYS-B" in prompt
    assert prompt.index("a1") < prompt.index("SYS-B") < prompt.index("q2")


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("method,failure,fields", [
    ("set_max_tokens", -1, {"max_tokens": 5}),
    ("set_max_tokens", 1, {"max_completion_tokens": 5}),
    ("set_stop_sequences", -1, {"stop": "end"}),
    ("set_stop_sequences", 1, {"stop": []}),
    ("apply_sampler_params", {"temp"}, {"temperature": 0.3}),
    ("apply_sampler_params", {"top-k"}, {"temperature": 0}),
    ("apply_sampler_params", {"top-k"}, {"top_k": -1}),
    ("apply_sampler_params", {"top-p"}, {"top_p": 0}),
    ("apply_sampler_params", {"seed"}, {"seed": 0}),
])
def test_explicit_setting_failure_prevents_generation(state, client, stream, method, failure, fields):
    setattr(state.lib, method, lambda *args: failure)
    r = client.post("/v1/chat/completions", json={**CHAT, **fields, "stream": stream})
    if stream:
        events = sse_events(r.text)
        assert events[-1] == "[DONE]" and events[-2]["error"]["type"] == "server_error"
        assert all(e["choices"][0]["finish_reason"] is None for e in events[:-2])
    else:
        assert r.status_code == 500
    assert state.lib.queries == []


def test_explicit_limit_failure_in_a_batch_stops_at_the_first_prompt(state, client):
    state.lib.set_max_tokens = lambda *args: -1
    r = client.post("/v1/completions", json={"prompt": ["a", "b"], "max_tokens": 2})
    assert r.status_code == 500
    assert state.lib.queries == []


def test_rejected_defaults_allow_generation_and_do_not_imply_length(state, client):
    state.manager.slots[0].dialog_cfg = {"context": {"size": 3}}
    state.lib.set_max_tokens = lambda *args: -1
    state.lib.set_stop_sequences = lambda *args: -1
    state.lib.apply_sampler_params = lambda *args: {"top-p", "seed"}
    r = client.post("/v1/completions", json={"prompt": "x", "temperature": 0.6})
    assert r.status_code == 200
    assert r.json()["choices"][0]["finish_reason"] == "stop"
    assert state.lib.queries == ["x"]


@pytest.mark.parametrize("native,key", [(True, "logprobs"), (True, "top-logprobs"),
                                        (False, "callback-name"), (False, "type")])
def test_logprobs_sampler_setup_failure_restores_defaults(state, client, native, key):
    if native:
        state.lib.api_minor = 22
    apply = state.lib.apply_sampler_params
    configs = []

    def fail_first(handle, config):
        configs.append(config)
        if len(configs) == 1:
            return {key}
        return apply(handle, config)

    state.lib.apply_sampler_params = fail_first
    r = client.post("/v1/completions", json={"prompt": "hi", "logprobs": 2})
    assert r.status_code == 500
    assert state.lib.queries == [] and key in configs[0]
    assert configs[1]["type"] == "basic" and not state.lib.logprobs_callbacks
    assert state.manager.slots[0].active_collector is None
    assert client.post("/v1/completions", json={"prompt": "next"}).status_code == 200


@pytest.mark.parametrize("api_minor,fields", [
    (22, {}), (21, {"stream": True}), (22, {"logprobs": 1}),
])
def test_failed_basic_restore_blocks_generation_until_recovery(state, client, api_minor, fields):
    state.lib.api_minor = api_minor
    state.prompt_logprobs_enabled = True
    slot, = state.manager.slots
    apply = state.lib.apply_sampler_params

    def refuse_basic(handle, params):
        if params["type"] == "basic":
            # Preserve the old sampler. Isolate type from the other required
            # keys in the native logprobs case.
            return {"type"} if "logprobs" in params else set(params)
        return apply(handle, params)

    state.lib.apply_sampler_params = refuse_basic
    initial = {"prompt": "A B", "logprobs": 1}
    if state.lib.has_native_logprobs:
        initial.update(echo=True, max_tokens=0)  # scoring still uses custom
    assert client.post("/v1/completions", json=initial).status_code == 200
    assert state.lib.sampler_params[slot.handle.value]["type"] == "custom"
    assert slot.active_collector is None
    before = len(state.lib.queries)

    r = client.post("/v1/completions", json={"prompt": "next", **fields})
    if fields.get("stream"):
        events = sse_events(r.text)
        assert events[-1] == "[DONE]" and events[-2]["error"]["type"] == "server_error"
        assert all(not e["choices"][0]["text"] for e in events[:-2])
    else:
        assert r.status_code == 500
        assert r.json()["error"]["type"] == "server_error"
    assert not state.lib.logprobs_callbacks
    assert len(state.lib.queries) == before

    # Retry with no explicit parameters. Once basic is confirmed, a failed
    # update of defaults alone should again allow generation.
    def accept_basic_except_seed(handle, params):
        apply(handle, {k: v for k, v in params.items() if k != "seed"})
        return {"seed"}

    for update in (accept_basic_except_seed, refuse_basic):
        state.lib.apply_sampler_params = update
        r = client.post("/v1/completions", json={"prompt": "retry"})
        assert r.status_code == 200
        assert r.json()["choices"][0]["text"] == FAKE_RESPONSE


def test_sampler_recovery_applies_only_to_the_original_dialog(state, client, tmp_path):
    slot, = state.manager.slots
    slot.needs_basic_sampler = True
    state.lib.apply_sampler_params = lambda handle, params: set(params)
    other = _bundle(tmp_path, "other")
    assert client.post("/v1/models/switch", json={"model_dir": str(other)}).status_code == 200
    assert client.post("/v1/completions", json={"prompt": "hi"}).status_code == 200
    assert not slot.needs_basic_sampler


def test_scoring_requires_the_exact_step_limit(state, client):
    client.post("/v1/server/prompt_logprobs", json={"enabled": True})
    state.lib.set_max_tokens = lambda *args: -1
    r = client.post("/v1/completions", json={
        "prompt": "a b c", "echo": True, "logprobs": 1, "max_tokens": 0})
    assert r.status_code == 500 and state.lib.queries == []


def test_sampler_settings_do_not_leak_into_the_next_request(state, client):
    """H-4: after a greedy request, one that only sets temperature kept
    top-k=1 (the config has no top-k), so it stayed greedy."""
    handle_id = state.manager.slots[0].handle.value
    msg = [{"role": "user", "content": "hi"}]
    client.post("/v1/chat/completions",
                json={"messages": msg, "temperature": 0.0, "seed": 5})
    assert state.lib.sampler_params[handle_id]["top-k"] == "1"
    client.post("/v1/chat/completions", json={"messages": msg, "temperature": 0.7})
    params = state.lib.sampler_params[handle_id]
    assert params["top-k"] == "0" and params["seed"] != "5"
    assert params["temp"] == "0.7"


def _swap_under_lock(slot):
    """What a LoRA apply or model switch does to the slot while it holds the
    lock: a different namespace, a new epoch."""
    slot.active_lora_adapter = "other-adapter"
    slot.epoch += 1


_SYS_CHAT = {"messages": [{"role": "system", "content": "be brief"},
                          {"role": "user", "content": "hi"}]}


def test_a_request_planned_before_a_swap_is_refused_not_run(state):
    """H-5: the prompt, max_tokens and prefix-cache key are fixed before the
    lock is taken. A LoRA/model change that got the lock first left the
    worker to restore the OLD namespace's KV into the new state."""
    with TestClient(create_app(state)) as c:
        slot, t, result = _hold_slot_and_queue(
            state, c, "/v1/chat/completions", _SYS_CHAT)
        queries = len(state.lib.queries)
        _swap_under_lock(slot)
        slot.lock.release()
        t.join(timeout=5)
    r = result["r"]
    assert r.status_code == 409
    assert "changed" in r.json()["error"]["message"]
    assert len(state.lib.queries) == queries, "the stale request still ran"


def test_a_streamed_request_planned_before_a_swap_gets_an_error_event(state):
    with TestClient(create_app(state)) as c:
        slot, t, result = _hold_slot_and_queue(
            state, c, "/v1/chat/completions", {**_SYS_CHAT, "stream": True})
        queries = len(state.lib.queries)
        _swap_under_lock(slot)
        slot.lock.release()
        t.join(timeout=5)
    body = result["r"].text
    assert '"error"' in body and "changed" in body
    assert len(state.lib.queries) == queries


def test_a_request_is_refused_when_the_slot_lost_its_model_while_waiting(state):
    with TestClient(create_app(state)) as c:
        slot, t, result = _hold_slot_and_queue(
            state, c, "/v1/completions", {"prompt": "hi"})
        queries = len(state.lib.queries)
        slot.handle = None
        slot.epoch += 1
        slot.lock.release()
        t.join(timeout=5)
    assert result["r"].status_code == 409
    assert len(state.lib.queries) == queries


def test_lora_apply_and_release_change_the_epoch(state, client):
    slot = state.manager.slots[0]
    e0 = slot.epoch
    client.post("/v1/lora/apply", json={"lora_adapter_name": "a"})
    e1 = slot.epoch
    client.post("/v1/lora/release", json={"lora_adapter_name": "a"})
    assert e0 < e1 < slot.epoch


def test_a_prefix_warmup_queued_across_a_swap_does_not_save_under_the_old_key(state):
    with TestClient(create_app(state)) as c:
        slot, t, result = _hold_slot_and_queue(
            state, c, "/v1/prefix/warmup", {"system_prompt": "be brief"})
        _swap_under_lock(slot)
        slot.lock.release()
        t.join(timeout=5)
    assert result["r"].status_code == 500
    assert not state.lib.saved_states, "KV was saved under the stale key"


def test_a_model_switch_changes_the_epoch(state, tmp_path):
    slot = state.manager.slots[0]
    e0 = slot.epoch
    with TestClient(create_app(state)) as c:
        r = c.post("/v1/models/switch",
                   json={"model_dir": str(_bundle(tmp_path, "other"))})
    assert r.status_code == 200
    assert slot.epoch >= e0 + 2  # unload, then adopt (bumps at both ends)


@pytest.mark.parametrize("outcome,stream", [
    ("success", False), ("failed", False), ("aborted", False),
    ("length", False), ("reset", False), ("failed", True),
    ("aborted", True), ("abort_at_limit", True),
])
def test_an_image_request_goes_through_the_http_path(state, monkeypatch, tmp_path,
                                                     outcome, stream):
    """Nothing else sends an image through the HTTP handler; the VLM path
    builds its Generation from a VLMSlot, which must carry what a text Slot
    does (the H-5 epoch broke every VLM request with an AttributeError)."""
    pytest.importorskip("numpy")
    PIL = pytest.importorskip("PIL.Image")
    import base64
    import io
    from pathlib import Path

    from fake_genie import FakeVLMNode, FakeVLMPipeline
    from genie_server import genie_node, vlm

    monkeypatch.setattr(genie_node, "Node", FakeVLMNode)
    monkeypatch.setattr(genie_node, "Pipeline", FakeVLMPipeline)
    bundle = Path(__file__).parent / "data" / "vlm_bundles" / "ai_hub"
    vslot = vlm.VLMSlot(name="vlm0", device_id=None, model_root=bundle,
                        spec_name=None, htp_ext_cache_dir=tmp_path)
    state.manager.vlm_slots = [vslot]
    pipeline = vslot.pipeline   # shutdown frees it when the client closes
    execute = pipeline.execute

    def fail_reset():
        # Only a context limit reached during execution is a length stop.
        raise genie_node.GenieStatusError(capi.WARNING_CONTEXT_EXCEEDED, "reset")

    def run_pipeline():
        execute()
        emit = vslot.text_generator.text_callback[1]
        emit("image", "continue")
        if outcome == "failed":
            raise genie_node.GenieStatusError(-1, "execute")
        if outcome in ("aborted", "abort_at_limit"):
            emit("", "abort")
        if outcome in ("length", "abort_at_limit"):
            raise genie_node.GenieStatusError(capi.WARNING_CONTEXT_EXCEEDED, "execute")

    if outcome == "reset":
        monkeypatch.setattr(pipeline, "reset", fail_reset)
    monkeypatch.setattr(pipeline, "execute", run_pipeline)

    buf = io.BytesIO()
    PIL.new("RGB", (4, 4)).save(buf, "PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    with TestClient(create_app(state)) as c:
        r = c.post("/v1/chat/completions", json={
            "stream": stream, "messages": [{"role": "user", "content": [
            {"type": "text", "text": "describe"},
            {"type": "image_url", "image_url": {"url": url}}]}]})
    assert pipeline.executed == (0 if outcome == "reset" else 1)
    if stream:
        events = sse_events(r.text)
        assert events[-1] == "[DONE]"
        assert events[-2]["error"]["type"] == "server_error"
        assert any(e["choices"][0]["delta"].get("content") == "image" for e in events[:-2])
        assert all(e["choices"][0]["finish_reason"] is None for e in events[:-2])
    elif outcome in ("failed", "aborted", "reset"):
        assert r.status_code == 500
        assert "choices" not in r.json()
    else:
        assert r.status_code == 200, r.text
        assert r.json()["model"] == "ai_hub"
        expected = "length" if outcome == "length" else "stop"
        assert r.json()["choices"][0]["finish_reason"] == expected


@pytest.mark.parametrize("extra, header, prefix", [
    ({}, "<think>\n\n</think>\n\n", ""),
    ({"enable_thinking": True}, "<think>\n", "<think>\n"),
    ({"chat_template_kwargs": {"enable_thinking": True}}, "<think>\n", "<think>\n"),
    ({"enable_thinking": False}, "<think>\n\n</think>\n\n", ""),
])
@pytest.mark.parametrize("stream", [False, True])
def test_a_qwen35_image_request_gets_the_qwen3_5_generation_header(
        state, monkeypatch, tmp_path, extra, header, prefix, stream):
    """A Qwen3.5 bundle was served with Qwen3-VL's bare assistant header, and
    greedy replies came back as an empty think block. The prompt now ends as
    Qwen3.5's template ends it, and a thinking reply starts with the
    "<think>\\n" the prompt opened, as on a qwen3_5 text slot."""
    pytest.importorskip("numpy")
    PIL = pytest.importorskip("PIL.Image")
    import base64
    import io
    from pathlib import Path

    from fake_genie import FakeVLMNode, FakeVLMPipeline
    from genie_server import genie_node, vlm

    monkeypatch.setattr(genie_node, "Node", FakeVLMNode)
    monkeypatch.setattr(genie_node, "Pipeline", FakeVLMPipeline)
    bundle = Path(__file__).parent / "data" / "vlm_bundles" / "qwen35_vl"
    vslot = vlm.VLMSlot(name="vlm0", device_id=None, model_root=bundle,
                        spec_name=None, htp_ext_cache_dir=tmp_path)
    state.manager.vlm_slots = [vslot]
    text_encoder = vslot.text_encoder

    buf = io.BytesIO()
    PIL.new("RGB", (4, 4)).save(buf, "PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    with TestClient(create_app(state)) as c:
        r = c.post("/v1/chat/completions", json={"stream": stream, **extra, "messages": [
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": url}},
                {"type": "text", "text": "describe"}]}]})
    assert r.status_code == 200, r.text
    assert text_encoder.texts[-1][1] == \
        "<|vision_end|>describe<|im_end|>\n<|im_start|>assistant\n" + header
    if stream:
        events = sse_events(r.text)
        assert events[-1] == "[DONE]"
        assert "".join(
            e["choices"][0]["delta"].get("content", "")
            for e in events[:-1] if isinstance(e, dict) and e.get("choices")) == prefix
    else:
        assert r.json()["choices"][0]["message"]["content"] == prefix


def test_an_image_over_the_pixel_ceiling_is_a_400_before_the_npu(
        state, monkeypatch, tmp_path):
    """VLM_MAX_IMAGE_PIXELS reaches the HTTP path: the request is refused as
    the client's error and the pipeline never runs."""
    pytest.importorskip("numpy")
    PIL = pytest.importorskip("PIL.Image")
    import base64
    import dataclasses
    import io
    from pathlib import Path

    from fake_genie import FakeVLMNode, FakeVLMPipeline
    from genie_server import genie_node, vlm

    monkeypatch.setattr(genie_node, "Node", FakeVLMNode)
    monkeypatch.setattr(genie_node, "Pipeline", FakeVLMPipeline)
    bundle = Path(__file__).parent / "data" / "vlm_bundles" / "ai_hub"
    vslot = vlm.VLMSlot(name="vlm0", device_id=None, model_root=bundle,
                        spec_name=None, htp_ext_cache_dir=tmp_path)
    state.manager.vlm_slots = [vslot]
    state.config = dataclasses.replace(state.config, vlm_max_image_pixels=15)
    pipeline = vslot.pipeline   # shutdown frees it when the client closes

    buf = io.BytesIO()
    PIL.new("RGB", (4, 4)).save(buf, "PNG")
    url = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    with TestClient(create_app(state)) as c:
        r = c.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": [
            {"type": "text", "text": "describe"},
            {"type": "image_url", "image_url": {"url": url}}]}]})
    assert r.status_code == 400, r.text
    assert "VLM_MAX_IMAGE_PIXELS" in r.json()["error"]["message"]
    assert pipeline.executed == 0


def test_a_lora_strength_change_is_part_of_the_cache_namespace(state, client):
    """A prefix KV saved at one alpha must not be restored at another, and a
    request planned before the change must not run after it (epoch)."""
    slot = state.manager.slots[0]
    ns0, e0 = slot.cache_namespace, slot.epoch
    r = client.post("/v1/lora/strength",
                    json={"tensor_name": "t", "alpha": 0.5})
    assert r.status_code == 200
    assert slot.cache_namespace != ns0 and slot.epoch > e0
    ns_half = slot.cache_namespace
    client.post("/v1/lora/strength", json={"tensor_name": "t", "alpha": 1.0})
    assert slot.cache_namespace not in (ns0, ns_half)
    ns_one = slot.cache_namespace
    # Applying an adapter does NOT put the alphas back (measured on the
    # board: they belong to the dialog, so they survive an adapter switch), and
    # the namespace must keep saying so.
    client.post("/v1/lora/apply", json={"lora_adapter_name": "a"})
    assert slot.lora_strengths == {"primary/t": 1.0}
    assert slot.cache_namespace != ns_one
    # A release does, so its namespace goes back to the plain one.
    client.post("/v1/lora/release", json={"lora_adapter_name": "a"})
    assert slot.lora_strengths == {}
    assert slot.cache_namespace == ns0


def test_legacy_display_name_namespace_is_not_reused(state, client):
    slot = state.manager.slots[0]
    legacy = f"{slot.name}|{slot.active_model_id}|{slot.active_lora_adapter}"
    cache = state.prefix_cache
    old = cache.key("a prefix", legacy)
    assert cache.save(state.lib, slot.handle, old, namespace=legacy)
    assert cache.key("a prefix", slot.cache_namespace) != old
    assert _entries(client)[old]["reachable"] is False
    assert cache.exists(old)
    assert client.delete("/v1/prefix/cache?scope=unreachable").json()["deleted"] == [old]


def test_a_failed_strength_change_leaves_the_namespace_alone(state, client):
    slot = state.manager.slots[0]
    ns0, e0 = slot.cache_namespace, slot.epoch
    state.lib.lora_strength_status = -1
    r = client.post("/v1/lora/strength", json={"tensor_name": "t", "alpha": 0.5})
    assert r.status_code == 500
    assert slot.cache_namespace == ns0 and slot.epoch == e0


# ---------------------------------------------------------------- cross-origin

EVIL = "http://evil.example"


@pytest.mark.parametrize("headers", [
    {"Content-Type": "text/plain"},
    {"Content-Type": "application/x-www-form-urlencoded"},
    {"Content-Type": "multipart/form-data; boundary=x"},
    {},
])
def test_a_body_a_browser_sends_without_preflight_is_refused(client, headers):
    """A page on any origin can POST these three content types, or none,
    without asking the browser first. Parsing them as JSON let that page
    change the server's state; nothing may happen before the 415."""
    r = client.post("/v1/server/prompt_logprobs", content=b'{"enabled": true}',
                    headers={"Origin": EVIL, **headers})
    assert r.status_code == 415
    assert r.json()["error"]["type"] == "invalid_request_error"
    assert client.get("/v1/server/prompt_logprobs").json()["enabled"] is False


def test_the_415_names_what_was_sent(client):
    """The message says which Content-Type came in, and reads plainly when
    there was none."""
    r = client.post("/v1/server/prompt_logprobs", content=b'{"enabled": true}',
                    headers={"Content-Type": "text/plain"})
    assert r.json()["error"]["message"].endswith("got 'text/plain'")
    r = client.post("/v1/server/prompt_logprobs", content=b'{"enabled": true}')
    assert r.json()["error"]["message"].endswith("got no Content-Type")


def test_a_json_media_type_with_parameters_is_accepted(client):
    r = client.post("/v1/server/prompt_logprobs", content=b'{"enabled": true}',
                    headers={"Content-Type": "application/json; charset=utf-8"})
    assert r.status_code == 200


def _preflight(client, origin):
    return client.options("/v1/models/switch", headers={
        "Origin": origin, "Access-Control-Request-Method": "POST",
        "Access-Control-Request-Headers": "content-type"})


def test_no_origin_is_allowed_by_default(client):
    """With no CORS_ALLOW_ORIGINS, another origin can neither pass the
    preflight a JSON POST needs nor read a reply."""
    assert "access-control-allow-origin" not in _preflight(client, EVIL).headers
    r = client.get("/v1/models", headers={"Origin": EVIL})
    assert r.status_code == 200
    assert "access-control-allow-origin" not in r.headers


def test_cors_allows_only_the_configured_origins(state):
    import dataclasses
    state.config = dataclasses.replace(
        state.config, cors_allow_origins=("http://localhost:3000",))
    client = TestClient(create_app(state))
    ok = _preflight(client, "http://localhost:3000")
    assert ok.headers["access-control-allow-origin"] == "http://localhost:3000"
    assert "access-control-allow-origin" not in _preflight(client, EVIL).headers


# ---------------------------------------------------------------- body size

def _client_with_body_limit(state, mb):
    import dataclasses
    state.config = dataclasses.replace(state.config, max_request_body_mb=mb)
    return TestClient(create_app(state))


def test_a_body_over_the_limit_is_413(state):
    """Refused from the declared Content-Length, before it is buffered."""
    client = _client_with_body_limit(state, 1 / 1024)   # 1 KiB
    r = client.post("/v1/server/prompt_logprobs",
                    json={"enabled": True, "pad": "x" * 2000})
    assert r.status_code == 413
    assert "MAX_REQUEST_BODY_MB" in r.json()["error"]["message"]
    assert client.get("/v1/server/prompt_logprobs").json()["enabled"] is False


def test_a_chunked_body_over_the_limit_is_413(state):
    """No Content-Length to go by: counted as it arrives."""
    client = _client_with_body_limit(state, 1 / 1024)

    def chunks():
        yield b'{"enabled": true, "pad": "'
        for _ in range(20):
            yield b"x" * 100
        yield b'"}'

    r = client.post("/v1/server/prompt_logprobs", content=chunks(),
                    headers={"Content-Type": "application/json"})
    assert r.status_code == 413


@pytest.mark.parametrize("mb", [1 / 1024, 0])
def test_a_body_within_the_limit_or_with_none_is_read(state, mb):
    client = _client_with_body_limit(state, mb)
    r = client.post("/v1/server/prompt_logprobs",
                    json={"enabled": True, "pad": "x" * (500 if mb else 5000)})
    assert r.status_code == 200


# ---------------------------------------------------------------- LoRA alpha names

def _with_lora(state, lora):
    """The shape of genie_phi4_lora's dialog config: one basic engine whose
    binary carries the adapters."""
    slot = state.manager.slots[0]
    slot.dialog_cfg = {**slot.dialog_cfg,
                       "engine": {"model": {"binary": {"lora": lora}}}}
    return slot


# genie_phi4_lora's lora block, bin-sections left out.
PHI4_LORA = {"version": 1, "alpha-tensor-name": "lora_alpha", "adapters": [
    {"version": 1, "name": "finetuned", "alphas": ["alpha0", "alpha1"]},
    {"version": 1, "name": "default_adapter", "alphas": ["alpha0", "alpha1"]}]}


@pytest.mark.parametrize("name", ["alpha2", "lora_alpha"])
def test_a_lora_alpha_the_model_does_not_have_is_refused(state, client, name):
    """The SDK says success for it and changes nothing (measured on the
    board), so nothing may reach the SDK or the cache namespace. That
    includes the base graph's alpha tensor: once the adapters list their own
    alphas, the SDK looks names up among those only."""
    slot = _with_lora(state, PHI4_LORA)
    ns0, e0 = slot.cache_namespace, slot.epoch
    r = client.post("/v1/lora/strength", json={"tensor_name": name,
                                               "alpha": 0.5})
    assert r.status_code == 400
    err = r.json()["error"]
    assert err["param"] == "tensor_name"
    assert "['alpha0', 'alpha1']" in err["message"]
    assert state.lib.lora_strengths == []
    assert (slot.cache_namespace, slot.epoch) == (ns0, e0)


def test_a_declared_alpha_is_set_even_before_its_adapter_is_applied(state,
                                                                   client):
    """The SDK keeps it and writes it when the adapter is applied."""
    _with_lora(state, PHI4_LORA)
    r = client.post("/v1/lora/strength", json={"tensor_name": "alpha1",
                                               "alpha": 0.5})
    assert r.status_code == 200
    assert state.lib.lora_strengths[-1][1:] == ("primary", "alpha1", 0.5)


def test_an_engine_without_lora_refuses_every_alpha(state, client):
    slot = state.manager.slots[0]
    slot.dialog_cfg = {**slot.dialog_cfg, "engine": {"model": {"binary": {}}}}
    r = client.post("/v1/lora/strength", json={"tensor_name": "alpha0",
                                               "alpha": 1.0})
    assert r.status_code == 400
    assert "declares no LoRA adapters" in r.json()["error"]["message"]


@pytest.mark.parametrize("alpha", ['"0.5"', "true", "[0.5]", "NaN",
                                   "Infinity"])
def test_lora_alpha_must_be_a_finite_number(state, client, alpha):
    """Sent as raw JSON: Python's json reads NaN and Infinity, and float()
    would have taken "0.5", true and NaN alike."""
    r = client.post("/v1/lora/strength",
                    content=f'{{"tensor_name": "t", "alpha": {alpha}}}',
                    headers={"Content-Type": "application/json"})
    assert r.status_code == 400
    assert r.json()["error"]["param"] == "alpha"
    assert state.lib.lora_strengths == []


def test_lora_tensor_name_must_be_a_string(state, client):
    r = client.post("/v1/lora/strength", json={"tensor_name": ["t"],
                                               "alpha": 1.0})
    assert r.status_code == 400
    assert r.json()["error"]["param"] == "tensor_name"


@pytest.mark.parametrize("path, body", [
    ("/v1/lora/apply", {"lora_adapter_name": "a"}),
    ("/v1/lora/strength", {"tensor_name": "alpha0", "alpha": 0.5}),
    ("/v1/lora/release", {"lora_adapter_name": "a"}),
])
@pytest.mark.parametrize("engine", [["primary"], {"role": "primary"}, 1, ""])
def test_lora_engine_must_be_a_string(state, client, path, body, engine):
    """A non-string engine reached str.encode or a dict lookup: a 500."""
    _with_lora(state, PHI4_LORA)
    r = client.post(path, json={**body, "engine": engine})
    assert r.status_code == 400
    assert r.json()["error"]["param"] == "engine"


@pytest.mark.parametrize("path", ["/v1/lora/apply", "/v1/lora/release"])
def test_lora_adapter_name_must_be_a_string(client, path):
    r = client.post(path, json={"lora_adapter_name": ["a"]})
    assert r.status_code == 400
    assert r.json()["error"]["param"] == "lora_adapter_name"


def test_one_alpha_set_under_both_role_spellings_is_recorded_once(state, client):
    """The SDK folds "target" into "primary". Recorded under both spellings,
    alpha0 = 1.0 and alpha0 = 0.5 came out as the same cache namespace
    (primary/alpha0=0.5,target/alpha0=1.0), whichever was set last."""
    def namespace_after(steps):
        slot = _with_lora(state, PHI4_LORA)
        slot.lora_strengths = {}
        for engine, alpha in steps:
            r = client.post("/v1/lora/strength", json={
                "engine": engine, "tensor_name": "alpha0", "alpha": alpha})
            assert r.status_code == 200
        return slot.cache_namespace, dict(slot.lora_strengths)

    ns_one, strengths = namespace_after([("primary", 0.5), ("target", 1.0)])
    assert strengths == {"primary/alpha0": 1.0}
    ns_half, strengths = namespace_after([("target", 1.0), ("primary", 0.5)])
    assert strengths == {"primary/alpha0": 0.5}
    assert ns_one != ns_half


def test_a_lora_alpha_is_checked_against_the_model_that_holds_the_lock(state):
    """Checked when the call runs, not when it was sent: a switch that won
    the lock first must not have the old model's names vouch for the new."""
    _with_lora(state, PHI4_LORA)
    with TestClient(create_app(state)) as c:
        slot, t, result = _hold_slot_and_queue(
            state, c, "/v1/lora/strength", {"tensor_name": "alpha0",
                                            "alpha": 0.5})
        # What a switch to a model without LoRA leaves behind.
        slot.dialog_cfg = {**slot.dialog_cfg, "engine": {"model": {"binary": {}}}}
        slot.lock.release()
        t.join(timeout=5)
    assert result["r"].status_code == 400
    assert "declares no LoRA adapters" in result["r"].json()["error"]["message"]
    assert state.lib.lora_strengths == []


# ---------------------------------------------------------------- parameter types

def _chat(client, **extra):
    return client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}], "max_tokens": 4,
        **extra})


@pytest.mark.parametrize("extra, param", [
    ({"temperature": "hot"}, "temperature"),     # was a 500 from float()
    ({"temperature": -0.1}, "temperature"),
    ({"temperature": True}, "temperature"),
    ({"top_p": 7}, "top_p"),                     # was passed to the SDK
    ({"top_p": "0.9"}, "top_p"),
    ({"top_k": 1.5}, "top_k"),                   # was int()-ed to 1: greedy
    ({"top_k": "5"}, "top_k"),
    ({"seed": "x"}, "seed"),                     # was a 500 from int()
    ({"seed": -1}, "seed"),                      # numpy refuses it
    ({"seed": 2**31}, "seed"),                   # the SDK's stoi overflows
    ({"n": "2"}, "n"),                           # was a plain-text 500
    ({"n": 0}, "n"),
    ({"chat_template_kwargs": [1]}, "chat_template_kwargs"),  # plain-text 500
    ({"chat_template_kwargs": {"enable_thinking": "false"}}, "enable_thinking"),
    ({"enable_thinking": "false"}, "enable_thinking"),  # "false" read as true
    ({"stream": "false"}, "stream"),             # likewise: it streamed
    ({"logprobs": "yes"}, "logprobs"),
])
def test_a_generation_parameter_of_the_wrong_type_is_a_400(state, client,
                                                            extra, param):
    r = _chat(client, **extra)
    assert r.status_code == 400, r.text
    err = r.json()["error"]
    assert (err["type"], err["param"]) == ("invalid_request_error", param)
    assert state.lib.queries == []


def test_vllms_top_k_minus_one_means_no_limit(state, client):
    """vLLM spells "no top-k limit" -1; here it is 0, since the SDK reads
    top-k as unsigned. Same meaning, so it is accepted and sent as 0."""
    r = _chat(client, top_k=-1)
    assert r.status_code == 200, r.text
    handle = state.manager.slots[0].handle.value
    assert state.lib.sampler_params[handle]["top-k"] == "0"


@pytest.mark.parametrize("top_k", [-2, -1.5])
def test_other_negative_top_k_is_refused(client, top_k):
    r = _chat(client, top_k=top_k)
    assert r.status_code == 400
    assert r.json()["error"]["param"] == "top_k"
    assert "vLLM's -1" in r.json()["error"]["message"]


@pytest.mark.parametrize("key", ["max_tokens", "max_completion_tokens"])
def test_a_max_tokens_of_true_is_not_one(client, key):
    """isinstance(True, int) let true through as max_tokens = 1."""
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}], key: True})
    assert r.status_code == 400
    assert r.json()["error"]["param"] == key


@pytest.mark.parametrize("path,body", [
    ("/v1/completions", {"prompt": "hi"}),
    ("/v1/chat/completions", {**CHAT, "stream": True}),
])
@pytest.mark.parametrize("key", ["max_tokens", "max_completion_tokens"])
@pytest.mark.parametrize("value", [2**32, 2**32 + 1, float(2**32),
                                   pytest.param(10**400, id="huge-int")])
def test_oversized_token_limit_rejected_before_inference(state, client, path, body, key, value):
    r = client.post(path, json={**body, key: value})
    assert r.status_code == 400
    error = r.json()["error"]
    assert error["param"] == key and "4294967295" in error["message"]
    assert not state.lib.max_tokens and not state.lib.queries


@pytest.mark.parametrize("fields", [
    {"max_tokens": 2**32 - 1, "max_completion_tokens": None},
    {"max_completion_tokens": 2**32 - 1, "max_tokens": 2**32},
])
def test_largest_token_limit_and_alias_priority(state, client, fields):
    r = client.post("/v1/completions", json={"prompt": "hi", **fields})
    assert r.status_code == 200
    assert state.lib.max_tokens[state.manager.slots[0].handle.value] == 2**32 - 1


def test_an_integral_float_max_tokens_is_accepted(state, client):
    """8.0 is how some clients serialize every number; it was refused while
    true was accepted."""
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}], "max_tokens": 8.0})
    assert r.status_code == 200, r.text
    assert state.lib.max_tokens[state.manager.slots[0].handle.value] == 8


def test_top_logprobs_of_true_is_not_one(client):
    r = _chat(client, logprobs=True, top_logprobs=True)
    assert r.status_code == 400
    assert r.json()["error"]["param"] == "top_logprobs"


@pytest.mark.parametrize("path, body", [
    ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}),
    ("/v1/completions", {"prompt": "hi"}),
])
@pytest.mark.parametrize("options, param", [
    ("x", "stream_options"),
    (["include_usage"], "stream_options"),
    ({"include_usage": "false"}, "stream_options.include_usage"),
])
def test_stream_options_are_checked_before_the_generation_starts(
        state, client, path, body, options, param):
    """bool("false") sent a usage chunk to a client that asked for none, and
    a non-object was a 500. Both are refused before any generation starts:
    a 400 raised while the stream was being set up would have left that
    generation holding the slot."""
    r = client.post(path, json={**body, "stream": True,
                                "stream_options": options})
    assert r.status_code == 400
    assert r.json()["error"]["param"] == param
    assert state.lib.queries == []


def test_a_nan_temperature_is_a_400(state, client):
    """Python's json reads NaN, and NaN passes every range comparison."""
    r = client.post("/v1/chat/completions", headers={
        "Content-Type": "application/json"}, content=(
        '{"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4, '
        '"temperature": NaN}'))
    assert r.status_code == 400
    assert r.json()["error"]["param"] == "temperature"


@pytest.mark.parametrize("extra, param", [
    ({"echo": "false"}, "echo"),
    ({"stream": 1}, "stream"),
    ({"best_of": "2"}, "best_of"),
    ({"n": "2"}, "n"),                           # was a plain-text 500
])
def test_completions_parameters_of_the_wrong_type_are_a_400(state, client,
                                                             extra, param):
    r = client.post("/v1/completions", json={"prompt": "hi", "max_tokens": 4,
                                             **extra})
    assert r.status_code == 400, r.text
    assert r.json()["error"]["param"] == param
    assert state.lib.queries == []


def test_valid_edge_values_reach_the_sdk(state, client):
    """The bounds themselves are allowed, and an integral float is an
    integer (some clients serialize every number as a float)."""
    r = _chat(client, temperature=0.7, top_p=1, top_k=2.0, seed=2**31 - 1,
              n=1, stream=False, logprobs=False,
              chat_template_kwargs={"enable_thinking": False})
    assert r.status_code == 200, r.text
    params = state.lib.sampler_params[state.manager.slots[0].handle.value]
    assert (params["top-k"], params["top-p"], params["seed"]) == (
        "2", "1.0", str(2**31 - 1))


def test_warmup_enable_thinking_must_be_a_bool(client):
    r = client.post("/v1/prefix/warmup", json={"system_prompt": "s",
                                               "enable_thinking": "false"})
    assert r.status_code == 400
    assert r.json()["error"]["param"] == "enable_thinking"


# ---------------------------------------------------------------- unexpected errors

_ERROR_ID = r"err-[0-9a-f]{8}"


def _boom(state, monkeypatch, text="/secret/model/dir and a prompt fragment"):
    def boom(*args, **kwargs):
        raise RuntimeError(text)

    monkeypatch.setattr(state.manager, "select_for_request", boom)


@pytest.mark.parametrize("path, body", [
    ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]}),
    ("/v1/lora/apply", {"lora_adapter_name": "a"}),
])
def test_an_unexpected_exception_is_still_an_openai_error(state, monkeypatch,
                                                         path, body):
    """A bug in the server must not answer in plain text, and must not hand
    the exception's text (a path, a piece of a prompt) to the client."""
    import re

    _boom(state, monkeypatch)
    r = TestClient(create_app(state)).post(path, json=body)
    assert r.status_code == 500
    assert r.headers["content-type"] == "application/json"
    err = r.json()["error"]
    assert err["type"] == "server_error"
    assert re.fullmatch(r"Internal server error \(RuntimeError\); the details "
                        rf"are in the server log under {_ERROR_ID}\.",
                        err["message"]), err["message"]
    assert "secret" not in r.text


def test_the_error_id_leads_to_the_traceback_in_the_log(state, monkeypatch,
                                                         caplog):
    """The reply withholds the exception's text; the log keeps it, under the
    id the reply names, so a report can be matched to its entry."""
    import logging
    import re

    _boom(state, monkeypatch, text="kept for the log")
    with caplog.at_level(logging.ERROR, logger="genie_server.protocol"):
        r = TestClient(create_app(state)).post(
            "/v1/lora/apply", json={"lora_adapter_name": "a"})
    error_id = re.search(_ERROR_ID, r.json()["error"]["message"]).group(0)
    records = [rec for rec in caplog.records if error_id in rec.getMessage()]
    assert len(records) == 1
    assert "kept for the log" in str(records[0].exc_info[1])


def test_an_unexpected_exception_reaches_an_allowed_origin(state, monkeypatch):
    """Answered inside CORS, so a page on an allowed origin can read the 500.
    An exception handler for Exception runs outside CORS in Starlette, and
    its reply carried no Access-Control-Allow-Origin."""
    import dataclasses

    origin = "http://allowed.example"
    state.config = dataclasses.replace(state.config,
                                       cors_allow_origins=(origin,))
    _boom(state, monkeypatch)
    r = TestClient(create_app(state)).post(
        "/v1/lora/apply", json={"lora_adapter_name": "a"},
        headers={"Origin": origin})
    assert r.status_code == 500
    assert r.headers.get("access-control-allow-origin") == origin
    assert r.json()["error"]["type"] == "server_error"


# ---------------------------------------------------------------- prefix cache hygiene

def _warm(client, prompt="You are terse."):
    r = client.post("/v1/prefix/warmup", json={"system_prompt": prompt})
    assert r.status_code == 200, r.text
    return r.json()["key"]


def _entries(client):
    return {e["key"]: e for e in client.get("/v1/prefix/cache").json()["entries"]}


def test_an_entry_records_its_namespace_and_whether_it_is_reachable(state,
                                                                   client):
    key = _warm(client)
    e = _entries(client)[key]
    assert e["namespace"] == state.manager.slots[0].cache_namespace
    assert e["reachable"] is True


def test_prune_deletes_only_what_no_slot_can_reach(state, client):
    """A LoRA change moves the namespace: the old entry stays on disk,
    unreachable, until someone asks for it to go."""
    old = _warm(client)
    client.post("/v1/lora/apply", json={"lora_adapter_name": "a"})
    new = _warm(client)
    assert old != new
    assert (_entries(client)[old]["reachable"],
            _entries(client)[new]["reachable"]) == (False, True)

    r = client.delete("/v1/prefix/cache?scope=unreachable")
    assert r.status_code == 200
    assert r.json()["deleted"] == [old]
    assert r.json()["freed_bytes"] > 0
    assert set(_entries(client)) == {new}


def test_an_entry_without_a_recorded_namespace_is_kept_unless_asked(state,
                                                                    client):
    """Saved before namespaces were recorded: it may well be reachable."""
    legacy = "0123456789abcdef"
    (state.prefix_cache._dir / f"prefix_{legacy}.geniestate").write_bytes(b"kv")
    assert _entries(client)[legacy]["reachable"] is None

    r = client.delete("/v1/prefix/cache?scope=unreachable")
    assert r.json() == {"deleted": [], "freed_bytes": 0,
                        "kept_unknown": [legacy], "kept_in_use": []}
    r = client.delete("/v1/prefix/cache?scope=all")
    assert r.json()["deleted"] == [legacy]
    assert _entries(client) == {}


def test_a_bare_delete_of_the_collection_is_refused(client):
    key = _warm(client)
    for url in ("/v1/prefix/cache", "/v1/prefix/cache?scope=everything"):
        r = client.delete(url)
        assert r.status_code == 400
        assert r.json()["error"]["param"] == "scope"
    assert key in _entries(client)


@pytest.mark.parametrize("key", ["abc", "0123456789ABCDEF",
                                 "0123456789abcdeg", "0123456789abcdef0"])
def test_deleting_a_key_that_is_not_a_cache_key_is_a_400(client, key):
    r = client.delete(f"/v1/prefix/cache/{key}")
    assert r.status_code == 400
    assert r.json()["error"]["param"] == "key"


def test_deleting_an_entry_removes_its_namespace_record(state, client):
    key = _warm(client)
    meta = state.prefix_cache._dir / f"prefix_{key}.json"
    assert meta.exists()
    assert client.delete(f"/v1/prefix/cache/{key}").status_code == 200
    assert not meta.exists()


def _forget_namespace(state, key):
    """Makes an entry look as if it was saved before namespaces were."""
    (state.prefix_cache._dir / f"prefix_{key}.json").unlink()
    assert state.prefix_cache.namespace_of(key) is None


def test_a_warmup_of_an_old_entry_records_its_namespace(state, client):
    """Without this, every entry from before the upgrade lists as unknown
    forever, and only scope=all can clear any of them."""
    key = _warm(client)
    _forget_namespace(state, key)
    r = client.post("/v1/prefix/warmup",
                    json={"system_prompt": "You are terse."})
    assert r.json()["status"] == "already_cached"
    assert _entries(client)[key]["reachable"] is True


def test_a_hit_on_an_old_entry_records_its_namespace(state, client):
    key = _warm(client)
    _forget_namespace(state, key)
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "system", "content": "You are terse."},
                     {"role": "user", "content": "hi"}], "max_tokens": 4})
    assert r.status_code == 200
    assert _entries(client)[key]["namespace"] == \
        state.manager.slots[0].cache_namespace


def test_prune_keeps_an_entry_a_save_is_still_writing(tmp_path):
    """scope=all during a warmup must not delete the half-written entry
    (which the save would then record a namespace for, as reachable)."""
    cache = PrefixCache(str(tmp_path))
    key = cache.key("You are terse.", "chat|m|")
    seen = {}

    class Lib:
        def save_state(self, handle, path):
            Path(path).write_bytes(b"part")
            seen.update(cache.prune(set(), include_unknown=True))
            Path(path).write_bytes(b"part+rest")
            return 0

    assert cache.save(Lib(), None, key, namespace="chat|m|")
    assert seen["kept_in_use"] == [key] and seen["deleted"] == []
    assert cache.namespace_of(key) == "chat|m|"
    assert cache.prune(set(), include_unknown=True)["deleted"] == [key]


def test_prune_keeps_an_entry_being_restored(state, client):
    key = _warm(client)
    with state.prefix_cache._using(key):
        r = client.delete("/v1/prefix/cache?scope=all")
    assert r.json()["kept_in_use"] == [key]
    assert key in _entries(client)


def test_single_delete_rejects_a_busy_key(state, client):
    key = _warm(client)
    with state.prefix_cache._using(key):
        assert client.delete(f"/v1/prefix/cache/{key}").status_code == 409
        assert _entries(client)[key]["namespace"] == state.manager.slots[0].cache_namespace
    assert client.delete(f"/v1/prefix/cache/{key}").status_code == 200


def test_prune_sweeps_a_namespace_record_left_without_its_entry(state,
                                                                client):
    key = _warm(client)
    (state.prefix_cache._dir / f"prefix_{key}.geniestate").unlink()
    meta = state.prefix_cache._dir / f"prefix_{key}.json"
    assert meta.exists()
    client.delete("/v1/prefix/cache?scope=unreachable")
    assert not meta.exists()


# ---------------------------------------------------------------- readiness

def test_ready_when_every_slot_holds_a_model(client):
    r = client.get("/ready")
    assert r.status_code == 200
    assert r.json() == {"status": "ready",
                        "slots": [{"name": "default", "loaded": True}]}
    assert client.get("/v1/ready").status_code == 200


def test_a_slot_left_empty_is_not_ready_while_health_stays_ok(state, client,
                                                              tmp_path):
    """The failed unload_first switch the review names: the slot is empty,
    /health cannot tell, /ready must."""
    state.lib.fail_create = True
    try:
        r = client.post("/v1/models/switch",
                        json={"model_dir": str(_bundle(tmp_path, "other"))})
    finally:
        state.lib.fail_create = False
    assert r.status_code == 500
    assert state.manager.slots[0].handle is None   # unload_first, then failed
    assert client.get("/health").json() == {"status": "ok"}
    r = client.get("/ready")
    assert r.status_code == 503
    assert r.json() == {"status": "not ready",
                        "slots": [{"name": "default", "loaded": False}],
                        "not_loaded": ["default"]}


@pytest.mark.parametrize("with_text,with_vision", [(False, True), (True, True), (True, False)])
def test_readiness_includes_skipped_vlm_slots(
        state, tmp_path, monkeypatch, with_text, with_vision):
    import importlib.util
    import sys
    from dataclasses import replace

    from genie_server import app, vlm
    from genie_server.config import VLMSlotSpec

    # Import a fresh copy with Pillow absent, without reloading the module
    # other tests share. Checking the availability flag alone misses lazy imports.
    spec = importlib.util.spec_from_file_location("genie_server._test_vlm", vlm.__file__)
    missing = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, "PIL", None)
    spec.loader.exec_module(missing)
    assert not missing.VLM_AVAILABLE
    monkeypatch.setattr(app, "vlm", missing)
    state.config = replace(state.config, text_slots=state.config.text_slots if with_text else (),
                           vlm_slots=(VLMSlotSpec("vision", None, tmp_path),) if with_vision else ())
    if not with_text:
        state.manager.slots.clear()
    state.manager.vlm_slots = missing.create_vlm_slots(state.config, None)
    with TestClient(create_app(state)) as http:
        assert http.get("/health").status_code == 200
        response = http.get("/ready")
        assert response.status_code == (503 if with_vision else 200)
        if with_vision:
            assert response.json()["not_loaded"] == ["vision"]
            assert response.json()["slots"][-1] == {"name": "vision", "loaded": False}
        assert http.get("/v1/ready?slot=vision").status_code == (503 if with_vision else 404)
        r = http.post("/v1/chat/completions", json={"messages": [
            {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "x"}}]}]})
        assert r.status_code == (503 if with_vision else 400)
        if not with_vision:
            assert r.json()["error"]["param"] == "model"
        assert http.get("/ready?slot=default").status_code == (200 if with_text else 404)


def test_readiness_covers_vlm_slots(state, client):
    class FakeVLM:
        name, pipeline = "vlm0", object()

    state.manager.vlm_slots = [FakeVLM()]
    assert client.get("/ready").json()["slots"][-1] == {"name": "vlm0",
                                                        "loaded": True}


def _with_an_empty_second_slot(state):
    """A two-slot server whose second slot a failed switch left empty."""
    from pathlib import Path

    from genie_server.slots import Slot

    second = Slot(name="second", device_id=1, model_root=Path("/models/other"))
    state.manager.slots.append(second)
    state.manager._by_name[second.name] = second
    return second


def test_one_empty_slot_makes_the_whole_server_not_ready(state, client):
    _with_an_empty_second_slot(state)
    r = client.get("/ready")
    assert r.status_code == 503
    assert r.json()["not_loaded"] == ["second"]


def test_ready_can_be_asked_about_one_slot(state, client):
    """A monitor that routes per slot must not see the healthy slot as down
    because another one is empty."""
    _with_an_empty_second_slot(state)
    r = client.get("/ready", params={"slot": "default"})
    assert r.status_code == 200
    assert r.json() == {"status": "ready",
                        "slots": [{"name": "default", "loaded": True}]}
    r = client.get("/v1/ready", params={"slot": "second"})
    assert r.status_code == 503
    assert r.json()["not_loaded"] == ["second"]


def test_ready_for_an_unknown_slot_is_a_404(client):
    r = client.get("/ready", params={"slot": "nope"})
    assert r.status_code == 404
    assert r.json()["error"]["param"] == "slot"


def test_unload_first_must_be_a_bool(state, client, tmp_path):
    """bool("false") is True: the quoted false emptied the slot first."""
    r = client.post("/v1/models/switch", json={
        "model_dir": str(_bundle(tmp_path, "other")), "unload_first": "false"})
    assert r.status_code == 400
    assert r.json()["error"]["param"] == "unload_first"
    assert state.manager.slots[0].handle is not None


# ---------------------------------------------------------------- logprobs sampling

@pytest.fixture
def collectors(monkeypatch):
    """Every LogprobsCollector the handlers build, with its arguments."""
    from genie_server import app as app_mod
    made = []

    class Recording(app_mod.LogprobsCollector):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            made.append(self)

    monkeypatch.setattr(app_mod, "LogprobsCollector", Recording)
    return made


MODEL_SAMPLER = {"temp": 0.3, "top-k": 5, "top-p": 0.7}


@pytest.mark.parametrize("path, body", [
    ("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}],
                              "logprobs": True}),
    ("/v1/completions", {"prompt": "hi", "logprobs": 1}),
])
def test_logprobs_sample_with_the_models_defaults(state, client, collectors,
                                                   path, body):
    """What a request leaves out comes from genie_config.json, as it does
    without logprobs. It used to be temperature 1.0, no top-k, no top-p."""
    pytest.importorskip("numpy")
    state.manager.slots[0].sampler_defaults = dict(MODEL_SAMPLER)
    r = client.post(path, json={**body, "max_tokens": 2})
    assert r.status_code == 200, r.text
    c = collectors[-1]
    assert (c.temperature, c.top_k, c.top_p) == (0.3, 5, 0.7)
    # ...and the same values the SDK sampler gets on the plain path.
    from genie_server.capi import make_sampler_params
    sdk = make_sampler_params(MODEL_SAMPLER)
    assert (float(sdk["temp"]), int(sdk["top-k"]), float(sdk["top-p"])) == (
        c.temperature, c.top_k, c.top_p)


def test_logprobs_keep_what_the_request_sets(state, client, collectors):
    pytest.importorskip("numpy")
    state.manager.slots[0].sampler_defaults = dict(MODEL_SAMPLER)
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}], "logprobs": True,
        "max_tokens": 2, "temperature": 0.9, "top_p": 0.5})
    assert r.status_code == 200, r.text
    c = collectors[-1]
    assert (c.temperature, c.top_k, c.top_p) == (0.9, 5, 0.5)


def test_logprobs_fall_back_to_the_sdk_defaults(state, client, collectors):
    """A model whose genie_config.json sets no sampler values gets the SDK's
    own defaults, the ones make_sampler_params falls back to."""
    pytest.importorskip("numpy")
    from genie_server.capi import SDK_SAMPLER_DEFAULTS
    state.manager.slots[0].sampler_defaults = {}
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}], "logprobs": True,
        "max_tokens": 2})
    assert r.status_code == 200, r.text
    c = collectors[-1]
    assert (c.temperature, c.top_k, c.top_p) == (
        SDK_SAMPLER_DEFAULTS["temp"], SDK_SAMPLER_DEFAULTS["top-k"],
        SDK_SAMPLER_DEFAULTS["top-p"])


def test_greedy_logprobs_are_greedy(state, client, collectors):
    """temperature 0 is top-k 1 on both paths."""
    pytest.importorskip("numpy")
    state.manager.slots[0].sampler_defaults = dict(MODEL_SAMPLER)
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "hi"}], "logprobs": True,
        "max_tokens": 2, "temperature": 0})
    assert r.status_code == 200, r.text
    assert collectors[-1].top_k == 1


def test_tool_history_on_a_template_without_a_tool_form_is_a_400(state,
                                                                  client):
    state.manager.slots[0].chat_template = "llama2"
    r = client.post("/v1/chat/completions", json={"max_tokens": 4, "messages": [
        {"role": "user", "content": "weather?"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "c", "type": "function",
             "function": {"name": "f", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "c", "content": "sunny"}]})
    assert r.status_code == 400
    assert r.json()["error"]["param"] == "messages"
    assert state.lib.queries == []


def test_an_unknown_model_name_is_routed_but_logged_once(state, client,
                                                        caplog):
    """The fallback stays (lm_eval sends a fixed placeholder); a typo that
    rides it should at least be findable."""
    with caplog.at_level("WARNING", logger="genie_server.slots"):
        for _ in range(2):
            r = client.post("/v1/chat/completions", json={
                "model": "qwen3-tset", "max_tokens": 2,
                "messages": [{"role": "user", "content": "hi"}]})
            assert r.status_code == 200
    hits = [rec for rec in caplog.records if "qwen3-tset" in rec.getMessage()]
    assert len(hits) == 1
    assert "routed to the primary slot 'default'" in hits[0].getMessage()


@pytest.mark.parametrize("model", ["genie-local", ""])
def test_the_placeholder_and_an_empty_name_are_not_warned_about(
        state, client, caplog, model):
    with caplog.at_level("WARNING", logger="genie_server.slots"):
        client.post("/v1/chat/completions", json={
            "model": model, "max_tokens": 2,
            "messages": [{"role": "user", "content": "hi"}]})
    assert "Unknown model" not in caplog.text


# ---------------------------------------------------------------- small fixes (L-6..L-14)

def _with_a_loaded_second_slot(state):
    """A second slot holding the same model, so 'model' cannot tell the two
    apart and only 'slot' can."""
    from genie_server.slots import Slot
    first = state.manager.slots[0]
    second = Slot(name="second", device_id=1, model_root=first.model_root)
    second.handle = state.lib.create_dialog(b"{}")
    second.dialog_cfg = dict(first.dialog_cfg)
    second.chat_template = first.chat_template
    second.tokenizer = first.tokenizer
    state.manager.slots.append(second)
    state.manager._by_name[second.name] = second
    state.manager.status[second.name] = {"phase": "idle", "detail": ""}
    state.manager.reindex()
    return second


def test_warmup_can_target_a_slot_by_name(state, client):
    """With 'model' alone the second of two slots holding one model was out
    of reach."""
    second = _with_a_loaded_second_slot(state)
    r = client.post("/v1/prefix/warmup", json={"slot": "second",
                                               "system_prompt": "s"})
    assert r.status_code == 200, r.text
    key = r.json()["key"]
    e = {x["key"]: x for x in client.get("/v1/prefix/cache").json()["entries"]}
    assert e[key]["namespace"] == second.cache_namespace


def test_performance_policy_can_target_a_slot_by_name(state, client):
    _with_a_loaded_second_slot(state)
    r = client.post("/v1/server/performance_policy",
                    json={"slot": "second", "policy": "burst"})
    assert r.status_code == 200, r.text
    assert r.json()["slot"] == "second"
    r = client.get("/v1/server/performance_policy", params={"slot": "second"})
    assert r.json()["slot"] == "second"


def test_prompt_scoring_reads_max_completion_tokens_first(client, state):
    """Every other path lets max_completion_tokens win over max_tokens; the
    scoring path did the opposite and refused this request."""
    pytest.importorskip("numpy")
    client.post("/v1/server/prompt_logprobs", json={"enabled": True})
    ids = state.manager.slots[0].tokenizer.encode("the quick brown fox").ids
    r = client.post("/v1/completions", json={
        "prompt": [ids], "echo": True, "logprobs": 1,
        "max_completion_tokens": 0, "max_tokens": 5})
    assert r.status_code == 200, r.text


def test_a_prompt_that_does_not_fit_is_refused_before_any_prompt_runs(
        state, client):
    """It used to be found only after the prompts ahead of it had run."""
    state.manager.slots[0].dialog_cfg = {"context": {"size": 64}}
    r = client.post("/v1/completions", json={
        "prompt": ["short", "word " * 200], "max_tokens": 4})
    assert r.status_code == 400
    assert state.lib.queries == []


def test_unknown_model_warnings_stop_at_a_cap(state, caplog, monkeypatch):
    """A client putting something unique into every 'model' must not grow
    the remembered set, or the log, without bound."""
    from genie_server import slots as slots_mod
    monkeypatch.setattr(slots_mod, "MAX_WARNED_MODEL_NAMES", 3)
    with caplog.at_level("WARNING", logger="genie_server.slots"):
        for i in range(10):
            state.manager.select(f"typo-{i}")
    unknown = [r for r in caplog.records if "Unknown model" in r.getMessage()]
    capped = [r for r in caplog.records if "distinct unknown model names"
              in r.getMessage()]
    assert len(unknown) == 3 and len(capped) == 1
    assert len(state.manager._warned_model_names) == 3


def test_an_image_request_with_an_unknown_model_name_is_logged(state, caplog):
    """The VLM fallback hid a typo the same way. A loaded text model's name
    is expected there (an image goes to a VLM slot whatever the name), and
    stays quiet."""
    import types
    state.manager.vlm_slots = [types.SimpleNamespace(
        name="vlm0", active_model_id="qwen3-vl")]
    text_model = state.manager.slots[0].active_model_id
    with caplog.at_level("WARNING", logger="genie_server.slots"):
        assert state.manager.select_vlm("qwen3-vl-tpyo").name == "vlm0"
        assert state.manager.select_vlm(text_model).name == "vlm0"
        assert state.manager.select_vlm("qwen3-vl").name == "vlm0"
    hits = [r.getMessage() for r in caplog.records
            if "Unknown model" in r.getMessage()]
    assert len(hits) == 1
    assert "'qwen3-vl-tpyo'" in hits[0] and "first VLM slot 'vlm0'" in hits[0]
