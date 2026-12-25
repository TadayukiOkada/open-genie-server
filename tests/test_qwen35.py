"""Qwen3.5: chat template, tool dialect and the linear-attention state.

The golden prompts in data/qwen3_5_chat_template_golden.json were rendered by
transformers' apply_chat_template from Qwen/Qwen3.5-2B's own chat_template.jinja
(revision 15852e8c); the renderer here has to reproduce them byte for byte.
"""
import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from genie_server import grammar, templates, tool_formats
from genie_server.app import create_app

DATA = json.loads((Path(__file__).parent / "data" / "qwen3_5_chat_template_golden.json").read_text())
GOLDEN, TOOLS = DATA["golden"], DATA["tools"]
FMT = tool_formats.get("qwen3_xml")


def _render(messages, thinking=None, tools=None):
    prepared = templates.prepare_messages(messages, True if thinking is None else thinking,
                                          tools, FMT, template="qwen3_5")
    return templates.render_chat_prompt(prepared, "qwen3_5", FMT, enable_thinking=thinking)


# ------------------------------------------------------------------ detection

@pytest.mark.parametrize("name", ["qwen3_5-2b-genie-lpbq4w8a16-52_v73_cl8192", "Qwen3.5-2B", "qwen35_2b"])
def test_qwen3_5_bundles_get_their_own_template_and_dialect(name):
    template = templates.detect_template(name)
    assert template == "qwen3_5"
    assert tool_formats.detect(template) == "qwen3_xml"


def test_plain_qwen3_stays_chatml():
    assert templates.detect_template("qwen3_4b_instruct_2507") == "chatml"


def test_thinking_defaults_follow_each_template():
    assert templates.default_thinking("qwen3_5") is False
    assert templates.default_thinking("chatml") is True
    assert templates.generation_prefix("qwen3_5", True) == "<think>\n"
    assert templates.generation_prefix("qwen3_5", False) == ""
    assert templates.generation_prefix("chatml", True) == ""


# ------------------------------------------------------------------ rendering

def test_default_is_the_empty_think_block():
    assert _render([{"role": "user", "content": "Hi"}]) == GOLDEN["plain"]


def test_thinking_opens_the_reasoning():
    assert _render([{"role": "user", "content": "Hi"}], thinking=True) == GOLDEN["thinking"]


def test_no_think_soft_switch_is_not_used():
    prompt = _render([{"role": "system", "content": "S"}, {"role": "user", "content": "Hi"}], thinking=False)
    assert "/no_think" not in prompt


def test_tools_block_comes_before_the_system_text():
    messages = [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "weather?"}]
    assert _render(messages, tools=TOOLS) == GOLDEN["tools_system"]


def test_tool_round_trip_groups_results_in_one_user_turn():
    call = {"id": "c1", "type": "function",
            "function": {"name": "get_weather", "arguments": json.dumps({"city": "Tokyo", "days": 3})}}
    messages = [{"role": "user", "content": "weather?"},
                {"role": "assistant", "content": "Let me check.", "tool_calls": [call]},
                {"role": "tool", "tool_call_id": "c1", "content": "sunny"},
                {"role": "tool", "tool_call_id": "c1", "content": "rain"}]
    assert _render(messages, thinking=True) == GOLDEN["roundtrip"]


def test_reasoning_before_the_last_query_is_dropped():
    messages = [{"role": "user", "content": "Q1"},
                {"role": "assistant", "content": "<think>\nr1\n</think>\n\nA1"},
                {"role": "user", "content": "Q2"}]
    assert _render(messages) == GOLDEN["history"]


@pytest.mark.parametrize("messages", [
    [{"role": "user", "content": "q"}, {"role": "system", "content": "late"}, {"role": "user", "content": "q2"}],
    [{"role": "system", "content": "a"}, {"role": "system", "content": "b"}, {"role": "user", "content": "q"}],
])
def test_a_system_message_after_the_first_is_refused(messages):
    with pytest.raises(templates.UnrenderableMessageError):
        _render(messages)


def test_split_keeps_the_system_turn_as_prefix():
    messages = templates.prepare_messages(
        [{"role": "system", "content": "S"}, {"role": "user", "content": "Hi"}], False, None, FMT,
        template="qwen3_5")
    prefix, rest, cacheable = templates.split_prompt_for_prefix_cache(
        messages, "qwen3_5", FMT, enable_thinking=False)
    assert cacheable and prefix == "<|im_start|>system\nS<|im_end|>\n"
    assert prefix + rest == templates.render_chat_prompt(messages, "qwen3_5", FMT, enable_thinking=False)


# ------------------------------------------------------------------ tool dialect

_CALL = ("Sure.\n\n<tool_call>\n<function=get_weather>\n<parameter=city>\n007\n</parameter>\n"
         "<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>")


def test_calls_are_typed_by_the_request_schema():
    content, calls = FMT.bind(TOOLS).parse_tool_calls(_CALL)
    assert content == "Sure."
    assert calls[0]["function"]["name"] == "get_weather"
    assert json.loads(calls[0]["function"]["arguments"]) == {"city": "007", "days": 3}


def test_without_schemas_values_stay_strings():
    _, calls = FMT.parse_tool_calls(_CALL)
    assert json.loads(calls[0]["function"]["arguments"]) == {"city": "007", "days": "3"}


def test_an_unclosed_call_stays_in_the_content():
    text = "<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n"
    content, calls = FMT.parse_tool_calls(text)
    assert calls == [] and content == text.strip()


_CITY = "<parameter=city>Tokyo</parameter>"


def _xml(body):
    return f"<tool_call><function=get_weather>{body}</function></tool_call>"


@pytest.mark.parametrize("body", [
    "<parameter=city>Tokyo",
    _CITY + "<parameter=days>3",
    "<parameter=days>3" + _CITY,
    "unparsed" + _CITY,
    _CITY + "unparsed",
    _CITY + "?" + _CITY,
    "<parameter=  >Tokyo</parameter>",
    _CITY + "<parameter=city>Osaka</parameter>",
    "<parameter=city>use <parameter= here</parameter>",
    "<parameter=city>unfinished<tool_call><function=get_weather>" + _CITY,
])
@pytest.mark.parametrize("stream", [False, True])
def test_invalid_arguments_keep_entire_call_as_text(state, body, stream):
    client = _qwen35_client(state)
    raw = state.lib.canned_response = _xml(body)
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "weather?"}], "tools": TOOLS, "stream": stream})
    assert r.status_code == 200
    if stream:
        choices = [json.loads(line[6:])["choices"][0] for line in r.iter_lines()
                   if line.startswith("data: {")]
        assert all(not c["delta"].get("tool_calls") for c in choices)
        assert "".join(c["delta"].get("content") or "" for c in choices) == raw
        assert choices[-1]["finish_reason"] == "stop"
    else:
        choice = r.json()["choices"][0]
        assert choice["finish_reason"] == "stop"
        assert choice["message"]["content"] == raw
        assert not choice["message"].get("tool_calls")


def test_duplicate_equal_values_and_no_arguments_are_valid():
    bad = _xml(_CITY + "garbage")
    text, calls = FMT.bind(TOOLS).parse_tool_calls(
        bad + _xml(_CITY + "\n" + _CITY + "<parameter=days>3</parameter>") + _xml("  "))
    assert text == bad
    assert [json.loads(c["function"]["arguments"]) for c in calls] == [
        {"city": "Tokyo", "days": 3}, {}]


def _with_type(kind):
    params = {"type": "object", "properties": {"data": {"type": kind}}}
    return FMT.bind([{"function": {"name": "get_weather", "parameters": params}}])


@pytest.mark.parametrize("kind,raw,expected", [
    (["integer", "null"], "42", 42),
    (["null", "integer"], "null", None),
    (["boolean", "null"], "False", False),
    (["number", "null"], "1.5", 1.5),
    (["object", "array"], '[{"x":1,"x":1}]', [{"x": 1}]),
    (["object", "null"], '{"x":[1,2]}', {"x": [1, 2]}),
    (["string", "integer"], "007", "007"),
    ("string", '{"x":1,"x":2}', '{"x":1,"x":2}'),
])
def test_xml_union_values_and_literal_strings(kind, raw, expected):
    text = _xml(f"<parameter=data>{raw}</parameter>")
    content, calls = _with_type(kind).parse_tool_calls(text)
    assert content == ""
    call, = calls
    value = json.loads(call["function"]["arguments"])["data"]
    assert type(value) is type(expected) and value == expected


@pytest.mark.parametrize("kind,raw", [
    ("object", '{"x":1,"x":2}'),
    ("array", '[{"x":true,"x":1}]'),
    (["object", "null"], '{"x":'),
    ("object", '["wrong container"]'),
    ("array", "[NaN]"),
    ("array", "[1e999]"),
    ("number", "1e999"),
    (["number", "null"], "Infinity"),
    ("integer", ""),
])
def test_xml_invalid_typed_value_keeps_only_the_failed_call_as_text(kind, raw):
    fmt = _with_type(kind)
    bad = _xml(_CITY + f"<parameter=data>{raw}</parameter>")
    good = _xml(_CITY)
    for stream in (False, True):
        if stream:
            reader = fmt.stream_filter()
            assert reader.feed(bad + good) == ""
            text, calls = reader.finalize()
        else:
            text, calls = fmt.parse_tool_calls(bad + good)
        assert text == bad
        call, = calls
        assert json.loads(call["function"]["arguments"]) == {"city": "Tokyo"}


def test_object_arguments_round_trip_as_json():
    call = {"function": {"name": "f", "arguments": json.dumps({"opts": {"a": 1}, "flag": True})}}
    text = FMT.format_tool_call_for_prompt(call)
    assert '<parameter=opts>\n{"a": 1}\n</parameter>' in text and "<parameter=flag>\nTrue\n</parameter>" in text


# ------------------------------------------------------------------ server

def _qwen35_client(state, linear_attention=True):
    slot = state.manager.slots[0]
    slot.chat_template = "qwen3_5"
    slot.tool_format = FMT
    if linear_attention:
        slot.dialog_cfg = {"context": {"size": 4096},
                           "engine": {"model": {"linear-attention": True}}}
    return TestClient(create_app(state))


def test_linear_attention_turns_the_prefix_cache_off(state):
    client = _qwen35_client(state)
    slot = state.manager.slots[0]
    assert slot.saves_state is False
    for _ in range(2):
        r = client.post("/v1/chat/completions", json={
            "messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "Hi"}]})
        assert r.status_code == 200
    assert state.lib.saved_states == {}
    assert all(q.startswith("<|im_start|>system\nS") for q in state.lib.queries)


def test_warmup_is_refused_on_a_linear_attention_slot(state):
    client = _qwen35_client(state)
    r = client.post("/v1/prefix/warmup", json={"system_prompt": "S"})
    assert r.status_code == 422 and "linear-attention" in r.text


def test_a_bundle_without_linear_attention_keeps_saving(state):
    _qwen35_client(state, linear_attention=False)
    assert state.manager.slots[0].saves_state is True


def test_thinking_reply_carries_the_opening_tag(state):
    client = _qwen35_client(state)
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "Hi"}], "enable_thinking": True})
    assert r.json()["choices"][0]["message"]["content"].startswith("<think>\n")
    assert state.lib.queries[-1].endswith("<|im_start|>assistant\n<think>\n")


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("fields", [
    {"response_format": {"type": "json_object"}},
    {"response_format": {"type": "json_schema", "json_schema": {"schema": {"type": "object"}}}},
    {"structured_outputs": {"json_object": True}},
    {"structured_outputs": {"json": {"type": "object"}}},
    {},  # bundle grammar
])
def test_thinking_rejects_json_before_generation(state, stream, fields):
    client = _qwen35_client(state)
    bundle = None if fields else ("json-schema", "bundle.json")
    slot = state.manager.slots[0]
    slot.grammar_support = grammar.GrammarSupport(True, bundle=bundle)
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "Hi"}], "stream": stream,
        "enable_thinking": False, "chat_template_kwargs": {"enable_thinking": True}, **fields})
    assert r.status_code == 400
    assert r.json()["error"]["param"] == "chat_template_kwargs.enable_thinking"
    assert not state.lib.grammar_calls and not state.lib.queries


@pytest.mark.parametrize("kind,override", [
    ("regex", {}), ("ebnf", {}),
    ("json-schema", {"regex": ".*"}), ("json-schema", {"grammar": 'root ::= "hi"'}),
])
def test_thinking_allows_non_json_grammar_including_overrides(state, kind, override):
    client = _qwen35_client(state)
    slot = state.manager.slots[0]
    slot.grammar_support = grammar.GrammarSupport(True, bundle=(kind, "bundle.txt"))
    slot.active_grammar = slot.grammar_support.baseline
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "Hi"}], "enable_thinking": True,
        "structured_outputs": override})
    assert r.status_code == 200
    assert r.json()["choices"][0]["message"]["content"].startswith("<think>\n")


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("thinking,expected", [(True, "<think>\nyes"), (False, "yes")])
def test_choice_constrains_generated_text_after_template_prefix(state, thinking, expected, stream):
    client = _qwen35_client(state)
    state.manager.slots[0].grammar_support = grammar.GrammarSupport(True)
    state.lib.canned_response = "yes"
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "OK?"}], "stream": stream,
        "chat_template_kwargs": {"enable_thinking": thinking},
        "structured_outputs": {"choice": ["yes", "no"]}})
    assert r.status_code == 200, r.text
    if stream:
        chunks = [json.loads(line[6:]) for line in r.iter_lines() if line.startswith("data: {")]
        text = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks if c.get("choices"))
    else:
        text = r.json()["choices"][0]["message"]["content"]
    assert text == expected
    assert state.lib.grammar_calls[0][1:] == ("ebnf", grammar.choice_to_ebnf(["yes", "no"]))


def test_nested_thinking_off_allows_json(state):
    client = _qwen35_client(state)
    state.manager.slots[0].grammar_support = grammar.GrammarSupport(True)
    state.lib.canned_response = '{"a":1}'
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "Hi"}],
        "enable_thinking": True, "chat_template_kwargs": {"enable_thinking": False},
        "response_format": {"type": "json_object"}})
    assert r.status_code == 200
    assert r.json()["choices"][0]["message"]["content"] == state.lib.canned_response


def test_default_reply_is_plain(state):
    client = _qwen35_client(state)
    r = client.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "Hi"}]})
    assert not r.json()["choices"][0]["message"]["content"].startswith("<think>")
    assert state.lib.queries[-1].endswith("<think>\n\n</think>\n\n")


def test_streamed_thinking_reply_starts_with_the_tag(state):
    client = _qwen35_client(state)
    with client.stream("POST", "/v1/chat/completions", json={
            "messages": [{"role": "user", "content": "Hi"}], "stream": True,
            "chat_template_kwargs": {"enable_thinking": True}}) as r:
        chunks = [json.loads(line[6:]) for line in r.iter_lines()
                  if line.startswith("data: ") and line != "data: [DONE]"]
    text = "".join(c["choices"][0]["delta"].get("content") or "" for c in chunks if c.get("choices"))
    assert text.startswith("<think>\n")


@pytest.mark.parametrize("stream", [False, True])
def test_boolean_property_schema_does_not_interrupt_tool_calls(state, stream):
    client = _qwen35_client(state)
    state.lib.canned_response = _CALL
    params = {"type": "object", "properties": {"city": True, "days": {"type": "integer"}}}
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "weather?"}], "stream": stream,
        "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": params}}]})
    assert r.status_code == 200, r.text
    if stream:
        assert r.text.rstrip().endswith("data: [DONE]")
        choices = [json.loads(line[6:])["choices"][0] for line in r.iter_lines()
                   if line.startswith("data: {")]
        assert choices[-1]["finish_reason"] == "tool_calls"
        call, = [tc for c in choices for tc in c["delta"].get("tool_calls", [])]
    else:
        call, = r.json()["choices"][0]["message"]["tool_calls"]
    assert json.loads(call["function"]["arguments"]) == {"city": "007", "days": 3}


@pytest.mark.parametrize("stream", [False, True])
@pytest.mark.parametrize("kind,raw", [
    ("object", '{"city":"Tokyo","city":"Osaka"}'),
    ("object", '{"city":'),
    ("array", "[NaN]"),
    ("number", "1e999"),
])
def test_invalid_xml_json_never_publishes_a_tool_call(state, stream, kind, raw):
    client = _qwen35_client(state)
    text = state.lib.canned_response = _xml(f"<parameter=data>{raw}</parameter>")
    params = {"type": "object", "properties": {"data": {"type": kind}}}
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "weather?"}], "stream": stream,
        "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": params}}]})
    assert r.status_code == 200, r.text
    if stream:
        assert r.text.rstrip().endswith("data: [DONE]")
        choices = [json.loads(line[6:])["choices"][0] for line in r.iter_lines()
                   if line.startswith("data: {")]
        assert choices[-1]["finish_reason"] == "stop"
        parts = [c["delta"] for c in choices]
    else:
        choice, = r.json()["choices"]
        assert choice["finish_reason"] == "stop"
        parts = [choice["message"]]
    assert all(not part.get("tool_calls") for part in parts)
    assert "".join(part.get("content") or "" for part in parts) == text


def test_tool_calls_come_back_typed(state):
    client = _qwen35_client(state)
    state.lib.canned_response = _CALL
    r = client.post("/v1/chat/completions", json={
        "messages": [{"role": "user", "content": "weather?"}], "tools": TOOLS})
    choice = r.json()["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert json.loads(choice["message"]["tool_calls"][0]["function"]["arguments"]) == {"city": "007", "days": 3}
    prompt = state.lib.queries[-1]
    assert prompt.startswith("<|im_start|>system\n# Tools\n\nYou have access to the following functions:")
