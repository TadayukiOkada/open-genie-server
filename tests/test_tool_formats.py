"""The tool dialects: gemma4's own tokens, and that Hermes is untouched.

gemma4 does not speak Hermes. It declares tools with <|tool> ... <tool|>,
calls them with <|tool_call>call:NAME{...}<tool_call|>, and writes values in
its own notation rather than JSON — strings wrapped in <|"|>, keys in dictsort
order. A model answering in its own format was previously parsed by the Hermes
reader, which sees no tags and hands the caller prose.
"""

import json

import pytest

from genie_server import tool_formats
from genie_server.tool_formats import Gemma4ToolFormat as G, HermesToolFormat as H

WEATHER = [{"type": "function", "function": {
    "name": "get_weather",
    "description": "Get the weather",
    "parameters": {"type": "object",
                   "properties": {"city": {"type": "string",
                                           "description": "City name"},
                                  "days": {"type": "integer"}},
                   "required": ["city"]}}}]


# ------------------------------------------------------------------ selection

def test_the_dialect_follows_the_chat_template():
    """Derived rather than matched again, so the two cannot disagree: a
    bundle rendering gemma4 turns also speaks gemma4 tool tokens."""
    assert tool_formats.detect("gemma4") == "gemma4"
    for other in ("chatml", "gemma", "llama3", "llama2"):
        assert tool_formats.detect(other) == "hermes"


def test_an_unknown_dialect_name_falls_back_to_hermes():
    assert tool_formats.get("no-such-format") is H
    assert tool_formats.get("") is H
    assert tool_formats.get("gemma4") is G


# ------------------------------------------------------------- gemma4 output

def test_gemma4_renders_declarations_in_its_own_notation():
    block = G.render_tools_block(WEATHER)
    assert block.startswith("\n<|tool>declaration:get_weather{")
    assert block.rstrip().endswith("<tool|>")
    # Strings are delimited, types are Gemini-flavoured, keys are sorted.
    assert 'description:<|"|>Get the weather<|"|>' in block
    assert 'type:<|"|>STRING<|"|>' in block and 'type:<|"|>OBJECT<|"|>' in block
    assert block.index("city:") < block.index("days:")
    assert "{" in block and '"name"' not in block   # not JSON


@pytest.mark.parametrize("name", ["type", "description", "properties", "required", "nullable"])
def test_gemma4_declares_properties_named_like_schema_keywords(name):
    prop = {"type": "string", "description": "keep this argument"}
    nested = {"type": "object", "properties": {name: prop}}
    params = {"type": "object", "properties": {name: prop, "nested": nested,
              "rows": {"type": "array", "items": nested}}, "required": [name]}
    block = G.render_tools_block([{"function": {"name": "lookup", "parameters": params}}])
    assert block.count(name + ":{description:") == 3
    assert block.count("keep this argument") == 3


@pytest.mark.parametrize("name", ["get-weather", "weather.forecast-v2"])
def test_gemma4_hyphenated_name_round_trips(name):
    text = G.format_tool_call_for_prompt({"function": {"name": name, "arguments": {"days": 2}}})
    content, calls = G.parse_tool_calls(text)
    assert content == ""
    call, = calls
    assert call["function"]["name"] == name
    assert json.loads(call["function"]["arguments"]) == {"days": 2}


@pytest.mark.parametrize("key", ["postal code", "origin:city", "a,b", "city name:ja"])
def test_gemma4_quotes_special_names_in_declarations_and_history(key):
    fn = {"name": "find", "parameters": {"type": "object",
          "properties": {key: {"type": "string"}}, "required": [key]}}
    declaration = G.render_tools_block([{"type": "function", "function": fn}])
    quoted = '<|"|>' + key + '<|"|>'
    assert quoted + ':{type:<|"|>STRING<|"|>}' in declaration
    args = {key: "Tokyo"}
    text = G.format_tool_call_for_prompt({"function": {"name": "find", "arguments": args}})
    assert quoted + ":" in text
    content, calls = G.parse_tool_calls(text)
    assert content == ""
    assert json.loads(calls[0]["function"]["arguments"]) == args


def test_gemma4_still_reads_unquoted_multiword_keys():
    text = '<|tool_call>call:find{postal code:<|"|>007<|"|>, days:3}<tool_call|>'
    content, calls = G.parse_tool_calls(text)
    assert content == ""
    assert json.loads(calls[0]["function"]["arguments"]) == {"postal code": "007", "days": 3}


def test_gemma4_checks_duplicates_across_both_key_spellings():
    text = '<|tool_call>call:f{postal code:1,<|"|>postal code<|"|>:2}<tool_call|>'
    assert G.parse_tool_calls(text) == (text, [])


def test_gemma4_keeps_boolean_subschemas_and_union_types():
    params = {"type": ["object", "null"], "properties": {
        "city": True, "never": False, "days": {"type": ["integer", "null"]},
        "places": {"type": ["array", "null"], "items": {
            "type": ["object", "null"], "properties": {"city": True}}},
        "nested": {"type": ["object", "null"], "properties": {"city": True}},
    }, "required": ["city"]}
    block = G.render_tools_block([{"function": {"name": "find", "parameters": params}}])
    assert block.count("city:true") == 3
    assert "never:false" in block
    assert 'type:[<|"|>INTEGER<|"|>,<|"|>NULL<|"|>]' in block
    assert block.count('type:[<|"|>OBJECT<|"|>,<|"|>NULL<|"|>]') == 3
    assert 'type:[<|"|>ARRAY<|"|>,<|"|>NULL<|"|>]' in block


def test_gemma4_declares_nothing_for_an_empty_tool_list():
    assert G.render_tools_block([]) == ""


def test_gemma4_parses_a_call_into_the_openai_shape():
    text = ('Sure.<|tool_call>call:get_weather'
            '{city:<|"|>Tokyo<|"|>,days:3}<tool_call|>')
    content, calls = G.parse_tool_calls(text)

    assert content == "Sure."
    assert len(calls) == 1
    assert calls[0]["type"] == "function"
    assert calls[0]["function"]["name"] == "get_weather"
    assert json.loads(calls[0]["function"]["arguments"]) == {"city": "Tokyo", "days": 3}


def test_gemma4_parses_nested_and_typed_values():
    text = ('<|tool_call>call:f{s:<|"|>a,b{c}<|"|>,n:1.5,t:true,z:null,'
            'l:[1,2],d:{k:<|"|>v<|"|>}}<tool_call|>')
    _content, calls = G.parse_tool_calls(text)
    args = json.loads(calls[0]["function"]["arguments"])
    # The comma and braces inside the delimited string must not split it.
    assert args == {"s": "a,b{c}", "n": 1.5, "t": True, "z": None,
                    "l": [1, 2], "d": {"k": "v"}}


def test_an_unterminated_call_stays_text_by_default():
    """Observed on the board: gemma4-e2b writes the call and emits EOS without
    <tool_call|>. It is recoverable — the body is complete — but a model that
    will not close its own call has a defect of the same kind as one that
    mangles the opening marker, and BFCL counts both as failures. Repairing it
    by default would make the bundle score better here than through
    /v1/completions, which has no recovery to apply."""
    text = '<|tool_call>call:get_weather{city:<|"|>Tokyo<|"|>}'
    content, calls = G.parse_tool_calls(text)
    assert calls == []
    assert content == text


def test_an_unterminated_call_is_recovered_with_recovery_on():
    """TOOL_CALL_RECOVERY is the switch for exactly this: repair the call so
    the application works despite the bundle, knowing what it conceals."""
    text = '<|tool_call>call:get_weather{city:<|"|>Tokyo<|"|>}'
    content, calls = G.parse_tool_calls(text, {"get_weather"})
    assert content == ""
    assert json.loads(calls[0]["function"]["arguments"]) == {"city": "Tokyo"}


def test_a_terminated_call_needs_no_recovery():
    """The well-formed case is not gated — nothing is being repaired."""
    text = '<|tool_call>call:get_weather{city:<|"|>Tokyo<|"|>}<tool_call|>'
    _content, calls = G.parse_tool_calls(text)
    assert calls[0]["function"]["name"] == "get_weather"


def test_gemma4_leaves_a_call_cut_off_mid_body_as_text():
    """The other half of that rule: a body that never closes is a generation
    truncated by max_tokens, and guessing at it would invent arguments."""
    text = 'ok <|tool_call>call:get_weather{city:<|"|>Tok'
    content, calls = G.parse_tool_calls(text)
    assert calls == [] and content == text.strip()


def test_gemma4_parses_two_calls_in_one_reply():
    text = ('<|tool_call>call:a{x:1}<tool_call|> and '
            '<|tool_call>call:b{y:<|"|>z<|"|>}<tool_call|>')
    content, calls = G.parse_tool_calls(text)
    assert [c["function"]["name"] for c in calls] == ["a", "b"]
    assert content == "and"


def test_gemma4_leaves_a_reply_with_no_call_alone():
    content, calls = G.parse_tool_calls("The weather in Tokyo is fine.")
    assert calls == [] and content == "The weather in Tokyo is fine."


def test_gemma4_round_trips_a_call_back_into_the_prompt():
    """A client sends the assistant turn back for the follow-up; it has to go
    out the way the model wrote it, not as Hermes JSON."""
    _content, calls = G.parse_tool_calls(
        '<|tool_call>call:get_weather{city:<|"|>Tokyo<|"|>}<tool_call|>')
    rendered = G.format_tool_call_for_prompt(calls[0])
    assert rendered == '<|tool_call>call:get_weather{city:<|"|>Tokyo<|"|>}<tool_call|>'
    # ...and reparsing it gives the same arguments back.
    assert json.loads(G.parse_tool_calls(rendered)[1][0]["function"]["arguments"]) \
        == {"city": "Tokyo"}


# ---------------------------------------------------------------- streaming

def test_gemma4_streaming_holds_everything_until_the_end():
    """The buffering filter: no text mid-stream, correct content and calls at
    finalize(). Worse than the Hermes filter, and the same result."""
    f = G.stream_filter()
    text = 'Sure.<|tool_call>call:get_weather{city:<|"|>Tokyo<|"|>}<tool_call|>'
    emitted = "".join(f.feed(text[i:i + 3]) for i in range(0, len(text), 3))

    assert emitted == ""
    content, calls = f.finalize()
    assert content == "Sure."
    assert calls[0]["function"]["name"] == "get_weather"


def test_gemma4_streaming_never_leaks_the_markers():
    """The failure this replaces: raw tokens arriving as assistant content."""
    f = G.stream_filter()
    text = 'x<|tool_call>call:f{a:1}<tool_call|>'
    emitted = "".join(f.feed(c) for c in text)
    content, _calls = f.finalize()
    assert "<|tool_call>" not in emitted + content


# ------------------------------------------------------------------- hermes

@pytest.mark.parametrize("dialect,raw", [
    (G, '<|tool_call>call:f{city}<tool_call|>'),
    (G, '<|tool_call>call:f{days:NaN}<tool_call|>'),
    (G, '<|tool_call>call:f{days:1e999}<tool_call|>'),
    (H, '<tool_call>{"name":"f"}</tool_call>'),
    (H, '<tool_call>{"name":"f","arguments":{"days":Infinity}}</tool_call>'),
    (G, '<|tool_call>call:f{city:}<tool_call|>'),
    (G, '<|tool_call>call:f{city:1,city:2}<tool_call|>'),
    (G, '<|tool_call>call:f{city:1,city:true}<tool_call|>'),
    (G, '<|tool_call>call:f{opts:{x:1,x:2}}<tool_call|>'),
    (G, '<|tool_call>call:f{opts:[1,,2]}<tool_call|>'),
    (G, '<|tool_call>call:f{opts:[1,2}}<tool_call|>'),
    (G, '<|tool_call>call:f{days:1 days:2}<tool_call|>'),
    (H, '<tool_call>{"name":null,"arguments":{}}</tool_call>'),
    (H, '<tool_call>{"name":"","arguments":{}}</tool_call>'),
    (H, '<tool_call>{"name":"f","name":"g","arguments":{}}</tool_call>'),
    (H, '<tool_call>{"name":"f","arguments":{"x":1,"x":2}}</tool_call>'),
    (H, '<tool_call>{"name":"f","arguments":{"x":[1],"x":[true]}}</tool_call>'),
    (H, '<tool_call>{"name":"f","arguments":{"opts":[{"x":1,"x":2}]}}</tool_call>'),
    (H, '<tool_call>{"name":"f","arguments":null}</tool_call>'),
    (H, '<tool_call>{"name":"f","arguments":"not JSON"}</tool_call>'),
    (H, '<tool_call>{"name":"f","arguments":"{\\"x\\":1,\\"x\\":2}"}</tool_call>'),
])
def test_invalid_call_stays_in_place_in_both_modes(dialect, raw):
    text = "before " + raw + " after"
    assert dialect.parse_tool_calls(text) == (text, [])
    stream = dialect.stream_filter()
    emitted = "".join(stream.feed(char) for char in text)
    tail, calls = stream.finalize()
    assert (emitted + tail, calls) == (text, [])


@pytest.mark.parametrize("dialect,bad,good", [
    (G, '<|tool_call>call:f{x:1,x:2}<tool_call|>',
     '<|tool_call>call:f{x:1,x:1,s:<|"|><|"|>}<tool_call|>'),
    (H, '<tool_call>{"name":"f","arguments":{"x":1,"x":2}}</tool_call>',
     '<tool_call>{"name":"f","arguments":{"x":1,"x":1,"s":""}}</tool_call>'),
])
def test_identical_duplicates_and_empty_strings_are_valid(dialect, bad, good):
    text = bad + good
    content, calls = dialect.parse_tool_calls(text)
    assert content == bad
    call, = calls
    assert json.loads(call["function"]["arguments"]) == {"x": 1, "s": ""}


@pytest.mark.parametrize("dialect,raw", [
    (H, '{"name":"f","arguments":{"x":1,"x":2}}'),
    (H, '<tool_call>{"name":"f","arguments":{"x":1,"x":2}}'),
    (H, '{"name":[],"arguments":{}}'),
    (G, '<|tool_call>call:f{x:1,x:2}'),
])
def test_marker_recovery_does_not_repair_bad_arguments(dialect, raw):
    assert dialect.parse_tool_calls(raw, {"f"}) == (raw, [])


def test_hermes_recovery_keeps_invalid_tagged_text_before_later_prose():
    raw = '<tool_call>{"name":"f","arguments":{"x":1,"x":2}}</tool_call>\nsome prose here'
    stream = H.stream_filter({"f"})
    emitted = "".join(stream.feed(c) for c in raw)
    tail, calls = stream.finalize()
    assert (emitted + tail, calls) == (raw, [])


def test_gemma4_distinguishes_quoted_text_from_argument_keys():
    args = {"s": 'x, next: "Paris" {a:b}\n東京', "nested": [{"a:b": False}], "empty": {}}
    text = G.format_tool_call_for_prompt({"function": {"name": "a-b", "arguments": args}})
    content, calls = G.parse_tool_calls(text)
    assert content == ""
    assert json.loads(calls[0]["function"]["arguments"]) == args


def test_hermes_accepts_a_json_encoded_argument_object():
    raw = '<tool_call>{"name":"f","arguments":"{\\"x\\":1}"}</tool_call>'
    content, calls = H.parse_tool_calls(raw)
    assert content == ""
    assert json.loads(calls[0]["function"]["arguments"]) == {"x": 1}


@pytest.mark.parametrize("known", [None, {"f"}])
@pytest.mark.parametrize("encoded", [False, True])
def test_hermes_ignores_tags_inside_json_strings(known, encoded):
    args = {"text": '東京 \\" </tool_call> <tool_call> </tool_call>',
            "nested": [{"</tool_call>": "trailing backslash\\"}]}
    payload = {"name": "f", "arguments": json.dumps(args) if encoded else args}
    raw = "<tool_call>" + json.dumps(payload, ensure_ascii=False) + "</tool_call>"
    content, calls = H.parse_tool_calls(raw, known)
    assert content == ""
    call, = calls
    assert json.loads(call["function"]["arguments"]) == args
    # Split escapes, quotes and tags across token boundaries.
    stream = H.stream_filter(known)
    for char in raw:
        assert stream.feed(char) == ""
    tail, calls = stream.finalize()
    assert tail == ""
    call, = calls
    assert json.loads(call["function"]["arguments"]) == args


@pytest.mark.parametrize("known", [None, {"f"}])
def test_hermes_literal_tags_do_not_mask_a_missing_closer(known):
    args = {"x": "<tool_call> literal </tool_call>"}
    raw = 'before <tool_call>' + json.dumps({"name": "f", "arguments": args})
    stream = H.stream_filter(known)
    emitted = stream.feed(raw)
    tail, calls = stream.finalize()
    for content, result in [(emitted + tail, calls), H.parse_tool_calls(raw, known)]:
        if known:
            assert content.strip() == "before"
            call, = result
            assert json.loads(call["function"]["arguments"]) == args
        else:
            assert (content, result) == (raw, [])


@pytest.mark.parametrize("known", [None, {"f"}])
def test_hermes_unclosed_quote_leaves_later_call_intact(known):
    bad = '<tool_call>{"name":"f","arguments":{"x":"broken}}</tool_call>'
    raw = bad + '<tool_call>{"name":"f","arguments":{"x":2}}</tool_call>'
    stream = H.stream_filter(known)
    emitted = "".join(stream.feed(char) for char in raw)
    tail, calls = stream.finalize()
    for content, result in [(emitted + tail, calls), H.parse_tool_calls(raw, known)]:
        assert content == bad
        call, = result
        assert json.loads(call["function"]["arguments"]) == {"x": 2}


def _hermes_call(value):
    return json.dumps({"name": "f", "arguments": {"value": value}})


def _tagged(value):
    return "<tool_call>" + _hermes_call(value) + "</tool_call>"


@pytest.mark.parametrize("known", [None, {"f"}])
@pytest.mark.parametrize("count", [0, 1])
def test_hermes_broken_quote_before_literal_tag(known, count):
    bad = '<tool_call>{"name":"f","arguments":{"x":"broken}}</tool_call>'
    values = ["first"] * count + ['literal </tool_call> here', 'quote " and \\']
    raw = bad + "".join(_tagged(v) for v in values)
    for width in (1, 7, len(raw)):
        stream = H.stream_filter(known)
        emitted = "".join(stream.feed(raw[i:i + width]) for i in range(0, len(raw), width))
        tail, calls = stream.finalize()
        for content, result in [(emitted + tail, calls), H.parse_tool_calls(raw, known)]:
            assert content == bad
            assert [json.loads(c["function"]["arguments"])["value"] for c in result] == values


def test_hermes_missing_closer_does_not_hide_independent_tagged_call():
    bad = "<tool_call>" + _hermes_call("unfinished")
    raw = bad + _tagged("second")
    stream = H.stream_filter()
    emitted = "".join(stream.feed(char) for char in raw)
    tail, calls = stream.finalize()
    for content, result in [(emitted + tail, calls), H.parse_tool_calls(raw)]:
        assert content == bad
        call, = result
        assert json.loads(call["function"]["arguments"]) == {"value": "second"}


@pytest.mark.parametrize("width", [1, 9, 4096])
@pytest.mark.parametrize("recovery", [False, True])
def test_hermes_mixed_markers_preserve_call_order(width, recovery):
    bare = _hermes_call("A")
    broken = "MARKER\n" + _hermes_call("C") + "\nMARKER"
    bad = '<tool_call>{"name":"f","arguments":{"a":1,"a":2}}</tool_call>'
    end = "<tool_call>" + _hermes_call("E")
    raw = "\n".join((bare, _tagged("B"), broken, bad, _tagged("D"), end))
    known = {"f"} if recovery else None
    stream = H.stream_filter(known)
    emitted = "".join(stream.feed(raw[i:i + width]) for i in range(0, len(raw), width))
    tail, calls = stream.finalize()
    expected = list("ABCDE") if recovery else ["B", "D"]
    for content, result in [(emitted + tail, calls), H.parse_tool_calls(raw, known)]:
        assert [json.loads(c["function"]["arguments"])["value"] for c in result] == expected
        assert content.strip() == (bad if recovery else "\n".join((bare, "", broken, bad, "", end)))


@pytest.mark.parametrize("known", [None, {"f"}])
@pytest.mark.parametrize("width", [1, 12, 4096])
def test_hermes_unmarked_literal_opener_before_tagged_call(known, width):
    literal = "literal <tool_call> here"
    bare = _hermes_call(literal)
    raw = bare + "\n" + _tagged("next")
    stream = H.stream_filter(known)
    emitted = "".join(stream.feed(raw[i:i + width]) for i in range(0, len(raw), width))
    tail, calls = stream.finalize()
    for content, result in [(emitted + tail, calls), H.parse_tool_calls(raw, known)]:
        assert content.strip() == ("" if known else bare)
        values = [json.loads(c["function"]["arguments"])["value"] for c in result]
        assert values == ([literal, "next"] if known else ["next"])


@pytest.mark.parametrize("body", [_tagged("x"), _hermes_call("x")])
def test_recovery_keeps_inline_prose_in_both_modes(body):
    text = "We saw" + body + " a rainbow."
    stream = H.stream_filter({"f"})
    emitted = "".join(stream.feed(char) for char in text)
    tail, calls = stream.finalize()
    for content, result in [(emitted + tail, calls), H.parse_tool_calls(text, {"f"})]:
        assert content == "We saw a rainbow."
        assert len(result) == 1


def test_hermes_recovery_releases_one_word_line_before_prose():
    stream = H.stream_filter({"f"})
    assert stream.feed("<think>\n") == ""
    assert stream.feed("Let me check.\n") == "<think>\nLet me check.\n"
    assert stream.feed("MARKER\n" + _hermes_call("A")) == ""
    tail, calls = stream.finalize()
    assert tail == "" and len(calls) == 1


def test_hermes_still_goes_through_tools_py():
    """The seam must not have changed the dialect every other test covers."""
    text = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Tokyo"}}\n</tool_call>'
    content, calls = H.parse_tool_calls(text)
    assert content == "" and calls[0]["function"]["name"] == "get_weather"
    assert "<tools>" in H.render_tools_block(WEATHER)
    assert H.stream_filter(None).__class__.__name__ == "ToolCallStreamFilter"
