"""The tool dialects: gemma4's own tokens, and that Hermes is untouched.

gemma4 does not speak Hermes. It declares tools with <|tool> ... <tool|>,
calls them with <|tool_call>call:NAME{...}<tool_call|>, and writes values in
its own notation rather than JSON — strings wrapped in <|"|>, keys in dictsort
order. A model answering in its own format was previously parsed by the Hermes
reader, which sees no tags and hands the caller prose.
"""

import json
import random
import re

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


@pytest.mark.parametrize("known", [None, {"f", "g"}])
@pytest.mark.parametrize("body", [
    "a:1", "a:[{x:1}", "q:don't", "q:can't", "q:dogs' toys", "q:rock 'n roll",
    'a:<|"|><tool_call|><|tool_call>call:g{x:0}<tool_call|><|"|>',
])
def test_gemma4_resumes_after_an_explicit_end_outside_strings(known, body):
    bad = "<|tool_call>call:f{" + body + "<tool_call|>"
    good = "<|tool_call>call:g{b:2}<tool_call|>"
    raw = bad + " next " + good
    stream = G.stream_filter(known)
    sent = "".join([stream.feed(ch) for ch in raw])
    tail, calls = stream.finalize()
    # The stream has already sent the space before the call.
    assert sent + tail == bad + " next "
    text, parsed = G.parse_tool_calls(raw, known)
    assert text == bad + " next"
    for calls in (calls, parsed):
        call, = calls
        assert call["function"]["name"] == "g"
        assert json.loads(call["function"]["arguments"]) == {"b": 2}


@pytest.mark.parametrize("prefix", ['a:<|"|>example <tool_call|>', "a:1"])
def test_gemma4_does_not_restart_inside_a_truncated_value(prefix):
    raw = "<|tool_call>call:f{" + prefix + "<|tool_call>call:g{b:2}<tool_call|>"
    for known in (None, {"g"}):
        assert G.parse_tool_calls(raw, known) == (raw, [])


@pytest.mark.parametrize("left,right", [
    ('"', '"'), ("'", "'"), ("「", "」"), ("“", "”"), ("「「", "」」"),
    ("'don't read ", "'"), ("‘don’t read ", "’"), ("例'", "'"), ('13½"', '"'),
    ('10",note:"', '"'), ('[13½", "', '"]'), ("don't,note:'", "'"),
    ("10\",note:'12\" display ", "'"), ("10\",note:'dogs' toys ", "'"),
    ('13½", for example ', '"'), ('13½" [first, second] ', '"'),
    ("dogs' toys,note:'", "'"), ("rock 'n roll,note:'", "'"),
    ("see 'first, use: ", "'"), ("See 'Example, label: ", "'"),
    ("'cats' or 'dogs ", "'"), ("‘cats’ or ‘dogs ", "’"),
    ("see 'first, use: }", "'"), ("'dogs' toys and ", "'"),
    ("'cats' or '12 ", "'"), ("'cats' or '", "'"), ("‘cats’ or ‘... ", "’"),
    ("don't,note:['", "']"), ('10",note:["', '"]'),
    ("rock 'n roll,note:see '", "'"), ('10",note:see "', '"'),
    ("see 'first, \"example\" ", "' here"), ('13½"first, use: ', ' hello " here'),
    ('10"', '",b:1'),
    ('10"', '",note:<|"|><|tool_call>call:example{x:1}<tool_call|><|"|>'),
    ('10"', '",note:"<|tool_call>call:example{x:1}<tool_call|>"'),
    ('10"', '",note:[<|"|><|tool_call>call:example{x:1}<tool_call|><|"|>]'),
    ('[10"', '",<|"|><|tool_call>call:example{x:1}<tool_call|><|"|>]'),
    ('[10"', '",1,"<|tool_call>call:example{x:1}<tool_call|>"]'),
    ('10"', '",<|"|>key<|"|>:「<|tool_call>call:example{x:1}<tool_call|>」'),
    ('10"', ' 12",note:<|"|>Try. <|tool_call>call:example{x:1}<tool_call|><|"|>'),
    ('[10"', ' 12",1,"<|tool_call>call:example{x:1}<tool_call|>"]'),
    ("rock 'n roll,note:「", "」"), ("can\\'t,note:'", "'"),
    ('10",note:"from a 12\\" display: ', '"'),
    ('"literal \\"', '"'), ('"text } ', '"'),
])
def test_gemma4_ordinary_quotes_do_not_protect_an_end_marker(left, right):
    """Only <|"|> delimits a string. Guessing at other quotes hid valid calls
    after an inch mark or an apostrophe."""
    start = "<|tool_call>call:f{a:" + left + "<tool_call|>"
    end = right + "}<tool_call|>"
    example = "<|tool_call>call:example{x:1}<tool_call|>"
    good = "<|tool_call>call:g{x:2}<tool_call|>"
    for known in (None, {"example", "g"}):
        for suffix in ("", good):
            raw = start + example + end + suffix
            # Some of these repeat the example in a native string after it.
            kept = end.replace(example, "")
            names = ["example"] * (1 + end.count(example)) + (["g"] if suffix else [])
            reader = G.stream_filter(known)
            sent = "".join([reader.feed(c) for c in raw])
            tail, calls = reader.finalize()
            for body, result in ((sent + tail, calls), G.parse_tool_calls(raw, known)):
                assert body == start + kept
                assert [c["function"]["name"] for c in result] == names


@pytest.mark.parametrize("arg,phrase", [
    ("don't stop", "'g'"), ('10"', '"g"'), ("dogs' toys", "'g'"), ("rock 'n roll", "'g'"),
    ('10"', '10", done'), ('10",unit:1', '10", done'),
    ("don't stop", "5', done"), ("don't stop,unit:1", "5', done"),
    ('10"', '10", "then"'), ('10",unit:1', '10", note: 1'),
])
@pytest.mark.parametrize("end", ["}", ""])
def test_gemma4_punctuation_does_not_pair_with_later_prose(arg, phrase, end):
    bad = "<|tool_call>call:f{q:" + arg + end + "<tool_call|>"
    prose = " Trying " + phrase + " next."
    good = "<|tool_call>call:g{x:2}<tool_call|>"
    for raw in (bad + prose + good, bad + good + prose, bad + good + "(" + phrase + ")"):
        for known in (None, {"f", "g"}):
            reader = G.stream_filter(known)
            sent = reader.feed(raw)
            tail, calls = reader.finalize()
            for text, calls in ((sent + tail, calls), G.parse_tool_calls(raw, known)):
                assert text == raw.replace(good, "")
                call, = calls
                assert call["function"]["name"] == "g"
                assert json.loads(call["function"]["arguments"]) == {"x": 2}


@pytest.mark.parametrize("phrase", [
    '10", "then" ', '10", note: 1. ', '10", or 12", done. ', '10",', '10", unit: 1',
])
@pytest.mark.parametrize("more", [True, False])
def test_gemma4_punctuation_does_not_pair_across_valid_calls(phrase, more):
    bad = '<|tool_call>call:f{q:10",unit:1}<tool_call|>'
    first = "<|tool_call>call:g{x:2}<tool_call|>"
    last = "<|tool_call>call:h{x:3}<tool_call|>" if more else ""
    raw = bad + first + phrase + last
    for known in (None, {"f", "g", "h"}):
        reader = G.stream_filter(known)
        sent = "".join([reader.feed(c) for c in raw])
        tail, calls = reader.finalize()
        assert sent + tail == bad + phrase
        text, parsed = G.parse_tool_calls(raw, known)
        assert text == (bad + phrase).strip()
        for calls in (calls, parsed):
            assert [call["function"]["name"] for call in calls] == (["g", "h"] if more else ["g"])


@pytest.mark.parametrize("tail", [',', ',unit:1', ',note:<|"|>unfinished'])
def test_gemma4_reads_a_call_between_inch_marks(tail):
    start, end = '<|tool_call>call:f{q:10"<tool_call|>', ' 12"' + tail
    raw = start + "<|tool_call>call:example{x:1}<tool_call|>" + end
    for known in (None, {"f", "example"}):
        reader = G.stream_filter(known)
        sent = "".join([reader.feed(c) for c in raw])
        rest, calls = reader.finalize()
        for body, result in ((sent + rest, calls), G.parse_tool_calls(raw, known)):
            assert body == start + end
            assert [c["function"]["name"] for c in result] == ["example"]


@pytest.mark.parametrize("value", ['10"', '13½"', "dogs' toys", "rock 'n roll", '"abc'])
@pytest.mark.parametrize("arg", [1, "cats' toys"])
def test_gemma4_keeps_a_call_after_an_invalid_argument(value, arg):
    bad = "<|tool_call>call:f{title:" + value + "}<tool_call|>"
    good = G.format_tool_call_for_prompt({"function": {"name": "g", "arguments": {"n": arg}}})
    for known in (None, {"f", "g"}):
        for suffix in ("", bad):
            raw = bad + good + suffix
            reader = G.stream_filter(known)
            sent = "".join([reader.feed(c) for c in raw])
            tail, calls = reader.finalize()
            for body, calls in ((sent + tail, calls), G.parse_tool_calls(raw, known)):
                assert body == bad + suffix
                call, = calls
                assert call["function"]["name"] == "g"
                assert json.loads(call["function"]["arguments"]) == {"n": arg}


@pytest.mark.parametrize("args", ["a:{}", "a:[{b:1}]", 'a:<|"|>}<|"|>'])
def test_gemma4_does_not_pair_apostrophes_across_calls(args):
    bad = "<|tool_call>call:f{q:dogs' toys}<tool_call|>"
    good = "<|tool_call>call:g{" + args + ",users' count:1}<tool_call|>"
    for known in (None, {"f", "g"}):
        reader = G.stream_filter(known)
        sent = reader.feed(bad + good)
        tail, calls = reader.finalize()
        for body, calls in ((sent + tail, calls), G.parse_tool_calls(bad + good, known)):
            assert body == bad
            call, = calls
            assert call["function"]["name"] == "g"
            assert json.loads(call["function"]["arguments"])["users' count"] == 1


@pytest.mark.parametrize("key", ["users' count", "people's count", "rock 'n roll"])
def test_gemma4_reads_apostrophes_in_a_bare_key(key):
    raw = "<|tool_call>call:f{" + key + ":1}"
    for known, end in [(None, "<tool_call|>"), ({"f"}, "")]:
        body, calls = G.parse_tool_calls(raw + end, known)
        assert body == ""
        call, = calls
        assert json.loads(call["function"]["arguments"]) == {key: 1}


@pytest.mark.parametrize("prefix,native", [
    ('<|"|>text }', True), ('"text } ', False), ('"text ', False),
])
def test_gemma4_keeps_examples_in_an_unfinished_native_string(prefix, native):
    bad = "<|tool_call>call:f{a:" + prefix + "<tool_call|>"
    raw = bad + "<|tool_call>call:g{x:1}<tool_call|>"
    for known in (None, {"g"}):
        text, calls = G.parse_tool_calls(raw, known)
        assert text == (raw if native else bad)
        assert [c["function"]["name"] for c in calls] == ([] if native else ["g"])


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

def test_gemma4_streaming_sends_leading_prose_at_once():
    """Prose goes out as it arrives. Only the call waits for finalize()."""
    f = G.stream_filter()
    text = 'Sure.<|tool_call>call:get_weather{city:<|"|>Tokyo<|"|>}<tool_call|>'
    emitted = [f.feed(text[i:i + 3]) for i in range(0, len(text), 3)]

    assert emitted[:2] == ["Sur", "e."] and not any(emitted[2:])
    content, calls = f.finalize()
    assert content == ""
    assert calls[0]["function"]["name"] == "get_weather"


def test_gemma4_streaming_never_leaks_the_markers():
    """The failure this replaces: raw tokens arriving as assistant content."""
    f = G.stream_filter()
    text = 'x<|tool_call>call:f{a:1}<tool_call|>'
    emitted = "".join(f.feed(c) for c in text)
    content, calls = f.finalize()
    assert (emitted, content) == ("x", "")
    assert [c["function"]["name"] for c in calls] == ["f"]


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


def _flat(raw, calls):
    """Reference reading of a reply that contains these complete calls.

    Reasoning runs from <think> to the first </think>, whatever surrounds the
    tags. A call outside it is taken out. Returns the text and the indices.
    """
    text, found, pos = "", [], 0
    while pos < len(raw):
        end = pos + 1
        if raw.startswith("<think>", pos):
            close = raw.find("</think>", pos)
            end = len(raw) if close == -1 else close + len("</think>")
        elif called := [i for i, call in enumerate(calls) if raw.startswith(call, pos)]:
            found += called
            pos += len(calls[called[0]])
            continue
        text += raw[pos:end]
        pos = end
    return text, found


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


@pytest.mark.parametrize("known", [None, {"f"}])
@pytest.mark.parametrize("width", [1, 6, 4096])
def test_thought_boundaries_keep_tagged_and_bare_examples_as_text(known, width):
    thought = "<think>" + _tagged("example") + "\n" + _hermes_call("bare") + "</think>"
    text = "Start " + thought + " then " + _tagged("literal <think>") + thought + " end"
    expected = "Start " + thought + " then " + thought + " end"
    stream = H.stream_filter(known)
    out = "".join(stream.feed(text[i:i + width]) for i in range(0, len(text), width))
    tail, calls = stream.finalize()
    for content, result in [(out + tail, calls), H.parse_tool_calls(text, known)]:
        assert content == expected
        call, = result
        assert json.loads(call["function"]["arguments"]) == {"value": "literal <think>"}


@pytest.mark.parametrize("known", [None, {"f"}])
def test_thought_unclosed_keeps_example_even_with_marker_recovery(known):
    reply = "<think>\nExample:\n" + _tagged("example") + "\n" + _hermes_call("bare")
    stream = H.stream_filter(known)
    out = "".join(stream.feed(c) for c in reply)
    tail, calls = stream.finalize()
    assert (out + tail, calls) == H.parse_tool_calls(reply, known) == (reply, [])


@pytest.mark.parametrize("other", [
    '{"forecast":"cloudy"}', '[1,2]', '"rain"', '42', 'false', 'null',
    '{"name":"other","arguments":{}}', '{"name":"f","arguments":{"x":1,"x":2}}',
])
@pytest.mark.parametrize("first", [True, False])
def test_marker_recovery_preserves_neighboring_json(other, first):
    bare = '{"name":"f","arguments":{"x":1}}'
    raw = "\n".join((other, bare) if first else (bare, other))
    stream = H.stream_filter({"f"})
    out = "".join(stream.feed(c) for c in raw)
    tail, calls = stream.finalize()
    for content, result in [(out + tail, calls), H.parse_tool_calls(raw, {"f"})]:
        assert content.strip() == other
        call, = result
        assert json.loads(call["function"]["arguments"]) == {"x": 1}


@pytest.mark.parametrize("closing,expected", [("", "MARKER\n"), ("\nMARKER", "")])
def test_hermes_recovery_releases_one_word_line_before_prose(closing, expected):
    stream = H.stream_filter({"f"})
    assert stream.feed("Checking\n") == ""
    assert stream.feed("Let me check.\n") == "Checking\nLet me check.\n"
    assert stream.feed("MARKER\n" + _hermes_call("A")) == ""
    assert stream.feed(closing) == ""
    tail, calls = stream.finalize()
    assert tail == expected and len(calls) == 1


@pytest.mark.parametrize("dialect", ["hermes", "qwen3_xml"])
@pytest.mark.parametrize("known", [None, {"f"}])
@pytest.mark.parametrize("case", [
    "json-open", "array-open", "json-close",
    "missing-closer", "incomplete-with-literal", "intervening-json",
])
def test_thought_delimiters_in_json_and_after_incomplete_calls(dialect, known, case):
    fmt = tool_formats.get(dialect)

    def call(value):
        return fmt.format_tool_call_for_prompt(
            {"function": {"name": "f", "arguments": {"value": value}}})

    if case == "json-open":
        prefix = json.dumps({"example": ['a "quote" and \\<think>']})
    elif case == "array-open":
        prefix = json.dumps(['an escaped " before <think>'])
    elif case == "json-close":
        # JSON in reasoning doesn't make a closing tag literal.
        example = json.dumps({"example": 'an escaped " and \\</think>'})
        prefix = "<think>" + example + "</think>"
        example = "<think>" + example + call("example") + "</think>"
    else:
        value = "literal <think>" if case == "incomplete-with-literal" else "broken"
        prefix = call(value).removesuffix("</tool_call>") + "\n0 < 1"
        if case == "missing-closer":
            prefix += "\n<think>" + call("one") + call("two") + "</think>"
        elif case == "intervening-json":
            prefix += '\n{"example":"<think>"}'
    text = (example if case == "json-close" else prefix) + call("answer")
    # Nor does JSON in prose, but a Hermes block has not ended yet.
    opened = case in ("json-open", "array-open") or (
        case == "intervening-json" and dialect == "qwen3_xml")
    expected = ["example", "answer"] if case == "json-close" else [] if opened else ["answer"]
    for width in (1, 7, len(text)):
        stream = fmt.stream_filter(known)
        out = "".join(stream.feed(text[i:i + width]) for i in range(0, len(text), width))
        tail, calls = stream.finalize()
        for content, result in [(out + tail, calls), fmt.parse_tool_calls(text, known)]:
            assert content == (text if opened else prefix)
            assert [json.loads(c["function"]["arguments"])["value"] for c in result] == expected


@pytest.mark.parametrize("dialect", ["hermes", "qwen3_xml"])
@pytest.mark.parametrize("known", [None, {"lookup"}])
@pytest.mark.parametrize("caption", [
    '[10" tablet]', '{10" tablet}', '[note: 10" tablet]', '{"code":"unfinished}',
    '"literal <think> here"', '"literal </think> here"',
    r'Regex "\d+" and "literal <think>".', '"first\nsecond" and "literal <think>".',
    '13½" screen and "literal <think>".', '13¼" screen and "literal <think>".',
    '一"literal <think>"', '①"開始は <think> です"', '❶"開始は <think> です"',
    '"first\n<think>\nlast"', '"first\n<think>\n"と書く',
    '"<think>"と書く', '「<think>」の説明', '『<think>』の説明', '“<think>”の説明',
    '"label""開始は <think> です"', '「題」"開始は <think> です"',
    '‘don’t write <think> here’', '‘this tag <think> ends’と書く',
    '例："開始は <think> です"', '（"ここで <think> 開始"）', '語句"literal <think>"',
    '"文字列 <think> の例"と書く', '「文字列 <think> の例」と書く', '「未完の文',
    '["a \\"quoted\\" <think>"]', '{"code":"</think>"}',
])
def test_thought_and_call_boundaries_in_prose(dialect, known, caption):
    fmt = tool_formats.get(dialect)

    def call(city):
        return fmt.format_tool_call_for_prompt(
            {"function": {"name": "lookup", "arguments": {"city": city}}})

    example, real = call("Tokyo"), call("Paris")
    thought = "<think>\n" + example + "\n</think>"
    for body, suffix in [
        (caption + " " + thought + " Done.", ""),
        (caption, real),
        ("<think>" + caption + "</think>", real),
        (caption + " " + thought, real),
    ]:
        raw = body + suffix
        expected, found = _flat(raw, [example, real])
        cities = [["Tokyo", "Paris"][i] for i in found]
        if "<think>" not in caption:
            assert (expected, cities) == (body, ["Paris"] if suffix else [])
        stream = fmt.stream_filter(known)
        emitted = "".join(stream.feed(c) for c in raw)
        tail, calls = stream.finalize()
        for text, result in [(emitted + tail, calls), fmt.parse_tool_calls(raw, known)]:
            assert text == expected
            assert [json.loads(c["function"]["arguments"])["city"] for c in result] == cities


@pytest.mark.parametrize("dialect", ["hermes", "qwen3_xml"])
@pytest.mark.parametrize("known", [None, {"lookup"}])
@pytest.mark.parametrize("value", [
    '{"note":"</think>",}', '{"note":"</think>"', '<think>nested</think>',
    r'Regex "\d+" and "</think>" are literal.', '"first\nsecond" and "</think>" are literal.',
    '13½" screen and "</think>" are literal.', '‘90s </think> example’',
    '①"終了は </think> です"', '²"終了は </think> です"', '"first\n</think>\n"と書く',
    '"first\n</think>\n" and "second"', '"Use <tool_call>\n</think>"',
    '"first\n</think>\nlast" and 10" tablet', '"first\n</think>\nlast", "2"',
    '"first\n</think>\nlast" and "second\nthird"',
    '"first\n</think>\nlast" and "second <tool_call> text"',
    '"first\n</think>\n12"と書く', '"first\n</think>\n" then 10" tablet',
    '"first\n</think>\n12" and "next"', '"first\n</think>\nStep 2" と続く',
    '"first\n</think>\nlast" works.\nSet width="10".',
    '"最初\n</think>\n最後"と書く。\n年は"2024"です。',
    '"first\n</think>\nlast" works.\nUse \'"\' here.',
    '"最初\n</think>\n最後"と書く。\n正解は「"」です。',
    '"first\n</think>\nlast"\n正解は「"」です。',
    '"first\n</think>\nlast"\nNote "again',
    '"最初\n</think>\n最後"と書く。\n年は"令和"です。',
    '"最初\n</think>\n最後"と書く。\n10" wide',
    '"first\n</think>\nlast" and "..."',
    '"first\n</think>\nlast" and " OK"',
    '"first\n</think>\nlast"\nUse «"» here.',
    '"first\r\n</think>\r\nlast"\r\nSet width="10".',
    '"最初\n</think>\n最後"と書く。\n値は"A"と"B"です。',
    '"最初\n</think>\n最後"と書く。\n値は"..."です。',
    '"最初\n</think>\n最後"と書く。\n年は"平成 5"です。',
    '‘90s </think>\nexamples’', '‘90s </think> examples’ are fine', '"first\n</think>\nlast"',
    '‘90s </think> examples’, more', '‘90s music.\n</think>\nexamples’.',
    'Say "</think>" later.', 'Use `</think>` in text.',
    '"</think>"と書く', '「</think>」と書く', '『</think>』と書く', '“</think>”と書く',
    '"label""終了は </think> です"', '「題」"終了は </think> です"',
    '‘don’t write </think> here’', '‘this tag </think> ends’と書く',
    '例："終了タグは </think> です"', '（"ここで </think> 終了"）', '答えは"end </think>"',
    '"文字列 </think> の例"と書く', '「文字列 </think> の例」と書く',
])
def test_first_closing_tag_ends_reasoning_even_in_quotes(dialect, known, value):
    fmt = tool_formats.get(dialect)
    example = fmt.format_tool_call_for_prompt(
        {"function": {"name": "lookup", "arguments": {"city": "Tokyo"}}})
    # Each value contains </think>, so the example after it is a call.
    raw = "<think>" + value + "\n" + example + "</think>" + example.replace("Tokyo", "Paris")
    stream = fmt.stream_filter(known)
    out = "".join(stream.feed(c) for c in raw)
    tail, calls = stream.finalize()
    for content, result in [(out + tail, calls), fmt.parse_tool_calls(raw, known)]:
        assert content == "<think>" + value + "\n</think>"
        assert [json.loads(c["function"]["arguments"])["city"] for c in result] == ["Tokyo", "Paris"]


@pytest.mark.parametrize("dialect", ["hermes", "qwen3_xml"])
@pytest.mark.parametrize("known", [None, {"f"}])
@pytest.mark.parametrize("unfinished", [
    '{"bad":"unfinished}', '<tool_call>{"name":"f","arguments":{"x":"broken}}</tool_call>',
    'Unfinished "word',
    'User wants a "27" monitor".',
])
@pytest.mark.parametrize("phrase", [
    '"OK"', '"例"', '答えは"東京"です', '("Paris")', '"</think>"',
    'quote "東京" plus 10" tablet', '10" or "Paris"', '"a \\"quoted\\" value"',
    'Searching for a "27" monitor".', '"First line\nSecond line"',
    '"The opening tag <tool_call> is literal"', '"The closing tag </tool_call> is literal"',
    '"<tool_call>"', '"</tool_call>"', '"..."', '" OK"', '"。"', '","',
    '答えは"..."', '答えは" OK"', '答えは"27"', '答えは"東京\n大阪"です',
    '"使用例 <tool_call> です"', '"試しに </tool_call>"', '"one\ntwo\nthree"',
    '"Use { braces }"', '"Use <function= to explain syntax"', '"one\n\ntwo"',
    '"first\n</think>\nlast"', '答えは"..." と 10" tablet',
    '10"', '10".', '10", then 20".', '10"でした',
    'Say "OK".\nStrip \'"\' first.', 'Say "OK".\nNote "again',
    '"OK"\n正解は「"」です。', '"OK"\nUse \'"\' here.',
    '"first\nsecond" plus 10" tablet', '"first\n12" and "x"',
    '"first\nsecond" and "another\nspan"', '" OK\nHi"',
    '"first\nsecond " today', '"first\n"と書く',
    '答えは"東京"です and 10" wide', '"first\n" and "again"',
    '"first\nsecond" then use \'"\' here.',
])
def test_unfinished_line_does_not_borrow_quotes_across_reasoning(dialect, known, unfinished, phrase):
    fmt = tool_formats.get(dialect)
    example = fmt.format_tool_call_for_prompt(
        {"function": {"name": "f", "arguments": {"x": "Tokyo"}}})
    real = example.replace("Tokyo", "Paris")
    for body in (unfinished + '\n<think>\n' + phrase + '\n' + example + '\n</think>',
                 '<think>\n' + unfinished + '\n</think>\n' + phrase):
        raw = body + real
        expected, found = _flat(raw, [example, real])
        if "</think>" not in phrase:
            assert (expected, found) == (body, [1])
        stream = fmt.stream_filter(known)
        sent = "".join(stream.feed(ch) for ch in raw)
        tail, calls = stream.finalize()
        for text, result in [(sent + tail, calls), fmt.parse_tool_calls(raw, known)]:
            assert text == expected
            assert [json.loads(c["function"]["arguments"])["x"] for c in result] == [
                ["Tokyo", "Paris"][i] for i in found]


@pytest.mark.parametrize("dialect", ["hermes", "qwen3_xml"])
@pytest.mark.parametrize("known", [None, {"f"}])
@pytest.mark.parametrize("value", ['say "hi"', ["Paris"], "plain"])
def test_unfinished_prose_does_not_borrow_quotes_from_call_arguments(dialect, known, value):
    fmt = tool_formats.get(dialect)
    call = fmt.format_tool_call_for_prompt({"function": {"name": "f", "arguments": {"x": value}}})
    for prefix in ('Unfinished "word\n', '手順3"検索"を実行\n'):
        raw = prefix + call
        stream = fmt.stream_filter(known)
        sent = "".join(stream.feed(ch) for ch in raw)
        tail, calls = stream.finalize()
        for text, result in [(sent + tail, calls), fmt.parse_tool_calls(raw, known)]:
            assert text.strip() == prefix.strip()
            item, = result
            assert json.loads(item["function"]["arguments"]) == {"x": value}


@pytest.mark.parametrize("dialect", ["hermes", "qwen3_xml"])
@pytest.mark.parametrize("known", [None, {"f"}])
@pytest.mark.parametrize("body", [
    '<think>\n"first\n</think>\n12"\n',
    '<think>\n  "first\n</think>\nStep 2" then ',
    'Note "unfinished\n<think>\n10"\n',
    'One more note "unfinished\n<think>\n10"\n',
    'One more note\r"unfinished\n<think>\n10"\n',
    '<think>\r\n  "first\r\n</think>\r\n12"\r\n',
    '<think>previous</think>"unfinished\n<think>\n10"\n',
    '<think>\n"最初\n</think>\n最後"と書く。\n年は"平成 5"です。\n',
    '<think>\n"first\n</think>\nlast" works.\n値は"A"と"B"です。\n',
    '<think>\n"first\n</think>\nlast" works.\nSet width="10".\n',
])
def test_truncated_thought_does_not_expose_a_call_after_a_quote(dialect, known, body):
    fmt = tool_formats.get(dialect)
    call = fmt.format_tool_call_for_prompt({"function": {"name": "f", "arguments": {}}})
    raw = body + call
    text, found = _flat(raw, [call])
    # Quotes don't matter. The reasoning is truncated if nothing closes it.
    assert (text, found) == ((raw, []) if body.rfind("<think>") > body.rfind("</think>")
                             else (body, [0]))
    content, calls = fmt.parse_tool_calls(raw, known)
    assert (content, len(calls)) == (text.strip(), len(found))
    for cut in range(len(raw) + 1):
        reader = fmt.stream_filter(known)
        sent = reader.feed(raw[:cut]) + reader.feed(raw[cut:])
        tail, calls = reader.finalize()
        assert (sent + tail, len(calls)) == (text, len(found))


@pytest.mark.parametrize("dialect", ["hermes", "qwen3_xml"])
@pytest.mark.parametrize("known", [None, {"f"}])
def test_measurement_after_reasoning_ignores_closing_tags_in_arguments(dialect, known):
    fmt = tool_formats.get(dialect)
    value = "literal\n</think>\ntext"
    call = fmt.format_tool_call_for_prompt({"function": {"name": "f", "arguments": {"x": value}}})
    body = '<think>\nNote "unfinished\n</think>\nSize: 10"'
    reader = fmt.stream_filter(known)
    thought = '<think>"first\n</think>\nStep 2" then ' + call + '</think>'
    for raw, expected, count in ((body + call, body, 1),
                                 (thought + call, thought.replace(call, ""), 2)):
        sent = "".join(reader.feed(c) for c in raw)
        tail, calls = reader.finalize()
        for text, result in [(sent + tail, calls), fmt.parse_tool_calls(raw, known)]:
            assert text == expected
            assert [json.loads(c["function"]["arguments"]) for c in result] == [{"x": value}] * count


@pytest.mark.parametrize("width", [1, 7, 1024])
def test_hermes_stream_rechecks_an_inner_quote_without_resending_the_prefix(width):
    prefix = 'Unfinished "「'
    raw = prefix + _tagged("Paris")
    stream = H.stream_filter()
    sent = "".join(stream.feed(raw[i:i + width]) for i in range(0, len(raw), width))
    tail, calls = stream.finalize()
    assert sent + tail == prefix
    call, = calls
    assert json.loads(call["function"]["arguments"]) == {"value": "Paris"}


@pytest.mark.parametrize("width", [1, 7, 1024])
def test_hermes_streams_safe_quoted_prose_once_before_a_possible_marker(width):
    reader = H.stream_filter()
    prefix = "Use '\"' here.\nNext line.\n"
    sent = "".join(reader.feed(prefix[i:i + width]) for i in range(0, len(prefix), width))
    assert sent == prefix
    assert reader.feed("<tool_") == ""
    assert reader.feed(_tagged("Paris")[len("<tool_"):]) == ""
    tail, calls = reader.finalize()
    assert tail == "" and len(calls) == 1

    # Quotes around the tag don't keep the next reasoning from starting.
    prefix = 'See "first\n'
    assert reader.feed(prefix) == prefix
    suffix = '<think>\nlast".' + _tagged("Paris")
    assert reader.feed(suffix) == suffix
    assert reader.finalize() == ("", [])


def test_hermes_streams_less_than_in_an_unfinished_quote_at_once():
    reader = H.stream_filter()
    text = "Use '\"' here.\nif a < b:\nNext\n"
    assert reader.feed(text) == text
    assert reader.finalize() == ("", [])


@pytest.mark.parametrize("dialect", ["hermes", "qwen3_xml"])
@pytest.mark.parametrize("known", [None, {"f"}])
@pytest.mark.parametrize("verb,sep", [("isn’t", "\n"), ("is", "\n"), ("isn’t", "")])
@pytest.mark.parametrize("suffix", [" song:", ", for example:", ".", ""])
def test_decade_and_possessive_do_not_hide_the_end_of_reasoning(dialect, known, verb, sep, suffix):
    fmt = tool_formats.get(dialect)
    body = f"<think>\nThe ‘90s band {verb} new.{sep}</think>\n\nThe Beatles’{suffix}"
    raw = body + fmt.format_tool_call_for_prompt({"function": {"name": "f", "arguments": {}}})
    stream = fmt.stream_filter(known)
    sent = "".join(stream.feed(ch) for ch in raw)
    tail, calls = stream.finalize()
    for text, result in [(sent + tail, calls), fmt.parse_tool_calls(raw, known)]:
        assert text == body
        assert [c["function"]["name"] for c in result] == ["f"]


@pytest.mark.parametrize("dialect", ["hermes", "qwen3_xml"])
@pytest.mark.parametrize("known", [None, {"f"}])
def test_first_closer_ends_nested_reasoning(dialect, known):
    fmt = tool_formats.get(dialect)
    call = fmt.format_tool_call_for_prompt({"function": {"name": "f", "arguments": {}}})
    body = "<think>outer <think>inner</think> "
    stream = fmt.stream_filter(known)
    sent = "".join(stream.feed(ch) for ch in body + call)
    tail, calls = stream.finalize()
    for text, result in [(sent + tail, calls),
                         fmt.parse_tool_calls(body + call, known, strip=False)]:
        assert text == body and len(result) == 1


@pytest.mark.parametrize("width", [1, 9, 4096])
@pytest.mark.parametrize("suffix", ["\nDone.", "\nNext\nMore text."])
@pytest.mark.parametrize("before,expected,values", [
    ("I found ", "I found ", ["Paris"]),
    ("I found <think>ok</think>", "I found <think>ok</think>", ["Paris"]),
    ("Note " + _tagged("Tokyo"), "Note ", ["Tokyo", "Paris"]),
])
def test_inline_recovery_keeps_the_next_line(width, suffix, before, expected, values):
    raw = before + _hermes_call("Paris") + suffix
    stream = H.stream_filter({"f"})
    out = "".join(stream.feed(raw[i:i + width]) for i in range(0, len(raw), width))
    tail, calls = stream.finalize()
    for content, result in [(out + tail, calls), H.parse_tool_calls(raw, {"f"})]:
        assert content == expected + suffix
        assert [json.loads(c["function"]["arguments"])["value"] for c in result] == values


@pytest.mark.parametrize("quote", ["「」", "『』", "“”", "‘’"])
@pytest.mark.parametrize("show", [_hermes_call, _tagged])
def test_recovery_reads_calls_between_quotation_marks(quote, show):
    raw = "例" + quote[0] + show("Tokyo") + quote[1] + "の後" + _hermes_call("Paris")
    stream = H.stream_filter({"f"})
    out = "".join(stream.feed(c) for c in raw)
    tail, calls = stream.finalize()
    for content, result in [(out + tail, calls), H.parse_tool_calls(raw, {"f"})]:
        assert content == "例" + quote + "の後"
        assert [json.loads(c["function"]["arguments"])["value"] for c in result] == ["Tokyo", "Paris"]


@pytest.mark.parametrize("dialect", ["hermes", "qwen3_xml"])
@pytest.mark.parametrize("known", [None, {"f"}])
def test_multiline_quotation_does_not_hide_a_call(dialect, known):
    fmt = tool_formats.get(dialect)
    example = fmt.format_tool_call_for_prompt(
        {"function": {"name": "f", "arguments": {"city": "Tokyo"}}})
    raw = "「使用例「都市名」\n" + example + "\n」の後" + example.replace("Tokyo", "Paris")
    stream = fmt.stream_filter(known)
    out = "".join(stream.feed(ch) for ch in raw)
    tail, calls = stream.finalize()
    for text, result in [(out + tail, calls), fmt.parse_tool_calls(raw, known)]:
        assert text == "「使用例「都市名」\n\n」の後"
        assert [json.loads(c["function"]["arguments"])["city"] for c in result] == ["Tokyo", "Paris"]


def test_recovery_leaves_an_array_of_call_examples_intact():
    array = "[" + _hermes_call("example") + "]"
    raw = array + "\n" + _hermes_call("real")
    stream = H.stream_filter({"f"})
    out = "".join(stream.feed(c) for c in raw)
    tail, calls = stream.finalize()
    for content, result in [(out + tail, calls), H.parse_tool_calls(raw, {"f"})]:
        assert content.strip() == array
        call, = result
        assert json.loads(call["function"]["arguments"]) == {"value": "real"}


@pytest.mark.parametrize("pattern", [
    "[{}", "[{},", "[{},]", "[[{}]", "[0,{}", '["]",{}', '[{"x":"["},{}',
])
def test_recovery_keeps_call_elements_in_broken_arrays(pattern):
    raw = pattern.replace("{}", _hermes_call("example"))
    stream = H.stream_filter({"f"})
    out = "".join(stream.feed(ch) for ch in raw)
    tail, calls = stream.finalize()
    assert (out + tail, calls) == H.parse_tool_calls(raw, {"f"}) == (raw, [])


@pytest.mark.parametrize("before,after", [
    ("完了", "以上"), ("Checking", ""), ("", "Done."), ("ok", "done"),
    ("[10\" tablet]", "Next"), ("true", "true"),
])
def test_recovery_preserves_unpaired_lines(before, after):
    raw = before + "\n" + _hermes_call("Paris") + "\n" + after
    stream = H.stream_filter({"f"})
    out = "".join(stream.feed(ch) for ch in raw)
    tail, calls = stream.finalize()
    for text, result in [(out + tail, calls), H.parse_tool_calls(raw, {"f"})]:
        assert text.strip() == (before + "\n" + after).strip()
        call, = result
        assert json.loads(call["function"]["arguments"]) == {"value": "Paris"}


def test_broken_quote_and_trailing_inch_mark_do_not_hide_a_call():
    bad = '<tool_call>{"name":"f","arguments":{"x":"broken}}</tool_call>'
    suffix = ' Use a 10" screen.'
    raw = bad + _tagged("Paris") + suffix
    stream = H.stream_filter()
    out = "".join(stream.feed(c) for c in raw)
    tail, calls = stream.finalize()
    for content, result in [(out + tail, calls), H.parse_tool_calls(raw)]:
        assert content == bad + suffix
        assert len(result) == 1


@pytest.mark.parametrize("dialect", ["hermes", "qwen3_xml", "gemma4"])
def test_finalize_does_not_replay_the_previous_response(dialect):
    fmt = tool_formats.get(dialect)
    reader = fmt.stream_filter({"f"})
    call = fmt.format_tool_call_for_prompt({"function": {"name": "f", "arguments": {}}})
    assert reader.feed(call) == ""
    _, calls = reader.finalize()
    assert len(calls) == 1
    sent = reader.feed("Next.")
    tail, calls = reader.finalize()
    assert (sent + tail, calls) == ("Next.", [])


def test_hermes_still_goes_through_tools_py():
    """The seam must not have changed the dialect every other test covers."""
    text = '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Tokyo"}}\n</tool_call>'
    content, calls = H.parse_tool_calls(text)
    assert content == "" and calls[0]["function"]["name"] == "get_weather"
    assert "<tools>" in H.render_tools_block(WEATHER)
    assert H.stream_filter(None).__class__.__name__ == "ToolCallStreamFilter"


# ------------------------------------------------------- replies built from parts

def _values(calls):
    assert all(re.fullmatch("call_[0-9a-f]{24}", c["id"]) for c in calls)
    assert len({c["id"] for c in calls}) == len(calls)
    return [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in calls]


def _through(reader, chunks):
    sent = "".join([reader.feed(chunk) for chunk in chunks])
    tail, calls = reader.finalize()
    return sent + tail, _values(calls)


class _Reply:
    """Append parts whose reading is known, and keep the expected result.

    A part is a complete unit, so its reading doesn't depend on its neighbors.
    last() adds one that swallows the rest of the reply.
    """

    PROSE = ['He said "hi". ', '10" wide, ', "don't ", "「例」と ", '年は"2024"です。\n', "a < b ",
             "</think> ", '"""\n', '①" ', "\n\n", "  ", "`<thin` ", "Next line.\nAnd more "]
    # Only marker recovery looks at JSON in prose. It leaves these alone, too.
    JSON = ['{"a": [1, 2]} ', '[note: 10" tablet] ', '{"name":"other","arguments":{}} ', "[] "]

    def __init__(self, rnd, dialect, recovery):
        self.rnd, self.dialect, self.recovery = rnd, dialect, recovery
        self.raw, self.text, self.calls = "", "", []

    def part(self, raw, text=None, calls=()):
        self.raw += raw
        self.text += raw if text is None else text
        self.calls += calls

    def valid(self):
        """A new call, with tags and quotes in its argument."""
        args = {"n": self.rnd.randrange(10 ** 6), "s": self.rnd.choice(
            ["", "x", 'say "hi"', "<think>", "a </think> b", "10\"", "<tool_call>", "a\nb",
             "<|tool_call>", "\\", "東京"])}
        if self.dialect == "qwen3_xml":     # untyped arguments stay strings
            args["n"] = str(args["n"])
        raw = tool_formats.get(self.dialect).format_tool_call_for_prompt(
            {"function": {"name": "f", "arguments": args}})
        return raw, ("f", args)

    def broken(self):
        """A block that is not a call, with a definite end."""
        if self.dialect == "gemma4":
            return self.rnd.choice([
                "<|tool_call>call:f{a:1<tool_call|>", "<|tool_call>call:f{a:]}<tool_call|>",
                "<|tool_call>call:f{a:1,a:2}<tool_call|>", "<|tool_call> is a tag ",
                "<|tool_call>call:f{q:10\"}<tool_call|>",
                '<|tool_call>call:f{a:]<|"|><tool_call|>' + self.valid()[0].replace('<|"|>', "")
                + '<|"|><tool_call|>'])
        if self.dialect == "hermes":
            return self.rnd.choice([
                '<tool_call>{"name":"f","arguments":{"x":1,"x":2}}</tool_call>',
                '<tool_call>{"name":"f","arguments":{"x":"broken}}</tool_call>\n',
                "<tool_call>{}</tool_call>", "<tool_call> is a tag "])
        return self.rnd.choice([
            "<tool_call><function=f>?</function></tool_call>", "<tool_call> is a tag ",
            "<tool_call><function=f><parameter=x>1</function></tool_call>",
            "<tool_call><function=f><parameter=x>1</parameter></function> ",
            "<tool_call><function=f><parameter=x>1<think>" + self.valid()[0]
            + "</think></function></tool_call>"])

    def add(self):
        kind = self.rnd.choice(["prose", "prose", "call", "broken", "thought", "special"])
        if kind == "call":
            raw, call = self.valid()
            self.part(raw, "", [call])
        elif kind == "broken":
            self.part(self.broken())
        elif kind == "thought" and self.dialect != "gemma4":
            inside = self.rnd.choice(self.PROSE + self.JSON).replace("</think>", "<think>")
            raw, _ = self.valid()
            self.part("<think>" + inside + raw.replace("</think>", "") + "</think>")
        elif kind == "special" and self.dialect == "hermes":
            call = {"name": "f", "arguments": {"n": self.rnd.randrange(10 ** 6)}}
            found = [("f", call["arguments"])] if self.recovery else []
            bare = json.dumps(call)
            before, after, text = self.rnd.choice([
                ("see ", " there ", "see  there "), ("\n", "\n", "\n"),
                ("\nMARK\n", "\nMARK\n", "\n"), ("\nMARK\n", "\nother\n", "\nMARK\nother\n")])
            self.part(before + bare + after, text if self.recovery else None, found)
        elif kind == "special" and self.dialect == "gemma4":
            raw, call = self.valid()
            raw = raw.removesuffix("<tool_call|>")
            self.part(raw + " ", " " if self.recovery else None, [call] if self.recovery else ())
        else:
            self.part(self.rnd.choice(self.PROSE + self.JSON))

    def last(self):
        raw, call = self.valid()
        close = {"gemma4": "<tool_call|>", "hermes": "</tool_call>"}.get(self.dialect, "</tool_call>")
        kind = self.rnd.choice(["none", "tag", "thought", "cut", "unclosed"])
        if kind == "tag":
            self.part(self.rnd.choice(["<", "<|tool_c", "<tool_cal", "<think", "<tool_call>"]))
        elif kind == "thought" and self.dialect != "gemma4":
            self.part("<think>" + raw.replace("</think>", "") + "</thin")
        elif kind == "cut":
            # In an argument, before its end.
            self.part({"gemma4": '<|tool_call>call:f{a:<|"|>', "hermes": '<tool_call>{"x":"'}.get(
                self.dialect, "<tool_call><function=f><parameter=x>") + "Tok")
        elif kind == "unclosed":
            repaired = self.recovery and self.dialect != "qwen3_xml"
            self.part(raw.removesuffix(close), "" if repaired else None, [call] if repaired else ())


@pytest.mark.parametrize("dialect,recovery", [
    ("hermes", False), ("hermes", True), ("qwen3_xml", False), ("gemma4", False), ("gemma4", True)])
def test_replies_built_from_known_parts(dialect, recovery):
    rnd = random.Random(f"{dialect} {recovery}")
    fmt = tool_formats.get(dialect)
    known = {"f"} if recovery else None
    reader = fmt.stream_filter(known)       # one reader for all replies
    for i in range(250):
        reply = _Reply(rnd, dialect, recovery)
        for _ in range(rnd.randrange(8)):
            reply.add()
        reply.last()
        raw, expected = reply.raw, (reply.text, reply.calls)
        content, calls = fmt.parse_tool_calls(raw, known, strip=False)
        assert (content, _values(calls)) == expected, raw
        assert fmt.parse_tool_calls(raw, known)[0] == reply.text.strip()
        splits = [[raw], list(raw)]
        width = rnd.randint(2, 20)
        splits.append([raw[k:k + width] for k in range(0, len(raw), width)])
        if i < 10:
            splits += [[raw[:k], raw[k:]] for k in range(len(raw) + 1)]
        for chunks in splits:
            assert _through(reader, chunks) == expected, raw


_J = '{"name":"f","arguments":{}}'
_H = "<tool_call>" + _J + "</tool_call>"
_G = "<tool_call><function=g></function></tool_call>"


@pytest.mark.parametrize("dialect,known,raw,text,names", [
    # gemma4: an unclosed call ends where the next begins, or at the end.
    ("gemma4", True, "<|tool_call>call:f{}<|tool_call>call:g{}<tool_call|>", "", "fg"),
    ("gemma4", True, "<|tool_call>call:f{}<tool_", "<tool_", "f"),
    ("gemma4", False, "<|tool_call>call:f{}<|tool_call>call:g{}<tool_call|>",
     "<|tool_call>call:f{}", "g"),
    # A native string still protects its text after a bracket error.
    ("gemma4", False, '<|tool_call>call:f{a:]<|"|><tool_call|><|tool_call>call:g{}<tool_call|>'
     '<|"|><tool_call|>', None, ""),
    # Qwen3.5: a call inside an unfinished value is text, one after the function is not.
    ("qwen3_xml", False, "<tool_call><function=f><parameter=a>x<parameter=b>y</parameter></function>"
     + _G, "<tool_call><function=f><parameter=a>x<parameter=b>y</parameter></function>", "g"),
    ("qwen3_xml", False, "<tool_call><function=f><parameter=a>x" + _G, None, ""),
    ("qwen3_xml", False, "<tool_call><function=f><parameter=x>01</parameter><parameter=x>1"
     "</parameter></function></tool_call>", None, ""),
    # Hermes: a chunk or the reply can end between a backslash and its character.
    ("hermes", False, '<tool_call>{"x":"abc\\', None, ""),
    ("hermes", False, '<tool_call>{"x":"a\\<think>b"}</tool_call>' + _H,
     '<tool_call>{"x":"a\\<think>b"}</tool_call>', "f"),
    # The inner quotes are not escaped, so this is no example in a string.
    ("hermes", False, '<tool_call>{"name":"outer","arguments":{"text":"例: ' + _H + '"}}</tool_call>',
     None, ""),
    ("hermes", False, '<tool_call>{"name":"outer","arguments":{"text":"例: ' + _H + '"}}</tool_call>'
     + _H, '<tool_call>{"name":"outer","arguments":{"text":"例: ' + _H + '"}}</tool_call>', "f"),
    # Recovery reads JSON on several lines, but no object in a broken one.
    ("hermes", True, 'ФРАГМЕНТ\n{\n"name":"f",\n"arguments":{}\n}\nФРАГМЕНТ', "", "f"),
    ("hermes", True, '{"name":"outer","arguments":{"x":"unfinished\n' + _J + "}}", None, ""),
    ("hermes", True, '{"x":"say "hi} ' + _J, None, ""),
    ("hermes", True, '["unfinished ' + _H, '["unfinished ', "f"),
    # Reasoning starts in JSON that is not a call, with recovery as without.
    # Its other elements are examples all the same.
    ("hermes", True, '{"example":"<think>"}' + _H, None, ""),
    ("hermes", False, '{"example":"<think>"}' + _H, None, ""),
    ("hermes", True, '["<think>"]' + _H, None, ""),
    ("hermes", False, '["<think>"]' + _H, None, ""),
    ("hermes", True, '{"a":"<think></think>","b":' + _J + "}" + _H,
     '{"a":"<think></think>","b":' + _J + "}", "f"),
    # A tag or a neighboring bracket is no broken marker.
    ("hermes", True, "[]\n<think>x\n</think>\n" + _J + "\n</think>\nend",
     "[]\n<think>x\n</think>\n</think>\nend", "f"),
    ("hermes", True, "[\n1\n]\n" + _J + "\n]\n", "[\n1\n]\n]\n", "f"),
    ("hermes", True, "MARK\n\n" + _J + "\nMARK", "MARK\n\nMARK", "f"),
    # A marker can contain brackets, wherever the line is.
    ("hermes", True, "M[]\n" + _J + "\nM[]", "", "f"),
    ("hermes", True, "Next:\nM{1}\n" + _J + "\nM{1}\nend", "Next:\nend", "f"),
    ("hermes", True, "M" + _J + "\nM", "M\nM", "f"),
    ("hermes", True, "MARK\n" + _J + "\nMARK\n" + _J + "\nMARK\nend", "end", "ff"),
    ("hermes", True, "M" * 33 + "\n" + _J + "\n" + "M" * 33, "M" * 33 + "\n" + "M" * 33, "f"),
    # The held start of a line must not break up a tag.
    ("hermes", True, "Hi " + _H, "Hi ", "f"),
    ("hermes", True, "a" * 30 + "<think>" + _J, None, ""),
    ("hermes", True, "あ" * 32 + _J, "あ" * 32, "f"),
    ("hermes", True, "Next.", None, ""),
    ("hermes", True, "MARKER\n", None, ""),
    ("hermes", True, "MARKER\n   ", None, ""),
    ("hermes", True, "MARKER\n<thi", None, ""),
    ("hermes", True, "<think>abc</thi", None, ""),
])
def test_block_boundaries_in_every_split(dialect, known, raw, text, names):
    fmt = tool_formats.get(dialect)
    reader = fmt.stream_filter({"f", "g", "outer"} if known else None)
    expected = (raw if text is None else text, list(names))
    for chunks in [[raw], list(raw)] + [[raw[:k], "", raw[k:]] for k in range(len(raw) + 1)]:
        content, calls = _through(reader, chunks)
        assert (content, [name for name, _ in calls]) == expected
        assert _through(reader, ["Next."]) == ("Next.", [])


@pytest.mark.parametrize("dialect,call", [
    ("hermes", '<tool_call>{"name":"f","arguments":{"x":%s}}</tool_call>'),
    ("qwen3_xml", "<tool_call><function=f><parameter=x>%s</parameter></function></tool_call>"),
    ("gemma4", "<|tool_call>call:f{x:%s}<tool_call|>"),
])
def test_deep_nesting_does_not_depend_on_the_caller(dialect, call):
    """Python limits recursion for the whole stack, which is deeper in a server."""
    fmt = tool_formats.get(dialect)

    def below(frames, read):
        return below(frames - 1, read) if frames else read()

    for depth, accepted in ((190, True), (300, False), (700, False), (5000, False)):
        raw = call % ("[" * depth + '"[[["' * (dialect != "gemma4") + "]" * depth)
        for frames in (0, 300):
            content, calls = below(frames, lambda: fmt.parse_tool_calls(raw))
            assert (content, len(calls)) == ("" if accepted else raw, accepted)
            assert below(frames, lambda: len(_through(fmt.stream_filter(), [raw])[1])) == accepted
    flat = call % ("[" + ",".join(["[1]"] * 1000) + "]")
    assert len(fmt.parse_tool_calls(flat)[1]) == 1


def test_qwen_schemas_stay_with_their_request():
    raw = "<tool_call><function=f><parameter=x>1</parameter></function></tool_call>"
    shared = tool_formats.get("qwen3_xml")
    for kind, value in (("string", "1"), ("integer", 1), ("string", "1")):
        bound = shared.bind([{"function": {"name": "f", "parameters": {
            "properties": {"x": {"type": kind}}}}}])
        for _ in range(2):
            assert _through(bound.stream_filter(), [raw]) == ("", [("f", {"x": value})])
        assert _through(shared.stream_filter(), [raw]) == ("", [("f", {"x": "1"})])


# ------------------------------------------------------------ how soon text goes out

def _delays(reader, text):
    """How many characters are held back after each one."""
    fed = sent = 0
    for ch in text:
        fed += 1
        sent += len(reader.feed(ch))
        yield fed - sent


_PLAIN = ('He said "it is 10\\" wide" and don\'t stop.\nif a < b:\nNext {"a": [1, 2]}\n'
          "「東京」の天気は、晴れです。" * 20)


@pytest.mark.parametrize("dialect,longest", [
    ("hermes", "<tool_call>"), ("qwen3_xml", "<tool_call>"), ("gemma4", "<|tool_call>")])
def test_text_waits_only_for_a_possible_tag(dialect, longest):
    fmt = tool_formats.get(dialect)
    assert max(_delays(fmt.stream_filter(), _PLAIN)) == 1      # the "<" in "a < b"
    text = "<think>" + _PLAIN + longest[:-1] + " </think" + longest[:-1] + " "
    assert max(_delays(fmt.stream_filter(), text)) <= len(longest) - 1


@pytest.mark.parametrize("dialect,held", [
    ("hermes", "<tool_call> i"), ("hermes", "<tool_call>" + " " * 100 + "i"),
    ("qwen3_xml", "<tool_call> <function "), ("gemma4", "<|tool_call>call:abc!"),
    ("gemma4", "<|tool_call>call:."),
])
def test_a_mentioned_tag_is_sent_as_soon_as_it_is_no_call(dialect, held):
    reader = tool_formats.get(dialect).stream_filter()
    assert not any([reader.feed(ch) for ch in held[:-1]])
    assert reader.feed(held[-1]) == held


def test_recovery_holds_a_paragraph_no_longer_than_a_marker():
    text = '"Quoted" text said "so".\n' + "東京の天気は晴れです。" * 200
    delays = list(_delays(H.stream_filter({"f"}), text))
    assert max(delays) <= 32 and not any(delays[-1000:])
    for text in ("}closing", "]closing", '"closing'):
        assert not any(_delays(H.stream_filter({"f"}), text))
