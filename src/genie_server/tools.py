"""OpenAI `tools` (function calling) support via the Hermes prompt format.

Qwen3's chat template natively uses the Hermes convention: function
signatures are presented inside <tools></tools> XML tags in the system
prompt, and the model emits calls as <tool_call>{"name": ..., "arguments":
...}</tool_call> blocks. This module renders the prompt side and parses the
output side; genie_server.app maps the results onto OpenAI's
message.tool_calls / finish_reason="tool_calls" wire format.

(Same approach as Qualcomm's qai-appbuilder GenieAPIService reference, minus
its Qwen1.5-era ✿FUNCTION✿ dialect — Hermes is what Qwen3/Llama3-class
models are actually trained on.)
"""

import json
import logging
import math
import re
import uuid

from .tool_parser import (Block, CallScanner, ToolStreamParser, any_of, held_from,
                          parse_reply)

logger = logging.getLogger(__name__)

_TOOLS_BLOCK_HEADER = """

# Tools

You may call one or more functions to assist with the user query.

You are provided with function signatures within <tools></tools> XML tags:
<tools>
"""

_TOOLS_BLOCK_FOOTER = """</tools>

For each function call, return a json object with function name and arguments \
within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>"""

_OPEN_TAG = "<tool_call>"
_CLOSE_TAG = "</tool_call>"
_THINK_OPEN = "<think>"
_THINK_CLOSE = "</think>"
_BLOCK_TAGS = (_OPEN_TAG, _THINK_OPEN)
_JSON_SPACE = " \t\r\n"
_NON_SPACE = re.compile(r"\S")
_AFTER_STRING = re.compile(rf"[^{_JSON_SPACE}]")
_BEFORE_STRING = ("{", "[", ":", ",")
_MAX_NESTING = 200
_JSON_STRUCTURE = re.compile(r'\\.|["{}\[\]]', re.S)
_SURROGATE = re.compile(r"\\u[dD][89a-fA-F]")


def render_tools_block(tools: list) -> str:
    """The Hermes tools block to append to the system prompt (leading
    newlines included; templates.prepare_messages strips them when the block
    becomes the whole system message)."""
    lines = ""
    for tool in tools:
        if not isinstance(tool, dict) or tool.get("type", "function") != "function":
            continue
        lines += json.dumps(tool, ensure_ascii=False) + "\n"
    if not lines:
        return ""
    return _TOOLS_BLOCK_HEADER + lines + _TOOLS_BLOCK_FOOTER


def format_tool_call_for_prompt(tool_call: dict) -> str:
    """Renders one OpenAI assistant-message tool_call back into the prompt
    form the model originally emitted (used when a client sends the tool
    round-trip history back for the follow-up turn)."""
    fn = tool_call.get("function", {})
    args = history_arguments(fn, allow_raw=True)
    payload = json.dumps({"name": fn.get("name", ""), "arguments": args},
                         ensure_ascii=False)
    return f"<tool_call>\n{payload}\n</tool_call>"


def build_call(name: str, arguments) -> dict:
    """One name + arguments -> the OpenAI wire shape. Shared with the other
    tool dialects in tool_formats.py, which parse differently but have to
    produce the same thing."""
    return _build_call({"name": name, "arguments": arguments})


def _build_call(obj: dict) -> dict:
    """One parsed {"name", "arguments"} object -> the OpenAI wire shape."""
    args = obj.get("arguments", {})
    return {
        "id": f"call_{uuid.uuid4().hex[:24]}",
        "type": "function",
        "function": {
            "name": obj["name"],
            "arguments": args if isinstance(args, str)
            else json.dumps(args, ensure_ascii=False),
        },
    }


def same_json_value(a, b) -> bool:
    """Compare JSON values without conflating true and 1, even in nested objects."""
    return json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)


def _unique_fields(pairs: list) -> dict:
    """Keep identical repeats once, but never choose between conflicting values."""
    obj = {}
    for key, value in pairs:
        if key in obj and not same_json_value(obj[key], value):
            raise ValueError("conflicting duplicate field")
        obj[key] = value
    return obj


class _ConflictingObject(dict):
    """Remember which fields conflict until we know the object's role in the request."""

    def __init__(self, fields: dict, conflicts: set[str]):
        super().__init__(fields)
        self.conflicts = conflicts


def chat_object(pairs: list) -> dict:
    """JSON pairs hook for chat. Preserve ordinary handling of unrelated fields."""
    fields = dict(pairs)
    if len(fields) == len(pairs):
        return fields
    conflicts = set()
    for key, value in pairs:
        if value is fields[key]:
            continue
        try:
            # A later copy can look identical after a nested duplicate was
            # collapsed to its last value. Check the discarded copy too.
            check_tool_value(value)
            if not same_json_value(value, fields[key]):
                conflicts.add(key)
        except (ValueError, RecursionError):
            conflicts.add(key)
    return _ConflictingObject(fields, conflicts) if conflicts else fields


def conflicting_fields(value) -> set[str]:
    return value.conflicts if isinstance(value, _ConflictingObject) else set()


def check_tool_value(value) -> None:
    if isinstance(value, _ConflictingObject):
        raise ValueError("conflicting duplicate field")
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("non-finite tool value")
    if isinstance(value, dict):
        for item in value.values():
            check_tool_value(item)
    elif isinstance(value, list):
        for item in value:
            check_tool_value(item)


def history_arguments(fn: dict, *, allow_raw: bool = False) -> dict | str:
    """Decode a prior call, accepting clients' empty zero-argument forms."""
    from .templates import UnrenderableMessageError

    args = fn.get("arguments")
    try:
        if isinstance(fn, _ConflictingObject):
            raise ValueError("conflicting duplicate field")
        if args is None or (isinstance(args, str) and not args.strip()):
            return {}
        if isinstance(args, str):
            try:
                return load_tool_object(args)
            except json.JSONDecodeError:
                # Hermes can quote literal text. Conflicting fields and
                # non-finite numbers are separate errors in every dialect.
                if allow_raw:
                    return args
                raise
        if not isinstance(args, dict):
            raise ValueError("expected an object")
        check_tool_value(args)
        return args
    except (ValueError, RecursionError) as exc:
        raise UnrenderableMessageError(
            f"arguments must be a JSON object with finite numbers and consistent fields ({exc})"
        ) from None


def _finite_number(text: str) -> float:
    number = float(text)
    if not math.isfinite(number):
        raise ValueError("non-finite tool argument")
    return number


def _check_nesting(text: str) -> None:
    """Python's own limit depends on how deep the caller is, so a stream and a
    regular reply could disagree about the same call."""
    if text.count("{") + text.count("[") <= _MAX_NESTING:
        return
    depth, quoted = 0, False
    for token in _JSON_STRUCTURE.finditer(text):
        if token[0] == '"':
            quoted = not quoted
        elif not quoted and token[0] in ("{", "["):
            depth += 1
            if depth > _MAX_NESTING:
                raise ValueError("tool value is nested too deeply")
        elif not quoted and token[0] in ("}", "]"):
            depth -= 1


def load_tool_value(text: str):
    """Check finite numbers and duplicate keys even inside arrays and objects."""
    _check_nesting(text)
    value = json.loads(text, object_pairs_hook=_unique_fields,
                       parse_float=_finite_number, parse_constant=_finite_number)
    if _SURROGATE.search(text):
        # Half a surrogate pair is not text. No response could carry it.
        json.dumps(value, ensure_ascii=False).encode()
    return value


def load_tool_object(text: str) -> dict:
    obj = load_tool_value(text)
    if not isinstance(obj, dict):
        raise ValueError("expected a tool object")
    return obj


def _decode_call(payload: str) -> dict | None:
    """Apply the same checks to marked calls and to optional marker recovery."""
    try:
        obj = load_tool_object(payload)
        name = obj.get("name")
        if not isinstance(name, str) or not name.strip():
            return None
        args = obj.get("arguments")
        if isinstance(args, str):
            args = load_tool_object(args)
        if not isinstance(args, dict):
            return None
        return {"name": name, "arguments": args}
    except (ValueError, RecursionError):
        return None


class HermesCallScanner(CallScanner):
    """<tool_call>{"name": ..., "arguments": {...}}</tool_call>

    A tag in a JSON string is literal text. What follows a closing quote tells
    whether the string was intact. If it was not, the quote belonged to later
    text and the first closing tag or <think> in the string was a real one.
    Without one the block remains text up to the next of those tags.

    recovery also accepts complete JSON without the closing tag. Small models
    drop it and emit EOS straight after the JSON -- observed on qwen3_0_6b
    w4a16, where the same prompt emits the closing tag or not depending on
    wording. Recoverable is not the same as harmless, which is why it is
    behind TOOL_CALL_RECOVERY rather than always on. A model that will not
    terminate its own call has a defect of the same kind as one that mangles
    the opening marker, and repairing it here would make the bundle score
    better on /v1/chat/completions than on /v1/completions, which has no
    recovery to apply.
    """

    _TAGS = (_CLOSE_TAG, *_BLOCK_TAGS)
    _BODY = any_of(('"', *_TAGS))
    _END_TAGS = (_CLOSE_TAG, _THINK_OPEN)
    _END_TAG = any_of(_END_TAGS)
    _STRING = re.compile(r'\\["\\]|["\r\n]|' + _END_TAG.pattern)

    def __init__(self, recovery: bool = False) -> None:
        super().__init__(_OPEN_TAG)
        self._recovery = recovery
        self._json: list[str] = []
        self._previous = ""                 # the last character outside a string
        self._end: int | None = None        # of the block if the string is not intact

    def _header(self, text: str, pos: int) -> int | Block | None:
        first = _NON_SPACE.search(text, pos)
        if first is None and not self._final:
            return self._wait(text, len(text))
        if first is None or first[0] != "{":
            return self._reject_opening()
        self._read = self._read_json
        return first.start()

    def _read_json(self, text: str, pos: int) -> int | Block | None:
        token = self._BODY.search(text, pos)
        end = token.start() if token else self._text_until(text, pos, self._TAGS)
        self._json.append(text[pos:end])
        self._previous = self._json[-1].rstrip(_JSON_SPACE)[-1:] or self._previous
        if token is None and not self._final:
            return self._wait(text, end)
        if token and token[0] == '"':
            self._json.append('"')
            if self._previous in _BEFORE_STRING:
                self._end = None
                self._read = self._read_string
            self._previous = '"'
            return token.end()
        closed = token is not None and token[0] == _CLOSE_TAG
        return Block(self._base + end + (len(_CLOSE_TAG) if closed else 0),
                     self._decode() if closed or self._recovery else None)

    def _read_string(self, text: str, pos: int) -> int | Block | None:
        token = self._STRING.search(text, pos)
        if token is None:
            if self._final:
                return self._broken_string(len(text))
            # A backslash needs the character after it.
            end = (len(text) - 1 if text.endswith("\\", pos)
                   else held_from(text, pos, self._END_TAGS))
            self._json.append(text[pos:end])
            return self._wait(text, end)
        if token[0] in "\r\n":
            return self._broken_string(token.start())
        self._json.append(text[pos:token.end()])
        if token[0] == '"':
            self._read = self._read_after_string
        elif token[0] in self._END_TAGS and self._end is None:
            self._end = self._base + (token.end() if token[0] == _CLOSE_TAG else token.start())
        return token.end()

    def _read_after_string(self, text: str, pos: int) -> int | Block | None:
        after = _AFTER_STRING.search(text, pos)
        if after is None and not self._final:
            self._json.append(text[pos:])
            return self._wait(text, len(text))
        if after is None or after[0] not in ",:}]":
            return self._broken_string(after.start() if after else len(text))
        self._read = self._read_json
        return pos

    def _broken_string(self, pos: int) -> int | Block:
        if self._end is not None:
            return Block(self._end)
        self._read = self._read_broken
        return pos

    def _read_broken(self, text: str, pos: int) -> int | Block | None:
        tag = self._END_TAG.search(text, pos)
        if tag is None:
            end = self._text_until(text, pos, self._END_TAGS)
            return self._reject(end) if self._final else self._wait(text, end)
        return self._reject(tag.end() if tag[0] == _CLOSE_TAG else tag.start())

    def _decode(self) -> dict | None:
        obj = _decode_call("".join(self._json).strip())
        return _build_call(obj) if obj else None


# ------------------------------------------------------------- marker recovery
#
# Two models on the SA8255P board produce a correct call body with a broken
# marker: qwen3_4b_instruct_2507 w4a16 replaces the <tool_call> token with
# Cyrillic ("ФРАГМЕНТ", "Флагорное", a different string per request) on half
# of its calls, and qwen3_0_6b omits the tags altogether and drops the JSON
# after its think block. Both are silent -- the caller gets prose and
# finish_reason "stop" where their code reads message.tool_calls.
#
# The discriminator is the tool name: only a JSON object whose "name" is one
# the caller actually declared in this request is taken. A model answering a
# question in JSON would otherwise be misread as calling a function.

_MARKER_LENGTH = 32     # do not hold back a paragraph written without spaces
_LINE_SPACE = " \t\r"
_LINE_EVENTS = ("\n", "{", "[", *_BLOCK_TAGS)
_LINE_EVENT = any_of(_LINE_EVENTS)
_WORD = re.compile(rf"[^{_LINE_SPACE}]*")
_THOUGHT_END = any_of((_THINK_CLOSE,))
_CANDIDATE = any_of(("{", "[", *_BLOCK_TAGS))
_BLOCK_TAG = any_of(_BLOCK_TAGS)
_JSON_TOKEN = any_of(('"', "{", "}", "[", "]", *_BLOCK_TAGS))
_JSON_STRING = re.compile(r'\\["\\]|["\r\n]|' + _BLOCK_TAG.pattern)


def _marker_line(line: str) -> bool:
    """One short word, but never part of neighboring JSON or a tag that means something."""
    token = line.strip(_JSON_SPACE)
    if (not token or len(token) > _MARKER_LENGTH or token[0] in '{}[]"'
            or any(ch.isspace() for ch in token)
            or any(tag in token for tag in (_OPEN_TAG, _CLOSE_TAG, _THINK_OPEN, _THINK_CLOSE))):
        return False
    try:
        json.loads(token)  # A scalar such as 42 or false is also JSON.
    except ValueError:
        return True
    return False


def _json_extent(text: str, start: int) -> tuple[int, bool, int | None]:
    """Skip an object or an array in ordinary text.

    Returns where to continue, whether the brackets were closed there, and the
    first <think> in a string. An unclosed one extends to the next tag outside
    a string or to the end, so that nothing in it can pass for a call.
    """
    opener = text[start]
    closer = "}" if opener == "{" else "]"
    pos, depth, previous = start, 0, ""
    thought: int | None = None
    while token := _JSON_TOKEN.search(text, pos):
        previous = text[pos:token.start()].rstrip(_JSON_SPACE)[-1:] or previous
        pos = token.end()
        if token[0] in _BLOCK_TAGS:
            return token.start(), False, thought
        if token[0] == '"' and previous in _BEFORE_STRING:
            tag = None
            while (part := _JSON_STRING.search(text, pos)) and part[0] not in '"\r\n':
                pos = part.end()
                if part[0] in _BLOCK_TAGS:
                    tag = part.start() if tag is None else tag
                    if part[0] == _THINK_OPEN and thought is None:
                        thought = part.start()
            pos = part.end() if part else len(text)
            after = _AFTER_STRING.search(text, pos) if part and part[0] == '"' else None
            if after is None or after[0] not in ",:}]":
                # The quote belonged to later text. So did a tag before it.
                if tag is not None:
                    return tag, False, thought
                if opener == "{":
                    tag_after = _BLOCK_TAG.search(text, pos)
                    return tag_after.start() if tag_after else len(text), False, thought
        elif token[0] == opener:
            depth += 1
        elif token[0] == closer:
            depth -= 1
            if not depth:
                return pos, True, thought
        previous = token[0]
    return len(text), False, thought


def _recover_calls(text: str, known: set, line_open: bool) -> tuple[str, list]:
    """Read tagged and unmarked calls in one pass, in source order."""
    found: list[tuple[int, int, dict, bool]] = []   # start, end, call, unmarked
    pos = skipped = 0
    while candidate := _CANDIDATE.search(text, pos):
        start, pos = candidate.span()
        if candidate[0] == _THINK_OPEN:
            close = _THOUGHT_END.search(text, pos)
            pos = close.end() if close else len(text)
        elif candidate[0] == _OPEN_TAG:
            block = HermesCallScanner(recovery=True).step(text, pos, True)
            pos = start + block.length
            if block.call:
                found.append((start, pos, block.call, False))
            elif block.length > len(_OPEN_TAG) and not text.endswith(_CLOSE_TAG, start, pos):
                logger.warning("Unterminated <tool_call> block left in content: %s",
                               text[start:start + 120])
        elif start >= skipped:
            pos, closed, thought = _json_extent(text, start)
            obj = _decode_call(text[start:pos]) if closed and candidate[0] == "{" else None
            if obj and obj["name"] in known:
                logger.info("Recovered an unmarked tool call for %r", obj["name"])
                found.append((start, pos, _build_call(obj), True))
            elif thought is not None:
                # Only a call makes its strings literal. Reasoning starts
                # here, but the rest of this JSON holds no call either.
                skipped, pos = pos, min(pos, thought)
    return _without_calls(text, found, line_open), [call for _, _, call, _ in found]


def _without_calls(text: str, found: list[tuple[int, int, dict, bool]], line_open: bool) -> str:
    """Remove the calls. An unmarked one on lines of its own takes those lines with
    it, together with a matching pair of marker lines around them."""
    parts = []
    done = 0
    for i, (start, end, _, unmarked) in enumerate(found):
        if unmarked:
            first, last = i == 0, i + 1 == len(found)
            before = text[0 if first else found[i - 1][1]:start].split("\n")
            after = text[end:None if last else found[i + 1][0]].split("\n")
            # A line shared with another call, or with text that was
            # already sent, is not a line of its own.
            own_lines = (len(before) > 1 or (first and not line_open)) and (len(after) > 1 or last)
            if own_lines and not (before[-1] + after[0]).strip(_JSON_SPACE):
                start -= len(before[-1])
                end += len(after[0]) + (len(after) > 1)
                if (len(before) > 2 or (len(before) == 2 and first and not line_open)) and (
                        len(after) > 2 or (len(after) == 2 and last)):
                    marker = before[-2].strip(_JSON_SPACE)
                    if marker == after[1].strip(_JSON_SPACE) and _marker_line(marker):
                        start -= len(before[-2]) + 1
                        end += len(after[1]) + (len(after) > 2)
        parts.append(text[done:max(start, done)])   # two calls can share a marker line
        done = end
    parts.append(text[done:])
    return "".join(parts)


class HermesRecoveryFilter:
    """The Hermes stream filter with TOOL_CALL_RECOVERY.

    Text is sent until JSON or a call starts. The rest is kept in its original
    order for finalize(), which can then see the text around a call. A line
    that could still be a broken marker is held until the next line begins.
    """

    def __init__(self, known_tool_names: set) -> None:
        self._known = known_tool_names
        self._reset()

    def _reset(self) -> None:
        self._thinking = False
        self._tail = ""                         # a possible tag at the end of the text
        self._marker = ""                       # a complete line that may be a marker
        self._deferred: list[str] | None = None
        self._line_open = False                 # part of this line was already sent
        self._start_line()

    def _start_line(self) -> None:
        self._line: list[str] = []
        self._word = 0                          # length of the first word
        self._spaced = False                    # the first word is complete

    def feed(self, token: str) -> str:
        if not token:
            return ""
        if self._deferred is not None:
            self._deferred.append(token)
            return ""
        text, pos, self._tail = self._tail + token, 0, ""
        out: list[str] = []
        while True:
            if self._thinking:
                tag, tags = _THOUGHT_END.search(text, pos), (_THINK_CLOSE,)
            else:
                tag, tags = _LINE_EVENT.search(text, pos), _BLOCK_TAGS
            end = tag.start() if tag else held_from(text, pos, tags)
            if self._thinking:
                out.append(text[pos:end])
            else:
                self._read_line(text[pos:end], out)
            if tag is None:
                self._tail = text[end:]
                break
            pos = tag.end()
            if tag[0] == _THINK_CLOSE:
                out.append(tag[0])
                self._thinking, self._line_open = False, True
            elif tag[0] == "\n":
                self._end_line(out)
            elif tag[0] == _THINK_OPEN:
                self._send_line(out)
                out.append(tag[0])
                self._thinking = True
            else:
                if tag[0] == _OPEN_TAG:     # its own marker is intact
                    out.append(self._marker)
                    self._marker = ""
                if self._word and (self._spaced or tag[0] == _OPEN_TAG):
                    self._send_line(out)    # a marker is one word, but may contain brackets
                    self._line_open = True
                self._deferred = [self._marker, *self._line, text[end:]]
                break
        return "".join(out)

    def _read_line(self, text: str, out: list[str]) -> None:
        """Hold the text only while the line can still be a marker."""
        if self._line_open:
            out.append(text)
            return
        self._line.append(text)
        if self._spaced or not self._word:
            text = text.lstrip(_LINE_SPACE)
        if not text:
            return
        out.append(self._marker)    # no JSON on the line after it
        self._marker = ""
        marker = not self._spaced and (self._word > 0 or text[0] not in '"}]')
        if marker:
            length = _WORD.match(text).end()
            self._word += length
            self._spaced = length < len(text)
            marker = self._word <= _MARKER_LENGTH and not text[length:].strip(_LINE_SPACE)
        if not marker:
            self._send_line(out)
            self._line_open = True

    def _end_line(self, out: list[str]) -> None:
        self._line.append("\n")
        line = "".join(self._line)
        if self._word and _marker_line(line):
            self._marker = line
            self._start_line()
        else:
            self._send_line(out)
        self._line_open = False

    def _send_line(self, out: list[str]) -> None:
        out += (self._marker, *self._line)
        self._marker = ""
        self._start_line()

    def finalize(self) -> tuple[str, list]:
        calls: list = []
        if self._deferred is None:
            text = "".join((self._marker, *self._line, self._tail))
        else:
            text, calls = _recover_calls("".join(self._deferred), self._known, self._line_open)
        self._reset()
        return text, calls


class ToolCallStreamFilter:
    """Streaming filter that holds back <tool_call>...</tool_call> blocks.

    feed(token) returns text that is safe to emit to the client now (i.e.
    provably not part of a tool-call block); everything held back is
    resolved by finalize(), which returns (remaining_text, tool_calls).
    known_tool_names turns on the recovery of missing or broken tags.
    """

    def __init__(self, known_tool_names: set | None = None) -> None:
        self._reader = (HermesRecoveryFilter(set(known_tool_names)) if known_tool_names else
                        ToolStreamParser(_OPEN_TAG, HermesCallScanner, (_THINK_OPEN, _THINK_CLOSE)))
        self.feed = self._reader.feed
        self.finalize = self._reader.finalize


def parse_tool_calls(text: str, known_tool_names: set | None = None,
                     *, strip: bool = True) -> tuple[str, list]:
    """Extracts <tool_call> blocks from generated text.

    Returns (content_without_tool_calls, tool_calls) where tool_calls is a
    list of OpenAI-shaped {"id", "type", "function": {"name", "arguments"}}
    dicts. Invalid or conflicting fields leave the entire block in the text.
    """
    return parse_reply(ToolCallStreamFilter(known_tool_names), text, strip=strip)
