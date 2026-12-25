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
import uuid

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


class _CallEnd:
    """Locate a closing tag outside JSON strings, resuming as the buffer grows."""

    def __init__(self, start: int = 0) -> None:
        self.start = self.pos = start
        self.quoted = False

    def _boundary(self, text: str) -> int:
        while self.pos < len(text):
            ch = text[self.pos]
            if ch == '"':
                self.quoted = not self.quoted
            elif self.quoted and ch == "\\":
                # Skip the escaped character even if it arrives in the next token.
                self.pos += 2
                continue
            elif not self.quoted and ch == "<":
                # An independent opener also ends an incomplete block.
                if text.startswith((_CLOSE_TAG, _OPEN_TAG), self.pos):
                    return self.pos
                if len(text) - self.pos < len(_CLOSE_TAG):
                    suffix = text[self.pos:]
                    if _CLOSE_TAG.startswith(suffix) or _OPEN_TAG.startswith(suffix):
                        break
            self.pos += 1
        return -1

    def read(self, text: str, *, final: bool) -> tuple[int, dict | None]:
        """Return the end offset and the decoded call. -1 means still incomplete."""
        boundary = self._boundary(text)
        if boundary == -1 and not (final and self.quoted):
            return -1, None
        if boundary != -1 and text.startswith(_CLOSE_TAG, boundary):
            obj = _decode_call(text[self.start:boundary].strip())
            if obj is not None:
                return boundary + len(_CLOSE_TAG), obj

        # A broken quote can hide a real boundary and make a literal tag in
        # a later call look structural. Only once the block is known to be
        # invalid, let the next independent call start with fresh quote state.
        limit = len(text) if boundary == -1 else boundary + len(_CLOSE_TAG)
        close = text.find(_CLOSE_TAG, self.start, limit)
        opening = text.find(_OPEN_TAG, self.start, close if close != -1 else limit)
        if opening != -1:
            return opening, None
        if close != -1:
            return close + len(_CLOSE_TAG), None
        return boundary, None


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


def load_tool_value(text: str):
    """Check finite numbers and duplicate keys even inside arrays and objects."""
    return json.loads(text, object_pairs_hook=_unique_fields,
                      parse_float=_finite_number, parse_constant=_finite_number)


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


def _recover_unterminated(content: str, tool_calls: list) -> str:
    """Try the unterminated suffix starting at its actual opening tag.
    TOOL_CALL_RECOVERY gates this; the caller only calls it when that is on.

    Small models drop the closing tag and emit EOS straight after the JSON --
    observed on qwen3_0_6b w4a16, where the same prompt emits the closing tag
    or not depending on wording. Once generation has stopped there is nothing
    ambiguous left: an opening tag with no closer, followed by a complete JSON
    object with a name and arguments at the end of the text is a tool call.

    Recoverable is not the same as harmless, which is why it is behind the
    flag rather than always on. A model that will not terminate its own call
    has a defect of the same kind as one that mangles the opening marker, and
    repairing it here would make the bundle score better on
    /v1/chat/completions than on /v1/completions, which has no recovery to
    apply -- the endpoint-dependent score the flag defaults off to avoid.

    Anything that does not parse is left in the content untouched, so a
    generation cut off mid-JSON by max_tokens still surfaces as text.
    """
    payload = content[len(_OPEN_TAG):].strip()
    obj = _decode_call(payload)
    if obj is None:
        logger.warning("Unterminated <tool_call> block left in content: %.120s",
                       payload)
        return content
    tool_calls.append(_build_call(obj))
    return ""


def _json_object_spans(text: str, pos: int = 0):
    """Yields (start, end) of every balanced {...} run in `text`.

    Brace counting is string- and escape-aware, so a "}" inside an argument
    value does not end the object early. Runs that never balance are skipped.
    """
    i, n = pos, len(text)
    while i < n:
        if text[i] != "{":
            i += 1
            continue
        depth, j, in_str, esc = 0, i, False, False
        while j < n:
            c = text[j]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == '"':
                    in_str = False
            elif c == '"':
                in_str = True
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    yield i, j + 1
                    break
            j += 1
        if j >= n:          # never balanced — nothing further can either
            return
        i = j + 1


def _recovery_open(text: str, pos: int) -> int:
    """Skip literal openers inside bare JSON before a tagged call."""
    start = text.find(_OPEN_TAG, pos)
    if start == -1 or text.find("{", pos, start) == -1:
        return start
    for lo, hi in _json_object_spans(text, pos):
        if lo >= start:
            break
        if hi > start:
            try:
                json.loads(text[lo:hi])
            except (ValueError, RecursionError):
                break  # Ordinary prose can also contain braces.
            start = text.find(_OPEN_TAG, hi)
            if start == -1:
                break
    return start


def _marker_debris_span(text: str, start: int, end: int) -> tuple[int, int]:
    """Widens a recovered call's span over the mangled marker beside it.

    Whatever token the model emitted in place of "<tool_call>" sits on its own
    line next to the JSON, so a neighbouring line with no whitespace in it is
    taken as that marker and removed with the call. Prose does not look like
    that -- it has spaces -- but a genuine one-word line next to a tool call
    would be swallowed, which is the price of not showing the user "ФРАГМЕНТ".
    """
    lo = text.rfind("\n", 0, start) + 1          # start of the JSON's own line
    hi = text.find("\n", end)
    hi = len(text) if hi == -1 else hi + 1
    if text[lo:start].strip() or text[end:hi].strip():
        return start, end  # Keep surrounding prose on the same line.
    prev_end = lo - 1
    if prev_end > 0:
        prev_lo = text.rfind("\n", 0, prev_end) + 1
        line = text[prev_lo:prev_end]
        if line.strip() and not any(ch.isspace() for ch in line.strip()):
            lo = prev_lo
    nxt_end = text.find("\n", hi)
    nxt_end = len(text) if nxt_end == -1 else nxt_end
    line = text[hi:nxt_end]
    if line.strip() and not any(ch.isspace() for ch in line.strip()):
        hi = nxt_end + 1 if nxt_end < len(text) else len(text)
    return lo, hi


def _recover_unmarked(content: str, tool_calls: list,
                      known_tool_names: set) -> str:
    """Recovers a call whose <tool_call> marker never made it into the text.

    Two models on the SA8255P board produce a correct call body with a broken
    marker: qwen3_4b_instruct_2507 w4a16 replaces the <tool_call> token with
    Cyrillic ("ФРАГМЕНТ", "Флагорное", a different string per request) on half
    of its calls, and qwen3_0_6b omits the tags altogether and drops the JSON
    after its think block. Both are silent -- the caller gets prose and
    finish_reason "stop" where their code reads message.tool_calls.

    The discriminator is the tool name: only a JSON object whose "name" is one
    the caller actually declared in this request is taken. Bare JSON was
    deliberately left as text when only the closing tag was missing, because a
    model answering a question in JSON would be misread as calling a function;
    requiring the name to match a declared tool removes that.
    """
    spans = []
    for start, end in _json_object_spans(content):
        obj = _decode_call(content[start:end])
        if obj is None or obj["name"] not in known_tool_names:
            continue
        spans.append((_marker_debris_span(content, start, end), obj))

    if not spans:
        return content
    for (lo, hi), obj in spans:
        tool_calls.append(_build_call(obj))
        logger.info("Recovered an unmarked tool call for %r", obj["name"])
    out, prev = [], 0
    for (lo, hi), _ in spans:
        out.append(content[prev:lo])
        prev = hi
    out.append(content[prev:])
    return "".join(out)


def parse_tool_calls(text: str, known_tool_names: set | None = None,
                     *, strip: bool = True) -> tuple[str, list]:
    """Extracts <tool_call> blocks from generated text.

    Returns (content_without_tool_calls, tool_calls) where tool_calls is a
    list of OpenAI-shaped {"id", "type", "function": {"name", "arguments"}}
    dicts. Invalid or conflicting fields leave the entire block in the text.
    Recovery of missing or broken tags requires known_tool_names.

    Only recover bare objects naming a declared tool when recovery is
    enabled. Streaming callers keep whitespace at the join between prose
    already sent to the client and the buffered remainder.
    """
    tool_calls = []
    parts = []
    pos = 0
    while pos < len(text):
        start = _recovery_open(text, pos) if known_tool_names else text.find(_OPEN_TAG, pos)
        # Resolve unmarked text before the next tagged call, in source order.
        gap = text[pos:] if start == -1 else text[pos:start]
        if gap and known_tool_names:
            gap = _recover_unmarked(gap, tool_calls, known_tool_names)
        parts.append(gap)
        if start == -1:
            break
        end, obj = _CallEnd(start + len(_OPEN_TAG)).read(text, final=True)
        pos = len(text) if end == -1 else end
        if obj is not None:
            tool_calls.append(_build_call(obj))
            continue
        block = text[start:pos]
        if known_tool_names and not block.endswith(_CLOSE_TAG):
            block = _recover_unterminated(block, tool_calls)
        parts.append(block)
    content = "".join(parts)
    return (content.strip() if strip else content), tool_calls


class ToolCallStreamFilter:
    """Streaming filter that holds back <tool_call>...</tool_call> blocks.

    feed(token) returns text that is safe to emit to the client now (i.e.
    provably not part of a tool-call block); everything held back is
    resolved by finalize(), which returns (remaining_text, tool_calls).

    The filter is conservative: any buffer suffix that could still grow into
    "<tool_call>" is withheld until disambiguated, so clients never see a
    partial opening tag.
    """

    _OPEN = _OPEN_TAG

    def __init__(self, known_tool_names: set | None = None) -> None:
        self._buf = ""          # text not yet classified (emit vs. block)
        self._calls = []        # valid calls held until generation succeeds
        self._block: _CallEnd | None = None
        self._known = known_tool_names or None
        self._defer = False     # recovery mode needs the suffix in its original order
        self._line_open = False  # recovery mode has already emitted part of this line

    def _open_pos(self) -> int:
        """Index in _buf where a (possibly partial) _OPEN begins, else -1."""
        pos = self._buf.find(self._OPEN)
        if pos != -1:
            return pos
        # longest _buf suffix that is a prefix of _OPEN
        max_len = min(len(self._buf), len(self._OPEN) - 1)
        for n in range(max_len, 0, -1):
            if self._OPEN.startswith(self._buf[-n:]):
                return len(self._buf) - n
        return -1

    def _feed_recovery(self) -> str:
        """Stream safe prose until a possible marker or JSON body. Preserve the
        entire suffix so tagged and recovered calls are resolved together."""
        if self._defer:
            return ""
        pos = self._open_pos()
        if pos == -1:
            pos = len(self._buf)
        brace = self._buf.find("{", 0, pos)
        if brace != -1:
            pos = brace
        self._defer = self._buf.startswith((_OPEN_TAG, "{"), pos)

        safe = 0
        lines = self._buf[:pos].splitlines(keepends=True)
        for i, line in enumerate(lines):
            if not self._line_open:
                # A one-word line may be a mangled marker. Release it as
                # soon as the next line proves it doesn't introduce JSON.
                words = line.split(None, 1)
                if len(words) == 1 and (i + 1 == len(lines) or not lines[i + 1].strip()):
                    break
                if not words and not line.endswith("\n"):
                    break
            safe += len(line)
            self._line_open = not line.endswith("\n")
        prose, self._buf = self._buf[:safe], self._buf[safe:]
        return prose

    def feed(self, token: str) -> str:
        self._buf += token
        if self._known:
            return self._feed_recovery()
        return self._feed_tags()

    def _feed_tags(self, *, final: bool = False) -> str:
        emit = ""
        while True:
            if self._block is not None:
                end, obj = self._block.read(self._buf, final=final)
                if end == -1:
                    return emit
                if obj is None:
                    emit += self._OPEN + self._buf[:end]
                else:
                    self._calls.append(_build_call(obj))
                self._buf = self._buf[end:]
                self._block = None
                continue
            pos = self._open_pos()
            if pos == -1:
                emit += self._buf
                self._buf = ""
                return emit
            emit += self._buf[:pos]
            rest = self._buf[pos:]
            if not rest.startswith(self._OPEN):
                self._buf = rest
                return emit  # partial open tag — wait for more tokens
            self._buf = rest[len(self._OPEN):]
            self._block = _CallEnd()

    def finalize(self) -> tuple[str, list]:
        """Release complete calls and keep malformed blocks in the reply."""
        if self._known:
            text, self._buf = self._buf, ""
            self._defer = self._line_open = False
            # This suffix may start with the space after already emitted prose.
            return parse_tool_calls(text, self._known, strip=False)
        text = self._feed_tags(final=True)
        if self._block is not None:
            text += self._OPEN
        text += self._buf
        self._buf = ""
        self._block = None
        calls, self._calls = self._calls, []
        return text, calls
