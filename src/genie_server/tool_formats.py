"""Tool-call dialects: how a model family declares and emits function calls.

OpenAI's `tools` are a wire format, not a prompt format. Every model family
has been trained on its own way of receiving declarations and emitting calls,
and they do not resemble each other:

    Hermes (Qwen3, ...)   <tool_call>{"name": "f", "arguments": {"a": 1}}</tool_call>
    gemma4                <|tool_call>call:f{a:1}<tool_call|>
    qwen3_xml (Qwen3.5)   <tool_call>\n<function=f>\n<parameter=a>\n1\n</parameter>\n</function>\n</tool_call>

The second is not JSON: strings are wrapped in a `<|"|>` delimiter, keys come
in dictsort order, and type names are Gemini-flavoured (OBJECT, NUMBER). A
configuration file can pick between dialects; it cannot describe one, which is
why this is a registry of implementations rather than a schema. Adding a family
means writing a class here — the same shape `vlm_specs/` uses for VLMs.

Each dialect supplies four things:

    render_tools_block(tools)          declarations, appended to the system turn
    format_tool_call_for_prompt(call)  one call rendered back for a follow-up turn
    parse_tool_calls(text, known)      (content, calls) out of a finished reply
    stream_filter(known)               feed()/finalize() over a live stream

Both parse through the same filter: tool_parser.ToolStreamParser separates text,
reasoning and calls, and the dialect's CallScanner reads one call. A finished
reply is fed to it in one piece, so it cannot be read differently from a stream.
"""

import json
import re

from . import tools as hermes
from .tool_parser import (Block, CallScanner, ToolStreamParser, any_of, parse_reply,
                          split_leading_thought, starts_tag)

# --------------------------------------------------------------------- hermes


class HermesToolFormat:
    """Qwen3 and everything else we have seen: JSON inside <tool_call> tags.

    The implementation lives in tools.py, together with the recovery of broken
    markers.
    """

    name = "hermes"

    render_tools_block = staticmethod(hermes.render_tools_block)
    format_tool_call_for_prompt = staticmethod(hermes.format_tool_call_for_prompt)
    parse_tool_calls = staticmethod(hermes.parse_tool_calls)

    @staticmethod
    def stream_filter(known_tool_names=None):
        return hermes.ToolCallStreamFilter(known_tool_names)


# --------------------------------------------------------------------- gemma4

Q = '<|"|>'   # gemma4's string delimiter (token 52)

_G4_OPEN = "<|tool_call>"
_G4_CLOSE = "<tool_call|>"


def _fmt_arg(value, escape_keys=True) -> str:
    """Google's format_argument(): a value in gemma4's own notation."""
    if isinstance(value, str):
        return f"{Q}{value}{Q}"
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, dict):
        parts = []
        for k, v in sorted(value.items()):
            key = f"{Q}{k}{Q}" if escape_keys else str(k)
            parts.append(f"{key}:{_fmt_arg(v, escape_keys)}")
        return "{" + ",".join(parts) + "}"
    if isinstance(value, (list, tuple)):
        return "[" + ",".join(_fmt_arg(v, escape_keys) for v in value) + "]"
    if value is None:
        return "null"
    return str(value)


def _fmt_key(key: str) -> str:
    """Keep ordinary identifiers bare. Quote separators like those in nested keys."""
    return key if re.fullmatch(r"[\w.-]+", key) else _fmt_arg(key)


def _schema_types(kind) -> set[str]:
    """Treat a single type and a union uniformly when deciding how to handle a value."""
    names = [kind] if isinstance(kind, str) else (kind or [])
    return {name.lower() for name in names}


def _fmt_type(kind) -> str:
    """Use Gemma's string or list notation at every level of the declaration."""
    return _fmt_arg(kind.upper() if isinstance(kind, str) else [t.upper() for t in kind])


def _fmt_params(properties: dict) -> str:
    """Google's format_parameters(). One entry per property, dictsort order."""
    out = []
    # Inside "properties" every key is an argument name, including "type".
    for name, value in sorted(properties.items()):
        key = _fmt_key(name)
        if isinstance(value, bool):
            out.append(f"{key}:{_fmt_arg(value)}")
            continue
        body = []
        if value.get("description"):
            body.append(f"description:{Q}{value['description']}{Q}")
        if value.get("nullable"):
            body.append("nullable:true")

        kind = value.get("type")
        kinds = _schema_types(kind)
        if "string" in kinds and value.get("enum"):
            body.append(f"enum:{_fmt_arg(value['enum'])}")
        if "object" in kinds:
            body.append("properties:{" + _fmt_params(value.get("properties", {})) + "}")
            if value.get("required"):
                body.append("required:" + _fmt_arg(value["required"]))
        if "array" in kinds and "items" in value:
            body.append("items:" + _fmt_items(value["items"]))
        if kind:
            body.append("type:" + _fmt_type(kind))
        out.append(f"{key}:{{" + ",".join(body) + "}")
    return ",".join(out)


def _fmt_items(schema) -> str:
    if isinstance(schema, list):
        return "[" + ",".join(_fmt_items(item) for item in schema) + "]"
    if isinstance(schema, bool):
        return _fmt_arg(schema)
    fields = []
    for key, value in sorted(schema.items()):
        if value is None:
            continue
        if key == "properties":
            text = "{" + _fmt_params(value) + "}"
        elif key == "items":
            text = _fmt_items(value)
        elif key == "type":
            text = _fmt_type(value)
        else:
            text = _fmt_arg(value)
        fields.append(f"{key}:{text}")
    return "{" + ",".join(fields) + "}"


def _fmt_declaration(tool: dict) -> str:
    """Google's format_function_declaration().

    Type names are uppercased rather than mapped: an OpenAI client sends JSON
    Schema types (object, string, number, integer, boolean, array), and
    uppercasing those gives exactly the names gemma4 was trained on. A
    non-OpenAI schema with its own type vocabulary would need mapping first —
    examples/bfcl does that, since Gorilla calls an object a "dict".
    """
    fn = tool.get("function", tool)
    out = (f"declaration:{fn.get('name', '')}"
           f"{{description:{Q}{fn.get('description', '')}{Q}")

    params = fn.get("parameters") or {}
    if params:
        inner = []
        if params.get("properties"):
            inner.append("properties:{" + _fmt_params(params["properties"]) + "}")
        if params.get("required"):
            inner.append("required:[" + ",".join(
                f"{Q}{i}{Q}" for i in params["required"]) + "]")
        if params.get("type"):
            inner.append("type:" + _fmt_type(params["type"]))
        out += ",parameters:{" + ",".join(inner) + "}"

    return out + "}"


# Gemma uses JSON containers with unquoted keys and <|"|> strings. Match a
# whole string first so braces, commas and colons in its value stay literal.
# Also read bare multiword names from older prompts, e.g. {postal code:...}.
_KEY_WORD = r'[^\s{}\[\],:<"]+'
_BARE_KEY = re.compile(rf'(?<=[{{,])\s*({_KEY_WORD}(?:[ \t]+{_KEY_WORD})*)(?=\s*:)')
_ARG_TOKEN = re.compile(rf'<\|"\|>(.*?)<\|"\|>|{_BARE_KEY.pattern}|"', re.S)


def _quote_arg_token(match: re.Match) -> str:
    value, key = match.groups()
    if value is not None:
        return json.dumps(value)
    if key is not None:
        return json.dumps(key)
    raise ValueError("unexpected quote in Gemma tool call")


class Gemma4CallScanner(CallScanner):
    """<|tool_call>call:NAME{...}<tool_call|>

    Only gemma4's own string delimiter protects a marker in an argument.
    Quotation marks and apostrophes are ordinary characters of an unquoted
    value. A body whose brackets do not match runs to its end marker.
    """

    _PREFIX = "call:"
    _START = re.compile(r"call:[\w-]")
    _NAME_END = re.compile(r"[^\w.-]")
    _BODY = re.compile(r'<\|"\|>|<tool_call\|>|[{}\[\]]')
    _BROKEN = re.compile(r'<\|"\|>|<tool_call\|>')
    _STRING = re.compile(re.escape(Q))

    def __init__(self, recovery: bool = False) -> None:
        super().__init__(_G4_OPEN)
        self._recovery = recovery
        self._name: list[str] = []
        self._body: list[str] = []
        self._closers: list[str] = []   # of the brackets still open
        self._broken = False
        self._end = 0                   # just after the closing brace

    def _header(self, text: str, pos: int) -> int | Block | None:
        start = text[pos:pos + len(self._PREFIX) + 1]
        if len(start) <= len(self._PREFIX) and self._PREFIX.startswith(start) and not self._final:
            return self._wait(text, pos)
        if not self._START.match(start):
            return self._reject_opening()
        self._read = self._read_name
        return pos + len(self._PREFIX)

    def _read_name(self, text: str, pos: int) -> int | Block | None:
        end = self._NAME_END.search(text, pos)
        self._name.append(text[pos:end.start() if end else len(text)])
        if end is None and not self._final:
            return self._wait(text, len(text))
        if end is None or end[0] != "{":
            return self._reject_opening()
        self._read = self._read_body
        return end.start()

    def _read_body(self, text: str, pos: int) -> int | Block | None:
        token = (self._BROKEN if self._broken else self._BODY).search(text, pos)
        end = token.end() if token else self._text_until(text, pos, (Q, _G4_CLOSE))
        self._body.append(text[pos:end])
        if token is None:
            return self._reject(end) if self._final else self._wait(text, end)
        if token[0] == _G4_CLOSE:
            return self._reject(end)
        if token[0] == Q:
            self._read = self._read_string
        elif token[0] in "{[":
            self._closers.append("}" if token[0] == "{" else "]")
        elif token[0] != self._closers.pop():
            self._broken = True
        elif not self._closers:
            self._end = self._base + end
            self._read = self._read_close
        return end

    def _read_string(self, text: str, pos: int) -> int | Block | None:
        quote = self._STRING.search(text, pos)
        end = quote.end() if quote else self._text_until(text, pos, (Q,))
        self._body.append(text[pos:end])
        if quote is None:
            return self._reject(end) if self._final else self._wait(text, end)
        self._read = self._read_body
        return end

    def _read_close(self, text: str, pos: int) -> int | Block | None:
        if starts_tag(text, pos, _G4_CLOSE) and not self._final:
            return self._wait(text, pos)
        closed = text.startswith(_G4_CLOSE, pos)
        return Block(self._end + len(_G4_CLOSE) if closed else self._end,
                     self._decode() if closed or self._recovery else None)

    def _decode(self) -> dict | None:
        try:
            args = hermes.load_tool_object(_ARG_TOKEN.sub(_quote_arg_token, "".join(self._body)))
        except (ValueError, RecursionError):
            # Never salvage part of a call or overwrite a conflicting value.
            return None
        return hermes.build_call("".join(self._name), args)


class Gemma4ToolFormat:
    """gemma4's native tool tokens.

    Ported from examples/bfcl/gemma4_fc_handler.py, which mirrors Google's own
    template (llama.cpp's google-gemma-4-31B-it-interleaved.jinja, macros
    format_function_declaration / format_parameters / format_argument) and was
    validated against a leaderboard before this existed.
    """

    name = "gemma4"

    @staticmethod
    def render_tools_block(tools: list) -> str:
        """Declarations for the system turn. gemma4 keeps `system` as its own
        turn (see templates.py), which is where these belong."""
        out = ""
        for tool in tools or []:
            if not isinstance(tool, dict) or tool.get("type", "function") != "function":
                continue
            out += "<|tool>" + _fmt_declaration(tool) + "<tool|>"
        return ("\n" + out) if out else ""

    @staticmethod
    def format_tool_call_for_prompt(tool_call: dict) -> str:
        """One assistant tool_call rendered back the way the model emits it,
        for the follow-up turn of a round trip."""
        from .templates import UnrenderableMessageError
        fn = tool_call.get("function") if isinstance(tool_call, dict) else None
        if not isinstance(fn, dict):
            raise UnrenderableMessageError(
                f"a tool_call must be an object with a 'function' object, "
                f"got {tool_call!r}")
        args = hermes.history_arguments(fn)
        body = ",".join(f"{_fmt_key(k)}:{_fmt_arg(v)}" for k, v in sorted(args.items()))
        return f"<|tool_call>call:{fn.get('name', '')}{{{body}}}<tool_call|>"

    @staticmethod
    def stream_filter(known_tool_names=None):
        """known_tool_names is the TOOL_CALL_RECOVERY signal (app.py passes it
        only when that is on). Here it gates one repair: accepting a call
        whose closing `<tool_call|>` never arrived. That is a real thing
        gemma4-e2b does — often — but a model that will not close its own
        call is a model with a defect, the same kind as one that mangles the
        opening marker, and a leaderboard counts both as failures (see the
        BFCL notes in examples/bfcl). Recovering it by default would make the
        bundle measure better here than through /v1/completions, which has no
        recovery to apply: the endpoint-dependent score TOOL_CALL_RECOVERY
        was turned off to stop producing.
        """
        return ToolStreamParser(_G4_OPEN, lambda: Gemma4CallScanner(bool(known_tool_names)))

    @staticmethod
    def parse_tool_calls(text: str, known_tool_names=None, *, strip: bool = True):
        return parse_reply(Gemma4ToolFormat.stream_filter(known_tool_names), text, strip=strip)


# ------------------------------------------------------------------ qwen3_xml

_QX_INSTRUCTIONS = (
    "\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
    "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n"
    "</parameter>\n<parameter=example_parameter_2>\nThis is the value for the second parameter\n"
    "that can span\nmultiple lines\n</parameter>\n</function>\n</tool_call>\n\n<IMPORTANT>\n"
    "Reminder:\n- Function calls MUST follow the specified format: an inner <function=...></function> "
    "block must be nested within <tool_call></tool_call> XML tags\n- Required parameters MUST be "
    "specified\n- You may provide optional reasoning for your function call in natural language "
    "BEFORE the function call, but NOT after\n- If there is no function call available, answer the "
    "question like normal with your current knowledge and do not tell the user about function calls\n"
    "</IMPORTANT>")


def split_qwen_reasoning(content: str) -> tuple[str, str]:
    """Split the template's leading thought where the reply parser would end it."""
    return split_leading_thought(content)


def _xml_types(schema) -> set[str]:
    """Read explicit argument type hints, including nullable alternatives.

    A direct type constrains the whole value. Without one, only infer
    types if every possible branch supplies a hint. An unconstrained
    branch or unresolved reference could allow other representations.
    """
    if not isinstance(schema, dict):
        return set()
    if "type" in schema:
        return _schema_types(schema["type"])
    if ("anyOf" in schema) == ("oneOf" in schema):
        return set()
    kinds = set()
    for branch in schema.get("anyOf", schema.get("oneOf")):
        if branch is False:
            continue
        types = _xml_types(branch)
        if not types:
            return set()
        kinds.update(types)
    return kinds


class Qwen3XmlCallScanner(CallScanner):
    """<tool_call><function=NAME><parameter=KEY>VALUE</parameter>...</function></tool_call>

    The value of a complete parameter is literal text. A parameter is
    unfinished if the next parameter or the end of the call comes before
    </parameter>. Reasoning that starts inside it is then real, but a
    <tool_call> in it is still part of the value.

    After a syntax error the block remains text up to </tool_call>, to
    reasoning or to an independent call. Complete parameters stay literal.
    """

    _NON_SPACE = re.compile(r"\S")
    _NAME_END = re.compile(r"[<>\r\n]")
    _TAGS = ("<parameter=", "</function>", "</tool_call>", "<think>", "<tool_call>")
    _TAG = any_of(_TAGS)
    _VALUE_TAGS = ("</parameter>", "<parameter=", "</function>", "<think>")
    _VALUE_TAG = any_of(_VALUE_TAGS)

    def __init__(self, decode) -> None:
        super().__init__("<tool_call>")
        self._decode = decode
        self._name: list[str] = []
        self._key: list[str] = []
        self._value: list[str] = []
        self._params: list[tuple[str, str]] = []
        self._thought: int | None = None    # the first <think> in the current value
        self._end = 0                       # just after </function>
        self._broken = False
        self._in_unfinished = False         # inside a value that never ended

    def _next_tag(self, text: str, pos: int) -> tuple[int, str | None]:
        """Skip whitespace. "" means other text, None an unfinished tag or the end."""
        first = self._NON_SPACE.search(text, pos)
        if first is None:
            return len(text), None
        pos = first.start()
        if tag := self._TAG.match(text, pos):
            return pos, tag[0]
        partial = not self._final and any(starts_tag(text, pos, tag) for tag in self._TAGS)
        return pos, None if partial else ""

    def _header(self, text: str, pos: int) -> int | Block | None:
        first = self._NON_SPACE.search(text, pos)
        pos = first.start() if first else len(text)
        if starts_tag(text, pos, "<function=") and not self._final:
            return self._wait(text, pos)
        if not text.startswith("<function=", pos):
            return self._reject_opening()
        self._read = self._read_name
        return pos + len("<function=")

    def _read_name(self, text: str, pos: int) -> int | Block | None:
        end = self._NAME_END.search(text, pos)
        self._name.append(text[pos:end.start() if end else len(text)])
        if end is None:
            return self._reject_opening() if self._final else self._wait(text, len(text))
        if end[0] == ">":
            self._read = self._read_function
            return end.end() if "".join(self._name).strip() else self._reject_opening()
        if starts_tag(text, end.start(), "<parameter=") and not self._final:
            return self._wait(text, end.start())
        if not text.startswith("<parameter=", end.start()):
            return self._reject(end.start())
        return self._skip_broken(end.start())

    def _read_function(self, text: str, pos: int) -> int | Block | None:
        """Between parameters."""
        pos, tag = self._next_tag(text, pos)
        if tag is None:
            return self._reject(len(text)) if self._final else self._wait(text, pos)
        if tag == "<parameter=":
            return self._start_parameter(pos)
        if tag == "</function>":
            self._end = self._base + pos + len(tag)
            self._read = self._read_close
            return pos + len(tag)
        if tag:
            return self._reject(pos + len(tag) if tag == "</tool_call>" else pos)
        return self._skip_broken(pos)

    def _start_parameter(self, pos: int) -> int:
        self._key, self._value, self._thought = [], [], None
        self._read = self._read_key
        return pos + len("<parameter=")

    def _read_key(self, text: str, pos: int) -> int | Block | None:
        end = self._NAME_END.search(text, pos)
        self._key.append(text[pos:end.start() if end else len(text)])
        if end is None:
            return self._reject(len(text)) if self._final else self._wait(text, len(text))
        if end[0] != ">":
            return self._skip_broken(end.start())
        self._read = self._read_value
        return end.end()

    def _read_value(self, text: str, pos: int) -> int | Block | None:
        tag = self._VALUE_TAG.search(text, pos)
        end = tag.start() if tag else self._text_until(text, pos, self._VALUE_TAGS)
        self._value.append(text[pos:end])
        if tag is None:
            return self._unfinished(end) if self._final else self._wait(text, end)
        if tag[0] == "<parameter=":
            if self._thought is not None:
                return self._unfinished(end)
            self._in_unfinished = True
            return self._skip_broken(end)
        if tag[0] == "</parameter>":
            self._params.append(("".join(self._key), "".join(self._value)))
            self._in_unfinished = False
            self._read = self._read_broken if self._broken else self._read_function
            return tag.end()
        if tag[0] == "</function>":
            self._read = self._read_value_close
        elif self._thought is None:
            self._thought = self._base + end
        self._value.append(tag[0])
        return tag.end()

    def _read_value_close(self, text: str, pos: int) -> int | Block | None:
        """</function> in a value is literal unless </tool_call> follows."""
        start, tag = self._next_tag(text, pos)
        self._value.append(text[pos:start])
        if tag is None and not self._final:
            return self._wait(text, start)
        if tag == "</tool_call>":
            return self._unfinished(start + len(tag))
        self._read = self._read_value
        return start

    def _unfinished(self, end: int) -> Block:
        return self._reject(end) if self._thought is None else Block(self._thought)

    def _read_close(self, text: str, pos: int) -> int | Block | None:
        pos, tag = self._next_tag(text, pos)
        if tag is None and not self._final:
            return self._wait(text, pos)
        if tag != "</tool_call>":
            return Block(self._end)
        return Block(self._base + pos + len(tag),
                     self._decode("".join(self._name).strip(), self._params))

    def _skip_broken(self, pos: int) -> int:
        self._broken = True
        self._read = self._read_broken
        return pos

    def _read_broken(self, text: str, pos: int) -> int | Block | None:
        tag = self._TAG.search(text, pos)
        if tag is None:
            end = self._text_until(text, pos, self._TAGS)
            return self._reject(end) if self._final else self._wait(text, end)
        if tag[0] == "<parameter=":
            return self._start_parameter(tag.start())
        if tag[0] == "</function>":
            self._in_unfinished = False
        elif tag[0] == "</tool_call>":
            return self._reject(tag.end())
        elif tag[0] == "<think>" or not self._in_unfinished:
            return self._reject(tag.start())
        return tag.end()


class Qwen3XmlToolFormat:
    """Qwen3.5's tool dialect (the Qwen3-Coder XML form), from the model's own
    chat_template.jinja: the declarations are JSON lines inside <tools>, placed
    BEFORE the system prompt, and a call is

        <tool_call>
        <function=NAME>
        <parameter=KEY>
        VALUE
        </parameter>
        </function>
        </tool_call>

    VALUE is the template's rendering: JSON for an object or array, the plain
    string otherwise. Reading it back needs the parameter's declared type
    (a string "007" must stay a string, an integer 7 must not); bind() gives
    the format the request's tool schemas, and without them only objects and
    arrays are decoded.
    """

    name = "qwen3_xml"
    tools_before_system = True   # templates.prepare_messages: block first, then the system text

    def __init__(self, schemas: dict | None = None):
        self._schemas = schemas or {}
        self._types: dict[str, dict[str, set[str]]] = {}

    def bind(self, tools: list) -> "Qwen3XmlToolFormat":
        """A copy that knows this request's parameter types (see the class doc)."""
        schemas = {}
        for t in tools or []:
            # The API accepts both wrapped and flat function declarations.
            fn = t.get("function", t) if isinstance(t, dict) else None
            if isinstance(fn, dict) and isinstance(fn.get("name"), str):
                props = (fn.get("parameters") or {}).get("properties") or {}
                schemas[fn["name"]] = props if isinstance(props, dict) else {}
        return Qwen3XmlToolFormat(schemas)

    @staticmethod
    def render_tools_block(tools: list) -> str:
        lines = "".join("\n" + json.dumps(t, ensure_ascii=False) for t in tools or [])
        return ("# Tools\n\nYou have access to the following functions:\n\n<tools>" + lines
                + "\n</tools>" + _QX_INSTRUCTIONS)

    @staticmethod
    def format_tool_call_for_prompt(tool_call: dict) -> str:
        from .templates import UnrenderableMessageError
        fn = tool_call.get("function") if isinstance(tool_call, dict) else None
        if not isinstance(fn, dict):
            raise UnrenderableMessageError(
                f"a tool_call must be an object with a 'function' object, got {tool_call!r}")
        args = hermes.history_arguments(fn)
        out = f"<tool_call>\n<function={fn.get('name', '')}>\n"
        for key, value in args.items():
            text = json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else str(value)
            out += f"<parameter={key}>\n{text}\n</parameter>\n"
        return out + "</function>\n</tool_call>"

    @staticmethod
    def _value(kinds: set[str], raw: str):
        text = raw.strip()
        if "null" in kinds and text in ("null", "None"):
            return None
        # XML has no string delimiters. When a string is allowed, preserve
        # the literal text (including leading zeroes) instead of guessing.
        if "string" in kinds:
            return raw
        if not kinds:
            return hermes.load_tool_value(text) if text.startswith(("{", "[")) else raw
        if "boolean" in kinds and text.lower() in ("true", "false"):
            return text.lower() == "true"
        if kinds & {"integer", "number"} and re.fullmatch(r"[+-]?[0-9]+", text):
            return int(text)
        value = hermes.load_tool_value(text)
        if "number" in kinds and type(value) in (int, float):
            return value
        if "object" in kinds and isinstance(value, dict):
            return value
        if "array" in kinds and isinstance(value, list):
            return value
        raise ValueError("value does not match the declared XML argument type")

    def _decode_params(self, name: str, params: list[tuple[str, str]]) -> dict | None:
        """Only publish a call after validating the entire parameter list."""
        values: dict[str, str] = {}
        for key, raw in params:
            # The template puts the value on lines of its own.
            key, value = key.strip(), raw.removeprefix("\n").removesuffix("\n")
            if not key or values.setdefault(key, value) != value:
                return None
        schemas = self._schemas.get(name, {})
        types = self._types.setdefault(name, {}) if schemas else {}
        try:
            for key in values:
                # Resolve a declared argument once per request, however often it is used.
                if key not in types and schemas.get(key) is not None:
                    types[key] = _xml_types(schemas[key])
            args = {key: self._value(types.get(key, set()), value) for key, value in values.items()}
        except (ValueError, RecursionError):
            # Never turn a broken JSON argument into a string or a partial call.
            return None
        return hermes.build_call(name, args)

    def stream_filter(self, known_tool_names=None):
        return ToolStreamParser("<tool_call>", lambda: Qwen3XmlCallScanner(self._decode_params),
                                ("<think>", "</think>"))

    def parse_tool_calls(self, text: str, known_tool_names=None, *, strip: bool = True):
        return parse_reply(self.stream_filter(known_tool_names), text, strip=strip)


# ------------------------------------------------------------------- registry

# Hermes and gemma4 are used as classes (static methods); qwen3_xml as an instance,
# because bind() hands each request a copy that carries the request's tool schemas.
FORMATS = {f.name: f for f in (HermesToolFormat, Gemma4ToolFormat, Qwen3XmlToolFormat())}
DEFAULT_FORMAT = HermesToolFormat.name


def detect(chat_template: str) -> str:
    """Which dialect a slot should use, derived from the chat template it
    already detected.

    Deriving it rather than matching model names again keeps the two in step:
    a bundle that renders as gemma4 turns also speaks gemma4 tool tokens, and
    there is no way to configure a combination that cannot exist.
    """
    if chat_template == "gemma4":
        return "gemma4"
    if chat_template == "qwen3_5":
        return Qwen3XmlToolFormat.name
    return DEFAULT_FORMAT


def get(name: str):
    """Dialect by name, falling back to Hermes for an unknown one — the same
    permissive rule chat templates follow."""
    return FORMATS.get(name or "", HermesToolFormat)
