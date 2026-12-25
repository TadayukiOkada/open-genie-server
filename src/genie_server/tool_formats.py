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

`parse_tool_calls` and the filter are separate because streaming has to decide
what is safe to emit before the reply is complete.
"""

import json
import re

from . import tools as hermes

# --------------------------------------------------------------------- hermes


class HermesToolFormat:
    """Qwen3 and everything else we have seen: JSON inside <tool_call> tags.

    The implementation lives in tools.py, which predates this module and is
    exercised by most of the tool tests; this class is the seam, not a rewrite.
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

_CALL_OPEN = re.compile(r"<\|tool_call>call:([\w-][\w.-]*)\{")
_CALL_CLOSE = "<tool_call|>"


def _scan_call(text: str, brace_at: int):
    """End of the `{...}` body that starts at brace_at, quote- and nest-aware,
    or -1 if it never closes. The argument parser checks the syntax."""
    depth, i = 0, brace_at
    while i < len(text):
        if text.startswith(Q, i):
            end = text.find(Q, i + len(Q))
            if end < 0:
                return -1
            i = end + len(Q)
            continue
        c = text[i]
        if c in "{[":
            depth += 1
        elif c in "}]":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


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
_ARG_TOKEN = re.compile(
    rf'<\|"\|>(.*?)<\|"\|>|(?<=[{{,])\s*({_KEY_WORD}(?:[ \t]+{_KEY_WORD})*)(?=\s*:)|"', re.S)


def _quote_arg_token(match: re.Match) -> str:
    value, key = match.groups()
    if value is not None:
        return json.dumps(value)
    if key is not None:
        return json.dumps(key)
    raise ValueError("unexpected quote in Gemma tool call")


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
    def parse_tool_calls(text: str, known_tool_names=None):
        """(content, calls).

        known_tool_names is the TOOL_CALL_RECOVERY signal (app.py passes it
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
        text = text or ""
        calls, spans, pos = [], [], 0
        while True:
            match = _CALL_OPEN.search(text, pos)
            if not match:
                break
            body_end = _scan_call(text, match.end() - 1)
            if body_end < 0:
                # Ran off the end mid-body: a generation cut short by
                # max_tokens, not a call. Leave it in the content.
                break
            end = body_end + 1
            if text.startswith(_CALL_CLOSE, end):
                end += len(_CALL_CLOSE)
            elif not known_tool_names:
                # Unterminated, and recovery is off: leave it as text so the
                # caller sees what the model actually emitted.
                pos = end
                continue
            try:
                body = text[match.end() - 1:body_end + 1]
                args = hermes.load_tool_object(_ARG_TOKEN.sub(_quote_arg_token, body))
            except (ValueError, RecursionError):
                # Never salvage part of a call or overwrite a conflicting value.
                pos = end
                continue
            calls.append(hermes.build_call(match.group(1), args))
            spans.append((match.start(), end))
            pos = end

        content = text
        for start, end in reversed(spans):
            content = content[:start] + content[end:]
        return content.strip(), calls

    @staticmethod
    def stream_filter(known_tool_names=None):
        return BufferedStreamFilter(Gemma4ToolFormat, known_tool_names)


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
_QX_CALL = re.compile(r"<tool_call>\s*<function=([^>\n]+)>(.*?)</function>\s*</tool_call>", re.S)
_QX_PARAM = re.compile(r"<parameter=([^<>\n]+)>\n?(.*?)\n?</parameter>", re.S)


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

    def bind(self, tools: list) -> "Qwen3XmlToolFormat":
        """A copy that knows this request's parameter types (see the class doc)."""
        schemas = {}
        for t in tools or []:
            fn = t.get("function") if isinstance(t, dict) else None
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

    def _value(self, name: str, key: str, raw: str):
        schema = self._schemas.get(name, {}).get(key)
        kinds = _schema_types(schema.get("type")) if isinstance(schema, dict) else set()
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

    def parse_tool_calls(self, text: str, known_tool_names=None):
        """(content, calls). A call is only taken whole (opening and closing
        tags); anything else stays in the content as the model wrote it."""
        text = text or ""
        calls = []

        def replace(match):
            name = match.group(1).strip()
            body = match.group(2)
            # Consume the whole body before publishing a call. A missing
            # closing tag can otherwise swallow the next parameter.
            values = {}
            end = 0
            for param in _QX_PARAM.finditer(body):
                key, value = param.group(1).strip(), param.group(2)
                if (not key or body[end:param.start()].strip()
                        or "<parameter=" in value
                        or (key in values and values[key] != value)):
                    return match.group(0)
                values[key] = value
                end = param.end()
            if not name or body[end:].strip():
                return match.group(0)
            try:
                args = {key: self._value(name, key, value) for key, value in values.items()}
            except (ValueError, RecursionError):
                # Never turn a broken JSON argument into a string or a partial call.
                return match.group(0)
            calls.append(hermes.build_call(name, args))
            return ""

        content = _QX_CALL.sub(replace, text)
        return content.strip(), calls

    def stream_filter(self, known_tool_names=None):
        return BufferedStreamFilter(self, known_tool_names)


# ------------------------------------------------------------------ streaming


class BufferedStreamFilter:
    """Streaming for a dialect with no incremental filter of its own.

    Holds the whole reply and resolves it in finalize(), so the client gets
    correct content and tool_calls but no text until generation ends. That is
    a worse experience than the Hermes filter, which releases prose as soon as
    it can prove it is not part of a call — but it is the same result, and it
    is what makes a new dialect usable the day it is written instead of
    waiting for a bespoke state machine.

    Same interface as tools.ToolCallStreamFilter.
    """

    def __init__(self, fmt, known_tool_names=None):
        self._fmt = fmt
        self._known = known_tool_names
        self._buf = ""

    def feed(self, text: str) -> str:
        self._buf += text
        return ""

    def finalize(self):
        return self._fmt.parse_tool_calls(self._buf, self._known)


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
