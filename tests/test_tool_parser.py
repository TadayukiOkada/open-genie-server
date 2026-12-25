"""The reader shared by the tool-call dialects, with a toy dialect of its own.

The toy covers the ways a block can end, including two where the scanner only
finds out later that the block had already ended in an earlier chunk.
"""

import ast
import gc
import re
import sys
import tracemalloc
import types
from pathlib import Path

import pytest

from genie_server import tool_formats, tool_parser, tools
from genie_server.tool_parser import Block, CallScanner, ToolStreamParser, split_leading_thought


class ToyScanner(CallScanner):
    """<c>NAME</c> is a call. So is <c>NAME; whether or not </c> follows.

    A "!" rejects the block, back to the first <think> in it if there is one.
    """

    _TOKEN = re.compile(r"</c>|<think>|[;!]")

    def __init__(self):
        super().__init__("<c>")
        self._name = ""
        self._thought = self._end = None

    def _header(self, text, pos):
        if pos == len(text) and not self._final:
            return self._wait(text, pos)
        if not text[pos:pos + 1].isalpha():
            return self._reject_opening()
        self._read = self._body
        return pos

    def _call(self, length):
        return Block(length, {"name": self._name})

    def _body(self, text, pos):
        token = self._TOKEN.search(text, pos)
        end = token.start() if token else self._text_until(text, pos, ("</c>", "<think>"))
        self._name += text[pos:end]
        if token is None and not self._final:
            return self._wait(text, end)
        if token is None or token[0] == "!":
            return self._reject(token.end() if token else end) if self._thought is None else Block(self._thought)
        if token[0] == "</c>":
            return self._call(self._base + token.end())
        if token[0] == ";":
            self._end = self._base + token.end()
            self._read = self._after
        elif self._thought is None:
            self._thought = self._base + end
        return token.end()

    def _after(self, text, pos):
        if text.startswith("</c>", pos):
            return self._call(self._base + pos + len("</c>"))
        if tool_parser.starts_tag(text, pos, "</c>") and not self._final:
            return self._wait(text, pos)
        return self._call(self._end)


def _parser():
    return ToolStreamParser("<c>", ToyScanner, ("<think>", "</think>"))


def _read(parser, chunks):
    sent = "".join([parser.feed(chunk) for chunk in chunks])
    tail, calls = parser.finalize()
    return sent + tail, [call["name"] for call in calls]


CASES = [
    ("", "", []),
    ("plain text", "plain text", []),
    ("a <c>f</c> b", "a  b", ["f"]),
    ("<c>f</c><c>g</c>\n", "\n", ["f", "g"]),
    # The opening tag alone does not start a call.
    ("the <c> tag, then <c>f</c>.", "the <c> tag, then .", ["f"]),
    ("<c><c>f</c>", "<c>", ["f"]),
    ("a < b <c", "a < b <c", []),
    ("<c>unfinished", "<c>unfinished", []),
    ("<c>bad! <c>f</c>", "<c>bad! ", ["f"]),
    # Only </think> ends reasoning, the first one, and calls in it are text.
    ("<think><c>f</c> <think> </think><c>g</c>", "<think><c>f</c> <think> </think>", ["g"]),
    ("<think>open <c>f</c> </thi", "<think>open <c>f</c> </thi", []),
    ("</think><c>f</c>", "</think>", ["f"]),
    # The call ended before the text that proves it.
    ("<c>f;</c>x", "x", ["f"]),
    ("<c>f;x", "x", ["f"]),
    ("<c>f;</c", "</c", ["f"]),
    ("<c>f;<c>g;</think><c>h</c>", "</think>", ["f", "g", "h"]),
    # The rejected block hides a tag that has to be read again.
    ("<c>a<think>b!<c>f</c></think><c>g</c>", "<c>a<think>b!<c>f</c></think>", ["g"]),
    ("<c>a<think></think><c>g!<c>h</c>", "<c>a<think></think><c>g!", ["h"]),
    ("<c>a<think></think><c>g</c", "<c>a<think></think><c>g</c", []),
    ("<c>a<think></think><c>g;", "", ["a</think><c>g"]),
]


@pytest.mark.parametrize("raw,text,names", CASES)
def test_result_does_not_depend_on_the_chunks(raw, text, names):
    parser = _parser()
    assert _read(parser, [raw]) == (text, names)
    assert _read(parser, raw) == (text, names)
    for first in range(len(raw) + 1):
        for second in range(first, len(raw) + 1):
            assert _read(parser, [raw[:first], raw[first:second], raw[second:]]) == (text, names)


def test_finalize_returns_a_clean_parser():
    parser = _parser()
    for raw in ("<think>open", "<c>open", "tail <", "<c>f</c>"):
        parser.feed(raw)
        parser.finalize()
        assert parser.finalize() == ("", [])
        assert parser.feed("") == ""
        assert _read(parser, ["<c>g</c>!"]) == ("!", ["g"])


def test_text_is_sent_once_it_cannot_be_a_tag():
    parser = _parser()
    assert [parser.feed(c) for c in "a <b<think>x</b"] == [
        "a", " ", "", "<b", "", "", "", "", "", "", "<think>", "x", "", "", "</b"]
    assert parser.feed("</think><c") == "</think>"
    assert parser.feed("> is") == "<c> is"
    assert parser.feed("<c>name") == ""
    assert parser.feed("! done") == "<c>name! done"


def test_a_dialect_without_reasoning_reads_think_as_text():
    parser = ToolStreamParser("<c>", ToyScanner)
    assert _read(parser, "<think><c>f</c></think>") == ("<think></think>", ["f"])


@pytest.mark.parametrize("text,start", [
    ("", 0), ("abc", 3), ("a<", 1), ("a<th", 1), ("a<thx", 5), ("<<c", 1), ("<think", 0), ("<think>", 7),
])
def test_held_from_finds_an_unfinished_tag(text, start):
    assert tool_parser.held_from(text, 0, ("<think>", "<c>")) == start
    assert tool_parser.held_from(text, len(text), ("<think>", "<c>")) == len(text)


@pytest.mark.parametrize("content,expected", [
    ("<think>\nwhy\n</think>\n\nAnswer", ("\nwhy\n", "Answer")),
    ("<think>a</think>b</think>c", ("a", "b</think>c")),
    ("<think>a <think>b</think>c", ("a <think>b", "c")),
    ("<think></think>", ("", "")),
    ("<think>open", ("", "<think>open")),
    ("Say <think>a</think>", ("", "Say <think>a</think>")),
    ("", ("", "")),
])
def test_split_leading_thought(content, expected):
    assert split_leading_thought(content) == expected


def test_a_complete_reply_can_keep_the_surrounding_whitespace():
    raw = "  hi <c>f</c>\n"
    assert tool_parser.parse_reply(_parser(), raw, strip=False)[0] == "  hi \n"
    assert tool_parser.parse_reply(_parser(), raw)[0] == "hi"
    assert tool_parser.parse_reply(_parser(), None) == ("", [])


# ---------------------------------------------------- the amount of work

class _Work(ast.NodeTransformer):
    """Count the characters that the parser modules examine and copy.

    It loads its own copy of them, in which every slice, concatenation, search
    and string method goes through copy(), add() or call(). They return what
    the original expression does.
    """

    COPIES = ("strip", "lstrip", "rstrip", "split")
    SEARCHES = ("search", "match", "fullmatch", "finditer", "sub", "find", "rfind")

    def __init__(self):
        self.done = 0

    def load(self):
        package = types.ModuleType("counted_genie_server")
        package.__path__ = []
        sys.modules[package.__name__] = package
        for source in (tool_parser, tools, tool_formats):
            name = source.__name__.rpartition(".")[2]
            module = types.ModuleType(f"{package.__name__}.{name}")
            module.__package__, module._work = package.__name__, self
            tree = self.visit(ast.parse(Path(source.__file__).read_text()))
            sys.modules[module.__name__] = module
            setattr(package, name, module)
            exec(compile(ast.fix_missing_locations(tree), source.__file__, "exec"), vars(module))
        return package.tool_formats

    def _wrap(self, name, *args):
        return ast.Call(ast.Attribute(ast.Name("_work", ast.Load()), name, ast.Load()), list(args), [])

    def visit_Subscript(self, node):
        self.generic_visit(node)
        reads = isinstance(node.slice, ast.Slice) and isinstance(node.ctx, ast.Load)
        return self._wrap("copy", node) if reads else node

    def visit_BinOp(self, node):
        self.generic_visit(node)
        return self._wrap("copy", node) if isinstance(node.op, ast.Add) else node

    def visit_AugAssign(self, node):
        self.generic_visit(node)
        if not isinstance(node.op, ast.Add):
            return node
        read = ast.parse(ast.unparse(node.target), mode="eval").body
        return ast.Assign([node.target], self._wrap("add", read, node.value))

    def visit_Call(self, node):
        self.generic_visit(node)
        method = node.func.attr if isinstance(node.func, ast.Attribute) else None
        if method == "join":
            return self._wrap("copy", node)
        if method in self.COPIES + self.SEARCHES:
            return self._wrap("call", node.func.value, ast.Constant(method), *node.args)
        return node

    def copy(self, value):
        self.done += len(value) if isinstance(value, (str, list, tuple)) else 0
        return value

    def add(self, value, other):
        value += other
        return self.copy(value) if isinstance(value, str) else value

    def call(self, owner, method, *args):
        result = getattr(owner, method)(*args)
        if method in self.COPIES:
            self.done += len(owner)
        elif isinstance(owner, str):                # find(text, start)
            self.done += len(owner) - (args[1] if len(args) > 1 else 0)
        elif method in ("finditer", "sub"):
            self.done += len(args[-1])
        else:                                       # pattern.search(text, start)
            start = args[1] if len(args) > 1 else 0
            failed = len(args[0]) - start if method == "search" else 1
            self.done += result.end() - start if result else failed
        return result


@pytest.fixture(scope="module")
def counted():
    work = _Work()
    yield work, work.load()
    for name in [name for name in sys.modules if name.startswith("counted_genie_server")]:
        del sys.modules[name]


_J = '{"name":"f","arguments":{}}'


@pytest.mark.parametrize("chunked", [False, True], ids=["whole", "characters"])
@pytest.mark.parametrize("dialect,known,make,calls", [
    ("hermes", False, lambda n: '<tool_call>{"x":"' * n + '"}</tool_call>', 0),
    ("hermes", False, lambda n: '<tool_call>{"","' * n, 0),
    ("hermes", False, lambda n: "<tool_call>" * n, 0),
    ("hermes", False, lambda n: '<tool_call>{"x":"' + "a" * n, 0),
    ("hermes", False, lambda n: '<tool_call>{"x":' + "1" * n, 0),
    ("hermes", False, lambda n: '<tool_call>{"x":"\n' + "a" * n, 0),
    ("hermes", False, lambda n: "<tool_call>" + " " * n + "x", 0),
    ("hermes", False, lambda n: '<tool_call>{"x":"</tool_call>' * n, 0),
    ("hermes", False, lambda n: '<tool_call>{"x":"' + "\\" * n, 0),
    ("hermes", False, lambda n: "<tool_call>" + _J + "</tool_call>" + "a < b" * n, 1),
    ("hermes", True, lambda n: '<tool_call>{"x":"' * n + '"}</tool_call>', 0),
    ("hermes", True, lambda n: '<tool_call>{"","' * n, 0),
    ("hermes", True, lambda n: "<tool_call>" * n, 0),
    ("hermes", True, lambda n: _J * n, None),
    ("hermes", True, lambda n: (_J + "\nMARKER\n") * n, None),
    ("hermes", True, lambda n: "{" * n, 0),
    ("hermes", True, lambda n: "[{" * n, 0),
    ("hermes", True, lambda n: " " * n, 0),
    ("hermes", True, lambda n: "M" + " " * n, 0),
    ("hermes", True, lambda n: "MARKER\n" + " \t" * n + _J + "\nMARKER", 1),
    # Reasoning ends the outer object, but must not make the reader start
    # again with every object inside it.
    ("hermes", True, lambda n: '{"a":"<think></think>","b":' * n + "1" + "}" * n, 0),
    ("hermes", True, lambda n: '{"a":"<think></think>{' * n, 0),
    ("hermes", True, lambda n: '["a <tool_call>[' * n, 0),
    ("qwen3_xml", False, lambda n: "<tool_call><function=f><parameter=a>x<think></think>" * n, 0),
    ("qwen3_xml", False, lambda n: "<tool_call>" * n, 0),
    ("qwen3_xml", False, lambda n: "<tool_call><function=" + "a" * n, 0),
    ("qwen3_xml", False, lambda n: "<tool_call><function=f></function>" + " " * n + "</tool_call>", 1),
    ("qwen3_xml", False, lambda n: "<tool_call><function=f></function>" + " " * n + "x", 0),
    ("qwen3_xml", False, lambda n: "<tool_call><function=f><parameter=a>" + "</function> " * n, 0),
    ("qwen3_xml", False, lambda n: "<tool_call><function=f><parameter=a>x<tool_call>" * n, 0),
    ("qwen3_xml", False, lambda n: "<tool_call><function=f><parameter=a>" + "a" * n, 0),
    ("qwen3_xml", False, lambda n: "<tool_call><function=f><parameter=" + "a" * n, 0),
    ("qwen3_xml", False, lambda n: "<tool_call><function=f>?" + "a" * n, 0),
    ("gemma4", False, lambda n: "<|tool_call>call:f{a:" + "[" * n, 0),
    ("gemma4", False, lambda n: "<|tool_call>call:f{a:" + "a" * n, 0),
    ("gemma4", False, lambda n: '<|tool_call>call:f{a:<|"|>' + "a" * n, 0),
    ("gemma4", False, lambda n: "<|tool_call>call:f{a:]" + "a" * n, 0),
    ("gemma4", False, lambda n: "<|tool_call>call:f{}" * n, 0),
    ("gemma4", False, lambda n: '<|tool_call>call:f{a:]<|"|>' * n, 0),
    ("gemma4", False, lambda n: "<|tool_call>call:" + "a" * n, 0),
    ("gemma4", True, lambda n: "<|tool_call>call:f{}" * n, None),
    # Complete calls, which are also decoded.
    ("gemma4", False, lambda n: "<|tool_call>call:f{" + "a " * n + ":1}<tool_call|>", 1),
    ("gemma4", False, lambda n: "<|tool_call>call:f{" + "a:1," * n + 'b:<|"|>c<|"|>}<tool_call|>', 1),
    ("qwen3_xml", False, lambda n: "<tool_call><function=f>" + "<parameter=a>1</parameter>" * n
     + "</function></tool_call>", 1),
])
def test_work_grows_with_the_length_of_the_reply(counted, dialect, known, make, calls, chunked):
    work, formats = counted
    totals = []
    for n in (128, 512):
        reader = formats.get(dialect).stream_filter({"f"} if known else None)
        raw = make(n)
        work.done = 0
        for chunk in raw if chunked else [raw]:
            reader.feed(chunk)
        assert len(reader.finalize()[1]) == (n if calls is None else calls)
        assert work.done >= len(raw)
        totals.append(work.done)
    # Four times the length. Reading a part again for each part would be 16.
    assert totals[1] <= 5 * totals[0]


@pytest.mark.parametrize("dialect,known,opening,call", [
    ("hermes", None, "<tool_call>{", '<tool_call>{"name":"f","arguments":{"x":"%s"}}</tool_call>'),
    ("hermes", {"f"}, "{", '{"name":"f","arguments":{"x":"%s"}}'),
    ("qwen3_xml", None, "<tool_call><function=f>",
     "<tool_call><function=f><parameter=x>%s</parameter></function></tool_call>"),
    ("gemma4", None, "<|tool_call>call:f{", '<|tool_call>call:f{x:<|"|>%s<|"|>}<tool_call|>'),
])
def test_a_reader_keeps_nothing_between_chunks_and_replies(dialect, known, opening, call):
    reader = tool_formats.get(dialect).stream_filter(known)
    gc.collect()
    gc.disable()        # a cycle would only be freed some time later
    tracemalloc.start()
    try:
        for _ in range(10):
            reader.feed(call % ("a" * 100_000))
            assert len(reader.finalize()[1]) == 1
        assert tracemalloc.get_traced_memory()[0] < 100_000
        for start in ("", "a", opening):
            reader.feed(start)
            before = tracemalloc.get_traced_memory()[0]
            for _ in range(5000):
                assert reader.feed("") == ""
            assert tracemalloc.get_traced_memory()[0] - before < 5000
            reader.finalize()
    finally:
        tracemalloc.stop()
        gc.enable()
