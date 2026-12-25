"""The streaming reader shared by every tool-call dialect.

A reply is ordinary text, reasoning between <think> and the first </think>,
and call blocks. ToolStreamParser separates the three. A CallScanner per
dialect reads one block and decides whether it is a valid call.

Only the inside of a call block has a grammar, so only a scanner may treat a
tag as literal text (inside a JSON string, for example). Quotation marks,
brackets and code in prose or reasoning mean nothing here: no rule could tell
an inch mark from an opening quote in every language.

Text goes out as soon as it cannot be the start of a tag. An invalid block is
returned to the content unchanged. A scanner resumes where the last chunk
ended and never reads the block again from its start, so the total work stays
proportional to the length of the reply however it is split into chunks.
"""

import re
from typing import Callable, NamedTuple, Protocol


class Block(NamedTuple):
    """The end of a call block, counted from the start of its opening tag."""

    length: int
    call: dict | None = None    # OpenAI wire shape. None: leave the block in the text


class Scanner(Protocol):
    def step(self, data: str, pos: int, final: bool) -> Block | None:
        """Read data from pos, the first time from just after the opening tag.

        None asks for the next chunk, which the scanner must not do when final.
        """


def any_of(tags: tuple[str, ...]) -> re.Pattern:
    return re.compile("|".join(map(re.escape, tags)))


def held_from(text: str, pos: int, tags: tuple[str, ...]) -> int:
    """Where the unfinished tag at the end of text starts, or len(text).

    Every tag starts with "<" and has no other "<", so only the last one counts.
    """
    start = text.rfind("<", max(pos, len(text) - max(map(len, tags)) + 1))
    if start != -1 and any(tag.startswith(text[start:]) for tag in tags):
        return start
    return len(text)


def starts_tag(text: str, pos: int, tag: str) -> bool:
    """Whether text ends inside this tag. Compare without copying a long suffix."""
    return len(text) - pos < len(tag) and tag.startswith(text[pos:])


class CallScanner:
    """Base of the dialects' scanners.

    _read holds the reader of the current part of the block. A reader returns
    the position to continue from, a Block, or the result of _wait().
    """

    def __init__(self, opening_tag: str) -> None:
        self._opening = len(opening_tag)
        self._offset = self._opening    # how much of the block is already read
        self._carry = ""                # a possible tag split between chunks
        self._base = 0                  # block offset of data[0] during step()
        self._final = False
        self._read: Callable[[str, int], int | Block | None] = self._header

    def _header(self, text: str, pos: int) -> int | Block | None:
        raise NotImplementedError

    def step(self, data: str, pos: int, final: bool) -> Block | None:
        if self._carry:
            data, pos, self._carry = self._carry + data[pos:], 0, ""
        self._base = self._offset - pos
        self._final = final
        result: int | Block | None = pos
        while isinstance(result, int):
            result = self._read(data, result)
        if result is not None:
            del self._read      # it refers to this scanner and would keep the block alive
        return result

    def _wait(self, text: str, end: int) -> None:
        """Everything before end is read. Look at the rest again with the next chunk."""
        self._offset = self._base + end
        self._carry = text[end:]

    def _text_until(self, text: str, pos: int, tags: tuple[str, ...]) -> int:
        """The end of the text that is certainly not one of these tags."""
        return len(text) if self._final else held_from(text, pos, tags)

    def _reject(self, end: int) -> Block:
        """Not a call. Leave the text before end alone and carry on from there."""
        return Block(self._base + end)

    def _reject_opening(self) -> Block:
        """The opening tag is only being mentioned."""
        return Block(self._opening)


class ToolStreamParser:
    """feed() returns text that is safe to send. finalize() returns the rest and the calls.

    finalize() also resets the parser, so that it can read another reply.
    """

    def __init__(self, call_open: str, new_scanner: Callable[[], Scanner],
                 think: tuple[str, str] | None = None) -> None:
        self._call_open = call_open
        self._new_scanner = new_scanner
        self._in_text = (call_open, think[0]) if think else (call_open,)
        self._in_thought = think[1:] if think else ()
        self._patterns = {tags: any_of(tags) for tags in (self._in_text, self._in_thought) if tags}
        self._calls: list[dict] = []
        self._thinking = False
        self._tail = ""                 # a possible tag at the end of the text
        self._scanner: Scanner | None = None
        self._block: list[str] = []     # chunks of the open block
        self._block_len = 0

    def feed(self, token: str) -> str:
        return self._run([(token, 0, False)]) if token else ""

    def finalize(self) -> tuple[str, list]:
        tail = self._run([("", 0, True)])
        self._thinking = False
        calls, self._calls = self._calls, []
        return tail, calls

    def _run(self, work: list[tuple[str, int, bool]]) -> str:
        """Process a stack of (data, position, is this the end of the reply)."""
        out: list[str] = []
        while work:
            data, pos, final = work.pop()
            if self._tail:
                data, pos, self._tail = self._tail + data[pos:], 0, ""
            while True:
                begin = pos
                if self._scanner is None:
                    pos = self._read_text(data, pos, final, out)
                    if self._scanner is None:
                        break
                    begin = pos - len(self._call_open)
                block = self._scanner.step(data, pos, final)
                if block is None:
                    self._block.append(data[begin:] if begin else data)
                    self._block_len += len(data) - begin
                    break
                chunks, length = self._block, self._block_len
                self._scanner, self._block, self._block_len = None, [], 0
                if block.call is not None:
                    self._calls.append(block.call)
                if block.length < length:
                    # The block ended in an earlier chunk. Read what came
                    # after it as text before returning to this chunk.
                    held = "".join(chunks)
                    if block.call is None:
                        out.append(held[:block.length])
                    work += (data, pos, final), (held[block.length:], 0, False)
                    break
                pos = begin + block.length - length
                if block.call is None:
                    out += chunks
                    out.append(data[begin:pos])
        return "".join(out)

    def _read_text(self, data: str, pos: int, final: bool, out: list[str]) -> int:
        """Emit text and reasoning. Stop after the tag that opens a call, or at the end."""
        while True:
            tags = self._in_thought if self._thinking else self._in_text
            tag = self._patterns[tags].search(data, pos)
            if tag is None:
                end = len(data) if final else held_from(data, pos, tags)
                out.append(data[pos:end])
                self._tail = data[end:]
                return len(data)
            if tag[0] == self._call_open:
                out.append(data[pos:tag.start()])
                self._scanner = self._new_scanner()
                return tag.end()
            out.append(data[pos:tag.end()])
            pos, self._thinking = tag.end(), not self._thinking


def split_leading_thought(content: str, think_open: str = "<think>",
                          think_close: str = "</think>") -> tuple[str, str]:
    """(reasoning, answer) of a complete reply, with the parser's own boundary."""
    if not content.startswith(think_open):
        return "", content
    end = content.find(think_close, len(think_open))
    if end == -1:
        return "", content
    return content[len(think_open):end], content[end + len(think_close):].lstrip("\n")


def parse_reply(stream_filter, text: str | None, *, strip: bool = True) -> tuple[str, list]:
    """Read a complete reply through the filter that serves streams.

    A stream has already sent the whitespace around the text when the reply
    ends. strip=False returns exactly what a stream sends.
    """
    content = stream_filter.feed(text or "")
    tail, calls = stream_filter.finalize()
    content += tail
    return (content.strip() if strip else content), calls
