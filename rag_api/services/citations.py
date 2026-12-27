"""Inline citations.

The model cites the numbered documents of its prompt with tags: ``<cite>5, 2</cite>``.
Users get ``[1][2]``, numbered in order of appearance, and a list of sources with
those numbers. Tags are used because a plain ``[5]`` may also come from a document's
own bibliography or from code.
"""

import re
from collections.abc import Callable

_TAG = re.compile(r"[ \t]*<cite>([^<]{0,40})</cite>", re.I)
_OPEN, _CLOSE = "<cite>", "</cite>"
# A tag that may still be arriving, with the space in front of it.
_TAIL = re.compile(r"[ \t]*(<(?:[a-z]{0,4}|cite>[^<]{0,40}(?:</?[a-z]{0,4})?))?$", re.I)
_CUT_SHORT = re.compile(r"[ \t]*<ci(?:te?)?(?:>[\d\s,\[]*(?:</?[a-z]{0,4})?)?", re.I)
_SHOWN = re.compile(r"[ \t]*\[(\d+)\]")


class CitationRenderer:
    """Turns the model's tags into numbers, also when the text comes in pieces.

    ``groups`` has one entry per document in the prompt; see ``citation_groups``.
    ``cited`` ends up with the groups cited, in the order of their numbers.
    """

    def __init__(self, groups: list[int]) -> None:
        self.cited: list[int] = []
        self._groups = groups
        self._held = ""
        self._last = ""

    def feed(self, text: str) -> str:
        """Add text and return what is ready to be shown."""
        self._held += text
        ready, position = "", 0
        for tag in _TAG.finditer(self._held):
            ready += self._held[position : tag.start()]
            marks = "".join(f"[{n}]" for n in self._numbers(tag[1]))
            before = (self._last + ready)[-1:]
            ready += f" {marks}" if marks and before.strip() else marks
            position = tag.end()
        rest = self._held[position:]
        start = _incomplete_from(rest)
        self._held = rest[start:]
        ready += rest[:start]
        self._last = ready[-1:] or self._last
        return ready

    def close(self) -> str:
        """The rest of the text. A tag that was cut short is dropped."""
        return "" if _CUT_SHORT.fullmatch(self._held) else self._held

    def _numbers(self, content: str) -> list[int]:
        numbers = []
        for found in re.findall(r"\d+", content):
            if not 0 < int(found) <= len(self._groups):
                continue
            group = self._groups[int(found) - 1]
            if group not in self.cited:
                self.cited.append(group)
            numbers.append(self.cited.index(group) + 1)
        return list(dict.fromkeys(numbers))


def _incomplete_from(text: str) -> int:
    """Where a tag that is still arriving starts, or the end of the text."""
    tail = _TAIL.search(text)
    tag = (tail[1] or "").lower()
    if tag and not (_OPEN.startswith(tag) or _may_continue(tag)):
        return len(text)
    return tail.start()


def _may_continue(tag: str) -> bool:
    content, slash, closing = tag[len(_OPEN) :].partition("<")
    return tag.startswith(_OPEN) and _CLOSE.startswith(slash + closing)


def _key(metadata: dict) -> object:
    """What makes two sources the same one for the reader."""
    url = metadata.get("source_url") or ""
    return (
        metadata.get("public_url")
        or (url if url.startswith(("http://", "https://")) else None)
        or (metadata.get("source_type"), metadata.get("document_id") or url)
    )


def citation_groups(documents: list[dict]) -> list[int]:
    """For each document in the prompt, the first one that is the same source."""
    first: dict[object, int] = {}
    groups = []
    for number, metadata in enumerate(documents, 1):
        key = _key(metadata)
        groups.append(number if key == (None, "") else first.setdefault(key, number))
    return groups


def restore_citations(text: str, sources: list[dict], documents: list[dict]) -> str:
    """An earlier answer, citing the documents of the current prompt again."""
    now = {_key(metadata): n for n, metadata in reversed([*enumerate(documents, 1)])}
    then = {s["citation"]: now.get(_key(s)) for s in sources if "citation" in s}

    def as_tag(number: int) -> str:
        return f"<cite>{then[number]}</cite>" if then[number] else ""

    return _replace(text, then, as_tag)


def drop_citations(text: str, sources: list[dict]) -> str:
    then = {s["citation"]: None for s in sources if "citation" in s}
    return _replace(text, then, lambda number: "")


def _replace(text: str, known: dict, replacement: Callable[[int], str]) -> str:
    def swap(mark: re.Match) -> str:
        number = int(mark[1])
        if number not in known:
            return mark[0]
        new = replacement(number)
        space = mark[0][: mark[0].index("[")]
        return space + new if new else ""

    return _SHOWN.sub(swap, text)
