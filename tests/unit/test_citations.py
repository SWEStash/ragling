"""Inline citations: from the model's tags to the numbers the reader sees."""

import pytest

from rag_api.services.citations import (
    CitationRenderer,
    citation_groups,
    drop_citations,
    restore_citations,
)

pytestmark = pytest.mark.unit


def _doc(name, **metadata):
    return {
        "document_id": name,
        "source_url": f"document:///{name}/{name}.pdf",
        "title": name.title(),
        **metadata,
    }


# What the model writes, with four documents in its context, and what users get.
CASES = [
    ("Yes <cite>3</cite>.", "Yes [1].", [3]),
    ("Yes.<cite>3</cite>", "Yes. [1]", [3]),
    ("A <cite>4</cite>. B <cite>2</cite>.", "A [1]. B [2].", [4, 2]),
    ("A <cite>4</cite>. B <cite>4, 1</cite>.", "A [1]. B [1][2].", [4, 1]),
    ("A <cite>2, 2</cite>", "A [1]", [2]),
    ("A <cite>[2]</cite>", "A [1]", [2]),
    ("- A <cite>2</cite>\n- B <CITE>1</CITE>\n", "- A [1]\n- B [2]\n", [2, 1]),
    ("Not there <cite>9</cite>.", "Not there.", []),
    ("Not there <cite>none</cite>.", "Not there.", []),
    ("Nothing cited.", "Nothing cited.", []),
    ("Cut short <cite>1", "Cut short", []),
    ("Cut short <cite>1</ci", "Cut short", []),
    ("Cut short <cit", "Cut short", []),
    ("a < b and c <", "a < b and c <", []),
    ("The <cite> tag names a work.", "The <cite> tag names a work.", []),
    ("Read a[2] as [12] says <cite>1</cite>", "Read a[2] as [12] says [1]", [1]),
    ("Two  spaces \n\n end ", "Two  spaces \n\n end ", []),
    ("", "", []),
]


@pytest.mark.parametrize("raw, shown, cited", CASES)
@pytest.mark.parametrize("size", [1, 2, 3, 7, 1000])
def test_same_answer_streamed_or_not(raw, shown, cited, size):
    renderer = CitationRenderer([1, 2, 3, 4])
    parts = [renderer.feed(raw[i : i + size]) for i in range(0, len(raw), size)]
    assert "".join([*parts, renderer.close()]) == shown
    assert renderer.cited == cited


def test_text_is_not_held_back_without_need():
    renderer = CitationRenderer([1])
    assert renderer.feed("The answer is") == "The answer is"
    assert renderer.feed(" 4 <ci") == " 4"
    assert renderer.feed("te>1</cite>.") == " [1]."


def test_parts_of_one_document_share_a_number():
    groups = citation_groups(
        [
            _doc("a"),
            _doc("b"),
            _doc("a", source_url="document:///a/annex.pdf"),
            _doc("c", public_url="https://example.org/x"),
            _doc("d", public_url="https://example.org/x"),
        ]
    )
    assert groups == [1, 2, 1, 4, 4]
    renderer = CitationRenderer(groups)
    text = renderer.feed("A <cite>3</cite>. B <cite>1</cite>.") + renderer.close()
    assert text == "A [1]. B [1]."
    assert renderer.cited == [1]


def test_sources_without_identity_stay_apart():
    assert citation_groups([{}, {}]) == [1, 2]


class TestEarlierAnswers:
    """[1] in an earlier answer is rarely document 1 of the current context."""

    _SAID = "Trees overfit [1]. Prune them [2][1]. See a[7]."
    _SOURCES = [{**_doc("b"), "citation": 1}, {**_doc("gone"), "citation": 2}]

    def test_numbers_become_those_of_the_current_context(self):
        text = restore_citations(self._SAID, self._SOURCES, [_doc("a"), _doc("b")])
        assert text == (
            "Trees overfit <cite>2</cite>. Prune them<cite>2</cite>. See a[7]."
        )

    def test_dropping_them(self):
        text = drop_citations(self._SAID, self._SOURCES)
        assert text == "Trees overfit. Prune them. See a[7]."

    def test_answers_without_sources_are_left_alone(self):
        assert drop_citations("As [1] says", []) == "As [1] says"
        assert restore_citations("As [1] says", [], [_doc("a")]) == "As [1] says"
