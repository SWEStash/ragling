"""The reference pages must keep up with the code."""

import re
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]

# Settings that are not for users to change, or only for a provider we do not document.
NOT_DOCUMENTED = {
    "API_VERSION",
    "AI_SERVICE_API_VERSION",
    "AI_SERVICE_EMBEDDING_API_VERSION",
}


@pytest.mark.unit
def test_every_setting_is_documented():
    from rag_api.config import Settings

    page = (REPO_ROOT / "docs" / "configuration.md").read_text("utf-8")
    documented = set(re.findall(r"^\| (`[A-Z].*?) \|", page, re.MULTILINE))
    names = {n for cell in documented for n in re.findall(r"`(\w+)`", cell)}

    assert names == set(Settings.model_fields) - NOT_DOCUMENTED


@pytest.mark.unit
def test_documented_defaults_are_the_real_ones():
    from rag_api.config import Settings

    page = (REPO_ROOT / "docs" / "configuration.md").read_text("utf-8")
    rows = re.findall(r"^\| `(\w+)` \| (?:`([^`]*)`)? \|", page, re.MULTILINE)
    assert len(rows) > 20
    for name, shown in rows:
        default = Settings.model_fields[name].default
        if not shown:
            assert default in (None, ""), name
        elif isinstance(default, bool):
            assert shown == str(default).lower(), name
        elif isinstance(default, (int, float)):
            assert float(shown) == default, name
        elif isinstance(default, str):
            assert shown == default, name


@pytest.mark.unit
def test_every_setting_in_the_example_exists():
    from rag_api.config import Settings

    example = (REPO_ROOT / ".env.example").read_text("utf-8")
    names = set(re.findall(r"^(?:# )?([A-Z][A-Z0-9_]+)=", example, re.MULTILINE))

    # EXTRAS is read by Docker Compose when it builds the image.
    assert names - {"EXTRAS"} <= set(Settings.model_fields)


@pytest.mark.unit
def test_api_page_is_up_to_date(mock_chat_model, mock_embedding_model):
    from rag_api.main import app
    from scripts.generate_api_docs import PAGE, render

    assert PAGE.read_text("utf-8") == render(app.openapi()), (
        "Run: uv run python scripts/generate_api_docs.py"
    )


@pytest.mark.unit
def test_links_and_lists_in_the_documentation():
    from scripts.build_docs import check

    assert check() == []


@pytest.mark.unit
def test_every_page_is_on_the_website():
    import tomllib

    config = tomllib.loads((REPO_ROOT / "zensical.toml").read_text("utf-8"))

    def files(items):
        for item in items:
            for value in item.values():
                yield from files(value) if isinstance(value, list) else [value]

    docs = REPO_ROOT / "docs"
    written = {str(p.relative_to(docs)) for p in docs.rglob("*.md")}
    assert set(files(config["project"]["nav"])) == written


@pytest.mark.unit
def test_broken_links_and_lists_are_found(tmp_path, monkeypatch):
    from scripts import build_docs

    monkeypatch.setattr(build_docs, "REPO_ROOT", tmp_path)
    page = tmp_path / "page.md"
    page.write_text(
        "# A title\n\n[good](#a-title) [bad](#other) [text\nin two lines](gone.md)\n"
        "- no empty line before\n\n```\n[in code](gone.md)\n```\n"
    )

    assert build_docs.check_links(page) == [
        "page.md:3: no such heading: #other",
        "page.md:4: no such file: gone.md",
    ]
    assert build_docs.check_lists(page) == [
        "page.md:5: leave an empty line before the list"
    ]


def _front_page(tag: str) -> list[str]:
    """The text of each element with this tag, as a reader sees it."""
    from html import unescape

    page = (REPO_ROOT / "website" / "index.html").read_text("utf-8")
    found = re.findall(rf"<{tag}\b[^>]*>(.*?)</{tag}>", page, re.DOTALL)
    return [unescape(re.sub(r"<[^>]+>", "", text)) for text in found]


@pytest.mark.unit
def test_front_page_quotes_the_example_word_for_word():
    handbook = (REPO_ROOT / "examples" / "volunteer-handbook.md").read_text("utf-8")
    quotes = _front_page("blockquote")

    assert quotes
    for quote in quotes:
        assert " ".join(quote.split()) in " ".join(handbook.split())


@pytest.mark.unit
def test_front_page_has_the_commands_and_figures_of_the_readme():
    readme = (REPO_ROOT / "README.md").read_text("utf-8")
    commands, figures = _front_page("pre"), _front_page("dd")

    assert commands and figures
    for text in commands + figures:
        assert text in readme


@pytest.mark.unit
def test_broken_links_on_the_front_page_are_found(tmp_path, monkeypatch):
    from scripts import build_docs

    page = tmp_path / "index.html"
    page.write_text(
        '<a href="docs/asking/#ask"></a><a href="docs/gone/"></a><a href="#no"></a>'
    )
    monkeypatch.setattr(build_docs, "WEBSITE", tmp_path)

    assert build_docs.check_website() == [
        "website/index.html: broken link: docs/gone/",
        "website/index.html: broken link: #no",
    ]
