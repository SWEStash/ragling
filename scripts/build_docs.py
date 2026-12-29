"""Check the documentation and build the website: website/, with docs/ under docs/.

    uv run python scripts/build_docs.py           # check, then write site/
    uv run python scripts/build_docs.py --check   # only check, needs nothing

The pages in docs/ are written for GitHub. This adapts a copy of them for Zensical.
"""

import argparse
import re
import shutil
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS = REPO_ROOT / "docs"
WEBSITE = REPO_ROOT / "website"
SITE = REPO_ROOT / "site"
STAGING = REPO_ROOT / "build" / "docs"  # docs_dir in zensical.toml
GITHUB = "https://github.com/SWEStash/ragling"
ZENSICAL = "zensical==0.1.8"

# Only the end of a link, because its text may start on the line before.
_LINK = re.compile(r"\]\((?P<target>[^)\s]+)\)")
_LIST = re.compile(r"\s*([-*]|\d+\.) ")


def pages() -> list[Path]:
    """Every Markdown file people read, on the website or only on GitHub."""
    found = [*REPO_ROOT.glob("*.md"), *DOCS.rglob("*.md")]
    found += [*(REPO_ROOT / "examples").rglob("*.md")]
    found += [*(REPO_ROOT / "tests" / "benchmark").glob("*.md")]
    return sorted(found)


def prose(text: str) -> list[tuple[int, str]]:
    """Numbered lines outside code blocks."""
    lines, fence = [], None
    for number, line in enumerate(text.splitlines(), 1):
        mark = re.match(r"\s*(```+|~~~+)", line)
        if mark and fence is None:
            fence = mark[1]
            lines.append((number, line))
        elif mark and mark[1].startswith(fence):
            fence = None
        elif fence is None:
            lines.append((number, line))
    return lines


def anchors(text: str) -> set[str]:
    """The ids GitHub gives to the headings."""
    seen: dict[str, int] = {}
    ids = set()
    for _, line in prose(text):
        if heading := re.match(r"#{1,6} (.+)", line):
            title = _LINK.sub("]", heading[1]).strip().lower()
            slug = re.sub(r"[^\w\- ]", "", title).replace(" ", "-")
            count = seen.get(slug, 0)
            seen[slug] = count + 1
            ids.add(f"{slug}-{count}" if count else slug)
    return ids


def check_links(page: Path) -> list[str]:
    errors = []
    for number, line in prose(page.read_text("utf-8")):
        for link in _LINK.finditer(re.sub(r"`[^`]*`", "``", line)):
            path, _, anchor = link["target"].partition("#")
            if re.match(r"[a-z]+:", path):
                continue
            target = (page.parent / path).resolve() if path else page
            where = f"{page.relative_to(REPO_ROOT)}:{number}"
            if not target.exists():
                errors.append(f"{where}: no such file: {link['target']}")
            elif anchor and target.suffix == ".md":
                if anchor not in anchors(target.read_text("utf-8")):
                    errors.append(f"{where}: no such heading: {link['target']}")
    return errors


def check_lists(page: Path) -> list[str]:
    """Forms that GitHub shows as intended and the website does not."""
    errors, previous = [], ""
    for number, line in prose(page.read_text("utf-8")):
        where = f"{page.relative_to(REPO_ROOT)}:{number}"
        if _LIST.match(line) and previous.strip():
            if not _LIST.match(previous) and not previous.startswith(" "):
                errors.append(f"{where}: leave an empty line before the list")
        indent = len(line) - len(line.lstrip(" "))
        nested = _LIST.match(line) or line.lstrip().startswith("```")
        if indent in (1, 2, 3) and (nested or not previous.strip()):
            errors.append(f"{where}: indent four spaces inside a list")
        previous = line
    return errors


def check_website() -> list[str]:
    """Links and files of the front page, whose docs/ are the pages in docs/."""
    html = (WEBSITE / "index.html").read_text("utf-8")
    ids = set(re.findall(r'\sid="([^"]+)"', html))
    errors = []
    for link in re.findall(r'\s(?:href|src)="([^"]+)"', html):
        path, _, anchor = link.partition("#")
        if re.match(r"[a-z]+:", path) or path == "./":
            continue
        if not path:
            found = anchor in ids
        elif path.endswith("/"):
            page = REPO_ROOT / f"{path.rstrip('/')}.md"
            if not page.exists():
                page = REPO_ROOT / path / "README.md"
            found = page.exists() and (
                not anchor or anchor in anchors(page.read_text("utf-8"))
            )
        else:
            shared = path.startswith("docs/")
            found = ((REPO_ROOT if shared else WEBSITE) / path).exists()
        if not found:
            errors.append(f"website/index.html: broken link: {link}")
    return errors


def check() -> list[str]:
    errors = [error for page in pages() for error in check_links(page)]
    errors += check_website()
    return errors + [
        e for page in sorted(DOCS.rglob("*.md")) for e in check_lists(page)
    ]


def _point_outside_links_to_github(page: Path) -> str:
    """Files that are not on the website are read on GitHub."""

    def replace(link: re.Match) -> str:
        path, _, anchor = link["target"].partition("#")
        if not path or re.match(r"[a-z]+:", path):
            return link[0]
        target = (page.parent / path).resolve()
        if target.is_relative_to(DOCS):
            return link[0]
        kind = "tree" if target.is_dir() else "blob"
        url = f"{GITHUB}/{kind}/main/{target.relative_to(REPO_ROOT)}"
        return f"]({url}{'#' + anchor if anchor else ''})"

    lines = page.read_text("utf-8").splitlines()
    for number, line in prose("\n".join(lines)):
        lines[number - 1] = _LINK.sub(replace, line)
    return "\n".join(lines) + "\n"


def build() -> int:
    shutil.rmtree(STAGING, ignore_errors=True)
    shutil.rmtree(SITE, ignore_errors=True)
    shutil.copytree(WEBSITE, SITE)
    shutil.copytree(DOCS, STAGING)
    for page in DOCS.rglob("*.md"):
        text = _point_outside_links_to_github(page)
        (STAGING / page.relative_to(DOCS)).write_text(text, "utf-8")
    command = ["uvx", ZENSICAL, "build", "--clean", "--strict"]
    return subprocess.run(command, cwd=REPO_ROOT, check=False).returncode


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="do not build")
    args = parser.parse_args()
    if errors := check():
        print("\n".join(errors), file=sys.stderr)
        return 1
    return 0 if args.check else build()


if __name__ == "__main__":
    sys.exit(main())
