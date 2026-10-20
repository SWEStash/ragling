"""
Generate the binary sample files of the RAG indexing test corpus.

Run once to populate tests/samples/generated/:
    uv run python tests/samples/generate.py

Output: 27 files (3 sizes x 9 formats)
    embeddings_{small,medium,large}.pdf
    model_evaluation_{small,medium,large}.docx
    neural_architectures_{small,medium,large}.pptx
    feature_engineering_{small,medium,large}.xlsx
    gradient_descent_{small,medium,large}.html
    transfer_learning_{small,medium,large}.txt
    mlops_lifecycle_{small,medium,large}.md
    bias_variance_{small,medium,large}.png
    ensemble_methods_{small,medium,large}.zip

Author, creator and producer metadata are left blank in every file, and document
dates are fixed. DOCX, PPTX and XLSX containers still record the time of the run, so
their bytes change when they are regenerated.
"""

from __future__ import annotations

import html
import sys
import textwrap
import zipfile
from collections.abc import Iterator
from datetime import UTC, datetime
from pathlib import Path

# ── Path setup ────────────────────────────────────────────────────────────────
REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

OUT_DIR = Path(__file__).parent / "generated"

from tests.samples.content import (  # noqa: E402
    bias_variance,
    embeddings,
    ensemble_methods,
    feature_engineering,
    gradient_descent,
    mlops_lifecycle,
    model_evaluation,
    neural_architectures,
    transfer_learning,
)

SIZES = ("small", "medium", "large")
_FIXED_DATE = datetime(2024, 1, 1, tzinfo=UTC)


def _text(mod, size: str) -> str:
    """Return the plain-text variant for *size*."""
    return getattr(mod, size.upper())


def _md(mod, size: str) -> str:
    """Return the Markdown variant for *size*."""
    return getattr(mod, f"MARKDOWN_{size.upper()}")


def _blocks(text: str) -> Iterator[tuple[bool, str]]:
    """Yield (is_heading, text) for each blank-line separated block."""
    for block in text.split("\n\n"):
        block = block.strip()
        if block:
            yield block.startswith("#"), block.lstrip("#").strip()


def _dejavu_font_path() -> Path:
    """
    Locate DejaVuSans.ttf (free licence): system folders first, then the copy
    bundled with matplotlib. No other font is accepted, because PDF files embed it.
    """
    candidates = [
        Path("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/dejavu-sans-fonts/DejaVuSans.ttf"),
        Path("/usr/share/fonts/dejavu/DejaVuSans.ttf"),
        Path("/usr/share/fonts/TTF/DejaVuSans.ttf"),
        Path("/Library/Fonts/DejaVuSans.ttf"),
        Path.home() / "Library/Fonts/DejaVuSans.ttf",
        Path("C:/Windows/Fonts/DejaVuSans.ttf"),
    ]
    try:
        import matplotlib

        candidates.append(
            Path(matplotlib.__file__).parent / "mpl-data/fonts/ttf/DejaVuSans.ttf"
        )
    except ImportError:
        pass

    for path in candidates:
        if path.exists():
            return path

    raise FileNotFoundError(
        "DejaVuSans.ttf not found. Install the DejaVu fonts "
        "(for example: the fonts-dejavu-core package on Debian or Ubuntu)."
    )


# ── PDF (fpdf2) ───────────────────────────────────────────────────────────────


def generate_pdf(text: str, out_path: Path, title: str) -> None:
    from fpdf import FPDF

    pdf = FPDF()
    pdf.set_creation_date(_FIXED_DATE)
    pdf.set_producer("")
    pdf.set_auto_page_break(auto=True, margin=20)
    pdf.add_page()
    pdf.add_font("DejaVu", fname=str(_dejavu_font_path()))
    pdf.set_font("DejaVu", size=16)
    pdf.multi_cell(w=0, h=10, text=title, align="C", new_x="LMARGIN", new_y="NEXT")
    pdf.ln(6)

    for is_heading, block in _blocks(text):
        pdf.set_font("DejaVu", size=13 if is_heading else 11)
        pdf.multi_cell(
            w=0,
            h=8 if is_heading else 7,
            text=block,
            align="L",
            new_x="LMARGIN",
            new_y="NEXT",
        )
        pdf.ln(3)

    pdf.output(str(out_path))


# ── DOCX (python-docx) ────────────────────────────────────────────────────────


def _clear_core_properties(props, title: str) -> None:
    """Blank personal fields that Office templates fill in by default."""
    props.author = ""
    props.last_modified_by = ""
    props.comments = ""
    props.title = title
    props.created = props.modified = _FIXED_DATE.replace(tzinfo=None)


def generate_docx(text: str, out_path: Path, title: str) -> None:
    from docx import Document

    doc = Document()
    _clear_core_properties(doc.core_properties, title)
    doc.add_heading(title, level=1)
    for is_heading, block in _blocks(text):
        if is_heading:
            doc.add_heading(block, level=2)
        else:
            doc.add_paragraph(block)
    doc.save(str(out_path))


# ── PPTX (python-pptx) ────────────────────────────────────────────────────────


def generate_pptx(text: str, out_path: Path, title: str) -> None:
    """One title slide, then one slide per section (split every 3 paragraphs)."""
    from pptx import Presentation
    from pptx.util import Pt

    prs = Presentation()
    _clear_core_properties(prs.core_properties, title)

    cover = prs.slides.add_slide(prs.slide_layouts[0])
    cover.shapes.title.text = title
    cover.placeholders[1].text = "Sample deck for indexing tests"

    sections: list[tuple[str, list[str]]] = [("Overview", [])]
    for is_heading, block in _blocks(text):
        if is_heading:
            sections.append((block, []))
        else:
            sections[-1][1].append(block)

    for heading, paragraphs in sections:
        for start in range(0, len(paragraphs), 3):
            slide = prs.slides.add_slide(prs.slide_layouts[1])
            slide.shapes.title.text = heading
            frame = slide.placeholders[1].text_frame
            frame.word_wrap = True
            for i, paragraph in enumerate(paragraphs[start : start + 3]):
                p = frame.paragraphs[0] if i == 0 else frame.add_paragraph()
                p.text = paragraph
                p.font.size = Pt(14)

    prs.save(str(out_path))


# ── XLSX (openpyxl) ───────────────────────────────────────────────────────────


def generate_xlsx(tables: dict[str, list[list]], out_path: Path, title: str) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill

    wb = Workbook()
    wb.remove(wb.active)  # drop the default empty sheet
    wb.properties.creator = ""
    wb.properties.title = title
    wb.properties.created = _FIXED_DATE.replace(tzinfo=None)

    for sheet_name, rows in tables.items():
        ws = wb.create_sheet(title=sheet_name[:31])
        for row in rows:
            ws.append(row)
        for cell in ws[1]:
            cell.font = Font(bold=True)
            cell.fill = PatternFill("solid", fgColor="CFE2F3")
            cell.alignment = Alignment(horizontal="center")
        for col in ws.columns:
            longest = max(len(str(c.value or "")) for c in col)
            ws.column_dimensions[col[0].column_letter].width = min(longest + 4, 60)

    wb.save(str(out_path))


# ── HTML ──────────────────────────────────────────────────────────────────────


def generate_html(text: str, out_path: Path, title: str, template: str) -> None:
    body = "\n  ".join(
        f"<h2>{html.escape(block, quote=False)}</h2>"
        if is_heading
        else f"<p>{html.escape(block, quote=False)}</p>"
        for is_heading, block in _blocks(text)
    )
    out_path.write_text(template.format(title=title, body=body), encoding="utf-8")


# ── PNG (Pillow) ──────────────────────────────────────────────────────────────

_PNG_WIDTHS = {"small": 800, "medium": 1200, "large": 1600}
_PNG_FONT_SIZES = {"small": 20, "medium": 22, "large": 24}
_MARGIN = 60
_LINE_HEIGHT_RATIO = 1.5


def generate_png(
    text: str, out_path: Path, title: str, width: int, font_size: int
) -> None:
    from PIL import Image, ImageDraw, ImageFont

    font_path = str(_dejavu_font_path())
    font_title = ImageFont.truetype(font_path, font_size + 8)
    font_body = ImageFont.truetype(font_path, font_size)
    line_height = int(font_size * _LINE_HEIGHT_RATIO)
    chars_per_line = int((width - 2 * _MARGIN) / (font_size * 0.6))

    lines: list[str] = []
    for _, block in _blocks(text):
        lines += [*textwrap.wrap(block, width=chars_per_line), ""]

    header_height = line_height * 2 + 8
    height = _MARGIN * 2 + header_height + len(lines) * line_height

    img = Image.new("L", (width, height), color=255)
    draw = ImageDraw.Draw(img)
    draw.text((_MARGIN, _MARGIN), title, fill=0, font=font_title)
    y = _MARGIN + line_height + 8
    draw.line([(_MARGIN, y), (width - _MARGIN, y)], fill=128, width=2)
    y = _MARGIN + header_height
    for line in lines:
        draw.text((_MARGIN, y), line, fill=20, font=font_body)
        y += line_height

    img.save(str(out_path), dpi=(150, 150), optimize=True)


# ── ZIP ───────────────────────────────────────────────────────────────────────


def generate_zip(txt: str, md: str, out_path: Path, topic: str) -> None:
    with zipfile.ZipFile(out_path, "w") as zf:
        for name, content in ((f"{topic}_part1.txt", txt), (f"{topic}_part2.md", md)):
            info = zipfile.ZipInfo(name, date_time=_FIXED_DATE.timetuple()[:6])
            info.compress_type = zipfile.ZIP_DEFLATED
            zf.writestr(info, content.encode("utf-8"))


# ── Per-topic builders ────────────────────────────────────────────────────────


def _out(mod, size: str, ext: str) -> Path:
    return OUT_DIR / f"{mod.TOPIC}_{size}.{ext}"


def make_pdf(size: str) -> Path:
    mod, path = embeddings, _out(embeddings, size, "pdf")
    generate_pdf(_text(mod, size), path, mod.TITLE)
    return path


def make_docx(size: str) -> Path:
    mod, path = model_evaluation, _out(model_evaluation, size, "docx")
    generate_docx(_text(mod, size), path, mod.TITLE)
    return path


def make_pptx(size: str) -> Path:
    mod, path = neural_architectures, _out(neural_architectures, size, "pptx")
    generate_pptx(_text(mod, size), path, mod.TITLE)
    return path


def make_xlsx(size: str) -> Path:
    mod, path = feature_engineering, _out(feature_engineering, size, "xlsx")
    generate_xlsx(mod.TABLES[size], path, mod.TITLE)
    return path


def make_html(size: str) -> Path:
    mod, path = gradient_descent, _out(gradient_descent, size, "html")
    generate_html(_text(mod, size), path, mod.TITLE, mod.HTML_TEMPLATE)
    return path


def make_txt(size: str) -> Path:
    mod, path = transfer_learning, _out(transfer_learning, size, "txt")
    underline = "=" * len(mod.TITLE)
    path.write_text(
        f"{mod.TITLE}\n{underline}\n\n{_text(mod, size)}\n", encoding="utf-8"
    )
    return path


def make_md(size: str) -> Path:
    path = _out(mlops_lifecycle, size, "md")
    path.write_text(_md(mlops_lifecycle, size), encoding="utf-8")
    return path


def make_png(size: str) -> Path:
    mod, path = bias_variance, _out(bias_variance, size, "png")
    # The title is drawn separately, so render the text without its '# ' heading.
    generate_png(
        _text(mod, size), path, mod.TITLE, _PNG_WIDTHS[size], _PNG_FONT_SIZES[size]
    )
    return path


def make_zip(size: str) -> Path:
    mod, path = ensemble_methods, _out(ensemble_methods, size, "zip")
    generate_zip(_text(mod, size), _md(mod, size), path, mod.TOPIC)
    return path


# ── Main ──────────────────────────────────────────────────────────────────────

_GENERATORS = [
    ("PDF   (embeddings)", make_pdf),
    ("DOCX  (model_evaluation)", make_docx),
    ("PPTX  (neural_architectures)", make_pptx),
    ("XLSX  (feature_engineering)", make_xlsx),
    ("HTML  (gradient_descent)", make_html),
    ("TXT   (transfer_learning)", make_txt),
    ("MD    (mlops_lifecycle)", make_md),
    ("PNG   (bias_variance)", make_png),
    ("ZIP   (ensemble_methods)", make_zip),
]


def main() -> None:
    OUT_DIR.mkdir(exist_ok=True)
    print(f"Generating test samples into: {OUT_DIR}\n")
    generated = 0
    failed = []
    for label, build in _GENERATORS:
        print(f"[{label}]")
        try:
            for size in SIZES:
                print(f"  {build(size).name}")
                generated += 1
        except Exception as exc:
            print(f"  ERROR: {exc}")
            failed.append(label)

    print(f"\nGenerated {generated} file(s).")
    if failed:
        print(f"\nFailed generators: {failed}")
        sys.exit(1)
    print("\nDone: all files generated successfully.")


if __name__ == "__main__":
    main()
