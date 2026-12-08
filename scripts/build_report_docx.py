#!/usr/bin/env python3
"""Build the final course report DOCX from its Markdown source.

The converter supports the Markdown constructs used by the two course reports
in this repository: headings, paragraphs, ordered and unordered lists, fenced
code, pipe tables, block quotes, and images with captions. Public helpers are
reused by ``build_progress_docx.py`` so both documents share one style system.
"""

from __future__ import annotations

import argparse
import re
from dataclasses import dataclass
from pathlib import Path

from docx import Document
from docx.enum.table import WD_CELL_VERTICAL_ALIGNMENT, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.image.image import Image as DocxImage
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
MD_PATH = ROOT / "docs" / "课程项目报告.md"
DOCX_PATH = ROOT / "docs" / "提交报告" / "人工智能导论_期末课程项目报告.docx"

# Use the family names registered by macOS for the actual TTC files. Generic
# Chinese aliases such as 宋体/黑体 are not installed on this host, so LibreOffice
# substituted fonts without the required glyphs and rendered tofu/blank headings.
LATIN_BODY_FONT = "Times New Roman"
LATIN_CODE_FONT = "Consolas"
CJK_SERIF_FONT = "PingFang SC"
CJK_SANS_FONT = "PingFang SC"


@dataclass(frozen=True)
class CoverSpec:
    """Text shown on the standalone cover page."""

    top_line: str
    report_line: str
    fields: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class MarkdownItem:
    kind: str
    text: str = ""
    path: str = ""


FINAL_COVER = CoverSpec(
    top_line="《人工智能导论》",
    report_line="课  程  项  目  报  告",
    fields=(
        ("项  目  题  目", "基于STN矫正与端到端免分割识别的车牌识别系统研究"),
        ("所  在  学  院", "计算机学院"),
        ("项  目  组  长", "钟艺丹"),
        ("小  组  成  员", "郑涵、万清心"),
        ("开  题  时  间", "2026年10月24日"),
    ),
)


def _set_rfonts(element, latin: str, east_asia: str) -> None:
    r_pr = element.get_or_add_rPr()
    r_fonts = r_pr.rFonts
    if r_fonts is None:
        r_fonts = OxmlElement("w:rFonts")
        r_pr.insert(0, r_fonts)
    for attribute in ("ascii", "hAnsi", "cs"):
        r_fonts.set(qn(f"w:{attribute}"), latin)
    r_fonts.set(qn("w:eastAsia"), east_asia)
    r_fonts.set(qn("w:hint"), "eastAsia")


def set_run_font(
    run,
    *,
    size: float = 12,
    bold: bool | None = None,
    latin: str = LATIN_BODY_FONT,
    east_asia: str = CJK_SERIF_FONT,
    color: str | None = None,
) -> None:
    run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    run.font.name = latin
    _set_rfonts(run._element, latin, east_asia)
    if color:
        run.font.color.rgb = RGBColor.from_string(color)


def _set_style_font(style, *, size: float, latin: str, east_asia: str, bold: bool = False) -> None:
    style.font.name = latin
    style.font.size = Pt(size)
    style.font.bold = bold
    style.font.color.rgb = RGBColor(0, 0, 0)
    _set_rfonts(style._element, latin, east_asia)


def _set_widow_control(paragraph) -> None:
    p_pr = paragraph._p.get_or_add_pPr()
    if p_pr.find(qn("w:widowControl")) is None:
        p_pr.append(OxmlElement("w:widowControl"))


def configure_document(doc: Document) -> None:
    """Apply the shared A4 page and style system."""

    for section in doc.sections:
        section.page_width = Mm(210)
        section.page_height = Mm(297)
        section.top_margin = Mm(25.4)
        section.bottom_margin = Mm(25.4)
        section.left_margin = Mm(27)
        section.right_margin = Mm(25.4)

    normal = doc.styles["Normal"]
    _set_style_font(normal, size=12, latin=LATIN_BODY_FONT, east_asia=CJK_SERIF_FONT)
    normal.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    normal.paragraph_format.first_line_indent = Pt(24)
    normal.paragraph_format.line_spacing = 1.5
    normal.paragraph_format.space_after = Pt(0)

    heading_1 = doc.styles["Heading 1"]
    _set_style_font(heading_1, size=16, latin=LATIN_BODY_FONT, east_asia=CJK_SANS_FONT, bold=True)
    heading_1.paragraph_format.first_line_indent = Pt(0)
    heading_1.paragraph_format.space_before = Pt(12)
    heading_1.paragraph_format.space_after = Pt(8)
    heading_1.paragraph_format.keep_with_next = True
    heading_1.paragraph_format.keep_together = True

    heading_2 = doc.styles["Heading 2"]
    _set_style_font(heading_2, size=13.5, latin=LATIN_BODY_FONT, east_asia=CJK_SANS_FONT, bold=True)
    heading_2.paragraph_format.first_line_indent = Pt(0)
    heading_2.paragraph_format.space_before = Pt(10)
    heading_2.paragraph_format.space_after = Pt(5)
    heading_2.paragraph_format.keep_with_next = True
    heading_2.paragraph_format.keep_together = True

    for style_name, left, hanging in (
        ("List Bullet", 24, -12),
        ("List Number", 30, -18),
    ):
        style = doc.styles[style_name]
        _set_style_font(style, size=12, latin=LATIN_BODY_FONT, east_asia=CJK_SERIF_FONT)
        style.paragraph_format.left_indent = Pt(left)
        style.paragraph_format.first_line_indent = Pt(hanging)
        style.paragraph_format.line_spacing = 1.5
        style.paragraph_format.space_after = Pt(0)

    caption = doc.styles["Caption"]
    _set_style_font(caption, size=10.5, latin=LATIN_BODY_FONT, east_asia=CJK_SERIF_FONT)
    caption.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    caption.paragraph_format.first_line_indent = Pt(0)
    caption.paragraph_format.space_before = Pt(3)
    caption.paragraph_format.space_after = Pt(8)
    caption.paragraph_format.keep_together = True


def add_rich_text(
    paragraph,
    text: str,
    *,
    size: float = 12,
    latin: str = LATIN_BODY_FONT,
    east_asia: str = CJK_SERIF_FONT,
    base_bold: bool = False,
    color: str | None = None,
) -> None:
    """Add the bold/code inline syntax used by the report sources."""

    tokens = re.split(r"(\*\*.*?\*\*|`.*?`)", text)
    for token in tokens:
        if not token:
            continue
        if token.startswith("**") and token.endswith("**"):
            run = paragraph.add_run(token[2:-2])
            set_run_font(
                run,
                size=size,
                bold=True,
                latin=latin,
                east_asia=east_asia,
                color=color,
            )
        elif token.startswith("`") and token.endswith("`"):
            run = paragraph.add_run(token[1:-1])
            set_run_font(
                run,
                size=size,
                bold=base_bold,
                latin="Consolas",
                east_asia=east_asia,
                color=color,
            )
        else:
            run = paragraph.add_run(token)
            set_run_font(
                run,
                size=size,
                bold=base_bold,
                latin=latin,
                east_asia=east_asia,
                color=color,
            )


def _is_table_separator(line: str) -> bool:
    cells = [cell.strip() for cell in line.strip().strip("|").split("|")]
    return bool(cells) and all(re.fullmatch(r":?-{3,}:?", cell) for cell in cells)


def parse_md(md_text: str) -> list[MarkdownItem]:
    """Parse the small, deterministic Markdown subset used by the reports."""

    lines = md_text.splitlines()
    items: list[MarkdownItem] = []
    paragraph_buffer: list[str] = []

    def flush_paragraph() -> None:
        if paragraph_buffer:
            items.append(MarkdownItem("p", " ".join(part.strip() for part in paragraph_buffer)))
            paragraph_buffer.clear()

    i = 0
    while i < len(lines):
        stripped = lines[i].strip()
        if not stripped:
            flush_paragraph()
            i += 1
            continue

        if stripped.startswith("```"):
            flush_paragraph()
            code_lines: list[str] = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            items.append(MarkdownItem("code", "\n".join(code_lines)))
            i += 1
            continue

        heading = re.match(r"^(#{1,3})\s+(.*)$", stripped)
        if heading:
            flush_paragraph()
            items.append(MarkdownItem(f"h{len(heading.group(1))}", heading.group(2).strip()))
            i += 1
            continue

        image = re.fullmatch(r"!\[(.*?)\]\((.*?)\)", stripped)
        if image:
            flush_paragraph()
            items.append(MarkdownItem("image", image.group(1).strip(), image.group(2).strip()))
            i += 1
            continue

        if stripped.startswith("|"):
            flush_paragraph()
            table_lines: list[str] = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                table_lines.append(lines[i].strip())
                i += 1
            items.append(MarkdownItem("table", "\n".join(table_lines)))
            continue

        ordered = re.match(r"^(\d+)[.)]\s+(.*)$", stripped)
        if ordered:
            flush_paragraph()
            items.append(
                MarkdownItem("olist", ordered.group(2).strip(), ordered.group(1))
            )
            i += 1
            continue

        bullet = re.match(r"^[-+*]\s+(.*)$", stripped)
        if bullet:
            flush_paragraph()
            items.append(MarkdownItem("ulist", bullet.group(1).strip()))
            i += 1
            continue

        if stripped.startswith(">"):
            flush_paragraph()
            items.append(MarkdownItem("quote", stripped[1:].strip()))
            i += 1
            continue

        if stripped in {"---", "***", "___"}:
            flush_paragraph()
            i += 1
            continue

        paragraph_buffer.append(stripped)
        i += 1

    flush_paragraph()
    return items


def create_cover(doc: Document, cover: CoverSpec) -> None:
    """Create the existing two-line report cover and metadata block."""

    def cover_line(text: str, *, size: float, bold: bool = False, centered: bool = True):
        paragraph = doc.add_paragraph()
        paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER if centered else WD_ALIGN_PARAGRAPH.LEFT
        paragraph.paragraph_format.first_line_indent = Pt(0)
        paragraph.paragraph_format.line_spacing = 1.25
        if not centered:
            paragraph.paragraph_format.left_indent = Mm(22)
        run = paragraph.add_run(text)
        set_run_font(
            run,
            size=size,
            bold=bold,
            east_asia=CJK_SANS_FONT if bold else CJK_SERIF_FONT,
        )
        return paragraph

    cover_line(cover.top_line, size=16, bold=True)
    title = cover_line(cover.report_line, size=22, bold=True)
    title.paragraph_format.space_before = Pt(8)
    for _ in range(5):
        spacer = doc.add_paragraph()
        spacer.paragraph_format.line_spacing = 0.8
        spacer.paragraph_format.space_after = Pt(0)
    for label, value in cover.fields:
        paragraph = cover_line(f"{label}：{value}", size=14, centered=False)
        paragraph.paragraph_format.space_after = Pt(7)
    doc.add_page_break()


def _set_cell_shading(cell, fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shading = tc_pr.find(qn("w:shd"))
    if shading is None:
        shading = OxmlElement("w:shd")
        tc_pr.append(shading)
    shading.set(qn("w:fill"), fill)


def _set_cell_margins(
    cell,
    *,
    top: int = 90,
    left: int = 110,
    bottom: int = 90,
    right: int = 110,
) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = tc_pr.first_child_found_in("w:tcMar")
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for side, value in (("top", top), ("left", left), ("bottom", bottom), ("right", right)):
        node = tc_mar.find(qn(f"w:{side}"))
        if node is None:
            node = OxmlElement(f"w:{side}")
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def _set_table_borders(table, color: str = "D9D9D9", size: int = 6) -> None:
    tbl_pr = table._tbl.tblPr
    borders = tbl_pr.find(qn("w:tblBorders"))
    if borders is None:
        borders = OxmlElement("w:tblBorders")
        tbl_pr.append(borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = qn(f"w:{edge}")
        border = borders.find(tag)
        if border is None:
            border = OxmlElement(f"w:{edge}")
            borders.append(border)
        border.set(qn("w:val"), "single")
        border.set(qn("w:sz"), str(size))
        border.set(qn("w:space"), "0")
        border.set(qn("w:color"), color)


def _set_repeat_header(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    if tr_pr.find(qn("w:tblHeader")) is None:
        tr_pr.append(OxmlElement("w:tblHeader"))


def _prevent_row_split(row) -> None:
    tr_pr = row._tr.get_or_add_trPr()
    if tr_pr.find(qn("w:cantSplit")) is None:
        tr_pr.append(OxmlElement("w:cantSplit"))


def add_table(doc: Document, table_text: str) -> None:
    raw_rows = [line for line in table_text.splitlines() if line.strip()]
    rows = [line for line in raw_rows if not _is_table_separator(line)]
    parsed = [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in rows]
    if not parsed:
        return

    column_count = max(len(row) for row in parsed)
    table = doc.add_table(rows=len(parsed), cols=column_count)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True
    try:
        table.style = "Table Grid"
    except KeyError:
        pass
    _set_table_borders(table)

    for row_index, values in enumerate(parsed):
        row = table.rows[row_index]
        _prevent_row_split(row)
        if row_index == 0:
            _set_repeat_header(row)
        for column_index in range(column_count):
            text = values[column_index] if column_index < len(values) else ""
            cell = row.cells[column_index]
            cell.vertical_alignment = WD_CELL_VERTICAL_ALIGNMENT.CENTER
            _set_cell_margins(cell)
            if row_index == 0:
                _set_cell_shading(cell, "1F4E78")
            cell.text = ""
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.first_line_indent = Pt(0)
            paragraph.paragraph_format.line_spacing = 1.15
            paragraph.paragraph_format.space_after = Pt(0)
            paragraph.paragraph_format.keep_together = True
            paragraph.alignment = (
                WD_ALIGN_PARAGRAPH.CENTER
                if row_index == 0 or len(re.sub(r"\*\*|`", "", text)) <= 18
                else WD_ALIGN_PARAGRAPH.LEFT
            )
            add_rich_text(
                paragraph,
                text,
                size=10.5,
                base_bold=row_index == 0,
                color="FFFFFF" if row_index == 0 else None,
            )

    spacer = doc.add_paragraph()
    spacer.paragraph_format.first_line_indent = Pt(0)
    spacer.paragraph_format.space_after = Pt(2)
    spacer.paragraph_format.line_spacing = 0.4


def _usable_page_dimensions(doc: Document) -> tuple[int, int]:
    section = doc.sections[-1]
    width = int(section.page_width - section.left_margin - section.right_margin)
    height = int(section.page_height - section.top_margin - section.bottom_margin - Mm(22))
    return width, height


def add_figure(doc: Document, source_md: Path, item: MarkdownItem) -> None:
    image_path = (source_md.parent / item.path).resolve()
    if not image_path.is_file():
        raise FileNotFoundError(f"Markdown image does not exist: {image_path}")

    image = DocxImage.from_file(str(image_path))
    max_width, max_height = _usable_page_dimensions(doc)
    width = min(int(image.width), max_width)
    height = int(width * int(image.height) / max(int(image.width), 1))
    if height > max_height:
        height = max_height
        width = int(height * int(image.width) / max(int(image.height), 1))

    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    paragraph.paragraph_format.first_line_indent = Pt(0)
    paragraph.paragraph_format.space_before = Pt(4)
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.paragraph_format.keep_with_next = True
    paragraph.paragraph_format.keep_together = True
    shape = paragraph.add_run().add_picture(str(image_path), width=width, height=height)
    shape._inline.docPr.set("descr", item.text or image_path.name)

    if item.text:
        caption = doc.add_paragraph(style="Caption")
        add_rich_text(caption, item.text, size=10.5)


def add_body_paragraph(doc: Document, text: str) -> None:
    paragraph = doc.add_paragraph()
    paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    _set_widow_control(paragraph)
    add_rich_text(paragraph, text, size=12)


def add_markdown_body(doc: Document, source_md: Path, items: list[MarkdownItem]) -> None:
    """Render Markdown items, keeping consecutive empty sections tidy."""

    seen_chapter = False
    chapter_has_content = False
    for item in items:
        if item.kind == "h1":
            continue
        if item.kind == "h2":
            paragraph = doc.add_paragraph(style="Heading 1")
            paragraph.paragraph_format.page_break_before = seen_chapter and chapter_has_content
            add_rich_text(
                paragraph,
                item.text,
                size=16,
                east_asia=CJK_SANS_FONT,
                base_bold=True,
            )
            seen_chapter = True
            chapter_has_content = False
            continue
        if item.kind == "h3":
            paragraph = doc.add_paragraph(style="Heading 2")
            add_rich_text(
                paragraph,
                item.text,
                size=13.5,
                east_asia=CJK_SANS_FONT,
                base_bold=True,
            )
            chapter_has_content = True
            continue
        if item.kind == "image":
            add_figure(doc, source_md, item)
        elif item.kind == "table":
            add_table(doc, item.text)
        elif item.kind == "code":
            paragraph = doc.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
            paragraph.paragraph_format.first_line_indent = Pt(0)
            paragraph.paragraph_format.left_indent = Pt(18)
            paragraph.paragraph_format.line_spacing = 1.0
            paragraph.paragraph_format.space_before = Pt(3)
            paragraph.paragraph_format.space_after = Pt(6)
            paragraph.paragraph_format.keep_together = True
            run = paragraph.add_run(item.text)
            set_run_font(run, size=10, latin=LATIN_CODE_FONT, east_asia=CJK_SERIF_FONT)
        elif item.kind in {"olist", "ulist"}:
            if item.kind == "olist":
                # Word's built-in List Number continues numbering across
                # independent Markdown lists. Emit the source number as text
                # instead so every list starts where the Markdown says it does.
                paragraph = doc.add_paragraph()
                paragraph.paragraph_format.left_indent = Pt(30)
                paragraph.paragraph_format.first_line_indent = Pt(-18)
                paragraph.paragraph_format.line_spacing = 1.5
                paragraph.paragraph_format.space_after = Pt(0)
                paragraph.add_run(f"{item.path or '1'}. ")
            else:
                paragraph = doc.add_paragraph(style="List Bullet")
            paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            _set_widow_control(paragraph)
            add_rich_text(paragraph, item.text, size=12)
        elif item.kind == "quote":
            paragraph = doc.add_paragraph()
            paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            paragraph.paragraph_format.left_indent = Pt(24)
            paragraph.paragraph_format.right_indent = Pt(12)
            paragraph.paragraph_format.first_line_indent = Pt(0)
            paragraph.paragraph_format.line_spacing = 1.35
            add_rich_text(paragraph, item.text, size=11.5)
        else:
            add_body_paragraph(doc, item.text)
        chapter_has_content = True


def _body_items(md_text: str) -> list[MarkdownItem]:
    items = parse_md(md_text)
    first_chapter = next((index for index, item in enumerate(items) if item.kind == "h2"), 0)
    return items[first_chapter:]


def build_document(md_path: Path, docx_path: Path, cover: CoverSpec) -> Path:
    """Build one report from Markdown and return the written path."""

    md_path = md_path.resolve()
    docx_path = docx_path.resolve()
    doc = Document()
    configure_document(doc)
    create_cover(doc, cover)
    add_markdown_body(doc, md_path, _body_items(md_path.read_text(encoding="utf-8")))
    docx_path.parent.mkdir(parents=True, exist_ok=True)
    doc.save(docx_path)
    return docx_path


def build(output_path: Path = DOCX_PATH) -> Path:
    return build_document(MD_PATH, output_path, FINAL_COVER)


def main() -> int:
    parser = argparse.ArgumentParser(description="从 Markdown 生成期末课程项目报告 DOCX")
    parser.add_argument("--output", type=Path, default=DOCX_PATH)
    args = parser.parse_args()
    output = build(args.output)
    print(f"已写入：{output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
