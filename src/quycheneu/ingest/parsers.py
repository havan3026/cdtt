"""Turn files into a list of (page_number, text). Page numbers are kept for citations.

Markdown/text files can mark page breaks with a line containing only `<!-- page -->` or a form feed.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

PAGE_MARKER = re.compile(r"^\s*<!--\s*page\s*-->\s*$|\f", re.MULTILINE)
SUPPORTED = {".pdf", ".md", ".txt", ".docx"}
_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"


class UnsupportedFileError(ValueError):
    pass


def parse(path: Path) -> list[tuple[int, str]]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _parse_pdf(path)
    if suffix in {".md", ".txt"}:
        return parse_text(path.read_text(encoding="utf-8", errors="replace"))
    if suffix == ".docx":
        return _parse_docx(path)
    raise UnsupportedFileError(f"Unsupported file type: {suffix} (supported: {', '.join(sorted(SUPPORTED))})")


def parse_text(text: str) -> list[tuple[int, str]]:
    pages = PAGE_MARKER.split(text)
    return [(i, p.strip()) for i, p in enumerate(pages, 1) if p.strip()]


def _parse_pdf(path: Path) -> list[tuple[int, str]]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = [(i, (page.extract_text() or "").strip()) for i, page in enumerate(reader.pages, 1)]
    return [(i, t) for i, t in pages if t]


def _cell_text(tc: ET.Element) -> str:
    paras = ["".join(t.text or "" for t in p.iter(f"{_W}t")).strip() for p in tc.findall(f".//{_W}p")]
    return " ".join(p for p in paras if p)


def _parse_docx_xml(path: Path) -> list[tuple[int, str]]:
    with zipfile.ZipFile(path) as zf:
        root = ET.fromstring(zf.read("word/document.xml"))
    body = root.find(f"{_W}body")
    if body is None:
        return []
    blocks: list[str] = []
    for child in body:
        if child.tag == f"{_W}p":
            text = "".join(t.text or "" for t in child.iter(f"{_W}t")).strip()
            if not text:
                continue
            pstyle = child.find(f"./{_W}pPr/{_W}pStyle")
            style = (pstyle.attrib.get(f"{_W}val", "") if pstyle is not None else "").lower()
            if style.startswith("heading"):
                digits = "".join(ch for ch in style if ch.isdigit())
                level = min(int(digits), 6) if digits else 1
                text = "#" * level + " " + text
            elif style == "title":
                text = "# " + text
            blocks.append(text)
        elif child.tag == f"{_W}tbl":
            rows = [[_cell_text(tc) for tc in tr.findall(f"./{_W}tc")] for tr in child.findall(f"./{_W}tr")]
            if not rows:
                continue
            header = rows[0]
            if len(rows) == 1:
                blocks.append(" | ".join(dict.fromkeys(c for c in header if c)))
                continue
            for cells in rows[1:]:
                parts: list[str] = []
                for h, v in zip(header, cells):
                    if not v:
                        continue
                    part = f"{h}: {v}" if h and h != v else v
                    if not parts or parts[-1] != part:  # ô gộp bị lặp lại nên bỏ trùng
                        parts.append(part)
                line = "; ".join(parts)
                if line:
                    blocks.append(line)
    return parse_text("\n\n".join(blocks))


def _parse_docx(path: Path) -> list[tuple[int, str]]:
    try:
        import docx  # python-docx
        from docx.table import Table
        from docx.text.paragraph import Paragraph
    except ImportError:
        return _parse_docx_xml(path)
    document = docx.Document(str(path))
    blocks: list[str] = []
    for child in document.element.body.iterchildren():
        if child.tag.endswith("}p"):
            para = Paragraph(child, document)
            text = para.text.strip()
            if not text:
                continue
            style = (para.style.name or "").lower() if para.style is not None else ""
            if style.startswith("heading"):
                digits = "".join(ch for ch in style if ch.isdigit())
                level = min(int(digits), 6) if digits else 1
                text = "#" * level + " " + text
            elif style == "title":
                text = "# " + text
            blocks.append(text)
        elif child.tag.endswith("}tbl"):
            table = Table(child, document)
            rows = [[cell.text.strip().replace("\n", " ") for cell in row.cells] for row in table.rows]
            if not rows:
                continue
            header = rows[0]
            if len(rows) == 1:
                blocks.append(" | ".join(dict.fromkeys(c for c in header if c)))
                continue
            for cells in rows[1:]:
                parts: list[str] = []
                for h, v in zip(header, cells):
                    if not v:
                        continue
                    part = f"{h}: {v}" if h and h != v else v
                    if not parts or parts[-1] != part:  # ô gộp bị lặp lại nên bỏ trùng
                        parts.append(part)
                line = "; ".join(parts)
                if line:
                    blocks.append(line)
    return parse_text("\n\n".join(blocks))
