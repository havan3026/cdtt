"""Turn files into a list of (page_number, text). Page numbers are kept for citations.

Supports:
- PDF (`.pdf`): exact page-by-page extraction via `pypdf`.
- Word OpenXML (`.docx`): preserves Headings and structured tables, splits pages on Word page/section
  breaks (`<w:br w:type="page"/>`, `<w:pageBreakBefore/>`, `<w:lastRenderedPageBreak/>`, section
  breaks), and paginates un-rendered long sections cleanly along paragraph boundaries.
- Legacy Word 97–2003 (`.doc`): pure-Python OLE2/CFBF + MS-DOC piece-table (`PlcPcd`) extractor with
  table & field-code handling, `\f` page breaks, and Unicode NFC normalization (no external binaries).
- Markdown / plain text (`.md`, `.txt`): page breaks marked by `<!-- page -->` or `\f`.
"""

from __future__ import annotations

import re
import struct
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

PAGE_MARKER = re.compile(r"^\s*<!--\s*page\s*-->\s*$|\f", re.MULTILINE)
SUPPORTED = {".pdf", ".md", ".txt", ".docx", ".doc"}
_W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"

# Vietnamese A4 administrative document density (~1,950–2,100 chars/page, e.g. QĐ 712: 64.7k chars / 33p).
_TARGET_PAGE_CHARS = 2000
_MAX_SINGLE_PAGE_CHARS = 2600

_SENTENCE_END = re.compile(r'[.;:!?)"»”\]]\s*$')
_HEADING_LIKE = re.compile(
    r"^(?:#{1,6}\s+|chương\s+[ivxlcdm\d]+\b|điều\s+\d+\.|phần\s+[ivxlcdm\d]+\b|phụ\s+lục\b|mục\s+\d+\b)",
    re.IGNORECASE,
)


class UnsupportedFileError(ValueError):
    pass


def parse(path: Path) -> list[tuple[int, str]]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _parse_pdf(path)
    if suffix in {".md", ".txt"}:
        text = unicodedata.normalize("NFC", path.read_text(encoding="utf-8", errors="replace"))
        return parse_text(text)
    if suffix == ".docx":
        return _parse_docx(path)
    if suffix == ".doc":
        return _parse_doc(path)
    raise UnsupportedFileError(f"Unsupported file type: {suffix} (supported: {', '.join(sorted(SUPPORTED))})")


def parse_text(text: str) -> list[tuple[int, str]]:
    pages = PAGE_MARKER.split(text)
    return [(i, p.strip()) for i, p in enumerate(pages, 1) if p.strip()]


def _parse_pdf(path: Path) -> list[tuple[int, str]]:
    from pypdf import PdfReader

    reader = PdfReader(str(path))
    pages = [
        (i, unicodedata.normalize("NFC", (page.extract_text() or "").strip()))
        for i, page in enumerate(reader.pages, 1)
    ]
    return [(i, t) for i, t in pages if t]


# ---- Shared pagination helpers for Word (.docx / .doc) -----------------------------------------
def _is_sentence_complete(block: str) -> bool:
    s = block.strip()
    if not s:
        return True
    if _HEADING_LIKE.match(s):
        return True
    return bool(_SENTENCE_END.search(s))


def _is_heading_block(block: str) -> bool:
    s = block.strip()
    return len(s) <= 180 and bool(_HEADING_LIKE.match(s))


def _split_long_block_page(blocks: list[str]) -> list[list[str]]:
    """Split a single long un-paginated section of blocks into A4-sized pages on clean block boundaries."""
    total = sum(len(b) + 2 for b in blocks)
    if total <= _MAX_SINGLE_PAGE_CHARS or len(blocks) <= 1:
        return [blocks]

    subpages: list[list[str]] = []
    cur: list[str] = []
    cur_len = 0

    for idx, blk in enumerate(blocks):
        blk_len = len(blk) + 2
        next_is_body = idx + 1 < len(blocks) and not _is_heading_block(blocks[idx + 1])

        # Start a new page before this block if adding it would exceed the target page budget,
        # while avoiding mid-sentence breaks (OCR line-wrapped docs) and orphaned headings.
        if cur and cur_len + blk_len > _TARGET_PAGE_CHARS:
            prev_complete = _is_sentence_complete(cur[-1])
            # Don't split right after a heading; prefer splitting BEFORE a heading.
            if _is_heading_block(blk) and cur_len >= _TARGET_PAGE_CHARS * 0.55 and prev_complete:
                subpages.append(cur)
                cur = [blk]
                cur_len = blk_len
                continue
            if prev_complete and not _is_heading_block(cur[-1]):
                subpages.append(cur)
                cur = [blk]
                cur_len = blk_len
                continue
            if cur_len >= _MAX_SINGLE_PAGE_CHARS:
                subpages.append(cur)
                cur = [blk]
                cur_len = blk_len
                continue

        # If a heading sits near the bottom of a nearly full page, push the heading to the next page
        # so it stays attached to the section body that follows it.
        if cur and _is_heading_block(blk) and next_is_body and cur_len >= _TARGET_PAGE_CHARS * 0.80:
            if _is_sentence_complete(cur[-1]) and not _is_heading_block(cur[-1]):
                subpages.append(cur)
                cur = [blk]
                cur_len = blk_len
                continue

        cur.append(blk)
        cur_len += blk_len

    if cur:
        # Merge a tiny trailing spillover (e.g. signature line < 250 chars) only if previous page isn't huge
        if len(subpages) >= 1 and cur_len < 220 and sum(len(b) + 2 for b in subpages[-1]) < _MAX_SINGLE_PAGE_CHARS:
            subpages[-1].extend(cur)
        else:
            subpages.append(cur)
    return subpages


def _finalize_word_pages(pages_blocks: list[list[str]]) -> list[tuple[int, str]]:
    """Expand any explicit page sections, sub-paginate overly long un-rendered sections, and number 1..N."""
    final_pages: list[str] = []
    for blocks in pages_blocks:
        cleaned = [unicodedata.normalize("NFC", b.strip()) for b in blocks if b and b.strip()]
        if not cleaned:
            continue
        for sub in _split_long_block_page(cleaned):
            # Still honor any explicit `<!-- page -->` or `\f` written inside block text
            joined = "\n\n".join(sub)
            for part in PAGE_MARKER.split(joined):
                part = part.strip()
                if part:
                    final_pages.append(part)
    return [(i, text) for i, text in enumerate(final_pages, 1)]


# ---- Word OpenXML (.docx) parser with page-break & table awareness -----------------------------
def _cell_text(tc: ET.Element) -> str:
    paras = ["".join(t.text or "" for t in p.iter(f"{_W}t")).strip() for p in tc.findall(f".//{_W}p")]
    return " ".join(p for p in paras if p)


def _format_table_row(header: list[str], cells: list[str]) -> str:
    parts: list[str] = []
    for h, v in zip(header, cells):
        if not v:
            continue
        part = f"{h}: {v}" if h and h != v else v
        if not parts or parts[-1] != part:  # ô gộp bị lặp lại nên bỏ trùng
            parts.append(part)
    return "; ".join(parts)


def _paragraph_breaks(p_elem: ET.Element) -> tuple[bool, bool, bool, bool]:
    """Return (hard_before, soft_before, hard_after, soft_after) for a `<w:p>` element."""
    hard_before = False
    soft_before = False
    hard_after = False
    soft_after = False

    ppr = p_elem.find(f"./{_W}pPr")
    if ppr is not None:
        pb = ppr.find(f"./{_W}pageBreakBefore")
        if pb is not None:
            val = (pb.attrib.get(f"{_W}val") or "true").lower()
            if val not in {"0", "false", "off"}:
                hard_before = True
        sect = ppr.find(f"./{_W}sectPr")
        if sect is not None:
            stype = sect.find(f"./{_W}type")
            st_val = (stype.attrib.get(f"{_W}val") or "nextPage").lower() if stype is not None else "nextPage"
            if st_val != "continuous":
                hard_after = True

    seen_text = False
    for node in p_elem.iter():
        tag = node.tag
        if tag == f"{_W}t" and (node.text or "").strip():
            seen_text = True
        elif tag == f"{_W}br" and node.attrib.get(f"{_W}type") == "page":
            if seen_text:
                hard_after = True
            else:
                hard_before = True
        elif tag == f"{_W}lastRenderedPageBreak":
            if seen_text:
                soft_after = True
            else:
                soft_before = True
    return hard_before, soft_before, hard_after, soft_after


def _row_has_page_break(tr_elem: ET.Element) -> tuple[bool, bool]:
    """Return (has_hard_break, has_soft_break) inside a `<w:tr>` table row."""
    hard = False
    soft = False
    for node in tr_elem.iter():
        tag = node.tag
        if tag == f"{_W}br" and node.attrib.get(f"{_W}type") == "page":
            hard = True
        elif tag == f"{_W}pageBreakBefore":
            val = (node.attrib.get(f"{_W}val") or "true").lower()
            if val not in {"0", "false", "off"}:
                hard = True
        elif tag == f"{_W}lastRenderedPageBreak":
            soft = True
    return hard, soft


def _parse_docx_body_xml(body: ET.Element) -> list[tuple[int, str]]:
    pages_blocks: list[list[str]] = [[]]
    pending_soft_break = False

    def _new_page() -> None:
        nonlocal pending_soft_break
        if pages_blocks[-1]:
            pages_blocks.append([])
        pending_soft_break = False

    for child in body:
        if child.tag == f"{_W}p":
            hard_before, soft_before, hard_after, soft_after = _paragraph_breaks(child)
            text = "".join(t.text or "" for t in child.iter(f"{_W}t")).strip()

            # Paragraph with only a page break and no text
            if not text:
                if hard_before or hard_after:
                    _new_page()
                elif soft_before or soft_after:
                    if pages_blocks[-1] and _is_sentence_complete(pages_blocks[-1][-1]):
                        _new_page()
                    elif pages_blocks[-1]:
                        pending_soft_break = True
                continue

            if hard_before:
                _new_page()
            elif (soft_before or pending_soft_break) and pages_blocks[-1]:
                if _is_sentence_complete(pages_blocks[-1][-1]):
                    _new_page()
                else:
                    pending_soft_break = True

            pstyle = child.find(f"./{_W}pPr/{_W}pStyle")
            style = (pstyle.attrib.get(f"{_W}val", "") if pstyle is not None else "").lower()
            if style.startswith("heading"):
                digits = "".join(ch for ch in style if ch.isdigit())
                level = min(int(digits), 6) if digits else 1
                text = "#" * level + " " + text
            elif style == "title":
                text = "# " + text
            pages_blocks[-1].append(text)

            if hard_after:
                _new_page()
            elif soft_after or (pending_soft_break and _is_sentence_complete(text)):
                if _is_sentence_complete(text):
                    _new_page()
                else:
                    pending_soft_break = True

        elif child.tag == f"{_W}tbl":
            if pending_soft_break and pages_blocks[-1]:
                _new_page()
            trs = child.findall(f"./{_W}tr")
            if not trs:
                continue
            rows_cells = [[_cell_text(tc) for tc in tr.findall(f"./{_W}tc")] for tr in trs]
            header = rows_cells[0]
            if len(trs) == 1:
                hard_r, soft_r = _row_has_page_break(trs[0])
                if (hard_r or soft_r) and pages_blocks[-1]:
                    _new_page()
                line = " | ".join(dict.fromkeys(c for c in header if c))
                if line:
                    pages_blocks[-1].append(line)
                continue
            for tr, cells in zip(trs[1:], rows_cells[1:]):
                hard_r, soft_r = _row_has_page_break(tr)
                if (hard_r or soft_r) and pages_blocks[-1]:
                    _new_page()
                line = _format_table_row(header, cells)
                if line:
                    pages_blocks[-1].append(line)

    return _finalize_word_pages(pages_blocks)


def _parse_docx_xml(path: Path) -> list[tuple[int, str]]:
    with zipfile.ZipFile(path) as zf:
        root = ET.fromstring(zf.read("word/document.xml"))
    body = root.find(f"{_W}body")
    if body is None:
        return []
    return _parse_docx_body_xml(body)


def _parse_docx(path: Path) -> list[tuple[int, str]]:
    """Parse `.docx` with page-break awareness, Heading styles, and column-labeled tables."""
    # Direct XML traversal handles python-docx styles, tables, and Word XML page-break tags uniformly
    # without needing python-docx installed (and works identically when python-docx is installed).
    return _parse_docx_xml(path)


# ---- Legacy Word 97–2003 (.doc) pure-Python OLE2/CFBF + MS-DOC parser --------------------------
_OLE2_MAGIC = b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"
_FREESECT = 0xFFFFFFFF
_ENDOFCHAIN = 0xFFFFFFFE


class _CFBFReader:
    """Minimal pure-Python reader for OLE2 Compound Binary File Format (MS-CFB)."""

    def __init__(self, data: bytes):
        if len(data) < 512 or data[:8] != _OLE2_MAGIC:
            raise UnsupportedFileError("Không phải tệp Microsoft Word nhị phân (.doc) hợp lệ.")
        self.data = data
        self.sec_size = 1 << struct.unpack_from("<H", data, 30)[0]
        self.mini_size = 1 << struct.unpack_from("<H", data, 32)[0]
        self.first_dir_sec = struct.unpack_from("<I", data, 48)[0]
        self.mini_cutoff = struct.unpack_from("<I", data, 56)[0]
        self.first_minifat_sec = struct.unpack_from("<I", data, 60)[0]
        self.first_difat_sec = struct.unpack_from("<I", data, 68)[0]
        self.num_difat_sec = struct.unpack_from("<I", data, 72)[0]

        difat = list(struct.unpack_from("<109I", data, 76))
        sec = self.first_difat_sec
        for _ in range(self.num_difat_sec):
            if sec in (_ENDOFCHAIN, _FREESECT):
                break
            off = (sec + 1) * self.sec_size
            cnt = self.sec_size // 4 - 1
            if off + self.sec_size > len(data):
                break
            difat.extend(struct.unpack_from(f"<{cnt}I", data, off))
            sec = struct.unpack_from("<I", data, off + cnt * 4)[0]

        self.fat: list[int] = []
        for fsec in difat:
            if fsec in (_FREESECT, _ENDOFCHAIN):
                continue
            off = (fsec + 1) * self.sec_size
            if off + self.sec_size <= len(data):
                self.fat.extend(struct.unpack_from(f"<{self.sec_size // 4}I", data, off))

        dir_bytes = self._read_chain(self.first_dir_sec)
        self.entries: dict[str, tuple[int, int]] = {}
        root_start, root_size = _ENDOFCHAIN, 0
        for off in range(0, len(dir_bytes), 128):
            ent = dir_bytes[off : off + 128]
            if len(ent) < 128:
                break
            name_len = struct.unpack_from("<H", ent, 64)[0]
            obj_type = ent[66]
            if obj_type == 0 or name_len < 2 or name_len > 64:
                continue
            name = ent[: name_len - 2].decode("utf-16le", errors="ignore")
            start_sec = struct.unpack_from("<I", ent, 116)[0]
            size = struct.unpack_from("<Q" if self.sec_size == 4096 else "<I", ent, 120)[0]
            if obj_type == 5:
                root_start, root_size = start_sec, size
            elif obj_type == 2:
                self.entries[name] = (start_sec, size)

        self.minifat: list[int] = []
        if self.first_minifat_sec not in (_ENDOFCHAIN, _FREESECT):
            mf_bytes = self._read_chain(self.first_minifat_sec)
            self.minifat = list(struct.unpack(f"<{len(mf_bytes) // 4}I", mf_bytes))
        self.ministream = (
            self._read_chain(root_start)[:root_size]
            if root_start not in (_ENDOFCHAIN, _FREESECT) and root_size
            else b""
        )

    def _read_chain(self, start_sec: int) -> bytes:
        out = bytearray()
        sec = start_sec
        seen: set[int] = set()
        while sec not in (_ENDOFCHAIN, _FREESECT) and sec < len(self.fat) and sec not in seen:
            seen.add(sec)
            off = (sec + 1) * self.sec_size
            out.extend(self.data[off : off + self.sec_size])
            sec = self.fat[sec]
        return bytes(out)

    def _read_mini_chain(self, start_sec: int) -> bytes:
        out = bytearray()
        sec = start_sec
        seen: set[int] = set()
        while sec not in (_ENDOFCHAIN, _FREESECT) and sec < len(self.minifat) and sec not in seen:
            seen.add(sec)
            off = sec * self.mini_size
            out.extend(self.ministream[off : off + self.mini_size])
            sec = self.minifat[sec]
        return bytes(out)

    def read_stream(self, name: str) -> bytes | None:
        if name not in self.entries:
            return None
        start_sec, size = self.entries[name]
        raw = self._read_mini_chain(start_sec) if size < self.mini_cutoff else self._read_chain(start_sec)
        return raw[:size]


def _strip_doc_field_codes(raw: str) -> str:
    """Resolve Word binary field sequences (`\\x13 instr \\x14 display \\x15`) to their visible text."""
    out: list[str] = []
    # Stack items: False = currently inside field instruction (discard); True = inside display text (keep)
    stack: list[bool] = []
    for ch in raw:
        if ch == "\x13":
            stack.append(False)
        elif ch == "\x14":
            if stack:
                stack[-1] = True
        elif ch == "\x15":
            if stack:
                stack.pop()
        else:
            if not stack or all(stack):
                out.append(ch)
    return "".join(out)


def _format_doc_table(rows: list[list[str]]) -> list[str]:
    """Format rows extracted from a binary `.doc` table identically to `.docx` tables."""
    clean_rows = [[c for c in r] for r in rows if any(c for c in r)]
    if not clean_rows:
        return []
    if len(clean_rows) == 1:
        line = " | ".join(dict.fromkeys(c for c in clean_rows[0] if c))
        return [line] if line else []

    header = clean_rows[0]
    # Use column-labeled formatting when header looks like column names (short cells, >= 2 columns)
    use_header = len(header) >= 2 and all(len(c) <= 80 for c in header) and any(header)
    out: list[str] = []
    if use_header:
        for cells in clean_rows[1:]:
            if len(cells) == 1:
                if cells[0]:
                    out.append(cells[0])
                continue
            line = _format_table_row(header, cells)
            if line:
                out.append(line)
    else:
        for cells in clean_rows:
            line = " | ".join(dict.fromkeys(c for c in cells if c))
            if line:
                out.append(line)
    return out


def _clean_doc_text_to_pages(raw: str) -> list[tuple[int, str]]:
    text = _strip_doc_field_codes(raw)
    text = text.replace("\x1f", "")  # optional hyphen (e.g. trư\x1fờng -> trường)
    text = text.replace("\xa0", " ")
    text = unicodedata.normalize("NFC", text)

    # Split on hard page/section break (`\x0c`) first
    raw_pages = text.split("\x0c")
    pages_blocks: list[list[str]] = []

    for rp in raw_pages:
        blocks: list[str] = []
        table_rows: list[list[str]] = []
        current_cells: list[str] = []

        def _flush_table() -> None:
            nonlocal table_rows, current_cells
            if current_cells:
                table_rows.append(current_cells)
                current_cells = []
            if table_rows:
                blocks.extend(_format_doc_table(table_rows))
                table_rows = []

        # Split stream into runs separated by `\x07` (cell/row end) and `\r` (paragraph end)
        buf: list[str] = []
        i = 0
        n = len(rp)
        while i < n:
            ch = rp[i]
            if ch == "\x07":
                cell = re.sub(r"[\x00-\x08\x0e-\x1f]+", "", "".join(buf))
                cell = " ".join(cell.replace("\r", " ").replace("\x0b", " ").split()).strip()
                buf = []
                # In MS-DOC, `\x07\x07` terminates a table row; a single `\x07` terminates a cell
                if i + 1 < n and rp[i + 1] == "\x07":
                    if cell or current_cells:
                        current_cells.append(cell)
                    if current_cells:
                        table_rows.append(current_cells)
                        current_cells = []
                    i += 2
                    # Consume any extra trailing `\x07` from nested row endings
                    while i < n and rp[i] == "\x07":
                        i += 1
                    continue
                current_cells.append(cell)
                i += 1
                continue
            if ch == "\r":
                # Inside a table cell, `\r` is an inner paragraph break; outside a table, it ends a paragraph
                if current_cells or (i + 1 < n and "\x07" in rp[i : min(n, i + 400)] and _is_inside_cell(rp, i)):
                    buf.append(" ")
                else:
                    _flush_table()
                    para = re.sub(r"[\x00-\x08\x0e-\x1f]+", "", "".join(buf))
                    para = " ".join(para.replace("\x0b", " ").split()).strip()
                    buf = []
                    if para:
                        blocks.append(para)
                i += 1
                continue
            buf.append(ch)
            i += 1

        if buf:
            _flush_table()
            para = re.sub(r"[\x00-\x08\x0e-\x1f]+", "", "".join(buf))
            para = " ".join(para.replace("\x0b", " ").split()).strip()
            if para:
                blocks.append(para)
        else:
            _flush_table()

        if blocks:
            pages_blocks.append(blocks)

    return _finalize_word_pages(pages_blocks)


def _is_inside_cell(text: str, cr_pos: int) -> bool:
    """Heuristic: check if a `\\r` occurs inside a table cell (before the next `\\x07` without double `\\r`)."""
    next_cell = text.find("\x07", cr_pos + 1)
    if next_cell == -1:
        return False
    # If there's another `\x07` right after `cr_pos` and we already saw `\x07` earlier in this table
    prev_cell = text.rfind("\x07", max(0, cr_pos - 600), cr_pos)
    return prev_cell != -1 and (next_cell - cr_pos) < 500


def _parse_doc(path: Path) -> list[tuple[int, str]]:
    """Parse legacy Word `.doc` (OLE2 binary, or misnamed `.docx`) into `(page, text)` tuples."""
    data = path.read_bytes()
    # Some `.doc` files are actually OpenXML `.docx` archives renamed to `.doc`
    if data[:4] == b"PK\x03\x04":
        return _parse_docx(path)
    if data[:8] != _OLE2_MAGIC:
        raise UnsupportedFileError(f"Tệp .doc không đúng định dạng Word nhị phân: {path.name}")

    cf = _CFBFReader(data)
    wd = cf.read_stream("WordDocument")
    if wd is None or len(wd) < 0x01AA:
        raise UnsupportedFileError(f"Không tìm thấy luồng WordDocument trong tệp .doc: {path.name}")

    flags = struct.unpack_from("<H", wd, 10)[0]
    if flags & 0x0100:
        raise UnsupportedFileError(f"Tệp .doc đang được đặt mật khẩu mã hóa: {path.name}")
    table_name = "1Table" if (flags & 0x0200) else "0Table"
    tbl = cf.read_stream(table_name)
    if tbl is None:
        raise UnsupportedFileError(f"Thiếu bảng cấu trúc {table_name} trong tệp .doc: {path.name}")

    ccp_text = struct.unpack_from("<I", wd, 0x004C)[0]
    fc_clx, lcb_clx = struct.unpack_from("<II", wd, 0x01A2)
    clx = tbl[fc_clx : fc_clx + lcb_clx]

    pos = 0
    while pos < len(clx) and clx[pos] == 0x01:
        cb_grpprl = struct.unpack_from("<H", clx, pos + 1)[0]
        pos += 3 + cb_grpprl
    if pos >= len(clx) or clx[pos] != 0x02:
        raise UnsupportedFileError(f"Không đọc được bảng văn bản (PlcPcd) trong tệp .doc: {path.name}")

    lcb_pcdt = struct.unpack_from("<I", clx, pos + 1)[0]
    plc_pcd = clx[pos + 5 : pos + 5 + lcb_pcdt]
    n = (lcb_pcdt - 4) // 12
    cps = struct.unpack_from(f"<{n + 1}I", plc_pcd, 0)
    pcd_base = (n + 1) * 4

    pieces: list[str] = []
    for idx in range(n):
        cp_start, cp_end = cps[idx], cps[idx + 1]
        if cp_start >= ccp_text:
            break
        cp_end = min(cp_end, ccp_text)
        char_count = cp_end - cp_start
        fc_raw = struct.unpack_from("<I", plc_pcd, pcd_base + idx * 8 + 2)[0]
        is_ansi = bool(fc_raw & 0x40000000)
        fc = fc_raw & 0x3FFFFFFF
        if is_ansi:
            byte_off = fc // 2
            pieces.append(wd[byte_off : byte_off + char_count].decode("cp1252", errors="replace"))
        else:
            byte_off = fc
            pieces.append(wd[byte_off : byte_off + char_count * 2].decode("utf-16le", errors="replace"))

    return _clean_doc_text_to_pages("".join(pieces))
