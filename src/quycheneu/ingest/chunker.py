"""Page-aware, topic-aware, and Vietnamese legal-clause-aware chunking.

Design goals:
- Chunks never cross a page boundary (so every chunk cites its exact page `p.X`).
- Chunks split cleanly on Markdown headings (`#`–`######`) AND Vietnamese legal structure
  markers (`Chương`, `Phụ lục`, `Mục`, `Điều`) so two articles (`Điều`) never mix in one chunk.
- Colon lead-in lines (`...các trường hợp sau:`, `...đủ các điều kiện sau:`) stay attached to
  their following list/clause items (`a)`, `b)`, `1.`, `-`, `+`, `TT:`) with a soft budget.
- When a long article spans multiple chunks on the same page, a compact overlap/context prefix
  (colon lead-in line or trailing sentence, ~120 chars) is carried into the continuation chunk so
  clauses (`b)`, `c)`, `d)`, `đ)`) never lose their parent heading or lead-in condition.
"""

from __future__ import annotations

import re

_PARAGRAPH = re.compile(r"\n\s*\n")
_MD_HEADING = re.compile(r"^(#{1,6})\s+(.+?)\s*#*\s*$")
_LEGAL_L1 = re.compile(r"^(?:chương|phần|phụ\s+lục)\s+[ivxlcdm\d]+(?:\s*[.:–-].*)?$", re.IGNORECASE)
_LEGAL_L2 = re.compile(r"^(?:điều|mục)\s+\d+(?:\.\d+)*(?:\s*[.:–-].*)?$", re.IGNORECASE)
_LIST_ITEM = re.compile(r"^(?:[a-zđ]\)|[-*•+]|\(\d+\)|\d+\.\s|TT:\s*\d+)", re.IGNORECASE)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+")


def heading(paragraph: str) -> tuple[int, str] | None:
    """Return `(level, name)` for Markdown `#` headings or Vietnamese legal headers (`Chương`, `Điều`, `Mục`, `Phụ lục`)."""
    if not paragraph:
        return None
    first_line = paragraph.splitlines()[0].strip()
    if not first_line:
        return None
    if m := _MD_HEADING.match(first_line):
        return (len(m.group(1)), m.group(2).strip())
    if len(first_line) <= 180:
        if _LEGAL_L1.match(first_line):
            return (1, first_line)
        if _LEGAL_L2.match(first_line):
            return (2, first_line)
    return None


def _is_colon_lead(para: str) -> bool:
    s = para.strip()
    return bool(s) and s.endswith(":") and len(s) <= 320


def _is_list_para(para: str) -> bool:
    s = para.strip()
    return bool(s) and bool(_LIST_ITEM.match(s))


def _split_paragraphs(text: str) -> list[str]:
    """Split a page into paragraphs; for single-newline PDF pages, also split on legal headings & colon-led lists."""
    raw_paras = [p.strip() for p in _PARAGRAPH.split(text) if p.strip()]
    out: list[str] = []
    for p in raw_paras:
        if "\n" not in p:
            out.append(p)
            continue
        lines = [ln.strip() for ln in p.splitlines() if ln.strip()]
        # Only re-segment single-newline blocks when they actually embed headings or colon-led list items
        if not any(heading(ln) or _is_list_para(ln) for ln in lines[1:]):
            out.append(p)
            continue
        cur: list[str] = []
        for idx, ln in enumerate(lines):
            prev_ln = cur[-1] if cur else ""
            if cur and (heading(ln) or _is_list_para(ln) or (_is_colon_lead(prev_ln) and _is_list_para(ln))):
                out.append("\n".join(cur))
                cur = [ln]
            elif cur and heading(prev_ln):
                out.append("\n".join(cur))
                cur = [ln]
            else:
                cur.append(ln)
        if cur:
            out.append("\n".join(cur))
    return out


def _continuation_prefix(prev_paras: list[str], next_para: str, topic: str | None, overlap: int) -> str:
    """Build a compact context prefix for a continuation chunk within the same page & topic."""
    if not prev_paras or overlap <= 0:
        return ""

    # If the continuation starts with a list/sub-clause item, carry the nearest colon lead-in line
    # (e.g. "1. Sinh viên được xét và công nhận tốt nghiệp khi có đủ các điều kiện sau:") so the
    # continuation chunk stays self-contained for both BM25 and dense/LLM retrieval.
    if _is_list_para(next_para):
        for p in reversed(prev_paras):
            if _is_colon_lead(p):
                return p if len(p) <= max(overlap * 2, 240) else p[-max(overlap * 2, 240):].lstrip()

    # Otherwise, carry the last complete sentence (up to `overlap` chars) or the article heading
    last = prev_paras[-1].strip()
    if not last:
        return ""
    sents = [s.strip() for s in _SENTENCE_SPLIT.split(last) if s.strip()]
    tail = sents[-1] if sents else last
    if len(tail) > overlap:
        # Trim to word boundary near `overlap`
        cut = tail.rfind(" ", 0, overlap)
        tail = tail[: cut if cut > 40 else overlap].strip()
    if topic and topic.lower() not in tail.lower() and not _is_list_para(next_para) and len(topic) <= 140:
        cand = f"{topic}\n{tail}" if tail and tail != topic else topic
        return cand if len(cand) <= overlap + 140 else tail
    return tail


def chunk_with_topics(
    pages: list[tuple[int, str]],
    max_chars: int = 900,
    *,
    overlap: int = 120,
    soft_max_chars: int | None = None,
) -> list[tuple[int, str, str | None]]:
    """[(page, text, topic)]. Keeps legal articles & colon-led lists intact and carries overlap across splits."""
    soft_limit = soft_max_chars if soft_max_chars is not None else max(max_chars, int(max_chars * 1.25))
    chunks: list[tuple[int, str, str | None]] = []
    title: str | None = None
    section: str | None = None

    for page, text in pages:
        paras = _split_paragraphs(text)
        buf_paras: list[str] = []
        buf_len = 0

        def _flush(topic_val: str | None) -> None:
            nonlocal buf_paras, buf_len
            if buf_paras:
                chunks.append((page, "\n\n".join(buf_paras), topic_val))
                buf_paras = []
                buf_len = 0

        for idx, para in enumerate(paras):
            h = heading(para)
            if h:
                _flush(section or title)
                level, name = h
                if level == 1:
                    title, section = name, None
                else:
                    section = name

            topic = section or title
            next_para = paras[idx + 1] if idx + 1 < len(paras) else ""

            # Don't strand a colon lead-in line (or split its whole list) at the tail of a populated chunk.
            if buf_paras and _is_colon_lead(para) and _is_list_para(next_para):
                list_block_len = len(para)
                j = idx + 1
                while j < len(paras) and j - idx <= 6 and _is_list_para(paras[j]):
                    list_block_len += len(paras[j]) + 2
                    j += 1
                if buf_len + list_block_len + 2 > soft_limit:
                    _flush(topic)

            # Decide whether to flush before adding `para`.
            # Allow slight overflow up to `soft_limit` when adding a list item keeps an enumeration intact.
            limit = soft_limit if (_is_list_para(para) and buf_paras and any(_is_colon_lead(p) or _is_list_para(p) for p in buf_paras[-2:])) else max_chars
            if buf_paras and buf_len + len(para) + 2 > limit:
                prev_snapshot = list(buf_paras)
                _flush(topic)
                if overlap > 0 and not h:
                    prefix = _continuation_prefix(prev_snapshot, para, topic, overlap)
                    if prefix and prefix not in para and len(prefix) + len(para) + 2 <= soft_limit:
                        buf_paras.append(prefix)
                        buf_len = len(prefix)

            # Very long single paragraph: split on sentence/space boundaries with overlap.
            if len(para) > max_chars:
                if buf_paras and buf_len + len(para) + 2 > soft_limit:
                    _flush(topic)
                rem = para
                while len(rem) > max_chars:
                    cut = max(rem.rfind(". ", 0, max_chars), rem.rfind("; ", 0, max_chars), rem.rfind(" ", 0, max_chars))
                    cut = cut + 1 if cut > 0 else max_chars
                    piece = rem[:cut].strip()
                    if buf_paras:
                        buf_paras.append(piece)
                        _flush(topic)
                    else:
                        chunks.append((page, piece, topic))
                    rem = rem[cut:].strip()
                    if overlap > 0 and rem:
                        ov_cut = max(0, len(piece) - overlap)
                        sp = piece.find(" ", ov_cut)
                        ov_tail = piece[sp + 1 :].strip() if sp != -1 else piece[ov_cut:].strip()
                        if ov_tail and len(ov_tail) + len(rem) + 1 <= soft_limit:
                            buf_paras = [ov_tail]
                            buf_len = len(ov_tail)
                if rem:
                    buf_paras.append(rem)
                    buf_len = sum(len(p) for p in buf_paras) + 2 * (len(buf_paras) - 1)
                continue

            buf_paras.append(para)
            buf_len = buf_len + len(para) + (2 if len(buf_paras) > 1 else 0)

        _flush(section or title)
    return chunks


def chunk_pages(pages: list[tuple[int, str]], max_chars: int = 900) -> list[tuple[int, str]]:
    """[(page, text)], for callers that don't need topics."""
    return [(page, text) for page, text, _ in chunk_with_topics(pages, max_chars)]
