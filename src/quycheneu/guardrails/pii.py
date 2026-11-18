"""Nhận diện và ẩn thông tin định danh cá nhân (PII) dựa trên biểu thức chính quy."""

from __future__ import annotations

import re
from dataclasses import dataclass

PII_PATTERNS: dict[str, re.Pattern[str]] = {
    "email": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    "cccd": re.compile(r"\b\d{4}\s?\d{4}\s?\d{4}\b"),
    "mssv": re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
    "phone": re.compile(r"(?<!\d)(?:\+?(?:84|91)[\s-]?)?0?[356789]\d{8,9}(?!\d)"),
    "card_number": re.compile(r"\b(?:\d{4}[\s-]){3}\d{4}\b"),
    "passport": re.compile(r"\b[A-Z]\d{7}\b"),
}

# Các từ khóa cho thấy người dùng chủ động hỏi loại thông tin cá nhân đó
PII_REQUEST_WORDS: dict[str, tuple[str, ...]] = {
    "email": ("email", "e-mail", "mail id", "thư điện tử"),
    "cccd": ("cccd", "cmnd", "căn cước", "uid"),
    "mssv": ("mssv", "mã sinh viên", "pan"),
    "phone": ("phone", "mobile", "contact number", "số điện thoại", "điện thoại"),
    "card_number": ("card number", "số thẻ"),
    "passport": ("passport", "hộ chiếu"),
}


@dataclass
class PIIMatch:
    kind: str
    value: str
    start: int
    end: int


def find_pii(text: str) -> list[PIIMatch]:
    matches: list[PIIMatch] = []
    taken: list[tuple[int, int]] = []
    for kind, pattern in PII_PATTERNS.items():
        for m in pattern.finditer(text):
            if any(m.start() < e and m.end() > s for s, e in taken):
                continue
            matches.append(PIIMatch(kind, m.group(0), m.start(), m.end()))
            taken.append((m.start(), m.end()))
    return sorted(matches, key=lambda m: m.start)


def redact(text: str, keep: set[str] | None = None) -> str:
    """Thay thế PII bằng [REDACTED:<kind>], ngoại trừ các loại nằm trong `keep`."""
    keep = keep or set()
    out, last = [], 0
    for m in find_pii(text):
        if m.kind in keep:
            continue
        out.append(text[last:m.start])
        out.append(f"[REDACTED:{m.kind}]")
        last = m.end
    out.append(text[last:])
    return "".join(out)


def requested_pii_kinds(question: str) -> set[str]:
    q = question.lower()
    return {kind for kind, words in PII_REQUEST_WORDS.items() if any(w in q for w in words)}
