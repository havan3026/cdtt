"""Trích xuất các sự kiện có cấu trúc (Key: Value) từ hồ sơ cá nhân để phục vụ nhánh trả lời nhanh System 1."""

from __future__ import annotations

import re

_LINE = re.compile(r"^\s*(?:[-*•]\s*)?(?P<key>[^\W\d_][\w ()/&.,'-]{1,60}?)\s*[:=]\s*(?P<value>\S.{0,200})$")
_MD = re.compile(r"[*_`#>]")


def extract_facts(pages: list[tuple[int, str]]) -> list[tuple[int, str, str]]:
    facts: list[tuple[int, str, str]] = []
    for page, text in pages:
        for raw in text.splitlines():
            line = _MD.sub("", raw).strip()
            m = _LINE.match(line)
            if not m:
                continue
            key, value = m.group("key").strip(), m.group("value").strip()
            if key.lower().startswith(("http", "note", "lưu ý", "ghi chú")) or len(key.split()) > 10:
                continue
            facts.append((page, key, value))
    return facts
