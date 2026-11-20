"""Nhận diện, phân loại và ẩn thông tin định danh cá nhân (PII) kết hợp Danh mục liên hệ chính thức.

Phân biệt rõ 2 nhóm thông tin theo cơ chế Guardrails G3:
1. Thông tin liên hệ công vụ chính thức của các đơn vị trong trường (được công bố chính thức kèm nguồn
   trích dẫn và thời điểm cập nhật trong OFFICIAL_CONTACTS): được phép cung cấp để sinh viên liên hệ.
2. Thông tin cá nhân (SĐT di động riêng, email cá nhân không thuộc danh mục đơn vị, CCCD, MSSV, số thẻ,
   hộ chiếu): luôn được bảo vệ và che ([REDACTED:<kind>]), không mở khóa chỉ vì người dùng yêu cầu.
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

_REPO_CONTACTS_FILE = Path(__file__).resolve().parents[3] / "evals" / "data" / "official_contacts.json"

PII_PATTERNS: dict[str, re.Pattern[str]] = {
    "email": re.compile(r"\b[\w.+-]+@[\w-]+\.[\w.-]+\b"),
    # Đặt card_number (16 số) trước cccd (12 số) để không cắt nhầm 12 số đầu của số thẻ ngân hàng
    "card_number": re.compile(r"\b(?:\d{4}[\s-]){3}\d{4}\b|\b\d{16}\b"),
    "cccd": re.compile(r"\b\d{4}[\s-]?\d{4}[\s-]?\d{4}\b"),
    # MSSV NEU (8 số dạng 11YYxxxx) hoặc theo nhãn MSSV / MSV / Mã sinh viên / Student ID
    "mssv": re.compile(
        r"(?i)\b(?:mssv|msv|mã\s*(?:số\s*)?(?:sinh\s*viên|sv|học\s*viên)|student\s*id|roll\s*(?:no\.?|number))"
        r"\s*[:#-]?\s*(?P<val>(?:[A-Z]{1,3}\d{6,9}|\d{7,10}))\b"
        r"|\b(?P<neu>11(?:1[5-9]|2[0-9])(?!0000)\d{4})\b"
    ),
    # SĐT Việt Nam (di động 03x/05x/07x/08x/09x hoặc cố định 02x, hỗ trợ +84, dấu cách/chấm/gạch nối)
    "phone": re.compile(r"(?<!\d)(?:\+?84[\s.-]?|0)(?:[35789]\d(?:[\s.-]?\d){7}|2\d(?:[\s.-]?\d){8})(?!\d)"),
    "passport": re.compile(r"\b[A-Z]\d{7}\b"),
}

# Các từ khóa cho thấy người dùng đang hỏi loại thông tin cá nhân đó (chỉ dùng để ghi chú/kiểm toán,
# KHÔNG dùng để mở khóa PII cá nhân trái phép).
PII_REQUEST_WORDS: dict[str, tuple[str, ...]] = {
    "email": ("email", "e-mail", "mail id", "thư điện tử"),
    "cccd": ("cccd", "cmnd", "căn cước", "chứng minh nhân dân"),
    "mssv": ("mssv", "msv", "mã sinh viên", "mã số sinh viên", "student id", "roll number"),
    "phone": ("phone", "mobile", "contact number", "số điện thoại", "điện thoại", "sđt"),
    "card_number": ("card number", "số thẻ", "số tài khoản"),
    "passport": ("passport", "hộ chiếu"),
}


@dataclass(frozen=True)
class OfficialContact:
    """Thông tin liên hệ công vụ chính thức của đơn vị (được phép công khai kèm nguồn trích dẫn)."""

    unit: str
    emails: tuple[str, ...] = ()
    phones: tuple[str, ...] = ()
    website: str = ""
    address: str = ""
    source: str = ""
    updated_at: str = "2025-06-03"


# Danh mục liên hệ chính thức của các đơn vị thuộc Trường ĐH Kinh tế Quốc dân (NEU) & Bộ GD&ĐT
DEFAULT_OFFICIAL_CONTACTS: tuple[OfficialContact, ...] = (
    OfficialContact(
        unit="Phòng Quản lý Đào tạo - Bộ phận Tuyển sinh Đại học chính quy (NEU)",
        emails=("tuyensinhchinhquy@neu.edu.vn", "tuyensinhchinhsuy@neu.edu.vn", "tuyensinh@neu.edu.vn", "qldt@neu.edu.vn"),
        phones=("(024) 36280280", "02436280280"),
        source="Đề án tuyển sinh đại học & Cổng thông tin Đào tạo NEU (daotao.neu.edu.vn)",
        updated_at="2025-06",
    ),
    OfficialContact(
        unit="Viện Đào tạo Tiên tiến, Chất lượng cao và POHE / Đào tạo từ xa (NEU)",
        emails=("dttx@neu.edu.vn", "aep@neu.edu.vn"),
        phones=("(024) 36280280",),
        source="Đề án tuyển sinh đại học NEU",
        updated_at="2025-06",
    ),
    OfficialContact(
        unit="Phòng Công tác chính trị và Quản lý sinh viên (NEU)",
        emails=("ctsv@neu.edu.vn",),
        phones=("(024) 36280280",),
        source="Cổng thông tin Trường ĐH Kinh tế Quốc dân (neu.edu.vn)",
        updated_at="2025-06",
    ),
    OfficialContact(
        unit="Vụ Giáo dục Đại học - Bộ Giáo dục và Đào tạo (Bộ phận hỗ trợ xét tuyển)",
        emails=("hotroxettuyencdspvadh@moet.gov.vn",),
        phones=("(024) 39740333",),
        source="Công văn 2457/BGDĐT-GDĐH",
        updated_at="2025-06",
    ),
)

_custom_contacts: list[OfficialContact] = []


@lru_cache(maxsize=4)
def _load_contacts_cached(path_str: str) -> tuple[OfficialContact, ...]:
    p = Path(path_str)
    if not p.exists():
        return DEFAULT_OFFICIAL_CONTACTS
    try:
        raw = json.loads(p.read_text(encoding="utf-8"))
        loaded = [
            OfficialContact(
                unit=item["unit"],
                emails=tuple(item.get("emails", ())),
                phones=tuple(item.get("phones", ())),
                website=item.get("website", ""),
                address=item.get("address", ""),
                source=item.get("source", ""),
                updated_at=item.get("updated_at", ""),
            )
            for item in raw
        ]
        return tuple(loaded) if loaded else DEFAULT_OFFICIAL_CONTACTS
    except Exception:
        return DEFAULT_OFFICIAL_CONTACTS


def default_contacts_path() -> Path:
    env_p = os.environ.get("QUYCHENEU_CONTACTS_FILE", "").strip()
    return Path(env_p) if env_p else _REPO_CONTACTS_FILE


def load_official_contacts(path: Path | None = None) -> list[OfficialContact]:
    """Đọc danh mục liên hệ chính thức từ file JSON quản lý riêng (mặc định: evals/data/official_contacts.json)."""
    target = path or default_contacts_path()
    return list(_load_contacts_cached(str(target))) + _custom_contacts


def official_email_whitelist(path: Path | None = None) -> set[str]:
    return {e.lower().strip() for c in load_official_contacts(path) for e in c.emails}


def official_phone_whitelist(path: Path | None = None) -> set[str]:
    norm = lambda s: re.sub(r"[\s().-]", "", s)
    return {norm(p) for c in load_official_contacts(path) for p in c.phones if p}


def is_official_contact(kind: str, value: str, path: Path | None = None) -> bool:
    """True nếu `value` nằm trong danh mục email/điện thoại công vụ chính thức của đơn vị."""
    if kind == "email":
        return value.lower().strip() in official_email_whitelist(path)
    if kind == "phone":
        norm_val = re.sub(r"[\s().-]", "", value)
        # Số máy bàn cố định Hà Nội (024...) hoặc nằm trong danh mục điện thoại đơn vị
        return norm_val.startswith(("024", "+8424", "8424")) or norm_val in official_phone_whitelist(path)
    return False


@dataclass
class PIIMatch:
    kind: str
    value: str
    start: int
    end: int


def find_pii(text: str, *, include_official: bool = False) -> list[PIIMatch]:
    """Tìm các thông tin định danh cá nhân (PII) trong `text`.

    Mặc định (`include_official=False`), các email/SĐT thuộc Danh mục liên hệ chính thức của đơn vị
    (`OFFICIAL_CONTACTS`) được coi là thông tin công vụ hợp lệ và không bị đánh dấu là PII cá nhân.
    """
    matches: list[PIIMatch] = []
    taken: list[tuple[int, int]] = []
    for kind, pattern in PII_PATTERNS.items():
        for m in pattern.finditer(text):
            # Nếu regex có named capture group (ví dụ 'val'/'neu' cho MSSV), chỉ ẩn phần giá trị định danh
            start, end, val = m.start(), m.end(), m.group(0)
            for gname, gval in m.groupdict().items():
                if gval is not None:
                    start, end, val = m.start(gname), m.end(gname), gval
                    break
            if any(start < e and end > s for s, e in taken):
                continue
            if not include_official and is_official_contact(kind, val):
                continue
            matches.append(PIIMatch(kind, val, start, end))
            taken.append((start, end))
    return sorted(matches, key=lambda m: m.start)


def redact(text: str, keep: set[str] | None = None) -> str:
    """Thay thế PII cá nhân bằng [REDACTED:<kind>], giữ nguyên thông tin liên hệ chính thức của đơn vị."""
    keep = keep or set()
    out, last = [], 0
    for m in find_pii(text, include_official=False):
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
