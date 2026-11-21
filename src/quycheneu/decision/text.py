"""Small text helpers shared by System-1 components."""

from __future__ import annotations

import re

from quycheneu.storage import content_tokens

# Unambiguous Vietnamese student shorthand / teencode and NEU academic abbreviations.
# Boundary guards (?<![\w@./-]) ... (?![\w@./-]) protect emails (qldt@neu.edu.vn),
# URLs, document codes, and cohort tags (K60, K63, K66).
_SHORTHAND_RULES: tuple[tuple[re.Pattern[str], str], ...] = tuple(
    (re.compile(rf"(?<![\w@./-]){pat}(?![\w@./-])", re.IGNORECASE), repl)
    for pat, repl in (
        # Multi-word phrases & common unambiguous Vietnamese academic typos first
        (r"học\s+bổn", "học bổng"),
        (r"đăng\s+kí", "đăng ký"),
        (r"rèn\s+luyên", "rèn luyện"),
        (r"tố\s+nghiệp", "tốt nghiệp"),
        (r"tốt\s+nghiêp", "tốt nghiệp"),
        (r"tích\s+luy", "tích lũy"),
        (r"quy\s+chê", "quy chế"),
        (r"cảnh\s+báo\s+học\s+tâp", "cảnh báo học tập"),
        (r"(?:hạ|tụt|giảm)\s+bằng(?:\s+tốt\s+nghiệp)?", "giảm đi một mức xếp loại tốt nghiệp"),
        (r"hạ\s+(?:bậc|hạng)\s+tốt\s+nghiệp", "giảm đi một mức xếp loại tốt nghiệp"),
        (r"đủ\s+(?:đk|dk)", "đủ điều kiện"),
        (r"(?:đk|dk)\s+học\s+phần", "đăng ký học phần"),
        (r"(?:đk|dk)\s+tín\s+chỉ", "đăng ký tín chỉ"),
        (r"bao\s+h", "bao giờ"),
        (r"làm\s+j", "làm gì"),
        (r"cần\s+j", "cần gì"),
        (r"là\s+j", "là gì"),
        (r"có\s+j", "có gì"),
        # Unambiguous chat / teencode shorthand
        (r"(?:ko|k0|khong|k)", "không"),
        (r"(?:đc|dc)", "được"),
        (r"j", "gì"),
        (r"(?:bn|nhiu)", "bao nhiêu"),
        (r"(?<!bao\s)nhiêu", "bao nhiêu"),
        (r"(?:ntn|tnao|tnào)", "như thế nào"),
        (r"bh", "bao giờ"),
        (r"trc", "trước"),
        (r"(?:đag|dg)", "đang"),
        (r"(?:mng|mn)", "mọi người"),
        # Unambiguous NEU academic abbreviations
        (r"đtbtl|dtbtl", "điểm trung bình tích lũy"),
        (r"đtbc|dtbc", "điểm trung bình chung"),
        (r"đtb|dtb", "điểm trung bình"),
        (r"đrl|drl", "điểm rèn luyện"),
        (r"hbkkht|hbkk|kkht", "học bổng khuyến khích học tập"),
        (r"hb", "học bổng"),
        (r"đkhp|dkhp", "đăng ký học phần"),
        (r"kltn", "khóa luận tốt nghiệp"),
        (r"tttn", "thực tập tốt nghiệp"),
        (r"cđr|cdr", "chuẩn đầu ra"),
        (r"ctđt|ctdt", "chương trình đào tạo"),
        (r"qcđt|qcdt", "quy chế đào tạo"),
        (r"qlđt|qldt", "quản lý đào tạo"),
        (r"ctsv", "công tác chính trị và quản lý sinh viên"),
        (r"đhcq|dhcq", "đại học chính quy"),
        (r"vb2", "văn bằng 2"),
        (r"sđh|sdh", "sau đại học"),
        (r"sdt", "số điện thoại"),
        (r"sv", "sinh viên"),
        (r"gv", "giảng viên"),
        (r"hk", "học kỳ"),
        (r"tc", "tín chỉ"),
    )
)


def normalize_student_query(text: str) -> str:
    """Expand common Vietnamese student shorthand/abbreviations ('ko', 'đc', 'j', 'bn', 'đrl', 'hb'...)
    into standard Vietnamese for routing, fact lookup, memory, and BM25 retrieval.
    """
    out = text
    for pat, repl in _SHORTHAND_RULES:
        out = pat.sub(repl, out)
    return re.sub(r"\s{2,}", " ", out).strip()

GENERIC = frozenset({"notes", "note", "book", "books", "slides", "chapter", "page", "pdf", "document",
                     "documents", "file", "course", "get", "got", "find", "need"})


SYNONYMS = {"sem": "semester", "exams": "exam", "dob": "birth", "gpa": "cgpa"}


def norm(token: str) -> str:
    """Crude stemming: compare the first 5 characters (expire/expiry, certificate/certified)."""
    token = SYNONYMS.get(token, token)
    return token[:5] if len(token) > 5 else token


def norm_set(text: str, drop_generic: bool = False) -> set[str]:
    toks = content_tokens(text)
    if drop_generic:
        toks = [t for t in toks if t not in GENERIC]
    return {norm(t) for t in toks}


def overlap_f1(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    common = len(a & b)
    if not common:
        return 0.0
    precision, recall = common / len(b), common / len(a)
    return 2 * precision * recall / (precision + recall)
