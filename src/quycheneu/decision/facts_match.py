"""Match a fact-lookup question to the facts table (System-1 direct answer)."""

from __future__ import annotations

import re
from dataclasses import dataclass

from quycheneu.decision.text import norm_set
from quycheneu.types import Fact

_PARENS = re.compile(r"\([^)]*\)")
_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")

_EXCLUSIVE_GROUPS: tuple[tuple[str, ...], ...] = (
    ("xuất sắc", "tốt", "giỏi", "khá", "trung bình khá", "trung bình", "yếu", "kém"),
    ("năm thứ nhất", "năm thứ hai", "năm thứ ba", "năm thứ tư", "năm thứ năm"),
    ("rèn luyện", "tốt nghiệp", "học bổng"),
)


@dataclass
class FactMatch:
    fact: Fact
    score: float  # 0..1, already penalised for ambiguity


def fact_score(question_tokens: set[str], attribute: str) -> float:
    """How well a fact's attribute answers the question.

    recall: share of the question's words found in the attribute (incl. qualifiers in parentheses)
    precision: share of the attribute's main words (outside parentheses) that the question mentions
    """
    if not question_tokens:
        return 0.0
    full, main = norm_set(attribute), norm_set(_PARENS.sub(" ", attribute)) or norm_set(attribute)
    common_full = len(question_tokens & full)
    if not common_full:
        return 0.0
    recall = common_full / len(question_tokens)
    precision = len(question_tokens & main) / len(main) if main else 0.0
    f1 = 2 * recall * precision / (recall + precision) if (recall + precision) else 0.0
    # When most of the question AND most of the attribute align strongly (e.g. >= 5 matching content tokens),
    # boost towards 1.0 so calibrated System-1 confidence (p_route * score) can cross tau=0.75.
    if common_full >= 4 and f1 >= 0.72:
        return min(1.0, f1 * 1.15)
    return recall * (0.6 + 0.4 * precision)


def numbers(text: str) -> set[str]:
    """Numeric qualifiers in a text ("semester 04" -> {"4"}, "9,0" -> {"9.0"})."""
    out: set[str] = set()
    for n in _NUMBER.findall(text):
        n_norm = n.replace(",", ".")
        if "." in n_norm:
            out.add(n_norm)
        else:
            out.add(n_norm.lstrip("0") or "0")
    return out


def _group_values(text: str, group: tuple[str, ...]) -> set[str]:
    lower = text.lower()
    found: set[str] = set()
    for val in group:
        if val == "trung bình" and re.search(r"điểm\s+trung\s+bình", lower):
            # Ignore "điểm trung bình" (GPA) when checking graduation rank conflict
            cleaned = re.sub(r"điểm\s+trung\s+bình(?:\s+(?:chung|tích lũy))?", " ", lower)
            if re.search(r"(?<!\w)trung bình(?!\w)", cleaned):
                found.add(val)
        elif val == "tốt":
            # Ignore "tốt nghiệp" (graduation) when checking rank "tốt" (e.g. ĐRL loại Tốt)
            cleaned = re.sub(r"tốt\s+nghiệp", " ", lower)
            if re.search(r"(?<!\w)tốt(?!\w)", cleaned):
                found.add(val)
        elif re.search(rf"(?<!\w){re.escape(val)}(?!\w)", lower):
            found.add(val)
    return found


def qualifiers_conflict(question: str, attribute: str) -> bool:
    """True when question and attribute disagree on years, numbers, or mutually-exclusive ranks/years."""
    # If the question asks about a specific 4-digit year (e.g. 2026) not mentioned in attribute -> conflict!
    q_years = set(_YEAR.findall(question))
    a_years = set(_YEAR.findall(attribute))
    if q_years and not (q_years <= a_years):
        return True

    q_nums, a_nums = numbers(question), numbers(attribute)
    if q_nums and a_nums and not (q_nums & a_nums):
        return True

    for group in _EXCLUSIVE_GROUPS:
        qv, av = _group_values(question, group), _group_values(attribute, group)
        if qv and av and not (qv & av):
            return True
    return False


def match_fact(question: str, facts: list[Fact]) -> FactMatch | None:
    q = norm_set(question, drop_generic=True)
    q_low = question.lower()
    scored = sorted(
        (
            (
                0.0 if qualifiers_conflict(question, f.attribute) else fact_score(q, f.attribute),
                1 if f.validity_status == "active" else 0,
                1 if ("aep" not in f.doc_title.lower() or "aep" in q_low) else 0,
                f,
            )
            for f in facts
        ),
        key=lambda x: (-x[0], -x[1], -x[2]),
    )
    if not scored or scored[0][0] == 0:
        return None
    best_score, best_active, best_scope, best = scored[0]
    # Two facts at the SAME priority tier (e.g. both active & general) with conflicting values -> ambiguous.
    if (len(scored) > 1
            and scored[1][0] >= best_score - 1e-9
            and scored[1][1] == best_active
            and scored[1][2] == best_scope
            and scored[1][3].value.strip().lower() != best.value.strip().lower()):
        best_score *= 0.5
    return FactMatch(best, best_score)
