"""Offline fallback reasoner: no model, picks the best-matching sentences and cites them.

Useful for CI, for laptops without Ollama, and as a sanity baseline in the evals.
"""

from __future__ import annotations

import re

from quycheneu.decision.text import norm_set
from quycheneu.guardrails import IDK
from quycheneu.types import Chunk

_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_SPLIT = re.compile(r"\b(?:and|vs\.?|versus|with)\b", re.IGNORECASE)
_YEAR = re.compile(r"\b(?:19|20)\d{2}\b")
_LIST_ITEM = re.compile(r"^(?:[a-zđ]\)|[-*•+]|\(\d+\)|\d+\.)\s+", re.IGNORECASE)
_META_TAG = re.compile(r"^\[Văn bản:[^\]]+\]\s*$")
_COHORT_TOKEN = re.compile(r"^(?:k?\d{2}|khóa)$", re.IGNORECASE)

_QUERY_EXPANSIONS: tuple[tuple[tuple[str, ...], str], ...] = (
    (("ngành 2", "ngành thứ 2", "ngành thứ hai", "2 ngành", "hai ngành", "song ngành", "song bằng", "2 bằng"),
     "học cùng lúc hai chương trình thứ hai"),
    (("điều kiện tốt nghiệp", "điều kiện xét tốt nghiệp", "điều kiện ra trường"),
     "công nhận tốt nghiệp đủ các điều kiện sau"),
    (("khóa luận", "kltn"),
     "khóa luận tốt nghiệp thực tập tốt nghiệp"),
    (("chuyển trường",),
     "chuyển trường chuyển đến chuyển đi phòng 211"),
)


def _extract_units(text: str) -> list[str]:
    """Split chunk text into answerable units, keeping procedure cards and colon-header + bulleted lists together."""
    lines = [ln.strip() for ln in text.splitlines() if ln.strip() and not _META_TAG.match(ln.strip())]
    if not lines:
        return []
    # Recognize NEU academic procedure cards ("Tên/nội dung học vụ: ... Đối tượng áp dụng: ... Quy trình giải quyết: ...")
    if any("tên/nội dung học vụ" in ln.lower() for ln in lines[:2]):
        merged_card: list[str] = []
        idx = 0
        while idx < len(lines):
            ln = lines[idx]
            if ln.endswith(":") and idx + 1 < len(lines) and not _LIST_ITEM.match(lines[idx + 1]) and not lines[idx + 1].endswith(":"):
                merged_card.append(f"{ln} {lines[idx + 1]}")
                idx += 2
            else:
                merged_card.append(ln)
                idx += 1
        card_text = "; ".join(merged_card)
        return [card_text[:900]]

    units: list[str] = []
    idx = 0
    while idx < len(lines):
        line = lines[idx]
        if line.endswith(":") and idx + 1 < len(lines) and _LIST_ITEM.match(lines[idx + 1]):
            block = [line]
            idx += 1
            while idx < len(lines) and _LIST_ITEM.match(lines[idx]) and len(block) < 7:
                block.append(lines[idx])
                idx += 1
                if sum(len(x) for x in block) >= 850:
                    break
            units.append(" ".join(block))
            continue
        for sent in _SENTENCE.split(line):
            sent = sent.strip(" -*#\t")
            if len(sent) >= 8:
                units.append(sent)
        idx += 1
    return units


class ExtractiveReasoner:
    name = "extractive"

    def __init__(self, max_sentences: int = 6, min_coverage: float = 0.34):
        self.max_sentences, self.min_coverage = max_sentences, min_coverage
        self.calls = 0
        self.tokens = 0

    def plan_queries(self, question: str) -> list[str]:
        parts = [p.strip() for p in _SPLIT.split(question) if len(p.strip()) > 3]
        return parts[:3] if len(parts) > 1 else [question]

    def answer(self, question: str, chunks: list[Chunk], *, history: str = "") -> str:
        from quycheneu.versioning import detect_cohorts

        q_low = question.lower()
        q = norm_set(question, drop_generic=True)
        # For single-cohort queries (e.g. "điều kiện tốt nghiệp của k63"), chunks are already
        # cohort-filtered by Database.search; stripping 'k63'/'khóa' avoids penalizing regulation body text.
        if len(detect_cohorts(question)) == 1:
            stripped = {t for t in q if not _COHORT_TOKEN.match(t)}
            if len(stripped) >= 2:
                q = stripped
        # Add canonical regulation synonyms for common student shorthand ("ngành 2" -> "chương trình thứ hai")
        extra_q: set[str] = set()
        for triggers, expansion in _QUERY_EXPANSIONS:
            if any(tr in q_low for tr in triggers):
                extra_q |= norm_set(expansion, drop_generic=True)

        if not q or not chunks:
            return IDK
        # When System-2 `facts_lookup` (active cohort >= 63 only) injected a verified fact at chunks[0]
        # that covers 100% of the query tokens (e.g. "thế còn học phí bao nhiêu"), return that concise
        # fact directly so we don't tack on redundant or tangential sentences from other documents.
        if chunks[0].id <= -100 and q <= norm_set(chunks[0].text):
            return f"{chunks[0].text.rstrip('.;')}. [1]"
        q_years = set(_YEAR.findall(question))
        scored: list[tuple[float, float, int, str]] = []
        seen_units: set[str] = set()
        for i, c in enumerate(chunks, 1):
            if q_years and not (q_years <= set(_YEAR.findall(f"{c.doc_title} {c.text}"))):
                continue
            rank_bonus = 0.08 / i
            for unit in _extract_units(c.text):
                key = unit[:100].lower()
                if key in seen_units:
                    continue
                seen_units.add(key)
                u_toks = norm_set(unit)
                covered = len(q & u_toks) / len(q)
                ext_bonus = 0.0
                if extra_q:
                    ext_cov = len(extra_q & u_toks) / len(extra_q)
                    covered = max(covered, ext_cov)
                    ext_bonus = 0.20 * ext_cov
                if "email" in q and "@" in unit:
                    covered = max(covered, 0.55)
                if covered > 0:
                    scored.append((covered + ext_bonus + rank_bonus, covered, i, unit))
        scored.sort(key=lambda x: (-x[0], x[2]))
        if not scored or max(x[1] for x in scored) < self.min_coverage:
            return IDK
        picked: list[tuple[int, str]] = []
        picked_tok_sets: list[set[str]] = []
        best_score = scored[0][0]
        for rank_score, raw_cov, i, unit in scored:
            if raw_cov < self.min_coverage * 0.70 and picked:
                continue
            if rank_score < best_score * 0.45 and picked:
                break
            u_toks = norm_set(unit, drop_generic=True)
            # Skip near-duplicate sentences (Jaccard >= 0.68 or containment >= 0.82 when >= 6 tokens)
            if u_toks and any(
                (len(u_toks & prev_t) / max(1, len(u_toks | prev_t)) >= 0.68)
                or (min(len(u_toks), len(prev_t)) >= 6 and len(u_toks & prev_t) / min(len(u_toks), len(prev_t)) >= 0.82)
                for prev_t in picked_tok_sets
            ):
                continue
            picked.append((i, unit))
            if u_toks:
                picked_tok_sets.append(u_toks)
            if len(picked) >= self.max_sentences:
                break
        return " ".join(f"{s.rstrip('.;')}. [{i}]" for i, s in picked)
