"""Offline fallback reasoner: no model, picks the best-matching sentences and cites them.

Useful for CI, for laptops without Ollama, and as a sanity baseline in the evals.
"""

from __future__ import annotations

import re

from quycheneu.decision.grounding import sentence_spans
from quycheneu.decision.text import norm_set
from quycheneu.guardrails import IDK
from quycheneu.storage.db import is_diacritic_sparse, strip_accents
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
    (("không đi thi được", "không thể đi thi", "không thi được", "không thể thi", "vắng thi", "bỏ thi", "lỡ thi", "hoãn thi"),
     "hoãn thi vắng mặt lý do chính đáng thi bù phòng 211"),
    (("cấm thi", "điều kiện dự thi", "điều kiện đi thi", "có được đi thi", "có được dự thi",
      "được đi thi không", "được dự thi không", "điểm kém giữa kỳ", "điểm giữa kỳ", "điểm quá trình", "điểm chuyên cần"),
     "được dự thi kết thúc học phần điểm chuyên cần đạt từ 5 điểm trở lên đề cương chi tiết học phần điểm đánh giá quá trình"),
    (("đẻ con", "đi đẻ", "sinh con", "mang thai", "có bầu", "bầu bí", "thai sản", "nghỉ đẻ", "nghỉ sinh"),
     "nghỉ học tạm thời bảo lưu kết quả thai sản phòng 211"),
    (("nằm viện", "nhập viện", "điều trị dài ngày", "không đi học được", "không thể đi học",
      "sức khỏe", "bị ốm", "ốm nặng", "bệnh nặng"),
     "nghỉ học tạm thời bảo lưu kết quả bị ốm thai sản tai nạn điều trị thời gian dài phòng 211"),
    (("nghỉ 1 năm", "nghỉ một năm", "nghỉ 1 kỳ", "nghỉ một kỳ", "tạm dừng học", "bảo lưu"),
     "nghỉ học tạm thời bảo lưu kết quả học kỳ chính"),
    (("nguoihoc", "ebills", "sai học phí", "hiển thị sai", "quét mã"),
     "thắc mắc thông tin sinh viên hệ thống psc-uis phòng tài chính kế toán học phí"),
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
            while idx < len(lines) and _LIST_ITEM.match(lines[idx]) and len(block) < 10:
                block.append(lines[idx])
                idx += 1
                if sum(len(x) for x in block) >= 1150:
                    break
            units.append(" ".join(block))
            continue
        for sent in sentence_spans(line):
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

    def answer(self, question: str, chunks: list[Chunk], *, history: str = "", on_token=None) -> str:
        from quycheneu.versioning import detect_cohorts

        ascii_mode = is_diacritic_sparse(question)
        q_src = strip_accents(question) if ascii_mode else question
        q_low = q_src.lower()
        q = norm_set(q_src, drop_generic=True)
        # For single-cohort queries (e.g. "điều kiện tốt nghiệp của k63"), chunks are already
        # cohort-filtered by Database.search; stripping 'k63'/'khóa' avoids penalizing regulation body text.
        if len(detect_cohorts(question)) == 1:
            stripped = {t for t in q if not _COHORT_TOKEN.match(t)}
            if len(stripped) >= 2:
                q = stripped
        # Add canonical regulation synonyms for common student shorthand ("ngành 2" -> "chương trình thứ hai")
        extra_q: set[str] = set()
        for triggers, expansion in _QUERY_EXPANSIONS:
            if any((strip_accents(tr) if ascii_mode else tr) in q_low for tr in triggers):
                extra_q |= norm_set(strip_accents(expansion) if ascii_mode else expansion, drop_generic=True)

        if not q or not chunks:
            return IDK
        # When System-2 `facts_lookup` (active cohort >= 63 only) injected a verified fact at chunks[0]
        # that covers 100% of the query tokens (e.g. "thế còn học phí bao nhiêu"), return that concise
        # fact directly so we don't tack on redundant or tangential sentences from other documents.
        c0_toks = norm_set(strip_accents(chunks[0].text) if ascii_mode else chunks[0].text)
        if chunks[0].id <= -100 and q <= c0_toks:
            return f"{chunks[0].text.rstrip('.;')}. [1]"
        q_years = set(_YEAR.findall(question))
        scored: list[tuple[float, float, int, str, set[str]]] = []
        seen_units: set[str] = set()
        for i, c in enumerate(chunks, 1):
            if q_years and c.id != -150 and not (q_years <= set(_YEAR.findall(f"{c.doc_title} {c.text}"))):
                continue
            rank_bonus = 0.14 / i
            units = [c.text.strip()] if c.id == -150 else _extract_units(c.text)
            for unit in units:
                key = unit[:100].lower()
                if key in seen_units:
                    continue
                seen_units.add(key)
                u_toks = norm_set(strip_accents(unit) if ascii_mode else unit)
                covered = len(q & u_toks) / len(q)
                if c.id == -150:
                    covered = max(covered, 0.55)
                ext_bonus = 0.0
                if extra_q:
                    ext_cov = len(extra_q & u_toks) / len(extra_q)
                    covered = max(covered, ext_cov)
                    ext_bonus = 0.20 * ext_cov
                if "email" in q and "@" in unit:
                    covered = max(covered, 0.55)
                if covered > 0:
                    scored.append((covered + ext_bonus + rank_bonus, covered, i, unit, u_toks))
        scored.sort(key=lambda x: (-x[0], x[2]))
        if not scored or max(x[1] for x in scored) < self.min_coverage:
            return IDK
        picked: list[tuple[int, str]] = []
        picked_tok_sets: list[set[str]] = []
        covered_q: set[str] = set()
        best_score = scored[0][0]
        remaining = list(scored)
        while remaining and len(picked) < self.max_sentences:
            best_idx = -1
            best_eff = -1.0
            for idx, (rank_score, raw_cov, i, unit, u_toks) in enumerate(remaining):
                if picked and raw_cov < self.min_coverage * 0.65:
                    continue
                novel = len((q - covered_q) & u_toks) / len(q) if picked else 0.0
                eff = rank_score + 0.45 * novel
                if eff > best_eff:
                    best_eff = eff
                    best_idx = idx
            if best_idx < 0:
                break
            rank_score, raw_cov, i, unit, u_toks = remaining.pop(best_idx)
            if picked and best_eff < best_score * 0.45:
                break
            u_dedup = norm_set(unit, drop_generic=True)
            # Skip near-duplicate sentences (Jaccard >= 0.68, or containment >= 0.82 ONLY for similar-length
            # sentences so a sprawling 60-word paragraph never swallows a concise 10-word exact answer).
            if u_dedup and any(
                (len(u_dedup & prev_t) / max(1, len(u_dedup | prev_t)) >= 0.68)
                or (
                    min(len(u_dedup), len(prev_t)) >= 6
                    and max(len(u_dedup), len(prev_t)) <= 2.2 * min(len(u_dedup), len(prev_t))
                    and len(u_dedup & prev_t) / min(len(u_dedup), len(prev_t)) >= 0.82
                )
                for prev_t in picked_tok_sets
            ):
                continue
            picked.append((i, unit))
            covered_q |= (q & u_toks)
            if u_dedup:
                picked_tok_sets.append(u_dedup)
        return " ".join(f"{s.rstrip('.;')}. [{i}]" for i, s in picked)
