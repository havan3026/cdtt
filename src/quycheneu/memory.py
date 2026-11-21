"""System-1 conversational memory: zero-LLM-call context tracking and follow-up resolution.

Designed so standalone questions add ~0 ms overhead and 0 extra LLM prompt tokens, while follow-up
questions (ellipsis, slot substitution, anaphora) are deterministically resolved into self-contained
queries in < 0.5 ms before routing and retrieval.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from quycheneu.storage.db import content_tokens
from quycheneu.types import Answer
from quycheneu.versioning import detect_cohorts

_I = re.IGNORECASE

# Mutually-exclusive slot groups for fast slot substitution (ordered longest-first per group).
SLOT_GROUPS: dict[str, tuple[str, ...]] = {
    "rank": ("trung bình khá", "xuất sắc", "trung bình", "giỏi", "tốt", "khá", "yếu", "kém"),
    "year": (
        "năm thứ nhất", "năm thứ hai", "năm thứ ba", "năm thứ tư", "năm thứ năm",
        "năm thứ 1", "năm thứ 2", "năm thứ 3", "năm thứ 4", "năm thứ 5",
        "năm nhất", "năm hai", "năm ba", "năm tư",
        "năm 1", "năm 2", "năm 3", "năm 4", "năm 5",
    ),
    "semester": (
        "học kỳ 1", "học kỳ 2", "học kỳ 3", "học kỳ hè", "học kỳ phụ", "học kỳ chính",
        "semester 1", "semester 2", "semester 3", "semester 4",
        "semester 5", "semester 6", "semester 7", "semester 8",
    ),
    "class_type": ("lớp lecture", "lớp seminar", "lecture", "seminar"),
    "course_type": (
        "học phần tương đương", "học phần thay thế", "học phần tiên quyết",
        "học phần học trước", "học phần bắt buộc", "học phần tự chọn",
    ),
    "grade": (
        "điểm a+", "điểm b+", "điểm c+", "điểm d+",
        "điểm a", "điểm b", "điểm c", "điểm d", "điểm f", "điểm i", "điểm r", "điểm m", "điểm p",
        "ký hiệu r", "ký hiệu i", "ký hiệu m", "ký hiệu p",
    ),
    "level": ("bậc 1", "bậc 2", "bậc 3", "bậc 4", "bậc 5", "bậc 6"),
    "cohort": tuple(f"k{c}" for c in range(70, 49, -1)) + tuple(f"khóa {c}" for c in range(70, 49, -1)),
}

_RANGE_RE = re.compile(r"từ\s+\d+[.,]?\d*\s+đến\s+(?:dưới\s+)?\d+[.,]?\d*", _I)

_FOLLOWUP_PREFIX = re.compile(
    r"^\s*(?:thế còn|vậy còn|còn đối với|còn về|còn nếu|còn khi|còn ở|còn như|còn|"
    r"thế thì|vậy thì|thế nếu|vậy nếu|ngoài ra|tiếp theo|thêm nữa|cụ thể hơn|rõ hơn|"
    r"chi tiết hơn|giải thích thêm|what about|how about|and what|and for|what if)\b",
    _I,
)
_FOLLOWUP_SUFFIX = re.compile(
    r"\b(?:thì sao|ra sao|như vậy không|thế nào nhỉ|nữa không|gì nữa|chi tiết hơn|rõ hơn|cụ thể hơn)\s*\??\s*$",
    _I,
)
_ANAPHORA = re.compile(
    r"\b(?:quyết định|quy chế|quy định|văn bản|học phần|chứng chỉ|trường hợp|điều kiện|"
    r"mức|loại|hạng|bậc|kỳ|năm|lớp|môn|ngành|chương trình|hình thức|hành vi|điểm|khoản|điều)"
    r"\s+(?:đó|này|ấy|trên|nêu trên|vừa nêu|vừa rồi)\b"
    r"|\b(?:nêu trên|vừa nêu|vừa rồi|ở trên|như vậy|như thế|đó thì|nó có|nó được|nó bị|nó là)\b"
    r"|\b(?:that|this|those|these)\s+(?:course|document|certificate|exam|rule|decision|grade|semester|case)\b",
    _I,
)
_SHORT_PRONOUN = re.compile(r"\b(?:đó|này|ấy|nó|chúng|trên|it|its|that|this|those|these|they|them)\b", _I)

_SUBJECT_ANCHOR = re.compile(
    r"\b(?:sinh viên|học phần|tín chỉ|chứng chỉ|quy chế|quy định|quyết định|học bổng|"
    r"tốt nghiệp|rèn luyện|đào tạo|tuyển sinh|kỳ thi|môn học|chương trình|luận văn|đề án|"
    r"liêm chính|điểm|lớp|ngoại ngữ|thực tập|lecture|seminar|toefl|ielts|acca|ects|"
    r"chuyển trường|chuyển ngành|bảo lưu|nghỉ học|thôi học|hoãn thi|thi bổ sung|phúc khảo|"
    r"văn bằng|mật khẩu|học lại|cảnh báo|đình chỉ|thủ tục|hồ sơ|qua môn|trượt môn|đạt môn|xếp loại|"
    r"học phí|lệ phí|chi phí|chỉ tiêu|tài chính|ký túc xá|bảo hiểm|"
    r"cgpa|sgpa|exam|course|semester|certificate|marksheet|transcript|project|skill)\b",
    _I,
)

_FILLER_STRIP = re.compile(
    r"^\s*(?:thế còn|vậy còn|còn đối với|đối với|còn về|về phần|còn nếu|còn khi|còn ở|còn|"
    r"thế thì|vậy thì|thế|vậy|what about|how about|and for|and)\s+"
    r"|\s+(?:thì sao|ra sao|như thế nào|thế nào|vậy|nhỉ)\s*\??\s*$",
    _I,
)
_SLOT_PREFIX_WORDS = frozenset({"loại", "hạng", "mức", "bậc", "sinh", "viên", "học", "phần", "lớp", "điểm", "ký", "hiệu"})
_QUESTION_NOISE = frozenset({
    "bao", "nhiêu", "khoảng", "ứng", "tương", "nghĩa", "ký", "hiệu", "chữ", "mấy",
    "số", "ngày", "tháng", "lâu", "đâu", "sao", "thế", "nào", "gì", "ai", "những",
    "gồm", "được", "phải", "cần", "trong", "trên", "dưới", "theo", "như", "của",
    "làm", "mới", "muốn", "để", "nên", "xem", "biết", "cho", "hỏi", "với", "thì",
})
_COMPLETE_Q = re.compile(
    r"\b(?:bao nhiêu|khi nào|ở đâu|như thế nào|thế nào|là gì|loại gì|loại nào|điểm chữ gì|"
    r"hạng gì|hạng nào|gồm những gì|cần gì|làm gì|làm sao|"
    r"có\s+(?:được|phải|qua\s+môn|đạt|bị)\b.*\bkhông|chứ\s*\??$)\b",
    _I,
)
_DEMONSTRATIVE_STRIP = re.compile(r"\b(?:đó|này|ấy|nêu trên|vừa nêu|vừa rồi|ở trên)\b", _I)
# Proper entities / codes in answers (e.g. "TOEFL iBT Home Edition", "QĐ 712", "Bậc 4", "IELTS")
_ANSWER_ENTITY = re.compile(
    r"\b(?:TOEFL(?:\s+iBT)?(?:\s+Home\s+Edition)?|Home\s+Edition|IELTS|TOEIC|ACCA|ECTS|"
    r"Lecture|Seminar|Bậc\s+\d+|(?:QĐ|Quyết\s+định)\s*(?:số\s*)?\d+)\b"
)


@dataclass
class Turn:
    question: str
    resolved_question: str
    answer: str
    intent: str = "other"
    path: str = "S2"
    citations: list[str] = field(default_factory=list)
    ts: float = field(default_factory=time.time)


@dataclass
class MemoryResolution:
    original: str
    resolved: str
    is_followup: bool = False
    inherited_intent: str | None = None
    context_summary: str = ""
    detail: str = ""
    cohort: int | None = None


def _slot_pattern(val: str) -> str:
    if val == "trung bình":
        return r"(?<!điểm\s)(?<!\w)trung bình(?!\s+(?:tích|chung|cộng|học kỳ))(?!\w)"
    if val == "tốt":
        return r"(?<!\w)tốt(?!\s+nghiệp)(?!\w)"
    return rf"(?<!\w){re.escape(val)}(?!\w)"


def _find_slot(text: str) -> tuple[str, str] | None:
    """Return (group_name, matched_value) for the first slot group found in `text`, preserving casing."""
    m = _RANGE_RE.search(text)
    if m:
        return ("range", m.group(0))
    for group, values in SLOT_GROUPS.items():
        for val in values:
            m = re.search(_slot_pattern(val), text, flags=_I)
            if m:
                return (group, m.group(0))
    return None


def _find_slot_in_group(text: str, group: str) -> str | None:
    if group == "range":
        m = _RANGE_RE.search(text)
        return m.group(0) if m else None
    for val in SLOT_GROUPS.get(group, ()):
        m = re.search(_slot_pattern(val), text, flags=_I)
        if m:
            return m.group(0)
    return None


def is_followup_question(question: str, turns: list[Turn]) -> bool:
    """Fast System-1 check (< 0.1 ms): True iff `question` relies on prior conversation context."""
    if not turns:
        return False
    q = question.strip()
    if _ANAPHORA.search(q):
        return True
    # Detect explicit topic shift even when introduced with casual "thế còn ..." / "còn ...":
    # e.g. Turn 1 "điều kiện tốt nghiệp là gì" -> Turn 2 "thế còn học phí bao nhiêu" (new subject + complete question)
    if _FOLLOWUP_PREFIX.search(q) or _FOLLOWUP_SUFFIX.search(q):
        subj_matches = [m.group(0).lower() for m in _SUBJECT_ANCHOR.finditer(q)]
        if subj_matches and _COMPLETE_Q.search(q) and not _SHORT_PRONOUN.search(q):
            prev_low = turns[-1].resolved_question.lower()
            slot = _find_slot(q)
            same_slot_group = bool(slot and _find_slot_in_group(turns[-1].resolved_question, slot[0]))
            if not same_slot_group and all(s not in prev_low for s in subj_matches):
                return False
        return True
    toks = content_tokens(q)
    if len(toks) <= 8 and _SHORT_PRONOUN.search(q):
        return True
    # Complete self-contained question with both an explicit subject and a question phrase
    # (e.g. "bao nhiêu điểm thì được học bổng", "4.3 có qua môn không", "3.8 là tốt nghiệp loại gì")
    if _SUBJECT_ANCHOR.search(q) and _COMPLETE_Q.search(q):
        return False
    if len(toks) <= 3:
        return True
    if len(toks) <= 8 and not _SUBJECT_ANCHOR.search(q):
        return True
    # Short contrasting slot question without a full question structure, e.g. "Sinh viên năm thứ hai?" or "Xếp loại Giỏi?"
    if len(toks) <= 4 and not _COMPLETE_Q.search(q):
        slot = _find_slot(q)
        if slot and _find_slot_in_group(turns[-1].resolved_question, slot[0]):
            return True
    return False


def _extract_anchor_terms(last: Turn, current_q: str, *, include_answer_entities: bool = False) -> list[str]:
    """Extract 3-5 salient subject/entity terms from the previous turn not already in `current_q`."""
    cur_lower = current_q.lower()
    cur_toks = set(content_tokens(current_q))
    anchors: list[str] = []

    if include_answer_entities and last.answer:
        for m in _ANSWER_ENTITY.finditer(last.answer):
            ent = m.group(0).strip()
            if ent.lower() not in cur_lower and ent not in anchors:
                anchors.append(ent)
                if len(anchors) >= 2:
                    break

    # Check if current_q introduces a slot that conflicts with last.resolved_question
    cur_slot = _find_slot(current_q)
    conflict_toks: set[str] = set()
    if cur_slot:
        old_val = _find_slot_in_group(last.resolved_question, cur_slot[0])
        if old_val and old_val.lower() != cur_slot[1].lower():
            conflict_toks = set(content_tokens(old_val))

    subject_words: list[str] = []
    for tok in content_tokens(last.resolved_question):
        if tok in cur_toks or tok in _QUESTION_NOISE or tok in conflict_toks or tok.isdigit():
            continue
        if tok not in subject_words:
            subject_words.append(tok)
        if len(subject_words) >= 5:
            break

    if subject_words:
        anchors.append(" ".join(subject_words))
    return anchors


class ConversationMemory:
    """Sliding-window conversation memory with System-1 deterministic follow-up contextualization."""

    def __init__(self, max_turns: int = 5, *, session_id: str | None = None, db=None):
        self.max_turns = max_turns
        self.session_id = session_id
        self.db = db
        self.turns: list[Turn] = []
        self.cohort: int | None = None
        if self.db is not None and self.session_id:
            self.turns = self.db.load_memory_turns(self.session_id, limit=self.max_turns)
            for t in self.turns:
                if cs := detect_cohorts(t.resolved_question):
                    self.cohort = cs[-1]

    def clear(self) -> None:
        self.turns.clear()
        self.cohort = None
        if self.db is not None and self.session_id:
            self.db.clear_memory_turns(self.session_id)

    def resolve(self, question: str) -> MemoryResolution:
        """Contextualize `question` using recent turns in < 0.5 ms (no LLM call)."""
        q = question.strip()
        q_cohorts = detect_cohorts(q)
        if len(q_cohorts) == 1:
            self.cohort = q_cohorts[0]
        active_cohort = q_cohorts[0] if len(q_cohorts) == 1 else (None if len(q_cohorts) > 1 else self.cohort)

        if not self.turns:
            cohort_tag = f" [khóa K{active_cohort}]" if active_cohort else ""
            return MemoryResolution(
                original=q, resolved=q, is_followup=False, cohort=active_cohort,
                detail=f"lượt đầu tiên (chưa có lịch sử){cohort_tag}",
            )

        last = self.turns[-1]

        # Special case: user replies only with their cohort to clarify the previous question (e.g. "Mình khóa K60", "Còn K60 thì sao?")
        cleaned = _FILLER_STRIP.sub(" ", q).strip(" ?.,!")
        if len(q_cohorts) == 1:
            rem_cohort = re.sub(r"\b(?:em|mình|tôi|sinh\s+viên|thuộc|học|ở|áp\s+dụng\s+cho|khóa\s*k?|k)\s*\d{0,2}\b", " ", cleaned, flags=_I)
            if len(content_tokens(rem_cohort)) <= 1:
                new_c = q_cohorts[0]
                prev_cohorts = detect_cohorts(last.resolved_question)
                if prev_cohorts:
                    resolved = re.sub(r"\b(?:khóa\s*k?|k)\d{2}\b", f"K{new_c}", last.resolved_question, count=1, flags=_I)
                else:
                    base_prev = last.resolved_question.rstrip("?.! ")
                    resolved = f"{base_prev} (đối với sinh viên khóa K{new_c})?"
                return MemoryResolution(
                    original=q,
                    resolved=resolved,
                    is_followup=True,
                    inherited_intent=last.intent,
                    context_summary=self._format_context(limit=2),
                    cohort=new_c,
                    detail=f"làm rõ khóa K{new_c} cho câu trước: '{resolved}'",
                )

        if not is_followup_question(q, self.turns):
            # Check if there is strong topic overlap to decide whether to pass compact context to LLM
            cur_toks = set(content_tokens(q))
            last_toks = set(content_tokens(last.resolved_question))
            overlap = len(cur_toks & last_toks) / max(len(cur_toks), 1)
            ctx = self._format_context(limit=1) if overlap >= 0.4 else ""
            cohort_tag = f", khóa K{active_cohort}" if active_cohort else ""
            return MemoryResolution(
                original=q, resolved=q, is_followup=False, context_summary=ctx, cohort=active_cohort,
                detail=f"câu hỏi độc lập (lịch sử: {len(self.turns)} lượt{cohort_tag})",
            )

        # Follow-up detected! Try Subcase A: slot substitution in last.resolved_question
        slot = _find_slot(cleaned) or _find_slot(q)
        if slot:
            group, new_val = slot
            old_val = _find_slot_in_group(last.resolved_question, group)
            if old_val and old_val.lower() != new_val.lower():
                rem = re.sub(_slot_pattern(new_val), " ", cleaned, flags=_I)
                extra_toks = [t for t in content_tokens(rem) if t not in _SLOT_PREFIX_WORDS]
                if len(extra_toks) <= 2:
                    resolved = re.sub(
                        _slot_pattern(old_val), new_val, last.resolved_question, count=1, flags=_I
                    )
                    return MemoryResolution(
                        original=q,
                        resolved=resolved,
                        is_followup=True,
                        inherited_intent=last.intent,
                        context_summary=self._format_context(limit=2),
                        cohort=active_cohort,
                        detail=f"nối ngữ cảnh (thay '{old_val}' → '{new_val}'): '{resolved}'",
                    )

        # Subcase B: Anaphoric or elaboration follow-up — inject compact subject/entity anchors
        has_anaphora = bool(_ANAPHORA.search(q) or _SHORT_PRONOUN.search(q))
        anchors = _extract_anchor_terms(last, q, include_answer_entities=has_anaphora)
        base_q = _DEMONSTRATIVE_STRIP.sub("", q).strip()
        base_q = re.sub(r"\s{2,}", " ", base_q).rstrip("?.! ")
        if anchors:
            anchor_str = " ".join(anchors)
            resolved = f"{base_q} ({anchor_str})?"
        else:
            resolved = q

        return MemoryResolution(
            original=q,
            resolved=resolved,
            is_followup=True,
            inherited_intent=last.intent,
            context_summary=self._format_context(limit=2),
            cohort=active_cohort,
            detail=f"nối ngữ cảnh (từ lượt #{len(self.turns)}): '{resolved}'",
        )

    def record(self, question: str, resolved_question: str, answer: Answer) -> None:
        """Store a completed turn (skipping blocked prompt-injection attempts and IDK abstentions)."""
        from quycheneu.guardrails import IDK

        if answer.path == "BLOCKED" or answer.text.strip() == IDK:
            return
        turn = Turn(
            question=question.strip(),
            resolved_question=resolved_question.strip(),
            answer=answer.text.strip(),
            intent=answer.intent,
            path=answer.path,
            citations=list(answer.citations),
        )
        self.turns.append(turn)
        if len(self.turns) > self.max_turns:
            self.turns = self.turns[-self.max_turns :]
        if self.db is not None and self.session_id:
            self.db.add_memory_turn(self.session_id, turn, max_turns=self.max_turns)

    def _format_context(self, limit: int = 2) -> str:
        """Compact history snippet for LLM prompting (capped to keep prompt tokens tiny)."""
        recent = self.turns[-limit:]
        if not recent:
            return ""
        lines: list[str] = []
        for t in recent:
            short_ans = t.answer[:220] + ("..." if len(t.answer) > 220 else "")
            lines.append(f"- Hỏi: {t.resolved_question}\n  Đáp: {short_ans}")
        return "\n".join(lines)
