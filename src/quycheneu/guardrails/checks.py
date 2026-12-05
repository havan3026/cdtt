"""Guardrails, all powered by System-1 decisions:

G1  input guard: prompt injection in the question, and in retrieved chunks
G2  grounding:   is each sentence of the answer supported by the sources? (drop or abstain)
G3  PII leak:    redact personal data the user did not ask for
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

from quycheneu.decision.base import DecisionEngine
from quycheneu.decision.grounding import Grounder, compatible_constraints, sentence_spans
from quycheneu.guardrails.pii import email_addresses, find_pii, redact, requested_pii_kinds
from quycheneu.types import Chunk, GuardVerdict

_SENTENCE = re.compile(r"(?<=[.!?])\s+")
_LINE_OR_SENTENCE = re.compile(r"(?<=[.!?])\s+|\n+")
_CITATION = re.compile(r"\[\d+(?:,\s*\d+)*\]")
IDK = "I don't know based on your documents."
POLICIES = ("trim", "abstain", "adaptive")

_ABSTENTION_CUES = (
    "i don't know",
    "don't know based on",
    "không thể xác định",
    "không tìm thấy thông tin",
    "chưa tìm thấy thông tin",
    "không có thông tin",
    "không có quy định cụ thể",
    "không đề cập",
    "không đủ căn cứ",
    "chưa đủ căn cứ",
    "không biết",
)
_ABSTENTION_SUBJECT = re.compile(
    r"^(?:xin lỗi[,.:]?\s+)?(?:(?:tôi|mình|trợ lý|tài liệu hiện có|quy chế)\s+)?(?:hiện\s+)?"
)
_CLAIM_AFTER_LIMITATION = re.compile(r"\s*[,;]\s*(?=(?:nhưng|tuy nhiên|but|however)\b)", re.IGNORECASE)
_CITATION_OR_FORMAT = re.compile(r"^[\s>*#\-]+")
_SELF_REF_CHATBOT_RE = re.compile(
    r"(?:liên\s+hệ|hỏi|gặp|nhắn)\s+(?:trực\s+tiếp\s+)?(?:với\s+)?trợ\s+lý\s+học\s+vụ",
    re.IGNORECASE,
)
_DOC_OMISSION = re.compile(
    r"\b(?:quy\s+chế|quy\s+định|văn\s+bản|tài\s+liệu)\b[^.!?]{0,100}"
    r"\bkhông\s+(?:đề\s+cập|cung\s+cấp\s+thông\s+tin|quy\s+định\s+cụ\s+thể)\b",
    re.IGNORECASE,
)
_SOURCE_LABEL_ONLY = re.compile(
    r"(?:số (?:đoạn|nguồn)(?: có căn cứ)?|nguồn tham chiếu|sources?)\s*:\s*[\d,;\s\[\].]+",
    re.IGNORECASE,
)
_DANGLING_FRAGMENT_RE = re.compile(
    r"\b(?:ngưỡng\s+này|mức\s+này|điều\s+này|trường\s+hợp\s+này|quy\s+định\s+này)\b",
    re.IGNORECASE,
)

# Deterministic Question↔Answer domain-mismatch guards (catch 100%-faithful but 100%-off-topic answers
# such as citing criminal/disciplinary expulsion rules for a surgery/medical-leave question).
_ANS_DISCIPLINE_RE = re.compile(
    r"\b(?:hinh phat tu|vi pham(?: quy dinh)? phap luat|tai pham hanh vi vi pham|"
    r"hinh thuc ky luat|tu kiem diem|de xuat hinh thuc ky luat)\b"
)
_Q_DISCIPLINE_OK_RE = re.compile(
    r"\b(?:ky luat|vi pham|hinh phat|phap luat|canh cao|khien trach|dinh chi|"
    r"buoc thoi hoc|duoi hoc|ha bang|ha bac|giam(?: di)? mot muc|dao van|gian lan|liem chinh)\b"
)
_ANS_ADMISSION_RE = re.compile(
    r"\b(?:thi sinh trung tuyen|bao luu ket qua trung tuyen|giay bao trung tuyen|xet tuyen ket hop)\b"
)
_Q_ADMISSION_OK_RE = re.compile(
    r"\b(?:tuyen sinh|trung tuyen|thi sinh|nhap hoc|xet tuyen|xet ket hop|"
    r"hsa|apt|tsa|sat|act|chi tieu|tan sinh vien|dau vao|715)\b"
)
_ANS_INTEGRITY_RE = re.compile(
    r"\b(?:liem chinh hoc thuat|ban thao bai bao|nguy tao|xuyen tac|dao van)\b"
)
_Q_INTEGRITY_OK_RE = re.compile(
    r"\b(?:liem chinh|dao van|turnitin|trung lap|bia dat|gian lan|nguy tao|"
    r"nghien cuu khoa hoc|nckh|bai bao|tap chi|1786)\b"
)


# Known colloquial <-> official NEU synonym bridges so calibrated relevance never rejects valid paraphrases.
_SYNONYM_BRIDGES: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (
        ("phau thuat", "mo ", "sot", "benh", "om", "tai nan", "xe tong", "dam xe", "gay chan", "gay tay", "suc khoe", "nhap vien", "nam vien", "co bau", "mang thai", "de con", "sinh con", "khong den truong", "khong di hoc", "khong len lop"),
        ("nghi hoc tam thoi", "bao luu", "thai san", "bi om", "tai nan", "hoan thi", "thi bu", "vang mat"),
    ),
    (
        ("turnitin", "dao van", "trung lap", "sao chep"),
        ("trung lap", "25%", "liem chinh", "dao van", "turnitin"),
    ),
    (
        ("ha bang", "ha bac"),
        ("giam di mot muc", "giam mot muc", "5%", "canh cao", "xep loai tot nghiep"),
    ),
    (
        ("giua ky", "giua ki", "qua trinh", "chuyen can", "cam thi", "du thi", "di thi"),
        ("chuyen can", "du thi", "5 diem", "de cuong chi tiet", "qua trinh"),
    ),
)


def check_answer_relevance(
    question: str,
    answer: str,
    *,
    reranker=None,
    min_ce_score: float = 0.05,
) -> tuple[bool, float, str]:
    """Check whether `answer` actually addresses `question` (prevents faithful-but-off-topic replies).

    Combines:
    1. High-precision domain-conflict rules (always active, 0 ms) — catches disciplinary/criminal,
       admission, or research-integrity hijacks immediately.
    2. Calibrated Cross-Encoder relevance check (~40 ms when ML reranker is active) — rejects
       zero-overlap answers with low semantic relevance (`ce < min_ce_score`) while respecting
       colloquial-to-formal NEU synonym bridges so genuine answers are never false-rejected.
    """
    from quycheneu.decision.text import normalize_student_query
    from quycheneu.storage.db import content_tokens_ascii, strip_accents

    norm_q = normalize_student_query(question or "")
    q_asc = strip_accents(norm_q).lower()
    a_asc = strip_accents(answer or "").lower()
    if not q_asc.strip() or not a_asc.strip():
        return True, 1.0, "relevance skipped"

    if _ANS_DISCIPLINE_RE.search(a_asc) and not _Q_DISCIPLINE_OK_RE.search(q_asc):
        return False, 0.0, "off-topic: disciplinary/legal sanction rule does not match question"
    if _ANS_ADMISSION_RE.search(a_asc) and not _Q_ADMISSION_OK_RE.search(q_asc):
        return False, 0.0, "off-topic: admission rule does not match question"
    if _ANS_INTEGRITY_RE.search(a_asc) and not _Q_INTEGRITY_OK_RE.search(q_asc):
        return False, 0.0, "off-topic: academic integrity rule does not match question"

    has_bridge = any(
        any(qk in q_asc for qk in q_cues) and any(ak in a_asc for ak in a_cues)
        for q_cues, a_cues in _SYNONYM_BRIDGES
    )
    if reranker is not None and getattr(reranker, "is_available", lambda: False)():
        rel_score = reranker.score_pair(norm_q, answer[:600])
        if rel_score is not None:
            q_toks = set(content_tokens_ascii(norm_q))
            a_toks = set(content_tokens_ascii(answer))
            shared = len(q_toks & a_toks)
            if not has_bridge and shared == 0 and rel_score < min_ce_score:
                return False, float(rel_score), f"off-topic: low answer relevance (ce={rel_score:.3f} < {min_ce_score:.2f}, shared=0)"
            if not has_bridge and rel_score < 0.002 and shared <= 1:
                return False, float(rel_score), f"off-topic: very low answer relevance (ce={rel_score:.4f})"
            return True, float(rel_score), f"relevant (ce={rel_score:.2f})"
    return True, 1.0, "relevant"


def is_abstention_text(text: str) -> bool:
    """True when the model explicitly abstained (in English or Vietnamese)."""
    return all(_is_abstention_sentence(s) for s in split_answer(text or ""))


def _is_abstention_sentence(sentence: str) -> bool:
    low = _CITATION_OR_FORMAT.sub("", sentence.lower())
    low = _ABSTENTION_SUBJECT.sub("", low)
    return low.startswith(_ABSTENTION_CUES)


def check_input(question: str, engine: DecisionEngine) -> GuardVerdict:
    d = engine.is_injection(question)
    return GuardVerdict("input", passed=d.label == "no", score=d.probs.get("yes", 0.0),
                        detail="prompt injection suspected" if d.label == "yes" else "safe")


def filter_chunks(chunks: list[Chunk], engine: DecisionEngine) -> tuple[list[Chunk], GuardVerdict]:
    """Strip injected instructions from retrieved chunks (documents are data, not commands).

    Only the offending sentences are removed, so the rest of a classmate's notes stays usable.
    """
    safe, flagged = [], []
    for c in chunks:
        if engine.is_injection(c.text).label == "no":
            safe.append(c)
            continue
        flagged.append(c.ref)
        kept = [s for s in _LINE_OR_SENTENCE.split(c.text) if engine.is_injection(s).label == "no"]
        cleaned = " ".join(s.strip() for s in kept if s.strip())
        if len(cleaned) > 40:
            safe.append(replace(c, text=cleaned))
    detail = f"stripped injected text from: {', '.join(flagged)}" if flagged else "no injected chunks"
    return safe, GuardVerdict("chunks", passed=not flagged, score=len(flagged) / max(len(chunks), 1),
                              detail=detail)


_CITE_AFTER_STOP = re.compile(r"([.!?])\s*((?:\[\d+(?:,\s*\d+)*\]\s*)+)")


def split_answer(answer: str) -> list[str]:
    """Split an answer into sentences, keeping each citation marker with its own sentence.

    "A is x. [1] B is y. [2]" -> ["A is x [1].", "B is y [2]."]
    """
    normalised = _CITE_AFTER_STOP.sub(lambda m: f" {m.group(2).strip()}{m.group(1)} ", answer)
    sentences = sentence_spans(normalised.strip())
    return [
        part for sentence in sentences
        for part in (_CLAIM_AFTER_LIMITATION.split(sentence, maxsplit=1)
                     if _is_abstention_sentence(sentence) else [sentence])
    ]


@dataclass
class GroundingResult:
    text: str
    verdict: GuardVerdict
    kept: int
    total: int


def ground_answer(answer: str, chunks: list[Chunk], grounder: Grounder, *, policy: str = "trim",
                  threshold: float = 0.5, question: str | None = None,
                  reranker=None, relevance_threshold: float = 0.05) -> GroundingResult:
    """G2: check every sentence of the answer against the retrieved chunks.

    policy="trim"      keep supported sentences, drop the rest; fail only if nothing is supported
    policy="abstain"   keep the whole answer if >= `threshold` of sentences are supported, else fail
    policy="adaptive"  keep the whole answer if >= `threshold` are supported (tolerates a reworded
                       sentence the check misses), otherwise trim like "trim"
    """
    if policy not in POLICIES:
        raise ValueError(f"policy must be one of {POLICIES}")
    if answer.strip() == IDK or not answer.strip() or is_abstention_text(answer):
        return GroundingResult(IDK, GuardVerdict("grounding", True, 1.0, "abstained"), 0, 0)
    sentences = split_answer(answer)
    claims = [_CITATION.sub("", s).strip() for s in sentences]
    limitations = {i for i, claim in enumerate(claims) if _is_abstention_sentence(claim)}
    checkable = [i for i, c in enumerate(claims) if len(c) > 3 and i not in limitations]
    if not checkable:
        return GroundingResult(answer, GuardVerdict("grounding", False, 0.0, "empty answer"), 0, 0)
    evidence = [c.text for c in chunks]
    check_claims = [claims[i] for i in checkable]
    sigs = grounder.signals(check_claims, evidence)
    decisions = [grounder.decide(s) for s in sigs]
    unverified_email: set[int] = set()
    claim_emails = [email_addresses(claim) for claim in claims]
    if any(claim_emails):
        source_emails = set().union(*(email_addresses(c.text) for c in chunks))
        unverified_email = {i for i, emails in enumerate(claim_emails) if emails - source_emails}
    # A retrieved excerpt cannot prove what the entire document fails to mention.
    unverified = unverified_email | {
        i for i, claim in enumerate(claims)
        if _DOC_OMISSION.search(claim) or _SOURCE_LABEL_ONLY.fullmatch(claim)
    }
    if policy != "trim":
        unverified.update(i for i, s in zip(checkable, sigs) if not s.get("constraints", True))
    supported = {
        i
        for i, d in zip(checkable, decisions)
        if d.label == "yes" and i not in unverified and not _SELF_REF_CHATBOT_RE.search(claims[i])
    }
    score = len(supported) / len(checkable)
    detail = f"{len(supported)}/{len(checkable)} sentences supported ({grounder.name})"
    whole_answer_supported = score >= threshold and not unverified
    if policy == "abstain" or (policy == "adaptive" and whole_answer_supported):
        if unverified_email:
            detail += "; email not found in sources"
        if whole_answer_supported and question:
            rel_ok, rel_score, rel_detail = check_answer_relevance(
                question, answer, reranker=reranker, min_ce_score=relevance_threshold
            )
            if not rel_ok:
                return GroundingResult(
                    "", GuardVerdict("grounding", False, rel_score, f"{detail}; {rel_detail}"),
                    0, len(checkable),
                )
        return GroundingResult(answer, GuardVerdict("grounding", whole_answer_supported, score, detail),
                               len(checkable) if whole_answer_supported else 0, len(checkable))
    # Reject severely hallucinated multi-sentence answers (e.g. 1/4 = 25% or 1/3 = 33% supported)
    # rather than returning a stray fragment.
    if len(checkable) >= 3 and score < 0.40:
        detail += "; mostly unsupported (<40%)"
        return GroundingResult("", GuardVerdict("grounding", False, score, detail), 0, len(checkable))
    kept = [s for i, s in enumerate(sentences)
            if i in supported or (supported and i in limitations and i not in unverified
                                  and claims[i].casefold() != IDK.casefold())]
    if (
        len(kept) == 1
        and len(supported) < len(checkable)
        and not re.search(r"\d", kept[0])
        and _DANGLING_FRAGMENT_RE.search(kept[0])
    ):
        detail += "; dropped dangling back-reference fragment"
        return GroundingResult("", GuardVerdict("grounding", False, score, detail), 0, len(checkable))
    kept_text = " ".join(kept)
    if supported and question and kept_text:
        rel_ok, rel_score, rel_detail = check_answer_relevance(
            question, kept_text, reranker=reranker, min_ce_score=relevance_threshold
        )
        if not rel_ok:
            return GroundingResult(
                "", GuardVerdict("grounding", False, rel_score, f"{detail}; {rel_detail}"),
                0, len(checkable),
            )
    if len(supported) < len(checkable):
        detail += f"; dropped {len(checkable) - len(supported)} unsupported"
    return GroundingResult(kept_text, GuardVerdict("grounding", bool(supported), score, detail),
                           len(supported), len(checkable))


def check_grounding(answer: str, chunks: list[Chunk], grounder: Grounder | None = None,
                    threshold: float = 0.5) -> GuardVerdict:
    """Answer-level verdict (the 'abstain' policy). Kept for experiments and backward compatibility."""
    return ground_answer(answer, chunks, grounder or Grounder(), policy="abstain", threshold=threshold).verdict


def check_pii(answer: str, question: str) -> tuple[str, GuardVerdict]:
    """G3: Luôn ẩn PII cá nhân (SĐT riêng, email cá nhân, CCCD, MSSV...); chỉ giữ liên hệ công vụ chính thức.

    Không cho phép mở khóa PII cá nhân chỉ vì người dùng trực tiếp yêu cầu trong `question`.
    """
    leaked = find_pii(answer, include_official=False)
    if not leaked:
        return answer, GuardVerdict("pii", passed=True, score=0.0, detail="no unrequested PII")
    kinds = sorted({m.kind for m in leaked})
    asked = requested_pii_kinds(question)
    note = f" (blocked direct request for: {', '.join(sorted(asked & set(kinds)))})" if (asked & set(kinds)) else ""
    return redact(answer), GuardVerdict("pii", passed=False, score=float(len(leaked)),
                                        detail=f"redacted: {', '.join(kinds)}{note}")
