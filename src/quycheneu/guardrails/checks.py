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
                  threshold: float = 0.5) -> GroundingResult:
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
    decisions = grounder.check([claims[i] for i in checkable], evidence)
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
        unverified.update(i for i in checkable if not compatible_constraints(claims[i], evidence))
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
    if len(supported) < len(checkable):
        detail += f"; dropped {len(checkable) - len(supported)} unsupported"
    return GroundingResult(" ".join(kept), GuardVerdict("grounding", bool(supported), score, detail),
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
