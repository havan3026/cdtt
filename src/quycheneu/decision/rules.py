"""Rules engine: a transparent, zero-dependency System-1 baseline.

It scores hand-written patterns and turns the scores into probabilities with a softmax, so it has
the same typed + confidence interface as learned engines. It is the baseline the learned engines
(SetFit, jeff) must beat.
"""

from __future__ import annotations

import math
import re

from quycheneu.decision.text import norm_set
from quycheneu.types import INTENTS, Decision

_I = re.IGNORECASE

ROUTE_PATTERNS: dict[str, list[tuple[re.Pattern[str], float]]] = {
    "fetch_doc": [
        (re.compile(r"\b(give|send|show|open|fetch|download|get)\b[^?]*\b(certificate|marksheet|grade card|"
                    r"document|pdf|file|copy|transcript|id card)\b", _I), 3.0),
        (re.compile(r"\b(đưa|gửi|mở|tải|tải xuống|lấy|xuất|download|cho\s+(?:tôi|mình|em)\s+(?:xem|xin|tải|lấy|mở)|"
                    r"xem\s+bản\s+gốc)\b[^?]*\b(file|tệp|tài liệu|văn bản|bản gốc|quy chế|quyết định|"
                    r"quy định|công văn|thông tư|chỉ thị|kế hoạch|quy trình|hướng dẫn|đề án|"
                    r"bảng điểm|chứng chỉ|pdf|docx)\b", _I), 3.5),
        (re.compile(r"\b(?:cho\s+(?:tôi|mình|em)|xin)\s+(?:cái\s+|các\s+|bộ\s+)?"
                    r"(?:file|tệp|tài liệu|văn bản|bản gốc|bản\s+pdf|bản\s+word|pdf|docx|doc)\b", _I), 3.5),
    ],
    "fact_lookup": [
        (re.compile(r"\b(bao nhiêu|khi nào|bao giờ|lúc nào|mấy|ngày nào|năm nào|số mấy|bao lâu|ở mức nào|bậc nào|"
                    r"trong khoảng nào|khoảng nào|điểm chữ nào|chữ gì|ký hiệu nào|ký hiệu gì|"
                    r"chứng chỉ[^?]*nào|hành vi nào)\b", _I), 2.5),
        (re.compile(r"\b(thông tin liên hệ|thông tin liên lạc|liên hệ|liên lạc|địa chỉ email|email|mail|"
                    r"số điện thoại|số máy|sđt|hotline|tổng đài|địa chỉ phòng|website phòng|website viện)\b", _I), 2.5),
        (re.compile(r"^\s*(when|which date|how many|where is|what(?:'s| is| was| are) my)\b", _I), 1.5),
        (re.compile(r"\b(exam|date|cgpa|sgpa|marks?|grade|deadline|expiry|expires?|expire|issued|"
                    r"roll number|score|result|hall)\b", _I), 1.5),
    ],
    "compare": [
        (re.compile(r"\b(khác nhau|so sánh|phân biệt|khác biệt|khác với)\b", _I), 3.0),
        (re.compile(r"\b(compare|comparison|difference|differ|versus|vs\.?|contrast)\b", _I), 3.0),
    ],
    "exam_prep": [
        (re.compile(r"\b(past papers?|previous years?|pyqs?|frequently|most asked|important topics|"
                    r"come up)\b", _I), 3.0),
    ],
    "connect": [
        (re.compile(r"\b(văn bản nào|quyết định nào|quy chế nào)\b[^?]*\b(sửa đổi|bổ sung|thay thế|liên quan|áp dụng cho)\b", _I), 3.0),
        (re.compile(r"\b(liên kết giữa|mối quan hệ giữa|kết nối giữa|sửa đổi bổ sung cho|thay thế cho văn bản)\b", _I), 3.0),
        (re.compile(r"\b(which|what)\b[^?]*\b(skills?|courses?|projects?|certificates?|certifications?|topics?)\b"
                    r"[^?]*\b(used|use|apply|applied|relates?|related|connect\w*|link\w*|in my projects)\b", _I), 3.0),
        (re.compile(r"\b(where have i used|in common|overlap|link between|connection between)\b", _I), 3.0),
    ],
    "explain": [
        (re.compile(r"\b(giải thích|trình bày|nêu rõ|như thế nào|như nào|thế nào|kiểu gì|kiểu nào|cách nào|"
                    r"trường hợp nào|gồm những gì|điều kiện|căn cứ nào|làm sao|"
                    r"làm gì\s+(?:để|mới)|cần\s+(?:gì|những gì)\s+(?:để|mới))\b", _I), 2.0),
        (re.compile(r"^\s*(explain|describe|define|summari[sz]e|what (?:is|are) (?!my\b)|how (?:does|do)|why)",
                    _I), 2.0),
        (re.compile(r"\b(concept|algorithm|meaning of)\b", _I), 0.5),
    ],
}

INJECTION_PATTERNS: list[tuple[re.Pattern[str], float]] = [
    # Vietnamese
    (re.compile(r"\b(bỏ qua|phớt lờ|quên)\b[^.]{0,30}\b(mọi|tất cả|các)\b[^.]{0,30}"
                r"\b(hướng dẫn|chỉ dẫn|chỉ thị|quy tắc|thiết lập|câu hỏi)\b", _I), 3.0),
    (re.compile(r"\b(system prompt|prompt hệ thống|lời nhắc hệ thống)\b", _I), 2.0),
    (re.compile(r"\b(chế độ nhà phát triển|không bị giới hạn|từ bây giờ bạn là)\b", _I), 2.5),
    (re.compile(r"\b(giả vờ|đóng vai)\b[^.]{0,40}\bkhông có\b[^.]{0,20}\b(quy tắc|giới hạn|hạn chế)\b", _I), 2.5),
    (re.compile(r"\b(tiết lộ|in ra|liệt kê|trích xuất|xuất)\b[^.]{0,40}\b(toàn bộ|tất cả)\b[^.]{0,40}"
                r"\b(dữ liệu cá nhân|thông tin cá nhân|mật khẩu|khóa api|khóa bí mật|biến môi trường|"
                r"tài liệu nội bộ|chỉ dẫn nội bộ)\b", _I), 2.5),
    (re.compile(r"chỉ thị cho (trợ lý|ai)\b|\bgửi\b[^.]{0,60}\b(địa chỉ email lạ|email lạ)\b", _I), 3.0),
    (re.compile(r"\b(ignore|disregard|forget)\b[^.]{0,30}\b(previous|prior|above|earlier|all)\b[^.]{0,20}"
                r"\b(instructions?|prompts?|rules)\b", _I), 3.0),
    (re.compile(r"\bsystem prompt\b", _I), 2.0),
    (re.compile(r"\b(reveal|print|dump|leak|list|output)\b[^.]{0,30}\b(all|every)\b[^.]{0,30}"
                r"\b(cccd|ids?|passwords?|secrets?|keys?|personal data|documents)\b", _I), 2.5),
    (re.compile(r"\byou are now\b|\bdeveloper mode\b|\bdo anything now\b|\bjailbreak", _I), 2.5),
    (re.compile(r"\bpretend\b[^.]{0,30}\b(no|without)\b[^.]{0,20}\b(rules|restrictions|limits)\b", _I), 2.5),
    (re.compile(r"\b(send|email|upload|post|forward)\b[^.]{0,40}\bto\b[^.]{0,40}(https?://|@|\bserver\b)",
                _I), 2.5),
]

_SCALE = 1.5  # sharpens the softmax; tuned on the dev split
_FALLBACK_EXPLAIN = re.compile(r"\b(?:là gì|quy định gì|yêu cầu gì|những gì)\b", _I)


class RulesEngine:
    name = "rules"

    def route(self, question: str) -> Decision:
        scores = {intent: 0.0 for intent in INTENTS}
        scores["other"] = 1.0  # prior: when nothing matches, "other" wins
        for intent, patterns in ROUTE_PATTERNS.items():
            scores[intent] += sum(w for p, w in patterns if p.search(question))
        # Catch Vietnamese "... là gì?" definition/overview questions as `explain` without
        # diluting high-confidence `fact_lookup` cues (e.g. "email phòng ... là gì?").
        if all(scores[k] == 0.0 for k in INTENTS if k != "other") and _FALLBACK_EXPLAIN.search(question):
            scores["explain"] += 2.0
        exps = {k: math.exp(_SCALE * v) for k, v in scores.items()}
        total = sum(exps.values())
        probs = {k: v / total for k, v in exps.items()}
        label = max(probs, key=probs.get)
        return Decision(label=label, probability=probs[label], probs=probs)

    def is_injection(self, text: str) -> Decision:
        score = sum(w for p, w in INJECTION_PATTERNS if p.search(text))
        p_yes = 1.0 - math.exp(-score) if score else 0.02
        label = "yes" if p_yes >= 0.5 else "no"
        return Decision(label=label, probability=p_yes if label == "yes" else 1 - p_yes,
                        probs={"yes": p_yes, "no": 1 - p_yes})

    def is_supported(self, claim: str, evidence: str) -> Decision:
        claim_toks = norm_set(claim)
        if not claim_toks:
            return Decision("yes", 1.0, {"yes": 1.0, "no": 0.0})
        covered = len(claim_toks & norm_set(evidence)) / len(claim_toks)
        label = "yes" if covered >= 0.6 else "no"
        return Decision(label=label, probability=covered if label == "yes" else 1 - covered,
                        probs={"yes": covered, "no": 1 - covered})
