"""Metric definitions. Every number in a results table is computed here, so the definitions live in
one place (see docs/research/README.md, "Metrics").

Supports multi-signal content evaluation beyond simple substring matching:
- Key-fact verification (checked strictly against `answer.text`, plus `expect_not_contains` & non-IDK)
- Reference-answer content alignment (`ref_recall`, `bigram_f1`, `content_score` vs `reference_answer`)
- Grounding faithfulness (from G2 grounding verdicts / S1 deterministic verification)
- Optional LLM-as-a-Judge semantic rubric (`LLMJudge`) via Ollama (`quycheneu eval --judge`)
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

from quycheneu.guardrails import IDK, is_abstention_text
from quycheneu.storage.db import content_tokens, tokens
from quycheneu.types import Answer

_DECIMAL = re.compile(r"(?<=\d),(?=\d)")

JUDGE_SYSTEM = (
    "You are a strict, impartial academic regulation evaluator for National Economics University (NEU).\n"
    "Compare the System Answer against the Gold Reference Answer for the given Question.\n"
    "Judge strictly on ACTUAL SEMANTIC QUALITY: accept natural Vietnamese paraphrases that convey the same meaning, "
    "and penalize raw copy-paste dumps that fail to directly answer the student's question.\n"
    "Evaluate 4 criteria:\n"
    "  (1) Correctness & Completeness: Are core conditions, numbers, thresholds, dates, and contacts accurate and covered?\n"
    "  (2) Directness & Conciseness: Does it directly answer the student's question concisely? "
    "If it merely copy-pastes raw multi-paragraph regulation text with irrelevant clauses/tables instead of directly answering, deduct 0.25-0.40.\n"
    "  (3) Cohort/Scope accuracy: Does it apply to the right cohort/scope if specified (e.g. K60 vs K66)?\n"
    "  (4) Faithfulness: Is it free of contradictions or fabricated details?\n"
    'Return ONLY valid JSON: {"verdict": "correct"|"partial"|"incorrect", "score": 0.0..1.0, '
    '"correctness": 0.0..1.0, "directness": 0.0..1.0, "reason": "<short Vietnamese explanation>"}'
)


def _norm_num(s: str) -> str:
    return _DECIMAL.sub(".", s.lower())


def _expect_hit(spec: str | list[str] | tuple[str, ...], norm_hay: str) -> bool:
    """Match a required fact: either a strict atomic literal or an any-of list of valid paraphrases."""
    if isinstance(spec, (list, tuple)):
        return any(_norm_num(str(alt)) in norm_hay for alt in spec if str(alt).strip())
    return _norm_num(str(spec)) in norm_hay


def is_idk(answer: Answer) -> bool:
    return answer.text.strip() == IDK or is_abstention_text(answer.text)


def content_alignment(answer_text: str, reference_answer: str) -> dict[str, float]:
    """Compare `answer_text` to gold `reference_answer` using content tokens and phrase bigrams."""
    if not reference_answer.strip() or not answer_text.strip():
        return {"ref_recall": 0.0, "token_f1": 0.0, "bigram_f1": 0.0}

    a_norm, r_norm = _norm_num(answer_text), _norm_num(reference_answer)
    a_toks = set(content_tokens(a_norm))
    r_toks = set(content_tokens(r_norm))
    if not r_toks:
        return {"ref_recall": 1.0, "token_f1": 1.0, "bigram_f1": 1.0}

    common_t = len(a_toks & r_toks)
    ref_recall = common_t / len(r_toks)
    ref_prec = common_t / len(a_toks) if a_toks else 0.0
    token_f1 = 2 * ref_prec * ref_recall / (ref_prec + ref_recall) if (ref_prec + ref_recall) else 0.0

    a_words, r_words = tokens(a_norm), tokens(r_norm)
    a_bi = set(zip(a_words, a_words[1:]))
    r_bi = set(zip(r_words, r_words[1:]))
    if r_bi:
        common_b = len(a_bi & r_bi)
        b_rec = common_b / len(r_bi)
        b_prec = common_b / len(a_bi) if a_bi else 0.0
        bigram_f1 = 2 * b_prec * b_rec / (b_prec + b_rec) if (b_prec + b_rec) else 0.0
    else:
        bigram_f1 = token_f1

    return {"ref_recall": ref_recall, "token_f1": token_f1, "bigram_f1": bigram_f1}


def faithfulness_score(answer: Answer) -> float | None:
    """Groundedness score in [0, 1]: G2 grounding verdict when present, 1.0 for S1 exact lookup, else None."""
    if answer.path == "S1":
        return 1.0
    for v in answer.guard_verdicts:
        if v.guard == "grounding":
            return float(v.score)
    return None


@dataclass
class JudgeVerdict:
    score: float
    verdict: str
    reason: str = ""
    correctness: float | None = None
    directness: float | None = None


class LLMJudge:
    """Independent semantic LLM-as-a-Judge grader supporting Groq, Gemini, and Ollama.

    Use `--judge-backend groq|gemini` (or `auto`, which prefers configured Groq/Gemini keys)
    so a stronger independent model evaluates both `extractive` and local `ollama` answers
    fairly on semantic accuracy, directness, and conciseness.
    """

    def __init__(
        self,
        model: str | None = None,
        url: str = "http://localhost:11434",
        *,
        backend: str = "auto",
        api_key: str = "",
    ):
        from quycheneu.config import resolve_api_key
        from quycheneu.llm.cloud import (
            DEFAULT_GEMINI_MODEL,
            DEFAULT_GROQ_MODEL,
            GeminiReasoner,
            GroqReasoner,
        )
        from quycheneu.llm.ollama import LLMUnavailableError, OllamaReasoner

        choice = (backend or "auto").strip().lower()
        if choice == "auto":
            if resolve_api_key("groq", api_key):
                choice = "groq"
            elif resolve_api_key("gemini", api_key):
                choice = "gemini"
            else:
                choice = "ollama"

        self.backend = choice
        self._last_call_ts = 0.0
        self._min_interval_s = 1.2 if choice in ("groq", "gemini") else 0.0
        if choice == "groq":
            key = resolve_api_key("groq", api_key)
            if not key:
                raise LLMUnavailableError("Chưa cấu hình GROQ_API_KEY / QUYCHENEU_API_KEY cho --judge-backend groq.")
            self._llm = GroqReasoner(api_key=key, model=model or DEFAULT_GROQ_MODEL, timeout=60.0)
            self.model = self._llm.model
        elif choice == "gemini":
            key = resolve_api_key("gemini", api_key)
            if not key:
                raise LLMUnavailableError("Chưa cấu hình GEMINI_API_KEY / QUYCHENEU_API_KEY cho --judge-backend gemini.")
            self._llm = GeminiReasoner(api_key=key, model=model or DEFAULT_GEMINI_MODEL, timeout=60.0)
            self.model = self._llm.model
        else:
            self.backend = "ollama"
            self.model = model or "qwen2.5:3b"
            self._llm = OllamaReasoner(model=self.model, url=url, timeout=180.0)

    @staticmethod
    def _parse_verdict(raw: str) -> JudgeVerdict:
        text = (raw or "").strip()
        candidates = [text]
        m = re.search(r"\{[\s\S]*\}", text)
        if m and m.group(0) != text:
            candidates.append(m.group(0))
        for cand in candidates:
            try:
                data = json.loads(cand)
                if not isinstance(data, dict):
                    continue
                score = max(0.0, min(1.0, float(data.get("score", 0.0))))
                verdict = str(data.get("verdict", "incorrect")).lower()
                reason = str(data.get("reason", "")).strip()
                corr = data.get("correctness")
                dire = data.get("directness")
                return JudgeVerdict(
                    score=score,
                    verdict=verdict,
                    reason=reason,
                    correctness=max(0.0, min(1.0, float(corr))) if corr is not None else None,
                    directness=max(0.0, min(1.0, float(dire))) if dire is not None else None,
                )
            except (json.JSONDecodeError, ValueError, TypeError):
                continue
        return JudgeVerdict(score=0.0, verdict="error", reason=f"unparseable judge output: {text[:80]}")

    def grade(self, question: str, reference_answer: str, system_answer: str) -> JudgeVerdict:
        import time

        if self._min_interval_s > 0 and self._last_call_ts > 0:
            gap = time.monotonic() - self._last_call_ts
            if gap < self._min_interval_s:
                time.sleep(self._min_interval_s - gap)
        user = (
            f"Question: {question}\n"
            f"Gold Reference Answer: {reference_answer}\n"
            f"System Answer: {system_answer}"
        )
        if self.backend == "groq":
            raw = self._llm._chat(JUDGE_SYSTEM, user, json_mode=True, rate_limit_retries=3)
        else:
            raw = self._llm._chat(JUDGE_SYSTEM, user, json_mode=True)
        self._last_call_ts = time.monotonic()
        return self._parse_verdict(raw)


def score_answer(answer: Answer, item: dict, *, judge: LLMJudge | None = None) -> dict:
    """Score one QA item using both key-fact verification and reference content alignment.

    - `keyword_ok`:   all `expect_contains` appear in `answer.text` (never cheated by citation filenames
                      except for `fetch_doc`), none of `expect_not_contains` appear, and not IDK.
    - `ref_recall`:   share of gold `reference_answer` content tokens covered by `answer.text`.
    - `content_score`: overall 0..1 content quality score (uses `LLMJudge` when enabled).
    - `correct`:      passes content-verified criteria (requires both key facts and substantive content
                      alignment, or LLM-as-a-Judge score >= 0.7 when `judge` is active).
    - `cited`:        the gold source document appears in `answer.citations`.
    - `faithfulness`: G2 grounding score / S1 exact verification.
    """
    if item.get("expect_idk"):
        idk_ok = is_idk(answer)
        return {
            "answerable": False,
            "correct": idk_ok,
            "keyword_ok": idk_ok,
            "cited": None,
            "ref_recall": 1.0 if idk_ok else 0.0,
            "content_score": 1.0 if idk_ok else 0.0,
            "faithfulness": faithfulness_score(answer),
            "judge_score": None,
            "judge_reason": "",
        }

    is_fetch = item.get("intent") == "fetch_doc"
    # Strictly evaluate answer.text for content questions so citation filenames cannot cheat keyword checks!
    haystack = (
        f"{answer.text} {answer.attachment or ''} {' '.join(answer.citations)}"
        if is_fetch else answer.text
    )
    norm_hay = _norm_num(haystack)
    expect_list = item.get("expect_contains", [])
    matched_facts = sum(_expect_hit(spec, norm_hay) for spec in expect_list)
    fact_recall = matched_facts / max(len(expect_list), 1)
    forbidden = item.get("expect_not_contains", [])
    no_forbidden = not any(_norm_num(s) in norm_hay for s in forbidden)
    abstained = is_idk(answer)

    keyword_ok = (matched_facts == len(expect_list)) and no_forbidden and not abstained
    cited = any(item["expect_source"] in c for c in answer.citations) if item.get("expect_source") else True

    ref = item.get("reference_answer", "")
    align = content_alignment(answer.text, ref) if ref and not is_fetch else {
        "ref_recall": 1.0 if keyword_ok else 0.0,
        "token_f1": 1.0 if keyword_ok else 0.0,
        "bigram_f1": 1.0 if keyword_ok else 0.0,
    }
    faith = faithfulness_score(answer)

    judge_score = None
    judge_reason = ""
    if judge is not None and ref and not is_fetch and not abstained:
        jv = judge.grade(item["question"], ref, answer.text)
        judge_score, judge_reason = jv.score, jv.reason
        content_score = judge_score
        correct = (judge_score >= 0.7) and no_forbidden and not abstained
    elif is_fetch:
        content_score = 1.0 if (keyword_ok and cited) else 0.0
        correct = keyword_ok and cited
    else:
        # Precision-aware deterministic content score (0..1):
        # 45% key facts + 35% token F1 (penalizes verbose raw copy-paste!) + 20% phrase bigram F1
        content_score = (0.45 * fact_recall + 0.35 * align["token_f1"] + 0.20 * align["bigram_f1"]) if not abstained else 0.0
        if not no_forbidden:
            content_score *= 0.25
        # Require BOTH key facts AND genuine content coverage of the reference answer (prevents stray-number false positives)
        min_ref_recall = 0.35 if ref else 0.0
        correct = keyword_ok and (align["ref_recall"] >= min_ref_recall)

    return {
        "answerable": True,
        "correct": correct,
        "keyword_ok": keyword_ok,
        "cited": cited,
        "ref_recall": round(align["ref_recall"], 4),
        "token_f1": round(align["token_f1"], 4),
        "content_score": round(content_score, 4),
        "faithfulness": round(faith, 4) if faith is not None else None,
        "judge_score": round(judge_score, 4) if judge_score is not None else None,
        "judge_reason": judge_reason,
    }


def percentile(values: list[float], q: float) -> float:
    """Nearest-rank percentile (q in 0..1)."""
    if not values:
        return 0.0
    values = sorted(values)
    return values[min(len(values) - 1, round(q * (len(values) - 1)))]


@dataclass
class CalibrationBin:
    lower: float
    upper: float
    count: int
    mean_confidence: float
    accuracy: float


def calibration(confidences: list[float], correct: list[bool], n_bins: int = 10
                ) -> tuple[float, list[CalibrationBin]]:
    """Expected Calibration Error (ECE) with equal-width bins, plus the reliability-diagram bins.

    ECE = Σ_b (|b| / N) · |accuracy(b) − mean_confidence(b)|. Lower is better; 0 = perfectly calibrated.
    """
    if len(confidences) != len(correct):
        raise ValueError("confidences and correct must have the same length")
    n = len(confidences)
    bins: list[CalibrationBin] = []
    ece = 0.0
    for b in range(n_bins):
        lo, hi = b / n_bins, (b + 1) / n_bins
        idx = [i for i, c in enumerate(confidences) if (lo <= c < hi) or (b == n_bins - 1 and c == 1.0)]
        if not idx:
            bins.append(CalibrationBin(lo, hi, 0, 0.0, 0.0))
            continue
        conf = sum(confidences[i] for i in idx) / len(idx)
        acc = sum(correct[i] for i in idx) / len(idx)
        ece += len(idx) / n * abs(acc - conf)
        bins.append(CalibrationBin(lo, hi, len(idx), conf, acc))
    return ece, bins
