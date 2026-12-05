"""Grounding checks: is a sentence of the answer supported by the retrieved evidence?

Rules, compared in the `grounding_benchmark` experiment:

    lexical    share of the sentence's content words found in the evidence >= t   (no model)
    nli        NLI entailment probability against the best evidence passage >= t
    embedding  cosine similarity to the most similar evidence sentence >= t
    hybrid     not contradicted by the evidence (NLI) AND on-topic (embedding similarity >= t)
    combined   lexical >= t_lex OR embedding >= t: the two fail on different sentences (reworded
               vs short/technical), so either one accepting is strong evidence. Best on the benchmark.
    auto       `combined` if the ml extra is installed, else `lexical` (the default)

`lexical` needs nothing extra. The others need `pip install -e ".[ml]"` and download small CPU
models on first use: an NLI cross-encoder and a sentence-embedding model.
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from functools import lru_cache

from quycheneu.decision.text import norm_set
from quycheneu.storage.db import is_diacritic_sparse, strip_accents
from quycheneu.storage.vectors import DEFAULT_EMBED_MODEL, format_for_embed
from quycheneu.types import Decision

NLI_MODEL = os.environ.get("QUYCHENEU_NLI_MODEL", "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli")
EMBED_MODEL = DEFAULT_EMBED_MODEL
RULES = ("lexical", "nli", "embedding", "hybrid", "combined")
DEFAULT_THRESHOLDS = {"lexical": 0.6, "nli": 0.5, "embedding": 0.6, "hybrid": 0.6, "hybrid_contradiction": 0.5,
                      "combined": 0.7, "combined_lexical": 0.7}


def ml_available() -> bool:
    import importlib.util

    return importlib.util.find_spec("sentence_transformers") is not None


def resolve_rule(rule: str) -> str:
    """'auto' -> 'combined' when sentence-transformers is installed, otherwise 'lexical'."""
    if rule == "auto":
        return "combined" if ml_available() else "lexical"
    return rule

_BOUNDARY = re.compile(r"[.!?]\s+")
_LIST_NUMBER = re.compile(r"(?:^|\s)\d{1,2}$")  # "2." in "… (3 papers) 2. Paging" is a list marker
# Vietnamese & English academic/administrative title abbreviations that end with a dot followed by a space
# (e.g. "ThS. Lê Hà", "TS. Nguyễn Văn A", "PGS.TS. Phạm Hồng Chương") — must NEVER split a sentence!
_ABBREV_END = re.compile(
    r"(?:^|[\s(/\-:,;])(?:Th\.?S|TS|PGS|GS|PGS\.TS|GS\.TS|CN|KS|BS|DS|KTS|ThS\.BS|"
    r"Mr|Mrs|Ms|Dr|Prof|TP|STT|QĐ|ĐH|CĐ|TT)$",
    re.IGNORECASE,
)


class MissingModelDependencyError(RuntimeError):
    pass


def sentence_spans(text: str) -> list[str]:
    """Split into sentences: one per line, then at . ! ? — never after list markers or title abbreviations like 'ThS.'."""
    out: list[str] = []
    for line in text.splitlines():
        start = 0
        for m in _BOUNDARY.finditer(line):
            prefix = line[start:m.start()]
            if m.group(0).startswith(".") and (_LIST_NUMBER.search(prefix) or _ABBREV_END.search(prefix)):
                continue
            out.append(line[start:m.end()].strip())
            start = m.end()
        if line[start:].strip():
            out.append(line[start:].strip())
    return [s for s in out if s]


def split_sentences(text: str) -> list[str]:
    return [s.strip(" -*#\t") for s in sentence_spans(text) if len(s.strip(" -*#\t")) > 3]


# ---- signals -------------------------------------------------------------------------------
_VI_CONNECTIVES = frozenset({
    "sự", "khác", "biệt", "giữa", "so", "với", "đối", "thì", "mà", "còn", "nhưng",
    "đó", "này", "theo", "như", "sau", "gồm", "chia", "làm", "cụ", "thể", "hai",
    "ngoài", "ra", "đồng", "về", "khi", "nếu", "hoặc", "tuy", "nhiên", "để", "cần",
    "đáp", "ứng", "trường", "hợp", "quy", "định", "tại", "văn", "bản",
})


_SIG_NUM = re.compile(r"(?<!\w)(?:\d{2,}(?:[.,]\d+)?|\d+[.,]\d+)(?!\w)")
_ANY_NUM = re.compile(r"(?<!\w)\d+(?:[.,]\d+)?(?!\w)")
_QUANTITY = re.compile(
    r"\b(\d+(?:[.,]\d+)?|một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười)\s*"
    r"(%|phần trăm\b|(?:tín chỉ|tin chi|tháng|thang|ngày|ngay|tuần|tuan|giờ|gio|tiết|tiet|lần|nam|năm)\b)"
)
_VI_NUMERAL = {"một": "1", "hai": "2", "ba": "3", "bốn": "4", "năm": "5", "sáu": "6",
               "bảy": "7", "tám": "8", "chín": "9", "mười": "10"}
_PERSONAL_LEAVE = re.compile(
    r"\bnghi hoc tam thoi\b.{0,130}\b(?:ly do|viec|nhu cau) (?:ca nhan|rieng)\b"
    r".{0,90}?\b(?:(khong)\s+)?(?:duoc|bi)?\s*tinh vao (?:tong )?thoi gian hoc\b"
)


def _norm_num_val(raw: str) -> str:
    s = raw.replace(",", ".")
    try:
        return f"{float(s):g}"
    except ValueError:
        return s.lstrip("0") or "0"


def _quantities(text: str) -> set[tuple[str, str]]:
    return {
        (_VI_NUMERAL.get(number) or _norm_num_val(number), "%" if unit == "phần trăm" else strip_accents(unit))
        for number, unit in _QUANTITY.findall(text.lower())
    }


def compatible_constraints(claim: str, evidence: list[str]) -> bool:
    """Check explicit quantities and known conditional polarity independently of ML similarity."""
    # Check this specific conditional rule before word overlap can accept the opposite polarity.
    leave_claim = _PERSONAL_LEAVE.search(strip_accents(claim).lower())
    if leave_claim:
        source_polarities = {
            bool(match.group(1))
            for text in evidence
            for sentence in split_sentences(text)
            for match in _PERSONAL_LEAVE.finditer(strip_accents(sentence).lower())
        }
        if source_polarities and bool(leave_claim.group(1)) not in source_polarities:
            return False
    claim_quantities = _quantities(claim)
    if claim_quantities and not _quantity_passages(claim_quantities, evidence):
        return False
    numbers = {_norm_num_val(m) for m in _SIG_NUM.findall(claim)} - {number for number, _ in claim_quantities}
    return not numbers or numbers <= {_norm_num_val(m) for m in _ANY_NUM.findall("\n".join(evidence))}


def _quantity_passages(quantities: set[tuple[str, str]], evidence: list[str]) -> list[str]:
    """Require all quantities of a single claim to appear together in one passage."""
    return [text for text in evidence if quantities <= _quantities(text)]


def lexical_coverage(claim: str, evidence: list[str], *, _constraints_ok: bool | None = None) -> float:
    if _constraints_ok is None:
        _constraints_ok = compatible_constraints(claim, evidence)
    if not _constraints_ok:
        return 0.0
    claim_toks = norm_set(claim) - {t[:5] for t in _VI_CONNECTIVES}
    if not claim_toks:
        return 1.0
    quantities = _quantities(claim)
    ev_joined = "\n".join(_quantity_passages(quantities, evidence) if quantities else evidence)
    cov = len(claim_toks & norm_set(ev_joined)) / len(claim_toks)
    if is_diacritic_sparse(claim):
        ascii_conn = {strip_accents(t)[:5] for t in _VI_CONNECTIVES}
        c_asc = norm_set(strip_accents(claim)) - ascii_conn
        if c_asc:
            cov = max(cov, len(c_asc & norm_set(strip_accents(ev_joined))) / len(c_asc))
    return cov


@lru_cache(maxsize=2)
def _cross_encoder(name: str):
    try:
        from sentence_transformers import CrossEncoder
    except ImportError as exc:
        raise MissingModelDependencyError('NLI grounding needs: pip install -e ".[ml]"') from exc
    try:
        return CrossEncoder(name, device="cpu", local_files_only=True)
    except Exception:
        return CrossEncoder(name, device="cpu")


@lru_cache(maxsize=2)
def _embedder(name: str):
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise MissingModelDependencyError('Embedding grounding needs: pip install -e ".[ml]"') from exc
    try:
        return SentenceTransformer(name, device="cpu", local_files_only=True)
    except Exception:
        return SentenceTransformer(name, device="cpu")


def nli_signals(claims: list[str], evidence: list[str], model: str = NLI_MODEL) -> list[dict]:
    """Per claim: entailment of the best passage, and the strongest contradiction from any passage."""
    if not claims or not evidence:
        return [{"entail": 0.0, "contradict": 0.0} for _ in claims]
    ce = _cross_encoder(model)
    labels = {v.lower(): k for k, v in ce.model.config.id2label.items()}
    pairs = [(p, c) for c in claims for p in evidence]
    probs = ce.predict(pairs, apply_softmax=True, batch_size=32, show_progress_bar=False)
    out, n = [], len(evidence)
    for i in range(len(claims)):
        rows = probs[i * n:(i + 1) * n]
        out.append({"entail": float(max(r[labels["entailment"]] for r in rows)),
                    "contradict": float(max(r[labels["contradiction"]] for r in rows))})
    return out


@lru_cache(maxsize=256)
def _encode_evidence_cached(model: str, evidence_text: str):
    """Cache sentence embeddings per evidence passage so repeated G2 checks don't re-encode on CPU."""
    sents = split_sentences(evidence_text)
    if not sents:
        return None
    emb = _embedder(model)
    return emb.encode(format_for_embed(sents, model, is_query=False), normalize_embeddings=True, show_progress_bar=False)


def embedding_similarity(claims: list[str], evidence: list[str], model: str = EMBED_MODEL) -> list[float]:
    """Per claim: cosine similarity to the most similar evidence sentence (multilingual/Vietnamese-aware)."""
    if not claims or not evidence:
        return [0.0 for _ in claims]
    import numpy as np

    mats = [m for e in evidence if (m := _encode_evidence_cached(model, e)) is not None and len(m) > 0]
    if not mats:
        return [0.0 for _ in claims]
    s = np.vstack(mats)
    emb = _embedder(model)
    c = emb.encode(format_for_embed(claims, model, is_query=True), normalize_embeddings=True, show_progress_bar=False)
    return [float(x) for x in (c @ s.T).max(axis=1)]


# ---- decisions -----------------------------------------------------------------------------
@dataclass
class Grounder:
    """Decides, sentence by sentence, whether an answer is supported by the evidence passages."""

    rule: str = "lexical"
    thresholds: dict = field(default_factory=lambda: dict(DEFAULT_THRESHOLDS))
    nli_model: str = NLI_MODEL
    embed_model: str = EMBED_MODEL

    def __post_init__(self) -> None:
        self.rule = resolve_rule(self.rule)
        if self.rule not in RULES:
            raise ValueError(f"grounding rule must be one of {RULES}")
        self.thresholds = {**DEFAULT_THRESHOLDS, **self.thresholds}

    @property
    def name(self) -> str:
        return self.rule

    def signals(self, claims: list[str], evidence: list[str]) -> list[dict]:
        sig: list[dict] = []
        for c in claims:
            ok = compatible_constraints(c, evidence)
            sig.append({"constraints": ok, "lexical": lexical_coverage(c, evidence, _constraints_ok=ok)})
        if self.rule in ("nli", "hybrid"):
            for s, n in zip(sig, nli_signals(claims, evidence, self.nli_model)):
                s.update(n)
        if self.rule in ("embedding", "hybrid", "combined"):
            for s, e in zip(sig, embedding_similarity(claims, evidence, self.embed_model)):
                s["embedding"] = e
        return sig

    def decide(self, signal: dict) -> Decision:
        if not signal.get("constraints", True):
            return Decision("no", 1.0, {"yes": 0.0, "no": 1.0})
        t = self.thresholds
        if self.rule == "lexical":
            score = signal["lexical"]
            ok = score >= t["lexical"]
        elif self.rule == "nli":
            score = signal["entail"]
            ok = score >= t["nli"]
        elif self.rule == "embedding":
            score = signal["embedding"]
            ok = score >= t["embedding"]
        elif self.rule == "combined":
            score = max(signal["lexical"], signal["embedding"])
            ok = signal["lexical"] >= t["combined_lexical"] or signal["embedding"] >= t["combined"]
        else:  # hybrid: on-topic and not contradicted
            score = signal["embedding"] * (1 - signal["contradict"])
            ok = signal["embedding"] >= t["hybrid"] and signal["contradict"] < t["hybrid_contradiction"]
        p = max(0.0, min(1.0, score))
        return Decision("yes" if ok else "no", p if ok else 1 - p, {"yes": p, "no": 1 - p})

    def check(self, claims: list[str], evidence: list[str]) -> list[Decision]:
        return [self.decide(s) for s in self.signals(claims, evidence)]
