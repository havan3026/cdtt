"""Multilingual Cross-Encoder Reranker for Stage-2 precision ranking & G2 answer relevance.

Design:
- Default model: `cross-encoder/mmarco-mMiniLMv2-L12-H384-v1` (compact 118M-param multilingual
  MiniLM trained on mMARCO including Vietnamese). Scores 12–14 candidate passages in ~250–600 ms
  on CPU, lifting true regulation articles above high-BM25 empty table rows.
- Override via `QUYCHENEU_RERANK_MODEL` (e.g. `BAAI/bge-reranker-v2-m3` on GPU machines).
- Supports custom injectable `scorer(query, passages) -> scores` for fast deterministic unit tests.
- Gracefully degrades when `sentence-transformers` is unavailable.
"""

from __future__ import annotations

import importlib.util
import math
import os
import threading
from collections.abc import Callable, Sequence
from functools import lru_cache

DEFAULT_RERANK_MODEL = os.environ.get(
    "QUYCHENEU_RERANK_MODEL",
    "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1",
)

_load_lock = threading.Lock()


def _has_sentence_transformers() -> bool:
    return importlib.util.find_spec("sentence_transformers") is not None


def sigmoid(x: float) -> float:
    """Map raw cross-encoder logit to (0, 1) cleanly without overflow."""
    if x >= 0:
        z = math.exp(-min(x, 60.0))
        return 1.0 / (1.0 + z)
    z = math.exp(max(x, -60.0))
    return z / (1.0 + z)


@lru_cache(maxsize=2)
def _load_cross_encoder(model_name: str):
    from sentence_transformers import CrossEncoder

    with _load_lock:
        try:
            return CrossEncoder(model_name, max_length=384, device="cpu", local_files_only=True)
        except Exception:
            return CrossEncoder(model_name, max_length=384, device="cpu")


def format_candidate_for_rerank(
    title: str,
    topic: str | None,
    text: str,
    *,
    doc_number: str | None = None,
    query: str = "",
    max_chars: int = 560,
) -> str:
    """Compact hierarchical representation (doc + article heading + query-focused body) for fast CPU reranking."""
    clean_title = (title or "").replace("_", " ").strip()
    head_parts = [p for p in (doc_number, clean_title, (topic or "").strip()) if p]
    header = " | ".join(head_parts)
    body = " ".join((text or "").split())
    budget = max(200, max_chars - len(header) - 2)
    if len(body) > budget:
        if query:
            from quycheneu.storage.db import content_tokens_ascii, strip_accents

            q_toks = set(content_tokens_ascii(query))
            if q_toks:
                body_asc = strip_accents(body).lower()
                # Find the dense span inside `body` with the most query tokens so middle clauses aren't truncated off.
                step = 80
                win = max(140, budget - 140)
                best_pos = 0
                best_hits = -1
                for pos in range(0, max(1, len(body_asc) - win + 1), step):
                    seg = body_asc[pos : pos + win]
                    hits = sum(1 for t in q_toks if t in seg)
                    if hits > best_hits:
                        best_hits = hits
                        best_pos = pos
                if best_pos > 120 and best_hits > 0:
                    lead = body[:120].rsplit(" ", 1)[0]
                    mid_start = body.rfind(" ", 0, best_pos)
                    mid_start = mid_start + 1 if mid_start >= 0 else best_pos
                    mid_budget = max(120, budget - len(lead) - 3)
                    mid = body[mid_start : mid_start + mid_budget].rsplit(" ", 1)[0]
                    body = f"{lead} … {mid}"
                else:
                    body = body[:budget].rsplit(" ", 1)[0]
            else:
                body = body[:budget].rsplit(" ", 1)[0]
        else:
            body = body[:budget].rsplit(" ", 1)[0]
    return f"{header}: {body}" if header else body


class CrossEncoderReranker:
    """Thread-safe cross-encoder wrapper returning normalized relevance probabilities in [0, 1]."""

    def __init__(
        self,
        *,
        model: str = DEFAULT_RERANK_MODEL,
        scorer: Callable[[str, Sequence[str]], Sequence[float]] | None = None,
    ):
        self.model = model
        self._scorer = scorer
        self._infer_lock = threading.Lock()

    def is_available(self) -> bool:
        return self._scorer is not None or _has_sentence_transformers()

    def score(self, query: str, passages: Sequence[str]) -> list[float]:
        """Return relevance probability in [0, 1] for each `(query, passage)` pair."""
        if not query.strip() or not passages or not self.is_available():
            return []
        if self._scorer is not None:
            raw = list(self._scorer(query, list(passages)))
            return [
                float(v) if 0.0 <= float(v) <= 1.0 else sigmoid(float(v))
                for v in raw
            ]
        ce = _load_cross_encoder(self.model)
        pairs = [(query, p) for p in passages]
        with self._infer_lock:
            logits = ce.predict(pairs, batch_size=16, show_progress_bar=False)
        return [sigmoid(float(x)) for x in logits]

    def score_pair(self, query: str, text: str) -> float | None:
        """Score a single `(query, text)` pair (used by G2 answer-relevance checking)."""
        scores = self.score(query, [text])
        return scores[0] if scores else None
