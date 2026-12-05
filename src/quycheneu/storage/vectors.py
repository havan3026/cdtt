"""SQLite-backed dense vector index and Reciprocal Rank Fusion (RRF) for Hybrid Search.

Design:
- Vectors are stored as L2-normalized float32 blobs inside `chunk_embeddings` (with
  `ON DELETE CASCADE` on `chunks(id)` so deleting a document or ending a student's personal
  session automatically purges its embeddings — zero cross-session leakage).
- Default model: `intfloat/multilingual-e5-small` (compact 384-dim multilingual model with strong
  Vietnamese semantic retrieval; automatically applies E5 `query: ` / `passage: ` prefixes).
- Gracefully degrades when `sentence-transformers` or `numpy` is not installed, while still
  allowing deterministic injection of custom/test embedders via stdlib `array('f')`.
"""

from __future__ import annotations

import array
import importlib.util
import math
import os
import threading
from collections.abc import Callable, Sequence
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from quycheneu.storage.db import Database

DEFAULT_EMBED_MODEL = os.environ.get("QUYCHENEU_EMBED_MODEL", "intfloat/multilingual-e5-small")


def format_for_embed(texts: Sequence[str], model: str, *, is_query: bool = False) -> list[str]:
    """Apply model-specific prefixes (E5 requires `query: ` / `passage: ` for optimal cosine scores)."""
    m = (model or "").lower()
    if "e5" in m:
        prefix = "query: " if is_query else "passage: "
        return [t if t.startswith(("query:", "passage:")) else f"{prefix}{t}" for t in texts]
    return list(texts)


def rrf_fuse(
    ranked_lists: Sequence[Sequence[int]],
    weights: Sequence[float] | None = None,
    *,
    k_rrf: int = 60,
) -> dict[int, float]:
    """Reciprocal Rank Fusion across multiple ranked chunk-id lists.

    RRF(d) = sum_i w_i / (k_rrf + rank_i(d)), where rank_i(d) is 1-based.
    """
    scores: dict[int, float] = {}
    w_list = list(weights) if weights is not None else [1.0] * len(ranked_lists)
    for items, w in zip(ranked_lists, w_list):
        if w <= 0:
            continue
        seen: set[int] = set()
        rank = 0
        for cid in items:
            if cid in seen:
                continue
            seen.add(cid)
            rank += 1
            scores[cid] = scores.get(cid, 0.0) + w / (k_rrf + rank)
    return scores


def _l2_normalize(vec: Sequence[float]) -> list[float]:
    norm = math.sqrt(sum(float(x) * float(x) for x in vec))
    if norm <= 1e-12:
        return [0.0 for _ in vec]
    return [float(x) / norm for x in vec]


def encode_vector(vec: Sequence[float]) -> tuple[bytes, int]:
    normed = _l2_normalize(vec)
    arr = array.array("f", normed)
    return arr.tobytes(), len(normed)


def decode_vector(blob: bytes) -> array.array:
    arr = array.array("f")
    arr.frombytes(blob)
    return arr


def _has_numpy() -> bool:
    return importlib.util.find_spec("numpy") is not None


def _has_sentence_transformers() -> bool:
    return importlib.util.find_spec("sentence_transformers") is not None


class VectorIndex:
    """Embedded SQLite vector index supporting fast NumPy matmul or pure-Python fallback."""

    def __init__(
        self,
        db: Database,
        *,
        model: str = DEFAULT_EMBED_MODEL,
        embedder: Callable[[Sequence[str], bool], Sequence[Sequence[float]]] | None = None,
    ):
        self.db = db
        self.model = model
        self._embedder = embedder
        self._lock = threading.RLock()
        self._cache_key: tuple[str, int, int, int] | None = None
        self._cache_ids: list[int] = []
        self._cache_mat = None  # np.ndarray or list[array.array]

    def is_available(self) -> bool:
        return self._embedder is not None or _has_sentence_transformers()

    def indexed_count(self) -> int:
        row = self.db.conn.execute(
            "SELECT COUNT(*) FROM chunk_embeddings WHERE model = ?", (self.model,)
        ).fetchone()
        return int(row[0]) if row else 0

    def _embed(self, texts: Sequence[str], *, is_query: bool) -> list[list[float]]:
        if not texts:
            return []
        if self._embedder is not None:
            raw = self._embedder(list(texts), is_query)
            return [[float(x) for x in v] for v in raw]
        from quycheneu.decision.grounding import _embedder as load_st

        st = load_st(self.model)
        prepared = format_for_embed(texts, self.model, is_query=is_query)
        vecs = st.encode(prepared, normalize_embeddings=True, show_progress_bar=False)
        return [list(map(float, v)) for v in vecs]

    def ensure_indexed(self, *, batch_size: int = 32, session_id: str | None = None) -> int:
        """Encode any active chunks missing an embedding for `self.model`. Returns count newly indexed."""
        if not self.is_available():
            return 0
        with self._lock:
            rows = self.db.conn.execute(
                "SELECT c.id, c.text, c.topic, d.title, d.doc_number FROM chunks c "
                "JOIN documents d ON d.id = c.doc_id "
                "LEFT JOIN chunk_embeddings e ON e.chunk_id = c.id AND e.model = ? "
                "WHERE e.chunk_id IS NULL AND d.active = 1 AND (d.session_id IS NULL OR d.session_id = ?) "
                "ORDER BY c.id",
                (self.model, session_id or ""),
            ).fetchall()
            if not rows:
                return 0

            inserted = 0
            for start in range(0, len(rows), batch_size):
                batch = rows[start : start + batch_size]
                texts = []
                for r in batch:
                    head_parts = [p for p in (r["doc_number"] or "", r["title"].replace("_", " "), r["topic"] or "") if p]
                    texts.append(f"{' | '.join(head_parts)}\n{r['text']}".strip())
                vecs = self._embed(texts, is_query=False)
                payload = []
                for r, v in zip(batch, vecs):
                    blob, dim = encode_vector(v)
                    payload.append((r["id"], self.model, dim, blob))
                with self.db._write_lock:
                    self.db.conn.executemany(
                        "INSERT OR REPLACE INTO chunk_embeddings (chunk_id, model, dim, vec) VALUES (?, ?, ?, ?)",
                        payload,
                    )
                    self.db.conn.commit()
                inserted += len(payload)
            self._cache_key = None
            return inserted

    def _load_matrix(self) -> tuple[list[int], object]:
        stat = self.db.conn.execute(
            "SELECT COUNT(*), COALESCE(MAX(chunk_id), 0), COALESCE(SUM(chunk_id), 0) "
            "FROM chunk_embeddings WHERE model = ?",
            (self.model,),
        ).fetchone()
        key = (self.model, int(stat[0]), int(stat[1]), int(stat[2]))
        with self._lock:
            if key == self._cache_key and self._cache_mat is not None:
                return self._cache_ids, self._cache_mat

            rows = self.db.conn.execute(
                "SELECT chunk_id, dim, vec FROM chunk_embeddings WHERE model = ? ORDER BY chunk_id",
                (self.model,),
            ).fetchall()
            ids = [int(r["chunk_id"]) for r in rows]
            if not rows:
                self._cache_key, self._cache_ids, self._cache_mat = key, [], []
                return ids, []

            if _has_numpy():
                import numpy as np

                dim = int(rows[0]["dim"])
                mat = np.frombuffer(b"".join(r["vec"] for r in rows), dtype=np.float32).reshape(len(rows), dim)
            else:
                mat = [decode_vector(r["vec"]) for r in rows]

            self._cache_key, self._cache_ids, self._cache_mat = key, ids, mat
            return ids, mat

    def search(
        self,
        query: str,
        *,
        k: int = 20,
        allowed_ids: set[int] | None = None,
        min_score: float = 0.15,
    ) -> list[tuple[int, float]]:
        """Return top-`k` `(chunk_id, cosine_similarity)` restricted strictly to `allowed_ids`."""
        if not query.strip() or not self.is_available():
            return []
        ids, mat = self._load_matrix()
        if not ids:
            return []

        q_vecs = self._embed([query], is_query=True)
        if not q_vecs:
            return []
        q_norm = _l2_normalize(q_vecs[0])

        scored: list[tuple[int, float]] = []
        if _has_numpy() and not isinstance(mat, list):
            import numpy as np

            q_arr = np.asarray(q_norm, dtype=np.float32)
            if mat.shape[1] != q_arr.shape[0]:
                return []
            if allowed_ids is not None:
                idxs = [i for i, cid in enumerate(ids) if cid in allowed_ids]
                if not idxs:
                    return []
                sub_mat = mat[idxs]
                sims = sub_mat @ q_arr
                sub_ids = [ids[i] for i in idxs]
            else:
                sims = mat @ q_arr
                sub_ids = ids
            mask = sims >= min_score
            if not np.any(mask):
                return []
            valid_idx = np.flatnonzero(mask)
            valid_sims = sims[valid_idx]
            if len(valid_idx) > k:
                top_local = np.argpartition(valid_sims, -k)[-k:]
                order = top_local[np.argsort(-valid_sims[top_local])]
            else:
                order = np.argsort(-valid_sims)
            return [(sub_ids[int(valid_idx[j])], float(valid_sims[j])) for j in order]
        else:
            for cid, vec in zip(ids, mat):
                if allowed_ids is not None and cid not in allowed_ids:
                    continue
                if len(vec) != len(q_norm):
                    continue
                sc = sum(a * b for a, b in zip(vec, q_norm))
                if sc >= min_score:
                    scored.append((cid, float(sc)))

        scored.sort(key=lambda x: -x[1])
        return scored[:k]
