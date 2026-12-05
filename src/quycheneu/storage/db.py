"""SQLite storage: documents, page-aware chunks (FTS5 full-text index), facts and an audit log.

Embedded and serverless, so the whole project installs with one command on a student laptop.
"""

from __future__ import annotations

import re
import sqlite3
import threading
import time
import unicodedata
import weakref
from collections.abc import Callable, Sequence
from pathlib import Path

from quycheneu.storage.reranker import (
    DEFAULT_RERANK_MODEL,
    CrossEncoderReranker,
    format_candidate_for_rerank,
)
from quycheneu.storage.vectors import DEFAULT_EMBED_MODEL, VectorIndex, rrf_fuse
from quycheneu.types import Chunk, Fact

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY,
    title TEXT NOT NULL,
    path TEXT NOT NULL,
    sha256 TEXT NOT NULL UNIQUE,
    kind TEXT NOT NULL,              -- 'library' (quy chế chung Admin) | 'personal' (tài liệu cá nhân theo phiên)
    doc_type TEXT NOT NULL,          -- notes | book | past_paper | marksheet | certificate | timetable | other
    course TEXT,
    semester INTEGER,
    sensitive INTEGER NOT NULL DEFAULT 0,
    vault_file TEXT,                 -- encrypted original (personal docs only)
    session_id TEXT,                 -- NULL = global admin doc; non-NULL = isolated to one user session
    active INTEGER NOT NULL DEFAULT 1, -- 1 = active; 0 = deactivated after user session ended
    doc_number TEXT,                 -- Số, ký hiệu văn bản (e.g. '712/QĐ-ĐHKTQD')
    issued_date TEXT,                -- Ngày ban hành (YYYY-MM-DD)
    effective_date TEXT,             -- Ngày có hiệu lực (YYYY-MM-DD)
    audience TEXT,                   -- Đối tượng và phạm vi áp dụng
    cohort_from INTEGER,             -- Khóa bắt đầu áp dụng (e.g. 54 cho K54)
    cohort_to INTEGER,               -- Khóa kết thúc áp dụng (e.g. 60 cho K60; 99 cho 'trở đi')
    validity_status TEXT NOT NULL DEFAULT 'active', -- 'active' | 'cohort_bound' | 'amended' | 'superseded'
    relation_type TEXT,              -- 'replaces' | 'replaced_by' | 'amends' | 'amended_by'
    related_doc TEXT,                -- Văn bản liên quan (sửa đổi/bổ sung/thay thế)
    created_at REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS chunks (
    id INTEGER PRIMARY KEY,
    doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page INTEGER NOT NULL,
    text TEXT NOT NULL,              -- PII-redacted for sensitive docs
    topic TEXT,                      -- nearest heading, e.g. "Điều 18. Công nhận tốt nghiệp"
    text_ascii TEXT                  -- diacritic-free Vietnamese text for accent-insensitive FTS5
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, content='chunks', content_rowid='id',
    tokenize='porter unicode61');
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;
CREATE TABLE IF NOT EXISTS chunk_embeddings (
    chunk_id INTEGER PRIMARY KEY REFERENCES chunks(id) ON DELETE CASCADE,
    model TEXT NOT NULL,
    dim INTEGER NOT NULL,
    vec BLOB NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_chunk_embeddings_model ON chunk_embeddings(model);
CREATE TABLE IF NOT EXISTS facts (
    id INTEGER PRIMARY KEY,
    doc_id INTEGER NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    page INTEGER NOT NULL,
    attribute TEXT NOT NULL,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS traces (
    trace_id TEXT PRIMARY KEY,
    ts REAL NOT NULL,
    question TEXT NOT NULL,          -- PII-redacted
    path TEXT NOT NULL,
    intent TEXT NOT NULL,
    confidence REAL NOT NULL,
    latency_ms REAL NOT NULL,
    llm_calls INTEGER NOT NULL,
    llm_tokens INTEGER NOT NULL,
    steps TEXT NOT NULL,             -- JSON list of {name, detail, ms}, PII-redacted
    answer TEXT NOT NULL DEFAULT '',
    grounding_score REAL,
    is_idk INTEGER NOT NULL DEFAULT 0,
    g2_trimmed INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    trace_id TEXT NOT NULL,
    session_id TEXT NOT NULL DEFAULT '',
    rating INTEGER NOT NULL,         -- +1 (thumbs up) | -1 (thumbs down)
    comment TEXT NOT NULL DEFAULT '',
    question TEXT NOT NULL DEFAULT '',
    answer TEXT NOT NULL DEFAULT '',
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_feedback_trace ON feedback(trace_id);
CREATE TABLE IF NOT EXISTS audit (
    id INTEGER PRIMARY KEY,
    ts REAL NOT NULL,
    action TEXT NOT NULL,
    detail TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS memory_turns (
    id INTEGER PRIMARY KEY,
    session_id TEXT NOT NULL,
    ts REAL NOT NULL,
    question TEXT NOT NULL,
    resolved_question TEXT NOT NULL,
    answer TEXT NOT NULL,
    intent TEXT NOT NULL,
    path TEXT NOT NULL,
    citations TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_memory_session ON memory_turns(session_id, id);
"""

_ASCII_FTS_SCHEMA = """
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts_ascii USING fts5(text_ascii, content='chunks', content_rowid='id',
    tokenize='porter unicode61');
CREATE TRIGGER IF NOT EXISTS chunks_ascii_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts_ascii(rowid, text_ascii) VALUES (new.id, COALESCE(new.text_ascii, new.text));
END;
CREATE TRIGGER IF NOT EXISTS chunks_ascii_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts_ascii(chunks_fts_ascii, rowid, text_ascii)
    VALUES ('delete', old.id, COALESCE(old.text_ascii, old.text));
END;
"""

_WORD = re.compile(r"\w+")
_VI_DIACRITIC_RE = re.compile(
    r"[àáạảãâầấậẩẫăằắặẳẵèéẹẻẽêềếệểễìíịỉĩòóọỏõôồốộổỗơờớợởỡùúụủũưừứựửữỳýỵỷỹđ]",
    re.IGNORECASE,
)
_CONTINUATION_START_RE = re.compile(
    r"^(?:[a-zđ]\)|[-*•+]|\(\d+\)|\d+\.\s|TT:\s*\d+|STT:\s*\d+)",
    re.IGNORECASE,
)
_INTRA_DOC_XREF_RE = re.compile(
    r"(?:khoản\s+(\d+)\s+)?Điều\s+(\d+)\s+của\s+(?:Quy\s+chế|Quy\s+định)\s+này",
    re.IGNORECASE,
)
STOPWORDS = frozenset({
    "a", "an", "the", "of", "to", "in", "on", "for", "and", "or", "is", "are", "was", "were", "be",
    "been", "my", "me", "i", "you", "your", "what", "which", "who", "whom", "when", "where", "why",
    "how", "does", "do", "did", "from", "with", "by", "as", "at", "it", "its", "this", "that", "these",
    "those", "can", "could", "should", "would", "please", "tell", "give", "show", "about", "explain",
    "describe",
    "là", "của", "và", "có", "các", "những", "một", "cho", "được", "trong", "khi",
    "nào", "gì", "thế", "bao", "nhiêu", "không", "tôi", "bạn", "thì",
    "em", "mình", "tớ", "muốn", "biết", "vậy", "nhỉ", "nhé", "ơi", "ạ", "còn", "sao",
    "huhu", "hic", "dạ", "vâng",
})


def strip_accents(text: str) -> str:
    """Fold Vietnamese diacritics (`đ`→`d`, combining marks removed) for accent-insensitive search."""
    text = text.replace("đ", "d").replace("Đ", "D")
    return "".join(ch for ch in unicodedata.normalize("NFKD", text) if not unicodedata.combining(ch))


def has_vietnamese_diacritics(text: str) -> bool:
    """True when `text` contains at least one Vietnamese diacritical character."""
    return bool(_VI_DIACRITIC_RE.search(text))


# Unambiguously unaccented Vietnamese words (never valid tone-level Vietnamese words without diacritics,
# and not English words). Used to detect mixed/half-accented student queries such as "điều kien hoc bong"
# or "bi tai nan không di thi duoc".
_UNACCENTED_VI_MARKERS = frozenset({
    "khong", "duoc", "dieu", "kien", "nghiep", "xep", "loai", "diem", "luyen",
    "hoc", "bong", "khuyen", "khich", "truong", "nhieu", "phai", "luu", "nghi",
    "hoan", "chuyen", "nganh", "quyet", "dinh", "tot", "gioi", "xuat", "ngoai",
    "ngu", "quoc", "tuc", "huong", "toan", "lieu", "vien", "tich", "luy", "muon",
    "biet", "muc", "khoan", "luat", "thuoc", "thang", "tuan", "giang", "thuc",
    "hanh", "luan", "chinh", "tuong", "duong", "hieu", "hoac", "nhung", "duoi",
    "tren", "truoc", "nhap", "tuyen", "vuot", "buoc", "mien", "giam", "thoi",
    "giay", "benh", "quyen", "thieu", "chuong", "khac", "nhat",
})


def is_diacritic_sparse(text: str) -> bool:
    """True when `text` lacks Vietnamese diacritics or mixes accented and unaccented Vietnamese words."""
    if not has_vietnamese_diacritics(text):
        return True
    words = [w.lower() for w in _WORD.findall(text)]
    return any(w in _UNACCENTED_VI_MARKERS for w in words)


STOPWORDS_ASCII = frozenset(strip_accents(w) for w in STOPWORDS)


def tokens(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text)]


def content_tokens(text: str) -> list[str]:
    toks = [w for w in tokens(text) if w not in STOPWORDS and len(w) > 1]
    # Giữ lại chữ cái điểm viết hoa đứng riêng (ví dụ "điểm A", "loại B")
    for m in re.finditer(r"(?<!\w)[A-F](?!\w)", text):
        toks.append(m.group(0).lower())
    return toks


def content_tokens_ascii(text: str) -> list[str]:
    asc = strip_accents(text)
    toks = [w for w in tokens(asc) if w not in STOPWORDS_ASCII and len(w) > 1]
    for m in re.finditer(r"(?<!\w)[A-F](?!\w)", asc):
        toks.append(m.group(0).lower())
    return toks


class Database:
    def __init__(
        self,
        path: Path | str,
        *,
        hybrid_search: str = "auto",
        embed_model: str = DEFAULT_EMBED_MODEL,
        embedder: Callable[[Sequence[str], bool], Sequence[Sequence[float]]] | None = None,
        reranker_mode: str = "auto",
        rerank_model: str = DEFAULT_RERANK_MODEL,
        reranker: Callable[[str, Sequence[str]], Sequence[float]] | None = None,
    ):
        self.path = str(path)
        self._is_memory = self.path == ":memory:"
        if not self._is_memory:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._write_lock = threading.RLock()
        self._conn_lock = threading.Lock()
        self._local = threading.local()
        # Track (weakref to owning Thread, sqlite3.Connection) so dead ephemeral threads' connections are reaped.
        self._all_conns: dict[int, tuple[weakref.ref[threading.Thread] | None, sqlite3.Connection]] = {}
        self._mem_conn: sqlite3.Connection | None = None
        self._kg_schema_ready = False

        init_conn = self._open_connection()
        if self._is_memory:
            self._mem_conn = init_conn
        else:
            self._local.conn = init_conn
        with self._write_lock:
            init_conn.executescript(SCHEMA)
            self._migrate()
        self.hybrid_search = (hybrid_search or "auto").strip().lower()
        self.vector_index = VectorIndex(self, model=embed_model, embedder=embedder)
        self.reranker_mode = (reranker_mode or "auto").strip().lower()
        self.reranker = CrossEncoderReranker(model=rerank_model, scorer=reranker)

    def _reap_dead_connections_locked(self) -> list[sqlite3.Connection]:
        """Collect connections belonging to threads that have already exited (must hold `_conn_lock`)."""
        dead_conns: list[sqlite3.Connection] = []
        dead_keys: list[int] = []
        for tid, (tref, conn) in self._all_conns.items():
            if tref is None:
                continue
            thr = tref()
            if thr is None or not thr.is_alive():
                dead_keys.append(tid)
                dead_conns.append(conn)
        for tid in dead_keys:
            self._all_conns.pop(tid, None)
        return dead_conns

    def _open_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.path, check_same_thread=False, timeout=15.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA busy_timeout = 5000")
        if not self._is_memory:
            conn.execute("PRAGMA journal_mode = WAL")
            conn.execute("PRAGMA synchronous = NORMAL")
        cur_thread = threading.current_thread()
        tid = cur_thread.ident or id(cur_thread)
        tref: weakref.ref[threading.Thread] | None = None if self._is_memory else weakref.ref(cur_thread)
        dead_conns: list[sqlite3.Connection] = []
        with self._conn_lock:
            dead_conns = self._reap_dead_connections_locked()
            prev = self._all_conns.get(tid)
            if prev is not None and prev[1] is not conn and not self._is_memory:
                dead_conns.append(prev[1])
            self._all_conns[tid] = (tref, conn)
        for old in dead_conns:
            try:
                old.close()
            except Exception:
                pass
        return conn

    def close_thread_conn(self) -> None:
        """Close and unregister the current thread's SQLite connection (prevents FD/RAM leaks in short-lived threads)."""
        if self._is_memory:
            return
        conn = getattr(self._local, "conn", None)
        if conn is not None:
            self._local.conn = None
        cur_thread = threading.current_thread()
        tid = cur_thread.ident or id(cur_thread)
        with self._conn_lock:
            entry = self._all_conns.pop(tid, None)
            if conn is None and entry is not None:
                conn = entry[1]
        if conn is not None:
            try:
                conn.close()
            except Exception:
                pass

    def active_connection_count(self) -> int:
        """Return count of currently tracked live SQLite connections (reaping exited threads first)."""
        with self._conn_lock:
            dead = self._reap_dead_connections_locked()
            count = len(self._all_conns)
        for old in dead:
            try:
                old.close()
            except Exception:
                pass
        return count

    @property
    def conn(self) -> sqlite3.Connection:
        """Per-thread SQLite connection (WAL mode allows concurrent reads without blocking on LLM calls)."""
        if self._is_memory:
            assert self._mem_conn is not None
            return self._mem_conn
        c = getattr(self._local, "conn", None)
        if c is None:
            c = self._open_connection()
            self._local.conn = c
        return c

    def close(self) -> None:
        """Close all thread-local SQLite connections cleanly (important on Windows to avoid WinError 32)."""
        with self._conn_lock:
            conns = [c for _, c in self._all_conns.values()]
            self._all_conns.clear()
        self._local = threading.local()
        self._mem_conn = None
        for c in conns:
            try:
                c.close()
            except Exception:
                pass

    def _migrate(self) -> None:
        """Add columns/indexes introduced after a database was created (older `.quycheneu` libraries)."""
        migrations = [
            ("documents", "semester", "INTEGER"),
            ("documents", "session_id", "TEXT"),
            ("documents", "active", "INTEGER NOT NULL DEFAULT 1"),
            ("documents", "doc_number", "TEXT"),
            ("documents", "issued_date", "TEXT"),
            ("documents", "effective_date", "TEXT"),
            ("documents", "audience", "TEXT"),
            ("documents", "cohort_from", "INTEGER"),
            ("documents", "cohort_to", "INTEGER"),
            ("documents", "validity_status", "TEXT NOT NULL DEFAULT 'active'"),
            ("documents", "relation_type", "TEXT"),
            ("documents", "related_doc", "TEXT"),
            ("chunks", "topic", "TEXT"),
            ("chunks", "text_ascii", "TEXT"),
            ("traces", "answer", "TEXT NOT NULL DEFAULT ''"),
            ("traces", "grounding_score", "REAL"),
            ("traces", "is_idk", "INTEGER NOT NULL DEFAULT 0"),
            ("traces", "g2_trimmed", "INTEGER NOT NULL DEFAULT 0"),
        ]
        for table, column, decl in migrations:
            cols = {r["name"] for r in self.conn.execute(f"PRAGMA table_info({table})")}
            if column not in cols:
                self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")

        # Ensure query/join/sort indexes exist on both new and pre-existing databases.
        for idx_sql in (
            "CREATE INDEX IF NOT EXISTS idx_chunks_doc_id ON chunks(doc_id, id)",
            "CREATE INDEX IF NOT EXISTS idx_chunks_doc_page ON chunks(doc_id, page)",
            "CREATE INDEX IF NOT EXISTS idx_facts_doc_id ON facts(doc_id)",
            "CREATE INDEX IF NOT EXISTS idx_documents_active_scope ON documents(active, kind, session_id)",
            "CREATE INDEX IF NOT EXISTS idx_documents_doc_number ON documents(doc_number)",
            "CREATE INDEX IF NOT EXISTS idx_traces_ts ON traces(ts DESC)",
            "CREATE INDEX IF NOT EXISTS idx_traces_path_ts ON traces(path, ts DESC)",
            "CREATE INDEX IF NOT EXISTS idx_audit_action_id ON audit(action, id DESC)",
        ):
            self.conn.execute(idx_sql)

        # Ensure diacritic-free FTS5 index exists and backfill any pre-existing rows cleanly.
        missing_ascii = self.conn.execute(
            "SELECT id, text FROM chunks WHERE text_ascii IS NULL"
        ).fetchall()
        if missing_ascii:
            self.conn.executemany(
                "UPDATE chunks SET text_ascii = ? WHERE id = ?",
                [(strip_accents(r["text"]), r["id"]) for r in missing_ascii],
            )
        has_ascii_fts = bool(
            self.conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='chunks_fts_ascii'"
            ).fetchone()
        )
        self.conn.executescript(_ASCII_FTS_SCHEMA)
        if not has_ascii_fts or missing_ascii:
            self.conn.execute("INSERT INTO chunks_fts_ascii(chunks_fts_ascii) VALUES ('rebuild')")

        # Backfill version metadata for existing documents if not populated yet
        unversioned = self.conn.execute(
            "SELECT id, title FROM documents WHERE doc_number IS NULL AND kind = 'library'"
        ).fetchall()
        if unversioned:
            from quycheneu.versioning import extract_version_metadata

            for r in unversioned:
                vm = extract_version_metadata(r["title"])
                self.conn.execute(
                    "UPDATE documents SET doc_number = ?, issued_date = ?, effective_date = ?, audience = ?, "
                    "cohort_from = ?, cohort_to = ?, validity_status = ?, relation_type = ?, related_doc = ? "
                    "WHERE id = ?",
                    (vm.doc_number, vm.issued_date, vm.effective_date, vm.audience,
                     vm.cohort_from, vm.cohort_to, vm.validity_status, vm.relation_type, vm.related_doc, r["id"]),
                )
        self._correct_known_version_metadata()
        self.conn.commit()

    # ---- documents -------------------------------------------------------------------
    def _correct_known_version_metadata(self) -> None:
        """Replace legacy catalogue defaults on existing indexes, preserving admin overrides."""
        from quycheneu.versioning import QD_712_FIRST_COHORT, load_version_overrides

        overrides = load_version_overrides()
        legacy = (
            ("712/QĐ-ĐHKTQD", "cohort_from = 63 AND cohort_to = 99",
             "cohort_from = ?", (QD_712_FIRST_COHORT,)),
            ("1211/ĐHKTQD-QLĐT", "cohort_from = 63 AND cohort_to = 99 "
             "AND relation_type = 'amends' AND related_doc = '712/QĐ-ĐHKTQD'",
             "cohort_from = NULL, cohort_to = NULL, relation_type = '', related_doc = ''", ()),
            ("320/QĐ-ĐHKTQD", "validity_status = 'amended' "
             "AND relation_type = 'amended_by' AND related_doc = '1326/QĐ-ĐHKTQD'",
             "validity_status = 'active', relation_type = '', related_doc = ''", ()),
            ("317/QĐ-ĐHKTQD", "validity_status = 'active' AND COALESCE(relation_type, '') = '' "
             "AND COALESCE(related_doc, '') = ''",
             "validity_status = 'superseded', relation_type = 'replaced_by', related_doc = '712/QĐ-ĐHKTQD'", ()),
        )
        for number, old_values, new_values, params in legacy:
            for row in self.conn.execute(
                f"SELECT id, title FROM documents WHERE kind = 'library' AND doc_number = ? AND {old_values}",
                (number,),
            ).fetchall():
                if row["title"] not in overrides:
                    self.conn.execute(f"UPDATE documents SET {new_values} WHERE id = ?", (*params, row["id"]))

    def find_by_hash(self, sha256: str, *, session_id: str | None = None) -> int | None:
        row = self.conn.execute(
            "SELECT id FROM documents WHERE sha256 = ? AND active = 1 AND (session_id IS NULL OR session_id = ?)",
            (sha256, session_id or ""),
        ).fetchone()
        return row["id"] if row else None

    def add_document(self, *, title: str, path: str, sha256: str, kind: str, doc_type: str,
                     course: str | None, sensitive: bool, vault_file: str | None,
                     semester: int | None = None, session_id: str | None = None,
                     doc_number: str = "", issued_date: str = "", effective_date: str = "",
                     audience: str = "", cohort_from: int | None = None, cohort_to: int | None = None,
                     validity_status: str = "active", relation_type: str = "",
                     related_doc: str = "") -> int:
        if not doc_number and kind == "library":
            from quycheneu.versioning import extract_version_metadata

            vm = extract_version_metadata(title)
            doc_number = vm.doc_number
            issued_date = issued_date or vm.issued_date
            effective_date = effective_date or vm.effective_date
            audience = audience or vm.audience
            cohort_from = cohort_from if cohort_from is not None else vm.cohort_from
            cohort_to = cohort_to if cohort_to is not None else vm.cohort_to
            validity_status = vm.validity_status
            relation_type = relation_type or vm.relation_type
            related_doc = related_doc or vm.related_doc
        with self._write_lock:
            cur = self.conn.execute(
                "INSERT INTO documents (title, path, sha256, kind, doc_type, course, semester, sensitive, "
                "vault_file, session_id, active, doc_number, issued_date, effective_date, audience, "
                "cohort_from, cohort_to, validity_status, relation_type, related_doc, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (title, path, sha256, kind, doc_type, course, semester, int(sensitive),
                 vault_file, session_id if kind == "personal" else None,
                 doc_number, issued_date, effective_date, audience or "Đại học chính quy",
                 cohort_from, cohort_to, validity_status, relation_type, related_doc, time.time()),
            )
            self.conn.commit()
            return int(cur.lastrowid)

    def list_documents(self, *, session_id: str | None = None,
                       include_inactive: bool = False) -> list[sqlite3.Row]:
        if include_inactive:
            return self.conn.execute("SELECT * FROM documents ORDER BY id").fetchall()
        return self.conn.execute(
            "SELECT * FROM documents WHERE active = 1 AND (session_id IS NULL OR session_id = ?) ORDER BY id",
            (session_id or "",),
        ).fetchall()

    def deactivate_session_documents(self, session_id: str, vault=None) -> int:
        """Deactivate all personal documents uploaded during `session_id` and purge their indexed chunks/facts."""
        if not session_id:
            return 0
        with self._write_lock:
            rows = self.conn.execute(
                "SELECT id, title, vault_file FROM documents WHERE session_id = ? AND kind = 'personal' AND active = 1",
                (session_id,),
            ).fetchall()
            if not rows:
                return 0
            for r in rows:
                doc_id = r["id"]
                self.conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
                self.conn.execute("DELETE FROM facts WHERE doc_id = ?", (doc_id,))
                if vault is not None and r["vault_file"]:
                    try:
                        (vault.dir / r["vault_file"]).unlink(missing_ok=True)
                    except Exception:
                        pass
                self.conn.execute(
                    "UPDATE documents SET active = 0, vault_file = NULL, sha256 = sha256 || '#inactive#' || id WHERE id = ?",
                    (doc_id,),
                )
            self.conn.commit()
        self.audit("session_end", f"deactivated {len(rows)} personal document(s) for session={session_id}")
        return len(rows)

    def get_document(self, doc_id: int) -> sqlite3.Row | None:
        return self.conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()

    def delete_document(self, doc_id: int) -> None:
        with self._write_lock:
            self.conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
            self.conn.commit()

    def update_document_metadata(
        self,
        doc_id: int,
        *,
        doc_number: str = "",
        issued_date: str = "",
        effective_date: str = "",
        audience: str = "Đại học chính quy",
        cohort_from: int | None = None,
        cohort_to: int | None = None,
        validity_status: str = "active",
        relation_type: str = "",
        related_doc: str = "",
    ) -> None:
        with self._write_lock:
            self.conn.execute(
                "UPDATE documents SET doc_number = ?, issued_date = ?, effective_date = ?, audience = ?, "
                "cohort_from = ?, cohort_to = ?, validity_status = ?, relation_type = ?, related_doc = ? "
                "WHERE id = ?",
                (doc_number, issued_date, effective_date, audience,
                 cohort_from, cohort_to, validity_status, relation_type, related_doc, doc_id),
            )
            self.conn.commit()

    # ---- chunks + search -------------------------------------------------------------
    def add_chunks(self, doc_id: int, chunks: list[tuple]) -> None:
        """chunks: (page, text) or (page, text, topic)."""
        with self._write_lock:
            self.conn.executemany(
                "INSERT INTO chunks (doc_id, page, text, topic, text_ascii) VALUES (?, ?, ?, ?, ?)",
                [(doc_id, c[0], c[1], c[2] if len(c) > 2 else None, strip_accents(c[1])) for c in chunks],
            )
            self.conn.commit()

    def build_vector_index(self, *, batch_size: int = 32, session_id: str | None = None) -> int:
        """Encode missing active chunks into `chunk_embeddings` for Hybrid Search."""
        return self.vector_index.ensure_indexed(batch_size=batch_size, session_id=session_id)

    def _should_use_vectors(self) -> bool:
        if self.hybrid_search in ("off", "0", "false", "no"):
            return False
        if not self.vector_index.is_available():
            return False
        if self.hybrid_search in ("on", "1", "true", "yes"):
            self.vector_index.ensure_indexed()
            return self.vector_index.indexed_count() > 0
        # "auto": activate zero-overhead whenever an injected embedder is present or vectors are built
        if self.vector_index._embedder is not None:
            self.vector_index.ensure_indexed()
            return self.vector_index.indexed_count() > 0
        return self.vector_index.indexed_count() > 0

    def _should_use_reranker(self) -> bool:
        if self.reranker_mode in ("off", "0", "false", "no"):
            return False
        if not self.reranker.is_available():
            return False
        if self.reranker_mode in ("on", "1", "true", "yes") or self.reranker._scorer is not None:
            return True
        # "auto": activate automatically whenever dense vectors are built/active (real ML mode)
        return self._should_use_vectors()

    def _prepend_parent_article_context(self, r: sqlite3.Row, body_text: str) -> str:
        """Attach concise parent-article heading & colon lead-in when `r` is a mid-article child chunk.

        Preserves legal document hierarchy (Điều → Khoản → Điểm) even when a sub-clause chunk
        (e.g. `c) Bị ốm, thai sản...` or `đ) Trình độ năm thứ năm...`) is retrieved without its parent chunk.
        """
        topic = (r["topic"] or "").strip()
        if not topic or not topic.startswith("Điều "):
            return body_text
        stripped = body_text.lstrip()
        if not stripped or stripped.startswith("Điều "):
            return body_text
        prefix_lines: list[str] = []
        if topic.lower() not in stripped[:220].lower():
            prefix_lines.append(topic)
        # If child chunk begins with a list marker (a), b), c), đ), -), pull the parent colon lead-in if short.
        if re.match(r"^(?:[a-zđ]\)|\-|\•)\s+", stripped, re.IGNORECASE):
            first_row = self.conn.execute(
                "SELECT id, text FROM chunks WHERE doc_id = ? AND topic = ? ORDER BY id LIMIT 1",
                (r["doc_id"], topic),
            ).fetchone()
            if first_row is not None and int(first_row["id"]) != int(r["id"]):
                p_lines = [ln.strip() for ln in (first_row["text"] or "").splitlines() if ln.strip()]
                lead_in = next((ln for ln in reversed(p_lines) if ln.endswith(":")), "")
                if lead_in and len(lead_in) <= 240 and lead_in.lower() not in stripped[:280].lower():
                    prefix_lines.append(lead_in)
        if not prefix_lines:
            return body_text
        return "\n".join(prefix_lines) + "\n" + body_text

    def _expand_continuation_text(self, r: sqlite3.Row, *, max_total_chars: int = 1450) -> tuple[str, int | None]:
        """Expand chunk `r` with its adjacent chunk when `r` ends on a colon/semicolon lead-in,
        or when the immediately following same-page chunk is a short orphan effective-date clause
        (e.g., 'Điều 2. Quyết định này có hiệu lực kể từ ngày ...').
        """
        base_text = r["text"].rstrip()
        if not base_text:
            return r["text"], None
        ends_colon = base_text.endswith(":")
        ends_semi = base_text.endswith(";")

        nxt = self.conn.execute(
            "SELECT id, page, text, topic FROM chunks WHERE doc_id = ? AND id > ? AND page <= ? ORDER BY id LIMIT 1",
            (r["doc_id"], r["id"], r["page"] + 1),
        ).fetchone()
        if nxt is None:
            return r["text"], None

        nxt_text = nxt["text"].strip()
        if not nxt_text:
            return r["text"], None

        is_orphan_effective_clause = (
            nxt["page"] == r["page"]
            and len(nxt_text) <= 220
            and "hiệu lực" in nxt_text.lower()
            and len(base_text) + len(nxt_text) + 2 <= max_total_chars
        )
        same_provision = (
            (nxt["page"] == r["page"] and nxt["topic"] == r["topic"])
            or (nxt["page"] == r["page"] + 1 and bool(r["topic"]) and nxt["topic"] == r["topic"])
        )
        if not (is_orphan_effective_clause or (same_provision and (ends_colon or ends_semi))):
            return r["text"], None

        # Strip duplicated overlap lead-in paragraph if chunker carried it into `nxt`
        base_lines = [ln.strip() for ln in base_text.splitlines() if ln.strip()]
        nxt_paras = [p.strip() for p in re.split(r"\n\s*\n", nxt_text) if p.strip()]
        while nxt_paras and base_lines and nxt_paras[0] in base_lines[-3:]:
            nxt_paras.pop(0)
        if not nxt_paras:
            return r["text"], None

        tail_body = "\n\n".join(nxt_paras)
        # For `;` endings, merge only if the adjacent chunk continues an enumeration/clause list
        if ends_semi and not ends_colon and not _CONTINUATION_START_RE.match(tail_body):
            return r["text"], None

        budget = max_total_chars - len(base_text) - 2
        if budget < 80:
            return r["text"], None
        entire_continuation = len(tail_body) <= budget
        if not entire_continuation:
            # Trim cleanly on paragraph or sentence boundary
            kept_p: list[str] = []
            used = 0
            for p in nxt_paras:
                if used + len(p) + (2 if kept_p else 0) > budget:
                    break
                kept_p.append(p)
                used += len(p) + (2 if len(kept_p) > 1 else 0)
            if kept_p:
                tail_body = "\n\n".join(kept_p)
            else:
                cut = max(tail_body.rfind(". ", 0, budget), tail_body.rfind("; ", 0, budget), tail_body.rfind(" ", 0, budget))
                tail_body = tail_body[: cut + 1 if cut > 40 else budget].strip()
        if not tail_body:
            return r["text"], None
        # The remainder of a clipped continuation still needs its own hit and citation.
        return f"{base_text}\n\n{tail_body}", int(nxt["id"]) if entire_continuation else None

    def has_personal_docs(self, session_id: str | None = None) -> bool:
        """Fast O(1) check whether any active personal document exists for `session_id`."""
        row = self.conn.execute(
            "SELECT 1 FROM documents WHERE active = 1 AND kind = 'personal' "
            "AND (session_id IS NULL OR session_id = ?) LIMIT 1",
            (session_id or "",),
        ).fetchone()
        return row is not None

    @staticmethod
    def _focus_long_fts_query(query: str) -> str:
        """For long multi-sentence student posts (>= 32 words), strip social greetings/closings
        and focus FTS terms on the topic opener + interrogative/core sentences so BM25 doesn't
        get diluted by 100+ background filler words (0 extra LLM calls, < 0.5 ms).
        """
        words = tokens(query)
        if len(words) < 32:
            return query
        cleaned = re.sub(
            r"(?i)^\s*(?:(?:em|mình|tôi)?\s*(?:xin\s+)?(?:chào|hi|hello)\s+(?:thầy|cô|các\s+bạn|các\s+anh\s+chị|mọi\s+người)[^.!?\n]*[.!?\n]?\s*)+",
            "",
            query,
        )
        cleaned = re.sub(
            r"(?i)(?:rất\s+mong\s+nhận\s+được[^.!?\n]*|mong\s+thầy\s+cô[^.!?\n]*|em\s+cảm\s+ơn[^.!?\n]*|"
            r"cảm\s+ơn\s+(?:thầy|cô|anh|chị|mọi\s+người|các\s+bạn)[^.!?\n]*|đã\s+chia\s+sẻ\s+bài\s+viết|"
            r"\(\s*như\s+ảnh[^)]*\)|như\s+ảnh(?:\s+ạ)?|anh/chị/bạn\s+nào\s+từng\s+rơi\s+vào[^.!?\n]*)[.!?\n]*",
            " ",
            cleaned,
        )
        cleaned = re.sub(r"\s+", " ", cleaned).strip() or query
        if len(tokens(cleaned)) <= 45:
            return cleaned
        # Split into sentences and keep the topic-setting opener + question/core sentences
        sents = [s.strip() for s in re.split(r"(?<=[.?!])\s+|\n+", cleaned) if len(s.strip()) >= 8]
        if len(sents) <= 2:
            return cleaned
        q_cue = re.compile(
            r"\?|\b(?:hỏi|thắc mắc|liên hệ|vi phạm|cảnh cáo|gia hạn|thủ tục|điều kiện|tối thiểu|tối đa|"
            r"chuyển điểm|chuyển ngành|bảo lưu|nghỉ học|tiếp tục học|trở lại học|tốt nghiệp|chuẩn đầu ra|"
            r"chứng chỉ|lệ phí|học phí|mở lớp|hết hạn|còn hiệu lực|có được|được không|phải làm|như thế nào|"
            r"bao lâu|bao nhiêu|ở đâu|ai|thầy cô nào)\b",
            re.IGNORECASE,
        )
        picked: list[str] = []
        for idx, s in enumerate(sents):
            if idx == 0 or q_cue.search(s):
                picked.append(s)
        return " ".join(picked) if picked else cleaned

    def search(self, query: str, k: int = 5, *, course: str | None = None, kind: str | None = None,
               doc_title: str | None = None, doc_number: str | None = None, semester: int | None = None,
               topic: str | None = None, session_id: str | None = None,
               cohort: int | None = None, cohort_scoped: bool = False) -> list[Chunk]:
        """Hybrid search (Accented FTS5 + Diacritic-Free FTS5 + Dense Multilingual Vectors via RRF)
        with metadata filters, session isolation, version/cohort prioritization, and continuation expansion.

        With ``cohort_scoped``, only search regulations that explicitly cover the requested cohort.
        """
        from quycheneu.decision.text import normalize_student_query
        from quycheneu.versioning import detect_cohorts, detect_explicit_doc_or_year

        query = normalize_student_query(query)
        has_diac = not is_diacritic_sparse(query)
        fts_query = self._focus_long_fts_query(query)
        terms = content_tokens(fts_query)
        terms_ascii = content_tokens_ascii(fts_query)
        if not terms and not terms_ascii:
            terms = content_tokens(query)
            terms_ascii = content_tokens_ascii(query)
        if not terms and not terms_ascii:
            return []
        cohorts = [cohort] if cohort is not None else detect_cohorts(query)
        target_cohort = cohorts[0] if len(cohorts) == 1 else None
        detected_doc, explicit_year = detect_explicit_doc_or_year(query)
        explicit_doc = doc_number or detected_doc

        def matches_document(number: str, stored: str | None) -> bool:
            return bool(stored and re.match(rf"\s*{re.escape(number)}(?:/|\s|$)", stored))

        # When filtering by a specific cohort, strip cohort tokens ('k60', 'k66') from FTS terms so they don't
        # dilute BM25 ranking inside the regulation text (which doesn't repeat 'K60'/'K66' in every article).
        if target_cohort is not None:
            stripped = [t for t in terms if not re.fullmatch(r"k?\d{2}", t) and t != "khóa"]
            if stripped:
                terms = stripped
            stripped_asc = [t for t in terms_ascii if not re.fullmatch(r"k?\d{2}", t) and t != "khoa"]
            if stripped_asc:
                terms_ascii = stripped_asc

        parts = [f'"{t}"' for t in dict.fromkeys(terms)]
        parts_ascii = [f'"{t}"' for t in dict.fromkeys(terms_ascii)]
        # Vietnamese words are made of several syllables ("tín chỉ", "học phần"): adjacent syllable pairs
        # are added as phrase terms so that BM25 prefers chunks that contain the whole word/phrase.
        words = tokens(fts_query)
        for a, b in zip(words, words[1:]):
            if len(a) > 1 and len(b) > 1 and a not in STOPWORDS and b not in STOPWORDS:
                parts.append(f'"{a} {b}"')
        words_asc = tokens(strip_accents(fts_query))
        for a, b in zip(words_asc, words_asc[1:]):
            if len(a) > 1 and len(b) > 1 and a not in STOPWORDS_ASCII and b not in STOPWORDS_ASCII:
                parts_ascii.append(f'"{a} {b}"')

        # Vietnamese academic synonym expansion (bridges informal student phrasing <-> formal regulation wording)
        q_lower = query.lower()
        q_ascii_lower = strip_accents(q_lower)
        synonym_rules: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
            (("xếp loại tốt nghiệp", "bằng giỏi", "bằng xuất sắc", "bằng khá", "bằng trung bình", "loại bằng"),
             ('"hạng tốt nghiệp"', '"xếp loại tốt nghiệp"', '"điểm trung bình"', '"xuất sắc"')),
            (("điều kiện tốt nghiệp", "điều kiện xét tốt nghiệp", "điều kiện công nhận tốt nghiệp",
              "điều kiện để tốt nghiệp", "điều kiện ra trường", "cần gì để tốt nghiệp", "làm gì để tốt nghiệp"),
             ('"được xét và công nhận tốt nghiệp"', '"đủ các điều kiện sau"', '"tích lũy đủ học phần"',
              '"chuẩn đầu ra ngoại ngữ"', '"giáo dục quốc phòng"')),
            (("giảm đi một mức", "giảm một mức", "hạ bằng", "tụt bằng", "hạ bậc", "hạ hạng"),
             ('"giảm đi một mức"', '"xếp loại tốt nghiệp"', '"học lại"', '"vượt quá 5%"', '"cảnh cáo"')),
            (("rèn luyện", "đrl"),
             ('"phân loại kết quả rèn luyện"', '"kết quả rèn luyện"', '"điểm rèn luyện"', '"loại xuất sắc"')),
            (("rớt môn", "trượt môn", "nợ môn", "tạch môn", "thi lại"),
             ('"điểm f"', '"không đạt"', '"học lại"', '"cải thiện điểm"')),
            (("đuổi học", "bị đuổi", "cảnh cáo học tập", "cảnh báo học vụ"),
             ('"buộc thôi học"', '"cảnh báo kết quả học tập"', '"cảnh báo học tập"')),
            (("buộc thôi học", "đuổi học", "cảnh báo học tập"),
             ('"bị buộc thôi học nếu"', '"xử lý kết quả học tập"', '"số lần cảnh báo học tập"')),
            (("hsa", "apt", "tsa", "đánh giá năng lực", "đánh giá tư duy"),
             ('"điều kiện nhận hồ sơ"', '"phương thức xét tuyển kết hợp"')),
            (("song bằng", "song ngành", "2 bằng", "hai bằng", "ngành 2", "ngành thứ 2", "ngành thứ hai",
              "2 ngành", "hai ngành", "học 2 ngành", "học hai ngành", "chương trình thứ 2",
              "văn bằng 2", "văn bằng thứ hai", "bằng thứ 2"),
             ('"học cùng lúc hai chương trình"', '"chương trình thứ hai"', '"văn bằng 2"')),
            (("nghỉ tạm", "tạm nghỉ", "tạm dừng học", "bảo lưu",
              "nghỉ 1 năm", "nghỉ một năm", "nghỉ 1 kỳ", "nghỉ một kỳ", "nghỉ học 1", "nghỉ học một", "xin nghỉ dài"),
             ('"nghỉ học tạm thời"', '"tạm dừng học tập theo yêu cầu"', '"bảo lưu kết quả đã học"',
              '"từ 01 học kỳ chính trở lên"', '"bảo lưu kết quả"')),
            (("đẻ con", "đi đẻ", "sinh con", "mang thai", "có bầu", "bầu bí", "thai sản", "nghỉ đẻ", "nghỉ sinh"),
             ('"bị ốm, thai sản hoặc tai nạn"', '"thai sản"', '"nghỉ học tạm thời"',
              '"tạm dừng học tập theo yêu cầu"', '"bảo lưu kết quả đã học"', '"từ 01 học kỳ chính trở lên"')),
            (("đi nghĩa vụ", "nhập ngũ", "nghĩa vụ quân sự", "lực lượng vũ trang"),
             ('"lực lượng vũ trang"', '"nghỉ học tạm thời"', '"tạm dừng học tập theo yêu cầu"',
              '"bảo lưu kết quả đã học"', '"từ 01 học kỳ chính trở lên"')),
            (("nằm viện", "nhập viện", "điều trị dài ngày", "điều trị thời gian dài",
              "không đi học được", "không thể đi học", "ốm nặng", "bệnh nặng"),
             ('"bị ốm, thai sản hoặc tai nạn"', '"nghỉ học tạm thời"', '"tạm dừng học tập theo yêu cầu"',
              '"bảo lưu kết quả đã học"', '"điều trị thời gian dài"', '"cơ sở khám bệnh, chữa bệnh"')),
            (("chuyển trường",),
             ('"chuyển trường (chuyển đến)"', '"chuyển trường (chuyển đi)"', '"phòng 211"')),
            (("chuyển ngành",),
             ('"chuyển ngành chương trình đào tạo"', '"phòng 211"')),
            (("đầu ra tiếng anh", "đầu ra ngoại ngữ", "chứng chỉ tiếng anh"),
             ('"chuẩn đầu ra ngoại ngữ"', '"chuẩn đầu ra tiếng anh"', '"khung năng lực ngoại ngữ"')),
            (("đổi chứng chỉ tiếng anh", "quy đổi chứng chỉ tiếng anh", "chuyển đổi chứng chỉ tiếng anh",
              "đổi chứng chỉ ngoại ngữ", "đổi tiếng anh"),
             ('"chuyển đổi tín chỉ các học phần tiếng anh"', '"công nhận kết quả học tập"', '"chuẩn đầu ra ngoại ngữ"')),
            (("đổi chứng chỉ", "quy đổi chứng chỉ", "chuyển đổi chứng chỉ", "đổi điểm chứng chỉ"),
             ('"chuyển đổi tín chỉ các học phần tiếng anh"', '"chuyển đổi tín chỉ học phần tin học đại cương"',
              '"công nhận kết quả học tập"', '"chuyên viên phụ trách"')),
            (("xác nhận bảng điểm", "cấp bảng điểm", "xin bảng điểm", "lấy bảng điểm", "in bảng điểm"),
             ('"cấp bảng điểm tạm thời"', '"cấp bảng điểm cuối khóa"', '"bộ phận một cửa"',
              '"cửa số 10"', '"onegate.neu.edu.vn"', '"phòng quản lý đào tạo"')),
            (("đầu ra tin học", "chứng chỉ tin học", "mos", "ic3"),
             ('"chuẩn đầu ra tin học"', '"tin học đại cương"')),
            (("phúc khảo", "xem lại điểm", "sai điểm", "nhầm điểm", "khiếu nại điểm"),
             ('"phúc khảo"', '"thắc mắc về điểm"', '"psc-uis"')),
            (("thi bù", "vắng thi", "ốm không đi thi", "xin hoãn thi",
              "không đi thi được", "không thể đi thi", "không thi được", "không thể thi", "bỏ thi", "lỡ thi"),
             ('"hoãn thi"', '"thi bổ sung"', '"vắng mặt trong buổi thi"', '"lý do chính đáng"',
              '"thi bù"', '"giấy xác nhận của bệnh viện"', '"phòng 211"', '"điểm chưa hoàn thiện"')),
            (("học bổng", "hbkk", "hbkkht"),
             ('"học bổng khuyến khích học tập"', '"điều kiện xét cấp học bổng"',
              '"điểm rèn luyện từ loại khá"', '"15 tín chỉ"')),
            (("kltn", "khóa luận"),
             ('"khóa luận tốt nghiệp"', '"thực tập tốt nghiệp"', '"chuyên đề thực tập"')),
            (("đổi tín chỉ", "chuyển tín chỉ", "bảo lưu điểm"),
             ('"công nhận kết quả học tập"', '"chuyển đổi tín chỉ"', '"miễn học"')),
            (("quay trở lại học tập", "trở lại học tập", "tiếp tục học sau bảo lưu", "đơn xin tiếp tục học", "học lại sau bảo lưu"),
             ('"tiếp nhận sinh viên nghỉ học tạm thời trở lại học tập"', '"trở lại học tập"', '"trở lại học tiếp"',
              '"phòng 211"', '"ít nhất một tuần"')),
            (("tín chỉ tối thiểu", "tín chỉ đăng ký tối thiểu", "khối lượng tối thiểu", "đăng ký tối thiểu"),
             ('"khối lượng học tập tối thiểu"', '"tối thiểu 15 tín chỉ"', '"tối thiểu 12 tín chỉ"',
              '"tối đa 25 tín chỉ"', '"tổ chức đăng ký học tập"', '"học kỳ chính"', '"học kỳ phụ"',
              '"tổng số tín chỉ chưa tích lũy"', '"đăng ký khối lượng học tập"',
              '"cảnh báo học tập nếu rơi vào"', '"cảnh báo học tập"')),
            (("học ghép", "đăng ký học ghép", "học lớp riêng", "mở lớp riêng", "xin mở lớp"),
             ('"đăng ký học"', '"học ghép"', '"daihocchinhquy.neu.edu.vn"',
              '"nguyễn nghĩa hoàng"', '"phòng 211"', '"14h00-16h00"', '"quy mô tối thiểu để mở lớp"')),
            (("lấy bằng", "nhận bằng", "cấp bằng", "chưa lấy bằng", "lấy bằng tốt nghiệp", "nhận bằng tốt nghiệp"),
             ('"cấp bằng và bảng điểm cuối khóa"', '"nhận bằng và bảng điểm cuối khóa"',
              '"phòng 210"', '"trần thị thanh hà"', '"mục tốt nghiệp"', '"01 tháng"')),
            (("đạo văn", "sao chép", "turnitin"),
             ('"liêm chính học thuật"', '"mức độ trùng lặp"')),
            (("liên lạc", "số máy", "tổng đài"),
             ('"liên hệ"', '"điện thoại"', '"email"')),
            (("điểm chữ", "thang điểm chữ", "quy đổi điểm", "bảng điểm chữ", "qua môn", "đạt môn"),
             ('"thang điểm chữ"', '"thang điểm 10"', '"thang điểm 4"', '"loại đạt"', '"điểm học phần"')),
        )

        def _add_expansions(expansions: Sequence[str]) -> None:
            parts.extend(expansions)
            parts_ascii.extend(strip_accents(e) for e in expansions)

        # Match against accent-preserving `q_lower` so polite particle 'ạ' ("được ạ") is NEVER stripped to 'a'!
        if (
            re.search(r"\b(?:được|đạt|bị|điểm|duoc|dat|bi|diem)\s+(?:a\+|b\+|c\+|d\+|[a-df])(?![\w+])", q_lower)
            and not re.search(r"\b(?:khoan\s+\d|dieu\s+\d|ren luyen|tot nghiep)\b", q_ascii_lower)
        ):
            _add_expansions(['"thang điểm chữ"', '"thang điểm 10"', '"thang điểm 4"', '"loại đạt"', '"điểm học phần"'])
        if "xep loai" in q_ascii_lower and "tot nghiep" in q_ascii_lower:
            _add_expansions(['"hạng tốt nghiệp"', '"điểm trung bình"', '"xuất sắc"'])
        if "dieu kien" in q_ascii_lower and "tot nghiep" in q_ascii_lower:
            _add_expansions([
                '"được xét và công nhận tốt nghiệp"', '"đủ các điều kiện sau"',
                '"tích lũy đủ học phần"', '"chuẩn đầu ra ngoại ngữ"', '"giáo dục quốc phòng"',
            ])
        if "tin chi" in q_ascii_lower and "hoc bong" in q_ascii_lower:
            _add_expansions([
                '"tổng số tín chỉ"', '"15 tín chỉ"', '"12 tín chỉ"',
                '"lớn hơn hoặc bằng 15 tín chỉ"', '"lớn hơn hoặc bằng 12 tín chỉ"',
                '"đăng ký theo học"', '"năm thứ nhất"',
            ])
        if "hoc phi" in q_ascii_lower:
            is_tuition_portal_issue = any(
                k in q_ascii_lower
                for k in (
                    "ebills", "nguoihoc", "psc", "uis", "web", "he thong", "quet ma", "thanh toan",
                    "khac phuc", "hien thi", "bao no", "no hoc phi", "thua", "sai", "loi", "thi cuoi ky",
                )
            )
            if is_tuition_portal_issue:
                _add_expansions([
                    '"thắc mắc về thông tin sinh viên trên hệ thống psc-uis"', '"thông tin sinh viên"',
                    '"hệ thống psc-uis"', '"psc-uis"', '"tài khoản kiểm tra"', '"sử dụng email trường cấp"',
                    '"phòng tài chính kế toán"', '"kiểm tra, đôn đốc sinh viên nộp học phí"',
                    '"xác nhận sinh viên nợ học phí"', '"nghĩa vụ học phí"',
                ])
            else:
                _add_expansions([
                    '"học phí đại học chính quy"', '"18 triệu đồng"', '"25 triệu đồng"', '"lộ trình tăng học phí"',
                ])
        if "chuyen diem" in q_ascii_lower and any(
            k in q_ascii_lower for k in ("tieng anh", "chung chi", "tin hoc", "chuyen nganh", "tuong duong", "het han", "le phi")
        ):
            _add_expansions([
                '"công nhận kết quả học tập và chuyển đổi tín chỉ"', '"chuyển đổi tín chỉ"',
                '"phải đảm bảo còn hiệu lực"', '"còn hiệu lực"',
                '"nội dung tương đương ít nhất 75%"', '"chuẩn đầu ra phù hợp"',
            ])
            if "chuyen nganh" in q_ascii_lower or "tuong duong" in q_ascii_lower:
                _add_expansions([
                    '"điều kiện công nhận kết quả học tập"', '"nội dung tương đương"',
                    '"khối lượng học tập bằng hoặc lớn hơn"', '"đạt điểm d"',
                    '"chuyển trường đến, chuyển ngành"', '"phạm đức minh"',
                ])
            elif "tieng anh" in q_ascii_lower or "chung chi" in q_ascii_lower:
                _add_expansions([
                    '"chuyển đổi tín chỉ các học phần tiếng anh"', '"nghĩa vụ lệ phí bảo lưu"',
                    '"trường hợp đặc biệt"',
                ])
        if (
            any(k in q_ascii_lower for k in ("gia han", "qua han", "qua thoi han", "thoi gian toi da", "xoa ten"))
            and any(k in q_ascii_lower for k in ("chuan dau ra", "chung chi", "tieng anh", "tot nghiep", "dao tao", "nganh 2", "chuong trinh thu hai"))
        ):
            _add_expansions([
                '"thời gian học tập tối đa"', '"quá thời hạn tối đa đào tạo"', '"quá thời hạn tối đa"',
                '"03 năm tính từ khi thôi học"', '"thời gian tối đa hoàn thành chương trình"',
                '"6 năm"', '"buộc thôi học"', '"chương trình thứ hai"', '"chương trình thứ nhất"',
                '"tốt nghiệp sớm hoặc muộn hơn so với 4 năm"',
            ])
        if (
            "xet tot nghiep" in q_ascii_lower
            and any(k in q_ascii_lower for k in ("chung chi", "chuan dau ra", "ielts", "toeic", "tham tra", "lien he", "thay co", "chuyen vien"))
        ):
            _add_expansions([
                '"công nhận tốt nghiệp và cấp bằng tốt nghiệp"', '"được xét và công nhận tốt nghiệp"',
                '"đủ các điều kiện sau"', '"mặc định xét tốt nghiệp"',
                '"đạt chuẩn đầu ra ngoại ngữ"', '"tích lũy đủ học phần"',
                '"hoàn thành nghĩa vụ học phí"', '"xét công nhận tốt nghiệp"',
            ])
            if any(k in q_ascii_lower for k in ("lien he", "thay co", "chuyen vien", "ai phu trach", "o dau")):
                _add_expansions([
                    '"chuẩn đầu ra tiếng anh"', '"nơi tiếp nhận và trả kết quả"',
                    '"chuyên viên phụ trách"', '"thời điểm tiếp nhận"', '"đơn vị giải quyết"',
                ])
        if (
            any(k in q_ascii_lower for k in ("tiep tuc hoc", "tro lai hoc"))
            and any(k in q_ascii_lower for k in ("bao luu", "nghi hoc tam thoi", "dang ky tin chi", "don xin"))
        ):
            _add_expansions([
                '"tiếp nhận sinh viên nghỉ học tạm thời trở lại học tập"', '"trở lại học tập"',
                '"trở lại học tiếp"', '"ít nhất một tuần"', '"phòng 211"',
            ])
        is_exam_absence = (
            any(k in q_ascii_lower for k in ("di thi", "du thi", "buoi thi", "ky thi", "bo thi", "vang thi", "hoan thi", "cuoi ky", "cuoi ki", "hom thi", "ngay thi", "phong thi"))
            and (
                any(
                    k in q_ascii_lower
                    for k in (
                        "tai nan", "xe tong", "dam xe", "gay chan", "gay tay", "chan thuong", "om", "benh",
                        "nhap vien", "nam vien", "cap cuu", "phau thuat", "sot cao",
                        "khong di thi", "khong the di thi", "khong thi", "khong den phong thi",
                        "vang", "hoan", "bat kha khang", "ly do", "thi bu",
                    )
                )
                or bool(re.search(r"\b(?:di\s+mo|phai\s+mo|mo\s+cap\s+cuu|mo\s+ruot\s+thua)\b", q_ascii_lower))
            )
        )
        is_exam_elig = False
        is_study_leave = False
        is_turnitin = any(k in q_ascii_lower for k in ("turnitin", "dao van", "trung lap", "liem chinh"))
        if is_turnitin:
            _add_expansions([
                '"mức độ trùng lặp"', '"trên 25%"', '"liêm chính học thuật"',
                '"đạo văn"', '"turnitin"', '"khóa luận/chuyên đề tốt nghiệp"',
            ])
        if is_exam_absence:
            _add_expansions([
                '"hoãn thi"', '"thi bổ sung"', '"vắng mặt trong buổi thi"', '"lý do chính đáng"',
                '"thi bù"', '"giấy xác nhận của bệnh viện"', '"phòng 211"', '"điểm chưa hoàn thiện"',
            ])
        elif (
            (
                any(
                    k in q_ascii_lower
                    for k in (
                        "tai nan", "xe tong", "dam xe", "gay chan", "gay tay", "chan thuong",
                        "nam vien", "nhap vien", "cap cuu", "phau thuat", "mo ruot thua",
                        "dieu tri dai ngay", "dieu tri lau dai", "dieu tri thoi gian dai",
                        "om nang", "benh nang", "benh hiem ngheo", "xuat huyet", "ung thu", "dot quy", "tai bien",
                    )
                )
                or bool(
                    re.search(
                        r"\b(?:di\s+mo|phai\s+mo|mo\s+cap\s+cuu|mo\s+o\s+bung"
                        r"|khong(?:\s+the)?\s+(?:di hoc|den truong|len lop|theo hoc|hoc tiep)"
                        r"|tam\s+(?:nghi|dung|ngung)\s+hoc"
                        r"|nghi\s+(?:dai ngay|mot thoi gian|1 ky|mot ky|1 nam|mot nam))\b",
                        q_ascii_lower,
                    )
                )
                or (
                    any(k in q_ascii_lower for k in ("nghi hoc", "xin nghi", "duoc nghi", "tam dung", "tam ngung", "bao luu", "khong den truong", "khong di hoc", "khong len lop"))
                    and any(k in q_ascii_lower for k in ("suc khoe", "bi benh", "benh", "bi om", "om ", "phau thuat", "dieu tri", "chua benh", "tam ly", "tram cam", "ly do ca nhan", "viec rieng", "gia dinh"))
                )
                or any(k in q_ascii_lower for k in ("xin nghi hoc", "duoc nghi hoc", "muon nghi hoc"))
            )
            and not any(
                k in q_ascii_lower
                for k in ("may buoi", "vai buoi", "chuyen can", "cam thi", "nghi han", "bo hoc han", "tuyen sinh", "trung tuyen", "thi sinh", "ky luat")
            )
        ):
            is_study_leave = True
            _add_expansions([
                '"bị ốm, thai sản hoặc tai nạn"', '"bị ốm"', '"nghỉ học tạm thời"',
                '"tạm dừng học tập theo yêu cầu"', '"bảo lưu kết quả đã học"', '"bảo lưu"',
                '"tạm thời"', '"điều trị thời gian dài"', '"điều trị"',
                '"cơ sở khám bệnh, chữa bệnh"', '"khám bệnh"', '"chữa bệnh"', '"bộ y tế"',
                '"từ 01 học kỳ chính trở lên"', '"học kỳ chính"',
            ])
        elif (
            any(
                k in q_ascii_lower
                for k in (
                    "cam thi", "dieu kien du thi", "dieu kien di thi", "dieu kien thi",
                    "co duoc di thi", "co duoc du thi", "duoc di thi khong", "duoc du thi khong",
                    "diem chuyen can", "diem giua ky", "diem giua ki", "diem qua trinh",
                )
            )
            or (
                any(k in q_ascii_lower for k in ("giua ky", "giua ki", "qua trinh", "chuyen can", "diem kem", "diem thap", "diem 0", "0 diem", "nghi nhieu"))
                and any(k in q_ascii_lower for k in ("di thi", "du thi", "cuoi ky", "cuoi ki", "ket thuc hoc phan", "cam thi", "duoc thi"))
            )
        ):
            is_exam_elig = True
            _add_expansions([
                '"được dự thi kết thúc học phần"', '"điểm chuyên cần đạt từ 5 điểm trở lên"',
                '"đề cương chi tiết học phần"', '"điều kiện thi kết thúc học phần"',
                '"thi kết thúc học phần"',
                '"03 (ba) điểm thành phần"', '"điểm chuyên cần có trọng số 10%"',
                '"điểm đánh giá quá trình có trọng số 40%"', '"điểm đánh giá bộ phận"',
            ])
        for triggers, expansions in synonym_rules:
            if any(tr in q_lower or strip_accents(tr) in q_ascii_lower for tr in triggers):
                _add_expansions(expansions)

        match = " OR ".join(dict.fromkeys(parts))
        match_ascii = " OR ".join(dict.fromkeys(parts_ascii))

        filter_clauses = " AND d.active = 1 AND (d.session_id IS NULL OR d.session_id = ?)"
        filter_params: list = [session_id or ""]
        if course:
            filter_clauses += " AND lower(d.course) = lower(?)"
            filter_params.append(course)
        if kind:
            filter_clauses += " AND d.kind = ?"
            filter_params.append(kind)
        if doc_title:
            filter_clauses += " AND lower(d.title) LIKE lower(?)"
            filter_params.append(f"%{doc_title}%")
        if doc_number:
            filter_clauses += " AND (trim(d.doc_number) = ? OR trim(d.doc_number) LIKE ?)"
            filter_params.extend((doc_number, f"{doc_number}/%"))
        if semester is not None:
            filter_clauses += " AND d.semester = ?"
            filter_params.append(semester)
        if topic:
            filter_clauses += " AND lower(c.topic) LIKE lower(?)"
            filter_params.append(f"%{topic}%")
        covered_cohort = (
            "(d.cohort_from <= ? AND d.cohort_to >= ? "
            "AND (d.validity_status IN ('active', 'cohort_bound') OR d.doc_number = '368/QĐ-ĐHKTQD'))"
        )
        if cohort_scoped:
            if target_cohort is None:
                return []
            filter_clauses += " AND " + covered_cohort
            filter_params.extend((target_cohort, target_cohort))

        select_cols = (
            "SELECT c.id, c.doc_id, c.page, c.text, c.topic, d.title, d.course, d.kind, "
            "d.doc_number, d.audience, d.validity_status, d.cohort_from, d.cohort_to, d.relation_type, d.related_doc, "
            "d.effective_date"
        )

        def _query_fts(fts_table: str, fts_match: str) -> list[sqlite3.Row]:
            if not fts_match:
                return []
            base_sql = (
                f"{select_cols}, bm25({fts_table}) AS rank "
                f"FROM {fts_table} JOIN chunks c ON c.id = {fts_table}.rowid JOIN documents d ON d.id = c.doc_id "
                f"WHERE {fts_table} MATCH ?{filter_clauses}"
            )
            params = [fts_match, *filter_params]
            out: list[sqlite3.Row] = []
            if target_cohort is not None and not cohort_scoped:
                cohort_sql = (
                    base_sql + " AND (" + covered_cohort
                    + " OR (d.cohort_from IS NULL AND d.validity_status IN ('active', 'amended'))"
                )
                scoped_params = [*params, target_cohort, target_cohort]
                if explicit_doc:
                    cohort_sql += " OR trim(d.doc_number) = ? OR trim(d.doc_number) LIKE ?"
                    scoped_params.extend((explicit_doc, f"{explicit_doc}/%"))
                out = list(self.conn.execute(
                    cohort_sql + ") ORDER BY rank LIMIT ?", [*scoped_params, max(k * 4, 20)],
                ).fetchall())
            if len(out) < k:
                seen_ids = {r["id"] for r in out}
                more = self.conn.execute(base_sql + " ORDER BY rank LIMIT ?", [*params, max(k * 6, 30)]).fetchall()
                out.extend(r for r in more if r["id"] not in seen_ids)
            return out

        fts_rows = _query_fts("chunks_fts", match) if has_diac else []
        ascii_rows = _query_fts("chunks_fts_ascii", match_ascii)
        if not has_diac and not ascii_rows:
            fts_rows = _query_fts("chunks_fts", match)

        row_map: dict[int, sqlite3.Row] = {}
        bm25_by_id: dict[int, float] = {}
        for r in fts_rows:
            row_map[r["id"]] = r
            bm25_by_id[r["id"]] = float(r["rank"])
        for r in ascii_rows:
            row_map.setdefault(r["id"], r)
            if r["id"] not in bm25_by_id:
                bm25_by_id[r["id"]] = float(r["rank"])

        # Optional Dense Multilingual Vector Retrieval + RRF Fusion
        dense_ids: list[int] = []
        if self._should_use_vectors():
            eligible_rows = self.conn.execute(
                f"SELECT c.id FROM chunks c JOIN documents d ON d.id = c.doc_id WHERE 1=1{filter_clauses}",
                filter_params,
            ).fetchall()
            eligible_ids = {int(er["id"]) for er in eligible_rows}
            if eligible_ids:
                dense_hits = self.vector_index.search(query, k=max(k * 6, 30), allowed_ids=eligible_ids)
                dense_ids = [cid for cid, _ in dense_hits]
                missing_ids = [cid for cid in dense_ids if cid not in row_map]
                if missing_ids:
                    placeholders = ",".join("?" for _ in missing_ids)
                    extra_rows = self.conn.execute(
                        f"{select_cols}, 0.0 AS rank FROM chunks c JOIN documents d ON d.id = c.doc_id "
                        f"WHERE c.id IN ({placeholders})",
                        missing_ids,
                    ).fetchall()
                    for er in extra_rows:
                        row_map[er["id"]] = er
                        bm25_by_id.setdefault(er["id"], 0.0)

        rows = list(row_map.values())
        if not rows:
            return []

        fts_ids = [r["id"] for r in fts_rows]
        ascii_ids = [r["id"] for r in ascii_rows]
        ranked_lists: list[list[int]] = []
        weights: list[float] = []
        if has_diac:
            if fts_ids:
                ranked_lists.append(fts_ids)
                weights.append(1.0)
            if ascii_ids:
                ranked_lists.append(ascii_ids)
                weights.append(0.35)
            if dense_ids:
                ranked_lists.append(dense_ids)
                # Adaptive dense weight: strong semantic rescue when FTS recall is sparse, balanced when FTS is rich.
                weights.append(0.55 if len(fts_ids) >= k else 1.1)
        else:
            if ascii_ids:
                ranked_lists.append(ascii_ids)
                weights.append(1.0)
            if fts_ids:
                ranked_lists.append(fts_ids)
                weights.append(0.35)
            if dense_ids:
                ranked_lists.append(dense_ids)
                weights.append(0.90)
        rrf_scores = rrf_fuse(ranked_lists, weights, k_rrf=60)

        def _version_tier(r: sqlite3.Row) -> int:
            status = r["validity_status"] or "active"
            c_from, c_to = r["cohort_from"], r["cohort_to"]
            doc_num = (r["doc_number"] or "").lower()
            title_l = (r["title"] or "").lower()

            # 1. Explicit document number or year requested in query
            if explicit_doc and matches_document(explicit_doc, doc_num):
                return 0
            if explicit_year and explicit_year in title_l:
                return 0

            # 2. Specific cohort requested (e.g. K60 vs K66)
            if target_cohort is not None:
                if c_from is not None and c_to is not None:
                    if c_from <= target_cohort <= c_to:
                        # Preserve the 2024 cohort-scoped rule as evidence for K63–K66;
                        # its successor's general scope starts at K67 per CV 1211.
                        return 0 if status in ("active", "cohort_bound") or doc_num.startswith("368/") else 1
                    return 4  # Mismatched cohort range
                # Cohort-agnostic active regulations & procedures (32 Quy trình học vụ, KH-474, QD_2081, AEP...)
                # apply equally to all cohorts so they must share tier 0 instead of being buried behind general rules.
                return 0 if status == "active" else (1 if status == "amended" else 2)

            # 3. Default (no cohort specified): prioritize currently active regulations over old cohort_bound / superseded
            if status == "active":
                return 0
            if status == "amended":
                return 1
            if status == "cohort_bound":
                return 2
            return 3  # superseded

        def _audience_penalty(r: sqlite3.Row) -> int:
            """Prefer general Đại học chính quy regulations over specialized program documents
            (AEP/CLC/POHE, Thạc sĩ/Sau đại học, Văn bằng 2, Giảng viên) unless the query explicitly
            asks about that specialized audience or document number.
            """
            doc_num = (r["doc_number"] or "").lower()
            title_l = strip_accents((r["title"] or "").lower())
            aud_l = strip_accents((r["audience"] or "").lower())

            if explicit_doc and matches_document(explicit_doc, doc_num):
                return 0

            # 1. AEP / Tiên tiến / Chất lượng cao / POHE
            if any(k in aud_l or k in title_l for k in ("aep", "tien tien", "pohe", "clc")):
                if any(k in q_ascii_lower for k in ("aep", "tien tien", "chat luong cao", "clc", "pohe", "phan tich kinh doanh")):
                    return 0
                return 1

            # 2. Sau đại học / Thạc sĩ
            if any(k in aud_l or k in title_l for k in ("thac si", "sau dai hoc", "luan van", "lvths")):
                if any(k in q_ascii_lower for k in ("thac si", "cao hoc", "sau dai hoc", "luan van", "de an tot nghiep", "de an thac si")):
                    return 0
                return 1

            # 3. Văn bằng 2, Đào tạo từ xa (ĐTTX), Đại học tại chức (ĐHTC / VLVH)
            chunk_low = strip_accents((r["text"] or "").lower())
            if "van bang 2" in aud_l or "vb2" in title_l:
                if any(k in q_ascii_lower for k in ("van bang 2", "bang thu hai", "bang thu 2", "vb2")):
                    return 0
                return 1
            scope_l = f"{aud_l} {title_l.replace('_', ' ')} {strip_accents((r['topic'] or '').lower())}"
            if (
                # A general regulation can mention distance study as an option after dismissal.
                # Use the passage's declared scope or a procedure code, rather than a body mention.
                (any(k in scope_l for k in ("dao tao tu xa", "dai hoc tai chuc", "qt dttx", "qt dhtc"))
                 or any(k in chunk_low for k in ("qt_dttx", "qt_dhtc")))
                and "qt_qldt" not in chunk_low
                and "bo phan mot cua" not in chunk_low
            ):
                if any(k in q_ascii_lower for k in ("tu xa", "dttx", "tai chuc", "dhtc", "vua lam vua hoc", "vlvh")):
                    return 0
                return 1

            # 4. Giảng viên / Đơn vị đào tạo (biên soạn giáo trình / mở ngành)
            if "giang vien & don vi" in aud_l or "mo nganh" in aud_l:
                if any(k in q_ascii_lower for k in ("giao trinh", "bien soan", "mo nganh", "tham dinh", "tai lieu giang day", "giang vien")):
                    return 0
                return 1

            # 5. Văn bản hành chính nội bộ / chuyên ngành hẹp của Bộ GD&ĐT (TTHC nội bộ 1709, CSDL 1645,
            #    Chuẩn CTĐT Môi trường 2333, Lưu trữ hồ sơ TT 08, Tư vấn học đường TT 18)
            if any(k in title_l for k in ("qd_1709", "qd_1645", "qd-2333", "thong_tu_08", "thong_tu_18")):
                if any(
                    k in q_ascii_lower
                    for k in (
                        "1709", "1645", "2333", "thong tu 08", "thong tu 18", "hanh chinh noi bo",
                        "co so du lieu", "du lieu mo", "moi truong", "luu tru", "tu van hoc duong",
                        "cong tac xa hoi",
                    )
                ):
                    return 0
                return 1

            # 6. Tuyển sinh đầu vào / Thí sinh trúng tuyển (QĐ 715, Bảo lưu kết quả tuyển sinh, Tân sinh viên, Đề án TSDH,
            #    và các mục thủ tục tuyển sinh ở đầu bảng quy trình học vụ tổng hợp)
            #    Không lấn át văn bản đào tạo sinh viên đang học (hoãn thi, nghỉ học tạm thời, bảo lưu học tập)
            #    trừ khi câu hỏi nhắc tới tuyển sinh / nhập học / thí sinh / học phí.
            chunk_head = strip_accents((r["text"] or "")[:260].lower())
            is_admission_doc = any(k in aud_l or k in title_l for k in ("tuyen sinh", "tuyen-sinh", "tsdh", "tan sinh vien"))
            is_admission_chunk = any(
                k in chunk_head
                for k in ("bao luu ket qua tuyen sinh", "bao luu ket qua trung tuyen", "thi sinh trung tuyen", "tan sinh vien")
            )
            if is_admission_doc or is_admission_chunk:
                is_tuition_cost_q = "hoc phi" in q_ascii_lower and not any(
                    k in q_ascii_lower
                    for k in ("ebills", "nguoihoc", "psc", "uis", "web", "he thong", "quet ma", "khac phuc", "hien thi", "no hoc phi", "thua", "thi cuoi ky")
                )
                if is_tuition_cost_q or any(
                    k in q_ascii_lower
                    for k in (
                        "tuyen sinh", "trung tuyen", "nhap hoc", "tan sinh vien", "thi sinh",
                         "xet tuyen", "xet ket hop", "chi tieu", "nguyen vong", "dau vao", "715", "2457", "k67",
                    )
                ):
                    return 0
                return 1

            return 0

        q_term_set = set(terms) if has_diac else set(terms_ascii)

        def _combined_score(r: sqlite3.Row) -> float:
            """Combine RRF rank score, title match bonus, and normalized BM25 tiebreaker (higher = better)."""
            cid = r["id"]
            rrf = rrf_scores.get(cid, 0.0)
            title_raw = (r["title"] or "").replace("_", " ").replace(".", " ")
            title_toks = set(content_tokens(title_raw)) if has_diac else set(content_tokens_ascii(title_raw))
            common = len(q_term_set & title_toks)
            raw_title_bonus = (
                0.003 * min(common, 4)
                if common >= 2
                else (0.0015 if common == 1 and len(q_term_set) <= 2 else 0.0)
            )
            # Scale down title bonus on long multi-sentence queries (>12 terms) so long procedure filenames
            # don't drown out primary regulations (QD_712, 389, KH-474, QD_2081) via accidental overlap.
            title_bonus = raw_title_bonus * min(1.0, 10.0 / max(len(q_term_set), 1))
            bm_rank = bm25_by_id.get(cid, 0.0)
            bm_bonus = min(0.012, max(0.0, -bm_rank / 2000.0))
            # Soft preference (+4 pts) for regulations explicitly scoped to `target_cohort`
            # over generic cohort-agnostic docs (keeps K60->1212 / K61-62->389 / K67+->712 ahead
            # on core regulation queries without burying standalone procedure sheets).
            cohort_bonus = 0.0
            if (
                target_cohort is not None
                and r["cohort_from"] is not None
                and r["cohort_to"] is not None
                and r["cohort_from"] <= target_cohort <= r["cohort_to"]
                and _version_tier(r) == 0
            ):
                cohort_bonus = 0.004
            # Slightly demote the compiled 32-procedure summary table (`2. final 22.3.2023`) so it
            # doesn't crowd out the cleaner standalone procedure sheets or primary regulations in top 2.
            dup_table_pen = -0.006 if (r["title"] or "").lower().startswith("2. final 22.3.2023") else 0.0
            intent_bonus = 0.0
            if is_exam_absence:
                t_low = (r["title"] or "").lower()
                txt_low = (r["text"] or "").lower()
                if "hoãn thi" in t_low or "thi bổ sung" in t_low:
                    intent_bonus += 0.012
                elif "vắng mặt trong buổi thi" in txt_low or "nội dung: hoãn thi" in txt_low:
                    intent_bonus += 0.008
                elif "xem lại kết quả bài thi" in txt_low or "công bố điểm học phần" in txt_low:
                    intent_bonus -= 0.008
            elif is_exam_elig:
                txt_low = (r["text"] or "").lower()
                if "được dự thi kết thúc học phần" in txt_low or "điều kiện thi kết thúc học phần" in txt_low:
                    intent_bonus += 0.009
                elif "điểm đánh giá quá trình" in txt_low and "điểm chuyên cần" in txt_low:
                    intent_bonus += 0.008
                elif "thang điểm chữ" in txt_low and "dự thi" not in txt_low:
                    intent_bonus -= 0.007
            elif is_study_leave:
                t_low = (r["title"] or "").lower()
                txt_low = (r["text"] or "").lower()
                if "nghỉ học tạm thời" in txt_low and ("bị ốm" in txt_low or "phòng 211" in txt_low):
                    intent_bonus += 0.008
                elif (
                    ("qd_111" in t_low and any(k in txt_low for k in ("kỷ luật", "hình phạt tù", "tái phạm", "buộc thôi học")))
                    or ("bị buộc thôi học nếu" in txt_low and "nghỉ học tạm thời" not in txt_low[:160])
                ):
                    intent_bonus -= 0.015
            if "chuyen diem" in q_ascii_lower and any(k in q_ascii_lower for k in ("tuong duong", "chuyen nganh")):
                txt_low = (r["text"] or "").lower()
                if "nội dung tương đương" in txt_low and "75%" in txt_low:
                    intent_bonus += 0.008
            if "xet tot nghiep" in q_ascii_lower and any(k in q_ascii_lower for k in ("chung chi", "chuan dau ra", "ielts", "toeic", "tham tra")):
                txt_low = (r["text"] or "").lower()
                if "được xét và công nhận tốt nghiệp" in txt_low or "mặc định xét tốt nghiệp" in txt_low:
                    intent_bonus += 0.012
            if is_turnitin:
                t_low = (r["title"] or "").lower()
                txt_low = (r["text"] or "").lower()
                if "1786" in t_low:
                    if "trên 25%" in txt_low and "đạo văn" in txt_low:
                        intent_bonus += 0.014
                    elif "khóa luận/chuyên đề tốt nghiệp" in txt_low and "25%" in txt_low:
                        intent_bonus += 0.010
                    elif "phần mềm turnitin" in txt_low and "30 từ" in txt_low:
                        intent_bonus += 0.006
                    elif "đạt yêu cầu" in txt_low and "25%" not in txt_low and not any(k in q_ascii_lower for k in ("thac si", "tien si", "nghien cuu sinh", "sau dai hoc")):
                        intent_bonus -= 0.006
            return rrf + title_bonus + bm_bonus + cohort_bonus + dup_table_pen + intent_bonus

        ranked = sorted(rows, key=lambda r: (_version_tier(r), _audience_penalty(r), -_combined_score(r)))

        # Stage-2 Cross-Encoder Reranking over top candidates (keeps strict version & audience tiers intact)
        ce_by_id: dict[int, float] = {}
        if self._should_use_reranker() and len(ranked) >= 3:
            rerank_n = min(len(ranked), max(15, k * 3), 16)
            top_cands = ranked[:rerank_n]
            passages = [
                format_candidate_for_rerank(
                    r["title"], r["topic"], r["text"], doc_number=r["doc_number"], query=query, max_chars=520
                )
                for r in top_cands
            ]
            ce_scores = self.reranker.score(query, passages)
            if len(ce_scores) == len(top_cands):
                ce_by_id = {int(r["id"]): float(sc) for r, sc in zip(top_cands, ce_scores)}
                top_cands = sorted(
                    top_cands,
                    key=lambda r: (
                        _version_tier(r),
                        _audience_penalty(r),
                        -(_combined_score(r) + 0.028 * ce_by_id.get(int(r["id"]), 0.0)),
                    ),
                )
                ranked = top_cands + ranked[rerank_n:]

        picked = ranked[:k]

        # Co-retrieve amending document if an 'amended' document (e.g. QĐ 2081 -> QĐ 554) was picked
        picked_ids = {r["id"] for r in picked}
        amending_nums = {
            r["related_doc"].split("/")[0].strip()
            for r in picked
            if r["validity_status"] == "amended" and r["related_doc"]
        }
        if amending_nums:
            for r in ranked[k:]:
                if any(matches_document(num, r["doc_number"]) for num in amending_nums):
                    if r["id"] not in picked_ids:
                        picked = [r] + picked[:-1]
                        picked_ids.add(r["id"])
                        break

        # Expand adjacent continuation chunks (e.g. colon-ended clause intros or mid-list splits).
        # Preserve the highest rank/score whenever a higher-ranked body chunk (e.g. Điều 20 khoản 2)
        # is absorbed into its lower-ranked heading/intro chunk (e.g. Điều 20 title + khoản 1).
        expanded_texts: dict[int, str] = {}
        merged_next_ids: set[int] = set()
        merged_into: dict[int, sqlite3.Row] = {}
        for r in picked:
            if r["id"] in merged_next_ids:
                continue
            exp_txt, nxt_id = self._expand_continuation_text(r)
            expanded_texts[r["id"]] = exp_txt
            if nxt_id is not None:
                merged_next_ids.add(nxt_id)
                merged_into[nxt_id] = r

        def _row_score(r: sqlite3.Row) -> float:
            total = _combined_score(r) + 0.028 * ce_by_id.get(int(r["id"]), 0.0)
            return (
                round(total * 1000.0, 4)
                + (100.0 if _version_tier(r) == 0 else 0.0)
                + (50.0 if _audience_penalty(r) == 0 else 0.0)
            )

        best_score_by_id: dict[int, float] = {r["id"]: _row_score(r) for r in picked}
        for nxt_id, parent_row in merged_into.items():
            if nxt_id in best_score_by_id:
                best_score_by_id[parent_row["id"]] = max(
                    best_score_by_id[parent_row["id"]], best_score_by_id[nxt_id]
                )

        final_picked: list[sqlite3.Row] = []
        seen_final: set[int] = set()
        for r in picked:
            target = r
            seen_chain: set[int] = set()
            while target["id"] in merged_into and target["id"] not in seen_chain:
                seen_chain.add(target["id"])
                target = merged_into[target["id"]]
            if target["id"] in seen_final:
                continue
            seen_final.add(target["id"])
            final_picked.append(target)
        if len(final_picked) < k:
            for candidate in ranked:
                if candidate["id"] not in seen_final and candidate["id"] not in merged_into:
                    final_picked.append(candidate)
                    seen_final.add(candidate["id"])
                    if len(final_picked) == k:
                        break

        # Follow intra-document legal cross-references in top hits (e.g. Điều 18 khoản 5
        # "được quy định tại khoản 2 Điều 14 của Quy chế này" -> pull Điều 14 khoản 2 table from same doc).
        def _resolve_intra_doc_xref(parent_row: sqlite3.Row) -> sqlite3.Row | None:
            txt = expanded_texts.get(parent_row["id"], parent_row["text"])
            txt_low = txt.lower()
            for m in _INTRA_DOC_XREF_RE.finditer(txt):
                clause_num, art_num = m.group(1), m.group(2)
                if not art_num:
                    continue
                # Skip following Điều 14 graduation-scale xref if parent chunk already lists the scale inline
                # (e.g. QD_712 p.20 already contains "cụ thể: từ 3,60 ... 2,49", unlike QD_368 p.18).
                if art_num == "14" and "3,60" in txt_low and "2,49" in txt_low:
                    continue
                art_prefix = f"Điều {art_num}."
                art_prefix_sp = f"Điều {art_num} "
                # Skip if this article is already represented in final_picked for the same document.
                if any(
                    fp["doc_id"] == parent_row["doc_id"]
                    and (fp["topic"] or "").startswith((art_prefix, art_prefix_sp))
                    for fp in final_picked
                ):
                    continue
                cand_rows = self.conn.execute(
                    f"{select_cols} FROM chunks c JOIN documents d ON d.id = c.doc_id "
                    "WHERE c.doc_id = ? AND (c.topic LIKE ? OR c.topic LIKE ?) ORDER BY c.id",
                    (parent_row["doc_id"], f"{art_prefix}%", f"{art_prefix_sp}%"),
                ).fetchall()
                if not cand_rows:
                    continue
                chosen = cand_rows[0]
                if clause_num:
                    clause_rx = re.compile(rf"(?:^|\n)\s*{re.escape(clause_num)}\.\s+")
                    matched_clause = [cr for cr in cand_rows if clause_rx.search(cr["text"] or "")]
                    if matched_clause:
                        chosen = matched_clause[0]
                if chosen["id"] not in seen_final:
                    return chosen
            return None

        if final_picked:
            xref_row = _resolve_intra_doc_xref(final_picked[0])
            if xref_row is not None:
                exp_x, _ = self._expand_continuation_text(xref_row)
                expanded_texts[xref_row["id"]] = exp_x
                seen_final.add(xref_row["id"])
                # Prefer replacing a lower-ranked same-(doc_id, page) overlap chunk if present.
                replace_idx: int | None = None
                for idx in range(len(final_picked) - 1, 0, -1):
                    if (
                        final_picked[idx]["doc_id"] == final_picked[0]["doc_id"]
                        and final_picked[idx]["page"] == final_picked[0]["page"]
                    ):
                        replace_idx = idx
                        break
                if replace_idx is not None:
                    final_picked[replace_idx] = xref_row
                elif len(final_picked) < k:
                    final_picked.insert(1, xref_row)
                elif len(final_picked) >= 2:
                    final_picked.insert(1, xref_row)
                    final_picked = final_picked[:k]

        def _format_chunk_text(r: sqlite3.Row) -> str:
            body_text = expanded_texts.get(r["id"], r["text"])
            body_text = self._prepend_parent_article_context(r, body_text)
            c_from, c_to = r["cohort_from"], r["cohort_to"]
            doc_num = r["doc_number"] or r["title"]
            if c_from is not None and c_to is not None:
                if c_to < 90:
                    ks = ", ".join(f"K{c}" for c in range(c_from, c_to + 1))
                    cohort_info = f"Áp dụng cho khóa K{c_from}–K{c_to} ({ks})"
                else:
                    ks = ", ".join(f"K{c}" for c in range(c_from, 69))
                    cohort_info = f"Áp dụng từ khóa K{c_from} trở đi ({ks})"
                return f"[Văn bản: {doc_num} | {cohort_info}]\n{body_text}"
            return body_text

        return [
            Chunk(
                id=r["id"],
                doc_id=r["doc_id"],
                doc_title=r["title"],
                page=r["page"],
                text=_format_chunk_text(r),
                course=r["course"],
                kind=r["kind"],
                score=best_score_by_id.get(r["id"], _row_score(r)),
                topic=r["topic"],
            )
            for r in final_picked
        ]

    def detect_cohort_conflict(self, query: str, citations: list[str] | None = None) -> list[str]:
        """Return distinct cohort-specific versions matching `query` when the answer cites a cohort-versioned regulation."""
        if citations is not None:
            if not citations:
                return []
            cited_titles = {c.rsplit(" p.", 1)[0].strip() for c in citations}
            cohort_titles = {
                r["title"]
                for r in self.conn.execute(
                    "SELECT title FROM documents WHERE active = 1 AND cohort_from IS NOT NULL "
                    "AND relation_type IN ('replaces', 'replaced_by')"
                ).fetchall()
            }
            if not (cited_titles & cohort_titles):
                return []
        has_diac = not is_diacritic_sparse(query)
        terms = content_tokens(query) if has_diac else content_tokens_ascii(query)
        if not terms:
            return []
        fts_tbl = "chunks_fts" if has_diac else "chunks_fts_ascii"
        match = " OR ".join(f'"{t}"' for t in dict.fromkeys(terms))
        from quycheneu.versioning import QD_712_FIRST_COHORT

        rows = self.conn.execute(
            f"SELECT DISTINCT d.doc_number, d.title, d.cohort_from, d.cohort_to, d.validity_status "
            f"FROM {fts_tbl} JOIN chunks c ON c.id = {fts_tbl}.rowid JOIN documents d ON d.id = c.doc_id "
            f"WHERE {fts_tbl} MATCH ? AND d.active = 1 AND d.cohort_from IS NOT NULL "
            f"AND (d.validity_status IN ('active', 'cohort_bound') OR d.doc_number = '368/QĐ-ĐHKTQD') "
            f"AND d.relation_type IN ('replaces', 'replaced_by') "
            f"ORDER BY bm25({fts_tbl}) LIMIT 12",
            (match,),
        ).fetchall()
        has_old = any((r["cohort_to"] or 99) < QD_712_FIRST_COHORT for r in rows)
        has_current = any(
            (r["cohort_from"] or 0) >= QD_712_FIRST_COHORT and r["validity_status"] == "active"
            for r in rows
        )
        if not (has_old and has_current):
            return []
        labels: list[str] = []
        for r in rows:
            c_from, c_to = r["cohort_from"], r["cohort_to"]
            rng = f"K{c_from}–K{c_to}" if (c_to and c_to < 90) else f"từ K{c_from} trở đi"
            tag = f"{r['doc_number'] or r['title']} ({rng})"
            if tag not in labels:
                labels.append(tag)
        return labels

    def library_tree(self, *, session_id: str | None = None) -> list[sqlite3.Row]:
        """One row per (document, topic) with semester and course, in reading order."""
        return self.conn.execute(
            "SELECT d.semester, d.course, d.title, d.kind, d.doc_type, c.topic, MIN(c.page) AS first_page, "
            "COUNT(*) AS chunks, MIN(c.id) AS first_chunk FROM documents d JOIN chunks c ON c.doc_id = d.id "
            "WHERE d.active = 1 AND (d.session_id IS NULL OR d.session_id = ?) "
            "GROUP BY d.id, c.topic ORDER BY d.semester IS NULL, d.semester, d.course IS NULL, d.course, "
            "d.title, first_chunk",
            (session_id or "",),
        ).fetchall()

    def document_chunks(self, doc_id: int) -> list[Chunk]:
        rows = self.conn.execute(
            "SELECT c.id, c.doc_id, c.page, c.text, c.topic, d.title, d.course, d.kind FROM chunks c "
            "JOIN documents d ON d.id = c.doc_id WHERE c.doc_id = ? ORDER BY c.id", (doc_id,)).fetchall()
        return [Chunk(id=r["id"], doc_id=r["doc_id"], doc_title=r["title"], page=r["page"], text=r["text"],
                      course=r["course"], kind=r["kind"], topic=r["topic"]) for r in rows]

    def courses(self, *, session_id: str | None = None) -> list[str]:
        rows = self.conn.execute(
            "SELECT DISTINCT course FROM documents WHERE course IS NOT NULL AND active = 1 "
            "AND (session_id IS NULL OR session_id = ?)",
            (session_id or "",),
        ).fetchall()
        return [r["course"] for r in rows]

    # ---- facts -----------------------------------------------------------------------
    def add_facts(self, doc_id: int, facts: list[tuple[int, str, str]]) -> None:
        with self._write_lock:
            self.conn.executemany(
                "INSERT INTO facts (doc_id, page, attribute, value) VALUES (?, ?, ?, ?)",
                [(doc_id, page, attr, value) for page, attr, value in facts],
            )
            self.conn.commit()

    def all_facts(self, *, session_id: str | None = None) -> list[Fact]:
        rows = self.conn.execute(
            "SELECT f.attribute, f.value, f.page, f.doc_id, d.title, d.validity_status FROM facts f "
            "JOIN documents d ON d.id = f.doc_id "
            "WHERE d.active = 1 AND (d.session_id IS NULL OR d.session_id = ?) ORDER BY f.id",
            (session_id or "",),
        ).fetchall()
        return [Fact(attribute=r["attribute"], value=r["value"], doc_id=r["doc_id"], doc_title=r["title"],
                     page=r["page"], validity_status=r["validity_status"] or "active") for r in rows]

    # ---- traces ----------------------------------------------------------------------
    def add_trace(self, row: dict) -> None:
        payload = {
            "answer": "",
            "grounding_score": None,
            "is_idk": 0,
            "g2_trimmed": 0,
            **row,
        }
        with self._write_lock:
            self.conn.execute(
                "INSERT OR REPLACE INTO traces (trace_id, ts, question, path, intent, confidence, latency_ms, "
                "llm_calls, llm_tokens, steps, answer, grounding_score, is_idk, g2_trimmed) "
                "VALUES (:trace_id, :ts, :question, :path, :intent, :confidence, "
                ":latency_ms, :llm_calls, :llm_tokens, :steps, :answer, :grounding_score, :is_idk, :g2_trimmed)",
                payload,
            )
            self.conn.commit()

    def get_trace(self, trace_id: str) -> sqlite3.Row | None:
        """Exact id, or a unique prefix (like git short hashes)."""
        rows = self.conn.execute("SELECT * FROM traces WHERE trace_id LIKE ? ORDER BY ts DESC LIMIT 2",
                                 (f"{trace_id}%",)).fetchall()
        return rows[0] if len(rows) == 1 else None

    def recent_traces(self, limit: int = 20) -> list[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM traces ORDER BY ts DESC LIMIT ?", (limit,)).fetchall()

    def trace_stats(self) -> dict[str, int | float]:
        """Compute aggregate trace metrics in SQL without loading every trace row into Python RAM."""
        row = self.conn.execute(
            "SELECT COUNT(*) AS total, "
            "SUM(CASE WHEN path = 'S1' THEN 1 ELSE 0 END) AS s1, "
            "SUM(CASE WHEN path = 'S2' THEN 1 ELSE 0 END) AS s2, "
            "SUM(CASE WHEN path = 'BLOCKED' THEN 1 ELSE 0 END) AS blocked "
            "FROM traces"
        ).fetchone()
        total = int(row["total"] or 0)
        s1 = int(row["s1"] or 0)
        s2 = int(row["s2"] or 0)
        blocked = int(row["blocked"] or 0)
        p50 = 0.0
        if total > 0:
            if total % 2 == 1:
                med = self.conn.execute(
                    "SELECT latency_ms FROM traces ORDER BY latency_ms LIMIT 1 OFFSET ?",
                    (total // 2,),
                ).fetchone()
                p50 = round(float(med["latency_ms"]), 1) if med else 0.0
            else:
                meds = self.conn.execute(
                    "SELECT latency_ms FROM traces ORDER BY latency_ms LIMIT 2 OFFSET ?",
                    (total // 2 - 1,),
                ).fetchall()
                if meds:
                    p50 = round(sum(float(r["latency_ms"]) for r in meds) / len(meds), 1)
        return {"total": total, "s1": s1, "s2": s2, "blocked": blocked, "p50_ms": p50}

    def prune_old_records(self, *, max_traces: int = 5000, max_audit: int = 10000,
                          max_memory_idle_hours: float = 72.0) -> dict[str, int]:
        """Bound unbounded growth of traces, audit logs, and stale chat-only memory_turns."""
        removed_traces = 0
        removed_audit = 0
        removed_mem = 0
        with self._write_lock:
            if max_traces > 0:
                cur = self.conn.execute(
                    "DELETE FROM traces WHERE rowid NOT IN (SELECT rowid FROM traces ORDER BY ts DESC LIMIT ?)",
                    (max_traces,),
                )
                removed_traces = max(0, cur.rowcount)
            if max_audit > 0:
                cur = self.conn.execute(
                    "DELETE FROM audit WHERE id NOT IN (SELECT id FROM audit ORDER BY id DESC LIMIT ?)",
                    (max_audit,),
                )
                removed_audit = max(0, cur.rowcount)
            if max_memory_idle_hours > 0:
                cutoff = time.time() - max_memory_idle_hours * 3600.0
                cur = self.conn.execute(
                    "DELETE FROM memory_turns WHERE session_id IN ("
                    "SELECT session_id FROM memory_turns GROUP BY session_id HAVING MAX(ts) <= ?)",
                    (cutoff,),
                )
                removed_mem = max(0, cur.rowcount)
            self.conn.commit()
        return {"traces": removed_traces, "audit": removed_audit, "memory_turns": removed_mem}

    # ---- audit -----------------------------------------------------------------------
    def audit(self, action: str, detail: str) -> None:
        with self._write_lock:
            self.conn.execute("INSERT INTO audit (ts, action, detail) VALUES (?, ?, ?)",
                              (time.time(), action, detail))
            self.conn.commit()

    def audit_log(self, limit: int = 50) -> list[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM audit ORDER BY id DESC LIMIT ?", (limit,)).fetchall()

    # ---- feedback & knowledge gaps ---------------------------------------------------
    def add_feedback(
        self,
        trace_id: str,
        rating: int,
        *,
        comment: str = "",
        session_id: str = "",
        question: str = "",
        answer: str = "",
    ) -> int:
        from quycheneu.guardrails.pii import redact

        r_val = 1 if rating >= 0 else -1
        c_clean = redact(comment.strip())[:600]
        q_clean = redact(question.strip())[:500]
        a_clean = redact(answer.strip())[:1000]
        with self._write_lock:
            existing = self.conn.execute(
                "SELECT id FROM feedback WHERE trace_id = ? AND session_id = ?",
                (trace_id, session_id),
            ).fetchone()
            if existing is not None:
                self.conn.execute(
                    "UPDATE feedback SET rating = ?, comment = ?, created_at = ? WHERE id = ?",
                    (r_val, c_clean, time.time(), existing["id"]),
                )
                self.conn.commit()
                return int(existing["id"])
            cur = self.conn.execute(
                "INSERT INTO feedback (trace_id, session_id, rating, comment, question, answer, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?)",
                (trace_id, session_id, r_val, c_clean, q_clean, a_clean, time.time()),
            )
            self.conn.commit()
            return int(cur.lastrowid)

    def feedback_summary(self) -> dict[str, int | float]:
        row = self.conn.execute(
            "SELECT COUNT(*) AS total, "
            "SUM(CASE WHEN rating > 0 THEN 1 ELSE 0 END) AS up_cnt, "
            "SUM(CASE WHEN rating < 0 THEN 1 ELSE 0 END) AS down_cnt "
            "FROM feedback"
        ).fetchone()
        total = int(row["total"] or 0)
        up = int(row["up_cnt"] or 0)
        down = int(row["down_cnt"] or 0)
        return {
            "total": total,
            "thumbs_up": up,
            "thumbs_down": down,
            "satisfaction_rate": round(up / total, 4) if total else 0.0,
        }

    def list_knowledge_gaps(self, limit: int = 80) -> list[dict]:
        """Aggregate IDK traces, G2-trimmed answers, and thumbs-down feedback for Admin Data Flywheel."""
        fb_rows = self.conn.execute(
            "SELECT f.trace_id, f.rating, f.comment, f.question AS fb_q, f.answer AS fb_a, f.created_at, "
            "t.ts, t.question AS tr_q, t.answer AS tr_a, t.path, t.intent, t.grounding_score, t.is_idk, t.g2_trimmed "
            "FROM feedback f LEFT JOIN traces t ON t.trace_id = f.trace_id "
            "WHERE f.rating < 0 ORDER BY f.created_at DESC LIMIT ?",
            (limit,),
        ).fetchall()
        tr_rows = self.conn.execute(
            "SELECT trace_id, ts, question, answer, path, intent, grounding_score, is_idk, g2_trimmed "
            "FROM traces WHERE path != 'BLOCKED' AND (is_idk = 1 OR g2_trimmed = 1 OR "
            "(grounding_score IS NOT NULL AND grounding_score < 0.7)) "
            "ORDER BY ts DESC LIMIT ?",
            (limit,),
        ).fetchall()

        merged: dict[str, dict] = {}
        for r in fb_rows:
            tid = r["trace_id"]
            reasons = ["thumbs_down"]
            if r["is_idk"]:
                reasons.append("idk")
            if r["g2_trimmed"] or (r["grounding_score"] is not None and float(r["grounding_score"]) < 0.7):
                reasons.append("g2_trimmed")
            merged[tid] = {
                "trace_id": tid,
                "ts": float(r["created_at"] or r["ts"] or 0.0),
                "question": (r["tr_q"] or r["fb_q"] or "").strip(),
                "answer": (r["tr_a"] or r["fb_a"] or "").strip(),
                "path": r["path"] or "S2",
                "intent": r["intent"] or "explain",
                "grounding_score": round(float(r["grounding_score"]), 3) if r["grounding_score"] is not None else None,
                "comment": r["comment"] or "",
                "reasons": reasons,
            }
        for r in tr_rows:
            tid = r["trace_id"]
            reasons = []
            if r["is_idk"]:
                reasons.append("idk")
            if r["g2_trimmed"] or (r["grounding_score"] is not None and float(r["grounding_score"]) < 0.7):
                reasons.append("g2_trimmed")
            if tid in merged:
                for rs in reasons:
                    if rs not in merged[tid]["reasons"]:
                        merged[tid]["reasons"].append(rs)
            else:
                merged[tid] = {
                    "trace_id": tid,
                    "ts": float(r["ts"] or 0.0),
                    "question": (r["question"] or "").strip(),
                    "answer": (r["answer"] or "").strip(),
                    "path": r["path"] or "S2",
                    "intent": r["intent"] or "explain",
                    "grounding_score": round(float(r["grounding_score"]), 3) if r["grounding_score"] is not None else None,
                    "comment": "",
                    "reasons": reasons,
                }
        return sorted(merged.values(), key=lambda x: -x["ts"])[:limit]

    # ---- citation preview & orphaned personal sessions -------------------------------
    def get_page_chunks(self, doc_id: int, page: int) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT id, page, topic, text FROM chunks WHERE doc_id = ? AND page = ? ORDER BY id",
            (doc_id, page),
        ).fetchall()

    def get_doc_page_count(self, doc_id: int) -> int:
        row = self.conn.execute("SELECT MAX(page) AS mp FROM chunks WHERE doc_id = ?", (doc_id,)).fetchone()
        return int(row["mp"] or 1) if row else 1

    def list_active_personal_sessions(self) -> list[dict]:
        rows = self.conn.execute(
            "SELECT d.session_id, COUNT(d.id) AS doc_count, MAX(d.created_at) AS last_doc_ts, "
            "(SELECT MAX(m.ts) FROM memory_turns m WHERE m.session_id = d.session_id) AS last_mem_ts "
            "FROM documents d "
            "WHERE d.active = 1 AND d.kind = 'personal' AND d.session_id IS NOT NULL "
            "GROUP BY d.session_id ORDER BY last_doc_ts DESC"
        ).fetchall()
        out = []
        for r in rows:
            last_activity = max(float(r["last_doc_ts"] or 0.0), float(r["last_mem_ts"] or 0.0))
            out.append({
                "session_id": r["session_id"],
                "doc_count": int(r["doc_count"]),
                "last_activity": last_activity,
            })
        return out

    def stale_personal_sessions(self, max_idle_hours: float = 12.0) -> list[str]:
        cutoff = time.time() - max(0.0, max_idle_hours) * 3600.0
        return [
            s["session_id"]
            for s in self.list_active_personal_sessions()
            if s["last_activity"] <= cutoff
        ]

    # ---- conversation memory ---------------------------------------------------------
    def add_memory_turn(self, session_id: str, turn, *, max_turns: int = 5) -> None:
        import json
        from quycheneu.guardrails.pii import redact

        with self._write_lock:
            self.conn.execute(
                "INSERT INTO memory_turns (session_id, ts, question, resolved_question, answer, intent, path, citations) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    session_id,
                    turn.ts,
                    redact(turn.question),
                    redact(turn.resolved_question),
                    redact(turn.answer),
                    turn.intent,
                    turn.path,
                    json.dumps(turn.citations, ensure_ascii=False),
                ),
            )
            self.conn.execute(
                "DELETE FROM memory_turns WHERE session_id = ? AND id NOT IN "
                "(SELECT id FROM memory_turns WHERE session_id = ? ORDER BY id DESC LIMIT ?)",
                (session_id, session_id, max_turns),
            )
            self.conn.commit()

    def load_memory_turns(self, session_id: str, limit: int = 5) -> list:
        import json
        from quycheneu.memory import Turn

        rows = self.conn.execute(
            "SELECT question, resolved_question, answer, intent, path, citations, ts "
            "FROM memory_turns WHERE session_id = ? ORDER BY id DESC LIMIT ?",
            (session_id, limit),
        ).fetchall()
        return [
            Turn(
                question=r["question"],
                resolved_question=r["resolved_question"],
                answer=r["answer"],
                intent=r["intent"],
                path=r["path"],
                citations=json.loads(r["citations"]),
                ts=r["ts"],
            )
            for r in reversed(rows)
        ]

    def clear_memory_turns(self, session_id: str | None = None) -> None:
        with self._write_lock:
            if session_id:
                self.conn.execute("DELETE FROM memory_turns WHERE session_id = ?", (session_id,))
            else:
                self.conn.execute("DELETE FROM memory_turns")
            self.conn.commit()

    def list_memory_sessions(self) -> list[sqlite3.Row]:
        return self.conn.execute(
            "SELECT session_id, COUNT(*) AS turns, MAX(ts) AS last_ts "
            "FROM memory_turns GROUP BY session_id ORDER BY last_ts DESC"
        ).fetchall()
