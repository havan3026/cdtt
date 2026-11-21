"""SQLite storage: documents, page-aware chunks (FTS5 full-text index), facts and an audit log.

Embedded and serverless, so the whole project installs with one command on a student laptop.
"""

from __future__ import annotations

import re
import sqlite3
import time
from pathlib import Path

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
    topic TEXT                       -- nearest heading, e.g. "Deadlock"
);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(text, content='chunks', content_rowid='id',
    tokenize='porter unicode61');
CREATE TRIGGER IF NOT EXISTS chunks_ai AFTER INSERT ON chunks BEGIN
    INSERT INTO chunks_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS chunks_ad AFTER DELETE ON chunks BEGIN
    INSERT INTO chunks_fts(chunks_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;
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
    steps TEXT NOT NULL              -- JSON list of {name, detail, ms}, PII-redacted
);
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

_WORD = re.compile(r"\w+")
STOPWORDS = frozenset({
    "a", "an", "the", "of", "to", "in", "on", "for", "and", "or", "is", "are", "was", "were", "be",
    "been", "my", "me", "i", "you", "your", "what", "which", "who", "whom", "when", "where", "why",
    "how", "does", "do", "did", "from", "with", "by", "as", "at", "it", "its", "this", "that", "these",
    "those", "can", "could", "should", "would", "please", "tell", "give", "show", "about", "explain",
    "describe",
    "là", "của", "và", "có", "các", "những", "một", "cho", "được", "trong", "khi",
    "nào", "gì", "thế", "bao", "nhiêu", "không", "tôi", "bạn", "thì",
    "em", "mình", "tớ", "muốn", "biết", "vậy", "nhỉ", "nhé", "ơi", "ạ", "còn", "sao",
})


def tokens(text: str) -> list[str]:
    return [w.lower() for w in _WORD.findall(text)]


def content_tokens(text: str) -> list[str]:
    toks = [w for w in tokens(text) if w not in STOPWORDS and len(w) > 1]
    # Giữ lại chữ cái điểm viết hoa đứng riêng (ví dụ "điểm A", "loại B")
    for m in re.finditer(r"(?<!\w)[A-F](?!\w)", text):
        toks.append(m.group(0).lower())
    return toks

class Database:
    def __init__(self, path: Path | str):
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(self.path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)
        self._migrate()

    def close(self) -> None:
        """Close the underlying SQLite connection cleanly (important on Windows to avoid WinError 32)."""
        try:
            self.conn.close()
        except Exception:
            pass

    def _migrate(self) -> None:
        """Add columns introduced after a database was created (older ~/.quycheneu libraries)."""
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
        ]
        for table, column, decl in migrations:
            cols = {r["name"] for r in self.conn.execute(f"PRAGMA table_info({table})")}
            if column not in cols:
                self.conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {decl}")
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
        self.conn.commit()

    # ---- documents -------------------------------------------------------------------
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
        self.conn.executemany(
            "INSERT INTO chunks (doc_id, page, text, topic) VALUES (?, ?, ?, ?)",
            [(doc_id, c[0], c[1], c[2] if len(c) > 2 else None) for c in chunks],
        )
        self.conn.commit()

    def search(self, query: str, k: int = 5, *, course: str | None = None, kind: str | None = None,
               doc_title: str | None = None, semester: int | None = None,
               topic: str | None = None, session_id: str | None = None,
               cohort: int | None = None) -> list[Chunk]:
        """BM25 full-text search with metadata filters, session isolation, and version/cohort prioritization."""
        from quycheneu.decision.text import normalize_student_query
        from quycheneu.versioning import detect_cohorts, detect_explicit_doc_or_year

        query = normalize_student_query(query)
        terms = content_tokens(query)
        if not terms:
            return []
        cohorts = [cohort] if cohort is not None else detect_cohorts(query)
        target_cohort = cohorts[0] if len(cohorts) == 1 else None
        explicit_doc, explicit_year = detect_explicit_doc_or_year(query)

        # When filtering by a specific cohort, strip cohort tokens ('k60', 'k66') from FTS terms so they don't
        # dilute BM25 ranking inside the regulation text (which doesn't repeat 'K60'/'K66' in every article).
        if target_cohort is not None:
            stripped = [t for t in terms if not re.fullmatch(r"k?\d{2}", t) and t != "khóa"]
            if stripped:
                terms = stripped

        parts = [f'"{t}"' for t in dict.fromkeys(terms)]
        # Vietnamese words are made of several syllables ("tín chỉ", "học phần"): adjacent syllable pairs
        # are added as phrase terms so that BM25 prefers chunks that contain the whole word/phrase.
        words = tokens(query)
        for a, b in zip(words, words[1:]):
            if len(a) > 1 and len(b) > 1 and a not in STOPWORDS and b not in STOPWORDS:
                parts.append(f'"{a} {b}"')
        # Vietnamese academic synonym expansion (bridges informal student phrasing <-> formal regulation wording)
        q_lower = query.lower()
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
            (("song bằng", "song ngành", "2 bằng", "hai bằng", "ngành 2", "ngành thứ 2", "ngành thứ hai",
              "2 ngành", "hai ngành", "học 2 ngành", "học hai ngành", "chương trình thứ 2",
              "văn bằng 2", "văn bằng thứ hai", "bằng thứ 2"),
             ('"học cùng lúc hai chương trình"', '"chương trình thứ hai"', '"văn bằng 2"')),
            (("nghỉ tạm", "tạm nghỉ", "tạm dừng học", "bảo lưu"),
             ('"nghỉ học tạm thời"', '"bảo lưu kết quả"')),
            (("chuyển trường",),
             ('"chuyển trường (chuyển đến)"', '"chuyển trường (chuyển đi)"', '"phòng 211"')),
            (("chuyển ngành",),
             ('"chuyển ngành chương trình đào tạo"', '"phòng 211"')),
            (("đầu ra tiếng anh", "đầu ra ngoại ngữ", "chứng chỉ tiếng anh"),
             ('"chuẩn đầu ra ngoại ngữ"', '"chuẩn đầu ra tiếng anh"', '"khung năng lực ngoại ngữ"')),
            (("đổi chứng chỉ tiếng anh", "quy đổi chứng chỉ tiếng anh", "chuyển đổi chứng chỉ tiếng anh",
              "đổi chứng chỉ ngoại ngữ", "đổi tiếng anh"),
             ('"chuyển đổi tín chỉ các học phần tiếng anh"', '"công nhận kết quả học tập"', '"chuẩn đầu ra ngoại ngữ"')),
            (("đầu ra tin học", "chứng chỉ tin học", "mos", "ic3"),
             ('"chuẩn đầu ra tin học"', '"tin học đại cương"')),
            (("phúc khảo", "xem lại điểm", "sai điểm", "nhầm điểm", "khiếu nại điểm"),
             ('"phúc khảo"', '"thắc mắc về điểm"', '"psc-uis"')),
            (("thi bù", "vắng thi", "ốm không đi thi", "xin hoãn thi"),
             ('"hoãn thi"', '"thi bổ sung"', '"kỳ thi phụ"')),
            (("học bổng", "hbkk", "hbkkht"),
             ('"học bổng khuyến khích học tập"', '"điều kiện xét cấp học bổng"',
              '"điểm rèn luyện từ loại khá"', '"15 tín chỉ"')),
            (("kltn", "khóa luận"),
             ('"khóa luận tốt nghiệp"', '"thực tập tốt nghiệp"', '"chuyên đề thực tập"')),
            (("đổi tín chỉ", "chuyển tín chỉ", "bảo lưu điểm"),
             ('"công nhận kết quả học tập"', '"chuyển đổi tín chỉ"', '"miễn học"')),
            (("đạo văn", "sao chép", "turnitin"),
             ('"liêm chính học thuật"', '"mức độ trùng lặp"')),
            (("liên lạc", "số máy", "tổng đài"),
             ('"liên hệ"', '"điện thoại"', '"email"')),
            (("học phí",),
             ('"học phí đại học chính quy"', '"18 triệu đồng"', '"25 triệu đồng"', '"lộ trình tăng học phí"')),
            (("điểm chữ", "thang điểm chữ", "quy đổi điểm", "bảng điểm chữ", "qua môn", "đạt môn"),
             ('"thang điểm chữ"', '"thang điểm 10"', '"thang điểm 4"', '"loại đạt"', '"điểm học phần"')),
        )
        if (
            re.search(r"\b(?:được|đạt|bị|điểm)\s+(?:a\+|b\+|c\+|d\+|[a-df])(?![\w+])", q_lower)
            and not re.search(r"\b(?:khoản\s+\d|điều\s+\d|rèn luyện|tốt nghiệp)\b", q_lower)
        ):
            parts.extend(['"thang điểm chữ"', '"thang điểm 10"', '"thang điểm 4"', '"loại đạt"', '"điểm học phần"'])
        if "xếp loại" in q_lower and "tốt nghiệp" in q_lower:
            parts.extend(['"hạng tốt nghiệp"', '"điểm trung bình"', '"xuất sắc"'])
        if "điều kiện" in q_lower and "tốt nghiệp" in q_lower:
            parts.extend([
                '"được xét và công nhận tốt nghiệp"', '"đủ các điều kiện sau"',
                '"tích lũy đủ học phần"', '"chuẩn đầu ra ngoại ngữ"', '"giáo dục quốc phòng"',
            ])
        if "tín chỉ" in q_lower and "học bổng" in q_lower:
            parts.extend([
                '"tổng số tín chỉ"', '"15 tín chỉ"', '"12 tín chỉ"',
                '"lớn hơn hoặc bằng 15 tín chỉ"', '"lớn hơn hoặc bằng 12 tín chỉ"',
                '"đăng ký theo học"', '"năm thứ nhất"',
            ])
        for triggers, expansions in synonym_rules:
            if any(tr in q_lower for tr in triggers):
                parts.extend(expansions)
        match = " OR ".join(dict.fromkeys(parts))

        base_sql = (
            "SELECT c.id, c.doc_id, c.page, c.text, c.topic, d.title, d.course, d.kind, "
            "d.doc_number, d.audience, d.validity_status, d.cohort_from, d.cohort_to, d.relation_type, d.related_doc, "
            "d.effective_date, bm25(chunks_fts) AS rank "
            "FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid JOIN documents d ON d.id = c.doc_id "
            "WHERE chunks_fts MATCH ? AND d.active = 1 AND (d.session_id IS NULL OR d.session_id = ?)"
        )
        params: list = [match, session_id or ""]
        if course:
            base_sql += " AND lower(d.course) = lower(?)"
            params.append(course)
        if kind:
            base_sql += " AND d.kind = ?"
            params.append(kind)
        if doc_title:
            base_sql += " AND lower(d.title) LIKE lower(?)"
            params.append(f"%{doc_title}%")
        if semester is not None:
            base_sql += " AND d.semester = ?"
            params.append(semester)
        if topic:
            base_sql += " AND lower(c.topic) LIKE lower(?)"
            params.append(f"%{topic}%")

        rows: list[sqlite3.Row] = []
        if target_cohort is not None:
            # First query specifically inside documents whose cohort range covers target_cohort
            cohort_sql = (
                base_sql
                + " AND d.cohort_from IS NOT NULL AND d.cohort_from <= ? AND d.cohort_to >= ?"
                + " AND d.validity_status IN ('active', 'cohort_bound') ORDER BY rank LIMIT ?"
            )
            rows = list(self.conn.execute(cohort_sql, [*params, target_cohort, target_cohort, k * 2]).fetchall())

        if len(rows) < k:
            seen_ids = {r["id"] for r in rows}
            more = self.conn.execute(base_sql + " ORDER BY rank LIMIT ?", [*params, max(k * 6, 30)]).fetchall()
            rows.extend(r for r in more if r["id"] not in seen_ids)
        if not rows:
            return []

        def _version_tier(r: sqlite3.Row) -> int:
            status = r["validity_status"] or "active"
            c_from, c_to = r["cohort_from"], r["cohort_to"]
            doc_num = (r["doc_number"] or "").lower()
            title_l = (r["title"] or "").lower()

            # 1. Explicit document number or year requested in query
            if explicit_doc and (explicit_doc in doc_num or explicit_doc in title_l):
                return 0
            if explicit_year and explicit_year in title_l:
                return 0

            # 2. Specific cohort requested (e.g. K60 vs K66)
            if target_cohort is not None:
                if c_from is not None and c_to is not None:
                    if c_from <= target_cohort <= c_to:
                        # Prefer active over superseded within the same cohort range (e.g. K66 -> QĐ 712 over QĐ 368)
                        return 0 if status in ("active", "cohort_bound") else 2
                    return 4  # Mismatched cohort range (e.g. K54-60 doc when asking for K66, or K63+ doc when asking for K60)
                return 1 if status == "active" else 2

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
            title_l = (r["title"] or "").lower()
            aud_l = (r["audience"] or "").lower()

            if explicit_doc and (explicit_doc in doc_num or explicit_doc in title_l):
                return 0

            # 1. AEP / Tiên tiến / Chất lượng cao / POHE
            if any(k in aud_l or k in title_l for k in ("aep", "tiên tiến", "pohe", "clc")):
                if any(k in q_lower for k in ("aep", "tiên tiến", "chất lượng cao", "clc", "pohe", "phân tích kinh doanh")):
                    return 0
                return 1

            # 2. Sau đại học / Thạc sĩ
            if any(k in aud_l or k in title_l for k in ("thạc sĩ", "sau đại học", "luận văn", "lvths")):
                if any(k in q_lower for k in ("thạc sĩ", "cao học", "sau đại học", "luận văn", "đề án tốt nghiệp", "đề án thạc sĩ")):
                    return 0
                return 1

            # 3. Văn bằng 2
            if "văn bằng 2" in aud_l or "vb2" in title_l:
                if any(k in q_lower for k in ("văn bằng 2", "bằng thứ hai", "bằng thứ 2", "vb2")):
                    return 0
                return 1

            # 4. Giảng viên / Đơn vị đào tạo (biên soạn giáo trình / mở ngành)
            if "giảng viên & đơn vị" in aud_l or "mở ngành" in aud_l:
                if any(k in q_lower for k in ("giáo trình", "biên soạn", "mở ngành", "thẩm định", "tài liệu giảng dạy", "giảng viên")):
                    return 0
                return 1

            # 5. Văn bản hành chính nội bộ / chuyên ngành hẹp của Bộ GD&ĐT (TTHC nội bộ 1709, CSDL 1645,
            #    Chuẩn CTĐT Môi trường 2333, Lưu trữ hồ sơ TT 08, Tư vấn học đường TT 18)
            if any(k in title_l for k in ("qd_1709", "qd_1645", "qd-2333", "thong_tu_08", "thong_tu_18")):
                if any(
                    k in q_lower
                    for k in (
                        "1709", "1645", "2333", "thông tư 08", "thông tư 18", "hành chính nội bộ",
                        "cơ sở dữ liệu", "dữ liệu mở", "môi trường", "lưu trữ", "tư vấn học đường",
                        "công tác xã hội",
                    )
                ):
                    return 0
                return 1

            return 0

        q_term_set = set(terms)

        def _title_rank(r: sqlite3.Row) -> float:
            """Boost documents whose title directly matches the query's core topic tokens."""
            title_toks = set(content_tokens((r["title"] or "").replace("_", " ").replace(".", " ")))
            common = len(q_term_set & title_toks)
            return float(r["rank"]) - (3.5 * common if common >= 2 else (1.5 if common == 1 and len(q_term_set) <= 2 else 0.0))

        ranked = sorted(rows, key=lambda r: (_version_tier(r), _audience_penalty(r), _title_rank(r)))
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
                if any(num in (r["doc_number"] or "") or num in r["title"] for num in amending_nums):
                    if r["id"] not in picked_ids:
                        picked = [r] + picked[:-1]
                        picked_ids.add(r["id"])
                        break

        noted_docs: set[int] = set()

        def _format_chunk_text(r: sqlite3.Row) -> str:
            from quycheneu.versioning import extract_version_metadata

            c_from, c_to = r["cohort_from"], r["cohort_to"]
            doc_num = r["doc_number"] or r["title"]
            vm = extract_version_metadata(r["title"])
            if c_from is not None and c_to is not None:
                if c_to < 90:
                    ks = ", ".join(f"K{c}" for c in range(c_from, c_to + 1))
                    cohort_info = f"Áp dụng cho khóa K{c_from}–K{c_to} ({ks})"
                else:
                    ks = ", ".join(f"K{c}" for c in range(c_from, 69))
                    cohort_info = f"Áp dụng từ khóa K{c_from} trở đi ({ks})"
                include_note = bool(vm.note and (target_cohort is not None or len(cohorts) > 1) and r["doc_id"] not in noted_docs)
                if include_note:
                    noted_docs.add(r["doc_id"])
                note_line = f"\n{vm.note}" if include_note else ""
                return f"[Văn bản: {doc_num} | {cohort_info}]{note_line}\n{r['text']}"
            return r["text"]

        return [
            Chunk(
                id=r["id"],
                doc_id=r["doc_id"],
                doc_title=r["title"],
                page=r["page"],
                text=_format_chunk_text(r),
                course=r["course"],
                kind=r["kind"],
                score=-float(r["rank"]) + (100.0 if _version_tier(r) == 0 else 0.0),
                topic=r["topic"],
            )
            for r in picked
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
        terms = content_tokens(query)
        if not terms:
            return []
        match = " OR ".join(f'"{t}"' for t in dict.fromkeys(terms))
        rows = self.conn.execute(
            "SELECT DISTINCT d.doc_number, d.title, d.cohort_from, d.cohort_to, d.validity_status "
            "FROM chunks_fts JOIN chunks c ON c.id = chunks_fts.rowid JOIN documents d ON d.id = c.doc_id "
            "WHERE chunks_fts MATCH ? AND d.active = 1 AND d.cohort_from IS NOT NULL "
            "AND d.validity_status IN ('active', 'cohort_bound') "
            "AND d.relation_type IN ('replaces', 'replaced_by') "
            "ORDER BY bm25(chunks_fts) LIMIT 12",
            (match,),
        ).fetchall()
        has_old = any((r["cohort_to"] or 99) < 63 for r in rows)
        has_current = any((r["cohort_from"] or 0) >= 63 and r["validity_status"] == "active" for r in rows)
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
        self.conn.execute(
            "INSERT OR REPLACE INTO traces (trace_id, ts, question, path, intent, confidence, latency_ms, "
            "llm_calls, llm_tokens, steps) VALUES (:trace_id, :ts, :question, :path, :intent, :confidence, "
            ":latency_ms, :llm_calls, :llm_tokens, :steps)", row)
        self.conn.commit()

    def get_trace(self, trace_id: str) -> sqlite3.Row | None:
        """Exact id, or a unique prefix (like git short hashes)."""
        rows = self.conn.execute("SELECT * FROM traces WHERE trace_id LIKE ? ORDER BY ts DESC LIMIT 2",
                                 (f"{trace_id}%",)).fetchall()
        return rows[0] if len(rows) == 1 else None

    def recent_traces(self, limit: int = 20) -> list[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM traces ORDER BY ts DESC LIMIT ?", (limit,)).fetchall()

    # ---- audit -----------------------------------------------------------------------
    def audit(self, action: str, detail: str) -> None:
        self.conn.execute("INSERT INTO audit (ts, action, detail) VALUES (?, ?, ?)",
                          (time.time(), action, detail))
        self.conn.commit()

    def audit_log(self, limit: int = 50) -> list[sqlite3.Row]:
        return self.conn.execute("SELECT * FROM audit ORDER BY id DESC LIMIT ?", (limit,)).fetchall()

    # ---- conversation memory ---------------------------------------------------------
    def add_memory_turn(self, session_id: str, turn, *, max_turns: int = 5) -> None:
        import json
        from quycheneu.guardrails.pii import redact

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
