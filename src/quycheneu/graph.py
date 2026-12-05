"""Đồ thị tri thức (Knowledge Graph) tất định cho Học vụ NEU & thư viện tài liệu.

Xây dựng trực tiếp từ tài liệu và 7 siêu dữ liệu phiên bản trong SQLite (không cần LLM, chạy offline):

    Document –is_version_of→ Regulation –replaces/replaced_by/amends/amended_by→ Regulation
    Regulation –applies_to→ Cohort      Regulation –regulates→ Concept
    Semester –has_course→ Course –has_document→ Document –covers→ Topic
    Course –teaches→ Skill · Project –uses→ Skill · Certification –proves→ Skill

Mọi cạnh đều lưu tên tài liệu và số trang nguồn để câu trả lời từ đồ thị luôn có trích dẫn chính xác.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from quycheneu.storage import Database

# Khái niệm / chuyên đề Học vụ NEU (dùng liên kết văn bản quy chế theo chủ đề)
ACADEMIC_CONCEPTS: dict[str, str] = {
    "Xếp loại tốt nghiệp": r"\b(xếp loại tốt nghiệp|hạng tốt nghiệp)\b",
    "Chuẩn đầu ra ngoại ngữ": r"\b(chuẩn đầu ra ngoại ngữ|chuẩn ngoại ngữ|khung năng lực ngoại ngữ|toefl|ielts|toeic)\b",
    "Chuyển đổi tín chỉ": r"\b(chuyển đổi tín chỉ|công nhận kết quả học tập|ects|acca)\b",
    "Học bổng khuyến khích học tập": r"\b(học bổng khuyến khích|học bổng kkht|xét,?\s*cấp học bổng)\b",
    "Cảnh báo học tập": r"\b(cảnh báo học tập|buộc thôi học)\b",
    "Liêm chính học thuật": r"\b(liêm chính học thuật|đạo văn|mức độ trùng lặp)\b",
    "Thi kết thúc học phần": r"\b(thi kết thúc học phần|đình chỉ thi|phòng thi|phúc khảo)\b",
    "Điểm rèn luyện": r"\b(điểm rèn luyện|kết quả rèn luyện|đrl)\b",
    "Chương trình thứ hai": r"\b(chương trình thứ hai|học cùng lúc hai chương trình)\b",
    "Thực tập tốt nghiệp": r"\b(thực tập tốt nghiệp|khóa luận tốt nghiệp|chuyên đề tốt nghiệp)\b",
    "Chương trình AEP": r"\b(aep|tiên tiến|chất lượng cao|pohe)\b",
    "Đào tạo Thạc sĩ": r"\b(thạc sĩ|luận văn thạc sĩ|cao học|lvths)\b",
    "Mô hình Lecture/Seminar": r"\b(lecture|seminar)\b",
    "Tuyển sinh đại học": r"\b(tuyển sinh|đề án tuyển sinh|xét tuyển)\b",
}
_CONCEPT_RE = {name: re.compile(pattern, re.IGNORECASE) for name, pattern in ACADEMIC_CONCEPTS.items()}

# canonical skill -> regex of ways it is written (case-insensitive, giữ tương thích tài liệu tiếng Anh)
SKILLS: dict[str, str] = {
    "Python": r"\bpython\b",
    "FastAPI": r"\bfastapi\b",
    "SQL databases": r"\b(sql|postgresql|postgres|mysql|sqlite)\b",
    "normalization": r"\b(normali[sz]\w*|normal form|[123]nf|bcnf)\b",
    # not the verb ("the page number indexes the page table"): only database-index phrasings
    "indexing": r"(\bindexing\b|\b(an|the|database|hash|secondary|primary) index(es)?\b|\bb\+ ?trees?)",
    "transactions": r"\b(transactions?|acid|atomicity|durability)\b",
    "concurrency": r"\b(threads?|multithread\w*|locks?|concurren\w*|race conditions?)\b",
    "CPU scheduling": r"\b(scheduling|scheduler|round robin|fcfs|sjf)\b",
    "memory management": r"\b(paging|page tables?|segmentation|tlb)\b",
    "deadlocks": r"\b(deadlocks?|banker'?s algorithm)\b",
    "AWS": r"\b(aws|amazon web services)\b",
    "machine learning": r"\b(machine learning|ml)\b",
    "web development": r"\b(web app\w*|websites?|flask|django|react)\b",
}
_SKILL_RE = {name: re.compile(pattern, re.IGNORECASE) for name, pattern in SKILLS.items()}

SCHEMA = """
CREATE TABLE IF NOT EXISTS entities (
    id INTEGER PRIMARY KEY,
    type TEXT NOT NULL,
    name TEXT NOT NULL,
    UNIQUE(type, name)
);
CREATE TABLE IF NOT EXISTS edges (
    src INTEGER NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    rel TEXT NOT NULL,
    dst INTEGER NOT NULL REFERENCES entities(id) ON DELETE CASCADE,
    doc_title TEXT NOT NULL,
    page INTEGER NOT NULL,
    UNIQUE(src, rel, dst, doc_title, page)
);
"""

TYPE_WORDS = {
    "Project": r"\b(projects?|đồ án|khóa luận)\b",
    "Certification": r"\b(certificates?|certifications?|certified|chứng chỉ)\b",
    "Exam": r"\b(exams?|kỳ thi|lịch thi)\b",
    "Skill": r"\b(skills?|kỹ năng)\b",
    "Topic": r"\b(topics?|chủ đề|mục lục)\b",
    "Regulation": r"\b(quy chế|quyết định|quy định|văn bản|thông tư|công văn|sửa đổi|thay thế|bổ sung)\b",
    "Cohort": r"\b(khóa\s*k?\d{2}|k\d{2})\b",
}

_REL_LABELS_VI = {
    "replaces": "thay thế",
    "replaced_by": "bị thay thế bởi",
    "amends": "sửa đổi, bổ sung",
    "amended_by": "được sửa đổi, bổ sung bởi",
    "applies_to": "áp dụng cho",
    "regulates": "quy định về",
}


def find_skills(text: str) -> list[str]:
    return [name for name, rx in _SKILL_RE.items() if rx.search(text)]


def find_concepts(text: str) -> list[str]:
    return [name for name, rx in _CONCEPT_RE.items() if rx.search(text)]


@dataclass
class GraphFact:
    text: str
    refs: list[str] = field(default_factory=list)


class KnowledgeGraph:
    def __init__(self, db: Database):
        self.db = db
        self.conn = db.conn
        if not getattr(db, "_kg_schema_ready", False):
            with db._write_lock:
                if not getattr(db, "_kg_schema_ready", False):
                    self.conn.executescript(SCHEMA)
                    db._kg_schema_ready = True

    # ---- build -------------------------------------------------------------------------------
    def _entity(self, type_: str, name: str, cache: dict[tuple[str, str], int] | None = None) -> int:
        key = (type_, name)
        if cache is not None and key in cache:
            return cache[key]
        cur = self.conn.execute("INSERT OR IGNORE INTO entities (type, name) VALUES (?, ?)", (type_, name))
        if cur.lastrowid and cur.rowcount == 1:
            eid = int(cur.lastrowid)
        else:
            eid = int(
                self.conn.execute("SELECT id FROM entities WHERE type = ? AND name = ?", (type_, name)).fetchone()[0]
            )
        if cache is not None:
            cache[key] = eid
        return eid

    def _edge(self, src: int, rel: str, dst: int, doc: str, page: int,
              pending: set[tuple[int, str, int, str, int]] | None = None) -> None:
        if pending is not None:
            pending.add((src, rel, dst, doc, page))
            return
        self.conn.execute("INSERT OR IGNORE INTO edges (src, rel, dst, doc_title, page) VALUES (?, ?, ?, ?, ?)",
                          (src, rel, dst, doc, page))

    def rebuild(self) -> dict[str, int]:
        """Recompute the whole graph from active global documents, chunks and facts. Returns entity counts per type."""
        with self.db._write_lock:
            self.conn = self.db.conn
            self.conn.execute("DELETE FROM edges")
            self.conn.execute("DELETE FROM entities")

            ecache: dict[tuple[str, str], int] = {}
            pending_edges: set[tuple[int, str, int, str, int]] = set()

            # 1. Cạnh phiên bản văn bản quy chế NEU: Regulation, Cohort, và quan hệ sửa đổi/thay thế
            doc_reg_map: dict[str, int] = {}
            doc_rows = self.conn.execute(
                "SELECT title, doc_number, cohort_from, cohort_to, relation_type, related_doc "
                "FROM documents WHERE active = 1 AND session_id IS NULL ORDER BY id"
            ).fetchall()
            for d in doc_rows:
                doc_ent = self._entity("Document", d["title"], ecache)
                doc_num = (d["doc_number"] or "").strip()
                if doc_num:
                    reg_ent = self._entity("Regulation", doc_num, ecache)
                    doc_reg_map[d["title"]] = reg_ent
                    self._edge(doc_ent, "is_version_of", reg_ent, d["title"], 1, pending_edges)
                    c_from, c_to = d["cohort_from"], d["cohort_to"]
                    if c_from is not None or c_to is not None:
                        if c_from and c_to and c_to < 90:
                            c_label = f"K{c_from}" if c_from == c_to else f"K{c_from}–K{c_to}"
                        elif c_from:
                            c_label = f"Từ K{c_from} trở đi"
                        else:
                            c_label = f"Đến K{c_to}"
                        self._edge(reg_ent, "applies_to", self._entity("Cohort", c_label, ecache),
                                   d["title"], 1, pending_edges)
                    rel_type = (d["relation_type"] or "").strip()
                    related = (d["related_doc"] or "").strip()
                    if rel_type and related:
                        for part in related.split(","):
                            target_name = re.sub(r"\s*\([^)]*\)", "", part).strip()
                            if target_name:
                                self._edge(reg_ent, rel_type, self._entity("Regulation", target_name, ecache),
                                           d["title"], 1, pending_edges)

            # 2. Cạnh cấu trúc thư viện, khái niệm Học vụ NEU & kỹ năng từ các đoạn văn bản
            rows = self.conn.execute(
                "SELECT c.page, c.text, c.topic, d.title, d.course, d.semester, d.doc_type FROM chunks c "
                "JOIN documents d ON d.id = c.doc_id "
                "WHERE d.active = 1 AND d.session_id IS NULL ORDER BY c.id").fetchall()
            for r in rows:
                doc = self._entity("Document", r["title"], ecache)
                course = self._entity("Course", r["course"], ecache) if r["course"] else None
                if course:
                    self._edge(course, "has_document", doc, r["title"], r["page"], pending_edges)
                if r["semester"] is not None:
                    sem = self._entity("Semester", f"Semester {r['semester']}", ecache)
                    self._edge(sem, "has_course" if course else "has_document", course or doc,
                               r["title"], r["page"], pending_edges)
                if r["topic"]:
                    topic = self._entity("Topic", r["topic"], ecache)
                    self._edge(doc, "covers", topic, r["title"], r["page"], pending_edges)
                    if course:
                        self._edge(course, "covers", topic, r["title"], r["page"], pending_edges)
                chunk_blob = f"{r['topic'] or ''}\n{r['text']}"
                reg_owner = doc_reg_map.get(r["title"], doc)
                for concept in find_concepts(chunk_blob):
                    self._edge(reg_owner, "regulates", self._entity("Concept", concept, ecache),
                               r["title"], r["page"], pending_edges)
                skills = find_skills(chunk_blob)
                if not skills:
                    continue
                if r["doc_type"] == "project" and r["topic"]:
                    owner, rel = self._entity("Project", r["topic"], ecache), "uses"
                elif r["doc_type"] == "certificate" and r["topic"]:
                    owner, rel = self._entity("Certification", r["topic"], ecache), "proves"
                elif course:
                    owner, rel = course, "teaches"
                else:
                    owner, rel = doc, "mentions"
                for s in skills:
                    self._edge(owner, rel, self._entity("Skill", s, ecache), r["title"], r["page"], pending_edges)
            courses = {name: eid for (tp, name), eid in ecache.items() if tp == "Course"}
            for f in self.db.all_facts():
                if "exam" not in f.attribute.lower():
                    continue
                exam = self._entity("Exam", f.attribute, ecache)
                for name, cid in courses.items():
                    if re.search(rf"\b{re.escape(name)}\b", f.attribute, re.IGNORECASE):
                        self._edge(exam, "for", cid, f.doc_title, f.page, pending_edges)
            if pending_edges:
                self.conn.executemany(
                    "INSERT OR IGNORE INTO edges (src, rel, dst, doc_title, page) VALUES (?, ?, ?, ?, ?)",
                    list(pending_edges),
                )
            self.conn.commit()
            return self.counts()

    # ---- read --------------------------------------------------------------------------------
    def counts(self) -> dict[str, int]:
        return {r["type"]: r["n"] for r in self.conn.execute(
            "SELECT type, COUNT(*) AS n FROM entities GROUP BY type ORDER BY type")}

    def names(self, type_: str) -> list[str]:
        return [r["name"] for r in self.conn.execute("SELECT name FROM entities WHERE type = ? ORDER BY name",
                                                     (type_,))]

    def related(self, src_type: str, rel: str, src_name: str | None = None) -> dict[str, dict[str, set[str]]]:
        """{source name: {target name: {refs}}} for edges of one relation (optionally one source)."""
        sql = ("SELECT s.name AS src, t.name AS dst, e.doc_title, e.page FROM edges e "
               "JOIN entities s ON s.id = e.src JOIN entities t ON t.id = e.dst WHERE s.type = ? AND e.rel = ?")
        params: list = [src_type, rel]
        if src_name:
            sql += " AND lower(s.name) = lower(?)"
            params.append(src_name)
        out: dict[str, dict[str, set[str]]] = {}
        for r in self.conn.execute(sql, params):
            out.setdefault(r["src"], {}).setdefault(r["dst"], set()).add(f"{r['doc_title']} p.{r['page']}")
        return out

    def neighbors(self, name: str) -> list[tuple[str, str, str, str]]:
        """(direction, relation, other entity "Type: name", ref) for an entity name, both directions."""
        q = ("SELECT 'out' AS d, e.rel, t.type || ': ' || t.name AS other, e.doc_title || ' p.' || e.page AS ref "
             "FROM edges e JOIN entities s ON s.id = e.src JOIN entities t ON t.id = e.dst "
             "WHERE lower(s.name) = lower(?) UNION "
             "SELECT 'in', e.rel, s.type || ': ' || s.name, e.doc_title || ' p.' || e.page "
             "FROM edges e JOIN entities s ON s.id = e.src JOIN entities t ON t.id = e.dst "
             "WHERE lower(t.name) = lower(?) ORDER BY 1, 2, 3")
        return [tuple(r) for r in self.conn.execute(q, (name, name))]

    # ---- answer connection questions --------------------------------------------------------
    @staticmethod
    def _merge(*maps: dict[str, dict[str, set[str]]]) -> dict[str, set[str]]:
        merged: dict[str, set[str]] = {}
        for m in maps:
            for targets in m.values():
                for t, refs in targets.items():
                    merged.setdefault(t, set()).update(refs)
        return merged

    def _owners(self, src_type: str, rel: str) -> dict[str, list[str]]:
        """{skill: [owners]} e.g. which projects use each skill."""
        out: dict[str, list[str]] = {}
        for owner, targets in self.related(src_type, rel).items():
            for skill in targets:
                out.setdefault(skill, []).append(owner)
        return out

    def lookup(self, question: str) -> list[GraphFact]:
        from quycheneu.versioning import detect_cohorts

        q = question.lower()
        courses = [c for c in self.names("Course") if re.search(rf"\b{re.escape(c.lower())}\b", q)]
        types = {t for t, rx in TYPE_WORDS.items() if re.search(rx, q)}
        skills = [s for s in self.names("Skill")
                  if _SKILL_RE.get(s, re.compile(re.escape(s), re.IGNORECASE)).search(q)]
        concepts = [c for c in self.names("Concept")
                    if _CONCEPT_RE.get(c, re.compile(re.escape(c), re.IGNORECASE)).search(q)]
        facts: list[GraphFact] = []

        # 1. Tra cứu quan hệ sửa đổi/thay thế/hiệu lực của văn bản quy chế NEU được nêu trong câu hỏi
        mentioned_regs: list[str] = []
        for reg in self.names("Regulation"):
            code = reg.split("/")[0].strip()
            if reg.lower() in q or (code.isdigit() and len(code) >= 2 and re.search(rf"(?<!\d)0*{int(code)}(?!\d)", q)):
                mentioned_regs.append(reg)
        for reg in mentioned_regs[:4]:
            rels: list[str] = []
            refs: set[str] = set()
            for direction, rel, other, ref in self.neighbors(reg):
                if rel in ("replaces", "replaced_by", "amends", "amended_by", "applies_to"):
                    target_clean = other.split(": ", 1)[-1]
                    vi_rel = _REL_LABELS_VI.get(rel, rel)
                    if direction == "out":
                        rels.append(f"{vi_rel} {target_clean}")
                    else:
                        rels.append(f"được {target_clean} {vi_rel}")
                    refs.add(ref)
            if rels:
                facts.append(GraphFact(f"Văn bản {reg}: {'; '.join(dict.fromkeys(rels))}.", sorted(refs)[:6]))

        # 2. Tra cứu các văn bản áp dụng cho khóa cụ thể (K60, K61, K66...)
        q_cohorts = detect_cohorts(question)
        if q_cohorts and ("Regulation" in types or "Cohort" in types):
            applies = self.related("Regulation", "applies_to")
            for c_num in q_cohorts:
                matched_regs, refs = [], set()
                for reg, targets in applies.items():
                    for rng, rset in targets.items():
                        m_rng = re.search(r"K(\d{2})[–-]K(\d{2})", rng)
                        m_open = re.search(r"Từ K(\d{2})", rng)
                        m_single = re.fullmatch(r"K(\d{2})", rng)
                        hit = (
                            (m_rng and int(m_rng.group(1)) <= c_num <= int(m_rng.group(2)))
                            or (m_open and c_num >= int(m_open.group(1)))
                            or (m_single and c_num == int(m_single.group(1)))
                        )
                        if hit:
                            matched_regs.append(f"{reg} ({rng})")
                            refs |= rset
                if matched_regs:
                    facts.append(GraphFact(
                        f"Các văn bản quy chế áp dụng cho khóa K{c_num}: {', '.join(sorted(matched_regs))}.",
                        sorted(refs)[:6],
                    ))

        # 3. Tra cứu các văn bản quy chế cùng điều chỉnh một chuyên đề/khái niệm học vụ NEU
        if concepts and ("Regulation" in types or not skills):
            regulates = self.related("Regulation", "regulates")
            for concept in concepts[:3]:
                owners = {reg: t[concept] for reg, t in regulates.items() if concept in t}
                if owners:
                    refs = sorted({r for rs in owners.values() for r in rs})[:6]
                    facts.append(GraphFact(
                        f"Chuyên đề '{concept}' được quy định tại các văn bản: {', '.join(sorted(owners)[:8])}.",
                        refs,
                    ))

        uses = self.related("Project", "uses")
        if "Project" in types:
            project_skills = self._merge(uses)
            owners = self._owners("Project", "uses")
            sources = [(f"the {c} course", self.related("Course", "teaches", c)) for c in courses]
            if "Certification" in types:
                sources.append(("your certificates", self.related("Certification", "proves")))
            for label, taught in sources:
                shared = sorted(set(self._merge(taught)) & set(project_skills))
                if shared:
                    refs = sorted({r for s in shared for r in self._merge(taught)[s] | project_skills[s]})
                    parts = [f"{s} (in {', '.join(sorted(owners[s]))})" for s in shared]
                    facts.append(GraphFact(f"Skills from {label} that you used in your projects: "
                                           f"{'; '.join(parts)}.", refs))
                else:
                    facts.append(GraphFact(f"No skill from {label} appears in your project write-ups."))
        if "Exam" in types:
            for exam, targets in self.related("Exam", "for").items():
                if not courses or any(c in targets for c in courses):
                    value = next((f.value for f in self.db.all_facts() if f.attribute == exam), "")
                    refs = sorted({r for v in targets.values() for r in v})
                    facts.append(GraphFact(f"{exam}: {value}.", refs))
        for c in courses:
            if "Topic" in types and "Project" not in types:
                topics = self._merge(self.related("Course", "covers", c))
                facts.append(GraphFact(f"Topics covered in {c}: {', '.join(sorted(topics))}.",
                                       sorted({r for v in topics.values() for r in v})[:6]))
            if "Skill" in types and "Project" not in types:
                taught = self._merge(self.related("Course", "teaches", c))
                facts.append(GraphFact(f"Skills taught in {c}: {', '.join(sorted(taught))}.",
                                       sorted({r for v in taught.values() for r in v})[:6]))
        for s in skills:
            where, refs = [], set()
            for type_, rel, label in [("Course", "teaches", "taught in"), ("Project", "uses", "used in"),
                                      ("Certification", "proves", "proven by")]:
                owners = {o: t[s] for o, t in self.related(type_, rel).items() if s in t}
                if owners:
                    where.append(f"{label} {', '.join(sorted(owners))}")
                    refs |= {r for rs in owners.values() for r in rs}
            if where:
                facts.append(GraphFact(f"{s} is {'; '.join(where)}.", sorted(refs)))
        return facts
