"""Ingestion pipeline: parse → classify → PII check → (encrypt) → chunk → index → extract facts."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path

from quycheneu.graph import KnowledgeGraph
from quycheneu.guardrails.pii import redact
from quycheneu.ingest.chunker import chunk_with_topics
from quycheneu.ingest.classify import classify_document
from quycheneu.ingest.facts import extract_facts
from quycheneu.ingest.parsers import parse
from quycheneu.library import detect_semester
from quycheneu.storage import Database
from quycheneu.vault import Vault

PERSONAL_TYPES = {"marksheet", "certificate", "timetable"}


@dataclass
class IngestResult:
    doc_id: int
    title: str
    doc_type: str
    kind: str
    sensitive: bool
    chunks: int
    facts: int
    duplicate: bool = False
    session_id: str | None = None


def ingest_file(path: Path, db: Database, vault: Vault, *, course: str | None = None,
                semester: int | None = None, kind: str | None = None,
                session_id: str | None = None, title: str | None = None,
                rebuild_graph: bool = True) -> IngestResult:
    """Ingest a document into two distinct tiers:

    - kind='library' (Admin regulation documents): public, not encrypted into Vault; official unit contacts
      (OFFICIAL_CONTACTS) are kept intact while private personal PII is redacted.
    - kind='personal' (Student personal documents): encrypted into Vault, scoped to `session_id`, and
      automatically deactivated when the user session ends.
    """
    path = Path(path)
    raw = path.read_bytes()
    sha = hashlib.sha256(raw).hexdigest()
    doc_title = title.strip() if (title and title.strip()) else path.stem
    doc_type = classify_document(doc_title, "")
    eff_kind = kind or ("personal" if (session_id or doc_type in PERSONAL_TYPES) else "library")
    eff_session = session_id if eff_kind == "personal" else None
    lookup_hash = f"{sha}#{eff_session}" if eff_session else sha

    if (existing := db.find_by_hash(lookup_hash, session_id=eff_session)) is not None:
        row = db.get_document(existing)
        return IngestResult(existing, row["title"], row["doc_type"], row["kind"], bool(row["sensitive"]),
                            0, 0, duplicate=True, session_id=eff_session)

    pages = parse(path)
    full_text = "\n".join(t for _, t in pages)
    doc_type = classify_document(doc_title, full_text)
    kind = kind or ("personal" if (session_id or doc_type in PERSONAL_TYPES) else "library")
    eff_session = session_id if kind == "personal" else None
    lookup_hash = f"{sha}#{eff_session}" if eff_session else sha

    # Admin library documents are public (sensitive=False); personal documents are encrypted in Vault.
    sensitive = kind == "personal"

    vault_file = None
    if sensitive:
        # Dùng khóa theo lookup_hash để 2 phiên tải cùng 1 file không ghi đè hoặc xóa nhầm file Vault của nhau
        vault_key = hashlib.sha256(lookup_hash.encode("utf-8")).hexdigest()[:20]
        vault_file = vault.put(vault_key, raw)
    # Redact private PII from chunks while preserving official unit/work contacts in public regulations
    pages = [(p, redact(t, strict_personal=(kind == "personal"))) for p, t in pages]

    stored_path = (f"{doc_title}{path.suffix}" if title else path.name) if sensitive else str(path.resolve())
    version_kwargs: dict = {}
    if kind == "library":
        from quycheneu.versioning import extract_version_metadata

        vm = extract_version_metadata(doc_title, full_text)
        version_kwargs = {
            "doc_number": vm.doc_number,
            "issued_date": vm.issued_date,
            "effective_date": vm.effective_date,
            "audience": vm.audience,
            "cohort_from": vm.cohort_from,
            "cohort_to": vm.cohort_to,
            "validity_status": vm.validity_status,
            "relation_type": vm.relation_type,
            "related_doc": vm.related_doc,
        }
    doc_id = db.add_document(title=doc_title, path=stored_path, sha256=lookup_hash, kind=kind, doc_type=doc_type,
                             course=course, sensitive=sensitive, vault_file=vault_file,
                             semester=semester if semester is not None else detect_semester(str(path)),
                             session_id=eff_session, **version_kwargs)
    doc_row = db.get_document(doc_id)
    v_status = doc_row["validity_status"] if doc_row else "active"
    chunks = chunk_with_topics(pages)
    db.add_chunks(doc_id, chunks)
    if (
        db.hybrid_search in ("on", "1", "true", "yes")
        or (db.hybrid_search == "auto" and db.vector_index.is_available() and db.vector_index.indexed_count() > 0)
    ):
        db.build_vector_index(session_id=eff_session)
    facts = extract_facts(pages, kind=kind, validity_status=v_status)
    db.add_facts(doc_id, facts)
    # Chỉ cập nhật Knowledge Graph dùng chung cho tài liệu không gắn phiên để tránh rò rỉ giữa các phiên
    if eff_session is None and rebuild_graph:
        KnowledgeGraph(db).rebuild()
    db.audit("ingest", f"{doc_title} type={doc_type} kind={kind} sensitive={sensitive} "
                       f"session={eff_session or 'global'} chunks={len(chunks)}")
    return IngestResult(doc_id, doc_title, doc_type, kind, sensitive, len(chunks), len(facts),
                        session_id=eff_session)
