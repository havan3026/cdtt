"""Tests for Regulation Document Versioning, Cohort Disambiguation (K60 vs K66), and Clarification Flow."""

from __future__ import annotations

import os
from pathlib import Path

from quycheneu.app import build_app
from quycheneu.config import DEMO_DIR, Settings
from quycheneu.storage import Database


def test_version_metadata_populated():
    """Verify all 7 required version metadata fields are populated on the NEU regulation corpus."""
    db = Database(DEMO_DIR / "quycheneu.db")
    docs = {d["title"]: d for d in db.list_documents()}

    qd712 = docs["QD_712_2025_Quy_che_dao_tao_DHKTQD_Phan_1_Trang_1_33"]
    assert qd712["doc_number"] == "712/QĐ-ĐHKTQD"
    assert qd712["effective_date"] == "2025-06-03"
    assert qd712["cohort_from"] == 67
    assert qd712["validity_status"] == "active"
    assert "368/QĐ-ĐHKTQD" in qd712["related_doc"]

    # Verify ALL 76 documents have complete verified version metadata
    assert len(docs) == 76
    for title, d in docs.items():
        assert d["doc_number"], f"Missing doc_number for {title}"
        assert d["issued_date"], f"Missing issued_date for {title}"
        assert d["effective_date"], f"Missing effective_date for {title}"
        assert d["audience"], f"Missing audience for {title}"
        assert d["validity_status"] in ("active", "cohort_bound", "amended", "superseded")

    # Verify multi-page indexing fixed (not all chunks on page 1)
    distinct_pages = db.conn.execute("SELECT COUNT(DISTINCT page) FROM chunks").fetchone()[0]
    assert distinct_pages >= 20, f"Expected multi-page chunks, got only {distinct_pages} distinct page(s)"

    # QĐ 1326 amends QĐ 830; the corpus must not link it as an amendment to QĐ 320.
    qd_thi = docs["Quy_dinh_to_chuc_thi_ket_thuc_hoc_phan_NEU"]
    assert qd_thi["doc_number"] == "320/QĐ-ĐHKTQD"
    assert qd_thi["validity_status"] == "active"
    assert not qd_thi["related_doc"]

    # Verify official_contacts.json loads 9 managed units
    from quycheneu.guardrails.pii import load_official_contacts

    contacts = load_official_contacts()
    assert len(contacts) >= 9
    assert any("khaothi@neu.edu.vn" in c.emails for c in contacts)

    qd1212 = docs["QD_1212_QD_DHKTQD_Quy_dinh_dao_tao_tin_chi_2012"]
    assert qd1212["doc_number"] == "1212/QĐ-ĐHKTQD"
    assert qd1212["cohort_from"] == 54 and qd1212["cohort_to"] == 60
    assert qd1212["validity_status"] == "cohort_bound"

    qd389 = docs["389-Quyche-Daotao-Daihoc-K61-62"]
    assert qd389["doc_number"] == "389/QĐ-ĐHKTQD"
    assert qd389["cohort_from"] == 61 and qd389["cohort_to"] == 62
    assert qd389["validity_status"] == "cohort_bound"

    qd2081 = docs["QD_2081_Cong_nhan_ket_qua_hoc_tap_va_chuyen_doi_tin_chi"]
    assert qd2081["validity_status"] == "amended"
    assert qd2081["related_doc"] == "554/QĐ-ĐHKTQD"
    db.close()


def test_existing_catalogue_defaults_are_updated_without_overwriting_admin_override(tmp_path, monkeypatch):
    from quycheneu import versioning

    path = tmp_path / "policy.db"
    db = Database(path)
    legacy = versioning.VersionMetadata(doc_number="712/QĐ-ĐHKTQD", cohort_from=63, cohort_to=99)
    title = "Admin catalogue entry"
    for name, hash_value in ((title, "admin"), ("Bundled catalogue entry", "standard")):
        db.add_document(title=name, path=name, sha256=hash_value, kind="library", doc_type="regulation",
                        course=None, sensitive=False, vault_file=None,
                        doc_number=legacy.doc_number, cohort_from=legacy.cohort_from, cohort_to=legacy.cohort_to)
    db.close()

    monkeypatch.setattr(versioning, "load_version_overrides", lambda: {title: legacy})
    db = Database(path)
    try:
        by_title = {row["title"]: row["cohort_from"] for row in db.list_documents()}
        assert by_title == {title: 63, "Bundled catalogue entry": 67}
    finally:
        db.close()


def test_k60_vs_k67_different_regulations():
    """Verify cohorts retrieve their respective educational regulations."""
    db = Database(DEMO_DIR / "quycheneu.db")

    # K60 query -> must prioritize 1212 (K54-60)
    hits_k60 = db.search("Xếp loại tốt nghiệp hạng tốt nghiệp điểm trung bình tích lũy", k=3, cohort=60)
    assert hits_k60
    assert all("1212" in h.doc_title for h in hits_k60[:2])

    # K61 query -> must prioritize 389 (K61-62)
    hits_k61 = db.search("Xếp loại tốt nghiệp hạng tốt nghiệp điểm trung bình tích lũy", k=3, cohort=61)
    assert hits_k61
    assert any("389" in h.doc_title for h in hits_k61[:2])

    hits_k66 = db.search("Xếp loại tốt nghiệp điểm trung bình tích lũy", k=5, cohort=66)
    assert any("368" in h.doc_title for h in hits_k66)
    assert not any("QD_712" in h.doc_title for h in hits_k66[:2])

    hits_k67 = db.search("Xếp loại tốt nghiệp điểm trung bình tích lũy", k=3, cohort=67)
    assert any("QD_712" in h.doc_title for h in hits_k67[:2])
    assert not any("1212" in h.doc_title or "389" in h.doc_title for h in hits_k67)
    db.close()


def test_clarification_prompt_and_cohort_followup():
    """When cohort is omitted on a multi-version topic, system prompts for cohort; replying 'Mình khóa K60' switches to QĐ 1212."""
    os.environ["QUYCHENEU_LLM"] = "extractive"
    s = Settings(data_dir=DEMO_DIR, llm_backend="extractive", passphrase="demo")
    app = build_app(s)
    app.orchestrator.clear_memory("ver_sess")

    # Turn 1: Ask without specifying cohort
    q1 = "Xếp loại tốt nghiệp được xác định căn cứ vào điểm trung bình tích lũy toàn khóa như thế nào?"
    a1 = app.orchestrator.handle(q1, session_id="ver_sess")
    # Default answer uses active QĐ 712 (2025) AND includes clarification prompt (`version_note`)
    assert any("QD_712" in c for c in a1.citations)
    assert a1.version_note is not None
    assert "1212/QĐ-ĐHKTQD" in a1.version_note and "389/QĐ-ĐHKTQD" in a1.version_note

    # Turn 2: User replies with their cohort "Mình khóa K60"
    q2 = "Mình khóa K60"
    a2 = app.orchestrator.handle(q2, session_id="ver_sess")
    assert a2.resolved_question is not None
    assert "K60" in a2.resolved_question
    assert any("1212" in c for c in a2.citations)
    # Once cohort is known in session, version_note clarification is no longer needed
    assert a2.version_note is None

    # Turn 3 (fresh session): S1 fact_lookup on multi-cohort topic MUST also attach version_note
    app.orchestrator.clear_memory("ver_s1_sess")
    q_s1 = "Sinh viên tốt nghiệp xếp loại Xuất sắc khi điểm trung bình tích lũy toàn khóa trong khoảng nào?"
    a_s1 = app.orchestrator.handle(q_s1, session_id="ver_s1_sess")
    assert a_s1.path == "S1"
    assert a_s1.version_note is not None
    assert "1212/QĐ-ĐHKTQD" in a_s1.version_note and "389/QĐ-ĐHKTQD" in a_s1.version_note
    a_s1_k60 = app.orchestrator.handle("Mình khóa K60", session_id="ver_s1_sess")
    assert a_s1_k60.path == "S2"
    assert any("1212" in c for c in a_s1_k60.citations)
    assert a_s1_k60.version_note is None

    app.orchestrator.clear_memory("ver_sess")
    app.orchestrator.clear_memory("ver_s1_sess")
    app.db.close()


if __name__ == "__main__":
    # Migrate both demo and data DBs
    db_demo = Database(DEMO_DIR / "quycheneu.db")
    db_demo.close()
    data_db_path = DEMO_DIR.parent / "data" / "quycheneu.db"
    if data_db_path.exists():
        db_data = Database(data_db_path)
        db_data.close()

    test_version_metadata_populated()
    test_k60_vs_k67_different_regulations()
    test_clarification_prompt_and_cohort_followup()
    print("All versioning & cohort disambiguation tests passed!")
