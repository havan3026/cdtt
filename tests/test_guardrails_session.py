"""Tests for Guardrail G3 (Official Contact Directory vs. Private PII) and Session-isolated Personal Documents."""

from __future__ import annotations

from pathlib import Path

from quycheneu.app import build_app
from quycheneu.config import Settings
from quycheneu.guardrails import check_pii
from quycheneu.guardrails.pii import find_pii, redact
from quycheneu.ingest import ingest_file


def test_official_contacts_allowed_and_private_pii_always_redacted():
    text = (
        "Liên hệ Phòng Quản lý đào tạo qua email tuyensinhchinhsuy@neu.edu.vn, chuyên viên htha@neu.edu.vn hoặc số (024) 36280280 [1]. "
        "Email cá nhân ca_nhan@gmail.com, email sinh viên 11223456@st.neu.edu.vn, SĐT riêng 0938798668, CCCD 001203045678 [1]."
    )
    # Even when user directly requests email, phone, and CCCD in the question:
    question = "Cho tôi xin email, số điện thoại và số CCCD cá nhân của sinh viên và cán bộ."
    cleaned, verdict = check_pii(text, question)

    # Official unit contacts & institutional work emails (@neu.edu.vn) MUST remain visible
    assert "tuyensinhchinhsuy@neu.edu.vn" in cleaned
    assert "htha@neu.edu.vn" in cleaned
    assert "(024) 36280280" in cleaned

    # Private personal email (@gmail.com), student email (@st.neu.edu.vn), personal mobile phone, and CCCD MUST be redacted
    assert "ca_nhan@gmail.com" not in cleaned
    assert "11223456@st.neu.edu.vn" not in cleaned
    assert "0938798668" not in cleaned
    assert "001203045678" not in cleaned
    assert cleaned.count("[REDACTED:email]") == 2
    assert "[REDACTED:phone]" in cleaned
    assert "[REDACTED:cccd]" in cleaned
    assert not verdict.passed
    assert "blocked direct request" in verdict.detail


def test_vietnamese_pii_patterns_order_and_formats():
    # 1. Card number (16 digits with/without spaces) must NOT be partially matched as CCCD
    card_spaced = redact("Số thẻ ngân hàng: 1234 5678 9012 3456")
    assert card_spaced == "Số thẻ ngân hàng: [REDACTED:card_number]", card_spaced
    card_plain = redact("Số thẻ: 1234567890123456")
    assert card_plain == "Số thẻ: [REDACTED:card_number]", card_plain

    # 2. Vietnamese private phone formats with dots, spaces, hyphens, +84 must be redacted; official (024) & hotlines stay
    phones = redact("SĐT: 0912.345.678, 0886 111 222, +84 938-798-668; tổng đài (024) 36280280; hotline 0886.193.399.")
    assert "0912" not in phones and "111" not in phones and "938" not in phones
    assert phones.count("[REDACTED:phone]") == 3, phones
    assert "(024) 36280280" in phones and "0886.193.399" in phones

    # 3. NEU MSSV (8 digits) & labeled student ID must be redacted while keeping the label intact
    mssv_labeled = redact("MSSV: 11223456 - Mã sinh viên: SV2024001")
    assert mssv_labeled == "MSSV: [REDACTED:mssv] - Mã sinh viên: [REDACTED:mssv]", mssv_labeled
    mssv_bare = redact("Sinh viên 11234567 nộp đơn phúc khảo.")
    assert mssv_bare == "Sinh viên [REDACTED:mssv] nộp đơn phúc khảo.", mssv_bare

    # 4. CCCD (12 digits with/without spaces) still works cleanly
    cccd = redact("CCCD: 0012 0304 5678 và 001203045678")
    assert cccd == "CCCD: [REDACTED:cccd] và [REDACTED:cccd]", cccd


def test_admin_library_vs_student_session_personal_documents(tmp_path: Path):
    s = Settings(data_dir=tmp_path / "data", llm_backend="extractive", passphrase="test-passphrase")
    app = build_app(s)
    try:
        _run_session_isolation_assertions(app, tmp_path)
    finally:
        app.db.close()


def _run_session_isolation_assertions(app, tmp_path: Path):

    # 1. Admin uploads a public regulation document (kind="library")
    reg_file = tmp_path / "quy_che_chung.md"
    reg_file.write_text(
        "# Quy chế đào tạo\n"
        "Một tín chỉ yêu cầu tối thiểu 15 giờ giảng lý thuyết. "
        "Mọi thắc mắc liên hệ bộ phận tuyển sinh qua email tuyensinhchinhsuy@neu.edu.vn.",
        encoding="utf-8",
    )
    r_lib = ingest_file(reg_file, app.db, app.vault, kind="library", course="Quy chế")
    assert r_lib.kind == "library"
    assert not r_lib.sensitive  # Public admin doc is NOT encrypted into Vault
    assert r_lib.session_id is None

    # 2. Student A uploads a personal document via UUID temp filename (like Chainlit) with real display title
    uuid_temp = tmp_path / "8f3c1e7a-uuid.md"
    uuid_temp.write_text(
        "# Bảng điểm học kỳ\n"
        "Điểm trung bình tích lũy học kỳ của sinh viên Nguyễn Văn A (MSSV: 11223456) là 3.45. "
        "Môn Kinh tế lượng đạt điểm A.",
        encoding="utf-8",
    )
    r_per = ingest_file(
        uuid_temp, app.db, app.vault, kind="personal",
        session_id="sess_student_A", title="bang_diem_ca_nhan",
    )
    assert r_per.kind == "personal"
    assert r_per.title == "bang_diem_ca_nhan"
    assert r_per.sensitive  # Personal doc IS encrypted into Vault
    assert r_per.session_id == "sess_student_A"

    # Concurrent Student B uploads the exact same file -> must have an independent Vault file
    r_per_b = ingest_file(
        uuid_temp, app.db, app.vault, kind="personal",
        session_id="sess_student_B_concurrent", title="bang_diem_ca_nhan",
    )
    doc_a = app.db.get_document(r_per.doc_id)
    doc_b = app.db.get_document(r_per_b.doc_id)
    assert doc_a["vault_file"] != doc_b["vault_file"]

    # Personal document must NOT leak into global KnowledgeGraph or global library_tree
    from quycheneu.graph import KnowledgeGraph

    kg = KnowledgeGraph(app.db)
    assert "bang_diem_ca_nhan" not in kg.names("Document")
    global_tree_titles = {r["title"] for r in app.db.library_tree()}
    assert "bang_diem_ca_nhan" not in global_tree_titles

    # 3. Student A can query their own personal document (with MSSV redacted) AND fetch decrypted copy
    hits_a = app.db.search("Điểm trung bình tích lũy Nguyễn Văn A Kinh tế lượng", session_id="sess_student_A")
    assert any("3.45" in h.text for h in hits_a)
    assert all("11223456" not in h.text for h in hits_a)
    docs_a = app.db.list_documents(session_id="sess_student_A")
    assert len(docs_a) == 2

    fetched = app.orchestrator.handle("Mở giúp tôi file bang_diem_ca_nhan", session_id="sess_student_A")
    assert fetched.path == "S1" and fetched.intent == "fetch_doc"
    assert fetched.attachment and Path(fetched.attachment).exists()
    exported_copy = Path(fetched.attachment)

    # 4. Student B (different session) or stateless user CANNOT see Student A's personal document
    hits_b = app.db.search("Điểm trung bình tích lũy Nguyễn Văn A Kinh tế lượng", session_id="sess_student_B")
    assert not any("3.45" in h.text for h in hits_b)
    docs_b = app.db.list_documents(session_id="sess_student_B")
    assert len(docs_b) == 1
    assert docs_b[0]["kind"] == "library"

    # 5. Student A exits / ends session -> personal doc, vault copy, and exported copy are purged;
    #    meanwhile Student B_concurrent's vault file remains intact!
    deactivated = app.orchestrator.end_session("sess_student_A")
    assert deactivated == 1
    assert not exported_copy.exists()
    assert (app.vault.dir / doc_b["vault_file"]).exists()
    assert app.vault.get(doc_b["vault_file"]) == uuid_temp.read_bytes()

    # After session ends, even querying with 'sess_student_A' returns 0 personal hits
    hits_after = app.db.search("Điểm trung bình tích lũy Nguyễn Văn A Kinh tế lượng", session_id="sess_student_A")
    assert len(hits_after) == 0
    assert len(app.db.list_documents(session_id="sess_student_A")) == 1

    # Public admin document remains active and searchable for everyone
    hits_pub = app.db.search("tín chỉ 15 giờ giảng lý thuyết tuyensinhchinhsuy@neu.edu.vn", session_id="sess_student_B")
    assert len(hits_pub) == 1
    assert "tuyensinhchinhsuy@neu.edu.vn" in hits_pub[0].text

    # 6. New library doc outside KNOWN_VERSIONS extracts version metadata from full_text (not just filename)
    new_reg = tmp_path / "van_ban_moi.md"
    new_reg.write_text(
        "TRƯỜNG ĐẠI HỌC KINH TẾ QUỐC DÂN\nSố: 999/QĐ-ĐHKTQD ngày 15/08/2025\n"
        "Quy định áp dụng cho sinh viên đào tạo trình độ Thạc sĩ.\n",
        encoding="utf-8",
    )
    r_new = ingest_file(new_reg, app.db, app.vault, kind="library", course="Quy chế")
    new_row = app.db.get_document(r_new.doc_id)
    assert new_row["doc_number"] == "999/QĐ-ĐHKTQD", dict(new_row)
    assert new_row["issued_date"] == "2025-08-15", dict(new_row)
    assert "Thạc sĩ" in new_row["audience"], dict(new_row)

    # Re-uploading the same personal file in a new session works without UNIQUE sha256 conflict
    r_per2 = ingest_file(uuid_temp, app.db, app.vault, kind="personal", session_id="sess_student_C")
    assert not r_per2.duplicate
    assert r_per2.chunks > 0

    app.db.close()


if __name__ == "__main__":
    import tempfile

    test_official_contacts_allowed_and_private_pii_always_redacted()
    test_vietnamese_pii_patterns_order_and_formats()
    with tempfile.TemporaryDirectory() as tmp:
        test_admin_library_vs_student_session_personal_documents(Path(tmp))
    print("All guardrail & session isolation tests passed!")
