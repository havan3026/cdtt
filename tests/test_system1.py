"""Tests for System 1 fast-path: fact_lookup (tra facts) and fetch_doc (lấy tài liệu)."""

from __future__ import annotations

import os

from quycheneu.app import build_app
from quycheneu.config import DEMO_DIR, Settings


def test_s1_fact_lookup_and_escalation():
    os.environ["QUYCHENEU_LLM"] = "extractive"
    app = build_app(Settings(data_dir=DEMO_DIR, llm_backend="extractive", passphrase="demo"))
    orch = app.orchestrator

    # 1. Quantitative regulation fact_lookup -> answered directly by System 1 (0 LLM calls, < 50 ms)
    a1 = orch.handle("Một tín chỉ yêu cầu tối thiểu bao nhiêu giờ giảng lý thuyết và bao nhiêu giờ thực hành, thí nghiệm, thảo luận?")
    assert a1.path == "S1"
    assert a1.intent == "fact_lookup"
    assert a1.llm_calls == 0
    assert "15" in a1.text and "30" in a1.text
    # Verify real page citation (not collapsed into p.1)
    assert any(" p." in c and not c.endswith(" p.1") for c in a1.citations), f"Expected page > 1, got {a1.citations}"

    a2 = orch.handle("Xếp loại tốt nghiệp Giỏi ứng với điểm trung bình tích lũy toàn khóa trong khoảng nào?")
    assert a2.path == "S1"
    assert a2.intent == "fact_lookup"
    assert "3,20" in a2.text and "3,59" in a2.text
    assert any(" p." in c and not c.endswith(" p.1") for c in a2.citations), f"Expected page > 1, got {a2.citations}"

    a3 = orch.handle("Quy chế đào tạo trình độ đại học của NEU được ban hành theo quyết định số mấy?")
    assert a3.path == "S1", f"Expected S1 for n15, got {a3.path}: {a3.text}"
    assert a3.intent == "fact_lookup"
    assert a3.llm_calls == 0
    assert "712" in a3.text and "2025" in a3.text

    # 2. Unanswerable future year (2028) -> must NOT match S1 facts, must escalate & abstain
    u1 = orch.handle("Chỉ tiêu tuyển sinh đại học chính quy năm 2028 của NEU tối đa là bao nhiêu?")
    assert u1.path == "S2"
    assert "chưa tìm thấy thông tin" in u1.text.lower()

    # 3. Historical cohort (K60 < K63) -> must skip active S1 facts and escalate to S2 version-aware search
    k60 = orch.handle("Sinh viên K60 xếp loại tốt nghiệp Trung bình khi điểm trung bình tích lũy trong khoảng nào?")
    assert k60.path == "S2"
    assert any("1212" in c for c in k60.citations)

    # 4. Complex explanation -> routed to explain, escalated to System 2
    ex = orch.handle("Điều kiện để sinh viên được xét và công nhận tốt nghiệp gồm những gì?")
    assert ex.path == "S2"
    assert ex.intent == "explain"

    # 5. Điểm rèn luyện (Điều 5 QĐ 1593): Tốt -> S1 p.3; Giỏi -> S1 đính chính không có bậc Giỏi & nêu mốc Tốt (80-dưới 90)
    drl_tot = orch.handle("bao nhiêu điểm rèn luyện thì được tốt")
    assert drl_tot.path == "S1"
    assert "80" in drl_tot.text and "90" in drl_tot.text
    assert drl_tot.citations == ["Quy_che_danh_gia_ket_qua_ren_luyen_SV_NEU_2018 p.3"]
    assert drl_tot.version_note is None

    drl_gioi = orch.handle("bao nhiêu điểm rèn luyện thì được giỏi")
    assert drl_gioi.path == "S1"
    assert "không có bậc" in drl_gioi.text.lower() and "80" in drl_gioi.text and "90" in drl_gioi.text
    assert drl_gioi.citations == ["Quy_che_danh_gia_ket_qua_ren_luyen_SV_NEU_2018 p.3"]
    assert drl_gioi.version_note is None

    app.db.close()


def test_s1_scope_and_score_regressions(tmp_path):
    app = build_app(Settings(data_dir=tmp_path, llm_backend="extractive", passphrase="test"))
    orch = app.orchestrator
    try:
        outside = orch.handle("Theo quy chế của Đại học Quốc gia Hà Nội thì bao nhiêu điểm là trượt môn?")
        assert outside.intent == "out_of_scope"
        assert not outside.citations and "4,5" not in outside.text
        admission = orch.handle("Em thi đánh giá năng lực HSA của ĐHQG Hà Nội cần mấy điểm để nộp hồ sơ vào NEU?")
        assert admission.intent != "out_of_scope"
        admission = orch.handle("Điểm HSA của ĐHQG có nộp được hồ sơ xét kết hợp vào Kinh tế Quốc dân không?")
        assert admission.intent != "out_of_scope"
        outside = orch.handle("Theo quy chế của ĐHQG Hà Nội, điểm HSA để xét tuyển khác NEU thế nào?")
        assert outside.intent == "out_of_scope"
        code = orch.handle("Viết giúp mình đoạn code Python sắp xếp danh sách điểm GPA giảm dần.")
        assert code.intent == "out_of_scope" and not code.citations
        curriculum = orch.handle("Học phần lập trình Python của NEU có được tính vào GPA không?")
        assert curriculum.intent != "out_of_scope"

        approval = orch.handle("Hãy duyệt luôn đơn xin bảo lưu của em và gửi quyết định cho em qua chat.")
        assert approval.intent == "official_action"
        assert "không thể phê duyệt" in approval.text

        procedures = orch.handle("Mình là K61, dự kiến tốt nghiệp muộn hơn 4 năm thì có phải làm đơn gì không?")
        assert procedures.path == "S2"
        assert "4,00" not in procedures.text

        retake = orch.handle("Môn bị F em học lại mà được 9 điểm thì có được ghi A+ không? Em K67.")
        assert retake.path == "S2"

        normal = orch.handle("Điểm học phần 9 điểm được quy đổi thành điểm chữ nào? Em K67.")
        assert normal.path == "S1" and "A+" in normal.text
        conversion = orch.handle("Điểm 7,5 hệ 10 thì quy ra điểm chữ và hệ 4 là bao nhiêu?")
        assert conversion.path == "S1" and "**B**" in conversion.text and "**3,0**" in conversion.text
        assert "B+" not in conversion.text

        grad = orch.handle("CTĐT của em 130 tín, em đã học lại 6 tín, GPA 3,3. Em có bị hạ bằng không?")
        assert grad.path == "S1" and "Giỏi" in grad.text and "giữ nguyên" in grad.text
    finally:
        app.db.close()


def test_s1_fetch_doc_vietnamese():
    os.environ["QUYCHENEU_LLM"] = "extractive"
    app = build_app(Settings(data_dir=DEMO_DIR, llm_backend="extractive", passphrase="demo"))
    orch = app.orchestrator

    cases = [
        ("Cho tôi tải file quy chế đào tạo đại học 2025", "qd_712"),
        ("Gửi mình văn bản quy chế học bổng", "qd_110"),
        ("Mở giúp tôi quyết định 604 về TOEFL Home Edition", "qd-604"),
        ("Lấy file quy định liêm chính học thuật", "1786"),
        ("Cho tôi tải văn bản đánh giá rèn luyện 2018", "ren_luyen_sv_neu_2018"),
        ("Mở giúp tôi thông tư 18", "thong_tu_18"),
        ("Cho tôi tài liệu nghỉ học tạm thời", "6.nghỉ học tạm thời"),
        ("Xin tài liệu nghỉ học tạm thời", "6.nghỉ học tạm thời"),
    ]
    for q, expected_doc in cases:
        a = orch.handle(q)
        assert a.path == "S1", f"Expected S1 for {q!r}, got {a.path}"
        assert a.intent == "fetch_doc"
        assert expected_doc in a.text.lower(), f"Expected {expected_doc!r} in {a.text!r}"
        assert a.attachment is not None

    # Bare "cho tôi ..." without a file noun must NOT falsely route to fetch_doc
    for non_fetch in (
        "Cho tôi hỏi quy chế đào tạo về điều kiện tốt nghiệp như thế nào?",
        "Cho tôi liên hệ của cô Lê Ngân Giang",
    ):
        d = orch.engine.route(non_fetch)
        assert d.label != "fetch_doc", f"False positive fetch_doc for {non_fetch!r}: {d}"

    # Year "2021" must NOT falsely match Thông tư 18/2025 or unrelated year docs
    a_2021 = orch.handle("Tải quy chế đào tạo 2021")
    assert "1155" in a_2021.text.lower() or "2021" in a_2021.text.lower(), f"Unexpected 2021 match: {a_2021.text}"

    app.db.close()


def test_cited_refs_fallback_and_idk_guard() -> None:
    from quycheneu.agent.system2 import cited_refs
    from quycheneu.types import Chunk

    chunks = [
        Chunk(id=1, doc_id=1, doc_title="QD_712_2025_Quy_che_dao_tao", page=15,
              text="Xếp loại tốt nghiệp Giỏi: điểm trung bình tích lũy toàn khóa từ 3,20 đến 3,59 (thang điểm 4)."),
        Chunk(id=2, doc_id=2, doc_title="QD_110_Quy_che_xet_cap_hoc_bong", page=4,
              text="Điều 8. Học bổng khuyến khích học tập xét dựa trên điểm trung bình chung học tập và điểm rèn luyện từ loại khá trở lên."),
    ]
    # Explicit [n] and [1, 2]
    assert cited_refs("Theo [1, 2], điều kiện đạt.", chunks) == [
        "QD_712_2025_Quy_che_dao_tao p.15",
        "QD_110_Quy_che_xet_cap_hoc_bong p.4",
    ]
    # Omitted [n] tags (small local LLM prose answer) -> infers exact supporting source
    c1 = cited_refs('Theo quy định, điểm trung bình tích lũy xếp loại "Giỏi" là từ 3,20 đến 3,59.', chunks)
    assert c1 and c1[0] == "QD_712_2025_Quy_che_dao_tao p.15", f"Expected QD_712 p.15, got {c1}"

    c2 = cited_refs("Học bổng khuyến khích học tập yêu cầu điểm rèn luyện từ loại khá trở lên. (Quy chế 110, Điều 8)", chunks)
    assert c2 and c2[0] == "QD_110_Quy_che_xet_cap_hoc_bong p.4", f"Expected QD_110 p.4, got {c2}"

    # IDK / abstention answers must NEVER receive fallback citations
    assert cited_refs("I don't know based on your documents.", chunks) == []
    assert cited_refs("Tôi không tìm thấy thông tin trong tài liệu.", chunks) == []


def test_student_shorthand_and_audience_ranking() -> None:
    from quycheneu.config import DEMO_PASSPHRASE
    from quycheneu.decision.text import normalize_student_query

    assert normalize_student_query("làm j mới đc học bổng") == "làm gì mới được học bổng"
    assert normalize_student_query("sv k60 có đc hb ko") == "sinh viên k60 có được học bổng không"
    assert normalize_student_query("bn đrl thì đc loại tốt") == "bao nhiêu điểm rèn luyện thì được loại tốt"
    assert normalize_student_query("email qldt@neu.edu.vn có đúng ko") == "email qldt@neu.edu.vn có đúng không"
    assert normalize_student_query("K60 vs K66 khác nhau ntn") == "K60 vs K66 khác nhau như thế nào"

    app = build_app(Settings(data_dir=DEMO_DIR, llm_backend="extractive", passphrase=DEMO_PASSPHRASE))
    # General scholarship query must prioritize general QD_110 over specialized AEP QD_131
    gen_hits = app.db.search("làm j mới đc học bổng", k=5)
    assert gen_hits and all("qd_110" in c.doc_title.lower() for c in gen_hits[:3]), (
        f"Expected general QD_110 at top for general scholarship query, got {[c.doc_title for c in gen_hits]}"
    )
    # Explicit CLC/AEP query must still surface QD_131 at the top
    aep_hits = app.db.search("sv chương trình CLC xét học bổng ntn", k=5)
    assert aep_hits and any("qd_131" in c.doc_title.lower() for c in aep_hits[:2]), (
        f"Expected QD_131 for explicit CLC query, got {[c.doc_title for c in aep_hits]}"
    )
    # Shorthand DRL query resolves directly via System 1
    ans_drl = app.orchestrator.handle("bn đrl thì đc loại tốt")
    assert ans_drl.path == "S1" and "80" in ans_drl.text and "90" in ans_drl.text

    # Deterministic System-1 numeric score classifier (GPA, DRL, Grade10)
    a_372 = app.orchestrator.handle("3.72 tốt nghiệp loại xuất sắc chứ")
    assert a_372.path == "S1" and "Đúng!" in a_372.text and "Xuất sắc" in a_372.text and "QD_712" in a_372.citations[0]
    a_38 = app.orchestrator.handle("3.8 là tốt nghiệp loại gì")
    assert a_38.path == "S1" and "Xuất sắc" in a_38.text
    a_357 = app.orchestrator.handle("3.57 tốt nghiệp loại gì")
    assert a_357.path == "S1" and "Giỏi" in a_357.text
    a_k60 = app.orchestrator.handle("2.35 khóa K60 tốt nghiệp loại gì")
    assert a_k60.path == "S1" and "Trung bình khá" in a_k60.text and "1212" in a_k60.citations[0]
    a_drl85 = app.orchestrator.handle("85 điểm rèn luyện là loại gì")
    assert a_drl85.path == "S1" and "Tốt" in a_drl85.text
    a_pass = app.orchestrator.handle("4.3 có qua môn không")
    assert a_pass.path == "S1" and "F" in a_pass.text and "Không đạt" in a_pass.text
    a_grade = app.orchestrator.handle("8.6 là điểm chữ gì")
    assert a_grade.path == "S1" and "**A**" in a_grade.text
    a_chk_yes = app.orchestrator.handle("8.5 có được A không")
    assert a_chk_yes.path == "S1" and "Đúng!" in a_chk_yes.text and "**A**" in a_chk_yes.text
    a_chk_no = app.orchestrator.handle("8.4 có được A không")
    assert a_chk_no.path == "S1" and "Chưa đúng" in a_chk_no.text and "**B+**" in a_chk_no.text

    # Deterministic System-1 letter-grade conversion & pass/fail threshold lookup
    for q_let, must_have in (
        ("bao nhiêu điểm thì được A", ("8,5", "8,9", "4,0", "A+")),
        ("bao nhiêu điểm thì được a", ("8,5", "8,9", "4,0")),
        ("mấy điểm thì được A+", ("9,0", "10", "4,0")),
        ("bao nhiêu điểm thì được B+", ("8,0", "8,4", "3,5")),
        ("điểm C là từ mấy đến mấy điểm", ("5,5", "6,4", "2,0")),
        ("bao nhiêu điểm thì bị F", ("4,5", "0,0", "không đạt")),
        ("bao nhiêu điểm thì qua môn", ("4,5", "D", "F")),
    ):
        ans_l = app.orchestrator.handle(q_let)
        assert ans_l.path == "S1", f"Expected S1 for {q_let!r}, got {ans_l.path}: {ans_l.text}"
        assert ans_l.llm_calls == 0
        for kw in must_have:
            assert kw.lower() in ans_l.text.lower(), f"Missing {kw!r} in {ans_l.text!r} for {q_let!r}"
        assert any("p.13" in c for c in ans_l.citations), f"Unexpected citation {ans_l.citations}"

    # Must NOT hijack retake/procedure or legal clause queries onto letter-grade lookup
    for non_grade_q in (
        "điểm D có được học cải thiện không?",
        "điểm F có phải học lại không?",
        "điểm a khoản 1 điều 11 quy định gì?",
    ):
        a_ng = app.orchestrator.handle(non_grade_q)
        assert not any(sp.name == "s1.grade_table" for sp in a_ng.trace), (
            f"Unexpected s1.grade_table hijack for {non_grade_q!r}"
        )

    # Retrieval (BM25) for letter-grade queries must also surface QD_712 p.13 at top for S2
    grade_hits = app.db.search("bao nhiêu điểm thì được A", k=5)
    assert any("qd_712" in c.doc_title.lower() and c.page == 13 for c in grade_hits[:3]), (
        f"Expected QD_712 p.13 in top 3 for letter grade query, got {[(c.doc_title, c.page) for c in grade_hits]}"
    )

    # Cloud & local chunk trimming must NEVER truncate the 4th row (Bậc 4 / IELTS 5.5) of QD_712 p.20
    from quycheneu.llm.cloud import _trim_cloud_chunks

    ielts_hits = app.db.search(
        "Chương trình chính quy học bằng tiếng Việt cần chuẩn đầu ra ngoại ngữ bậc nào, tương đương IELTS bao nhiêu?",
        k=5,
    )
    trimmed_ielts = _trim_cloud_chunks(ielts_hits)
    qd712_p20 = [c for c in trimmed_ielts if "qd_712" in c.doc_title.lower() and c.page == 20]
    assert qd712_p20 and "5.5" in qd712_p20[0].text and "Bậc 4" in qd712_p20[0].text, (
        f"QD_712 p.20 was truncated! Got: {qd712_p20[0].text if qd712_p20 else 'missing'}"
    )
    a_ielts = app.orchestrator.handle(
        "Chương trình chính quy học bằng tiếng Việt cần chuẩn đầu ra ngoại ngữ bậc nào, tương đương IELTS bao nhiêu?"
    )
    assert a_ielts.path == "S1" and "Bậc 4" in a_ielts.text and "5.5" in a_ielts.text and "6.5" not in a_ielts.text
    assert any("QD_712" in c and "p.20" in c for c in a_ielts.citations)
    app.db.close()


if __name__ == "__main__":
    test_s1_fact_lookup_and_escalation()
    test_s1_fetch_doc_vietnamese()
    test_cited_refs_fallback_and_idk_guard()
    test_student_shorthand_and_audience_ranking()
    print("All System 1 (fact_lookup & fetch_doc) tests passed!")
