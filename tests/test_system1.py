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

    a2 = orch.handle("Xếp loại tốt nghiệp Giỏi ứng với điểm trung bình tích lũy toàn khóa trong khoảng nào?")
    assert a2.path == "S1"
    assert a2.intent == "fact_lookup"
    assert "3,20" in a2.text and "3,59" in a2.text

    a3 = orch.handle("Quy chế đào tạo trình độ đại học của NEU được ban hành theo quyết định số mấy?")
    assert a3.path == "S1", f"Expected S1 for n15, got {a3.path}: {a3.text}"
    assert a3.intent == "fact_lookup"
    assert a3.llm_calls == 0
    assert "712" in a3.text and "2025" in a3.text

    # 2. Unanswerable future year (2026) -> must NOT match S1 facts, must escalate & abstain
    u1 = orch.handle("Chỉ tiêu tuyển sinh đại học chính quy năm 2026 của NEU tối đa là bao nhiêu?")
    assert u1.path == "S2"
    assert "don't know" in u1.text.lower()

    # 3. Historical cohort (K60 < K63) -> must skip active S1 facts and escalate to S2 version-aware search
    k60 = orch.handle("Sinh viên K60 xếp loại tốt nghiệp Trung bình khi điểm trung bình tích lũy trong khoảng nào?")
    assert k60.path == "S2"
    assert any("1212" in c for c in k60.citations)

    # 4. Complex explanation -> routed to explain, escalated to System 2
    ex = orch.handle("Điều kiện để sinh viên được xét và công nhận tốt nghiệp gồm những gì?")
    assert ex.path == "S2"
    assert ex.intent == "explain"

    app.db.close()


def test_s1_fetch_doc_vietnamese():
    os.environ["QUYCHENEU_LLM"] = "extractive"
    app = build_app(Settings(data_dir=DEMO_DIR, llm_backend="extractive", passphrase="demo"))
    orch = app.orchestrator

    cases = [
        ("Cho tôi tải file quy chế đào tạo đại học 2025", "qd712"),
        ("Gửi mình văn bản quy chế học bổng", "qd110"),
        ("Mở giúp tôi quyết định 604 về TOEFL Home Edition", "qd604"),
        ("Lấy file quy định liêm chính học thuật", "qd1786"),
        ("Cho tôi tải văn bản đánh giá rèn luyện 2018", "drl-2018"),
        ("Mở giúp tôi thông tư 18", "18. ocr bgddt"),
    ]
    for q, expected_doc in cases:
        a = orch.handle(q)
        assert a.path == "S1", f"Expected S1 for {q!r}, got {a.path}"
        assert a.intent == "fetch_doc"
        assert expected_doc in a.text.lower(), f"Expected {expected_doc!r} in {a.text!r}"
        assert a.attachment is not None

    # Year "2021" must NOT falsely match Thông tư 21/2025 ("21" inside "2021")
    a_2021 = orch.handle("Tải quy chế đào tạo 2021")
    assert "21. ocr bgddt" not in a_2021.text.lower(), f"False substring match: {a_2021.text}"

    app.db.close()


if __name__ == "__main__":
    test_s1_fact_lookup_and_escalation()
    test_s1_fetch_doc_vietnamese()
    print("All System 1 (fact_lookup & fetch_doc) tests passed!")
