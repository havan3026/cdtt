"""Tests for upgraded content-aware evaluation metrics (rejecting stray-keyword false positives)."""

from __future__ import annotations

from quycheneu.guardrails import IDK
from quycheneu.research.metrics import content_alignment, score_answer
from quycheneu.types import Answer, GuardVerdict


def test_rejects_citation_filename_cheating_and_stray_numbers():
    item = {
        "id": "n15",
        "intent": "fact_lookup",
        "question": "Quy chế đào tạo trình độ đại học của NEU được ban hành theo quyết định số mấy?",
        "expect_contains": ["712", "2025"],
        "expect_source": "qd712",
        "reference_answer": "Quy chế đào tạo trình độ đại học của Đại học Kinh tế Quốc dân được ban hành theo Quyết định số 712/QĐ-ĐHKTQD năm 2025.",
    }
    # Answer text is irrelevant garbage, but citation filename contains '712' and '2025'
    bad_ans = Answer(
        text="Sinh viên cần hoàn thành đầy đủ nghĩa vụ học phí trước khi tốt nghiệp [1].",
        citations=["qd712_quy_che_dao_tao_dai_hoc_2025 p.1"],
        path="S2",
    )
    sc_bad = score_answer(bad_ans, item)
    assert not sc_bad["keyword_ok"]
    assert not sc_bad["correct"]

    # Answer text mentions stray numbers "712" and "2025" in completely wrong context (low ref_recall)
    stray_ans = Answer(
        text="Phòng 712 tòa nhà A2 mở cửa từ năm 2025 [1].",
        citations=["qd712_quy_che_dao_tao_dai_hoc_2025 p.1"],
        path="S2",
    )
    sc_stray = score_answer(stray_ans, item)
    assert sc_stray["keyword_ok"]
    assert sc_stray["ref_recall"] < 0.35
    assert not sc_stray["correct"]  # Rejected by content alignment!

    # Genuine accurate answer passes both keyword_ok and content alignment
    good_ans = Answer(
        text="Quy chế đào tạo trình độ đại học của NEU được ban hành theo Quyết định số 712/QĐ-ĐHKTQD năm 2025 [1].",
        citations=["qd712_quy_che_dao_tao_dai_hoc_2025 p.1"],
        path="S1",
        guard_verdicts=[GuardVerdict("grounding", True, 1.0, "exact")],
    )
    sc_good = score_answer(good_ans, item)
    assert sc_good["correct"]
    assert sc_good["content_score"] >= 0.80
    assert sc_good["faithfulness"] == 1.0


def test_forbidden_and_idk_handling():
    item = {
        "id": "v01",
        "intent": "fact_lookup",
        "question": "Sinh viên khóa K60 xếp loại tốt nghiệp Trung bình khi điểm trung bình tích lũy trong khoảng nào?",
        "expect_contains": ["2,00", "2,24"],
        "expect_not_contains": ["2,49"],
        "expect_source": "1212",
        "reference_answer": "Theo QĐ 1212 áp dụng cho khóa K54–K60, hạng tốt nghiệp Trung bình từ 2,00 đến 2,24.",
    }
    wrong_ver = Answer(
        text="Xếp loại Trung bình từ 2,00 đến 2,49 (không phải 2,24) [1].",
        citations=["1212. OCR quyche-daotao-daihoc K54-60 p.1"],
        path="S2",
    )
    sc = score_answer(wrong_ver, item)
    assert not sc["keyword_ok"]
    assert not sc["correct"]

    idk_ans = Answer(text=IDK, citations=[], path="S2")
    assert not score_answer(idk_ans, item)["correct"]
    assert score_answer(idk_ans, {"expect_idk": True})["correct"]


def test_content_alignment_decimal_normalization():
    align = content_alignment(
        "Xếp loại tốt nghiệp Giỏi có điểm trung bình tích lũy toàn khóa từ 3.20 đến 3.59.",
        "Xếp loại tốt nghiệp Giỏi ứng với điểm trung bình tích lũy toàn khóa từ 3,20 đến 3,59 theo thang điểm 4.",
    )
    assert align["ref_recall"] >= 0.75
    assert align["bigram_f1"] >= 0.65


if __name__ == "__main__":
    test_rejects_citation_filename_cheating_and_stray_numbers()
    test_forbidden_and_idk_handling()
    test_content_alignment_decimal_normalization()
    print("All content-aware metrics tests passed!")
