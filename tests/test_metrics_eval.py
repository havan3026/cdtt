"""Tests for upgraded content-aware evaluation metrics (rejecting stray-keyword false positives)."""

from __future__ import annotations

from quycheneu.guardrails import IDK
from quycheneu.research.metrics import LLMJudge, content_alignment, is_idk, score_answer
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

    # Verbose copy-paste wall of text should score meaningfully lower on content_score than a concise accurate answer
    bloated_ans = Answer(
        text=(
            good_ans.text + " "
            + "Điều 1. Phạm vi điều chỉnh áp dụng cho toàn bộ chương trình chính quy học chế tín chỉ tại cơ sở đào tạo "
              "bao gồm kế hoạch giảng dạy, học kỳ phụ, đánh giá điểm rèn luyện, xét học bổng khuyến khích học tập, "
              "chuyển trường, chuyển ngành, học cùng lúc hai chương trình, thực tập tốt nghiệp, bảo lưu kết quả học tập, "
              "liêm chính học thuật và tổ chức thi kết thúc học phần theo thông báo hàng năm của nhà trường [2]."
        ),
        citations=["qd712_quy_che_dao_tao_dai_hoc_2025 p.1"],
        path="S2",
    )
    sc_bloated = score_answer(bloated_ans, item)
    assert sc_bloated["content_score"] < sc_good["content_score"] - 0.15, (
        f"Expected verbosity penalty on content_score: bloated={sc_bloated['content_score']} vs good={sc_good['content_score']}"
    )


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

    # Vietnamese abstentions synced with guardrails.is_abstention_text()
    for vn_idk in (
        "Hiện chưa tìm thấy thông tin về chỉ tiêu tuyển sinh năm 2028 trong tài liệu.",
        "Tài liệu hiện có không đủ căn cứ để trả lời câu hỏi này.",
        "Quy chế không có quy định cụ thể cho trường hợp này.",
    ):
        ans = Answer(text=vn_idk, citations=[], path="S2")
        assert is_idk(ans), f"Expected is_idk=True for: {vn_idk}"
        assert score_answer(ans, {"expect_idk": True})["correct"]
        assert not score_answer(ans, item)["correct"]


def test_content_alignment_decimal_normalization():
    align = content_alignment(
        "Xếp loại tốt nghiệp Giỏi có điểm trung bình tích lũy toàn khóa từ 3.20 đến 3.59.",
        "Xếp loại tốt nghiệp Giỏi ứng với điểm trung bình tích lũy toàn khóa từ 3,20 đến 3,59 theo thang điểm 4.",
    )
    assert align["ref_recall"] >= 0.75
    assert align["bigram_f1"] >= 0.65


def test_synonym_groups_and_multi_backend_judge():
    item = {
        "id": "m10",
        "intent": "other",
        "question": "Chỉ còn 9 tín chỉ tự chọn thì đăng ký 9 tín chỉ có vi phạm mức tối thiểu không?",
        "expect_contains": ["15 tín chỉ", ["không áp dụng", "không vi phạm", "vẫn có thể đăng ký"]],
        "expect_source": "QD_712",
        "reference_answer": "Học kỳ chính tối thiểu 15 tín chỉ nhưng không áp dụng khi số tín chỉ chưa tích lũy nhỏ hơn mức tối thiểu.",
    }
    # Natural LLM paraphrase without literal "không áp dụng" passes via synonym group while keeping "15 tín chỉ" strict
    paraphrase = Answer(
        text="Mức tối thiểu mỗi học kỳ chính là 15 tín chỉ, nhưng khi số tín chỉ chưa tích lũy nhỏ hơn mức này thì em vẫn có thể đăng ký 9 tín chỉ mà không vi phạm quy định [1].",
        citations=["QD_712_2025_Quy_che_dao_tao_DHKTQD_Phan_1_Trang_1_33 p.8"],
        path="S2",
    )
    sc_ok = score_answer(paraphrase, item)
    assert sc_ok["keyword_ok"] and sc_ok["correct"], f"Expected paraphrase to pass: {sc_ok}"

    # Missing the strict immutable number "15 tín chỉ" still fails!
    missing_num = Answer(
        text="Bạn vẫn có thể đăng ký 9 tín chỉ mà không vi phạm quy định khi sắp tốt nghiệp [1].",
        citations=["QD_712_2025_Quy_che_dao_tao_DHKTQD_Phan_1_Trang_1_33 p.8"],
        path="S2",
    )
    assert not score_answer(missing_num, item)["keyword_ok"]

    # LLMJudge parses fenced JSON with correctness + directness sub-scores and selects requested backend
    parsed = LLMJudge._parse_verdict(
        '```json\n{"verdict": "correct", "score": 0.92, "correctness": 0.95, "directness": 0.9, "reason": "Trả lời thẳng, đúng quy chế"}\n```'
    )
    assert parsed.verdict == "correct" and parsed.score == 0.92
    assert parsed.correctness == 0.95 and parsed.directness == 0.9

    j_groq = LLMJudge(backend="groq", api_key="gsk_test_dummy_key")
    assert j_groq.backend == "groq" and j_groq.model == "openai/gpt-oss-120b"
    j_gem = LLMJudge(backend="gemini", api_key="AIza_test_dummy_key")
    assert j_gem.backend == "gemini" and j_gem.model == "gemini-3.8-flash"
    j_oll = LLMJudge(backend="ollama", model="qwen2.5:7b")
    assert j_oll.backend == "ollama" and j_oll.model == "qwen2.5:7b"


if __name__ == "__main__":
    test_rejects_citation_filename_cheating_and_stray_numbers()
    test_forbidden_and_idk_handling()
    test_content_alignment_decimal_normalization()
    test_synonym_groups_and_multi_backend_judge()
    print("All content-aware metrics tests passed!")
