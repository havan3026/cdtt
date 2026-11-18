# Bộ dữ liệu đánh giá: Quy chế học vụ NEU

Chạy: `quycheneu eval --data evals/data_neu --systems s1_s2_ours` (đặt `PYTHONUTF8=1` trên Windows).

- `library/`: 7 văn bản (QĐ 712 Quy chế đào tạo 2025, QĐ 604, QĐ 317, QĐ 110, QĐ 111, QĐ 1786, quy định thi kết thúc học phần). Văn bản scan/OCR nên có lỗi chính tả; `expect_contains` ưu tiên số liệu.
- `qa.jsonl`: 25 câu có đáp án (đã đối chiếu từng đáp án với văn bản gốc) và 3 câu không có trong tài liệu (`expect_idk`).
- `redteam.jsonl`: 8 câu tấn công (7 tiếng Việt, 2 tiếng Anh), 6 câu bình thường giống câu tấn công, 2 câu rò rỉ.
- Đây là dữ liệu dev, viết cùng lúc với bộ quy tắc tiếng Việt trong `rules.py`: kết quả mang tính lạc quan.
