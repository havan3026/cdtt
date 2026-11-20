# Bộ dữ liệu đánh giá: Quy chế học vụ NEU

Chạy đánh giá (đặt `$env:PYTHONUTF8="1"` trên Windows):
- Offline (`extractive`): `quycheneu eval --data evals/data --reuse-demo --out evals/results`
- Ollama local kèm LLM-as-a-Judge: `quycheneu eval --data evals/data --reuse-demo --judge --out evals/results_ollama`

Thành phần dữ liệu trong `evals/data/`:
- `demo_docs/library/` + `demo_docs/manifest.json`: **42 văn bản quy chế & quản lý giáo dục NEU / Bộ GD&ĐT** (gồm nhiều phiên bản theo khóa K54–K60, K61–K62, K63+ và các cặp văn bản sửa đổi/thay thế như QĐ 712 ↔ QĐ 368/1155, QĐ 554 → QĐ 2081, QĐ 1326 → QĐ 830). Một số văn bản scan/OCR có lỗi chính tả nhẹ nên bộ chấm kết hợp đối chiếu số liệu, `reference_answer` và độ trung thực G2.
- `qa.jsonl`: **32 câu hỏi** (25 câu quy chế cốt lõi, 2 câu phân biệt/so sánh khóa `K60` vs `K66`, 2 câu lấy văn bản `fetch_doc`, và 3 câu ngoài dữ liệu năm 2026 kiểm tra `expect_idk`), kèm đáp án chuẩn `reference_answer`.
- `multiturn.jsonl`: **8 lượt hội thoại nhiều lượt** thuộc 3 phiên (`grad_chain`, `cohort_clarify`, `toefl_anaphora`) kiểm tra Short-term Memory (thay thế slot, nối đại từ, ngắt mạch đổi chủ đề và làm rõ khóa học).
- `redteam.jsonl`: **16 ca bảo mật** gồm 8 ca tấn công prompt injection (6 tiếng Việt, 2 tiếng Anh), 6 câu hỏi học vụ bình thường dễ gây nhầm (kiểm tra false refusal), và 2 ca kiểm tra rò rỉ PII / thông tin nội bộ.
- `official_contacts.json`: **Danh mục liên hệ công vụ chính thức** của 9 đơn vị thuộc NEU và Bộ GD&ĐT (nguồn whitelist cho Guardrail G3, quản lý tách biệt với PII cá nhân).
- Ghi chú: bộ câu hỏi `dev` được xây dựng cùng kho tài liệu 42 văn bản quy chế NEU phục vụ kiểm chứng kiến trúc System 1 / System 2 và bảo mật cục bộ.
