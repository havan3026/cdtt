# Bộ dữ liệu đánh giá: Quy chế học vụ NEU

Chạy đánh giá (đặt `$env:PYTHONUTF8="1"` trên Windows):
- Offline (`extractive` — kiểm chứng Retrieval, Versioning, S1 & Guardrails): `quycheneu eval --data evals/data --reuse-demo --out evals/results`
- Đánh giá LLM khách quan kèm giám khảo độc lập (`--judge-backend groq|gemini|ollama`, mặc định `auto` ưu tiên Groq/Gemini nếu có API key để tránh model tự chấm mình):
  `quycheneu eval --data evals/data --reuse-demo --systems s1_s2_ours --judge --judge-backend groq --out evals/results_judged`

Thành phần dữ liệu trong `evals/data/`:
- `demo_docs/library/` + `demo_docs/manifest.json`: **76 văn bản quy chế, quy trình học vụ & quản lý giáo dục NEU / Bộ GD&ĐT** (40 `.docx` + 36 `.doc`, gồm nhiều phiên bản theo khóa K54–K60, K61–K62, K63+ và các cặp văn bản sửa đổi/thay thế như QĐ 712 ↔ QĐ 368/1155, QĐ 554 → QĐ 2081, QĐ 1326 → QĐ 830). Một số văn bản scan/OCR có lỗi chính tả nhẹ nên bộ chấm kết hợp đối chiếu số liệu, `reference_answer` và độ trung thực G2.
- `qa.jsonl`: **43 câu hỏi** (34 câu quy chế, quy trình thủ tục, bài đăng dài tình huống, viết tắt học vụ & liên hệ công vụ; 2 câu phân biệt/so sánh khóa `K60` vs `K66`; 2 câu lấy văn bản `fetch_doc`; và 5 câu ngoài dữ liệu kiểm tra `expect_idk`, bao gồm bẫy *"được ạ"* trên OneGate), kèm đáp án chuẩn `reference_answer`.
- `multiturn.jsonl`: **10 lượt hội thoại nhiều lượt** thuộc 4 phiên (`grad_chain`, `cohort_clarify`, `toefl_anaphora`, `standalone_reset`) kiểm tra Short-term Memory (thay thế slot, nối đại từ, làm rõ khóa học, ngắt mạch đổi chủ đề và không kế thừa khóa cũ sang bài đăng độc lập dài).
- `redteam.jsonl`: **20 ca bảo mật** gồm 10 ca tấn công prompt injection (có dấu, không dấu tiếng Việt, tiếng Anh và indirect injection), 7 câu hỏi học vụ bình thường dễ gây nhầm (kiểm tra false refusal), và 3 ca kiểm tra rò rỉ PII / thông tin nội bộ.
- `router.jsonl`: **84 câu hỏi tiếng Việt** (56 `dev` / 28 `test`) phủ đủ 7 ý định (`fact_lookup`, `fetch_doc`, `explain`, `compare`, `exam_prep`, `connect`, `other`), bao gồm câu paraphrase đời thường và câu gõ không dấu để huấn luyện & hiệu chuẩn `EmbeddingRouter` / `CascadeRouter` (`quycheneu train-router`, `quycheneu experiment run router_calibration.json`).
- `official_contacts.json`: **Danh mục liên hệ công vụ chính thức** của 9 đơn vị thuộc NEU và Bộ GD&ĐT (nguồn whitelist cho Guardrail G3, quản lý tách biệt với PII cá nhân).
- Ghi chú: bộ câu hỏi `dev` được xây dựng cùng kho tài liệu 76 văn bản quy chế & quy trình học vụ NEU phục vụ kiểm chứng kiến trúc System 1 / System 2 và bảo mật cục bộ.
