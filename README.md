# Học vụ NEU (`quycheneu`)

**Học vụ NEU** là hệ thống trợ lý AI cục bộ giúp sinh viên tra cứu **văn bản quy chế đào tạo, chuẩn đầu ra, chương trình học, giáo trình và hồ sơ cá nhân** ngay trên máy tính cá nhân, kèm **số trang trích dẫn chính xác**.

Hệ thống kết hợp cơ chế suy luận hai tầng:
- ⚡ **System 1 (Nghĩ nhanh):** Phân loại ý định, kiểm duyệt an toàn (Guardrails) và trả lời tức thì các câu hỏi tra cứu sự kiện đơn giản mà không cần gọi mô hình ngôn ngữ lớn (LLM).
- 🧠 **System 2 (Nghĩ chậm):** Agent xây dựng trên **LangGraph** kết hợp tìm kiếm toàn văn **BM25 (SQLite FTS5)** và **Đồ thị tri thức (Knowledge Graph)** cùng mô hình ngôn ngữ cục bộ (**Ollama**) để giải quyết các câu hỏi giải thích, so sánh và liên kết phức tạp.

---

## 🚀 Hướng dẫn Cài đặt & Khởi chạy

### 1. Cài đặt môi trường
```bash
python -m venv .venv
.venv\Scripts\activate
pip install -e ".[ui,docx]"
```

### 2. Khởi chạy giao diện Web với dữ liệu Quy chế NEU mẫu
```bash
quycheneu ui --demo
```
Trình duyệt sẽ mở giao diện chat tại **http://localhost:8000**.

Một số câu hỏi thử nghiệm:
- *Một tín chỉ yêu cầu tối thiểu bao nhiêu giờ giảng lý thuyết?*
- *Điều kiện để sinh viên được xét và công nhận tốt nghiệp gồm những gì?*
- *Học phần tương đương và học phần thay thế khác nhau như thế nào?*
- *Sinh viên tốt nghiệp xếp loại Xuất sắc khi điểm trung bình tích lũy toàn khóa trong khoảng nào?*

### 3. Nạp thêm tài liệu mới
```bash
quycheneu add duong_dan_thu_muc_tai_lieu --course "Quy chế"
quycheneu ui
```

### 4. Sử dụng với mô hình ngôn ngữ cục bộ (Ollama)
1. Cài đặt **[Ollama](https://ollama.com/download)**.
2. Tải mô hình tiếng Việt/đa ngôn ngữ nhẹ:
   ```bash
   ollama pull qwen2.5:3b
   ```
3. Chạy lại `quycheneu ui`. Nếu máy chưa bật Ollama, hệ thống tự động chuyển sang chế độ trích xuất câu trực tiếp từ tài liệu (*offline extractive mode*).

---

## 🛠️ Các lệnh dòng lệnh (CLI)

| Lệnh | Chức năng |
|---|---|
| `quycheneu ui [--demo]` | Mở giao diện web chat Học vụ NEU |
| `quycheneu add <đường_dẫn>` | Nạp file hoặc thư mục tài liệu (`.docx`, `.pdf`, `.md`, `.txt`) |
| `quycheneu ask "<câu_hỏi>" [--trace]` | Hỏi đáp trực tiếp trên terminal kèm chi tiết từng bước xử lý |
| `quycheneu docs` | Liệt kê danh sách tài liệu đã nạp |
| `quycheneu library` | Xem cây mục lục: Học kỳ → Môn học → Tài liệu → Chủ đề |
| `quycheneu graph [thực_thể]` | Tra cứu Đồ thị tri thức (Knowledge Graph) |
| `quycheneu facts` | Xem bảng thông tin định lượng đã trích xuất |
| `quycheneu traces` / `trace <id>` | Xem lịch sử truy vết các bước suy luận |
| `quycheneu audit` | Xem nhật ký kiểm toán bảo mật |
| `quycheneu eval` | Chạy đánh giá thực nghiệm hệ thống trên bộ dữ liệu chuẩn |
