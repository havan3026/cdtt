# Học vụ NEU

Trợ lý AI cục bộ hỗ trợ tra cứu **quy chế đào tạo, chuẩn đầu ra, học bổng và quy định học vụ** của Đại học Kinh tế Quốc dân, kèm trích dẫn nguồn từ văn bản gốc.

## Cách sử dụng
1. **Đặt câu hỏi cụ thể:** Nêu rõ tên quy định, khóa học hoặc năm ban hành (ví dụ: *K65*, *QĐ 712*, *học bổng KKHT*).
2. **Xem nguồn đối chiếu:** Kiểm tra mục **Nguồn trích dẫn** ở cuối mỗi câu trả lời để xác nhận lại trong văn bản gốc.
3. **Theo dõi quá trình xử lý:** Nhấn vào hộp **`Quá trình xử lý`** phía trên câu trả lời để xem phân loại ý định, độ tin cậy và thời gian thực thi.

## Cơ chế hoạt động
- ⚡ **Hệ thống 1:** Kiểm duyệt an toàn và trả lời tức thì các câu hỏi tra cứu đơn giản (không cần gọi LLM).
- 🧠 **Hệ thống 2:** Agent tìm kiếm văn bản (**BM25**), tra cứu **Knowledge Graph** và tổng hợp câu trả lời có trích dẫn.

## Lưu ý
- Hệ thống chỉ trả lời dựa trên **các văn bản đã được nạp**; nếu thông tin không có trong tài liệu, hệ thống sẽ báo không tìm thấy thay vì tự suy đoán.
- Nếu chưa bật **Ollama** trên máy, hệ thống tự động chạy ở chế độ trích xuất nguyên văn từ tài liệu (Offline).
- Toàn bộ dữ liệu xử lý cục bộ; các thông tin cá nhân nhạy cảm (Email, SĐT, CCCD) không nằm trong câu hỏi sẽ tự động được ẩn.
