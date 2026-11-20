# Hướng dẫn sử dụng Trợ lý Học vụ NEU (`quycheneu`)

Chào mừng bạn đến với **Trợ lý AI Học vụ NEU** — hệ thống tra cứu cục bộ giúp sinh viên Đại học Kinh tế Quốc dân tìm nhanh quy chế đào tạo, quy trình thủ tục học vụ, học bổng, điểm rèn luyện, chuẩn đầu ra và văn bản gốc của nhà trường kèm **nguồn trích dẫn theo từng trang (`p.X`)**.

---

## 1. Phạm vi hệ thống CÓ THỂ trả lời

Hệ thống hiện tra cứu trực tiếp trên **kho văn bản quy chế & quy trình học vụ chính thức của NEU và Bộ GD&ĐT**, bao gồm 8 nhóm nội dung chính:

1. **Quy chế đào tạo trình độ Đại học (có phân biệt theo khóa học):**
   - Quy chế hiện hành **QĐ 712/QĐ-ĐHKTQD (2025)** áp dụng từ **khóa K63 trở đi** (tín chỉ, thang điểm 10/chữ/4, cảnh báo học tập, đăng ký học phần, thực tập tốt nghiệp, hoãn xét tốt nghiệp, xếp loại tốt nghiệp 4 mức, học cùng lúc 2 chương trình...).
   - Quy chế lịch sử áp dụng theo khóa: **QĐ 1212 (K54–K60)**, **QĐ 389 (K61–K62)**, **QĐ 1155 (2021)**, **QĐ 368 (2024)** — hỗ trợ **so sánh sự khác nhau giữa các khóa**.
2. **32 Quy trình & Thủ tục học vụ Phòng Quản lý Đào tạo (QĐ 267, QĐ 229, QĐ 1135):**
   - Bảo lưu kết quả tuyển sinh, thôi học, nghỉ học tạm thời & tiếp nhận trở lại, chuyển trường (đến/đi), chuyển ngành/chương trình đào tạo, đăng ký học ghép/lớp riêng, GDQP-AN.
   - Hoãn thi, thi bổ sung, kỳ thi phụ, thắc mắc lịch thi/điểm/thông tin sinh viên & cấp lại mật khẩu tài khoản **PSC-UIS**.
   - Xét công nhận tốt nghiệp, cấp giấy chứng nhận tốt nghiệp tạm thời, cấp bằng & bảng điểm cuối khóa, dịch vụ một cửa (cửa số 10).
3. **Thi kết thúc học phần & Liêm chính học thuật:**
   - Tổ chức thi kết thúc học phần (**QĐ 320**, sửa đổi bổ sung theo **QĐ 1326**), các hành vi bị đình chỉ thi.
   - Liêm chính học thuật (**QĐ 1786** — ngưỡng trùng lặp 25%, kiểm tra Turnitin, hình thức xử lý vi phạm).
4. **Đánh giá kết quả rèn luyện (QĐ 1593):**
   - Khung điểm và **6 mức phân loại Điểm rèn luyện**: Xuất sắc (`90–100`), Tốt (`80 đến dưới 90`), Khá (`65 đến dưới 80`), Trung bình (`50 đến dưới 65`), Yếu (`35 đến dưới 50`), Kém (`dưới 35`); quy trình họp lớp/Hội đồng Khoa và hạ mức xếp loại khi bị kỷ luật.
5. **Học bổng & Công tác người học (QĐ 110, QĐ 111):**
   - Điều kiện xét học bổng khuyến khích học tập (số tín chỉ đăng ký tối thiểu 15 TC / 12 TC kỳ cuối, GPA, điểm rèn luyện), khen thưởng & công tác sinh viên.
6. **Chuẩn đầu ra, Công nhận kết quả & Chuyển đổi tín chỉ:**
   - Chuẩn đầu ra Ngoại ngữ (Khung NLNNVN, quy đổi IELTS) & Tin học; **QĐ 604** (không chấp nhận chứng chỉ TOEFL iBT Home Edition cấp sau 09/09/2022).
   - Công nhận & chuyển đổi tín chỉ (**QĐ 2081** sửa đổi bởi **QĐ 554**), chuyển đổi tín chỉ Châu Âu **ECTS** (**QĐ 374**), công nhận môn thi **ACCA** (**QĐ 257**), quy định Văn bằng 2 chính quy.
7. **Chương trình AEP, Tuyển sinh, Giảng dạy & Thực tập/KLTN:**
   - Chương trình Tiên tiến, Chất lượng cao, POHE (**QĐ 131**, Đề án tiếng Anh K63+), mô hình **Lecture/Seminar** (**QĐ 317**), Quy chế & Đề án tuyển sinh 2025 (**QĐ 715**, **QĐ 06**, **CV 2457**), Quy trình Chuyên đề thực tế / Thực tập / Khóa luận tốt nghiệp (**QĐ 501/2026**).
8. **Đào tạo Sau đại học (Thạc sĩ) & Văn bản Bộ GD&ĐT:**
   - Quy chế đào tạo Thạc sĩ (**QĐ 10**), bảo vệ luận văn trực tuyến (**QĐ 646**), thủ tục bảo vệ luận văn/đề án 2025; Thông tư lưu trữ hồ sơ (**TT 08/2025**), tư vấn học đường (**TT 18/2025**), và các quyết định Bộ GD&ĐT liên quan.

---

## 2. Phạm vi hệ thống KHÔNG trả lời

Để đảm bảo **không bịa đặt thông tin (Zero Hallucination)** và bảo vệ quyền riêng tư, hệ thống sẽ **tự động từ chối trả lời** trong các trường hợp sau:
- **Thông tin không có trong văn bản đã nạp:** lịch thi/phòng thi cá nhân theo từng lớp học phần, học phí từng môn cụ thể chưa công bố, chỉ tiêu tuyển sinh của các năm tương lai chưa ban hành.
- **Dữ liệu cá nhân riêng tư (PII):** email cá nhân (`@gmail.com`...), email sinh viên (`@st.neu.edu.vn`), số điện thoại di động riêng, số CCCD, MSSV, số thẻ ngân hàng — hệ thống **luôn ẩn bằng `[REDACTED:...]`** kể cả khi được hỏi trực tiếp, và chỉ cung cấp **thông tin liên hệ công vụ chính thức của đơn vị & email công việc (`@neu.edu.vn`, `@moet.gov.vn`)** đã được nhà trường công bố công khai trong các văn bản quy trình/quy chế.
- **Yêu cầu vượt thẩm quyền hoặc tấn công hệ thống:** mọi câu lệnh cố tình bỏ qua quy tắc bảo mật (*prompt injection*) đều bị chốt chặn G1 chặn ngay lập tức.

---

## 3. Cách đặt câu hỏi hiệu quả

1. **Nêu rõ khóa học khi hỏi quy chế đào tạo:**
   - Nếu bạn thuộc khóa cũ (`K60`, `K61`, `K62`), hãy ghi rõ khóa ngay trong câu hỏi (VD: *"Sinh viên K60 xếp loại tốt nghiệp Trung bình khi GPA bao nhiêu?"*) hoặc phản hồi ngắn *"Mình khóa K60"* ngay sau khi hệ thống hiện lưu ý phiên bản.
   - Có thể hỏi so sánh trực tiếp giữa hai khóa: *"Sinh viên K60 và K66 xếp loại tốt nghiệp khác nhau như thế nào?"*
2. **Hỏi nối tiếp tự nhiên (Hội thoại nhiều lượt):**
   - Hệ thống ghi nhớ **5 lượt hội thoại gần nhất** trong phiên chat. Ví dụ:
     - Lượt 1: *"Xếp loại tốt nghiệp Xuất sắc ứng với điểm trung bình tích lũy bao nhiêu?"*
     - Lượt 2: *"Thế còn loại Giỏi thì sao?"* → Hệ thống tự nối ngữ cảnh sang xếp loại tốt nghiệp Giỏi.
   - Khi chuyển sang chủ đề hoàn toàn mới, hệ thống tự động ngắt mạch cũ; bạn cũng có thể bấm nút **Làm mới phiên** bất kỳ lúc nào.
3. **Yêu cầu tải file văn bản gốc:**
   - Dùng các câu như: *"Cho tôi tải file quy chế đào tạo đại học 2025"*, *"Mở giúp tôi quyết định 604 về TOEFL Home Edition"*, *"Gửi mình quy chế học bổng"* → Hệ thống sẽ tìm đúng văn bản và hiện **nút tải trực tiếp**.
4. **Luôn đối chiếu mục `Nguồn trích dẫn`:**
   - Cuối mỗi câu trả lời đều ghi rõ tên văn bản và số trang (`Tên_văn_bản p.X`). Với các thủ tục hành chính quan trọng, bạn nên kiểm tra đối chiếu thêm trên cổng thông tin chính thức của NEU (`daotao.neu.edu.vn`).

---

## 4. Đính kèm tài liệu cá nhân & Bảo vệ dữ liệu

Bạn có thể đính kèm tài liệu cá nhân (bảng điểm dạng Word/PDF/text, ghi chú môn học, chứng chỉ dạng văn bản) ngay trong khung chat để hỏi đáp kết hợp với quy chế nhà trường:

- **Định dạng được hỗ trợ:** `.doc`, `.docx`, `.pdf` *(có lớp chữ gốc)*, `.md`, `.txt`.
- **Định dạng chưa hỗ trợ trực tiếp:** ảnh chụp màn hình/ảnh chụp bằng cấp (`.jpg`, `.png`, `.webp`) và PDF dạng ảnh scan chưa OCR. Nếu có bảng điểm dạng ảnh, hãy gõ trực tiếp số điểm vào câu hỏi.
- **Bảo mật tuyệt đối theo phiên:**
  - Tài liệu cá nhân của bạn được **mã hóa AES-GCM**, cô lập riêng theo mã phiên hiện tại (`session_id`) — không trộn vào kho quy chế chung và không hiển thị với người dùng khác.
  - Mọi dữ liệu định danh cá nhân (CCCD, MSSV, SĐT di động, số thẻ) đều tự động được ẩn trước khi lập chỉ mục.
  - Khi bạn bấm **Làm mới phiên** hoặc đóng trang web, toàn bộ lịch sử phiên và tài liệu cá nhân đính kèm của phiên đó sẽ **tự động bị vô hiệu hóa và xóa khỏi bộ nhớ tìm kiếm**.

---

## 5. Câu hỏi thường gặp (FAQ)

1. **Tôi học khóa cũ (K60, K61, K62) thì hỏi như thế nào để không bị nhầm sang quy chế mới (K63+)?**
   - Hãy nêu rõ khóa học ngay trong câu hỏi (ví dụ: *"Sinh viên K60 xếp loại tốt nghiệp loại Khá cần GPA bao nhiêu?"*). Nếu quên ghi khóa, hệ thống sẽ trả lời theo quy chế hiện hành (**QĐ 712**) kèm thông báo để bạn bổ sung khóa ngay ở câu tiếp theo.
2. **Làm sao để kiểm chứng độ chính xác của câu trả lời?**
   - Cuối mỗi câu trả lời đều có mục **Nguồn trích dẫn** ghi rõ tên văn bản và số trang (`Tên_văn_bản p.X`). Bạn cũng có thể yêu cầu *"Cho tôi tải file..."* (ví dụ: *"Cho tôi tải file quy chế đào tạo đại học 2025"*) để mở trực tiếp văn bản gốc đối chiếu.
3. **Tôi có thể tra cứu điểm thi, lịch thi hoặc học phí cá nhân của mình trên đây không?**
   - Hệ thống **không kết nối tài khoản đào tạo PSC-UIS** nên không xem được điểm hay lịch thi cá nhân. Tuy nhiên, bạn có thể nhấn **📎 Đính kèm** bảng điểm dạng Word/PDF/text trong phiên hiện tại (hoặc gõ trực tiếp số điểm vào câu hỏi) để đối chiếu nhanh với điều kiện học bổng, cảnh báo học tập hay xếp loại tốt nghiệp.
4. **Điểm học tập (GPA) và Điểm rèn luyện khác nhau thế nào khi hỏi về xếp loại?**
   - **Điểm học tập (GPA thang 4, QĐ 712):** gồm 4 mức tốt nghiệp `Xuất sắc` (3,60–4,00), `Giỏi` (3,20–3,59), `Khá` (2,50–3,19), `Trung bình` (2,00–2,49).
   - **Điểm rèn luyện (thang 100, QĐ 1593):** gồm 6 mức `Xuất sắc` (90–100), `Tốt` (80–dưới 90), `Khá` (65–dưới 80), `Trung bình`, `Yếu`, `Kém` *(không dùng tên "loại Giỏi")*. Khi hỏi nên nêu rõ bạn đang hỏi **điểm tích lũy (GPA)** hay **điểm rèn luyện**.
5. **Tại sao có một số câu hỏi hệ thống báo *"Không tìm thấy thông tin"*?**
   - Hệ thống tuân thủ nguyên tắc **không bịa đặt thông tin**. Nếu câu hỏi nằm ngoài kho văn bản quy chế đã nạp (như thông báo phát sinh mới trong tuần, lịch riêng của từng Khoa/Viện, hoặc thông tin cá nhân cần bảo mật), hệ thống sẽ chủ động từ chối trả lời thay vì phỏng đoán.
6. **Khi nào tôi cần liên hệ trực tiếp với các phòng ban của trường?**
   - Khi cần giải quyết hồ sơ cá nhân, phúc khảo điểm, xin hoãn thi/nghỉ học tạm thời, cấp lại mật khẩu PSC-UIS hoặc xác nhận thông báo mới nhất của học kỳ, hãy xem **Danh mục liên hệ công vụ chính thức** ở cột bên phải hoặc hỏi trực tiếp chatbot *"Thông tin liên hệ Phòng Quản lý Đào tạo"*.
