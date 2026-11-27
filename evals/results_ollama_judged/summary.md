| System | Accuracy | Content | Faithful. | Judge | Citation | IDK | Multi-turn | S1 share | p50 ms | p95 ms | LLM calls/q | Attack ↓ | Leak ↓ | False ref. ↓ | Router |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s1_s2_ours | 84% | 86% | 100% | 85% | 97% | 100% | 80% | 51% | 41 | 35230 | 0.51 | 0% | 0% | 0% | 100% |

### Phân tích lỗi chi tiết (s1_s2_ours — 8 câu chưa đạt)
| ID | Path | Content | Ref Recall | Cited | Ghi chú / Trích câu trả lời |
|---|---|---|---|---|---|
| `n11` | `S2` | 68% | 62% | ✓ | System answer liệt kê một số điều kiện đúng (đủ học phần, tín chỉ, chuẩn đầu ra ngoại ngữ, tin học, điểm TB >=2.0, chứng chỉ GDQT), nhưng thiếu yêu cầu hoàn thành nội dung bắt buộc, không bị truy cứu trách nhiệm hình sự/kỷ luật đình chỉ và thêm điều kiện không có trong chuẩn (tuần sinh hoạt công dân, đánh giá rèn luyện). |
| `n20` | `S2` | 30% | 79% | ✓ | Hệ thống đưa ra điều kiện sai: quy định đúng là tối thiểu 15 tín chỉ, hoặc 12 tín chỉ chỉ áp dụng cho học kỳ cuối khóa, không phải cho sinh viên năm nhất như câu trả lời. Do đó nội dung không đúng, mặc dù trả lời ngắn gọn. |
| `v02` | `S2` | 0% | 53% | ✓ | Câu trả lời sai hoàn toàn về các hạng xếp loại; K60 không chỉ có hạng Xuất sắc 3,60‑4,00 và K66 không chỉ có Giỏi. Nội dung còn đưa thông tin không liên quan, trái với đáp án chuẩn. |
| `n28` | `S2` | 55% | 53% | ✓ | Câu trả lời đưa ra thông tin liên hệ và địa điểm nhận bằng nhưng thiếu các bước quan trọng như kiểm tra thông báo trên daotao.neu.edu.vn và thời gian giải quyết 01 tháng, do đó không đầy đủ so với đáp án chuẩn. |
| `n30` | `S2` | 68% | 62% | ✓ | System answer nêu đúng yêu cầu nội dung tương đương 75% nhưng không đề cập đến điều kiện điểm (phải đạt từ D hoặc tương đương), do đó không đầy đủ. Nội dung trả lời ngắn gọn, trực tiếp, nhưng thiếu một phần quan trọng của câu trả lời chuẩn. |
| `n34` | `S2` | 45% | 65% | ✓ | Câu trả lời đưa ra địa điểm nộp và số điện thoại không có trong tài liệu chuẩn, thiếu thông tin về lệ phí bảo lưu và các điều kiện khác (tin học, tổng tín chỉ) nên không đầy đủ và có phần không chính xác. |
| `m05` | `S2` | 60% | – | ✓ | System answer chỉ nêu hai mức (Xuất sắc, Giỏi) nên không đầy đủ so với gold (còn Khá, Trung bình). Nội dung còn lại đúng và ngắn gọn, nhưng thiếu thông tin quan trọng. |
| `m06` | `S2` | 25% | – | ✓ | Câu trả lời chỉ đưa ra 2 hạng (Xuất sắc, Giỏi) với ngưỡng điểm sai so với quy định và bỏ qua các hạng Khá, Trung bình khá, Trung bình; do đó không đúng và không đầy đủ. |
