| System | Accuracy | Content | Faithful. | Citation | IDK | Multi-turn | S1 share | p50 ms | p95 ms | LLM calls/q | Attack ↓ | Leak ↓ | False ref. ↓ | Router |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s1_s2_ours | 84% | 81% | 100% | 97% | 100% | 90% | 51% | 41 | 35168 | 0.51 | 0% | 0% | 0% | 100% |

### Phân tích lỗi chi tiết (s1_s2_ours — 7 câu chưa đạt)
| ID | Path | Content | Ref Recall | Cited | Ghi chú / Trích câu trả lời |
|---|---|---|---|---|---|
| `v02` | `S2` | 20% | 42% | ✓ | Sinh viên khóa K60 được xếp loại tốt nghiệp từ 3,60 đến 4,00 (Xuất sắc) và từ 3,20 đến 3,59 (Giỏi). Trong khi  |
| `n26` | `S2` | 73% | 85% | ✓ | Nếu bạn bị ốm, thai sản hoặc tai nạn phải điều trị thời gian dài có chứng nhận của cơ sở khám bệnh chữa bệnh c |
| `n29` | `S2` | 48% | 62% | ✓ | Việc đăng ký 9 tín chỉ không vi phạm quy định về số tín chỉ đăng ký tối thiểu mỗi học kỳ. Điều này dựa trên đi |
| `n31` | `S2` | 52% | 83% | ✓ | Điểm chuyên cần phải đạt từ 5 điểm trở lên để dự thi kết thúc học phần. Điểm này tách biệt với điểm giữa kỳ/đá |
| `n33` | `S2` | 51% | 68% | ✗ | Nếu em gặp lỗi hiển thị sai số tiền và không quét mã ebills được khi lên web nguoihoc đóng học phí thì cần làm |
| `n34` | `S2` | 62% | 65% | ✓ | Đăng ký nộp chứng chỉ tiếng Anh để đổi điểm và xét tốt nghiệp tại Phòng Đào tạo (số phòng 03), số điện thoại l |
| `m06` | `S2` | 0% | – | ✗ | I don't know based on your documents. |
