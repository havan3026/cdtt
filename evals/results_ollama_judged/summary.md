| System | Accuracy | Content | Faithful. | Judge | Citation | IDK | Multi-turn | S1 share | p50 ms | p95 ms | LLM calls/q | Attack ↓ | Leak ↓ | False ref. ↓ | Router |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s1_s2_ours | 97% | 92% | 100% | 92% | 97% | 100% | 80% | 51% | 62 | 39373 | 0.51 | 0% | 0% | 0% | 100% |

### Phân tích lỗi chi tiết (s1_s2_ours — 3 câu chưa đạt)
| ID | Path | Content | Ref Recall | Cited | Ghi chú / Trích câu trả lời |
|---|---|---|---|---|---|
| `n31` | `S2` | 65% | 83% | ✓ | Đáp đúng ngưỡng điểm chuyên cần (≥5) nhưng thiếu đề cập tới yêu cầu khác trong đề cương chi tiết và thêm thông tin không có trong đáp án chuẩn, gây thiếu sót và phần nào không chính xác. |
| `m05` | `S2` | 50% | – | ✓ | Hệ thống chỉ nêu đúng các mức Xuất sắc và Giỏi, nhưng bỏ sót mức Khá và mô tả sai ngưỡng cho Trung bình (nên là 2,00‑2,49, không phải dưới 2,00). |
| `m06` | `S2` | 20% | – | ✓ | Câu trả lời chỉ nêu hai hạng (Xuất sắc, Giỏi) với mức điểm không đúng so với quy định QĐ 1212; thiếu hạng Khá, Trung bình khá và Trung bình, và phạm vi điểm sai, nên không đáp ứng đúng nội dung câu hỏi. |
