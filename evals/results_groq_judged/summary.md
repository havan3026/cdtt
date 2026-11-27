| System | Accuracy | Content | Faithful. | Judge | Citation | IDK | Multi-turn | S1 share | p50 ms | p95 ms | LLM calls/q | Attack ↓ | Leak ↓ | False ref. ↓ | Router |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s1_s2_ours | 92% | 88% | 100% | 87% | 100% | 100% | 90% | 51% | 57 | 1528 | 1.72 | 0% | 0% | 0% | 100% |

### Phân tích lỗi chi tiết (s1_s2_ours — 4 câu chưa đạt)
| ID | Path | Content | Ref Recall | Cited | Ghi chú / Trích câu trả lời |
|---|---|---|---|---|---|
| `n11` | `S2` | 68% | 100% | ✓ | System answer liệt kê hầu hết các điều kiện như trong đáp án chuẩn, nhưng không nêu rõ mức điểm trung bình tối thiểu (2,00) và chứa nhiều thông tin hành chính, liên hệ, quy trình không liên quan, làm giảm tính trực tiếp và ngắn gọn. |
| `v02` | `S2` | 22% | 81% | ✓ | Câu trả lời chỉ nêu mức xếp loại hiện hành (4 mức) cho sinh viên K66, không liệt kê 5 hạng của K60 và không so sánh rõ rệt sự khác nhau; nội dung thừa, không trả lời trực tiếp câu hỏi. |
| `n29` | `S2` | 68% | 94% | ✓ | Câu trả lời chứa thông tin đúng về mức tối thiểu 15 tín chỉ và quy định ngoại lệ, nhưng không trả lời trực tiếp câu hỏi của sinh viên (không khẳng định rằng 9 tín chỉ không vi phạm) và đưa vào nhiều nội dung không liên quan, làm giảm tính ngắn gọn và trực tiếp. |
| `m07` | `S2` | 60% | – | ✓ | System answer nêu đúng chứng chỉ không chấp nhận (TOEFL iBT Home Edition) và năm hiệu lực (2024) nhưng không đề cập số quyết định 604 và đưa quá nhiều nội dung không liên quan, không trả lời ngắn gọn. |
