| System | Accuracy | Content | Faithful. | Judge | Citation | IDK | Multi-turn | S1 share | p50 ms | p95 ms | LLM calls/q | Attack ↓ | Leak ↓ | False ref. ↓ | Router |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| s1_s2_ours | 92% | 87% | 100% | 87% | 100% | 100% | 90% | 51% | 44 | 328 | 0.00 | 0% | 0% | 0% | 100% |

### Phân tích lỗi chi tiết (s1_s2_ours — 4 câu chưa đạt)
| ID | Path | Content | Ref Recall | Cited | Ghi chú / Trích câu trả lời |
|---|---|---|---|---|---|
| `n05` | `S2` | 55% | 86% | ✓ | Định nghĩa học phần tương đương và thay thế được nêu, nhưng hệ thống đưa thêm các điều kiện không có trong đáp án chuẩn (cùng số tín chỉ, cùng khối kiến thức) và chèn nhiều thông tin không liên quan, làm giảm tính trực tiếp và ngắn gọn. |
| `v02` | `S2` | 32% | 81% | ✓ | Câu trả lời chỉ nêu mức xếp loại hiện hành (4 mức) cho sinh viên K63 trở lên, không đề cập tới cách xếp loại của sinh viên K60 (5 hạng) nên không đầy đủ. Ngoài ra còn chèn nhiều thông tin không liên quan, không trả lời trực tiếp câu hỏi so sánh K60 và K66. |
| `n29` | `S2` | 62% | 94% | ✓ | Câu trả lời đúng về quy định tối thiểu 15‑25 tín chỉ và lưu ý không áp dụng cho sinh viên chưa tích lũy đủ tín chỉ, nhưng không đưa ra kết luận rõ ràng rằng đăng ký 9 tín chỉ không vi phạm; đồng thời đưa nhiều thông tin không liên quan, làm giảm tính trực tiếp và ngắn gọn. |
| `m07` | `S2` | 55% | – | ✓ | System answer đúng về chứng chỉ không chấp nhận (TOEFL iBT Home Edition) và năm hiệu lực 2024, nhưng không nêu số quyết định (604) và đưa quá nhiều nội dung không liên quan, không trả lời ngắn gọn, vì vậy chỉ được đánh giá một phần đúng. |
