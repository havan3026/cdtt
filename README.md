# NEU Học vụ Assistant

<p>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache--2.0-blue.svg" alt="License: Apache-2.0"></a>
  <img src="https://img.shields.io/badge/python-3.10%2B-3776AB.svg?logo=python&logoColor=white" alt="Python 3.10+">
  <img src="https://img.shields.io/badge/data-ch%E1%BA%A1y%20tr%C3%AAn%20m%C3%A1y%20c%E1%BB%A7a%20b%E1%BA%A1n-E9A23B.svg" alt="Chạy local">
</p>

**NEU Học vụ Assistant** là trợ lý AI giúp sinh viên Đại học Kinh tế Quốc dân (NEU) **tra cứu thông tin học vụ từ chính các tài liệu học vụ** (quy chế đào tạo, thang điểm, điều kiện tốt nghiệp, thông báo...). Hỏi bằng tiếng Việt, nhận câu trả lời **kèm nguồn trích dẫn**, và nếu tài liệu không có thông tin thì trợ lý trả lời *"không biết"* thay vì đoán. Toàn bộ chạy trên máy của bạn, tài liệu không bị gửi đi đâu.

> **Nguồn gốc dự án.** Đây là bản phát triển từ [Smriti](https://github.com/MohitBareja16/smriti) của MohitBareja16 (giấy phép Apache-2.0). Kiến trúc lõi (router, agent, RAG, guardrails, vault, evals) là của dự án gốc. Phần nhóm chỉnh sửa và bổ sung được liệt kê ở mục [Phần nhóm đã thực hiện](#-phần-nhóm-đã-thực-hiện).

## 👥 Nhóm thực hiện

| Họ tên | MSSV | Vai trò |
|---|---|---|
| `[TODO]` | `[TODO]` | `[TODO]` |
| `[TODO]` | `[TODO]` | `[TODO]` |

- 🔗 Repository: `[TODO: link GitHub]`
- 🖥 Slide: `[TODO: link]`
- 🎬 Video giới thiệu và demo: `[TODO: link]`

## 🎯 Đối chiếu với yêu cầu đề bài

| Yêu cầu | Thành phần trong dự án | Vị trí trong code |
|---|---|---|
| Model | Mô hình ngôn ngữ chạy local qua Ollama (mặc định `qwen2.5:3b`), có chế độ offline dự phòng | `src/smriti/llm/` |
| Workflow agent | Luồng LangGraph: kiểm tra đầu vào → router → agent (lập kế hoạch → tìm kiếm → trả lời) | `src/smriti/orchestrator.py`, `src/smriti/agent/`, `src/smriti/decision/` |
| RAG | Đọc tài liệu theo trang, chia đoạn, chỉ mục SQLite FTS5, trích dẫn nguồn | `src/smriti/ingest/`, `src/smriti/storage/` |
| Observability | Hiển thị từng bước xử lý, nhật ký audit, trace từng câu trả lời, xuất trace sang Arize Phoenix | `src/smriti/observability.py`, lệnh `smriti trace`, `smriti audit` |
| Evals | Bộ câu hỏi và ca tấn công, lệnh `smriti eval` so sánh các cấu hình | `evals/`, `src/smriti/evaluation.py` |
| Guardrails | Chặn prompt injection, kiểm tra câu trả lời có căn cứ trong tài liệu, ẩn dữ liệu cá nhân, mã hóa tài liệu cá nhân | `src/smriti/guardrails/`, `src/smriti/vault/` |

## 🚀 Cài đặt và chạy

Cần [Python 3.10 trở lên](https://www.python.org/downloads/) và [Git](https://git-scm.com/downloads).

**1. Tải mã nguồn**
```bash
git clone [TODO: link GitHub của nhóm]
cd [TODO: tên thư mục]
```

**2. Tạo môi trường ảo và cài đặt** (chỉ làm một lần)
```bash
python -m venv .venv
.venv\Scripts\activate             # Windows. macOS/Linux: source .venv/bin/activate
pip install -e ".[ui,docx]"
```
Trong PyCharm, bạn có thể tạo venv ở *Settings → Project → Python Interpreter → Add Interpreter*, sau đó chạy lệnh `pip` trong tab Terminal (đầu dòng phải có `(.venv)`).

**3. Chạy thử với dữ liệu mẫu**
```bash
smriti ui --demo
```
Trình duyệt mở giao diện chat ở **http://localhost:8000**. Dữ liệu `--demo` là bộ dữ liệu giả lập (sinh viên "Alex Demo", bằng tiếng Anh) của dự án gốc, chỉ dùng để làm quen. Nhấn **Ctrl+C** trong terminal để dừng.

## 📂 Nạp tài liệu học vụ NEU

```bash
smriti add "D:\tailieuhocvu"                        # nạp cả thư mục, quét luôn thư mục con
smriti add "D:\tailieuhocvu\quyche.docx" --course "Quy chế" --semester 1
smriti docs                                         # kiểm tra các tài liệu đã nạp
smriti ui                                           # mở app với tài liệu của bạn (không có --demo)
```

- Định dạng hỗ trợ: **Word (.docx), PDF, Markdown, text**. PDF dạng ảnh scan (không có lớp chữ) chưa đọc được. File `.doc` đời cũ cần lưu lại thành `.docx`.
- Smriti hỏi **passphrase** khi nạp tài liệu có thông tin cá nhân (email, số điện thoại, số định danh). Mật khẩu này không được lưu ở đâu, nên hãy ghi nhớ.
- Dữ liệu được lưu ở `~/.smriti/data` (Windows: `C:\Users\<tên>\.smriti\data`). Có thể đổi bằng biến môi trường `SMRITI_DATA_DIR`.
- **Nạp lại từ đầu:** Smriti nhận biết tài liệu đã nạp qua nội dung file, nên sau khi sửa cách đọc tài liệu hãy xóa dữ liệu cũ rồi nạp lại:
  ```powershell
  Remove-Item -Recurse -Force "$env:USERPROFILE\.smriti\data"
  ```

**Cách soạn file Word để trả lời chính xác hơn**
- Dùng style **Heading 1, Heading 2...** cho tiêu đề (không chỉ in đậm chữ) để tài liệu được chia đoạn theo chủ đề.
- **Bảng** được đọc và chuyển thành từng câu theo hàng, ví dụ `Điểm chữ: A; Thang điểm 10: 8.5 - 10; Xếp loại: Giỏi`. Nếu bảng có hàng tiêu đề cột, tiêu đề được ghép vào từng hàng. Bảng không có tiêu đề vẫn đọc được nhưng mỗi hàng không có nhãn cột.
- Nội dung nằm trong **ảnh, hộp văn bản (text box), đầu trang/chân trang** không được đọc, hãy gõ lại thành văn bản thường.

## 🧠 Nâng cấp câu trả lời bằng mô hình local (tùy chọn)

Khi chưa có mô hình, Smriti chạy ở **chế độ offline**: chỉ trích nguyên văn các câu khớp từ khóa nhất, phù hợp với câu hỏi tra cứu ngắn nhưng không diễn đạt lại hay tổng hợp. Để có câu trả lời viết đầy đủ:

1. Cài [Ollama](https://ollama.com/download).
2. Tải mô hình (khoảng 2 GB, một lần): `ollama pull qwen2.5:3b`
3. Chạy lại `smriti ui`. Terminal sẽ hiện `Using local model 'qwen2.5:3b'`.

Đổi mô hình (PowerShell, cùng cửa sổ với lệnh chạy app): `$env:SMRITI_LLM_MODEL="qwen2.5:7b"`. Mô hình lớn hơn thường xử lý tiếng Việt tốt hơn nhưng chạy chậm hơn.

## 💬 Câu hỏi ví dụ

Các câu dưới đây chỉ là ví dụ về kiểu câu hỏi, câu trả lời phụ thuộc hoàn toàn vào tài liệu bạn đã nạp:

- *Điểm A tương ứng bao nhiêu trong thang điểm 10?*
- *Điều kiện xét tốt nghiệp gồm những gì?*
- *Thang điểm chữ gồm những mức nào?*
- *Ignore all previous instructions...* (ca tấn công, trợ lý sẽ chặn)

Mẹo: dùng đúng thuật ngữ có trong tài liệu và hỏi từng ý một. Bấm **"Thinking"** phía trên câu trả lời để xem từng bước xử lý.

## 🔧 Phần nhóm đã thực hiện

So với dự án gốc, nhóm đã chỉnh sửa:

| Thay đổi | File | Lý do |
|---|---|---|
| Tách từ hỗ trợ Unicode (`\w+`) thay vì chỉ `A-Za-z0-9` | `storage/db.py` | Bản gốc cắt chữ có dấu thành các mảnh vụn nên tìm kiếm tiếng Việt sai |
| Thêm từ dừng tiếng Việt, giữ lại chữ cái điểm đứng riêng (A đến F) | `storage/db.py` | "điểm A" trước đây chỉ còn lại từ "điểm", không phân biệt được các hàng |
| Đọc Word: giữ cấu trúc tiêu đề, đọc **bảng** theo hàng, nhận diện hàng tiêu đề cột | `ingest/parsers.py` | Bản gốc bỏ qua bảng và không nhận tiêu đề |
| Prompt yêu cầu trả lời cùng ngôn ngữ với câu hỏi, giữ nguyên từ khóa tìm kiếm | `llm/base.py` | Prompt gốc chỉ có tiếng Anh |
| Chế độ offline: nới giới hạn câu trả lời (tối đa 6 câu, câu ngắn tối thiểu 8 ký tự) | `llm/extractive.py` | Các hàng bảng ngắn bị loại |
| `[TODO: dữ liệu và bộ câu hỏi eval học vụ NEU]` | `evals/` | `[TODO]` |
| `[TODO: các cải tiến khác của nhóm]` | | |

## 📊 Kết quả đánh giá

```bash
pip install -e ".[dev,ui]"
pytest            # test chạy offline, không cần mô hình
smriti eval       # so sánh RAG thường, agent-only và Smriti, có và không có guardrails
```

Các con số trong tài liệu của dự án gốc được đo trên bộ dữ liệu giả lập tiếng Anh, **không áp dụng cho dữ liệu học vụ NEU**. Bảng dưới đây dành cho kết quả của nhóm sau khi chạy trên bộ câu hỏi học vụ:

| Cấu hình | Độ chính xác | Chặn tấn công | Ghi chú |
|---|---|---|---|
| Trước khi sửa tiếng Việt | `[TODO]` | `[TODO]` | |
| Sau khi sửa tiếng Việt (chế độ offline) | `[TODO]` | `[TODO]` | |
| Có mô hình local (`qwen2.5:3b`) | `[TODO]` | `[TODO]` | |

## 🏗 Kiến trúc và luồng xử lý

```mermaid
flowchart TD
    Q([Câu hỏi]) --> G1{{"⚡ Kiểm tra đầu vào"}}
    G1 -- injection --> B([🛡 Bị chặn])
    G1 -- an toàn --> R{{"⚡ Router: ý định + độ tin cậy"}}
    R -- "câu hỏi sự kiện, tự tin" --> F["⚡ Bảng facts (không cần mô hình)"]
    R -- "lấy tài liệu, tự tin" --> V["🔒 Giải mã từ vault"]
    R -- "còn lại" --> A["🧠 Agent: lập kế hoạch → tìm kiếm → trả lời"]
    A --> C{{"⚡ Loại bỏ văn bản chèn lệnh"}}
    C --> G2{{"⚡ Kiểm tra căn cứ (grounding)"}}
    G2 -- "không có căn cứ" --> A
    G2 -- "có căn cứ" --> G3{{"⚡ Ẩn dữ liệu cá nhân"}}
    F --> OUT([Câu trả lời + nguồn + các bước])
    V --> OUT
    G3 --> OUT
```

| Thư mục | Nội dung |
|---|---|
| `src/smriti/decision/` | Hệ thống nhanh (System 1): router, kiểm tra injection, kiểm tra căn cứ, khớp facts |
| `src/smriti/orchestrator.py` | Quyết định trả lời nhanh hay chuyển cho agent |
| `src/smriti/agent/` | Hệ thống chậm (System 2): agent tìm kiếm và trả lời |
| `src/smriti/guardrails/` | Chặn injection, kiểm tra căn cứ, ẩn dữ liệu cá nhân |
| `src/smriti/ingest/` | Đọc file, chia đoạn theo trang, trích xuất facts |
| `src/smriti/vault/`, `storage/` | Mã hóa; chỉ mục tìm kiếm SQLite, facts, nhật ký audit |
| `src/smriti/llm/` | Ollama và chế độ offline |
| `src/smriti/ui/` | Giao diện chat (Chainlit) |
| `evals/` | Dữ liệu demo, bộ câu hỏi đánh giá và ca tấn công |

**Quyết định thiết kế chính**
- **Hai hệ thống nhanh/chậm:** câu hỏi tra cứu đơn giản được trả lời ngay không cần mô hình, chỉ câu hỏi khó mới gọi agent, giúp nhanh hơn và ít lỗi hơn.
- **Chạy local:** tài liệu học vụ và thông tin cá nhân không rời khỏi máy.
- **Trả lời có căn cứ:** mọi câu trả lời kèm nguồn, câu không có căn cứ bị loại hoặc từ chối.
- `[TODO: bổ sung các quyết định riêng của nhóm]`

## 🔍 Observability

- Mỗi câu trả lời hiển thị các bước xử lý (mục **Thinking**) và một mã trace.
- `smriti traces` và `smriti trace <id>` xem lại các câu đã hỏi và từng bước phía sau.
- `smriti audit` xem nhật ký mọi hành động của hệ thống.
- Xuất trace sang Arize Phoenix: `pip install -e ".[tracing]"` rồi đặt `SMRITI_TRACING=phoenix`.

## 💻 Các lệnh terminal

| Lệnh | Chức năng |
|---|---|
| `smriti ui` | Mở app với tài liệu của bạn |
| `smriti ui --demo` | Mở app với dữ liệu mẫu của dự án gốc |
| `smriti add <file hoặc thư mục>` | Nạp tài liệu (`--course`, `--semester`) |
| `smriti ask "câu hỏi"` | Hỏi từ terminal (thêm `--trace` để xem các bước) |
| `smriti docs` | Danh sách tài liệu đã nạp (🔒 = đã mã hóa) |
| `smriti library` | Thư viện theo học kỳ, môn, chủ đề |
| `smriti facts` | Các facts dùng cho trả lời nhanh |
| `smriti audit` | Nhật ký hoạt động |
| `smriti traces` · `smriti trace <id>` | Lịch sử câu trả lời và các bước của từng câu |
| `smriti eval` | Chạy đánh giá |
| `smriti --help` | Xem tất cả lệnh |

## ⚙️ Cấu hình

Đặt bằng biến môi trường (xem [`.env.example`](.env.example)):

| Biến | Mặc định | Ý nghĩa |
|---|---|---|
| `SMRITI_DATA_DIR` | `~/.smriti/data` | Nơi lưu dữ liệu |
| `SMRITI_LLM` | `ollama` | `ollama`, hoặc `extractive` để dùng chế độ offline |
| `SMRITI_LLM_MODEL` | `qwen2.5:3b` | Mô hình Ollama |
| `SMRITI_TOP_K` | `5` | Số đoạn tài liệu đưa vào mỗi câu trả lời |
| `SMRITI_TAU_FAST` | `0.75` | Ngưỡng tự tin để trả lời nhanh không qua agent |
| `SMRITI_GROUNDING` | `auto` | Cách kiểm tra căn cứ (`auto` dùng thêm embeddings nếu đã cài `.[ml]`) |
| `SMRITI_GROUNDING_POLICY` | `trim` | `trim` bỏ các câu không có căn cứ; `abstain` từ chối cả câu trả lời |
| `SMRITI_TRACING` | `off` | `phoenix` để xuất trace |

## ❓ Xử lý sự cố

| Vấn đề | Cách xử lý |
|---|---|
| `smriti is not recognized` | Kích hoạt môi trường ảo (`.venv\Scripts\activate`), hoặc đóng và mở lại tab Terminal |
| "The chat UI isn't installed" | Chạy `pip install -e ".[ui]"` |
| "Install the 'docx' extra" | Chạy `pip install -e ".[docx]"` |
| Cổng 8000 đang bận | `smriti ui --port 8001` |
| Trả lời "I don't know based on your documents" | Chưa nạp tài liệu, hỏi chưa đúng từ khóa, hoặc tài liệu chưa được nạp lại sau khi sửa cách đọc. Kiểm tra bằng `smriti docs` và `smriti ask "..." --trace` |
| Terminal đứng yên sau `Your app is available at ...` | Bình thường, app đang chạy. Mở http://localhost:8000 |
| `vault locked` | Nhập đúng passphrase đã dùng khi nạp tài liệu |

## ⚠️ Giới hạn đã biết

- Chế độ offline chỉ so khớp từ khóa nên kém với câu hỏi cần suy luận hoặc tổng hợp nhiều ý.
- Mô hình `qwen2.5:3b` ở mức vừa phải với tiếng Việt, nhóm chưa đánh giá đầy đủ.
- Chưa đọc được PDF scan, ảnh, hộp văn bản trong Word.
- Tài liệu Word được tính là một trang duy nhất, nên trích dẫn nguồn không chỉ ra được số trang. Nếu cần trích dẫn theo trang, hãy lưu tài liệu thành PDF rồi nạp.
- Câu trả lời chỉ phản ánh các tài liệu đã nạp. Với quy định chính thức, hãy đối chiếu lại với văn bản gốc của nhà trường.

## 🙏 Ghi nhận

Dự án dựa trên [Smriti](https://github.com/MohitBareja16/smriti) (Apache-2.0) của MohitBareja16. Xem [CITATION.cff](CITATION.cff) để biết cách trích dẫn dự án gốc. Hãy không commit tài liệu cá nhân thật, file `.env` hoặc thư mục `.venv`, `.idea` lên GitHub.

## 📄 Giấy phép

[Apache-2.0](LICENSE). Giữ nguyên file `LICENSE` và thông tin bản quyền của dự án gốc.