"""System-1 conversational memory: zero-LLM-call context tracking and follow-up resolution.

Designed so standalone questions add ~0 ms overhead and 0 extra LLM prompt tokens, while follow-up
questions (ellipsis, slot substitution, anaphora) are deterministically resolved into self-contained
queries in < 0.5 ms before routing and retrieval.
"""

from __future__ import annotations

import re
import time
from dataclasses import dataclass, field

from quycheneu.storage.db import content_tokens
from quycheneu.types import Answer
from quycheneu.versioning import detect_cohorts

_I = re.IGNORECASE

# Mutually-exclusive slot groups for fast slot substitution (ordered longest-first per group).
SLOT_GROUPS: dict[str, tuple[str, ...]] = {
    "rank": ("trung bình khá", "xuất sắc", "trung bình", "giỏi", "tốt", "khá", "yếu", "kém"),
    "year": (
        "năm thứ nhất", "năm thứ hai", "năm thứ ba", "năm thứ tư", "năm thứ năm",
        "năm thứ 1", "năm thứ 2", "năm thứ 3", "năm thứ 4", "năm thứ 5",
        "năm nhất", "năm hai", "năm ba", "năm tư",
        "năm 1", "năm 2", "năm 3", "năm 4", "năm 5",
    ),
    "semester": (
        "học kỳ 1", "học kỳ 2", "học kỳ 3", "học kỳ hè", "học kỳ phụ", "học kỳ chính",
        "semester 1", "semester 2", "semester 3", "semester 4",
        "semester 5", "semester 6", "semester 7", "semester 8",
    ),
    "class_type": ("lớp lecture", "lớp seminar", "lecture", "seminar"),
    "course_type": (
        "học phần tương đương", "học phần thay thế", "học phần tiên quyết",
        "học phần học trước", "học phần bắt buộc", "học phần tự chọn",
    ),
    "grade": (
        "điểm a+", "điểm b+", "điểm c+", "điểm d+",
        "điểm a", "điểm b", "điểm c", "điểm d", "điểm f", "điểm i", "điểm r", "điểm m", "điểm p",
        "ký hiệu r", "ký hiệu i", "ký hiệu m", "ký hiệu p",
        "được a+", "được b+", "được c+", "được d+",
        "được a", "được b", "được c", "được d", "được f",
        "đạt a+", "đạt b+", "đạt c+", "đạt d+",
        "đạt a", "đạt b", "đạt c", "đạt d",
        "bị f",
        "a+", "b+", "c+", "d+",
    ),
    "level": ("bậc 1", "bậc 2", "bậc 3", "bậc 4", "bậc 5", "bậc 6"),
    "program": (
        "chương trình tiên tiến", "chương trình chất lượng cao", "chương trình chính quy",
        "chương trình chuẩn", "chương trình đại trà", "chương trình pohe", "chương trình aep",
        "chương trình bằng tiếng anh", "chương trình bằng tiếng việt",
        "chất lượng cao", "tiên tiến", "đại trà", "văn bằng 2", "liên thông", "từ xa",
        "pohe", "aep", "clc",
    ),
    "capstone": (
        "khóa luận tốt nghiệp", "thực tập tốt nghiệp", "chuyên đề thực tập", "chuyên đề thực tế",
        "khóa luận", "luận văn", "đề án", "tiểu luận",
    ),
    "cert": (
        "toefl ibt home edition", "toefl ibt", "toefl", "ielts", "toeic",
        "aptis", "vstep", "cambridge", "mos", "ic3", "acca",
    ),
    "grad_req": (
        "giáo dục quốc phòng", "giáo dục thể chất",
        "tiếng anh", "ngoại ngữ", "tin học", "gdqp", "quốc phòng", "thể chất",
    ),
    "cohort": tuple(f"k{c}" for c in range(70, 49, -1)) + tuple(f"khóa {c}" for c in range(70, 49, -1)),
}

_RANGE_RE = re.compile(r"từ\s+\d+[.,]?\d*\s+đến\s+(?:dưới\s+)?\d+[.,]?\d*", _I)

_ELABORATION_PREFIX = re.compile(
    r"^\s*(?:cụ thể hơn|rõ hơn|chi tiết hơn|giải thích thêm|nói rõ hơn|nói thêm|thêm nữa|kể thêm)\b",
    _I,
)
_TRANSITION_PREFIX = re.compile(
    r"^\s*(?:thế còn|vậy còn|còn đối với|còn về|còn nếu|còn khi|còn ở|còn như|còn|"
    r"thế thì|vậy thì|thế nếu|vậy nếu|ngoài ra|tiếp theo|"
    r"what about|how about|and what|and for|what if)\b",
    _I,
)
_CONDITIONAL_FOLLOWUP = re.compile(
    r"^\s*(?:(?:thế|vậy|còn)\s+(?:nếu|khi)|nếu|what\s+if)\b|\b(?:nếu\s+bị|khi\s+bị)\b",
    _I,
)
_ELABORATION_SUFFIX = re.compile(
    r"\b(?:như vậy không|như thế không|nữa không|gì nữa|thêm không|"
    r"chi tiết hơn|rõ hơn|cụ thể hơn|giải thích thêm)\s*\??\s*$",
    _I,
)
_CONTRAST_SUFFIX = re.compile(
    r"\b(?:thì sao|ra sao|thế nào nhỉ)\s*\??\s*$",
    _I,
)
_ANAPHORA = re.compile(
    r"\b(?:quyết định|quy chế|quy định|văn bản|học phần|chứng chỉ|trường hợp|điều kiện|"
    r"mức|loại|hạng|bậc|lớp|môn|ngành|chương trình|hình thức|hành vi|điểm|khoản|điều|"
    r"thủ tục|hồ sơ|khoản phí|mức phí|học bổng|khóa luận)"
    r"\s+(?:đó|này|ấy|nêu trên|vừa nêu|vừa rồi)\b"
    r"|\b(?:quyết định|quy chế|quy định|văn bản|chứng chỉ|trường hợp|điều kiện|thủ tục|hồ sơ|hình thức|hành vi|khoản|điều)"
    r"\s+trên(?!\s+(?:\d|bao\s+nhiêu|mấy|hệ\s+thống|cổng|trang|thang|hệ|web|mạng|psc|uis))\b"
    r"|\b(?:kỳ|học kỳ|năm)\s+(?:đó|ấy|nêu trên|vừa nêu|vừa rồi)\b"
    r"|\b(?:nêu trên|vừa nêu|vừa rồi|ở trên(?!\s+(?:hệ\s+thống|cổng|trang|web|mạng|trường|psc|uis))|"
    r"bên trên|phía trên|như vậy|như thế(?!\s+nào)|đó thì|"
    r"cái đó|cái này|việc đó|việc này|nó có|nó được|nó bị|nó là|nó mất|nó cần)\b"
    r"|\b(?:that|this|those|these)\s+(?:course|document|certificate|exam|rule|decision|grade|semester|case)\b",
    _I,
)
# Exclude bare "trên" (commonly a preposition: "trên 80 điểm", "trên hệ thống PSC-UIS"),
# first-person plural "chúng em/tôi/ta/mình", and deictic "kỳ này / năm này / trường này".
_SHORT_PRONOUN = re.compile(
    r"\b(?:đó|(?<!kỳ\s)(?<!năm\s)(?<!trường\s)này|ấy|nó|"
    r"chúng(?!\s+(?:em|tôi|ta|mình))|it|its|that|this|those|these|they|them)\b",
    _I,
)

# Specific, self-contained NEU domain topics (intentionally excludes generic aspect/meta words
# like bare "sinh viên", "thủ tục", "hồ sơ", "điểm", "xếp loại", "quy định", "quy chế", "lệ phí",
# "email", "liên hệ" so contextual follow-ups such as "Nộp hồ sơ ở đâu?" or "Cần bao nhiêu điểm?"
# still inherit the prior turn's topic).
_SUBJECT_ANCHOR = re.compile(
    r"\b(?:"
    r"khóa luận|luận văn|đề án|tiểu luận|đồ án|chuyên đề(?:\s+thực tập|\s+thực tế)?|thực tập|bảo vệ|"
    r"tốt nghiệp|rèn luyện|đào tạo|tuyển sinh|học bổng|miễn giảm|trợ cấp|"
    r"học phí|lệ phí\s+(?:thi|phúc khảo|xét tuyển|cấp bằng|nhập học|học lại)|chỉ tiêu|tài chính|ký túc xá|bảo hiểm|"
    r"tín chỉ|chứng chỉ|chuẩn đầu ra|ngoại ngữ|tiếng anh|tin học|gdqp|quốc phòng|thể chất|quân sự|"
    r"liêm chính|đạo văn|trùng lặp|giáo trình|tài liệu giảng dạy|"
    r"kỳ thi|lịch thi|phòng thi|hoãn thi|thi bổ sung|thi phụ|thi lại|cấm thi|dự thi|phúc khảo|đình chỉ|"
    r"lecture|seminar|toefl|ielts|toeic|aptis|vstep|acca|ects|mos|ic3|turnitin|"
    r"chuyển trường|chuyển ngành|chuyển đổi|công nhận kết quả|bảo lưu|nghỉ học|tạm dừng|thôi học|đuổi học|tiếp nhận|"
    r"thai sản|mang thai|có bầu|bầu bí|đẻ con|đi đẻ|sinh con|tai nạn|xe tông|đâm xe|nằm viện|nhập viện|điều trị dài ngày|"
    r"văn bằng|bằng tốt nghiệp|bảng điểm|giấy chứng nhận|một cửa|cửa số 10|mật khẩu|tài khoản|psc|uis|"
    r"học lại|học cải thiện|học vượt|học ghép|học cùng lúc|hai chương trình|chương trình thứ\s+(?:hai|2)|"
    r"ngành\s*(?:2|hai|thứ\s+(?:2|hai))|(?:2|hai)\s+ngành|song bằng|song ngành|liên thông|"
    r"đăng ký học(?:\s+phần)?|đăng ký tín chỉ|rút học phần|hủy học phần|thời khóa biểu|kế hoạch đào tạo|"
    r"học phần\s+(?:tiên quyết|tương đương|thay thế|bắt buộc|tự chọn|học trước)|"
    r"cảnh báo|kỷ luật|qua môn|trượt môn|rớt môn|nợ môn|đạt môn|tạch môn|miễn học|miễn thi|"
    r"điểm rèn luyện|điểm trung bình|điểm chữ|điểm chuẩn|điểm danh|chuyên cần|điểm giữa kỳ|điểm quá trình|điểm đánh giá quá trình|điểm thành phần|điểm cuối kỳ|thang điểm|hệ điểm|"
    r"xếp loại\s+(?:tốt nghiệp|rèn luyện|học lực)|hạng tốt nghiệp|bằng\s+(?:giỏi|khá|xuất sắc|trung bình)|"
    r"chương trình\s+(?:tiên tiến|chất lượng cao|chính quy|chuẩn|đào tạo|đại trà)|"
    r"aep|pohe|clc|thạc sĩ|tiến sĩ|cao học|nghiên cứu sinh|sau đại học|mở ngành|"
    r"thẻ sinh viên|giấy xác nhận|xác nhận sinh viên|nhập học|khai giảng|bảo hiểm y tế|bhyt|"
    r"phòng\s+(?:quản lý|đào tạo|khảo thí|tài chính|công tác)|ctsv|qldt|"
    r"quy chế\s+(?:đào tạo|học bổng|rèn luyện|công tác)|hồ sơ tuyển sinh|thắc mắc về điểm|"
    r"(?:quyết định|qđ|thông tư|công văn)\s*(?:số\s*)?\d+|"
    r"cgpa|sgpa|gpa|exam|course|semester|certificate|marksheet|transcript|project|skill|tuition|thesis|scholarship"
    r")\b",
    _I,
)
_PROGRAM_QUALIFIER = re.compile(
    r"\b(?:chương trình\s+(?:tiên tiến|chất lượng cao|pohe|aep|chuẩn|đại trà|bằng tiếng anh)|"
    r"tiên tiến|chất lượng cao|pohe|aep|clc|thạc sĩ|tiến sĩ|sau đại học|văn bằng 2|liên thông|từ xa)\b",
    _I,
)

_FILLER_STRIP = re.compile(
    r"^\s*(?:thế còn|vậy còn|còn đối với|đối với|còn về|về phần|còn nếu|còn khi|còn ở|còn|"
    r"thế thì|vậy thì|thế|vậy|what about|how about|and for|and)\s+"
    r"|\s+(?:thì sao|ra sao|như thế nào|thế nào|vậy|nhỉ)\s*\??\s*$",
    _I,
)
_SLOT_PREFIX_WORDS = frozenset({"loại", "hạng", "mức", "bậc", "sinh", "viên", "học", "phần", "lớp", "điểm", "ký", "hiệu"})
_QUESTION_NOISE = frozenset({
    # Interrogatives, quantifiers, and temporal/spatial question words
    "bao", "nhiêu", "giờ", "lúc", "khoảng", "ứng", "tương", "nghĩa", "ký", "hiệu", "chữ", "mấy",
    "số", "ngày", "tháng", "lâu", "đâu", "sao", "thế", "nào", "gì", "ai", "những", "nữa", "thêm", "kiểu",
    # Conversational modal particles, pronouns & politeness fillers (avoid leaking "vậy", "nhỉ", "ạ", "mình", "em"...)
    "vậy", "nhỉ", "nhé", "nha", "ơi", "chứ", "hả", "ha", "ủa", "dạ", "vâng", "ạ", "đấy", "đây", "thôi", "luôn",
    "ok", "oke", "okay", "okie", "oki", "tks", "thanks", "thank",
    "mình", "em", "tớ", "anh", "chị", "ad", "admin", "thầy", "cô", "hộ", "giúp", "xin",
    "vui", "lòng", "cảm", "ơn", "bạn", "tôi",
    # Function words, light verbs & connectives
    "gồm", "được", "phải", "cần", "trong", "trên", "dưới", "theo", "như", "của", "về",
    "làm", "mới", "muốn", "để", "nên", "xem", "biết", "cho", "hỏi", "với", "thì", "còn",
    "vẫn", "đang", "đã", "sẽ", "cũng", "rất", "quá", "lắm", "hơn", "nhất", "hay", "hoặc",
    "nhưng", "mà", "nếu", "tại", "vì", "do", "khi", "từ", "bị", "đi", "vào", "lên", "xuống",
    "ngoài", "khác", "giải", "thích", "trình", "bày", "nêu", "nói", "chưa", "có", "không",
})
# Multi-word generic Vietnamese follow-up phrases stripped BEFORE measuring open-domain novel tokens
# (avoids stripping single homonym syllables like "bộ" in "câu lạc bộ" or "mở" in "mở cửa").
_GENERIC_FOLLOWUP_PHRASES = re.compile(
    r"\b(?:điều kiện|trường hợp|thủ tục|hồ sơ|giấy tờ|thời gian|thời hạn|hạn nộp|hết hạn|"
    r"giải quyết|liên hệ|liên lạc|chuyên viên|cán bộ|phụ trách|đăng ký|kiểm tra|tra cứu|"
    r"xác nhận|bổ sung|gia hạn|hiệu lực|ban hành|bắt đầu|kết thúc|kéo dài|nộp muộn|"
    r"nộp đơn|mẫu đơn|làm đơn|viết đơn|hoàn thành|"
    r"bị phạt|quy định|quy chế|quyết định|yêu cầu|tiêu chuẩn|đối tượng|phạm vi|hình thức|"
    r"xử lý|áp dụng|chấp nhận|bắt buộc|kết quả|thông tin|tài liệu|văn bản|sinh viên|"
    r"nhà trường|đại học|lệ phí|chi phí|xếp loại|tối đa|tối thiểu|điện thoại)\b",
    _I,
)
_GENERIC_FOLLOWUP_TOKENS = _QUESTION_NOISE | frozenset({
    "mức", "loại", "hạng", "bậc", "điểm", "cách", "giảm", "tăng", "mất", "nộp", "đóng",
    "phí", "tiền", "neu", "học", "môn", "lớp", "kỳ", "năm", "phần", "cái", "việc", "chuyện",
    "email", "mail", "hotline", "tuần", "đợt", "file", "cấp", "xét", "tính", "trừ", "cộng",
    "đạt", "trở", "sau", "trước", "đầu", "cuối", "giữa", "muộn", "trễ", "phạt", "duyệt",
    "chậm", "thiếu", "vượt", "hưởng", "hủy", "rút", "chuyển", "lấy", "tải", "miễn", "thi",
    "trường", "xong",
})
_GREETING_OR_ACK = re.compile(
    r"^\s*(?:(?:dạ|vâng|ừ|ờ|ok(?:e|ay|ie|i)?|mình|em|tôi|tớ)\s+)*"
    r"(?:xin\s+chào|chào(?:\s+(?:bạn|ad|admin|trợ\s+lý))?|hello|hi|hey|"
    r"cảm\s+ơn(?:\s+(?:bạn|nhiều|lắm|ad|nhé|nha|ạ))*|cám\s+ơn(?:\s+(?:bạn|nhiều|lắm|ad|nhé|nha|ạ))*|"
    r"thanks?(?:\s+you)?|tks|ty|ok(?:e|ay|ie|i)?|được\s+rồi|hiểu\s+rồi|rõ\s+rồi|tạm\s+biệt|bye|"
    r"(?:hả|ủa|ơ)?\s*(?:cái\s+)?gì\s+(?:vậy|thế|đấy)(?:\s+(?:bạn|ad|bot|ơi|nhỉ))*)\s*[!.?]*\s*$",
    _I,
)
_DOC_FETCH_FOLLOWUP = re.compile(
    r"^\s*(?:(?:hãy|vui\s+lòng|cho\s+(?:tôi|mình|em)|giúp\s+(?:tôi|mình|em))\s+)?"
    r"(?:đưa|gửi|mở|tải(?:\s+xuống)?|lấy|xuất|xem|xin|download|open|send|fetch)\b"
    r"(?:\s+(?:cho\s+)?(?:tôi|mình|em))?"
    r"(?:\s+(?:xem|mở|tải(?:\s+xuống)?|lấy|đọc|giúp|với|để\s+(?:tôi|mình|em)\s+(?:mở|xem|tải|đọc)))*"
    r"(?:\s+(?:file|tệp|tài\s+liệu|văn\s+bản|bản\s+gốc|quy\s+chế|quyết\s+định|quy\s+định|thông\s+tư|công\s+văn|đề\s+án|quy\s+trình|nó))?"
    r"(?:\s+(?:đó|này|ấy|trên|nêu\s+trên|vừa\s+nêu|vừa\s+rồi|vừa\s+trích\s+dẫn))?"
    r"(?:\s+(?:để\s+(?:tôi|mình|em)\s+(?:mở|xem|tải|đọc)|giúp(?:\s+(?:tôi|mình|em))?|với|đi|nhé|ạ))*\s*[?!.]*\s*$",
    _I,
)
# Pure verification / pushback follow-ups challenging or asking to re-check the prior answer
# (e.g. "có nhầm lẫn gì không", "có chắc không", "kiểm tra lại xem", "có thiếu gì không", "sai rồi").
_VERIFY_FOLLOWUP = re.compile(
    r"^\s*(?:ủa|ơ|khoan|từ\s+từ|bạn|bot|hình\s+như|có\s+vẻ|trả\s+lời)\s*"
    r"(?:(?:ủa|ơ|khoan|bạn|bot|hình\s+như|có\s+vẻ|trả\s+lời)\s*)*"
    r"(?:có\s+(?:bị\s+)?(?:nhầm(?:\s+lẫn)?|sai|lỗi|thiếu|chắc(?:\s+chắn)?|đúng|chính\s+xác)\s*(?:gì\s+)?không|"
    r"(?:bị\s+)?(?:nhầm(?:\s+lẫn)?|sai|thiếu)(?:\s+(?:rồi|nhỉ|à|hả|sao|không|gì\s+không|lắm))?|"
    r"(?:chắc(?:\s+chắn)?|đúng|chính\s+xác)\s+(?:không|chưa|chứ)|"
    r"(?:kiểm\s+tra|check|xem|tra|đối\s+chiếu)\s+lại(?:\s+(?:giúp|hộ|cho|xem|đi|với|mình|tôi|em|nhé|ạ))*)"
    r"\s*[?!.]*\s*$"
    r"|^\s*(?:có\s+(?:bị\s+)?(?:nhầm(?:\s+lẫn)?|sai|lỗi|thiếu|chắc(?:\s+chắn)?|đúng|chính\s+xác)\s*(?:gì\s+)?không|"
    r"(?:bị\s+)?(?:nhầm(?:\s+lẫn)?|sai|thiếu)(?:\s+(?:rồi|nhỉ|à|hả|sao|không|gì\s+không))?|"
    r"(?:chắc(?:\s+chắn)?|đúng|chính\s+xác)\s+(?:không|chưa|chứ)|"
    r"(?:kiểm\s+tra|check|xem|tra|đối\s+chiếu)\s+lại(?:\s+(?:giúp|hộ|cho|xem|đi|với|mình|tôi|em|nhé|ạ))*)"
    r"\s*[?!.]*\s*$",
    _I,
)
_WH_COMPLETE_Q = re.compile(
    r"\b(?:bao nhiêu|bao giờ|khi nào|lúc nào|đợt nào|ngày nào|năm nào|tháng nào|tuần nào|"
    r"bao lâu|mấy\s+(?:giờ|tín chỉ|tuần|tháng|năm|lần|buổi|kỳ|học kỳ|điểm|môn|bậc|mức|loại|hạng|trăm|triệu)|"
    r"ở đâu|nơi nào|phòng nào|cửa nào|cổng nào|ai\s+(?:phụ trách|giải quyết|ký|duyệt)|"
    r"như thế nào|như nào|thế nào|kiểu gì|kiểu nào|bằng cách nào|làm cách nào|cách nào|"
    r"là gì|loại gì|loại nào|điểm chữ gì|điểm chữ nào|"
    r"hạng gì|hạng nào|mức nào|mức gì|bậc nào|bậc gì|khoảng nào|số mấy|số nào|"
    r"gồm\s+(?:những\s+)?gì|có\s+những\s+gì|cần\s+(?:những\s+)?(?:gì|giấy tờ gì|hồ sơ gì|điều kiện gì|tài liệu gì)|"
    r"yêu cầu gì|điều kiện gì|quy định gì|làm gì|làm sao|tại sao|vì sao|"
    r"căn cứ nào|chứng chỉ[^?]*nào|hành vi nào|trường hợp nào|"
    r"what\s+(?:is|are|does|do)|when\s+(?:is|are|can|do|does)|where\s+(?:is|are|can|do)|"
    r"how\s+(?:many|much|long|to|do|does|can))\b",
    _I,
)
_COMPLETE_Q = re.compile(
    _WH_COMPLETE_Q.pattern
    + r"|\b(?:có\s+(?:được|phải|cần|bị|thể|mất|qua\s+môn|đạt|tính|áp dụng|chấp nhận|giới hạn|bắt buộc|miễn|hỗ trợ|quy định)\b[^?]*\bkhông"
    + r"|được\s+không|phải\s+không|đúng\s+không|có\s+không|can\s+i|do\s+i|is\s+it)\b"
    + r"|\bchứ\s*\??\s*$",
    _I,
)
# Elliptical yes/no follow-ups whose target noun was elided from Turn 1
# (e.g. T1 "học bổng" -> T2 "bị cảnh báo có được xét không?", T1 "học phí" -> T2 "nộp muộn có bị phạt không?")
_ELLIPTICAL_YN = re.compile(
    r"\b(?:có\s+(?:được\s+(?:xét|duyệt|hưởng|tính|nhận|cấp)|bị\s+(?:trừ|hạ|cắt|mất|phạt|ảnh hưởng))\s+không)\b",
    _I,
)
_DEMONSTRATIVE_STRIP = re.compile(r"\b(?:đó|này|ấy|nêu trên|vừa nêu|vừa rồi|ở trên)\b", _I)
# Proper entities / codes in answers (e.g. "TOEFL iBT Home Edition", "QĐ 712", "Bậc 4", "IELTS")
_ANSWER_ENTITY = re.compile(
    r"\b(?:TOEFL(?:\s+iBT)?(?:\s+Home\s+Edition)?|Home\s+Edition|IELTS|TOEIC|ACCA|ECTS|"
    r"Lecture|Seminar|Bậc\s+\d+|(?:QĐ|Quyết\s+định)\s*(?:số\s*)?\d+)\b"
)


@dataclass
class Turn:
    question: str
    resolved_question: str
    answer: str
    intent: str = "other"
    path: str = "S2"
    citations: list[str] = field(default_factory=list)
    ts: float = field(default_factory=time.time)


@dataclass
class MemoryResolution:
    original: str
    resolved: str
    is_followup: bool = False
    inherited_intent: str | None = None
    context_summary: str = ""
    detail: str = ""
    cohort: int | None = None


def _slot_pattern(val: str) -> str:
    if val == "trung bình":
        return r"(?<!điểm\s)(?<!\w)trung bình(?!\s+(?:tích|chung|cộng|học kỳ))(?!\w)"
    if val == "tốt":
        return r"(?<!\w)tốt(?!\s+nghiệp)(?!\w)"
    if val.endswith("+") or re.fullmatch(r"(?:điểm|được|đạt|bị|ký hiệu)\s+[a-z]", val, flags=_I):
        return rf"(?<!\w){re.escape(val)}(?![\w+])"
    return rf"(?<!\w){re.escape(val)}(?!\w)"


def _find_slot(text: str) -> tuple[str, str] | None:
    """Return (group_name, matched_value) for the first slot group found in `text`, preserving casing."""
    m = _RANGE_RE.search(text)
    if m:
        return ("range", m.group(0))
    for group, values in SLOT_GROUPS.items():
        for val in values:
            m = re.search(_slot_pattern(val), text, flags=_I)
            if m:
                return (group, m.group(0))
    return None


def _find_slot_in_group(text: str, group: str) -> str | None:
    if group == "range":
        m = _RANGE_RE.search(text)
        return m.group(0) if m else None
    for val in SLOT_GROUPS.get(group, ()):
        m = re.search(_slot_pattern(val), text, flags=_I)
        if m:
            return m.group(0)
    return None


def _has_omitted_program_qualifier(prev_q: str, cur_q: str) -> bool:
    return bool(_PROGRAM_QUALIFIER.search(prev_q) and not _PROGRAM_QUALIFIER.search(cur_q))


def _novel_topic_tokens(question: str, prev_question: str) -> list[str]:
    """Return substantive tokens in `question` that are absent from `prev_question` and not generic/slot noise."""
    body = _TRANSITION_PREFIX.sub(" ", question).strip()
    slot = _find_slot(body) or _find_slot(question)
    same_paradigm = bool(slot and _find_slot_in_group(prev_question, slot[0]))
    slot_toks = set(content_tokens(slot[1])) if (slot and (same_paradigm or not _COMPLETE_Q.search(question))) else set()
    body = _GENERIC_FOLLOWUP_PHRASES.sub(" ", body)
    prev_toks = set(content_tokens(prev_question))
    novel: list[str] = []
    for tok in content_tokens(body):
        if (
            tok in prev_toks
            or tok in _GENERIC_FOLLOWUP_TOKENS
            or tok in slot_toks
            or tok.isdigit()
        ):
            continue
        if tok not in novel:
            novel.append(tok)
    return novel


def _topic_tokens(text: str) -> set[str]:
    """Salient non-noise tokens used to measure cross-turn topic overlap."""
    cleaned = _GENERIC_FOLLOWUP_PHRASES.sub(" ", text)
    return {
        tok
        for tok in content_tokens(cleaned)
        if tok not in _GENERIC_FOLLOWUP_TOKENS and not tok.isdigit()
    }


# Standalone multi-sentence post / fresh persona openers (e.g. Facebook-group style questions)
# whose internal demonstratives ("trường hợp này", "các môn đó") refer to earlier sentences
# inside the SAME message rather than a prior conversation turn.
_NEW_POST_OPENER = re.compile(
    r"^\s*(?:(?:em|mình|tôi|chào|xin\s+chào|hi|hello)\s+(?:xin\s+)?(?:chào\s+)?"
    r"(?:thầy|cô|anh|chị|mọi\s+người|các\s+bạn|ad|admin)"
    r"|(?:hiện\s+tại\s*,?\s*)?(?:em|mình|tôi)\s+(?:đang\s+)?là\s+sinh\s+viên"
    r"|(?:em|mình|tôi)\s+(?:có\s+(?:câu\s+hỏi|một\s+số\s+thắc\s+mắc)|muốn\s+hỏi)\s+về"
    r"|hỏi\s+về\s+|về\s+việc\s+)",
    _I,
)
_YOUNG_STUDENT_YEAR = re.compile(
    r"\bsinh\s+viên\s+năm\s+(?:thứ\s+)?(?:1|2|3|nhất|hai|ba)\b",
    _I,
)


def _has_multiple_clauses(text: str) -> bool:
    parts = [p.strip() for p in re.split(r"[.?!;\n]+", text) if len(p.strip()) >= 12]
    return len(parts) >= 2


def is_followup_question(question: str, turns: list[Turn]) -> bool:
    """Fast System-1 check (< 0.1 ms): True iff `question` genuinely relies on prior conversation context.

    Precision-first design: standalone Vietnamese student questions come from an unbounded set of
    topics and informal phrasing ("đăng kí ngành 2", "bảo lưu kiểu gì", "làm khóa luận"...),
    whereas genuine follow-ups belong to a small closed set of linguistic signals (anaphora,
    elaboration markers, contrasting slots, conditional/elliptical predicates, or zero-topic fragments).
    """
    if not turns:
        return False
    q = question.strip()
    if _GREETING_OR_ACK.search(q):
        return False
    prev_q = turns[-1].resolved_question
    prev_low = prev_q.lower()

    toks = content_tokens(q)
    subj_matches = [m.group(0).lower() for m in _SUBJECT_ANCHOR.finditer(q)]
    has_new_subject = bool(subj_matches) and any(s not in prev_low for s in subj_matches)
    novel_toks = _novel_topic_tokens(q, prev_q)
    is_new_post = bool(_NEW_POST_OPENER.search(q))
    is_multi_clause = _has_multiple_clauses(q)

    # 1. Explicit anaphora / coreference or pure elaboration requests depend on prior context,
    #    EXCEPT when a long / multi-sentence standalone post uses internal demonstratives
    #    ("trường hợp này", "các môn đó") referring to context introduced earlier in the SAME message.
    if _ELABORATION_PREFIX.search(q) or _ELABORATION_SUFFIX.search(q):
        if not (len(toks) >= 20 and (has_new_subject or is_new_post)):
            return True

    m_ana = _ANAPHORA.search(q)
    if m_ana:
        intra_message_ref = (
            is_new_post
            or (len(toks) >= 18 and (has_new_subject or bool(novel_toks) or is_multi_clause))
            or (is_multi_clause and m_ana.start() > 25 and (has_new_subject or len(toks) >= 14))
        )
        if not intra_message_ref:
            return True

    if len(toks) <= 8 and _SHORT_PRONOUN.search(q):
        return True

    has_complete_q = bool(_COMPLETE_Q.search(q))
    has_elliptical_yn = bool(_ELLIPTICAL_YN.search(q))
    slot = _find_slot(q)
    if not slot:
        cleaned_bare = _FILLER_STRIP.sub(" ", q).strip(" ?.,!")
        if re.fullmatch(r"[A-DFa-df]", cleaned_bare) and _find_slot_in_group(prev_q, "grade"):
            slot = ("grade", cleaned_bare.upper())
    old_slot_val = _find_slot_in_group(prev_q, slot[0]) if slot else None
    contrasting_slot = bool(slot and old_slot_val and old_slot_val.lower() != slot[1].lower())

    # 2. Elliptical Yes/No whose target noun was elided ("nộp muộn có bị phạt không?", "bị cảnh báo có được xét không?")
    if has_elliptical_yn and len(toks) <= 14 and not has_new_subject and not is_new_post:
        return True

    # 3. Conditional "what if" follow-up without its own complete predicate ("thế còn nếu bị kỷ luật thì sao?")
    if _CONDITIONAL_FOLLOWUP.search(q) and not has_complete_q:
        return True

    # 4. Contrasting slot value in the SAME paradigm as Turn 1 (e.g. "Thế còn loại Giỏi thì sao?",
    #    "Còn năm thứ hai?", "Thế còn chuyên đề thực tập thì sao?", "Còn tin học thì sao?").
    if contrasting_slot:
        if has_new_subject and has_complete_q:
            return False
        if not has_complete_q:
            return True
        if not subj_matches and not novel_toks:
            return True
        return False

    # 5. Any NEW topic — either an explicit domain subject not in Turn 1 OR ANY novel substantive
    #    token outside generic follow-up vocabulary ("ngành 2", "khóa luận", "thạc sĩ", "bảo lưu",
    #    "thư viện", "câu lạc bộ", "cấm thi"...) -> NEVER glue Turn 1 onto a new topic.
    if has_new_subject or novel_toks:
        return False

    # 6. Same domain subject restated (no novel topic words): only rewrite when elliptical
    #    (e.g. "Thế còn học phí năm 2026 thì sao?") or omitting Turn 1's specialized program qualifier.
    if subj_matches:
        if _TRANSITION_PREFIX.search(q) and _has_omitted_program_qualifier(prev_q, q):
            return True
        if not has_complete_q and (_TRANSITION_PREFIX.search(q) or _CONTRAST_SUFFIX.search(q)):
            return True
        return False

    # 7. Zero domain subjects AND zero novel topic tokens -> pure subject-less ellipsis
    #    (e.g. "Trường hợp nào thì bị giảm đi một mức?", "Nộp hồ sơ ở đâu?", "Đăng ký ở đâu?",
    #    "Thời gian giải quyết mất bao lâu?", "Cần bao nhiêu điểm?", "Đóng kiểu gì?",
    #    "Thế còn loại Giỏi thì sao?" when Turn 1 had no rank slot).
    return True


def _extract_anchor_terms(last: Turn, current_q: str, *, include_answer_entities: bool = False) -> list[str]:
    """Extract clean salient subject/entity anchors from the previous turn not already in `current_q`."""
    cur_lower = current_q.lower()
    cur_toks = set(content_tokens(current_q))
    anchors: list[str] = []

    if include_answer_entities and last.answer:
        for m in _ANSWER_ENTITY.finditer(last.answer):
            ent = m.group(0).strip()
            if ent.lower() not in cur_lower and ent not in anchors:
                anchors.append(ent)
                if len(anchors) >= 2:
                    break

    # Check if current_q introduces a slot that conflicts with last.resolved_question
    cur_slot = _find_slot(current_q)
    conflict_toks: set[str] = set()
    conflict_vals: set[str] = set()
    if cur_slot:
        old_val = _find_slot_in_group(last.resolved_question, cur_slot[0])
        if old_val and old_val.lower() != cur_slot[1].lower():
            conflict_toks = set(content_tokens(old_val))
            conflict_vals.add(old_val.lower())

    # Prefer clean domain subject phrases from last.resolved_question so conversational fillers
    # ("vậy", "nhỉ", "làm", "mới", "trường") never pollute the rewritten query.
    subj_anchors: list[str] = []
    seen_subj_toks: set[str] = set(cur_toks) | conflict_toks
    for m in _SUBJECT_ANCHOR.finditer(last.resolved_question):
        phrase = m.group(0).strip()
        p_low = phrase.lower()
        if p_low in cur_lower or p_low in conflict_vals:
            continue
        p_toks = set(content_tokens(phrase))
        if not p_toks or p_toks <= seen_subj_toks:
            continue
        subj_anchors.append(phrase)
        seen_subj_toks |= p_toks
        if len(subj_anchors) >= 2:
            break

    if subj_anchors:
        anchors.append(" ".join(subj_anchors))
        return anchors

    subject_words: list[str] = []
    for tok in content_tokens(last.resolved_question):
        if tok in cur_toks or tok in _QUESTION_NOISE or tok in conflict_toks or tok.isdigit():
            continue
        if tok not in subject_words:
            subject_words.append(tok)
        if len(subject_words) >= 5:
            break

    if subject_words:
        anchors.append(" ".join(subject_words))
    return anchors


class ConversationMemory:
    """Sliding-window conversation memory with System-1 deterministic follow-up contextualization."""

    def __init__(self, max_turns: int = 5, *, session_id: str | None = None, db=None):
        self.max_turns = max_turns
        self.session_id = session_id
        self.db = db
        self.turns: list[Turn] = []
        self.cohort: int | None = None
        if self.db is not None and self.session_id:
            self.turns = self.db.load_memory_turns(self.session_id, limit=self.max_turns)
            for t in self.turns:
                if cs := detect_cohorts(t.resolved_question):
                    self.cohort = cs[-1]

    def clear(self) -> None:
        self.turns.clear()
        self.cohort = None
        if self.db is not None and self.session_id:
            self.db.clear_memory_turns(self.session_id)

    def resolve(self, question: str) -> MemoryResolution:
        """Contextualize `question` using recent turns in < 0.5 ms (no LLM call)."""
        q = question.strip()
        q_cohorts = detect_cohorts(q)
        if len(q_cohorts) == 1:
            self.cohort = q_cohorts[0]
        active_cohort = q_cohorts[0] if len(q_cohorts) == 1 else (None if len(q_cohorts) > 1 else self.cohort)

        # Clear stale session cohort even if prior cohort turn wasn't recorded (e.g. returned IDK)
        # when the new message opens a fresh persona or cites a student year incompatible with legacy cohorts.
        if not q_cohorts and active_cohort is not None:
            if _NEW_POST_OPENER.search(q) or (active_cohort < 63 and _YOUNG_STUDENT_YEAR.search(q)):
                active_cohort = None
                self.cohort = None

        if not self.turns:
            cohort_tag = f" [khóa K{active_cohort}]" if active_cohort else ""
            return MemoryResolution(
                original=q, resolved=q, is_followup=False, cohort=active_cohort,
                detail=f"lượt đầu tiên (chưa có lịch sử){cohort_tag}",
            )

        last = self.turns[-1]

        # Special case: pure verification / pushback follow-up ("có nhầm lẫn gì không", "có chắc không",
        # "kiểm tra lại xem", "có thiếu gì không", "hình như sai rồi") -> re-verify Turn 1's clean question.
        if _VERIFY_FOLLOWUP.search(q):
            return MemoryResolution(
                original=q,
                resolved=last.resolved_question,
                is_followup=True,
                inherited_intent=last.intent,
                context_summary=self._format_context(limit=1),
                cohort=active_cohort,
                detail=f"yêu cầu kiểm tra lại câu trước: '{last.resolved_question}'",
            )

        # Special case: anaphoric document download/open request ("đưa tôi tài liệu này", "tải file đó",
        # "đưa tôi để tôi mở") -> resolve directly to the document cited in the previous turn for System-1 fetch_doc.
        if _DOC_FETCH_FOLLOWUP.search(q):
            cited_doc = None
            for t in reversed(self.turns):
                for cite in t.citations:
                    cand = cite.rsplit(" p.", 1)[0].removesuffix(" (document)").strip()
                    if cand and not cand.lower().startswith(("danh mục liên hệ", "knowledge graph")):
                        cited_doc = cand
                        break
                if cited_doc:
                    break
            if cited_doc:
                resolved = f"Tải file văn bản gốc {cited_doc}"
                return MemoryResolution(
                    original=q,
                    resolved=resolved,
                    is_followup=True,
                    inherited_intent="fetch_doc",
                    context_summary=self._format_context(limit=1),
                    cohort=active_cohort,
                    detail=f"nối ngữ cảnh (tải văn bản vừa trích dẫn): '{cited_doc}'",
                )

        # Special case: user replies only with their cohort to clarify the previous question (e.g. "Mình khóa K60", "Còn K60 thì sao?")
        cleaned = _FILLER_STRIP.sub(" ", q).strip(" ?.,!")
        if len(q_cohorts) == 1:
            rem_cohort = re.sub(r"\b(?:em|mình|tôi|sinh\s+viên|thuộc|học|ở|áp\s+dụng\s+cho|khóa\s*k?|k)\s*\d{0,2}\b", " ", cleaned, flags=_I)
            if len(content_tokens(rem_cohort)) <= 1:
                new_c = q_cohorts[0]
                prev_cohorts = detect_cohorts(last.resolved_question)
                if prev_cohorts:
                    resolved = re.sub(r"\b(?:khóa\s*k?|k)\d{2}\b", f"K{new_c}", last.resolved_question, count=1, flags=_I)
                else:
                    base_prev = last.resolved_question.rstrip("?.! ")
                    resolved = f"{base_prev} (đối với sinh viên khóa K{new_c})?"
                return MemoryResolution(
                    original=q,
                    resolved=resolved,
                    is_followup=True,
                    inherited_intent=last.intent,
                    context_summary=self._format_context(limit=2),
                    cohort=new_c,
                    detail=f"làm rõ khóa K{new_c} cho câu trước: '{resolved}'",
                )

        if not is_followup_question(q, self.turns):
            # Pass compact LLM context only when both turns genuinely share the same domain topic
            # (avoids leaking prior answers when Turn 2 switches to a new domain subject or only
            # shares generic tokens/ranks like "điểm xuất sắc").
            cur_subjs = {m.group(0).lower() for m in _SUBJECT_ANCHOR.finditer(q)}
            last_subjs = {m.group(0).lower() for m in _SUBJECT_ANCHOR.finditer(last.resolved_question)}
            has_new_subj = bool(cur_subjs - last_subjs)
            cur_toks = _topic_tokens(q)
            last_toks = _topic_tokens(last.resolved_question)
            common_toks = cur_toks & last_toks
            overlap = len(common_toks) / max(len(cur_toks), 1) if cur_toks else 0.0
            same_topic = (not has_new_subj) and (bool(cur_subjs & last_subjs) or (len(common_toks) >= 2 and overlap >= 0.5))

            # Clear stale session cohort when a fresh standalone post introduces a new persona/scenario
            # without repeating the old cohort (e.g. testing K62 then pasting an unrelated K65/year-3 post).
            if not q_cohorts and active_cohort is not None:
                is_fresh_persona = bool(_NEW_POST_OPENER.search(q))
                conflicts_legacy_year = bool(active_cohort < 63 and _YOUNG_STUDENT_YEAR.search(q))
                is_long_topic_switch = len(content_tokens(q)) >= 22 and not same_topic
                if is_fresh_persona or conflicts_legacy_year or is_long_topic_switch:
                    active_cohort = None
                    self.cohort = None

            ctx = self._format_context(limit=1) if same_topic else ""
            cohort_tag = f", khóa K{active_cohort}" if active_cohort else ""
            return MemoryResolution(
                original=q, resolved=q, is_followup=False, context_summary=ctx, cohort=active_cohort,
                detail=f"câu hỏi độc lập (lịch sử: {len(self.turns)} lượt{cohort_tag})",
            )

        # Follow-up detected! Try Subcase A: slot substitution in last.resolved_question
        slot = _find_slot(cleaned) or _find_slot(q)
        if not slot and re.fullmatch(r"[A-DFa-df]", cleaned):
            if _find_slot_in_group(last.resolved_question, "grade"):
                slot = ("grade", cleaned.upper())
        if slot:
            group, new_val = slot
            old_val = _find_slot_in_group(last.resolved_question, group)
            if old_val and old_val.lower() != new_val.lower():
                rem = re.sub(_slot_pattern(new_val), " ", cleaned, flags=_I)
                extra_toks = [t for t in content_tokens(rem) if t not in _SLOT_PREFIX_WORDS and t not in _QUESTION_NOISE]
                if len(extra_toks) <= 2:
                    replacement = new_val
                    if group == "grade":
                        m_old_pref = re.match(r"^(điểm|được|đạt|bị|ký hiệu)\s+", old_val, flags=_I)
                        m_new_pref = re.match(r"^(điểm|được|đạt|bị|ký hiệu)\s+(.+)$", new_val, flags=_I)
                        if m_old_pref and not m_new_pref:
                            replacement = f"{m_old_pref.group(1)} {new_val}"
                        elif (
                            m_old_pref
                            and m_new_pref
                            and m_old_pref.group(1).lower() in ("được", "đạt")
                            and m_new_pref.group(1).lower() == "điểm"
                        ):
                            replacement = f"{m_old_pref.group(1)} {m_new_pref.group(2)}"
                    resolved = re.sub(
                        _slot_pattern(old_val), replacement, last.resolved_question, count=1, flags=_I
                    )
                    return MemoryResolution(
                        original=q,
                        resolved=resolved,
                        is_followup=True,
                        inherited_intent=last.intent,
                        context_summary=self._format_context(limit=2),
                        cohort=active_cohort,
                        detail=f"nối ngữ cảnh (thay '{old_val}' → '{replacement}'): '{resolved}'",
                    )

        # Subcase B: Anaphoric or elaboration follow-up — inject compact subject/entity anchors
        has_anaphora = bool(_ANAPHORA.search(q) or _SHORT_PRONOUN.search(q))
        anchors = _extract_anchor_terms(last, q, include_answer_entities=has_anaphora)
        base_q = _DEMONSTRATIVE_STRIP.sub("", q).strip()
        base_q = re.sub(r"\s{2,}", " ", base_q).rstrip("?.! ")
        if anchors:
            anchor_str = " ".join(anchors)
            resolved = f"{base_q} ({anchor_str})?"
        else:
            resolved = q

        return MemoryResolution(
            original=q,
            resolved=resolved,
            is_followup=True,
            inherited_intent=last.intent,
            context_summary=self._format_context(limit=2),
            cohort=active_cohort,
            detail=f"nối ngữ cảnh (từ lượt #{len(self.turns)}): '{resolved}'",
        )

    def record(self, question: str, resolved_question: str, answer: Answer) -> None:
        """Store a completed turn (skipping blocked prompt-injection attempts and IDK abstentions)."""
        from quycheneu.agent.system2 import _is_abstention
        from quycheneu.guardrails import IDK

        if answer.path == "BLOCKED" or answer.text.strip() == IDK or _is_abstention(answer.text):
            return
        turn = Turn(
            question=question.strip(),
            resolved_question=resolved_question.strip(),
            answer=answer.text.strip(),
            intent=answer.intent,
            path=answer.path,
            citations=list(answer.citations),
        )
        self.turns.append(turn)
        if len(self.turns) > self.max_turns:
            self.turns = self.turns[-self.max_turns :]
        if self.db is not None and self.session_id:
            self.db.add_memory_turn(self.session_id, turn, max_turns=self.max_turns)

    def _format_context(self, limit: int = 2) -> str:
        """Compact history snippet for LLM prompting (capped to keep prompt tokens tiny)."""
        recent = self.turns[-limit:]
        if not recent:
            return ""
        lines: list[str] = []
        for t in recent:
            short_ans = t.answer[:220] + ("..." if len(t.answer) > 220 else "")
            lines.append(f"- Hỏi: {t.resolved_question}\n  Đáp: {short_ans}")
        return "\n".join(lines)
