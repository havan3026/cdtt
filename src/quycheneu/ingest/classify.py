"""Phân loại tài liệu học vụ NEU & tài liệu học tập cá nhân (hỗ trợ cả tiếng Việt và tiếng Anh)."""

from __future__ import annotations

DOC_TYPES: dict[str, tuple[str, ...]] = {
    "regulation": (
        "quy chế", "quyết định", "quy định", "thông tư", "công văn", "chỉ thị", "kế hoạch",
        "đề án", "quy trình", "hướng dẫn", "qđ-đhktqd", "qđ-bgdđt", "tt-bgdđt", "bgdđt",
        "quyche", "qd", "qđ", "cv-", "kh số", "thủ tục hành chính",
    ),
    "marksheet": (
        "bảng điểm", "phiếu điểm", "kết quả học tập cá nhân", "điểm trung bình học kỳ",
        "marksheet", "grade card", "transcript", "sgpa", "cgpa", "result",
    ),
    "certificate": (
        "chứng chỉ cá nhân", "giấy chứng nhận", "bằng tốt nghiệp", "bảng điểm ielts",
        "certificate", "certified", "certification", "credential id",
    ),
    "timetable": (
        "thời khóa biểu", "lịch thi", "lịch học", "lịch trình học vụ",
        "timetable", "date sheet", "datesheet", "exam schedule", "end-term",
    ),
    "past_paper": (
        "đề thi", "ngân hàng câu hỏi", "đề kiểm tra",
        "question paper", "past paper", "previous year", "attempt any", "max. marks",
    ),
    "syllabus": (
        "đề cương học phần", "đề cương chi tiết", "khung chương trình", "chương trình đào tạo",
        "syllabus", "course outcomes", "unit i", "unit 1:",
    ),
    "project": (
        "đồ án", "khóa luận", "luận văn", "báo cáo thực tập",
        "project", "built with", "deployed", "github", "repository",
    ),
    "book": (
        "giáo trình", "tài liệu giảng dạy", "sách giáo khoa",
        "chapter", "isbn", "edition", "preface",
    ),
    "notes": (
        "bài giảng", "ghi chú học tập", "tóm tắt môn học",
        "notes", "lecture", "unit",
    ),
}


def classify_document(title: str, text: str) -> str:
    title_l = title.lower()
    haystack = f"{title_l}\n{text[:3000].lower()}"
    scores = {t: sum(haystack.count(k) for k in kws) for t, kws in DOC_TYPES.items()}
    # Tên file là tín hiệu mạnh: nhân trọng số ưu tiên
    for t, kws in DOC_TYPES.items():
        scores[t] += 3 * sum(k.replace(" ", "_") in title_l or k in title_l for k in kws)
    # Ưu tiên mạnh nếu là văn bản quy phạm/quy chế chính thức (tránh nhầm với chứng chỉ/ghi chú)
    if any(k in title_l or k in text[:500].lower() for k in ("qđ-đhktqd", "qđ-bgdđt", "tt-bgdđt", "quyết định", "thông tư", "công văn", "chỉ thị")):
        scores["regulation"] += 10
    best = max(scores, key=scores.get)
    return best if scores[best] > 0 else "other"
