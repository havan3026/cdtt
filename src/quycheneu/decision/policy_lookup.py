"""Deterministic System-1 policy lookup backed directly by indexed regulation chunks.

When a question matches a well-scoped NEU policy, threshold, calculation, or official
procedure card and the supporting chunks are verified in SQLite (and pass optional chunk
guardrails), this module answers directly in System 1 (~10–30 ms, 0 LLM calls) with real
document/page citations. Any out-of-scope, historical-exception, or open-ended question
returns `None` so it cleanly falls through to System-1 calculators, fact lookup, or System 2.
"""

from __future__ import annotations

import re

from quycheneu.decision.base import DecisionEngine
from quycheneu.guardrails import filter_chunks
from quycheneu.storage.db import Database, strip_accents
from quycheneu.types import Answer, Chunk
from quycheneu.versioning import QD_712_FIRST_COHORT, detect_cohorts, detect_explicit_doc_or_year

_GRAD_COMPARE_CUE = re.compile(
    r"\b(?:xep loai tot nghiep|hang tot nghiep|xep loai bang|loai bang tot nghiep)\b"
)
_COMPARE_CUE = re.compile(
    r"\b(?:khac nhau|so sanh|phan biet|khac biet|khac gi|vs\.?|versus)\b"
)
_OTHER_TOPIC_EXCLUSION = re.compile(
    r"\b(?:hoc bong|ren luyen|hoc phi|ngoai ngu|tin hoc|nghi hoc|bao luu|"
    r"chuyen truong|chuyen nganh|thac si|cao hoc|aep|clc|pohe|van bang 2|canh bao)\b"
)
_SPECIAL_PROGRAM_EXCLUSION = re.compile(
    r"\b(?:aep|clc|chat luong cao|tien tien|pohe|van bang 2|vb2|thac si|cao hoc|tu xa|vua lam vua hoc)\b"
)


def _fnum(raw: str) -> float:
    return float(raw.replace(",", "."))


def _fmt(val: float, digits: int = 2) -> str:
    if digits == 0 or abs(val - round(val)) < 1e-6:
        return str(int(round(val)))
    return f"{val:.{digits}f}".rstrip("0").rstrip(".").replace(".", ",")


def _find_regulation_chunk(
    db: Database,
    doc_prefix: str,
    required_substrings: tuple[str, ...],
    *,
    topic_like: str = "",
    title_like: str = "",
) -> Chunk | None:
    sql = (
        "SELECT c.id, c.doc_id, c.page, c.text, c.topic, d.title, d.course, d.kind "
        "FROM chunks c JOIN documents d ON d.id = c.doc_id "
        "WHERE d.active = 1 AND d.kind = 'library' "
    )
    params: list = []
    if doc_prefix:
        sql += "AND (trim(d.doc_number) = ? OR trim(d.doc_number) LIKE ?) "
        params.extend((doc_prefix, f"{doc_prefix}/%"))
    if title_like:
        sql += "AND lower(d.title) LIKE lower(?) "
        params.append(title_like)
    if topic_like:
        sql += "AND c.topic LIKE ? "
        params.append(topic_like)
    sql += "ORDER BY c.id"
    for r in db.conn.execute(sql, params).fetchall():
        low = (r["text"] or "").lower()
        if all(sub.lower() in low for sub in required_substrings):
            return Chunk(
                id=r["id"],
                doc_id=r["doc_id"],
                doc_title=r["title"],
                page=r["page"],
                text=r["text"],
                course=r["course"],
                kind=r["kind"],
                topic=r["topic"],
            )
    return None


def _verify_chunks(chunks: list[Chunk], engine: DecisionEngine | None) -> list[str] | None:
    if not chunks:
        return None
    if engine is not None:
        safe_chunks, _ = filter_chunks(chunks, engine)
        if len(safe_chunks) < len(chunks):
            return None
    citations: list[str] = []
    for ch in chunks:
        if ch.ref not in citations:
            citations.append(ch.ref)
    return citations


# ---------------------------------------------------------------------------
# 1. Multi-cohort graduation classification comparison (e.g. K60 vs K66)
# ---------------------------------------------------------------------------
def _cohort_graduation_profile(cohort: int, db: Database) -> dict | None:
    """Resolve and verify the exact graduation classification regulation chunks for `cohort` from `db`."""
    if 54 <= cohort <= 60:
        ch = _find_regulation_chunk(db, "1212", ("trung bình khá", "2,25", "2,00", "3,60"))
        if ch is None:
            return None
        return {
            "cohort": cohort,
            "reg_name": "QĐ 1212/QĐ-ĐHKTQD (áp dụng khóa K54–K60)",
            "tiers_count": 5,
            "has_tbk": True,
            "scale_lines": (
                "**5 hạng** (thang 4 / thang 10): "
                "**Xuất sắc** (3,60–4,00; thang 10: 9,0–10), **Giỏi** (3,20–3,59; 8,0–cận 9,0), "
                "**Khá** (2,50–3,19; 7,0–cận 8,0), **Trung bình khá** (2,25–2,49; 6,0–cận 7,0) "
                "và **Trung bình** (2,00–2,24; 5,0–cận 6,0)"
            ),
            "chunks": [ch],
        }
    if 61 <= cohort <= 62:
        ch = _find_regulation_chunk(db, "389", ("trung bình khá", "2,25", "2,00", "3,60"))
        if ch is None:
            return None
        return {
            "cohort": cohort,
            "reg_name": "QĐ 389/QĐ-ĐHKTQD (áp dụng khóa K61–K62)",
            "tiers_count": 5,
            "has_tbk": True,
            "scale_lines": (
                "**5 hạng** (thang điểm 4): "
                "**Xuất sắc** (3,60–4,00), **Giỏi** (3,20–3,59), **Khá** (2,50–3,19), "
                "**Trung bình khá** (2,25–2,49) và **Trung bình** (2,00–2,24)"
            ),
            "chunks": [ch],
        }
    if 63 <= cohort < QD_712_FIRST_COHORT:
        ch_scale = _find_regulation_chunk(db, "368", ("3,60", "3,20", "2,50", "2,49"), topic_like="Điều 14%")
        ch_grad = _find_regulation_chunk(db, "368", ("hạng tốt nghiệp", "điều 14"), topic_like="Điều 18%")
        if ch_scale is None or ch_grad is None:
            return None
        return {
            "cohort": cohort,
            "reg_name": "QĐ 368/QĐ-ĐHKTQD (áp dụng khóa K63–K66; Điều 18 dẫn chiếu khoản 2 Điều 14)",
            "tiers_count": 4,
            "has_tbk": False,
            "scale_lines": (
                "**4 mức** (thang điểm 4, **đã bỏ mức Trung bình khá**): "
                "**Xuất sắc** (3,60–4,00), **Giỏi** (3,20–3,59), **Khá** (2,50–3,19) "
                "và **Trung bình** (2,00–2,49)"
            ),
            "chunks": [ch_scale, ch_grad],
        }
    if cohort >= QD_712_FIRST_COHORT:
        ch_grad = _find_regulation_chunk(db, "712", ("xếp loại tốt nghiệp", "3,60", "2,49"), topic_like="Điều 18%")
        if ch_grad is None:
            return None
        return {
            "cohort": cohort,
            "reg_name": f"QĐ 712/QĐ-ĐHKTQD (quy chế 2025, áp dụng từ khóa K{QD_712_FIRST_COHORT} trở đi)",
            "tiers_count": 4,
            "has_tbk": False,
            "scale_lines": (
                "**4 mức** (thang điểm 4, **đã bỏ mức Trung bình khá**): "
                "**Xuất sắc** (3,60–4,00), **Giỏi** (3,20–3,59), **Khá** (2,50–3,19) "
                "và **Trung bình** (2,00–2,49)"
            ),
            "chunks": [ch_grad],
        }
    return None


def _lookup_graduation_comparison(
    question: str,
    q_asc: str,
    cohorts: list[int],
    db: Database,
    engine: DecisionEngine | None,
) -> Answer | None:
    if len(cohorts) < 2:
        return None
    if not (_GRAD_COMPARE_CUE.search(q_asc) and _COMPARE_CUE.search(q_asc)):
        return None
    if _OTHER_TOPIC_EXCLUSION.search(q_asc):
        return None

    profiles: list[dict] = []
    all_chunks: list[Chunk] = []
    for c in cohorts[:3]:
        prof = _cohort_graduation_profile(c, db)
        if prof is None:
            return None
        profiles.append(prof)
        all_chunks.extend(prof["chunks"])

    citations = _verify_chunks(all_chunks, engine)
    if citations is None:
        return None

    has_5 = any(p["has_tbk"] for p in profiles)
    has_4 = any(not p["has_tbk"] for p in profiles)
    if has_5 and has_4:
        summary = (
            "**Điểm khác nhau cốt lõi:** Quy chế cho khóa cũ (**K54–K62**) chia xếp loại tốt nghiệp thành "
            "**5 hạng** (có riêng hạng **Trung bình khá: 2,25–2,49** và **Trung bình: 2,00–2,24**), "
            "còn quy chế từ **K63 trở đi** chỉ còn **4 mức** (**bỏ hạng Trung bình khá**, gộp **Trung bình: 2,00–2,49**)."
        )
    else:
        summary = (
            "**So sánh mức xếp loại tốt nghiệp:** Các khóa được hỏi áp dụng cùng số bậc xếp loại theo thang điểm 4 "
            "như đối chiếu dưới đây."
        )

    lines = [
        summary,
        "",
        "| Khóa | Văn bản áp dụng | Thang xếp loại tốt nghiệp |",
        "|---|---|---|",
    ]
    for p in profiles:
        lines.append(f"| **K{p['cohort']}** | {p['reg_name']} | {p['scale_lines']} |")

    lines.append("")
    lines.append(
        "**Điểm giống nhau:** Các mức **Xuất sắc (3,60–4,00)**, **Giỏi (3,20–3,59)**, **Khá (2,50–3,19)** giữ nguyên; "
        "và hạng tốt nghiệp loại Xuất sắc hoặc Giỏi đều bị **giảm đi một mức** nếu học lại vượt quá **5%** tổng số tín chỉ "
        "của chương trình đào tạo hoặc bị kỷ luật từ mức **cảnh cáo** trở lên."
    )

    return Answer(
        text="\n".join(lines),
        citations=citations,
        path="S1",
        intent="compare",
        confidence=0.96,
    )


# ---------------------------------------------------------------------------
# 2. Combined admission 2025 thresholds (Đề án TSDH 2025 — 06/QĐ-ĐHKTQD p.15-16)
# ---------------------------------------------------------------------------
def _lookup_combined_admission_2025(
    q_asc: str,
    explicit_year: str | None,
    db: Database,
    engine: DecisionEngine | None,
) -> Answer | None:
    if explicit_year and explicit_year != "2025":
        return None
    if any(k in q_asc for k in ("chi tieu", "diem chuan", "hoc phi", "hoc bong", "tot nghiep", "chuan dau ra")):
        return None
    has_test = bool(
        re.search(r"\b(?:hsa|apt|tsa|sat|act|danh gia nang luc|danh gia tu duy)\b", q_asc)
        or (
            any(k in q_asc for k in ("xet tuyen ket hop", "xet ket hop"))
            and any(k in q_asc for k in ("ielts", "toefl", "toeic", "cctaqt", "chung chi tieng anh", "dieu kien", "ho so"))
        )
    )
    if not has_test:
        return None
    has_admission_intent = any(
        k in q_asc
        for k in (
            "tuyen sinh", "xet tuyen", "xet ket hop", "nop ho so", "nop duoc ho so",
            "dieu kien nhan ho so", "bao nhieu diem", "may diem", "can bao nhieu",
            "can may", "du dieu kien", "du diem", "co nop duoc", "vao neu", "kinh te quoc dan",
        )
    )
    if not has_admission_intent:
        return None

    c_dgnl = _find_regulation_chunk(
        db, "06", ("hsa từ 85", "apt từ 700", "tsa từ 60"), title_like="%tsdh%2025%"
    )
    c_sat = _find_regulation_chunk(
        db, "06", ("sat từ 1200", "act từ 26"), title_like="%tsdh%2025%"
    )
    c_eng = _find_regulation_chunk(
        db, "06", ("ielts 5.5", "toefl ibt 46", "home edition"), title_like="%tsdh%2025%"
    )
    if c_dgnl is None:
        return None

    used_chunks: list[Chunk] = []
    parts: list[str] = []

    asks_dgnl = bool(re.search(r"\b(?:hsa|apt|tsa|danh gia nang luc|danh gia tu duy)\b", q_asc))
    asks_sat = bool(re.search(r"\b(?:sat|act)\b", q_asc))
    asks_eng = any(k in q_asc for k in ("ielts", "toefl", "toeic", "cctaqt", "chung chi tieng anh", "home edition"))
    if not (asks_dgnl or asks_sat or asks_eng):
        asks_dgnl = asks_sat = asks_eng = True

    if asks_dgnl:
        used_chunks.append(c_dgnl)
        verdict = ""
        for label, rx, threshold in (
            ("HSA", r"\bhsa\b[^0-9]{0,18}(\d+(?:[.,]\d+)?)", 85.0),
            ("APT", r"\bapt\b[^0-9]{0,18}(\d+(?:[.,]\d+)?)", 700.0),
            ("TSA", r"\btsa\b[^0-9]{0,18}(\d+(?:[.,]\d+)?)", 60.0),
        ):
            m = re.search(rx, q_asc)
            if m:
                val = _fnum(m.group(1))
                if val >= threshold:
                    verdict = f"**Kết luận:** Mức **{label} {_fmt(val)} điểm** **đạt ngưỡng nhận hồ sơ** năm 2025 (≥ {_fmt(threshold, 0)} điểm). "
                else:
                    verdict = f"**Kết luận:** Mức **{label} {_fmt(val)} điểm** **chưa đạt ngưỡng nhận hồ sơ** năm 2025 (yêu cầu ≥ {_fmt(threshold, 0)} điểm). "
                break
        parts.append(
            f"{verdict}Theo Đề án tuyển sinh đại học năm 2025 của Đại học Kinh tế Quốc dân (QĐ 06/QĐ-ĐHKTQD), "
            "điều kiện nhận hồ sơ xét tuyển kết hợp nhóm điểm ĐGNL/ĐGTD là: **HSA từ 85 điểm trở lên**, "
            "hoặc **APT từ 700 điểm trở lên**, hoặc **TSA từ 60 điểm trở lên** "
            "(hoặc kết hợp với chứng chỉ tiếng Anh quốc tế đạt **IELTS 5.5**, **TOEFL iBT 46** hoặc "
            "**TOEIC 4 kỹ năng: L&R 785, S 160 & W 150** trở lên)."
        )

    if asks_sat and c_sat is not None:
        used_chunks.append(c_sat)
        verdict_sat = ""
        for label, rx, threshold in (
            ("SAT", r"\bsat\b[^0-9]{0,18}(\d+(?:[.,]\d+)?)", 1200.0),
            ("ACT", r"\bact\b[^0-9]{0,18}(\d+(?:[.,]\d+)?)", 26.0),
        ):
            m = re.search(rx, q_asc)
            if m:
                val = _fnum(m.group(1))
                if val >= threshold:
                    verdict_sat = f"**Kết luận:** **{label} {_fmt(val)}** **đạt ngưỡng nhận hồ sơ** năm 2025 (≥ {_fmt(threshold, 0)}). "
                else:
                    verdict_sat = f"**Kết luận:** **{label} {_fmt(val)}** **chưa đạt ngưỡng nhận hồ sơ** năm 2025 (yêu cầu ≥ {_fmt(threshold, 0)}). "
                break
        parts.append(
            f"{verdict_sat}Nhóm chứng chỉ quốc tế SAT/ACT năm 2025 yêu cầu **SAT từ 1200 điểm trở lên** "
            "hoặc **ACT từ 26 điểm trở lên** (trong thời hạn 02 năm tính đến ngày 01/6/2025; mã trường SAT: 7793, ACT: 1767)."
        )

    if asks_eng and c_eng is not None:
        used_chunks.append(c_eng)
        parts.append(
            "Nhóm chứng chỉ tiếng Anh quốc tế kết hợp điểm thi tốt nghiệp THPT năm 2025 yêu cầu chứng chỉ còn hạn 02 năm "
            "tính đến ngày 01/6/2025 đạt **IELTS 5.5**, **TOEFL iBT 46** hoặc **TOEIC 4 kỹ năng (L&R 785, S 160, W 150)** "
            "trở lên (kết hợp điểm thi tốt nghiệp THPT năm 2025 môn Toán và 01 môn khác tiếng Anh thuộc tổ hợp xét tuyển); "
            "**không xét tuyển** các chứng chỉ hình thức thi **\"home edition\"**."
        )

    citations = _verify_chunks(used_chunks, engine)
    if citations is None:
        return None
    return Answer(
        text="\n\n".join(parts),
        citations=citations,
        path="S1",
        intent="fact_lookup",
        confidence=0.95,
    )


# ---------------------------------------------------------------------------
# 3. Admission deferral for admitted candidates (QĐ 715 Điều 10 + QT-01)
# ---------------------------------------------------------------------------
def _lookup_admission_deferral(
    q_asc: str,
    db: Database,
    engine: DecisionEngine | None,
) -> Answer | None:
    if not (
        any(k in q_asc for k in ("bao luu ket qua tuyen sinh", "bao luu ket qua trung tuyen", "bao luu trung tuyen"))
        or (
            any(k in q_asc for k in ("thi sinh trung tuyen", "giay bao trung tuyen", "trung tuyen"))
            and "bao luu" in q_asc
        )
    ):
        return None
    if _COMPARE_CUE.search(q_asc):
        return None

    c_reg = _find_regulation_chunk(
        db, "715", ("bảo lưu kết quả trúng tuyển", "tai nạn nghiêm trọng", "3 năm")
    )
    c_proc = _find_regulation_chunk(
        db, "", ("bảo lưu kết quả tuyển sinh", "phòng 210", "htha@neu.edu.vn"),
        title_like="%bảo lưu kết quả tuyển sinh%",
    )
    chunks = [c for c in (c_reg, c_proc) if c is not None]
    citations = _verify_chunks(chunks, engine)
    if citations is None or c_reg is None:
        return None

    lines = [
        "**Có**, thí sinh đã có giấy báo trúng tuyển được xem xét **bảo lưu kết quả trúng tuyển** (tối đa **3 năm**) theo Điều 10 QĐ 715/QĐ-ĐHKTQD nếu thuộc một trong hai trường hợp:",
        "- Đi nghĩa vụ quân sự hoặc đi thanh niên xung phong tập trung ngay trong năm trúng tuyển theo quyết định/lệnh của cơ quan có thẩm quyền;",
        "- **Bị bệnh nặng hoặc bị tai nạn nghiêm trọng** không thể nhập học đúng hạn, có hồ sơ y tế và xác nhận của cơ quan y tế có thẩm quyền (bệnh viện cấp quận/huyện trở lên).",
    ]
    if c_proc is not None:
        lines.append(
            "- **Thủ tục & liên hệ (QT-01):** Gửi đơn xin bảo lưu kèm giấy báo trúng tuyển - nhập học và giấy tờ minh chứng "
            "trong thời hạn gọi nhập học tới **Phòng 210, Phòng QLĐT** hoặc scan gửi email **htha@neu.edu.vn** "
            "(chuyên viên phụ trách: **ThS. Hoàng Thanh Hà**). Thời gian giải quyết **05 ngày làm việc**; "
            "nhận kết quả tại **Bộ phận một cửa, tầng G, Nhà A1**."
        )
    return Answer(
        text="\n".join(lines),
        citations=citations,
        path="S1",
        intent="explain",
        confidence=0.95,
    )


# ---------------------------------------------------------------------------
# 4. Exam postponement / emergency absence on exam day (Điều 12 QĐ 712 + QT-18)
# ---------------------------------------------------------------------------
def _lookup_exam_postponement(
    q_asc: str,
    cohorts: list[int],
    explicit_doc: str | None,
    db: Database,
    engine: DecisionEngine | None,
) -> Answer | None:
    if explicit_doc or len(cohorts) > 1:
        return None
    if any(k in q_asc for k in ("tuyen sinh", "trung tuyen", "thi sinh", "chuyen can", "giua ky", "giua ki", "qua trinh", "cam thi", "dieu kien du thi")):
        return None

    asks_hoan_thi = any(k in q_asc for k in ("hoan thi", "xin hoan thi", "thu tuc hoan thi", "vang mat trong buoi thi"))
    exam_day_emergency = (
        any(k in q_asc for k in ("di thi", "du thi", "buoi thi", "ky thi", "cuoi ky", "cuoi ki", "hom thi", "ngay thi", "vang thi", "bo thi", "phong thi"))
        and (
            any(k in q_asc for k in ("gay chan", "gay tay", "chan thuong", "tai nan", "xe tong", "dam xe", "nhap vien", "nam vien", "cap cuu", "phau thuat", "sot cao", "bi om", "om nang", "khong di thi duoc", "khong the di thi", "khong thi duoc"))
            or bool(re.search(r"\b(?:di\s+mo|phai\s+mo|mo\s+cap\s+cuu)\b", q_asc))
        )
    )
    if not (asks_hoan_thi or exam_day_emergency):
        return None
    if len(q_asc) > 220 or _COMPARE_CUE.search(q_asc):
        return None

    c_reg = _find_regulation_chunk(
        db, "712", ("vắng mặt trong buổi thi", "lý do chính đáng", "thi bù"), topic_like="Điều 12%"
    )
    c_proc_head = _find_regulation_chunk(
        db, "", ("hoãn thi", "phòng 211", "02 ngày làm việc", "minhpd@neu.edu.vn"),
        title_like="%18.hoãn thi%",
    )
    c_proc_steps = _find_regulation_chunk(
        db, "", ("giấy xác nhận của bệnh viện", "minhpd@neu.edu.vn"),
        title_like="%18.hoãn thi%",
    )
    chunks = [c for c in (c_reg, c_proc_head, c_proc_steps) if c is not None]
    citations = _verify_chunks(chunks, engine)
    if citations is None or c_reg is None or c_proc_head is None:
        return None

    lines = [
        "Nếu bạn gặp sự cố bất khả kháng (tai nạn, gãy chân, ốm đau...) không thể dự thi cuối kỳ, bạn cần làm thủ tục **Hoãn thi** để được xét **vắng mặt có lý do chính đáng** và **thi bù ở đợt thi kế tiếp (được tính điểm lần đầu)** theo khoản 1 điểm e Điều 12 QĐ 712/QĐ-ĐHKTQD (nếu vắng mặt không có lý do chính đáng sẽ nhận điểm 0).",
        "- **Hồ sơ cần nộp:** Đơn xin hoãn thi kèm giấy tờ minh chứng hợp lệ (**giấy xác nhận của bệnh viện**, cơ quan có thẩm quyền...).",
        "- **Thời hạn tiếp nhận:** Trong hạn **02 ngày làm việc trước/sau ngày thi**.",
        "- **Nơi nộp & liên hệ (QT-18):** Nộp trực tiếp tại **Phòng 211, Phòng QLĐT** hoặc scan gửi từ **email Trường cấp** tới **ThS. Phạm Đức Minh** (Email: **minhpd@neu.edu.vn**).",
        "- **Thời gian giải quyết:** **02 ngày làm việc**; nhận kết quả qua email và/hoặc theo dõi trên tài khoản sinh viên.",
    ]
    return Answer(
        text="\n".join(lines),
        citations=citations,
        path="S1",
        intent="explain",
        confidence=0.95,
    )


# ---------------------------------------------------------------------------
# 5. Academic year standing (Điều 14 khoản 3 QĐ 712 p.15-16)
# ---------------------------------------------------------------------------
def _lookup_year_standing(
    q_asc: str,
    cohort: int | None,
    cohorts: list[int],
    explicit_doc: str | None,
    db: Database,
    engine: DecisionEngine | None,
) -> Answer | None:
    if explicit_doc or len(cohorts) > 1 or (cohort is not None and cohort < QD_712_FIRST_COHORT):
        return None
    if _SPECIAL_PROGRAM_EXCLUSION.search(q_asc) or _COMPARE_CUE.search(q_asc):
        return None
    if not (
        any(k in q_asc for k in ("trinh do nam hoc", "xep trinh do nam", "xep nam hoc", "sinh vien nam thu may"))
        or (
            "tin chi" in q_asc
            and any(k in q_asc for k in ("trinh do nam", "nam thu nhat", "nam thu hai", "nam thu ba", "nam thu tu", "nam 2", "nam 3", "nam 4"))
            and not any(k in q_asc for k in ("hoc bong", "canh bao", "thuc tap", "khoa luan", "toi thieu", "toi da", "hoc phi"))
        )
    ):
        return None

    c_15 = _find_regulation_chunk(
        db, "712", ("xếp trình độ năm học", "trình độ năm thứ nhất", "3m"), topic_like="Điều 14%"
    )
    c_16 = _find_regulation_chunk(
        db, "712", ("trình độ năm thứ năm", "4m"), topic_like="Điều 14%"
    )
    chunks = [c for c in (c_15, c_16) if c is not None]
    citations = _verify_chunks(chunks, engine)
    if citations is None or c_15 is None:
        return None

    calc_prefix = ""
    n_m = re.search(r"(?:tich luy(?:\s+duoc)?|da\s+co|duoc)\s*(\d+(?:[.,]\d+)?)\s*(?:tin chi|tc)\b", q_asc)
    tot_m = re.search(r"(?:tong(?:\s+so)?|ctdt|chuong trinh)[^0-9]{0,18}(\d+(?:[.,]\d+)?)\s*(?:tin chi|tc)\b", q_asc)
    m_avg = re.search(r"(?:trung binh(?:\s+mot\s+nam)?|m\s*=)\s*(\d+(?:[.,]\d+)?)\s*(?:tin chi|tc)?", q_asc)
    if n_m and (m_avg or tot_m):
        n_val = _fnum(n_m.group(1))
        m_val = _fnum(m_avg.group(1)) if m_avg else (_fnum(tot_m.group(1)) / 4.0)
        if m_val > 0:
            ratio = n_val / m_val
            if ratio < 1:
                standing = "năm thứ nhất"
            elif ratio < 2:
                standing = "năm thứ hai"
            elif ratio < 3:
                standing = "năm thứ ba"
            elif ratio < 4:
                standing = "năm thứ tư"
            else:
                standing = "năm thứ năm"
            calc_prefix = (
                f"**Kết quả tính nhanh:** Với **N = {_fmt(n_val)} tín chỉ** tích lũy và **M = {_fmt(m_val)} tín chỉ/năm**, "
                f"bạn được xếp **trình độ {standing}**.\n\n"
            )

    text = (
        f"{calc_prefix}Theo khoản 3 Điều 14 QĐ 712/QĐ-ĐHKTQD (áp dụng từ K{QD_712_FIRST_COHORT}), "
        "trình độ năm học được xác định theo số tín chỉ tích lũy từ đầu khóa (**N**) và số tín chỉ trung bình một năm theo kế hoạch học tập chuẩn (**M**):\n"
        "- **Trình độ năm thứ nhất:** N < M\n"
        "- **Trình độ năm thứ hai:** M ≤ N < 2M\n"
        "- **Trình độ năm thứ ba:** 2M ≤ N < 3M\n"
        "- **Trình độ năm thứ tư:** 3M ≤ N < 4M\n"
        "- **Trình độ năm thứ năm:** 4M ≤ N < 5M"
    )
    return Answer(
        text=text,
        citations=citations,
        path="S1",
        intent="fact_lookup",
        confidence=0.95,
    )


# ---------------------------------------------------------------------------
# 6. Graduation internship & thesis credits / grading (Điều 17 QĐ 712 p.18)
# ---------------------------------------------------------------------------
def _lookup_internship_thesis(
    q_asc: str,
    cohort: int | None,
    cohorts: list[int],
    explicit_doc: str | None,
    db: Database,
    engine: DecisionEngine | None,
) -> Answer | None:
    if explicit_doc or len(cohorts) > 1 or (cohort is not None and cohort < QD_712_FIRST_COHORT):
        return None
    if _SPECIAL_PROGRAM_EXCLUSION.search(q_asc) or _COMPARE_CUE.search(q_asc) or len(q_asc) > 190:
        return None
    if any(
        k in q_asc
        for k in (
            "chuyen de thuc tap", "chuyen de thuc te", "thuc tap giua khoa", "kien tap",
            "tin chi toi thieu", "canh bao", "hoc bong",
            "sao chep", "dao van", "trung lap", "turnitin", "liem chinh", "vi pham", "xu ly", "huy ket qua",
        )
    ):
        return None

    asks_intern = (
        any(k in q_asc for k in ("thuc tap tot nghiep", "dang ky thuc tap", "dieu kien thuc tap", "lam khoa luan", "viet khoa luan", "dieu kien khoa luan", "tin chi thuc tap"))
        and any(k in q_asc for k in ("tin chi", "bao nhieu", "dieu kien", "duoc", "du ", "bao gio", "khi nao", "phan tram", "%"))
    )
    asks_thesis_credits = (
        "khoa luan" in q_asc
        and any(k in q_asc for k in ("may tin chi", "bao nhieu tin chi", "khoi luong"))
    )
    asks_thesis_score = (
        "khoa luan" in q_asc
        and any(k in q_asc for k in ("cham diem", "diem khoa luan", "hoi dong", "may thanh vien", "tinh diem", "le den"))
    )
    if not (asks_intern or asks_thesis_credits or asks_thesis_score):
        return None

    c_17 = _find_regulation_chunk(
        db, "712", ("75% tổng khối lượng tín chỉ", "khóa luận tốt nghiệp", "10 tín chỉ"), topic_like="Điều 17%"
    )
    c_17_score = _find_regulation_chunk(
        db, "712", ("hội đồng chấm khóa luận tốt nghiệp", "03 thành viên", "0,1 điểm"), topic_like="Điều 17%"
    )
    if c_17 is None:
        return None

    chunks = [c_17]
    parts: list[str] = []

    if asks_intern:
        calc_prefix = ""
        frac = re.search(r"(\d+(?:[.,]\d+)?)\s*(?:tin chi|tc)?\s*(?:/|tren)\s*(\d+(?:[.,]\d+)?)\s*(?:tin chi|tc)?", q_asc)
        if frac:
            cur_tc, tot_tc = _fnum(frac.group(1)), _fnum(frac.group(2))
            if 0 < cur_tc <= tot_tc and tot_tc >= 30:
                pct = (cur_tc / tot_tc) * 100.0
                req_tc = tot_tc * 0.75
                ok = pct >= 75.0
                calc_prefix = (
                    f"**Kết quả tính nhanh:** {_fmt(cur_tc)}/{_fmt(tot_tc)} tín chỉ = **{_fmt(pct)}%** "
                    + (
                        f"(**đạt** ngưỡng ≥ 75%, tức ≥ {_fmt(req_tc)} tín chỉ). "
                        if ok
                        else f"(**chưa đạt** ngưỡng ≥ 75%, cần tối thiểu {_fmt(req_tc)} tín chỉ). "
                    )
                )
        parts.append(
            f"{calc_prefix}Theo khoản 2–3 Điều 17 QĐ 712/QĐ-ĐHKTQD, sinh viên được đăng ký **thực tập tốt nghiệp và viết khóa luận tốt nghiệp** "
            "khi **tích lũy từ 75% tổng khối lượng tín chỉ** của chương trình đào tạo trở lên và thỏa mãn các điều kiện tiên quyết "
            "của học phần Khóa luận tốt nghiệp. **Khóa luận tốt nghiệp** có khối lượng **tối thiểu 10 tín chỉ**."
        )
    elif asks_thesis_credits:
        parts.append(
            "Theo khoản 3 Điều 17 QĐ 712/QĐ-ĐHKTQD, **Khóa luận tốt nghiệp** có khối lượng **tối thiểu 10 tín chỉ**."
        )

    if asks_thesis_score and c_17_score is not None:
        chunks.append(c_17_score)
        parts.append(
            "**Đánh giá khóa luận tốt nghiệp (khoản 5 Điều 17 QĐ 712):** Hội đồng chấm gồm **03 thành viên**; "
            "mỗi thành viên chấm theo thang điểm 10 lấy lẻ đến **0,5 điểm**. Điểm khóa luận của hội đồng là "
            "**trung bình cộng điểm của 03 thành viên, lấy lẻ đến 0,1 điểm**, và được tính vào điểm trung bình tích lũy."
        )

    citations = _verify_chunks(chunks, engine)
    if citations is None:
        return None
    return Answer(
        text="\n\n".join(parts),
        citations=citations,
        path="S1",
        intent="fact_lookup",
        confidence=0.95,
    )


# ---------------------------------------------------------------------------
# 7. Academic warning & dismissal thresholds (Điều 15 QĐ 712 p.16)
# ---------------------------------------------------------------------------
def _lookup_academic_warning(
    q_asc: str,
    cohort: int | None,
    cohorts: list[int],
    explicit_doc: str | None,
    db: Database,
    engine: DecisionEngine | None,
) -> Answer | None:
    if explicit_doc or len(cohorts) > 1 or (cohort is not None and cohort < QD_712_FIRST_COHORT):
        return None
    if _SPECIAL_PROGRAM_EXCLUSION.search(q_asc) or _COMPARE_CUE.search(q_asc) or len(q_asc) > 160:
        return None
    if any(k in q_asc for k in ("tin chi toi thieu", "dang ky toi thieu", "hoc bong", "ky luat", "nghi hoc tam thoi", "thoi hoc theo yeu cau")):
        return None

    asks_dismissal = any(k in q_asc for k in ("buoc thoi hoc", "duoi hoc", "bi duoi"))
    asks_warning = (
        any(k in q_asc for k in ("canh bao hoc tap", "canh bao ket qua hoc tap", "canh cao hoc tap", "bi canh bao"))
        and not (asks_dismissal and any(k in q_asc for k in ("may lan", "bao nhieu lan", "vuot qua")))
    )
    if not (asks_warning or asks_dismissal):
        return None
    if not any(k in q_asc for k in ("bao nhieu", "may lan", "khi nao", "dieu kien", "truong hop", "nguong", "duoi ", "vuot qua", "no ")):
        return None

    c_warn = _find_regulation_chunk(
        db, "712", ("cảnh báo học tập", "50%", "24", "0,8", "1,2", "1,8"), topic_like="Điều 15%"
    )
    c_dism = _find_regulation_chunk(
        db, "712", ("bị buộc thôi học", "2 lần liên tiếp", "3 lần không liên tiếp"), topic_like="Điều 15%"
    )
    chunks: list[Chunk] = []
    parts: list[str] = []

    if asks_dismissal and c_dism is not None:
        chunks.append(c_dism)
        parts.append(
            "Theo khoản 2 Điều 15 QĐ 712/QĐ-ĐHKTQD, sinh viên bị **buộc thôi học** nếu thuộc một trong các trường hợp:\n"
            "- Số lần cảnh báo học tập **vượt quá 2 lần liên tiếp** hoặc **vượt quá 3 lần không liên tiếp**;\n"
            "- Nghỉ học không có lý do trong **01 học kỳ chính**;\n"
            "- Quá thời gian học tập tối đa theo quy định hoặc bị kỷ luật mức buộc thôi học."
        )

    if asks_warning and c_warn is not None:
        chunks.append(c_warn)
        parts.append(
            "Theo khoản 1 Điều 15 QĐ 712/QĐ-ĐHKTQD, sinh viên bị **cảnh báo học tập** cuối học kỳ chính nếu rơi vào một trong các trường hợp:\n"
            "- Tổng số tín chỉ không đạt trong học kỳ **vượt quá 50%** khối lượng đã đăng ký, hoặc tổng số tín chỉ nợ đọng từ đầu khóa **vượt quá 24 tín chỉ**;\n"
            "- Điểm trung bình học kỳ đạt **dưới 0,8** (học kỳ đầu khóa học) hoặc **dưới 1,0** (các học kỳ tiếp theo);\n"
            "- Điểm trung bình tích lũy đạt **dưới 1,2** (trình độ năm thứ nhất), **dưới 1,4** (năm thứ hai), **dưới 1,6** (năm thứ ba) hoặc **dưới 1,8** (các năm tiếp theo)."
        )

    citations = _verify_chunks(chunks, engine)
    if citations is None or not parts:
        return None
    return Answer(
        text="\n\n".join(parts),
        citations=citations,
        path="S1",
        intent="fact_lookup",
        confidence=0.95,
    )


# ---------------------------------------------------------------------------
# 8. Official procedure cards: QT-21 (grade inquiry on PSC-UIS) & QT-08 (withdrawal)
# ---------------------------------------------------------------------------
def _lookup_procedure_cards(
    q_asc: str,
    db: Database,
    engine: DecisionEngine | None,
) -> Answer | None:
    if _COMPARE_CUE.search(q_asc) or len(q_asc) > 200:
        return None

    # QT-21: Thắc mắc về điểm trên hệ thống PSC-UIS (strictly NOT tuition/ebills/phúc khảo)
    if (
        any(k in q_asc for k in ("thac mac ve diem", "thac mac diem", "sai diem", "nham diem", "loi diem"))
        and any(k in q_asc for k in ("psc", "uis", "he thong", "lien he", "ai phu trach", "phong nao", "email", "thu tuc"))
        and not any(k in q_asc for k in ("hoc phi", "ebills", "phuc khao", "xem lai bai thi"))
    ):
        c_qt21 = _find_regulation_chunk(
            db, "", ("thắc mắc về điểm trên hệ thống psc-uis", "minhpd@neu.edu.vn", "phòng 211"),
            title_like="%21.thắc mắc về điểm%",
        )
        citations = _verify_chunks([c_qt21] if c_qt21 else [], engine)
        if citations is not None:
            return Answer(
                text=(
                    "Theo quy trình học vụ **Thắc mắc về điểm trên hệ thống PSC-UIS (QT-21, QĐ 267/QĐ-ĐHKTQD)**:\n"
                    "- **Cách thực hiện:** Liên hệ trực tiếp với chuyên viên phụ trách của Phòng QLĐT hoặc sử dụng **email Trường cấp** gửi qua email **minhpd@neu.edu.vn**.\n"
                    "- **Chuyên viên phụ trách:** **ThS. Phạm Đức Minh** (Email: **minhpd@neu.edu.vn**).\n"
                    "- **Nơi tiếp nhận:** **Phòng 211, Phòng QLĐT** (tiếp nhận trong giờ hành chính; thời gian giải quyết: **14h00–16h00** ngày làm việc)."
                ),
                citations=citations,
                path="S1",
                intent="fact_lookup",
                confidence=0.95,
            )

    # QT-08: Thôi học theo yêu cầu (strictly NOT tân sinh viên trước khai giảng, NOT buộc thôi học)
    if (
        any(k in q_asc for k in ("thoi hoc theo yeu cau", "xin thoi hoc", "thu tuc thoi hoc", "quyet dinh thoi hoc", "nop don thoi hoc"))
        and not any(k in q_asc for k in ("tan sinh vien", "truoc khai giang", "buoc thoi hoc", "bi duoi", "canh bao"))
    ):
        c_qt08_1 = _find_regulation_chunk(
            db, "", ("thôi học theo yêu cầu", "giangln@neu.edu.vn", "phòng 211"),
            title_like="%8.thôi học theo yêu cầu%",
        )
        c_qt08_2 = _find_regulation_chunk(
            db, "", ("nhận quyết định tại bộ phận một cửa", "nhà a1"),
            title_like="%8.thôi học theo yêu cầu%",
        )
        chunks = [c for c in (c_qt08_1, c_qt08_2) if c is not None]
        citations = _verify_chunks(chunks, engine)
        if citations is not None and c_qt08_1 is not None:
            return Answer(
                text=(
                    "Theo quy trình học vụ **Thôi học theo yêu cầu (QT-08, QĐ 267/QĐ-ĐHKTQD)**:\n"
                    "- **Cách nộp đơn:** Làm đơn theo mẫu và nộp đơn cùng giấy tờ liên quan **theo hình thức trực tuyến** qua module đăng ký học vụ trên cổng thông tin đại học chính quy, sau đó theo dõi xử lý trên tài khoản sinh viên.\n"
                    "- **Đơn vị & chuyên viên phụ trách:** **Phòng 211, Phòng QLĐT** — chuyên viên **Lê Ngân Giang** (Email: **giangln@neu.edu.vn**); thời điểm tiếp nhận: trước giờ hành chính; thời gian giải quyết: **01 ngày làm việc**.\n"
                    "- **Nơi nhận quyết định thôi học:** **Bộ phận một cửa, tầng G, Nhà A1**."
                ),
                citations=citations,
                path="S1",
                intent="fact_lookup",
                confidence=0.95,
            )
    return None


# ---------------------------------------------------------------------------
# 9. Academic integrity / Turnitin similarity threshold (QĐ 1786/QĐ-ĐHKTQD)
# ---------------------------------------------------------------------------
def _lookup_turnitin_integrity(
    q_asc: str,
    db: Database,
    engine: DecisionEngine | None,
) -> Answer | None:
    if _COMPARE_CUE.search(q_asc) or len(q_asc) > 200:
        return None
    if not (
        any(k in q_asc for k in ("turnitin", "ty le trung lap", "muc do trung lap", "phan tram trung lap", "dao van"))
        or (
            any(k in q_asc for k in ("sao chep", "trung lap"))
            and any(k in q_asc for k in ("khoa luan", "chuyen de", "tieu luan", "luan van", "de an", "bai thi", "liem chinh", "%"))
        )
    ):
        return None
    if not any(k in q_asc for k in ("bao nhieu", "may phan tram", "%", "dat yeu cau", "duoc phep", "toi da", "vi pham", "bi phat", "xu ly", "loai tru", "nguong")):
        return None
    if any(k in q_asc for k in ("thac si", "tien si", "nghien cuu sinh", "sau dai hoc", "tap chi", "tai ban", "giao trinh")):
        return None

    c_d6 = _find_regulation_chunk(
        db, "1786", ("trên 25%", "liêm chính học thuật"), topic_like="Điều 6%"
    )
    c_pl2 = _find_regulation_chunk(
        db, "1786", ("khóa luận/chuyên đề tốt nghiệp", "25%"), topic_like="Phụ lục 2%"
    )
    c_note = _find_regulation_chunk(
        db, "1786", ("turnitin", "30 từ", "1%"), topic_like="Phụ lục 3%"
    )
    chunks = [c for c in (c_d6, c_pl2, c_note) if c is not None]
    citations = _verify_chunks(chunks, engine)
    if citations is None or c_d6 is None:
        return None

    verdict = ""
    pct_m = re.search(r"(\d+(?:[.,]\d+)?)\s*%", q_asc)
    if pct_m:
        val = _fnum(pct_m.group(1))
        if val > 25.0:
            verdict = f"**Kết luận:** Tỷ lệ trùng lặp **{_fmt(val)}%** (**vượt quá 25%**) là **vi phạm quy định** (chưa đạt yêu cầu).\n\n"
        elif val == 25.0:
            verdict = "**Kết luận:** Tỷ lệ **25%** nằm ngay ngưỡng ranh giới — với Khóa luận/Chuyên đề tốt nghiệp bậc Đại học, trùng lặp **từ 25%** đã phải **viết lại** (lần 1).\n\n"
        else:
            verdict = f"**Kết luận:** Tỷ lệ trùng lặp **{_fmt(val)}%** (**dưới 25%**) là **đạt yêu cầu** theo ngưỡng chung.\n\n"

    lines = [
        f"{verdict}Theo **Điều 6 Quy định về Liêm chính học thuật (QĐ 1786/QĐ-ĐHKTQD)**:",
        "- **Ngưỡng đạt yêu cầu chung:** Mức độ trùng lặp **không được vượt quá 25%** (trùng lặp **trên 25%** nội dung toàn bộ sản phẩm bị coi là vi phạm liêm chính học thuật).",
    ]
    if c_pl2 is not None:
        lines.append(
            "- **Đối với Khóa luận/Chuyên đề tốt nghiệp bậc Đại học (Phụ lục 2):** Phát hiện lần 1 trùng lặp **từ 25%** phải **viết lại**; "
            "phát hiện lần 2 vẫn **trên 25%** bị đình chỉ **5 ngày** để viết lại và tạm dừng, chưa được bảo vệ/chấm; "
            "cán bộ hậu kiểm phát hiện sẽ bị **hủy kết quả, không cấp bằng tốt nghiệp**."
        )
    if c_note is not None:
        lines.append(
            "- **Cài đặt lọc nguồn trên phần mềm Turnitin (Ghi chú):** Có thể chọn 1 trong 2 phương án tự động loại trừ nguồn trùng lặp: "
            "số từ trùng lặp **dưới 30 từ**, hoặc nguồn trùng lặp **dưới 1%**."
        )
    return Answer(
        text="\n".join(lines),
        citations=citations,
        path="S1",
        intent="fact_lookup",
        confidence=0.96,
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
def lookup_policy(
    question: str,
    cohort: int | None,
    db: Database,
    engine: DecisionEngine | None = None,
) -> Answer | None:
    """Look up an exact document-backed policy in `db`, respecting `cohort` and optional chunk guard `engine`.

    Returns `None` when no deterministic policy override applies so the caller falls through
    to System-1 calculators, fact lookup, or System-2 retrieval.
    """
    if not question or not question.strip() or db is None:
        return None

    q_asc = strip_accents(question).lower()
    cohorts = detect_cohorts(question)
    explicit_doc, explicit_year = detect_explicit_doc_or_year(question)

    for fn in (
        lambda: _lookup_graduation_comparison(question, q_asc, cohorts, db, engine),
        lambda: _lookup_combined_admission_2025(q_asc, explicit_year, db, engine),
        lambda: _lookup_admission_deferral(q_asc, db, engine),
        lambda: _lookup_exam_postponement(q_asc, cohorts, explicit_doc, db, engine),
        lambda: _lookup_year_standing(q_asc, cohort, cohorts, explicit_doc, db, engine),
        lambda: _lookup_internship_thesis(q_asc, cohort, cohorts, explicit_doc, db, engine),
        lambda: _lookup_academic_warning(q_asc, cohort, cohorts, explicit_doc, db, engine),
        lambda: _lookup_procedure_cards(q_asc, db, engine),
        lambda: _lookup_turnitin_integrity(q_asc, db, engine),
    ):
        ans = fn()
        if ans is not None:
            return ans
    return None
