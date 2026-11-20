"""Quản lý phiên bản, thời hạn hiệu lực, khóa áp dụng và quan hệ sửa đổi/thay thế của văn bản quy chế.

Đáp ứng 7 tiêu chí quản lý văn bản quy chế cho toàn bộ 42/42 văn bản trong kho dữ liệu NEU:
1. Số, ký hiệu và tên văn bản (`doc_number`, `title`)
2. Ngày ban hành (`issued_date`)
3. Ngày có hiệu lực (`effective_date`)
4. Đối tượng và phạm vi áp dụng (`audience`)
5. Khóa hoặc niên khóa áp dụng (`cohort_from`, `cohort_to`)
6. Trạng thái hiệu lực (`validity_status`: 'active' | 'cohort_bound' | 'amended' | 'superseded')
7. Quan hệ sửa đổi, bổ sung hoặc thay thế văn bản khác (`relation_type`, `related_doc`)
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_I = re.IGNORECASE

VALIDITY_LABELS = {
    "active": "Đang có hiệu lực hiện hành",
    "cohort_bound": "Còn hiệu lực theo khóa áp dụng",
    "amended": "Đã được sửa đổi, bổ sung một phần",
    "superseded": "Đã hết hiệu lực / Đã được thay thế",
}


@dataclass(frozen=True)
class VersionMetadata:
    doc_number: str = ""
    issued_date: str = ""
    effective_date: str = ""
    audience: str = "Đại học chính quy"
    cohort_from: int | None = None
    cohort_to: int | None = None
    validity_status: str = "active"  # 'active' | 'cohort_bound' | 'amended' | 'superseded'
    relation_type: str = ""          # 'replaces' | 'replaced_by' | 'amends' | 'amended_by' | ''
    related_doc: str = ""
    note: str = ""                   # Tóm tắt phạm vi và điểm đặc thù của phiên bản quy chế

    @property
    def cohort_label(self) -> str:
        if self.cohort_from is None and self.cohort_to is None:
            return "Tất cả các khóa"
        if self.cohort_from and self.cohort_to and self.cohort_to < 90:
            if self.cohort_from == self.cohort_to:
                return f"K{self.cohort_from}"
            return f"K{self.cohort_from}–K{self.cohort_to}"
        if self.cohort_from:
            return f"Từ K{self.cohort_from} trở đi"
        return f"Đến K{self.cohort_to}"


# Danh mục siêu dữ liệu phiên bản xác minh trực tiếp từ nguyên văn toàn bộ 42 văn bản quy chế NEU & Bộ GD&ĐT
KNOWN_VERSIONS: dict[str, VersionMetadata] = {
    # ---- 1. Quy chế đào tạo trình độ đại học (5 phiên bản theo thời kỳ & khóa) ----
    "1212. OCR quyche-daotao-daihoc K54-60": VersionMetadata(
        doc_number="1212/QĐ-ĐHKTQD",
        issued_date="2012-12-12",
        effective_date="2012-12-12",
        audience="Đại học chính quy",
        cohort_from=54,
        cohort_to=60,
        validity_status="cohort_bound",
        relation_type="replaced_by",
        related_doc="389/QĐ-ĐHKTQD (từ K61), 712/QĐ-ĐHKTQD (hiện hành)",
        note=(
            "Quy chế đào tạo áp dụng cho sinh viên khóa K54–K60 (bao gồm K60). "
            "Xếp loại tốt nghiệp (hạng tốt nghiệp) theo điểm trung bình tích lũy thang điểm 4 chia làm 5 hạng: "
            "Xuất sắc (từ 3,60 đến 4,00), Giỏi (từ 3,20 đến 3,59), Khá (từ 2,50 đến 3,19), "
            "Trung bình khá (từ 2,25 đến 2,49) và Trung bình (từ 2,00 đến 2,24)."
        ),
    ),
    "389. OCR quyche-daotao-daihoc K61-62": VersionMetadata(
        doc_number="389/QĐ-ĐHKTQD",
        issued_date="2019-03-08",
        effective_date="2019-03-08",
        audience="Đại học chính quy",
        cohort_from=61,
        cohort_to=62,
        validity_status="cohort_bound",
        relation_type="replaced_by",
        related_doc="1155/QĐ-ĐHKTQD (từ K63), 712/QĐ-ĐHKTQD (hiện hành)",
        note=(
            "Quy chế đào tạo áp dụng cho sinh viên khóa K61–K62 (bao gồm K61, K62). "
            "Xếp loại tốt nghiệp (hạng tốt nghiệp) theo điểm trung bình tích lũy thang điểm 4 chia làm 5 hạng: "
            "Xuất sắc (từ 3,60 đến 4,00), Giỏi (từ 3,20 đến 3,59), Khá (từ 2,50 đến 3,19), "
            "Trung bình khá (từ 2,25 đến 2,49) và Trung bình (từ 2,00 đến 2,24)."
        ),
    ),
    "1155. OCR quyche-daotao-daihoc K63 trodi": VersionMetadata(
        doc_number="1155/QĐ-ĐHKTQD",
        issued_date="2021-06-01",
        effective_date="2021-06-01",
        audience="Đại học chính quy",
        cohort_from=63,
        cohort_to=65,
        validity_status="superseded",
        relation_type="replaced_by",
        related_doc="368/QĐ-ĐHKTQD (2024), 712/QĐ-ĐHKTQD (2025)",
    ),
    "QĐ 368_QUY CHẾ ĐÀO TẠO ĐẠI HỌC 2024-news": VersionMetadata(
        doc_number="368/QĐ-ĐHKTQD",
        issued_date="2024-04-12",
        effective_date="2024-04-12",
        audience="Đại học chính quy",
        cohort_from=63,
        cohort_to=66,
        validity_status="superseded",
        relation_type="replaced_by",
        related_doc="712/QĐ-ĐHKTQD",
    ),
    "qd712_quy_che_dao_tao_dai_hoc_2025": VersionMetadata(
        doc_number="712/QĐ-ĐHKTQD",
        issued_date="2025-06-03",
        effective_date="2025-06-03",
        audience="Đại học chính quy",
        cohort_from=63,
        cohort_to=99,
        validity_status="active",
        relation_type="replaces",
        related_doc="368/QĐ-ĐHKTQD, 1155/QĐ-ĐHKTQD",
        note=(
            "Quy chế đào tạo hiện hành (2025) áp dụng cho sinh viên từ khóa K63 trở đi (bao gồm K63, K64, K65, K66, K67). "
            "Xếp loại tốt nghiệp theo điểm trung bình tích lũy thang điểm 4 chia làm 4 mức (đã bỏ mức Trung bình khá so với K54–K62): "
            "Xuất sắc (từ 3,60 đến 4,00), Giỏi (từ 3,20 đến 3,59), Khá (từ 2,50 đến 3,19) và Trung bình (từ 2,00 đến 2,49)."
        ),
    ),
    "CV 1211-03.6.2025-công bố Quy chế Đào tạo trình độ đại học": VersionMetadata(
        doc_number="1211/ĐHKTQD-QLĐT",
        issued_date="2025-06-03",
        effective_date="2025-06-03",
        audience="Đại học chính quy",
        cohort_from=63,
        cohort_to=99,
        validity_status="active",
        relation_type="amends",
        related_doc="712/QĐ-ĐHKTQD",
    ),

    # ---- 2. Thi kết thúc học phần & Sửa đổi bổ sung (QĐ 830 <- QĐ 1326) ----
    "qd_quy_dinh_thi_ket_thuc_hoc_phan": VersionMetadata(
        doc_number="830/QĐ-ĐHKTQD",
        issued_date="2022-04-22",
        effective_date="2022-04-22",
        audience="Đại học chính quy (Tổ chức thi kết thúc học phần)",
        validity_status="amended",
        relation_type="amended_by",
        related_doc="1326/QĐ-ĐHKTQD",
    ),
    "1326. OCR-QD-DHKTQD-13-11-2024- SUA DOI BO SUNG QD 830": VersionMetadata(
        doc_number="1326/QĐ-ĐHKTQD",
        issued_date="2024-11-13",
        effective_date="2024-11-13",
        audience="Đại học chính quy (Sửa đổi Quy định thi KTHP)",
        validity_status="active",
        relation_type="amends",
        related_doc="830/QĐ-ĐHKTQD",
    ),

    # ---- 3. Công nhận kết quả học tập, chuyển đổi tín chỉ, ECTS, ACCA & TOEFL ----
    "QĐ_2081 Ban hành quy định Công nhận kết quả học tập và chuyển đổi tín chỉ": VersionMetadata(
        doc_number="2081/QĐ-ĐHKTQD",
        issued_date="2021-11-02",
        effective_date="2021-11-02",
        audience="Đại học chính quy (Công nhận & chuyển đổi tín chỉ)",
        validity_status="amended",
        relation_type="amended_by",
        related_doc="554/QĐ-ĐHKTQD",
    ),
    "QĐ554_sửa đổi, bổ sung Quy định công nhận kết quả học tập và chuyển đổi tín chỉ trình độ đại học tại ĐH KTQD": VersionMetadata(
        doc_number="554/QĐ-ĐHKTQD",
        issued_date="2024-05-29",
        effective_date="2024-05-29",
        audience="Đại học chính quy (Công nhận & chuyển đổi tín chỉ)",
        validity_status="active",
        relation_type="amends",
        related_doc="2081/QĐ-ĐHKTQD",
    ),
    "qd604_khong_chap_nhan_toefl_home_edition": VersionMetadata(
        doc_number="604/QĐ-ĐHKTQD",
        issued_date="2024-06-11",
        effective_date="2024-06-11",
        audience="Đại học chính quy (Xét chuẩn đầu ra & chuyển đổi tín chỉ ngoại ngữ)",
        validity_status="active",
        relation_type="amends",
        related_doc="785/QĐ-ĐHKTQD",
    ),
    "QĐ 374 ngày 28.03.2025 V.v ban hành Hướng dẫn chuyển đổi ECTS_NEU_2025": VersionMetadata(
        doc_number="374/QĐ-ĐHKTQD",
        issued_date="2025-03-28",
        effective_date="2025-03-28",
        audience="Đại học chính quy (Chuyển đổi tín chỉ Châu Âu ECTS)",
        validity_status="active",
    ),
    "QĐ 374 ngày 28.03.2025_Hướng dẫn chuyển đổi ECTS_NEU_2025_Ban hành": VersionMetadata(
        doc_number="374/QĐ-ĐHKTQD (HD)",
        issued_date="2025-03-28",
        effective_date="2025-03-28",
        audience="Phụ lục Hướng dẫn chuyển đổi tín chỉ Châu Âu (ECTS)",
        validity_status="active",
        relation_type="amends",
        related_doc="374/QĐ-ĐHKTQD",
    ),
    "QĐ CÔNG NHẬN KẾT QUẢ ACCA": VersionMetadata(
        doc_number="257/QĐ-ĐHKTQD",
        issued_date="2024-05-24",
        effective_date="2024-05-24",
        audience="Đại học chính quy (Công nhận & chuyển đổi tín chỉ ACCA toàn cầu)",
        validity_status="active",
    ),

    # ---- 4. Quy chế tuyển sinh & Đề án tuyển sinh theo từng năm ----
    "ĐỀ ÁN TUYỂN SINH ĐẠI HỌC NĂM 2023-CẬP NHẬT 13.4.2023": VersionMetadata(
        doc_number="Đề án TS 2023",
        issued_date="2023-04-13",
        effective_date="2023-04-13",
        audience="Thí sinh tuyển sinh ĐHCQ năm 2023 (Khóa K65)",
        cohort_from=65,
        cohort_to=65,
        validity_status="superseded",
        relation_type="replaced_by",
        related_doc="Đề án TS 2024, 715/QĐ-ĐHKTQD",
    ),
    "ĐỀ ÁN TUYỂN SINH DHCQ 2024": VersionMetadata(
        doc_number="Đề án TS 2024",
        issued_date="2024-04-01",
        effective_date="2024-04-01",
        audience="Thí sinh tuyển sinh ĐHCQ năm 2024 (Khóa K66)",
        cohort_from=66,
        cohort_to=66,
        validity_status="active",
    ),
    "QĐ 715-03.6.2025-Quy chế tuyển sinh đại học": VersionMetadata(
        doc_number="715/QĐ-ĐHKTQD",
        issued_date="2025-06-03",
        effective_date="2025-06-03",
        audience="Tuyển sinh Đại học chính quy (từ năm 2025 / K67+)",
        cohort_from=67,
        cohort_to=99,
        validity_status="active",
        relation_type="replaces",
        related_doc="Quy chế tuyển sinh trước năm 2025",
    ),
    "CV-2457": VersionMetadata(
        doc_number="2457/BGDĐT-GDĐH",
        issued_date="2025-05-19",
        effective_date="2025-05-19",
        audience="Hướng dẫn tuyển sinh đại học, cao đẳng năm 2025 (Bộ GD&ĐT)",
        validity_status="active",
    ),

    # ---- 5. Quy trình học vụ, Thủ tục hành chính công & Quản lý đào tạo ----
    "QD267_ban hành quy trình học vụ Quản lý đào tạo Đại học chính quy.pdf": VersionMetadata(
        doc_number="267/QĐ-ĐHKTQD",
        issued_date="2023-03-21",
        effective_date="2023-03-21",
        audience="Đại học chính quy (Quy trình học vụ Quản lý đào tạo)",
        validity_status="superseded",
        relation_type="replaced_by",
        related_doc="229/QĐ-ĐHKTQD",
    ),
    "QĐ229_Quy trinh quan ly đào tạo ĐHCQ_0001": VersionMetadata(
        doc_number="229/QĐ-ĐHKTQD",
        issued_date="2024-03-07",
        effective_date="2024-03-07",
        audience="Đại học chính quy (Quy trình quản lý đào tạo)",
        validity_status="active",
        relation_type="replaces",
        related_doc="267/QĐ-ĐHKTQD",
    ),
    "2024. OCR_QĐ1355_Thủ tục hành chính công NEU": VersionMetadata(
        doc_number="1135/QĐ-ĐHKTQD",
        issued_date="2024-10-04",
        effective_date="2024-10-04",
        audience="Người học tại ĐHKTQD (Danh mục thủ tục hành chính công)",
        validity_status="active",
    ),
    "KH số 474": VersionMetadata(
        doc_number="474/KH-ĐHKTQD",
        issued_date="2025-03-11",
        effective_date="2025-03-11",
        audience="Sinh viên ĐHCQ quá thời hạn tối đa đào tạo (4 năm) năm 2025",
        validity_status="active",
    ),

    # ---- 6. Học bổng, Công tác người học, ĐRL, Liêm chính học thuật, Giảng dạy ----
    "qd110_quy_che_hoc_bong": VersionMetadata(
        doc_number="110/QĐ-ĐHKTQD",
        issued_date="2022-01-19",
        effective_date="2022-01-19",
        audience="Sinh viên Đại học chính quy (Xét, cấp học bổng)",
        validity_status="active",
    ),
    "qd111_quy_che_cong_tac_nguoi_hoc": VersionMetadata(
        doc_number="111/QĐ-ĐHKTQD",
        issued_date="2022-01-19",
        effective_date="2022-01-19",
        audience="Sinh viên Đại học chính quy (Công tác người học)",
        validity_status="active",
    ),
    "QD-ban-hanh-quy-che-danh-gia-DRL-2018 (scan)": VersionMetadata(
        doc_number="193/QĐ-ĐHKTQD",
        issued_date="2018-09-18",
        effective_date="2018-09-18",
        audience="Sinh viên Đại học chính quy (Đánh giá kết quả rèn luyện)",
        validity_status="active",
    ),
    "qd1786_liem_chinh_hoc_thuat": VersionMetadata(
        doc_number="1786/QĐ-ĐHKTQD",
        issued_date="2021-10-12",
        effective_date="2021-10-12",
        audience="Toàn trường (Liêm chính học thuật trong học tập, đào tạo & NCKH)",
        validity_status="active",
    ),
    "qd317_day_hoc_lecture_seminar": VersionMetadata(
        doc_number="317/QĐ-ĐHKTQD",
        issued_date="2023-04-06",
        effective_date="2023-04-06",
        audience="Đại học chính quy (Mô hình dạy và học Lecture/Seminar)",
        validity_status="active",
    ),
    "QĐ411_ban hành Quy định việc biên soạn, lựa chọn, thẩm định, duyệt và sử dụng TLGD, giáo trình giáo dục ĐH của Trường ĐHKTQD": VersionMetadata(
        doc_number="411/QĐ-ĐHKTQD",
        issued_date="2024-04-26",
        effective_date="2024-04-26",
        audience="Giảng viên & đơn vị đào tạo (Giáo trình, tài liệu giảng dạy)",
        validity_status="active",
    ),

    # ---- 7. Chương trình AEP & Đào tạo Thạc sĩ ----
    "Quy định đào tạo AEP": VersionMetadata(
        doc_number="QĐ-AEP/ĐHKTQD",
        issued_date="2024-01-30",
        effective_date="2024-01-30",
        audience="Chương trình Tiên tiến, Chất lượng cao và POHE (AEP)",
        validity_status="active",
    ),
    "DeanTA": VersionMetadata(
        doc_number="2653/QĐ-ĐHKTQD",
        issued_date="2021-12-20",
        effective_date="2021-12-20",
        audience="Sinh viên CT Tiên tiến, CLC, POHE & Phân tích Kinh doanh (Đào tạo Tiếng Anh)",
        cohort_from=63,
        cohort_to=99,
        validity_status="active",
    ),
    "QD_10_14012022": VersionMetadata(
        doc_number="10/QĐ-ĐHKTQD",
        issued_date="2022-01-14",
        effective_date="2022-01-14",
        audience="Đào tạo trình độ Thạc sĩ",
        validity_status="active",
    ),
    "Khung CTDT thacsi 2022": VersionMetadata(
        doc_number="10/QĐ-ĐHKTQD (Khung)",
        issued_date="2022-01-14",
        effective_date="2022-01-14",
        audience="Đào tạo trình độ Thạc sĩ (Khung chương trình đào tạo)",
        validity_status="active",
        relation_type="amends",
        related_doc="10/QĐ-ĐHKTQD",
    ),
    "QD743 ve De an và Luan van thac si.pdf": VersionMetadata(
        doc_number="743/QĐ-ĐHKTQD",
        issued_date="2025-03-19",
        effective_date="2025-03-19",
        audience="Đào tạo trình độ Thạc sĩ (Đề án và Luận văn tốt nghiệp)",
        validity_status="active",
    ),
    "QUY TRINH to chuc bao ve LVThS truc tuyen": VersionMetadata(
        doc_number="646/QĐ-ĐHKTQD",
        issued_date="2021-09-15",
        effective_date="2021-09-15",
        audience="Đào tạo trình độ Thạc sĩ (Bảo vệ luận văn trực tuyến)",
        validity_status="active",
    ),

    # ---- 8. Văn bản pháp quy của Bộ GD&ĐT & Trung ương ----
    "18. OCR bgddt": VersionMetadata(
        doc_number="18/2025/TT-BGDĐT",
        issued_date="2025-09-15",
        effective_date="2025-09-15",
        audience="Công tác tư vấn học đường & công tác xã hội trong trường học (Bộ GD&ĐT)",
        validity_status="active",
    ),
    "21. OCR bgddt": VersionMetadata(
        doc_number="21/2025/TT-BGDĐT",
        issued_date="2025-09-23",
        effective_date="2025-09-23",
        audience="Nhà giáo cơ sở giáo dục công lập (Chế độ lương dạy thêm giờ - Bộ GD&ĐT)",
        validity_status="active",
    ),
    "Thông tư 8-2025-TT-BGDĐT Quy định thời hạn lưu trữ hồ sơ, tài liệu thuộc lĩnh vực giáo dục và đào tạo": VersionMetadata(
        doc_number="08/2025/TT-BGDĐT",
        issued_date="2025-05-12",
        effective_date="2025-05-12",
        audience="Toàn ngành GD&ĐT (Thời hạn lưu trữ hồ sơ, tài liệu)",
        validity_status="active",
    ),
    "Công văn-4820-BGDĐT-HSSV": VersionMetadata(
        doc_number="4820/BGDĐT-HSSV",
        issued_date="2025-08-15",
        effective_date="2025-08-15",
        audience="Công tác học sinh, sinh viên năm học 2025–2026 (Bộ GD&ĐT)",
        validity_status="active",
    ),
    "Quyết định-1645-QĐ-BGDĐT": VersionMetadata(
        doc_number="1645/QĐ-BGDĐT",
        issued_date="2025-06-01",
        effective_date="2025-06-01",
        audience="Danh mục CSDL dùng chung & dữ liệu mở (Bộ GD&ĐT)",
        validity_status="active",
    ),
    "Quyết định-1709-QĐ-BGDĐT": VersionMetadata(
        doc_number="1709/QĐ-BGDĐT",
        issued_date="2025-06-27",
        effective_date="2025-06-27",
        audience="Thủ tục hành chính nội bộ (Bộ GD&ĐT)",
        validity_status="active",
    ),
    "Quyết định-2333-QĐ-BGDĐT": VersionMetadata(
        doc_number="2333/QĐ-BGDĐT",
        issued_date="2025-08-18",
        effective_date="2025-08-18",
        audience="Chuẩn CTĐT đại học lĩnh vực Môi trường (Bộ GD&ĐT)",
        validity_status="active",
    ),
    "Chỉ thị 41 OCR": VersionMetadata(
        doc_number="41-CT/TW",
        issued_date="2024-12-26",
        effective_date="2024-12-26",
        audience="Công tác thi đua, khen thưởng (Bộ Chính trị)",
        validity_status="active",
        relation_type="replaces",
        related_doc="34-CT/TW (2014)",
    ),
}

_FULL_DOC_CODE_RE = re.compile(
    r"(?:Số\s*[:.]?\s*)?(\d{1,4}\s*(?:/\s*20\d{2})?\s*/\s*(?:QĐ|QD|TT|CV|KH|TB|NQ|BGDĐT|ĐHKTQD)[-\wĐđ]*)",
    _I,
)
_DOC_NUM_RE = re.compile(
    r"(?:QĐ|QD|CV|TT|Chỉ thị)[-_.\s]*(?:số\s*)?(\d{1,4})(?:[-/](\d{4}))?", _I
)
_COHORT_RANGE_RE = re.compile(r"\bK(\d{2})\s*[-–_]\s*K?(\d{2})\b", _I)
_COHORT_OPEN_RE = re.compile(r"\bK(\d{2})\s*(?:trở đi|trodi|trở lên)\b", _I)
_COHORT_QUERY_RE = re.compile(r"\b(?:khóa\s*k?|k)(\d{2})\b", _I)
_DATE_RE = re.compile(r"(\d{1,2})[./-](\d{1,2})[./-](20\d{2})")
_YEAR_RE = re.compile(r"\b(20\d{2})\b")


def extract_version_metadata(title: str, text: str = "") -> VersionMetadata:
    """Trích xuất siêu dữ liệu phiên bản từ danh mục chuẩn 42 văn bản hoặc tự động phân tích cho file mới."""
    if title in KNOWN_VERSIONS:
        return KNOWN_VERSIONS[title]
    if len(title) >= 10:
        for k, meta in KNOWN_VERSIONS.items():
            if title.startswith(k) or k.startswith(title):
                return meta

    doc_num = ""
    if m_full := _FULL_DOC_CODE_RE.search(title) or _FULL_DOC_CODE_RE.search(text[:1000]):
        doc_num = re.sub(r"\s+", "", m_full.group(1))
    elif m_num := _DOC_NUM_RE.search(title) or _DOC_NUM_RE.search(text[:800]):
        num = m_num.group(1)
        doc_num = f"{num}/QĐ-ĐHKTQD" if "bgddt" not in title.lower() else f"{num}/VB-BGDĐT"

    issued = ""
    m_date = _DATE_RE.search(title) or _DATE_RE.search(text[:800])
    if m_date:
        d, mo, y = int(m_date.group(1)), int(m_date.group(2)), int(m_date.group(3))
        if 1 <= d <= 31 and 1 <= mo <= 12:
            issued = f"{y:04d}-{mo:02d}-{d:02d}"
    if not issued:
        m_yr = _YEAR_RE.search(title) or _YEAR_RE.search(text[:600])
        if m_yr:
            issued = f"{m_yr.group(1)}-01-01"

    c_from = c_to = None
    if m_cr := _COHORT_RANGE_RE.search(title) or _COHORT_RANGE_RE.search(text[:1000]):
        c_from, c_to = int(m_cr.group(1)), int(m_cr.group(2))
    elif m_co := _COHORT_OPEN_RE.search(title) or _COHORT_OPEN_RE.search(text[:1000]):
        c_from, c_to = int(m_co.group(1)), 99

    lower_all = f"{title} {text[:1000]}".lower()
    if any(w in lower_all for w in ("thạc sĩ", "thac si", "lvths", "cao học")):
        audience = "Đào tạo trình độ Thạc sĩ"
    elif "aep" in lower_all or "tiên tiến" in lower_all:
        audience = "Chương trình Tiên tiến, CLC và POHE (AEP)"
    else:
        audience = "Đại học chính quy"

    rel_type = rel_doc = ""
    if m_am := re.search(r"sửa đổi[,\s]*bổ sung[^.\n]{0,40}?(?:QĐ|QD|quyết định)\s*(\d+)", lower_all, _I):
        rel_type, rel_doc = "amends", f"{m_am.group(1)}/QĐ-ĐHKTQD"

    status = "cohort_bound" if (c_to and c_to < 63) else "active"
    return VersionMetadata(
        doc_number=doc_num,
        issued_date=issued,
        effective_date=issued,
        audience=audience,
        cohort_from=c_from,
        cohort_to=c_to,
        validity_status=status,
        relation_type=rel_type,
        related_doc=rel_doc,
    )


def detect_cohorts(question: str) -> list[int]:
    """Trích xuất danh sách các khóa sinh viên (ví dụ 'K60', 'khóa 66' -> [60, 66]) trong câu hỏi."""
    out: list[int] = []
    for m in _COHORT_QUERY_RE.finditer(question):
        c = int(m.group(1))
        if 45 <= c <= 80 and c not in out:
            out.append(c)
    return out


def detect_explicit_doc_or_year(question: str) -> tuple[str | None, str | None]:
    """Trả về (doc_number_digits, year_str) nếu câu hỏi chỉ đích danh số quyết định hoặc năm ban hành."""
    m_doc = re.search(r"\b(?:quyết định|qđ|qd|thông tư|công văn)\s*(?:số\s*)?(\d{2,4})\b", question, _I)
    doc_digits = m_doc.group(1) if m_doc else None
    m_yr = re.search(r"\b(201\d|202\d)\b", question)
    yr = m_yr.group(1) if m_yr else None
    return doc_digits, yr
