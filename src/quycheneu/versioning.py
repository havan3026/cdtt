"""Quản lý phiên bản, thời hạn hiệu lực, khóa áp dụng và quan hệ sửa đổi/thay thế của văn bản quy chế.

Đáp ứng 7 tiêu chí quản lý văn bản quy chế cho toàn bộ kho văn bản Học vụ NEU:
1. Số, ký hiệu và tên văn bản (`doc_number`, `title`)
2. Ngày ban hành (`issued_date`)
3. Ngày có hiệu lực (`effective_date`)
4. Đối tượng và phạm vi áp dụng (`audience`)
5. Khóa hoặc niên khóa áp dụng (`cohort_from`, `cohort_to`)
6. Trạng thái hiệu lực (`validity_status`: 'active' | 'cohort_bound' | 'amended' | 'superseded')
7. Quan hệ sửa đổi, bổ sung hoặc thay thế văn bản khác (`relation_type`, `related_doc`)
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path

_I = re.IGNORECASE
_OVERRIDES_FILE = Path(__file__).resolve().parents[2] / "evals" / "data" / "version_overrides.json"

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


# Danh mục siêu dữ liệu phiên bản xác minh trực tiếp từ nguyên văn bộ văn bản Học vụ NEU & Bộ GD&ĐT
_META_1212 = VersionMetadata(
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
)

_META_389 = VersionMetadata(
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
)

_META_1155 = VersionMetadata(
    doc_number="1155/QĐ-ĐHKTQD",
    issued_date="2021-06-28",
    effective_date="2021-06-28",
    audience="Đại học chính quy",
    cohort_from=63,
    cohort_to=65,
    validity_status="superseded",
    relation_type="replaced_by",
    related_doc="368/QĐ-ĐHKTQD (2024), 712/QĐ-ĐHKTQD (2025)",
)

_META_368 = VersionMetadata(
    doc_number="368/QĐ-ĐHKTQD",
    issued_date="2024-04-12",
    effective_date="2024-04-12",
    audience="Đại học chính quy",
    cohort_from=63,
    cohort_to=66,
    validity_status="superseded",
    relation_type="replaced_by",
    related_doc="712/QĐ-ĐHKTQD",
)

QD_712_FIRST_COHORT = 67

_META_712 = VersionMetadata(
    doc_number="712/QĐ-ĐHKTQD",
    issued_date="2025-06-03",
    effective_date="2025-06-03",
    audience="Đại học chính quy",
    cohort_from=QD_712_FIRST_COHORT,
    cohort_to=99,
    validity_status="active",
    relation_type="replaces",
    related_doc="368/QĐ-ĐHKTQD, 1155/QĐ-ĐHKTQD",
    note=(
        "Theo CV 1211, quy chế đào tạo năm 2025 áp dụng từ khóa K67. "
        "Riêng mục 4 và 5 của CV 1211 được vận dụng theo hướng có lợi cho cả K66 trở về trước. "
        "Xếp loại tốt nghiệp theo điểm trung bình tích lũy thang điểm 4 chia làm 4 mức (đã bỏ mức Trung bình khá so với K54–K62): "
        "Xuất sắc (từ 3,60 đến 4,00), Giỏi (từ 3,20 đến 3,59), Khá (từ 2,50 đến 3,19) và Trung bình (từ 2,00 đến 2,49)."
    ),
)

_META_1211 = VersionMetadata(
    doc_number="1211/ĐHKTQD-QLĐT",
    issued_date="2025-06-03",
    effective_date="2025-06-03",
    audience="Đại học chính quy",
    validity_status="active",
    note="Công bố QĐ 712; mục 4 và 5 có phạm vi chuyển tiếp đến K66 trở về trước.",
)

KNOWN_VERSIONS: dict[str, VersionMetadata] = {
    # ---- 1. Quy chế đào tạo trình độ đại học (5 phiên bản theo thời kỳ & khóa) ----
    "QD_1212_QD_DHKTQD_Quy_dinh_dao_tao_tin_chi_2012": _META_1212,
    "1212. OCR quyche-daotao-daihoc K54-60": _META_1212,
    "389-Quyche-Daotao-Daihoc-K61-62": _META_389,
    "389. OCR quyche-daotao-daihoc K61-62": _META_389,
    "1155_Quy_che_Dao_tao_Dai_hoc_DHKTQD": _META_1155,
    "1155. OCR quyche-daotao-daihoc K63 trodi": _META_1155,
    "QD 368": _META_368,
    "QĐ 368_QUY CHẾ ĐÀO TẠO ĐẠI HỌC 2024-news": _META_368,
    "QD_712_2025_Quy_che_dao_tao_DHKTQD_Phan_1_Trang_1_33": _META_712,
    "qd712_quy_che_dao_tao_dai_hoc_2025": _META_712,
    "CV_1211_Cong_bo_Quy_che_Dao_tao_trinh_do_dai_hoc": _META_1211,
    "CV 1211-03.6.2025-công bố Quy chế Đào tạo trình độ đại học": _META_1211,

    # ---- 2. Thi kết thúc học phần & Sửa đổi bổ sung ----
    "Quy_dinh_to_chuc_thi_ket_thuc_hoc_phan_NEU": VersionMetadata(
        doc_number="320/QĐ-ĐHKTQD",
        issued_date="2022-04-28",
        effective_date="2022-04-28",
        audience="Đại học chính quy (Tổ chức thi kết thúc học phần)",
        validity_status="active",
    ),
    "qd_quy_dinh_thi_ket_thuc_hoc_phan": VersionMetadata(
        doc_number="830/QĐ-ĐHKTQD",
        issued_date="2022-04-22",
        effective_date="2022-04-22",
        audience="Đại học chính quy (Tổ chức thi kết thúc học phần)",
        validity_status="amended",
        relation_type="amended_by",
        related_doc="1326/QĐ-ĐHKTQD",
    ),
    "1326-QD-DHKTQD-13-11-2024-Sua-doi-bo-sung-QD-830": VersionMetadata(
        doc_number="1326/QĐ-ĐHKTQD",
        issued_date="2024-11-13",
        effective_date="2024-11-13",
        audience="Đại học chính quy (Sửa đổi Quy định thi KTHP)",
        validity_status="active",
        relation_type="amends",
        related_doc="830/QĐ-ĐHKTQD",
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
    "QD_2081_Cong_nhan_ket_qua_hoc_tap_va_chuyen_doi_tin_chi": VersionMetadata(
        doc_number="2081/QĐ-ĐHKTQD",
        issued_date="2021-11-02",
        effective_date="2021-11-02",
        audience="Đại học chính quy (Công nhận & chuyển đổi tín chỉ)",
        validity_status="amended",
        relation_type="amended_by",
        related_doc="554/QĐ-ĐHKTQD",
    ),
    "QĐ_2081 Ban hành quy định Công nhận kết quả học tập và chuyển đổi tín chỉ": VersionMetadata(
        doc_number="2081/QĐ-ĐHKTQD",
        issued_date="2021-11-02",
        effective_date="2021-11-02",
        audience="Đại học chính quy (Công nhận & chuyển đổi tín chỉ)",
        validity_status="amended",
        relation_type="amended_by",
        related_doc="554/QĐ-ĐHKTQD",
    ),
    "QD_554_Sua_doi_bo_sung_Quy_dinh_chuyen_doi_tin_chi": VersionMetadata(
        doc_number="554/QĐ-ĐHKTQD",
        issued_date="2024-05-29",
        effective_date="2024-05-29",
        audience="Đại học chính quy (Công nhận & chuyển đổi tín chỉ)",
        validity_status="active",
        relation_type="amends",
        related_doc="2081/QĐ-ĐHKTQD",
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
    "Quy dinh BL VB2 CQ 2018_edited(T)": VersionMetadata(
        doc_number="QĐ-VB2-2018/ĐHKTQD",
        issued_date="2018-01-01",
        effective_date="2018-01-01",
        audience="Đào tạo Văn bằng 2 chính quy (Công nhận & chuyển đổi KQHT)",
        validity_status="active",
    ),
    "QD-604_11-6-2024": VersionMetadata(
        doc_number="604/QĐ-ĐHKTQD",
        issued_date="2024-06-11",
        effective_date="2024-06-11",
        audience="Đại học chính quy (Xét chuẩn đầu ra & chuyển đổi tín chỉ ngoại ngữ)",
        validity_status="active",
        relation_type="amends",
        related_doc="785/QĐ-ĐHKTQD",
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
    "QD_374_Huong_dan_chuyen_doi_ECTS_NEU_2025": VersionMetadata(
        doc_number="374/QĐ-ĐHKTQD",
        issued_date="2025-03-28",
        effective_date="2025-03-28",
        audience="Đại học chính quy (Chuyển đổi tín chỉ Châu Âu ECTS)",
        validity_status="active",
    ),
    "QD_Cong_nhan_ket_qua_ACCA (1)": VersionMetadata(
        doc_number="257/QĐ-ĐHKTQD",
        issued_date="2024-05-24",
        effective_date="2024-05-24",
        audience="Đại học chính quy (Công nhận & chuyển đổi tín chỉ ACCA toàn cầu)",
        validity_status="active",
    ),

    # ---- 4. Quy chế tuyển sinh & Đề án tuyển sinh ----
    "De_an_TSDH_nam_2025_NEU": VersionMetadata(
        doc_number="06/QĐ-ĐHKTQD",
        issued_date="2025-01-03",
        effective_date="2025-01-03",
        audience="Thí sinh tuyển sinh ĐHCQ năm 2025 (Khóa K67)",
        cohort_from=67,
        cohort_to=67,
        validity_status="active",
    ),
    "QĐ số 715": VersionMetadata(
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
    "CV-2457_BGDDT-GDDH_Tuyen-sinh-2025": VersionMetadata(
        doc_number="2457/BGDĐT-GDĐH",
        issued_date="2025-05-19",
        effective_date="2025-05-19",
        audience="Hướng dẫn tuyển sinh đại học, cao đẳng năm 2025 (Bộ GD&ĐT)",
        validity_status="active",
    ),

    # ---- 5. Quy trình học vụ, Thực tập/KLTN, Mở ngành, Giáo trình & TTHC ----
    "QD_267_Quy_trinh_hoc_vu_Quan_ly_dao_tao_DHCQ": VersionMetadata(
        doc_number="267/QĐ-ĐHKTQD",
        issued_date="2023-03-21",
        effective_date="2023-03-21",
        audience="Đại học chính quy (Quy trình học vụ Quản lý đào tạo)",
        validity_status="superseded",
        relation_type="replaced_by",
        related_doc="229/QĐ-ĐHKTQD",
    ),
    "2. final 22.3.2023-Quy trình học vụ QLĐT ĐHCQ tại NEU năm 2023": VersionMetadata(
        doc_number="267/QĐ-ĐHKTQD (PL)",
        issued_date="2023-03-21",
        effective_date="2023-03-21",
        audience="Đại học chính quy (Phụ lục chi tiết 32 quy trình học vụ QLĐT)",
        validity_status="active",
        relation_type="amends",
        related_doc="267/QĐ-ĐHKTQD",
    ),
    "QD_229_Quy_trinh_quan_ly_dao_tao_DHCQ": VersionMetadata(
        doc_number="229/QĐ-ĐHKTQD",
        issued_date="2024-03-07",
        effective_date="2024-03-07",
        audience="Đại học chính quy (Quy trình quản lý đào tạo)",
        validity_status="active",
        relation_type="replaces",
        related_doc="267/QĐ-ĐHKTQD",
    ),
    "2024_QD1135_Thu_tuc_hanh_chinh_cong_NEU": VersionMetadata(
        doc_number="1135/QĐ-ĐHKTQD",
        issued_date="2024-10-04",
        effective_date="2024-10-04",
        audience="Người học tại ĐHKTQD (Danh mục thủ tục hành chính công)",
        validity_status="active",
    ),
    "KH-474_11-3-2025": VersionMetadata(
        doc_number="474/KH-ĐHKTQD",
        issued_date="2025-03-11",
        effective_date="2025-03-11",
        audience="Sinh viên ĐHCQ quá thời hạn tối đa đào tạo (4 năm) năm 2025",
        validity_status="active",
    ),
    "Quyet_dinh_501_QD-DHKTQD_Quy_trinh_thuc_tap_KLTN": VersionMetadata(
        doc_number="501/QĐ-ĐHKTQD",
        issued_date="2026-05-07",
        effective_date="2026-05-07",
        audience="Sinh viên ĐHCQ (Quy trình Chuyên đề thực tế, Thực tập & Khóa luận tốt nghiệp)",
        validity_status="active",
    ),
    "QD_713_03_06_2025_Quy_dinh_mo_nganh_CTDT_Hoan_chinh": VersionMetadata(
        doc_number="713/QĐ-ĐHKTQD",
        issued_date="2025-06-03",
        effective_date="2025-06-03",
        audience="Đơn vị đào tạo (Mở ngành, xây dựng, thẩm định & ban hành CTĐT)",
        validity_status="active",
    ),
    "QD_411_Quy_dinh_bien_soan_giao_trinh_TLGD": VersionMetadata(
        doc_number="411/QĐ-ĐHKTQD",
        issued_date="2024-04-26",
        effective_date="2024-04-26",
        audience="Giảng viên & đơn vị đào tạo (Giáo trình, tài liệu giảng dạy)",
        validity_status="superseded",
        relation_type="replaced_by",
        related_doc="714/QĐ-ĐHKTQD",
    ),
    "QD-714-03.6.2025-Quy-dinh-giao-trinh": VersionMetadata(
        doc_number="714/QĐ-ĐHKTQD",
        issued_date="2025-06-03",
        effective_date="2025-06-03",
        audience="Giảng viên & đơn vị đào tạo (Biên soạn, thẩm định & sử dụng giáo trình, TLGD)",
        validity_status="active",
        relation_type="replaces",
        related_doc="411/QĐ-ĐHKTQD",
    ),

    # ---- 6. Học bổng, Công tác người học, ĐRL, Liêm chính học thuật, Giảng dạy ----
    "QD_110_Quy_che_xet_cap_hoc_bong": VersionMetadata(
        doc_number="110/QĐ-ĐHKTQD",
        issued_date="2022-01-19",
        effective_date="2022-01-19",
        audience="Sinh viên Đại học chính quy (Xét, cấp học bổng)",
        validity_status="active",
    ),
    "QD_111_Quy_che_cong_tac_nguoi_hoc": VersionMetadata(
        doc_number="111/QĐ-ĐHKTQD",
        issued_date="2022-01-19",
        effective_date="2022-01-19",
        audience="Sinh viên Đại học chính quy (Công tác người học)",
        validity_status="active",
    ),
    "Quy_che_danh_gia_ket_qua_ren_luyen_SV_NEU_2018": VersionMetadata(
        doc_number="1593/QĐ-ĐHKTQD",
        issued_date="2018-09-18",
        effective_date="2018-09-18",
        audience="Sinh viên Đại học chính quy (Đánh giá kết quả rèn luyện)",
        validity_status="active",
    ),
    "1786-QD-DHKTQD-12-10-2021-Quy-dinh-ve-Liem-chinh-hoc-thuat": VersionMetadata(
        doc_number="1786/QĐ-ĐHKTQD",
        issued_date="2021-10-12",
        effective_date="2021-10-12",
        audience="Toàn trường (Liêm chính học thuật trong học tập, đào tạo & NCKH)",
        validity_status="active",
    ),
    "QD_317_QD_DHKTQD_Day_va_hoc_theo_mo_hinh_Lecture_Seminar_2023": VersionMetadata(
        doc_number="317/QĐ-ĐHKTQD",
        issued_date="2023-04-06",
        effective_date="2023-04-06",
        audience="Đại học chính quy (Mô hình dạy và học Lecture/Seminar)",
        validity_status="superseded",
        relation_type="replaced_by",
        related_doc="712/QĐ-ĐHKTQD",
    ),

    # ---- 7. Chương trình AEP & Đào tạo Thạc sĩ ----
    "QD_131_Quy_dinh_dao_tao_AEP_Tien_tien_CLC_POHE": VersionMetadata(
        doc_number="131/QĐ-ĐHKTQD",
        issued_date="2024-01-30",
        effective_date="2024-01-30",
        audience="Chương trình Tiên tiến, Chất lượng cao và POHE (AEP)",
        validity_status="active",
    ),
    "De_an_dao_tao_tieng_Anh_K63": VersionMetadata(
        doc_number="2653/QĐ-ĐHKTQD",
        issued_date="2021-12-20",
        effective_date="2021-12-20",
        audience="Sinh viên CT Tiên tiến, CLC, POHE & Phân tích Kinh doanh (Đào tạo Tiếng Anh)",
        cohort_from=63,
        cohort_to=99,
        validity_status="active",
    ),
    "QD_10_14012022-v2": VersionMetadata(
        doc_number="10/QĐ-ĐHKTQD",
        issued_date="2022-01-14",
        effective_date="2022-01-14",
        audience="Đào tạo trình độ Thạc sĩ",
        validity_status="active",
    ),
    "QD_646_Quy_trinh_to_chuc_bao_ve_LVThS_truc_tuyen": VersionMetadata(
        doc_number="646/QĐ-ĐHKTQD",
        issued_date="2021-09-15",
        effective_date="2021-09-15",
        audience="Đào tạo trình độ Thạc sĩ (Bảo vệ luận văn trực tuyến)",
        validity_status="active",
    ),
    "Quy trình tạm thời về tổ chức bảo vệ luận văn thạc sĩ theo phương thức trực tuyến": VersionMetadata(
        doc_number="646/QĐ-ĐHKTQD (TB)",
        issued_date="2021-09-15",
        effective_date="2021-09-15",
        audience="Đào tạo trình độ Thạc sĩ (Thông báo bảo vệ luận văn trực tuyến & Turnitin)",
        validity_status="active",
        relation_type="amends",
        related_doc="646/QĐ-ĐHKTQD",
    ),
    "Quy trình thủ tục bảo vệ luận văn,đề án thạc sĩ năm 2025": VersionMetadata(
        doc_number="QT-BV-LVThS-2025",
        issued_date="2025-01-01",
        effective_date="2025-01-01",
        audience="Đào tạo trình độ Thạc sĩ (Thủ tục bảo vệ luận văn, đề án thạc sĩ 2025)",
        validity_status="active",
    ),
    "Quy trinh bao ve de an TV - Hoc vien - Up": VersionMetadata(
        doc_number="QT-BV-DATN-ThS",
        issued_date="2023-01-01",
        effective_date="2023-01-01",
        audience="Đào tạo trình độ Thạc sĩ (Quy trình làm thủ tục bảo vệ Đề án tốt nghiệp)",
        validity_status="active",
    ),

    # ---- 8. Văn bản pháp quy của Bộ GD&ĐT ----
    "Thong_tu_18_2025_TT_BGDDT_Hoan_Chinh": VersionMetadata(
        doc_number="18/2025/TT-BGDĐT",
        issued_date="2025-09-15",
        effective_date="2025-09-15",
        audience="Công tác tư vấn học đường & công tác xã hội trong trường học (Bộ GD&ĐT)",
        validity_status="active",
    ),
    "Thong_tu_08_2025_TT_BGDDT_Thoi_han_luu_tru_ho_so_tai_lieu": VersionMetadata(
        doc_number="08/2025/TT-BGDĐT",
        issued_date="2025-05-12",
        effective_date="2025-05-12",
        audience="Toàn ngành GD&ĐT (Thời hạn lưu trữ hồ sơ, tài liệu)",
        validity_status="active",
    ),
    "QD_1645_Danh_muc_CSDL_dung_chung_va_du_lieu_mo_BGDDT": VersionMetadata(
        doc_number="1645/QĐ-BGDĐT",
        issued_date="2025-06-20",
        effective_date="2025-06-20",
        audience="Danh mục CSDL dùng chung & dữ liệu mở (Bộ GD&ĐT)",
        validity_status="active",
    ),
    "QD_1709_Cong_bo_TTHC_noi_bo_BGDDT": VersionMetadata(
        doc_number="1709/QĐ-BGDĐT",
        issued_date="2025-06-27",
        effective_date="2025-06-27",
        audience="Thủ tục hành chính nội bộ (Bộ GD&ĐT)",
        validity_status="active",
    ),
    "QD-2333-QD-BGDDT_Chuan-CTDT-Moi-truong": VersionMetadata(
        doc_number="2333/QĐ-BGDĐT",
        issued_date="2025-08-18",
        effective_date="2025-08-18",
        audience="Chuẩn CTĐT đại học lĩnh vực Môi trường (Bộ GD&ĐT)",
        validity_status="active",
    ),
}

_FULL_DOC_CODE_RE = re.compile(
    r"(?:Số\s*[:.]?\s*)?(\d{1,4}\s*(?:/\s*20\d{2})?\s*/\s*(?:QĐ|QD|TT|CV|KH|TB|NQ|BGDĐT|ĐHKTQD)[-\wĐđ]*)",
    _I,
)
_DOC_NUM_RE = re.compile(
    r"(?:QĐ|QD|CV|TT|Chỉ thị)[-_.\s]*(?:số\s*)?(\d{1,4})(?:[-/](\d{4}))?", _I
)
_PROC_SHEET_RE = re.compile(r"^(\d{1,2})\.\s*(.+)$")
_COHORT_RANGE_RE = re.compile(r"\bK(\d{2})\s*[-–_]\s*K?(\d{2})\b", _I)
_COHORT_OPEN_RE = re.compile(r"\bK(\d{2})\s*(?:trở đi|trodi|trở lên)\b", _I)
_COHORT_QUERY_RE = re.compile(r"\b(?:kh[oó]a|khoá)\s*(20(?:1[2-9]|2[0-6]))\b"
                              r"|\b(?:(?:kh[oó]a|khoá)\s*k?|k)(\d{2})\b", _I)
_DATE_RE = re.compile(r"(\d{1,2})[./-](\d{1,2})[./-](20\d{2})")
_YEAR_RE = re.compile(r"\b(20\d{2})\b")


def load_version_overrides(path: Path | None = None) -> dict[str, VersionMetadata]:
    """Đọc siêu dữ liệu phiên bản do Admin tùy chỉnh trên web (lưu trong `evals/data/version_overrides.json`)."""
    target = path or _OVERRIDES_FILE
    if not target.exists():
        return {}
    try:
        raw = json.loads(target.read_text(encoding="utf-8"))
        out: dict[str, VersionMetadata] = {}
        for title, item in raw.items():
            if not isinstance(item, dict):
                continue
            out[title] = VersionMetadata(
                doc_number=str(item.get("doc_number") or ""),
                issued_date=str(item.get("issued_date") or ""),
                effective_date=str(item.get("effective_date") or ""),
                audience=str(item.get("audience") or "Đại học chính quy"),
                cohort_from=int(item["cohort_from"]) if item.get("cohort_from") not in (None, "") else None,
                cohort_to=int(item["cohort_to"]) if item.get("cohort_to") not in (None, "") else None,
                validity_status=str(item.get("validity_status") or "active"),
                relation_type=str(item.get("relation_type") or ""),
                related_doc=str(item.get("related_doc") or ""),
                note=str(item.get("note") or ""),
            )
        return out
    except Exception:
        return {}


def save_version_override(title: str, meta: VersionMetadata, path: Path | None = None) -> Path:
    """Lưu tùy chỉnh siêu dữ liệu phiên bản vào `evals/data/version_overrides.json`."""
    target = path or _OVERRIDES_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    data = json.loads(target.read_text(encoding="utf-8")) if target.exists() else {}
    data[title] = asdict(meta)
    target.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return target


def delete_version_override(title: str, path: Path | None = None) -> None:
    target = path or _OVERRIDES_FILE
    if not target.exists():
        return
    data = json.loads(target.read_text(encoding="utf-8"))
    if title in data:
        data.pop(title, None)
        target.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def extract_version_metadata(title: str, text: str = "") -> VersionMetadata:
    """Trích xuất siêu dữ liệu phiên bản từ tùy chỉnh Admin, danh mục chuẩn, hoặc tự động phân tích."""
    overrides = load_version_overrides()
    if title in overrides:
        return overrides[title]
    if title in KNOWN_VERSIONS:
        return KNOWN_VERSIONS[title]
    if len(title) >= 10:
        for k, meta in KNOWN_VERSIONS.items():
            if len(k) >= 10 and (title.startswith(k) or k.startswith(title)):
                return meta

    # Phiếu quy trình học vụ đánh số `1.` .. `32.` (ban hành kèm QĐ 267/QĐ-ĐHKTQD, cập nhật 2023–2024)
    if m_proc := _PROC_SHEET_RE.match(title.strip()):
        proc_no = int(m_proc.group(1))
        proc_name = m_proc.group(2).strip()
        is_2024 = "2024" in title
        issued = "2024-01-01" if is_2024 else "2023-03-21"
        return VersionMetadata(
            doc_number=f"267/QĐ-ĐHKTQD (QT-{proc_no:02d})",
            issued_date=issued,
            effective_date=issued,
            audience=f"Đại học chính quy (Quy trình học vụ: {proc_name[:70]})",
            validity_status="active",
        )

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
    """Trích xuất khóa theo số K hoặc năm nhập học đã biết (K54 = 2012, K67 = 2025)."""
    out: list[int] = []
    for m in _COHORT_QUERY_RE.finditer(question):
        c = int(m[1]) - 1958 if m[1] else int(m[2])
        if 45 <= c <= 80 and c not in out:
            out.append(c)
    return out


def detect_explicit_doc_or_year(question: str) -> tuple[str | None, str | None]:
    """Trả về (doc_number_digits, year_str) nếu câu hỏi chỉ đích danh số quyết định hoặc năm ban hành."""
    numbers = detect_document_numbers(question)
    m_yr = re.search(r"\b(201\d|202\d)\b", _COHORT_QUERY_RE.sub(" ", question))
    return (numbers[0] if numbers else None), (m_yr.group(1) if m_yr else None)


def detect_document_numbers(question: str) -> tuple[str, ...]:
    """Return explicit regulatory identifiers in order, excluding years and other bare numbers."""
    from quycheneu.storage.db import strip_accents

    normalized = strip_accents(question).lower()
    matches = re.findall(
        r"\b(quyet dinh|quy che|qd|thong tu|cong van|cv|tt)\s*"
        r"(?:so\s+)?(?:moi\s+|cu\s+)?(\d{1,4})\b",
        normalized,
    )
    return tuple(dict.fromkeys(number for prefix, number in matches
                               if prefix != "quy che" or not re.fullmatch(r"20[0-3]\d", number)))
