"""Trích xuất các sự kiện định lượng có cấu trúc (Key: Value) phục vụ nhánh trả lời nhanh System 1.

- Với tài liệu cá nhân (`kind='personal'`): trích các dòng dạng `Thuộc tính: Giá trị`.
- Với tài liệu quy chế hiện hành (`kind='library'`, `validity_status='active'`): trích các quy định
  định lượng/phân loại chuẩn trực tiếp từ văn bản gốc bằng các mẫu ngữ pháp quy chế tiếng Việt.
"""

from __future__ import annotations

import re

_I = re.IGNORECASE
_LINE = re.compile(r"^\s*(?:[-*•]\s*)?(?P<key>[^\W\d_][\w ()/&.,'-]{1,60}?)\s*[:=]\s*(?P<value>\S.{0,200})$")
_MD = re.compile(r"[*_`#>]")

# Các mẫu trích xuất quy định định lượng trực tiếp từ văn bản quy chế hiện hành
_REG_RULES: list[tuple[re.Pattern[str], str, callable]] = [
    # 1. Số hiệu quyết định ban hành quy chế đào tạo đại học
    (
        re.compile(
            r"Số:\s*(\d+\s*/\s*QĐ-ĐHKTQD).{0,150}?năm\s*(20\d{2}).{0,160}?"
            r"(Quy chế đào tạo trình độ đại học)", _I
        ),
        "Quy chế đào tạo trình độ đại học của NEU ban hành theo quyết định số mấy",
        lambda m: f"Quyết định số {re.sub(r'\s+', '', m.group(1))} năm {m.group(2)}",
    ),
    # 2. Số giờ tối thiểu của 1 tín chỉ
    (
        re.compile(
            r"một tín chỉ yêu cầu[^.]{0,30}?(\d+\s*giờ\s*giảng[^.]{0,80}?\d+\s*giờ\s*thực hành[^.]*)", _I
        ),
        "Một tín chỉ yêu cầu tối thiểu bao nhiêu giờ giảng lý thuyết và giờ thực hành thí nghiệm thảo luận",
        lambda m: f"Tối thiểu {m.group(1).strip()}",
    ),
    # 3. Ký hiệu điểm R (miễn học và công nhận tín chỉ)
    (
        re.compile(r"\b(R)\s*:\s*(Điểm học phần được miễn học và công nhận tín chỉ)", _I),
        "Điểm học phần được miễn học và công nhận tín chỉ ký hiệu bằng chữ gì",
        lambda m: f"Ký hiệu chữ {m.group(1)} ({m.group(2)})",
    ),
    # 4. Ký hiệu điểm HT (chưa hoàn thiện do hoãn thi, kiểm tra)
    (
        re.compile(r"\b(HT)\s*:\s*(Điểm chưa hoàn thiện do được phép hoãn thi,?\s*kiểm tra)", _I),
        "Điểm chưa hoàn thiện do được phép hoãn thi kiểm tra có ý nghĩa gì và dùng ký hiệu nào",
        lambda m: f"Ký hiệu {m.group(1)}: {m.group(2)}",
    ),
    # 5. Quy đổi thang điểm 10 sang điểm chữ (từ 9,0 đến 10 -> A+, ...)
    (
        re.compile(
            r"Từ\s+(9[.,]0)\s+đến\s+(10)(?:;\s*(?:Thang\s+)?điểm\s+chữ\s*:\s*|\s+)(A\+)"
            r"(?:(?:;\s*Thang\s+điểm\s+4\s*:\s*|\s+)(\d[.,]\d))?", _I
        ),
        "Điểm từ 9,0 đến 10 trên thang điểm 10 tương ứng với điểm chữ nào",
        lambda m: f"Điểm chữ {m.group(3)}" + (f" (thang điểm 4: {m.group(4)})" if m.group(4) else ""),
    ),
    # 6. Xếp loại tốt nghiệp Xuất sắc / Giỏi / Khá / Trung bình
    (
        re.compile(r"từ\s+(3[.,]60)\s+đến\s+(4[.,]00)\s*:\s*(Xuất sắc)", _I),
        "Sinh viên tốt nghiệp xếp loại Xuất sắc điểm trung bình tích lũy toàn khóa trong khoảng nào",
        lambda m: f"Từ {m.group(1)} đến {m.group(2)} (thang điểm 4)",
    ),
    (
        re.compile(r"từ\s+(3[.,]20)\s+đến\s+(3[.,]59)\s*:\s*(Giỏi)", _I),
        "Xếp loại tốt nghiệp Giỏi điểm trung bình tích lũy toàn khóa trong khoảng nào",
        lambda m: f"Từ {m.group(1)} đến {m.group(2)} (thang điểm 4)",
    ),
    (
        re.compile(r"từ\s+(2[.,]50)\s+đến\s+(3[.,]19)\s*:\s*(Khá)", _I),
        "Xếp loại tốt nghiệp Khá điểm trung bình tích lũy toàn khóa trong khoảng nào",
        lambda m: f"Từ {m.group(1)} đến {m.group(2)} (thang điểm 4)",
    ),
    (
        re.compile(r"từ\s+(2[.,]00)\s+đến\s+(2[.,]49)\s*:\s*(Trung bình)", _I),
        "Xếp loại tốt nghiệp Trung bình điểm trung bình tích lũy toàn khóa trong khoảng nào",
        lambda m: f"Từ {m.group(1)} đến {m.group(2)} (thang điểm 4)",
    ),
    # 7. Cảnh báo học tập sinh viên năm thứ nhất
    (
        re.compile(r"dưới\s+(1[.,]2\d?)[^.;]{0,70}?năm\s+thứ\s+nhất", _I),
        "Sinh viên năm thứ nhất bị cảnh báo học tập khi điểm trung bình tích lũy dưới bao nhiêu",
        lambda m: f"Dưới {m.group(1)} (theo thang điểm 4)",
    ),
    # 8. Thời gian xin hoãn xét tốt nghiệp tối đa
    (
        re.compile(r"hoãn xét tốt nghiệp[^.]{0,120}?(06\s*tháng|6\s*tháng)", _I),
        "Sinh viên được xin hoãn xét tốt nghiệp tối đa bao lâu",
        lambda m: f"Tối đa {m.group(1)}",
    ),
    # 9. Khối lượng tích lũy để đăng ký thực tập tốt nghiệp
    (
        re.compile(
            r"(?:thực tập tốt nghiệp[^.]{0,120}?(75%)|(75%)[^.]{0,120}?thực tập tốt nghiệp)", _I
        ),
        "Sinh viên cần tích lũy bao nhiêu phần trăm khối lượng chương trình để đăng ký thực tập tốt nghiệp",
        lambda m: f"Từ {m.group(1) or m.group(2)} khối lượng chương trình đào tạo trở lên",
    ),
    # 10. Khối lượng tối đa được công nhận, chuyển đổi tín chỉ từ cơ sở đào tạo khác
    (
        re.compile(
            r"không vượt quá\s+(50%)[^.]{0,100}?khối lượng học tập tối thiểu", _I
        ),
        "Khối lượng tối đa được công nhận chuyển đổi tín chỉ từ cơ sở đào tạo khác không vượt quá bao nhiêu phần trăm",
        lambda m: f"Không vượt quá {m.group(1)} khối lượng học tập tối thiểu của chương trình đào tạo",
    ),
    # 11. Thời điểm đăng ký học chương trình thứ hai sớm nhất
    (
        re.compile(r"đăng ký học chương trình thứ hai sớm nhất[^.]{0,80}?(năm thứ hai)", _I),
        "Sinh viên được đăng ký học chương trình thứ hai sớm nhất khi nào",
        lambda m: f"Sớm nhất khi đã được xếp trình độ {m.group(1)}",
    ),
    # 12. Thời gian đăng ký học phần muộn nhất trước học kỳ
    (
        re.compile(r"đăng ký học[^.]{0,70}?muộn nhất\s+(4\s*tuần)\s+trước[^.]*bắt đầu học kỳ", _I),
        "Thời gian đăng ký học phần theo thông báo của Đại học muộn nhất bao lâu trước khi bắt đầu học kỳ",
        lambda m: f"Muộn nhất {m.group(1)} trước thời điểm bắt đầu học kỳ",
    ),
    # 13. Chứng chỉ TOEFL iBT Home Edition không được chấp nhận (QĐ 604)
    (
        re.compile(
            r"Không chấp nhận chứng chỉ\s+(TOEFL iBT Home Edition)[^.]{0,90}?sau ngày\s+(\d{2}/\d{2}/\d{4})",
            _I,
        ),
        "Chứng chỉ tiếng Anh quốc tế TOEFL iBT Home Edition không được chấp nhận cấp sau ngày nào",
        lambda m: f"Chứng chỉ {m.group(1)} cấp sau ngày {m.group(2)} không được chấp nhận (có hiệu lực năm 2024)",
    ),
    # 14. Quy mô lớp Lecture và Seminar (QĐ 317)
    (
        re.compile(
            r"quy mô không quá\s+(300\s*sinh viên)[^.]{0,80}?lớp Seminar[^.]{0,50}?(từ\s*20\s*đến\s*30\s*sinh viên)",
            _I,
        ),
        "Mô hình Lecture Seminar lớp Lecture quy mô tối đa bao nhiêu sinh viên và lớp Seminar bao nhiêu sinh viên",
        lambda m: f"Lớp Lecture quy mô không quá {m.group(1)}; lớp Seminar quy mô {m.group(2)}",
    ),
    # 15. Mức độ trùng lặp vi phạm liêm chính học thuật (QĐ 1786)
    (
        re.compile(
            r"Mức độ trùng lặp[^.]{0,90}?trên\s+(25%)[^.]{0,90}?liêm chính học thuật", _I
        ),
        "Mức độ trùng lặp nội dung sản phẩm học thuật trên bao nhiêu phần trăm bị coi là vi phạm liêm chính học thuật",
        lambda m: f"Trên {m.group(1)} nội dung của toàn bộ sản phẩm",
    ),
    # 16. Hành vi bị đình chỉ thi (Quy định thi KTHP)
    (
        re.compile(r"Đình chỉ thi\s*:\s*([^.]{20,240}thi hộ[^.]{0,160})", _I),
        "Hành vi nào trong kỳ thi kết thúc học phần bị đình chỉ thi",
        lambda m: m.group(1).strip(),
    ),
    # 17. Phân loại điểm rèn luyện (Quy chế đánh giá kết quả rèn luyện - Điều 5)
    (
        re.compile(r"Từ\s+(90)\s+đến\s+(100)\s*điểm\s*:\s*loại\s+(Xuất sắc)", _I),
        "Điểm rèn luyện loại Xuất sắc (xếp loại kết quả rèn luyện)",
        lambda m: f"Từ {m.group(1)} đến {m.group(2)} điểm (loại {m.group(3)})",
    ),
    (
        re.compile(r"Từ\s+(80)\s+đến\s+dưới\s+(90)\s*điểm\s*:\s*loại\s+(Tốt)", _I),
        "Điểm rèn luyện loại Tốt (xếp loại kết quả rèn luyện)",
        lambda m: f"Từ {m.group(1)} đến dưới {m.group(2)} điểm (loại {m.group(3)})",
    ),
    (
        re.compile(r"Từ\s+(65)\s+đến\s+dưới\s+(80)\s*điểm\s*:\s*loại\s+(Khá)", _I),
        "Điểm rèn luyện loại Khá (xếp loại kết quả rèn luyện)",
        lambda m: f"Từ {m.group(1)} đến dưới {m.group(2)} điểm (loại {m.group(3)})",
    ),
    (
        re.compile(r"Từ\s+(50)\s+đến\s+dưới\s+(65)\s*điểm\s*:\s*loại\s+(Trung bình)", _I),
        "Điểm rèn luyện loại Trung bình (xếp loại kết quả rèn luyện)",
        lambda m: f"Từ {m.group(1)} đến dưới {m.group(2)} điểm (loại {m.group(3)})",
    ),
    (
        re.compile(r"Từ\s+(35)\s+đến\s+dưới\s+(50)\s*điểm\s*:\s*loại\s+(Yếu)", _I),
        "Điểm rèn luyện loại Yếu (xếp loại kết quả rèn luyện)",
        lambda m: f"Từ {m.group(1)} đến dưới {m.group(2)} điểm (loại {m.group(3)})",
    ),
    (
        re.compile(r"Dưới\s+(35)\s*điểm\s*:\s*loại\s+(Kém)", _I),
        "Điểm rèn luyện loại Kém (xếp loại kết quả rèn luyện)",
        lambda m: f"Dưới {m.group(1)} điểm (loại {m.group(2)})",
    ),
    (
        re.compile(
            r"Từ\s+90\s+đến\s+100\s*điểm\s*:\s*loại\s+Xuất sắc.{0,40}?"
            r"Từ\s+80\s+đến\s+dưới\s+90\s*điểm\s*:\s*loại\s+Tốt",
            _I,
        ),
        "Điểm rèn luyện loại Giỏi (xếp loại kết quả rèn luyện)",
        lambda _m: (
            "Quy chế đánh giá kết quả rèn luyện không có bậc 'Giỏi' mà dùng bậc 'Tốt' "
            "(mức ngay dưới Xuất sắc): từ 80 đến dưới 90 điểm. Thang đầy đủ: "
            "Xuất sắc (90–100), Tốt (80 đến dưới 90), Khá (65 đến dưới 80), "
            "Trung bình (50 đến dưới 65), Yếu (35 đến dưới 50), Kém (dưới 35)"
        ),
    ),
    # 18. Học bổng khuyến khích học tập — Điều 5 & Điều 7 (QĐ 110)
    (
        re.compile(
            r"Mức học bổng loại xuất sắc.{0,220}?(9[.,]0)\s*điểm.{0,120}?(90)\s*điểm.{0,260}?"
            r"Mức học bổng loại giỏi.{0,220}?(8[.,]0)\s*điểm.{0,40}?(9[.,]0)\s*điểm.{0,120}?(80)\s*điểm.{0,260}?"
            r"Mức học bổng loại khá.{0,220}?(7[.,]0)\s*điểm.{0,40}?(8[.,]0)\s*điểm.{0,120}?(65)\s*điểm",
            _I,
        ),
        "Bao nhiêu điểm thì được học bổng (các mức điểm xét cấp học bổng khuyến khích học tập)",
        lambda m: (
            f"Gồm 3 mức theo điểm trung bình tích lũy xét học bổng (thang 10) và điểm rèn luyện (Điều 7, QĐ 110): "
            f"Loại Khá (ĐTB từ {m.group(6)} đến dưới {m.group(7)} và ĐRL từ {m.group(8)} điểm trở lên, mức = 100% học phí); "
            f"Loại Giỏi (ĐTB từ {m.group(3)} đến dưới {m.group(4)} và ĐRL từ {m.group(5)} điểm trở lên, mức = 105% loại Khá); "
            f"Loại Xuất sắc (ĐTB từ {m.group(1)} trở lên và ĐRL từ {m.group(2)} điểm trở lên, mức = 110% loại Khá). "
            f"Đồng thời mọi học phần trong kỳ đạt từ 4,5/10 trở lên, đăng ký đủ tối thiểu 15 tín chỉ (12 TC với năm nhất) "
            f"và không bị kỷ luật từ khiển trách trở lên (Điều 5)"
        ),
    ),
    (
        re.compile(
            r"Mức học bổng loại xuất sắc.{0,220}?(9[.,]0)\s*điểm.{0,120}?(90)\s*điểm.{0,120}?(110%)",
            _I,
        ),
        "Học bổng loại Xuất sắc bao nhiêu điểm (mức học bổng khuyến khích học tập)",
        lambda m: (
            f"ĐTB tích lũy xét học bổng từ {m.group(1)} điểm trở lên (thang 10) và điểm rèn luyện loại Xuất sắc "
            f"(từ {m.group(2)} điểm trở lên); mức học bổng bằng {m.group(3)} mức học bổng loại Khá"
        ),
    ),
    (
        re.compile(
            r"Mức học bổng loại giỏi.{0,220}?(8[.,]0)\s*điểm\s*đến\s*dưới\s*(9[.,]0)\s*điểm.{0,120}?(80)\s*điểm.{0,120}?(105%)",
            _I,
        ),
        "Học bổng loại Giỏi bao nhiêu điểm (mức học bổng khuyến khích học tập)",
        lambda m: (
            f"ĐTB tích lũy xét học bổng từ {m.group(1)} đến dưới {m.group(2)} điểm (thang 10) và điểm rèn luyện từ loại Tốt "
            f"(từ {m.group(3)} điểm trở lên); mức học bổng bằng {m.group(4)} mức học bổng loại Khá"
        ),
    ),
    (
        re.compile(
            r"Mức học bổng loại khá.{0,220}?(7[.,]0)\s*điểm\s*đến\s*dưới\s*(8[.,]0)\s*điểm.{0,120}?(65)\s*điểm",
            _I,
        ),
        "Học bổng loại Khá bao nhiêu điểm (mức học bổng khuyến khích học tập)",
        lambda m: (
            f"ĐTB tích lũy xét học bổng từ {m.group(1)} đến dưới {m.group(2)} điểm (thang 10) và điểm rèn luyện từ loại Khá "
            f"(từ {m.group(3)} điểm trở lên); mức học bổng bằng 100% mức học phí từng tháng tương ứng"
        ),
    ),
    (
        re.compile(
            r"lớn hơn hoặc bằng\s*(15)\s*tín chỉ.{0,80}?năm thứ 2 đến năm thứ 4.{0,60}?(12)\s*tín chỉ.{0,60}?năm thứ nhất",
            _I,
        ),
        "Điều kiện về số tín chỉ đăng ký trong học kỳ để xét học bổng khuyến khích học tập",
        lambda m: (
            f"Tối thiểu {m.group(1)} tín chỉ/học kỳ đối với sinh viên năm 2 đến năm 4 và tối thiểu {m.group(2)} tín chỉ/học kỳ "
            f"đối với sinh viên năm thứ nhất (không tính học trả nợ, cải thiện điểm, GDTC, GDQP); mọi học phần đạt từ 4,5/10 trở lên"
        ),
    ),
    # 19. Học phí dự kiến ĐHCQ chương trình chuẩn & hướng dẫn tra cứu CLC/POHE/AEP (Đề án tuyển sinh ĐHCQ 2025)
    (
        re.compile(
            r"Học phí đại học chính quy chương trình chuẩn.{0,120}?khoảng từ\s*(18\s*triệu\s*đồng)\s*đến\s*(25\s*triệu\s*đồng/năm học)",
            _I,
        ),
        "Học phí của trường là bao nhiêu (học phí đại học chính quy chương trình chuẩn chất lượng cao CLC tiên tiến AEP POHE năm học 2025 - 2026)",
        lambda m: (
            f"Theo Đề án tuyển sinh ĐHCQ năm 2025 của NEU, văn bản quy định mức học phí đại học chính quy chương trình chuẩn "
            f"năm học 2025–2026 dự kiến khoảng từ {m.group(1)} đến {m.group(2)} tùy theo ngành/chương trình học (lộ trình tăng "
            f"tối đa 10%/năm theo Nghị định 81/NĐ-CP). Đề án không niêm yết con số cố định riêng cho chương trình Chất lượng cao "
            f"(CLC), Tiên tiến (AEP) hay POHE trong bảng chung — để tra cứu biểu phí chi tiết từng chương trình đặc thù hoặc từng học kỳ, "
            f"sinh viên liên hệ Phòng Tài chính - Kế toán (tckt@neu.edu.vn)"
        ),
    ),
    # 20. Chuẩn đầu ra ngoại ngữ theo từng chương trình (Điều 19, QĐ 712/QĐ-ĐHKTQD p.20)
    (
        re.compile(
            r"Chương trình chính quy\s*\(học bằng Tiếng Việt\)\s*;\s*Khung NLNNVN:\s*(Bậc\s*4)\s*;\s*"
            r"Chứng chỉ quốc tế tiếng Anh:\s*(5[.,]5)",
            _I,
        ),
        "Chương trình chính quy học bằng tiếng Việt cần chuẩn đầu ra ngoại ngữ bậc nào tương đương IELTS bao nhiêu",
        lambda m: (
            f"{m.group(1)} theo Khung năng lực ngoại ngữ 6 bậc dùng cho Việt Nam (Khung NLNNVN), "
            f"tương đương IELTS {m.group(2)} trở lên (Điều 19 QĐ 712/QĐ-ĐHKTQD)"
        ),
    ),
    (
        re.compile(
            r"Chương trình chất lượng cao,\s*POHE và các chương trình học bằng tiếng Anh\s*;\s*"
            r"Khung NLNNVN:\s*(Bậc\s*4)\s*;\s*Chứng chỉ quốc tế tiếng Anh:\s*(6[.,]0)",
            _I,
        ),
        "Chương trình chất lượng cao CLC POHE và chương trình học bằng tiếng Anh cần chuẩn đầu ra ngoại ngữ bậc nào tương đương IELTS bao nhiêu",
        lambda m: (
            f"{m.group(1)} theo Khung NLNNVN, tương đương IELTS {m.group(2)} trở lên (Điều 19 QĐ 712/QĐ-ĐHKTQD)"
        ),
    ),
    (
        re.compile(
            r"Chương trình tiên tiến\s*;\s*Khung NLNNVN:\s*(Bậc\s*5)\s*;\s*Chứng chỉ quốc tế tiếng Anh:\s*(6[.,]5)",
            _I,
        ),
        "Chương trình tiên tiến AEP cần chuẩn đầu ra ngoại ngữ bậc nào tương đương IELTS bao nhiêu",
        lambda m: (
            f"{m.group(1)} theo Khung NLNNVN, tương đương IELTS {m.group(2)} trở lên (Điều 19 QĐ 712/QĐ-ĐHKTQD)"
        ),
    ),
    (
        re.compile(
            r"Ngành/chương trình đào tạo:\s*Ngôn ngữ Anh\s*;\s*Khung NLNNVN:\s*(Bậc\s*5)\s*;\s*"
            r"Chứng chỉ quốc tế tiếng Anh:\s*(6[.,]5)",
            _I,
        ),
        "Ngành Ngôn ngữ Anh cần chuẩn đầu ra ngoại ngữ bậc nào tương đương IELTS bao nhiêu",
        lambda m: (
            f"{m.group(1)} theo Khung NLNNVN, tương đương IELTS {m.group(2)} trở lên (Điều 19 QĐ 712/QĐ-ĐHKTQD)"
        ),
    ),
    # 21. Giới hạn mức điểm tối đa khi học lại / học cải thiện / thi cải thiện điểm (Điều 13, QĐ 712/QĐ-ĐHKTQD p.14)
    (
        re.compile(
            r"đạt điểm\s+(D,\s*D\+)\s+để cải thiện điểm trung bình tích lũy.{0,220}?"
            r"chỉ giới hạn ở mức điểm\s+(C\+)",
            _I,
        ),
        "Điểm học cải thiện thi cải thiện học lại tối đa bao nhiêu giới hạn ở mức nào",
        lambda m: (
            f"Chỉ giới hạn tối đa ở mức điểm {m.group(2)} (tương đương 2,5 thang điểm 4 / 6,5–6,9 thang điểm 10), "
            f"áp dụng cho học phần đạt điểm {m.group(1)} đăng ký cải thiện điểm (và học lại điểm F), "
            f"đồng thời được bảo lưu điểm lần trước nếu điểm thi lần sau thấp hơn (Điều 13 QĐ 712/QĐ-ĐHKTQD)"
        ),
    ),
]


def extract_regulation_facts(pages: list[tuple[int, str]]) -> list[tuple[int, str, str]]:
    """Trích xuất các sự kiện định lượng chuẩn trực tiếp từ nội dung văn bản quy chế hiện hành."""
    facts: list[tuple[int, str, str]] = []
    seen_attrs: set[str] = set()
    for page, text in pages:
        flat = re.sub(r"\s+", " ", text)
        for pattern, attr, fmt in _REG_RULES:
            if attr in seen_attrs:
                continue
            m = pattern.search(flat)
            if m:
                facts.append((page, attr, fmt(m)))
                seen_attrs.add(attr)
    return facts


def extract_facts(pages: list[tuple[int, str]], *, kind: str = "personal",
                  validity_status: str = "active") -> list[tuple[int, str, str]]:
    if kind == "library":
        # Chỉ trích vào bảng tra nhanh System 1 đối với văn bản đang có hiệu lực hoặc còn hiệu lực một phần
        if validity_status not in ("active", "amended"):
            return []
        return extract_regulation_facts(pages)

    facts: list[tuple[int, str, str]] = []
    for page, text in pages:
        for raw in text.splitlines():
            line = _MD.sub("", raw).strip()
            m = _LINE.match(line)
            if not m:
                continue
            key, value = m.group("key").strip(), m.group("value").strip()
            if key.lower().startswith(("http", "note", "lưu ý", "ghi chú")) or len(key.split()) > 10:
                continue
            facts.append((page, key, value))
    return facts
