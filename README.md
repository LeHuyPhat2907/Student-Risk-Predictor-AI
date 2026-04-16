# 🎓 AI Student Risk Predictor
**Phần mềm phân loại sinh viên có nguy cơ học kém dựa trên thuật toán Random Forest.**

---

## Giới thiệu đề tài
Dự án này tập trung vào việc ứng dụng Khai phá dữ liệu (Data Mining) và Học máy (Machine Learning) để nhận diện sớm những sinh viên có kết quả học tập không tốt. Hệ thống phân tích các yếu tố hành vi và học thuật để đưa ra cảnh báo sớm, giúp giảng viên và sinh viên có phương án điều chỉnh kịp thời.

## Chức năng chính
- **Dự đoán kết quả:** Phân loại sinh viên vào các nhóm A, B, C, D hoặc F.
- **Phân tích chỉ số:** Đánh giá mức độ ảnh hưởng của GPA, số buổi nghỉ và thời gian tự học.
- **Cảnh báo sớm:** Hiển thị thông báo đỏ cho sinh viên có nguy cơ cao (Hạng F, D).
- **Trực quan hóa:** Biểu đồ cột thể hiện tương quan giữa các thông số nhập vào.
- **Lời khuyên:** Đưa ra giải pháp cải thiện cụ thể dựa trên dữ liệu đầu vào.

## Công nghệ sử dụng
- **Ngôn ngữ:** Python 3.10+
- **Thư viện AI/Data:** - `Scikit-learn`: Xây dựng mô hình Random Forest.
  - `Pandas`: Xử lý và tiền xử lý tập dữ liệu.
  - `Joblib`: Đóng gói và triển khai mô hình.
- **Giao diện:** `Tkinter` (Custom Dark Mode UI).
- **Đồ họa:** `Matplotlib` tích hợp trong giao diện.

## Mô tả dữ liệu (Features)
Mô hình được huấn luyện dựa trên 5 đặc trưng quan trọng:
1. **GPA:** Điểm trung bình tích lũy hiện tại.
2. **Absences:** Số buổi nghỉ học trong học kỳ.
3. **StudyTimeWeekly:** Thời gian tự học mỗi tuần.
4. **ParentalSupport:** Mức độ hỗ trợ từ gia đình (Scale 1-4).
5. **Feature Engineering:** `AbsenceRate` (Tỷ lệ nghỉ) và `StudyEffect` (Hiệu suất học tập).

## Hướng dẫn cài đặt

1. Cài đặt thư viện: `pip install pandas joblib matplotlib scikit-learn`
2. Chạy ứng dụng: `python app.py`