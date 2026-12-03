# Kế hoạch sửa đồ án sau review Gemini

> Thực hiện tuần tự và kiểm chứng từng nhóm thay đổi. Đối chiếu [ma trận yêu cầu](../../requirements-matrix.md) với nội dung Book.

## 1. Sửa nội suy và luồng tải dữ liệu

- [x] Tách đa thức cục bộ bậc 2 và 3 khỏi cubic spline trong `src/imputation.py`. Dùng ít nhất một quan sát ở mỗi phía, tổng đúng bậc cộng một điểm. Không lấp ngoài miền quan sát. Thêm kiểm thử trên chuỗi phi tuyến và chạy lại cùng mask, seed, split.
- [x] Dọn thư mục tải Kaggle khi thành công hoặc lỗi. Thêm kiểm thử file phụ, lỗi CLI và sai checksum. Xóa khai báo phụ thuộc trùng.
- [x] Ghim SHA-256 của UIT-ViSFD và cache bản CSV đã xác minh. Giữ khả năng truyền file riêng vào loader. Kiểm tra tải lỗi, sai hash và dùng lại cache.
- [x] Bổ sung kiểm thử OOV, BPE và hành vi trước/sau fit của Word2Vec.

## 2. Củng cố phân tích và làm sạch đầu ra

- [x] Giải thích nội suy cục bộ và cách chấm trên giao vị trí hợp lệ. Cập nhật Zipf với hệ số dốc và R² mô tả trên thang log–log. Giải thích tokenization NLTK và khoảng trắng hội tụ sau làm sạch.
- [x] Gán biến cho các bảng và điểm số văn bản được review chỉ ra. Thêm công thức nội suy và Granger, baseline validation, bảng dị thường đồng thuận và ma trận Granger. Giữ split và ghi tính chất hồi cứu.
- [ ] Rà các công thức còn lại theo đề. Đánh giá quy tắc xử lý dấu gạch dưới, mở rộng ablation stopword và xác minh ONNX trên kiến trúc CPU khác. Nếu thay đổi pipeline văn bản, báo phiên bản thí nghiệm mới là hồi cứu vì test đã được xem.
- [x] Dọn cảnh báo kỹ thuật hiển thị đường dẫn máy. Giữ diễn giải biên p-value của KPSS. Kiểm tra HTML và tài nguyên cục bộ trước xuất bản.

## 3. Báo cáo tổng hợp và xác minh

- [x] Thêm chương thảo luận sau các chương thực nghiệm. So sánh theo cùng giao thức, giải thích kết quả, nêu giới hạn, và cập nhật README, ma trận, protocol, sơ đồ.
- [x] Chạy 25 unit test, `pip check` và build Book đầy đủ. Xác minh cả 8 notebook đã thực thi, chương tổng hợp có mặt, HTML không chứa đường dẫn môi trường máy và không thiếu tài nguyên tương đối.

## 4. Bàn giao

- [ ] Kiểm tra build trong bản sao không có CSV DATATHON với phiên xác thực Kaggle hợp lệ.
- [ ] Chốt họ tên, MSSV và repo cá nhân. Chuẩn bị GitHub Pages và kiểm tra URL công khai sau khi có thông tin xuất bản. Phần thay thư viện theo quy định TA được theo dõi trong [kế hoạch tuân thủ](2026-12-02-library-compliance.md).
