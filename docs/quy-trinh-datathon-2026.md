# Quy trình tiền xử lý chuỗi thời gian DATATHON 2026

**Trạng thái:** Quy trình hiện hành, chưa phải kết quả thực nghiệm. Đăng đã chọn lại DATATHON 2026 cho phần chuỗi thời gian. [Dataset card](dataset-cards/datathon-2026-retail.md) ghi nguồn và audit sơ bộ; [ma trận yêu cầu](requirements-matrix.md) theo dõi toàn đồ án.

## 1. Bài toán và nguồn dữ liệu

- Dùng `sales.csv`, một dòng theo ngày; `Revenue` là mục tiêu chính, `COGS` là biến phụ sau khi xác minh định nghĩa và thời điểm sẵn có.
- Dữ liệu mô phỏng doanh nghiệp thương mại điện tử thời trang tại Việt Nam, không đại diện cho toàn thị trường thực tế. Bài toán: sau khi có số liệu ngày t, dự báo `Revenue` ngày t+1.
- Ghi nguồn [cuộc thi Kaggle](https://www.kaggle.com/competitions/datathon-2026-round-1), điều khoản sử dụng và cách tải. API chưa xác thực trả 401; đối chiếu bản chính thức với mirror khi có quyền truy cập. Không commit dữ liệu thô hoặc credential.

## 2. Audit và chia dữ liệu

1. Ghi nguồn và SHA-256 trên bytes file, parse `Date`, kiểm tra số hàng, ngày trùng/thiếu, kiểu số, NA, giá trị không hữu hạn/âm/0, đơn vị `Revenue`/`COGS` và quy tắc hoàn hàng. Không tự coi doanh thu 0 là thiếu.
2. Đề xuất split theo ngày **target**: train 04/07/2012–31/12/2020, validation 01/01/2021–31/12/2021, test nội bộ 01/01/2022–31/12/2022. Xác nhận bằng audit trước khi khóa; không shuffle. Test ẩn của cuộc thi không có nhãn đã xác minh để chấm đồ án.
3. Trong validation/test được dùng lịch sử trước ranh giới nếu sẵn có tại thời điểm dự báo. Fit scaler, chọn lag và siêu tham số trên train/validation; giữ test để đánh giá cuối.

## 3. EDA và kiểm định

- Trên train, vẽ time plot, phân phối, ACF/PACF với lag nêu rõ và rolling mean/std 7/30/90 ngày. Khảo sát mùa vụ tuần/năm trước khi chọn chu kỳ; nêu giới hạn dữ liệu mô phỏng khi bàn về Tết hay khuyến mãi.
- Áp dụng ADF, KPSS và Phillips–Perron cho chuỗi gốc và các biến đổi phù hợp: sai phân bậc 1/2, log và Box–Cox. Báo giả thuyết, p-value, điều kiện đầu vào và diễn giải; kiểm tra lại 0/âm trước phép log/Box–Cox.
- So sánh phân rã additive, multiplicative và STL với period chọn trên train; báo residual variance ratio và điều kiện giá trị dương. Các phân rã dùng toàn chuỗi chỉ phục vụ phân tích hồi cứu.

## 4. Điền khuyết hồi cứu

- Tạo mask MCAR 5% từ các giá trị `Revenue` vốn quan sát được, seed 42, riêng từng split; giữ missing tự nhiên. Dùng cùng mask cho forward fill, linear, polynomial bậc 2/3 và cubic spline.
- So sánh MAE/RMSE trên tập vị trí chung mà mọi phương pháp có dự đoán hữu hạn; báo coverage, số lỗi và quy tắc biên. Chọn phương pháp trên train/validation, đánh giá test sau khi khóa.
- Kiểm tra Ljung–Box của phần dư theo yêu cầu đề. Không nén các sai số MCAR rải rác thành chuỗi cách đều; thiết kế thêm các đoạn che liên tiếp để xem tự tương quan phần dư, báo độ dài/lag và giới hạn riêng so với thí nghiệm MCAR.
- Nội suy hồi cứu có thể dùng các điểm sau vị trí cần điền; không đưa dữ liệu tương lai đó vào pipeline dự báo.

## 5. Đặc trưng, dị thường và dự báo

- Mã hóa sin/cos ngày trong tuần/tháng; thử đặc trưng ngày lễ bằng `holidays` và rolling mean/std/min/max/skew 7/30/90 ngày. Dữ liệu mô phỏng không bảo đảm tác động ngày lễ là thực tế; xem đây là biến thực nghiệm.
- So sánh deseasonalized Z-score, Isolation Forest cửa sổ trượt và ngưỡng phần dư STL; báo tỷ lệ, biểu đồ, ngưỡng và mức chồng lấn. Không tự xóa điểm cực trị hay gán nguyên nhân nếu thiếu bằng chứng.
- Chọn lag từ PACF trên train; tạo ma trận lag, rolling, chu kỳ và đặc trưng phân rã. Phân rã làm feature dự báo phải tính chỉ bằng lịch sử tại từng mốc; nếu chưa làm được thì ghi thiếu, không dùng phân rã toàn tập.
- So sánh persistence và seasonal naive 7 ngày với Random Forest Regressor; báo MAE/RMSE, số mẫu và thời gian chạy trên cùng test. Chỉ dùng `COGS` hoặc biến khuyến mãi khi xác nhận đã biết tại thời điểm dự báo. Không dùng nhãn target đã điền nhân tạo để chấm.
- [Nâng cao] Thử Granger với biến phụ phù hợp, kiểm tra tính dừng/lag và trình bày giới hạn. Nội dung đề gắn nhãn nâng cao dù rubric vẫn nhắc mục này.

## 6. Hoàn thiện Book

Notebook gồm lý thuyết, công thức, code, bảng số và diễn giải; lưu kết quả số trong biến và in ra. Ghi môi trường, nguồn dữ liệu, cách tải/build trong README. Restart kernel, chạy từ đầu và build Book; kiểm tra các mục T1–T8 trước khi coi phần chuỗi thời gian hoàn tất.
