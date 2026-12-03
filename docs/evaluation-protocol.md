# Protocol đánh giá DATATHON 2026 và UIT-ViSFD

Phần DATATHON dùng `sales.csv` do Đăng cung cấp và đã đối chiếu với bản tải qua Kaggle. SHA-256 được ghi trong dataset card. Dữ liệu mô phỏng và đơn vị tiền tệ chưa xác minh. [Dataset card DATATHON](dataset-cards/datathon-2026-retail.md)

## Chia dữ liệu và dự báo

Chia theo ngày của target, không shuffle: train 04/07/2012–31/12/2020 (3.103 ngày), validation 2021 (365 ngày), test nội bộ 2022 (365 ngày). Con số trước khi tạo lag và lọc mẫu. Dữ liệu test ẩn cuộc thi không dùng để chấm đồ án.

Sau khi quan sát số liệu ngày t, dự báo Revenue ngày t+1. Chỉ dùng thông tin đã sẵn có đến t; kiểm tra thời điểm công bố trước khi dùng COGS hoặc các bảng phụ. Mẫu đầu validation/test được dùng lịch sử từ tập trước, nhưng không fit tham số trên tập đó. Scaler, chọn lag và phép biến đổi được fit trên train; chọn cấu hình trên validation, đánh giá test sau khi khóa. Giá trị target thiếu tự nhiên không dùng làm nhãn chấm điểm.

Thí nghiệm RF hiện tại chọn giữa tập lag và tập đặc trưng đầy đủ bằng MAE validation; sau khi chọn, fit lại RF trên train+validation trước khi tính test. Lag và các quy tắc đặc trưng được xác định từ train, không điều chỉnh theo test. Đặc trưng phân rã nhân quả dùng xu hướng rolling 7 ngày và mùa vụ các tuần trước, không phải STL hai phía. Mỗi dự báo test là one-step rolling origin: quan sát thực tế các ngày test đã qua được dùng khi có sẵn.

So sánh persistence `ŷ(t+1)=y(t)` và seasonal naive 7 ngày `ŷ(t+1)=y(t-6)` với Random Forest trên cùng mẫu hợp lệ. Báo MAE, RMSE, số mẫu, thời gian chạy và đồ thị dự báo/thực tế. Rolling không centered; phân rã dùng làm feature chỉ được dùng lịch sử tính đến t.

## Điền khuyết hồi cứu

Seed 42; trong mỗi split lấy ngẫu nhiên không hoàn lại 5% vị trí Revenue vốn quan sát được, lưu mask và ground truth. Dùng cùng mask cho forward fill, linear, polynomial bậc 2/3 và cubic spline; giữ NA tự nhiên. Báo coverage, số điểm lỗi và MAE/RMSE trên giao các vị trí có dự đoán hữu hạn của mọi phương pháp. Chọn cấu hình trên train/validation, chấm test sau khi khóa.

Phân tích độ nhạy bổ sung dùng seed 0–9 trên train và validation; không chọn lại dựa trên test 2022 đã xem. Nếu không có vị trí chấm chung, hàm đánh giá báo lỗi thay vì trả metric rỗng. Thí nghiệm Ljung–Box bổ sung dùng 10 đoạn 30 ngày trong train, lag 5, seed 0–9; các đoạn có thể chồng lấp.

Ba fold dự báo lịch sử 2018, 2019, 2020 fit trên các năm trước từng fold, chọn lại PACF trên train fold và so sánh cùng tập điểm. Cấu hình RF đã chọn trước đó qua validation 2021, còn các fold thuộc train ban đầu; đây là đánh giá thăm dò chứ không phải test mù độc lập. Test 2022 đã công bố không dùng làm bằng chứng mù mới.

Nội suy hồi cứu được dùng điểm tương lai trong cùng split; không dùng giá trị sau ranh giới split hoặc đưa kết quả này vào dự báo. Ljung–Box không áp dụng lên chuỗi sai số MCAR đã nén vì các điểm không cách đều. Thử thêm các đoạn che liên tiếp để phân tích phần dư theo thứ tự thời gian, báo riêng khỏi kết quả MCAR; ghi lag, số đoạn và giới hạn phép kiểm định.

## Kiểm định và biến đổi

Kiểm định ADF, KPSS, Phillips–Perron và trình bày giả thuyết cùng p-value; ngưỡng tham khảo 0,05, kết hợp đồ thị và hạn chế của kiểm định. Differencing bậc 1/2, log và Box–Cox được so sánh theo điều kiện đầu vào; không ép kết quả đạt ngưỡng. Đặc trưng ngày lễ và các biến nghiệp vụ phải có định nghĩa rõ và sẵn có trước khi dự báo.

## Văn bản UIT-ViSFD

UIT-ViSFD dùng split gốc gồm train 7.786, dev 1.112 và test 2.224. Nhãn là điểm sao từ 1 đến 5. Fit mô hình và bộ từ vựng trên train hoặc từng training fold của kiểm định chéo. Chọn cấu hình theo macro-F1 trên dev. Test đã được đánh giá, gồm kết quả trên split gốc và tập con loại bình luận trùng train hoặc dev. Các phép chạy lại sau review mang tính hồi cứu. [Dataset card UIT-ViSFD](dataset-cards/uit-visfd.md)
