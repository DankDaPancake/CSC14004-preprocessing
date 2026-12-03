# Nhật ký quyết định triển khai chuỗi thời gian

- Ruling: giả thuyết mùa vụ 7 ngày và lịch ngày lễ Việt Nam được dùng làm đặc trưng thử nghiệm vì bối cảnh tập mô phỏng là bán lẻ Việt Nam; điều này không chứng minh thực tế có mùa vụ hay tác động ngày lễ.
- Ruling: phân rã STL/additive/multiplicative toàn train chỉ dùng mô tả hồi cứu; đặc trưng dự báo dùng trend rolling 7 ngày và mùa vụ theo phần dư các tuần quá khứ. Nếu chỉ dùng STL hai phía trên toàn tập thì thông tin tương lai sẽ lọt vào feature; phân rã nhân quả được chọn là một xấp xỉ khác STL, cần nêu rõ khi báo cáo.
- Ruling: chọn nhóm đặc trưng bằng MAE validation, khóa các quy tắc rồi refit RF trên train+validation trước test. Con số test là đánh giá trên một giai đoạn, không phải ước lượng ổn định qua nhiều năm; nếu tiếp tục điều chỉnh dựa trên test cần một tập đánh giá mới.
- Ruling: dùng một đoạn che liên tiếp cho Ljung–Box nhằm giữ thứ tự thời gian đều, báo riêng khỏi MCAR. Một đoạn và một lag không cho phép khẳng định tổng quát về tự tương quan.
- Ruling: Granger trên sai phân log train, hai hướng và bảy lag, hiệu chỉnh Holm cho 14 phép thử. Bài toán có thể vi phạm giả định và Revenue/COGS liên hệ nghiệp vụ; tín hiệu thống kê không chứng minh nhân quả.
- Ruling: dùng Jupyter Book 1.0.4.post1 để dựng cục bộ với các notebook time series; chưa cấu hình xuất bản Pages, nguồn dữ liệu tự động hoặc phần văn bản.
