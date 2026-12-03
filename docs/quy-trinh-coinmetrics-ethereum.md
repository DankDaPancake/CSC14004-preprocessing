# Quy trình tiền xử lý chuỗi thời gian Coin Metrics Ethereum

**Trạng thái tham khảo:** Quy trình này dành cho lựa chọn Coin Metrics trước đây. Quy trình hiện hành là [DATATHON 2026](quy-trinh-datathon-2026.md). Phạm vi chỉ gồm phần chuỗi thời gian; phần văn bản triển khai riêng.

**Mục tiêu:** phân tích và so sánh các kỹ thuật tiền xử lý trên số giao dịch Ethereum theo ngày, sau đó đo tác động của đặc trưng tới dự báo một ngày tiếp theo.

**Nguồn:** [Coin Metrics Community](https://github.com/coinmetrics/data), [định nghĩa TxCnt](https://docs.coinmetrics.io/network-data/network-data-overview/transactions/transactions), [đề đồ án](https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/preprocessing/). [Dataset card Coin Metrics](dataset-cards/coinmetrics-ethereum.md).

## 1. Xác định bài toán và dữ liệu

- Đơn vị quan sát: một ngày UTC; mục tiêu `TxCnt` là số giao dịch được ghi nhận trong ngày. Đây là hoạt động blockchain, không phải số khách hàng hoặc doanh thu thanh toán.
- Câu hỏi dự báo: sau khi số liệu ngày `t` **đã được công bố**, dự báo `TxCnt` ngày `t+1`. Ghi thời điểm ra dự báo thực tế và độ trễ công bố; không giả sử dữ liệu được phát hành đúng lúc kết thúc ngày UTC. Dữ liệu lịch sử có thể được hiệu chỉnh, nên đánh giá trên snapshot đã tải chỉ là mô phỏng hồi cứu, chưa chứng minh kết quả point-in-time.
- Biến phụ để khảo sát: `AdrActCnt`, `FeeTotNtv`, `PriceUSD`. Chỉ sử dụng biến có đủ dữ liệu, định nghĩa rõ và sẵn có khi dự báo; không coi quan hệ thống kê là nhân quả.
- Nguồn dữ liệu theo giấy phép CC BY-NC 4.0; ghi nguồn và điều khoản trong README. Lưu dữ liệu tải ngoài Git, giữ quy trình tải và version trong repo.

**Đầu ra:** dataset card cập nhật mục tiêu, nguồn, định nghĩa và các giới hạn.

## 2. Cố định nguồn và kiểm tra chất lượng

1. Lấy commit SHA của repository nguồn, tải `csv/eth.csv` theo SHA thay vì nhánh thay đổi; ghi URL cố định, thời điểm tải và SHA-256 của **bytes gốc**. Lưu file vào `data/raw/`, không commit dữ liệu.
2. Parse `time` và `TxCnt`; báo cáo số dòng, thời gian đầu/cuối, tần suất, ngày trùng, ngày thiếu trên lịch ngày, ô rỗng, giá trị không hữu hạn, âm và 0. Làm tương tự cho biến phụ dự kiến.
3. Khảo sát 8 giá trị 0 đã thấy ở bản kiểm tra sơ bộ: ghi ngày và bối cảnh; đối chiếu nguồn khi có thể. Giữ 0 là giá trị quan sát cho đến khi có bằng chứng cụ thể cho cách xử lý khác; không tự chuyển thành NA.
4. Ghi nhận data revision, mốc bắt đầu của mỗi biến và điều kiện dùng cho dự báo. CSV được cập nhật nên số ngày và số 0 cần tính lại trên snapshot cố định.

**Nghiệm thu:** file tái tải có cùng hash; bảng chất lượng và quy tắc xử lý ngày thiếu/trùng rõ ràng. Không tạo kết luận về xu hướng trước EDA.

## 3. Chia dữ liệu trước khi chọn phương pháp

Đề xuất áp dụng sau khi audit xác nhận độ phủ:

| Tập | Ngày của target | Vai trò |
|---|---|---|
| Train | 30/07/2015–31/12/2022 | EDA để thiết kế pipeline, fit tham số, chọn lag sơ bộ |
| Validation | 01/01/2023–31/12/2023 | Chọn phương pháp điền khuyết và cấu hình dự báo |
| Test | 01/01/2024–31/12/2024 | Đánh giá một lần sau khi khóa lựa chọn |

Dữ liệu sau năm 2024 để ngoài đánh giá chính. Không shuffle; chia theo ngày **target**, không theo ngày tạo feature. Với dự báo tại ngày đầu validation/test, được dùng lịch sử trước ranh giới nếu đã sẵn có, nhưng không dùng nhãn tương lai. Khóa version, mốc thời gian, seed `42`, tập feature và metric trước khi đánh giá test.

## 4. EDA trên train

1. Vẽ `TxCnt` theo thời gian; mô tả phân phối, median, quantile và các giai đoạn biến động. Ghi rõ giai đoạn đầu mạng và các điểm 0 khi diễn giải.
2. Vẽ ACF/PACF với lag tối đa được ghi rõ theo ví dụ đề `min(10 log10(n), n/5)`, làm tròn xuống và tôn trọng giới hạn thư viện. Nếu có thiếu, chọn đoạn liên tục phù hợp hoặc ghi phương án xử lý, không lấp âm thầm.
3. Tính rolling mean/std 7, 30 và 90 ngày, nhận xét thay đổi mức và phương sai. Khảo sát thêm khả năng mùa vụ tuần/năm; chọn period trên train thay vì giả định sẵn.
4. Lập bảng chất lượng, biểu đồ và phần nhận xét trong `book/03_time_series_preprocessing.ipynb`.

**Nghiệm thu:** mỗi hình có trục, đơn vị, phạm vi thời gian và nhận xét; không dùng test để chọn pipeline.

## 5. Điền khuyết hồi cứu có kiểm soát

1. Trên các giá trị vốn quan sát được, tạo mask MCAR 5% với seed cố định; giữ nguyên missing tự nhiên và lưu vị trí/ground truth. Tạo mask riêng theo train, validation và test; cùng mask cho mọi phương pháp.
2. So sánh forward fill, linear, polynomial bậc 2 và 3, cubic spline. Ghi điều kiện đủ điểm, quy tắc biên, lỗi không hội tụ và số điểm không điền được.
3. Tính MAE/RMSE tại các điểm bị che mà **tất cả** phương pháp dự đoán hữu hạn; báo thêm coverage của từng phương pháp và kích thước tập chấm chung. Chọn cấu hình trên train/validation; chỉ chấm test khi đã khóa.
4. Ljung–Box: kiểm tra tự tương quan của phần dư sau điền khuyết theo yêu cầu đề. Sai số tại các điểm MCAR rải rác không tạo thành chuỗi cách đều nếu nén lại; không áp dụng kiểm định lên chuỗi nén đó. Thiết kế thêm thí nghiệm các đoạn che liên tiếp có vị trí đã biết để đánh giá phần dư theo thứ tự thời gian, trình bày riêng với kết quả MCAR; nêu rõ số đoạn/độ dài/lag và giới hạn phép kiểm định. Nếu không đủ quan sát, báo không đủ dữ liệu thay vì kết luận không có tự tương quan.

Đây là **nội suy hồi cứu**: linear/polynomial/spline có thể dùng điểm phía sau trong cùng tập đang phân tích. Không mang kết quả đó vào pipeline dự báo thời gian thực.

## 6. Kiểm định tính dừng và phân rã

- Chạy ADF, KPSS và Phillips–Perron trên chuỗi gốc; nêu giả thuyết, cấu hình, p-value và hạn chế. Dữ liệu thiếu/không hữu hạn phải được xử lý minh bạch trước kiểm định.
- Thử sai phân bậc 1 và 2; log và Box–Cox chỉ khi điều kiện đầu vào thỏa. Với 0, có thể khảo sát `log1p` và ghi rõ khác log gốc; không tự coi `log1p` là Box–Cox. Kiểm định lại từng chuỗi biến đổi và so sánh cả đồ thị, tránh kết luận chỉ từ một p-value.
- Phân rã additive, multiplicative và STL với period chọn trên train. Multiplicative yêu cầu giá trị dương: báo rõ nếu 0 làm phép phân rã không hợp lệ; nếu dùng dịch chuyển dương, giải thích và chạy thêm phân tích độ nhạy.
- Báo residual variance ratio và nêu công thức/mẫu tính; so sánh trên cùng phạm vi hợp lệ. Các biến đổi hay phân rã toàn chuỗi chỉ phục vụ **phân tích hồi cứu**.

## 7. Tạo đặc trưng và phát hiện dị thường

- Mã hóa ngày trong tuần, tháng bằng sin/cos; tạo rolling mean/std/min/max/skew với cửa sổ 7/30/90 ngày. Căn tất cả về thông tin sẵn có tại thời điểm dự báo.
- Đề yêu cầu đặc trưng ngày lễ bằng `holidays`: thử một bộ lịch quốc gia được nêu rõ như Mỹ như một **biến thực nghiệm**, so sánh với không có biến lễ; Ethereum hoạt động toàn cầu nên không giả định lịch này đại diện cho toàn mạng. Giải thích giới hạn.
- So sánh Z-score trên chuỗi đã bỏ mùa vụ, Isolation Forest trên cửa sổ trượt và STL residual thresholding (phương án thay Autoencoder 1D). Ghi ngưỡng, số/tỷ lệ điểm bị đánh dấu và mức chồng lấn; vẽ thời gian và khảo sát bối cảnh. Không gọi mọi điểm phát hiện là gian lận và không tự xóa điểm cực trị.
- Phân biệt phát hiện dị thường hồi cứu và trực tuyến; nếu dùng kết quả dị thường làm feature dự báo thì toàn bộ tính toán phải chỉ dùng lịch sử.

## 8. Dự báo t+1 và đánh giá tác động

1. Chọn lag `p` từ PACF trên train; tạo lag, rolling, chu kỳ và đặc trưng phân rã. Feature phân rã phải tính tại từng mốc chỉ từ dữ liệu quá khứ; nếu chưa triển khai được, ghi là chưa hoàn tất yêu cầu ma trận đặc trưng, không dùng phân rã toàn tập làm proxy.
2. Baseline persistence `ŷ(t+1)=y(t)` và seasonal naive `ŷ(t+1)=y(t-6)` cho mùa vụ 7 ngày. Chỉ dùng quan sát đã công bố và target thực sự có giá trị.
3. Huấn luyện Random Forest Regressor: so sánh cùng split/metric giữa nhóm lag cơ bản và nhóm bổ sung rolling/chu kỳ/phân rã hợp lệ; chọn tham số trên validation, sau đó khóa và đánh giá test.
4. Báo MAE, RMSE, số mẫu chấm được và thời gian chạy, kèm dự báo/thực tế theo thời gian. Không dùng target bị điền nhân tạo làm nhãn ground truth.
5. [Nâng cao] Nếu biến phụ đủ dữ liệu, thử Granger causality sau khi xem xét tính dừng, lag và giả định; báo p-value/ma trận và giới hạn. Nội dung đề gắn nhãn nâng cao nhưng rubric vẫn nêu mục này.

## 9. Tích hợp Book và tiêu chí hoàn thành

- Notebook trình bày câu hỏi, lý thuyết/công thức, mã, bảng số và diễn giải. Các giá trị số được lưu biến và in ra theo yêu cầu đề.
- Tài liệu hóa môi trường Python, commit nguồn, cách tải dữ liệu, cách chạy và build. Không lưu token hoặc dữ liệu thô trong repo.
- Restart kernel, thực thi notebook từ đầu, build Book và kiểm tra kết quả. Chỉ coi phần chuỗi thời gian hoàn tất khi các mục T1–T8 trong [ma trận](requirements-matrix.md) có bằng chứng; T9 theo dõi riêng.
- Mọi kết quả hiện còn để trống cho đến khi thực nghiệm thật; không giả định rằng phương pháp phức tạp sẽ tốt hơn baseline.
