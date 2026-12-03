# 3. Tổng hợp kết quả và giới hạn

Đồ án khảo sát tác động của tiền xử lý lên hai bài toán. DATATHON dự báo doanh thu ngày tiếp theo. UIT-ViSFD dự báo mức sao từ nội dung bình luận. Mỗi phần dùng thước đo phù hợp với đích dự báo và cách chia dữ liệu riêng.

## Chuỗi thời gian DATATHON

Ở mask validation seed 42, nội suy tuyến tính có MAE thấp nhất, khoảng 501.822. Đa thức cục bộ bậc 2 có RMSE thấp nhất, khoảng 691.280. Thứ hạng khác nhau là lý do cần báo cả hai thước đo và xem thêm kết quả nhiều seed. Bảng validation chỉ có 18 điểm bị che ở seed này.

Thí nghiệm điền khuyết dùng cùng mask cho các phương pháp và tính sai số trên giao các vị trí có dự đoán. Coverage là tỷ lệ vị trí bị che được điền bằng giá trị hữu hạn. Giá trị thấp có thể do thiếu mốc ở biên. MAE thể hiện sai số tuyệt đối trung bình, còn RMSE nhạy hơn với các sai số lớn. Các mask nhiều seed và đoạn che liên tiếp trả lời hai câu hỏi khác nhau. Một phương pháp có thể xử lý tốt ngày thiếu rời rạc nhưng kém khi khoảng trống dài làm mất các mốc gần. Xem [điền khuyết và tính dừng](03b_imputation_stationarity.ipynb).

Phân rã additive, multiplicative và STL đưa ra các giả định khác nhau về sự thay đổi biên độ theo mức doanh thu. Tỷ lệ phương sai phần dư đo lượng biến động còn lại sau khi tách thành phần. STL robust có thể giữ các điểm đột biến trong phần dư, nên tỷ lệ này không tự quyết định phương pháp nào phù hợp hơn. Ba bộ phát hiện dị thường có thể đồng thuận ở một số ngày. Với dữ liệu mô phỏng, cần nguồn thông tin bổ sung để gán nguyên nhân cho từng ngày. Xem [phân rã và dị thường](03c_decomposition_forecasting.ipynb).

Bảng dự báo so sánh Random Forest với hai baseline dùng giá trị ngày trước và ngày cùng thứ tuần trước. Các cấu hình của Random Forest được chọn theo validation 2021. Test 2022 đã được xem và các fold lịch sử từng thuộc giai đoạn phát triển. Các lần chạy sau review mang tính hồi cứu. Kiểm định Granger đánh giá thông tin dự báo theo mô hình, hướng và độ trễ đang xét. Kết quả không xác lập quan hệ nhân quả nghiệp vụ. Xem [các fold lịch sử](03e_historical_robustness.ipynb) và [khảo sát Granger](03d_granger_exploratory.ipynb).

| Phương pháp dự báo | MAE validation 2021 | MAE test 2022 |
|---|---:|---:|
| Persistence | 649.254 | 724.146 |
| Seasonal naive 7 ngày | 1.167.711 | 1.339.897 |
| Random Forest với toàn bộ đặc trưng | 563.246 | 624.692 |

Random Forest cải thiện MAE so với hai baseline trong các giai đoạn đã đánh giá. Sai số vẫn tăng từ 2021 sang 2022 và đơn vị doanh thu chưa được xác minh. Kết quả chỉ mô tả các giai đoạn trên dữ liệu mô phỏng của bài tập.

## Văn bản UIT-ViSFD

Thử bỏ stopword thay đổi vốn từ và điểm phân loại ở mức nhỏ với danh sách hiện tại. Từ phổ biến vẫn có thể mang thông tin trong ngữ cảnh, đặc biệt khi xuất hiện cùng phủ định. Porter, Snowball và WordNet có thể gộp cả các mã điện thoại khác nhau. Kết quả kiểm định chéo gần nhau cho thấy chưa có bằng chứng rõ để dùng các công cụ hình thái tiếng Anh làm bước xử lý mặc định cho tập tiếng Việt này. Xem [khảo sát văn bản](04_text_preprocessing.md) và [chuẩn hóa hình thái](04b_text_representations.md).

BoW được chọn theo macro-F1 trên dev trong nhóm dùng chung tokenizer NLTK. Một cách giải thích có thể kiểm tra thêm là số lần xuất hiện của các từ đánh giá trực tiếp hữu ích cho bài toán mức sao. Word2Vec tự cài bằng NumPy học theo ngữ cảnh trên train. Vector văn bản lấy trung bình theo token nên có thể làm loãng tín hiệu ngắn như phủ định. Xem [đánh giá các biểu diễn](04b_text_representations.md).

BoW đạt macro-F1 dev 0,441. Đánh giá hồi cứu sau khi thay tokenizer cho macro-F1 0,394 và accuracy 55,6% trên 2.224 bình luận test gốc. Tập con loại trùng train/dev có 2.217 bình luận và macro-F1 cũng làm tròn thành 0,394. Phép loại trùng dựa trên chuỗi làm sạch nên vẫn có thể còn bình luận gần giống. Lớp 2 sao có F1 thấp nhất, do đó accuracy tổng hợp dễ che khuất lỗi ở mức sao ít mẫu.

Sentence Transformer và TF-IDF được so sánh trên cùng mẫu train/dev. Silhouette dựa trên cụm K-Means đo cấu trúc cụm không giám sát. Macro-F1 đo khả năng dự đoán nhãn sao. Một embedding có thể tạo cụm theo chủ đề như pin, màn hình hay trải nghiệm mua hàng mà không tạo cụm theo mức sao. Đây là cách giải thích khả dĩ cho việc hai phép đo có thể ưu tiên hai biểu diễn khác nhau. Xem [thí nghiệm Sentence Transformer](04c_sentence_transformer.md).

| Biểu diễn trên cùng mẫu dev | Silhouette K-Means | Macro-F1 Linear SVM |
|---|---:|---:|
| TF-IDF với NLTK | 0,0059 | 0,4175 |
| Sentence Transformer trên PyTorch CPU | 0,0464 | 0,3779 |
