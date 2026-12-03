# Ma trận yêu cầu đồ án tiền xử lý

Nguồn gồm [đề chính thức](https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/preprocessing/) và [tài liệu mở rộng](https://docs.google.com/document/d/1kXr9a2SU-k6KZpadMyYXARtwwZBpyFEZUT_RGV3w5MU/edit?usp=sharing). Bảng dưới đây nối các mục yêu cầu với bằng chứng hiện có hoặc đầu ra cần kiểm chứng.

Phần chuỗi thời gian có [bằng chứng T1–T9](review-timeseries.md). Các fold lịch sử 2018–2020 mang tính thăm dò và test 2022 đã được xem. Helper tải Kaggle đã được kiểm thử bằng tài khoản có quyền. Phần văn bản có các chương cho X1–X8 bên dưới. Book đã xuất bản và kiểm tra công khai. [GitHub Pages](https://dankdapancake.github.io/CSC14004-preprocessing/)

| ID | Yêu cầu và mức độ | Vị trí dự kiến | Bằng chứng nghiệm thu |
|---|---|---|---|
| G1 | Đề: chọn chuỗi thời gian và văn bản, toàn bộ dùng Python | README, book | Nêu phạm vi, môi trường và phiên bản |
| G2 | Đề: một repo chứa code và nguồn Book, nộp một URL Pages | README, book | Build sạch từ đầu, Pages công khai, link ổn định |
| G3 | Đề: tên, MSSV, dữ liệu, hướng dẫn cài/build, link nguồn | README | README có họ tên, MSSV, nguồn và hướng dẫn build |
| G4 | Đề: dữ liệu thô ngoài repo; notebook hoặc helper tải/chuẩn bị | [Kaggle](../src/data_access.py), [UIT-ViSFD](../src/text_preprocessing.py) | Tải và kiểm chứng checksum; gitignore loại dữ liệu thô |
| G5 | Đề: từng kỹ thuật có lý thuyết, công thức nếu có, code, nhận xét; số liệu lưu biến và in ra | Các notebook trong Book và [báo cáo tổng hợp](../book/05_report.md) | Các ô và kết quả chạy được từ kernel sạch |
| T1 | Đề: chuỗi ≥2 năm, ngày hoặc giờ | 03_time_series_preprocessing.ipynb | Dataset card, độ phủ, tần suất |
| T2 | Đề: EDA time plot, ACF/PACF, rolling 7/30/90 ngày | Notebook chuỗi | Đồ thị, lag và nhận xét |
| T3 | Đề: che 5% MCAR; ffill, linear, polynomial bậc 2/3, cubic spline | Notebook chuỗi, module xử lý | Cùng mask, MAE/RMSE, coverage, Ljung–Box và diễn giải |
| T4 | Đề: ADF, KPSS, Phillips–Perron trước/sau differencing 1/2, log, Box–Cox khi thích hợp | Notebook chuỗi | p-value, điều kiện áp dụng, kết luận |
| T5 | Đề: additive, multiplicative, STL | Notebook chuỗi | Chu kỳ, biểu đồ thành phần, residual variance ratio |
| T6 | Đề: sin/cos ngày tuần và tháng, ngày lễ; rolling mean/std/min/max/skew | Notebook chuỗi, module đặc trưng | Định nghĩa và ma trận đặc trưng |
| T7 | Đề: deseasonalized Z-score, Isolation Forest cửa sổ, 1D Autoencoder hoặc ngưỡng phần dư STL | Notebook chuỗi | Tỷ lệ/điểm phát hiện, biểu đồ, nhận xét |
| T8 | Đề: lag chọn bằng PACF, rolling, thời gian và thành phần phân rã; Random Forest dự báo t+1 | Notebook chuỗi | MAE/RMSE holdout theo thời gian; tránh rò rỉ |
| T9 | Đề: **nâng cao** Granger causality cho dữ liệu đa biến | Notebook chuỗi | Ma trận kiểm định, đồ thị có hướng; rubric cũng nhắc mục này |
| X1 | Đề: ≥10.000 văn bản, ≥2 nhãn | [Dữ liệu và bài toán](../book/04_text_preprocessing.md) | Nguồn tại revision cố định, bảng số mẫu theo split và nhãn |
| X2 | Đề: độ dài theo lớp, Mann–Whitney, top 50 và word cloud theo lớp, TTR, Zipf | [Khảo sát văn bản](../book/04_text_preprocessing.md) | Số từ và số ký tự trên văn bản gốc, kiểm định theo cặp, top 50 và word cloud mỗi lớp |
| X3 | Đề: lowercase, HTML, URL, mention, hashtag, ký tự/số có điều kiện, khoảng trắng | [Làm sạch](../book/04_text_preprocessing.md) | Vốn từ, bách phân vị độ dài, macro-F1 dev khi giữ hoặc bỏ số |
| X4 | Đề: word, sentence, character, BPE | [Tách đơn vị trên dev](../book/04_text_preprocessing.md), [OOV test](../book/04b_text_representations.md) | Vốn từ train, OOV và độ dài token trung bình |
| X5 | Đề: so sánh có/không stopword | [Stopword](../book/04_text_preprocessing.md) | Vốn từ, MI trung bình, Naive Bayes |
| X6 | Đề: Porter, Snowball, WordNet | [Chuẩn hóa hình thái](../book/04b_text_representations.md) | Collision rate, tỷ lệ mất kiểu từ, Logistic Regression 5-fold CV |
| X7 | Đề: BoW, TF-IDF n-gram 1/2/3, Word2Vec | [Biểu diễn và đánh giá](../book/04b_text_representations.md) | Chiều, sparsity, cosine cùng/khác lớp, t-SNE 2D, silhouette, macro-F1 dev/test |
| X8 | Đề: **nâng cao** Sentence Transformer | [Sentence Transformer](../book/04c_sentence_transformer.md) | So sánh K-Means silhouette và Linear SVM với TF-IDF trên cùng mẫu train/dev |
| E1 | Tài liệu mở rộng: module tái sử dụng theo giao diện fit/transform và nghiên cứu ablation | src/, notebook | Pipeline và so sánh có kiểm soát; LightGBM là mở rộng, không thay yêu cầu đề |

Điểm cần lưu ý: nội dung đề gắn nhãn nâng cao cho T9 và X8 nhưng rubric vẫn nêu tên hai mục; ưu tiên hoàn tất phần bắt buộc rồi theo dõi hai mục này. Phân loại nâng cao dựa trên nhãn trong nội dung đề, không tự suy diễn điểm cụ thể.

TA đã xác nhận danh sách thư viện có tính bắt buộc. Các import trực tiếp trong mã phân tích đã chuyển sang NLTK để tách token, NumPy để tự cài Word2Vec, Sentence Transformers với PyTorch CPU và NumPy cùng statsmodels cho Phillips–Perron. `holidays` và `tokenizers` được nêu đích danh ở các hạng mục dùng chúng. Các phụ thuộc bắc cầu và gói build Book được ghi trong manifest. [Kế hoạch cập nhật thư viện](superpowers/plans/2026-12-02-library-compliance.md)
