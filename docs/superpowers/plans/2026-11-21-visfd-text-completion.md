# Kế hoạch hoàn thiện phần văn bản UIT-ViSFD

> Thực thi từng mục theo hướng dẫn executing-plans. Đánh dấu khi đã kiểm chứng đầu ra.

**Mục tiêu:** Hoàn thành các thí nghiệm X1–X7, đánh giá một lần trên test và bổ sung X8 nâng cao sau phần bắt buộc.

**Phạm vi:** Bám [ma trận yêu cầu](../../requirements-matrix.md). Giữ bài toán dự báo 1–5 sao từ nội dung bình luận, revision dữ liệu cố định và split gốc. Dùng Python 3.12, Jupyter Book và scikit-learn. Cố định phiên bản thư viện mới sau khi kiểm tra tương thích.

**Tổ chức:** Giữ khảo sát và xử lý cơ bản trong `book/04_text_preprocessing.md`. Thêm `book/04b_text_representations.md` cho X6–X7 và đánh giá cuối. Đưa hàm dùng chung vào `src/text_preprocessing.py` hoặc `src/text_representations.py`, rồi nối chương vào `book/_toc.yml`. Ghi trạng thái trong ma trận yêu cầu và cập nhật cách build trong README.

## 1. Khóa quy trình đánh giá và rà lại X1–X5

- [x] Ghi rõ nguồn, revision, kích thước theo split, số mẫu từng nhãn và ý nghĩa điểm sao. Đo số bình luận trùng giữa split bằng khóa văn bản đã chuẩn hóa. Nếu có trùng với train, báo cả kết quả theo split gốc và theo tập con test loại trùng. Không dùng nhãn test để chọn cấu hình.
- [x] Dùng chung các bước làm sạch trong module và Book. Tách URL và mention thành hai bước đo, kiểm tra phương án giữ hoặc bỏ số trên dev. Dùng ví dụ tự tạo để minh họa xử lý HTML, dấu tiếng Việt, hashtag, phủ định và chuỗi rỗng.
- [x] Rà soát top 50, TTR, Zipf, phân phối độ dài và phần diễn giải Mann–Whitney. Thêm tokenizer từ tiếng Việt và giữ tách theo khoảng trắng làm đối chứng. Đối chiếu độ dài và OOV trên dev với câu, ký tự và BPE. Chốt danh sách stopword trước khi đánh giá test.

## 2. Stemming và lemmatization (X6)

- [x] So sánh giữ nguyên, Porter, Snowball English và WordNet. Ghi rõ ba công cụ xử lý hình thái tiếng Anh. Báo tỷ lệ token thay đổi và tỷ lệ mất kiểu từ `1 - V_sau / V_trước`, kèm ví dụ các dạng gộp.
- [x] Dùng cùng năm fold phân tầng trên train và cùng cấu hình Logistic Regression. Đưa vectorizer vào pipeline để fit lại trong mỗi fold. In trung bình và độ lệch chuẩn macro-F1. Kiểm tra thao tác WordNet và cách chuẩn bị corpus khi build sạch.

## 3. Biểu diễn và đánh giá trên dev (X7)

- [x] So sánh BoW, TF-IDF unigram, bigram và trigram, cùng Word2Vec trung bình vector token. Fit tất cả trên train. Ghi tham số, seed, số chiều, sparsity và tỷ lệ tài liệu có vector rỗng.
- [x] Dùng cùng cặp văn bản lấy mẫu cố định để đo cosine cùng lớp và khác lớp. Báo số cặp và cách xử lý vector rỗng. Dùng cùng mẫu phân tầng trên dev để vẽ t-SNE 2D. Tính silhouette theo nhãn sao trong không gian biểu diễn gốc và ghi rõ metric.
- [x] So sánh mô hình phân loại theo macro-F1 dev với baseline dự báo lớp phổ biến. Chốt cấu hình cuối theo macro-F1 dev trước khi chạy test.

## 4. Đánh giá cuối và kiểm chứng Book

- [x] Sau khi chốt cấu hình trên dev, báo OOV test từ các tokenizer đã fit trên train. Báo macro-F1, accuracy, MAE điểm sao và kết quả theo từng lớp cho mô hình đã chọn. Ghi rõ mô hình giữ nguyên fit train hay fit lại train+dev, cùng số mẫu đánh giá. Không chỉnh mô hình dựa trên test.
- [x] Đối chiếu X1–X7 với từng bảng, hình và nhận xét trong HTML. Chạy `python -m unittest discover -s tests`, `python -m pip check` và `jupyter-book build book --all` trong môi trường của dự án. Kiểm tra cả chương văn bản và chuỗi thời gian đã thực thi, không chỉ dựa vào mã thoát.

## 5. Sentence Transformer (X8 nâng cao)

- [x] Chọn checkpoint hỗ trợ tiếng Việt, ghim revision và báo chi phí chạy CPU. So sánh Linear SVM trên embedding với TF-IDF theo cùng split, kèm silhouette của K-Means với seed và số cụm cố định. Dùng dev cho phép so sánh nâng cao nếu test đã được mở ở bước 4.
- [x] Đưa phần nâng cao vào chương riêng hoặc mục riêng, ghi điều kiện tải mô hình và kiểm chứng lại Book có chương này.

GitHub Pages và URL nộp bài thuộc bước bàn giao sau khi hoàn thiện nội dung.
