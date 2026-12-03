# Kế hoạch triển khai tuân thủ danh sách thư viện

> Thực thi từng phase bằng hướng dẫn executing-plans. Chỉ đánh dấu hoàn thành sau khi kiểm tra đầu ra.

**Mục tiêu:** Hoàn thiện Book với các thư viện được phép, tái lập kết quả sau thay đổi và chuẩn bị bản để nộp.

**Kiến trúc:** Notebook gọi các hàm đã kiểm thử từ src. Phần văn bản dùng chung tokenizer NLTK cho BoW, TF-IDF và Word2Vec. Chương nâng cao dùng Sentence Transformer pretrained trên CPU với cùng mẫu đối chiếu TF-IDF.

**Công cụ:** Python 3.12, NumPy, SciPy, statsmodels, NLTK, scikit-learn, tokenizers, sentence-transformers, PyTorch và Jupyter Book.

**Căn cứ:** TA xác nhận chỉ dùng thư viện được liệt kê và tự cài phương pháp chưa có sẵn. Dùng cả danh sách chung và tên nêu đích danh trong từng hạng mục. [Đề chính thức](https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/preprocessing/) · [Ma trận yêu cầu](../../requirements-matrix.md)

## Ràng buộc và điểm cần kiểm tra

- Rà thư viện import trực tiếp trong mã và cả code cell. Ghi riêng công cụ build, gói tải dữ liệu, và phụ thuộc bắc cầu. Gói cài bắc cầu không mặc nhiên được phép gọi trực tiếp cho thuật toán.
- Giữ revision UIT-ViSFD, split gốc và nhãn 1–5 sao. Fit vocab và mô hình trên train, chọn theo macro-F1 dev. Báo kết quả test sau thay đổi là hồi cứu. Giữ test 2022 của DATATHON ở trạng thái đã xem.
- Kiểm tra đầu vào rỗng và OOV, token/pair lặp trong Word2Vec, chạy CPU cho checkpoint và lần build thiếu sales.csv. Không yêu cầu kết quả mới khớp điểm của pipeline cũ.
- Các giai đoạn 1 và 2 có thể build từng chương để kiểm tra, nhưng bản đủ điều kiện nộp chỉ được xác nhận sau phase 4. Repo công khai và URL nộp thuộc phase 5.

## Phase 0 · Phillips–Perron đã hoàn thành

**File:** src/stationarity.py, tests/test_stationarity.py, book/03b_imputation_stationarity.ipynb, requirements.txt.

- [x] Thay arch bằng Phillips–Perron Z-t có hằng số, hiệu chỉnh Newey–West bằng NumPy và statsmodels, tính p-value MacKinnon. Kiểm tra chuỗi hằng và fixture có thống kê đối chiếu.
- [x] Bỏ arch khỏi requirements và chạy lại chương tính dừng. Đã xác minh cột thống kê Z-t, bandwidth và p-value trên notebook thực thi.
- [x] Kiểm tra lại chương này trong môi trường không cài arch.

## Phase 1 · Tách token bằng NLTK

**File:** src/text_representations.py, book/04_text_preprocessing.md, book/04b_text_representations.md, book/04c_sentence_transformer.md, requirements.txt.

- [x] Chuẩn hóa nltk_words(text) dùng NLTK WordPunct và tái sử dụng trong các biểu diễn. Giữ đối chứng khoảng trắng, câu, ký tự và BPE. Giải thích giới hạn với từ tiếng Việt nhiều âm tiết.
- [x] Thay toàn bộ lời gọi vietnamese_words. Sửa chú thích, ví dụ và bảng dev/test. Giải thích số liệu NLTK và khoảng trắng trùng nhau trên dữ liệu sạch.
- [x] Giữ cách làm sạch để bảo toàn khóa phát hiện bản trùng. Tokenizer giữ mã có dấu gạch dưới và bỏ dấu gạch dưới đứng riêng. Đã kiểm thử ví dụ Unicode và mã máy.
- [x] Gỡ underthesea và underthesea-core khỏi manifest. Kiểm tra đủ ba chương văn bản và BPE chỉ fit train.

## Phase 2 · Tự cài Word2Vec skip-gram

**File:** src/text_representations.py, tests/test_text_representations.py, book/04b_text_representations.md, requirements.txt.

- [x] Giữ giao diện MeanWord2Vec.fit(X, y=None) và transform(X). Đếm từ trên train, áp dụng min_count=2 và sinh cặp trong cửa sổ 2. Dùng 64 chiều, 5 epoch, 5 mẫu âm cho mỗi cặp dương, seed 42 và minibatch 512.
- [x] Tự cài skip-gram negative sampling bằng NumPy. Lấy mẫu âm theo tần suất mũ 0,75. Cập nhật hai ma trận embedding và cộng gradient với chỉ số lặp. In cấu hình, số cặp, loss từng epoch và thời gian fit. Câu rỗng hoặc toàn OOV trả vector 0.
- [x] Kiểm thử seed, lỗi trước fit, vocab train, pooling và gradient với chỉ số lặp. Xác nhận lỗi có thông báo khi không có cặp dương.
- [x] Gỡ Gensim. Đo chi phí Word2Vec và chốt BoW theo macro-F1 dev với tokenizer chung trước khi chạy test.

## Phase 3 · Chạy Sentence Transformer bằng PyTorch CPU

**File:** book/04c_sentence_transformer.md, requirements.txt, README.md.

- [x] Ghim sentence-transformers 6.3.0 và torch 2.15.0+cpu, cài thử trong môi trường Python 3.12 mới. Đo thời gian tải lần đầu và từ cache.
- [x] Thay ONNX và pooling thủ công bằng SentenceTransformer trên PyTorch CPU. Giữ checkpoint, revision và max_seq_length=128. Encode với chuẩn hóa L2 và batch 32. Gỡ ONNX Runtime.
- [x] Giữ cùng mẫu 1.600 train và 600 dev phân tầng, seed 42. Kiểm tra vector hữu hạn 384 chiều. Báo Linear SVM macro-F1, silhouette K-Means và thời gian. Ghi rõ phạm vi mẫu và kiểm chứng CPU.
- [x] Chạy thử vài câu trước, sau đó chạy đủ mẫu. Tách các ô tải, encode train và encode dev. Chương nói rõ khác biệt giữa n-gram và embedding theo ngữ cảnh.

## Phase 4 · Build từ môi trường sạch và đồng bộ báo cáo

**File:** requirements.txt, book/05_report.md, docs/requirements-matrix.md, docs/evaluation-protocol.md, docs/pipeline.mmd, README.md.

- [x] Audit AST cho mã và các ô code. Không có import ngoài danh sách phân tích. Bỏ import trực tiếp threadpoolctl và giữ gói này với vai trò phụ thuộc của scikit-learn.
- [x] Cài vào venv Python 3.12 độc lập và đăng ký kernel tương ứng. Manifest được kiểm tra lại bằng pip dry-run. 36 unittest và pip check đạt. Xác nhận môi trường không có arch, Underthesea, Gensim hay ONNX Runtime.
- [x] Chốt cấu hình trên dev, bổ sung công thức PP Z-t và chạy đánh giá test hồi cứu. Phép so sánh stopword hiện vẫn dùng danh sách ngắn đã ghi trong Book.
- [x] Chạy jupyter-book build book --all trong bản sao chưa có cache UIT-ViSFD. Dữ liệu tải và khớp checksum đã ghim. Bản sao dùng sales.csv đã xác minh từ workspace.
- [x] Đồng bộ chương tổng hợp và build lại các chương vừa sửa. Xác nhận cả 8 notebook đã thực thi và HTML không có stderr, đường dẫn máy hoặc tài nguyên tương đối bị thiếu.
- [x] Kiểm tra build trong bản sao chưa có sales.csv. Book tự tải qua Kaggle API, SHA-256 khớp và cả 8 notebook chạy thành công.

## Phase 5 · Bàn giao

**File:** README.md, book/_config.yml và cấu hình xuất bản theo repo cá nhân.

- [x] Khởi tạo repo Git cục bộ, kiểm tra file đưa vào Git, tách mã nguồn ở nhánh main và HTML tĩnh ở nhánh gh-pages. Bản HTML có .nojekyll, đã kiểm tra liên kết và tài nguyên tương đối.
- [x] Gắn remote repo cá nhân và đồng bộ hai nhánh sau khi điền thông tin sinh viên. Nếu dùng nhánh tĩnh đã chuẩn bị, chọn Deploy from a branch → gh-pages → /(root) tại Settings → Pages.

- [x] Bổ sung họ tên, MSSV và URL repo khi có thông tin. Chuẩn bị một repo chứa mã và nguồn Book. Kiểm tra dữ liệu thô, token, cache và venv không nằm trong phần chuẩn bị commit.
- [x] Chuẩn bị triển khai HTML đã xác minh lên GitHub Pages. Nếu dùng GitHub Actions, xác định cách tải dữ liệu và quản lý bí mật. Nếu xuất bản theo nhánh dùng Jekyll, bảo đảm các tài nguyên có tiền tố gạch dưới được phục vụ đúng.
- [x] Sau khi được phép xuất bản, mở URL công khai và kiểm tra trang chủ, mục lục, công thức, ảnh và hai nhánh nội dung. Ghi URL nộp vào README.

Đã kiểm tra HTTP 200 công khai cho trang chủ, các chương đại diện, CSS và ảnh biểu đồ. [URL nộp](https://dankdapancake.github.io/CSC14004-preprocessing/)
