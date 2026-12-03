# Phạm vi khởi động đồ án cá nhân — Đăng

Ngày lập: 12/11/2026. Trạng thái: đã chốt dữ liệu chuỗi thời gian; chưa triển khai mã nguồn.

## Mục tiêu và căn cứ

Xây dựng đồ án tiền xử lý bằng **Python**, với hai phần dự kiến là **chuỗi thời gian và văn bản**, theo tài liệu mở rộng người dùng cung cấp. Kết quả cuối cùng gồm mã nguồn có thể tái sử dụng, notebook có giải thích và đánh giá định lượng, cùng một Book công khai trên GitHub Pages.

Nguồn đối chiếu:

- [Đề chính thức — Tiền xử lý dữ liệu](https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/preprocessing/).
- [Tài liệu mở rộng được cung cấp](https://docs.google.com/document/d/1kXr9a2SU-k6KZpadMyYXARtwwZBpyFEZUT_RGV3w5MU/edit?usp=sharing).

Đề chính thức là căn cứ cho yêu cầu nộp bài và checklist; phần mở rộng là định hướng bổ sung. Đăng đã chọn lại **DATATHON 2026**, chuỗi doanh thu `Revenue` theo ngày, cho phần chuỗi thời gian. Đăng đã chọn UIT-ViSFD cho phần văn bản.

## Ràng buộc đã xác định

- Chọn đúng một dạng ở phần (a) và một dạng ở phần (b); chuỗi thời gian + văn bản đáp ứng cấu trúc này.
- Toàn bộ cài đặt bằng Python. Lựa chọn Julia của đồ án FIM không áp dụng sang đồ án này.
- **Một repository cá nhân chứa cả source code và nguồn Book**; nộp một URL GitHub Pages. Repo này tách khỏi repo FIM của nhóm.
- README có tên, MSSV, dữ liệu, cách cài môi trường, cách build và tài nguyên ngoài.
- Không push dữ liệu thô vào Git. Có mã tải/chuẩn bị dữ liệu được notebook gọi; dữ liệu lớn nằm ngoài repo, ưu tiên nguồn công khai Hugging Face/Kaggle.
- Notebook chứa lý thuyết, công thức, mã, kết quả số và diễn giải. Book phải thực thi sạch từ đầu đến cuối trước khi nộp.
- Tên thư mục `CSC14004-individual-preprocessing` hiện chỉ là tên làm việc cục bộ; chưa tạo repository GitHub, chưa xác định tên repo cuối cùng.

## Checklist phạm vi toàn đồ án

Đây là danh mục để tránh bỏ sót; chặng đầu chỉ hoàn thành phần đối chiếu, dữ liệu, protocol và EDA ban đầu.

| Mảng | Các nhóm việc cần được theo dõi |
|---|---|
| Chuỗi thời gian — dữ liệu và EDA | Ít nhất 2 năm, tần suất ngày/giờ; time plot, ACF/PACF, rolling statistics 7/30/90 ngày hoặc tương đương. |
| Chuỗi thời gian — điền khuyết | Tạo 5% thiếu MCAR; forward fill, linear, polynomial bậc 2 và 3, cubic spline; MAE/RMSE và Ljung–Box. |
| Chuỗi thời gian — biến đổi | ADF/KPSS/Phillips–Perron; differencing, log/Box–Cox khi phù hợp; additive, multiplicative và STL; residual variance ratio. |
| Chuỗi thời gian — đặc trưng và dị thường | Mã hóa chu kỳ, ngày lễ, rolling mean/std/min/max/skew; Z-score đã bỏ mùa vụ, Isolation Forest cửa sổ trượt, Autoencoder 1D hoặc ngưỡng phần dư STL. |
| Chuỗi thời gian — dự báo | Lag theo PACF, ma trận đặc trưng đầy đủ, Random Forest Regressor dự báo t+1; MAE/RMSE trên holdout theo thời gian. |
| Văn bản — dữ liệu và EDA | Ít nhất 10.000 mẫu, ít nhất 2 nhãn; độ dài theo lớp, Mann–Whitney, top 50 từ/word cloud, TTR, Zipf. |
| Văn bản — xử lý và đánh giá | Làm sạch theo từng bước; word/sentence/character/BPE; vocabulary/OOV/độ dài; stopwords + MI/Naive Bayes; Porter/Snowball/WordNet + collision rate và Logistic Regression 5-fold CV. |
| Văn bản — biểu diễn | BoW/TF-IDF với n-gram 1/2/3, Word2Vec; số chiều/độ thưa/cosine; t-SNE 2D và silhouette. |
| Book và mã nguồn | Module tái sử dụng, notebook thực thi sạch, môi trường tái lập, README, build và GitHub Pages. |

**Điểm cần xác minh trong đề:** Granger và Sentence Transformer được gắn nhãn nâng cao trong nội dung, nhưng vẫn xuất hiện trong bảng rubric. Ghi riêng hai mục này trong ma trận yêu cầu, giữ khả năng bổ sung sau phần cốt lõi; chưa coi là điều kiện hoàn thành chặng đầu. LightGBM/ablation mở rộng cũng để sau khi hoàn thành baseline.

## Lựa chọn dữ liệu

### Chuỗi thời gian đã chốt: DATATHON 2026

- [DATATHON 2026 trên Kaggle](https://www.kaggle.com/competitions/datathon-2026-round-1) mô phỏng doanh nghiệp thương mại điện tử thời trang Việt Nam; không diễn giải như thống kê tiêu dùng thực tế toàn thị trường.
- Chuỗi chính: `Revenue` theo ngày trong `sales.csv`; có thể khảo sát `COGS` khi xác định thời điểm sẵn có.
- File Đăng cung cấp có 3.833 ngày từ 04/07/2012 đến 31/12/2022; nội dung khớp bản mirror sau chuẩn hóa khác biệt xuống dòng. Nguồn gốc và checksum được ghi trong dataset card.
- [Dataset card](dataset-cards/datathon-2026-retail.md) và [quy trình tiền xử lý](quy-trinh-datathon-2026.md); tài liệu Coin Metrics giữ lại để tham khảo.

### Văn bản đã chọn: UIT-ViSFD

- [UIT-ViSFD trên Hugging Face](https://huggingface.co/datasets/visolex/ViSFD): 11.122 nhận xét tiếng Việt về điện thoại; nhãn theo khía cạnh và điểm sao 1–5.
- Kiểm tra sơ bộ revision hiện tại: train 7.786, dev 1.112, test 2.224 theo cột `type`; [dataset card](dataset-cards/uit-visfd.md) ghi chi tiết và rủi ro nhãn.
- Bài toán phân loại sao 5 lớp hoặc gộp 3 lớp là đề xuất, chưa chốt; điểm sao là proxy, không phải nhãn cảm xúc tổng thể gán thủ công.
- Theo dõi yêu cầu Porter/Snowball/WordNet vì các phương pháp tiếng Anh không tương đương chuẩn hóa tiếng Việt.

## Những thông tin chưa có

- Hạn nộp chính thức, thời gian có thể dành mỗi tuần, MSSV và tên hiển thị trong README.
- Bài toán nhãn văn bản, tài nguyên máy và giới hạn thời gian build mong muốn.

Kế hoạch dùng buổi làm việc thay cho ngày deadline. Đăng đã cung cấp dữ liệu chuỗi thời gian; còn cần xác minh tài liệu nguồn và thiết lập tải tái lập. Dữ liệu văn bản đã chọn UIT-ViSFD; cách tạo nhãn cần xác định.
