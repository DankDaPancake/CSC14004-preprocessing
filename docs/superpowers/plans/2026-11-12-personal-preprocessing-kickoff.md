# Kế hoạch chặng đầu đồ án cá nhân — Đăng

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Có bộ dữ liệu đã kiểm tra, cách đánh giá đã ghi rõ và Book tối thiểu chạy được trước khi triển khai toàn bộ kỹ thuật tiền xử lý.

**Architecture:** Một repo cá nhân chứa `src/`, `book/`, cấu hình môi trường và tài liệu. Notebook gọi module tải/kiểm tra dữ liệu, trình bày kết quả và diễn giải; dữ liệu thô nằm ngoài Git. Chuỗi thời gian và văn bản dùng chung quy tắc tái lập nhưng có split và phép đo riêng.

**Tech Stack:** Python; pandas, NumPy, matplotlib/seaborn cho audit/EDA; Jupyter và một bộ dựng Book tĩnh. scikit-learn, SciPy, statsmodels, arch, NLTK/tokenizers, gensim được bổ sung theo chặng thực nghiệm; chưa cần cài mô hình nặng trong buổi đầu. Phiên bản môi trường/builder sẽ được khóa sau khi kiểm tra tương thích thực tế.

**Spec:** [Phạm vi và yêu cầu đã đối chiếu](../../project-brief.md).

## Global Constraints

- Một repo cá nhân chứa mã nguồn và nguồn Book; tách khỏi `CSC14004-group4-negfin`.
- Toàn bộ cài đặt bằng Python; Book công khai qua GitHub Pages khi hoàn thiện.
- Dữ liệu chuỗi thời gian ít nhất 2 năm, tần suất ngày/giờ; văn bản ít nhất 10.000 mẫu và 2 nhãn.
- Không commit dữ liệu thô, cache hoặc môi trường; có cách tải lại và truy xuất nguồn.
- Kết quả số được tính bằng mã, lưu trong biến và giải thích trong notebook.
- Chuỗi thời gian đã chốt DATATHON 2026: `sales.csv`, mục tiêu `Revenue` theo ngày; dữ liệu mô phỏng bán lẻ Việt Nam. UIT-ViSFD đã được chọn cho văn bản; quy tắc nhãn chưa chốt.

## Review Focus

1. Timestamp bị trùng, lệch thứ tự hoặc thiếu ngày: audit phải phát hiện trước khi rolling, nội suy hay chia tập.
2. Thiếu tự nhiên bị coi là ground truth: chỉ chấm điền khuyết trên giá trị vốn quan sát được rồi mới che nhân tạo.
3. Thông tin tương lai lọt vào dự báo: tách nội suy hồi cứu khỏi pipeline dự báo; kiểm tra feature theo thời điểm có sẵn.
4. Văn bản rỗng/trùng hoặc vocabulary học từ test: audit và protocol quy định cách xử lý; fitting chỉ dùng train/fold train.
5. Notebook chỉ chạy nhờ trạng thái cũ/cache: kiểm tra từ kernel sạch và lưu hướng dẫn tải tài nguyên ngôn ngữ.

## Đầu ra và cấu trúc dự kiến

Brief, kế hoạch và dataset card chuỗi thời gian hiện có; các file còn lại là đầu ra sẽ tạo khi thực thi:

```text
CSC14004-individual-preprocessing/
├── README.md
├── .gitignore
├── environment.yml
├── docs/
│   ├── project-brief.md
│   ├── requirements-matrix.md
│   ├── evaluation-protocol.md
│   ├── dataset-cards/
│   │   ├── datathon-2026-retail.md
│   │   └── uit-visfd.md
│   └── superpowers/plans/2026-11-12-personal-preprocessing-kickoff.md
├── src/
│   └── data_loading.py
├── book/
│   ├── index.md
│   ├── 03_time_series_preprocessing.ipynb
│   └── 04_text_preprocessing.ipynb
├── data/                 # tải tại máy; bị .gitignore bỏ qua
└── artifacts/            # bảng/hình sinh ra; phân biệt với dữ liệu gốc
```

Cấu hình Book được chọn ở Task 4 theo phiên bản builder thực tế; không trộn cấu hình Jupyter Book các thế hệ. Chưa đặt tên repo GitHub vì tên thư mục hiện tại là tạm.

## Thứ tự làm việc: khoảng 4 buổi, tổng dự kiến 10–14 giờ

Đây là ước lượng công sức, chưa phải lịch cam kết. Nếu audit không đạt thì quay lại chọn dữ liệu trước khi làm pipeline.

| Buổi | Việc chính | Đầu ra có thể kiểm tra |
|---|---|---|
| 1 — 2 giờ | Task 1, bắt đầu Task 2 | Ma trận yêu cầu; đường dẫn nguồn và kế hoạch tải hai dữ liệu. |
| 2 — 3 giờ | Hoàn thành Task 2 | Hai dataset card có số liệu thực đo và kết luận đạt/chưa đạt. |
| 3 — 2–3 giờ | Task 3 và bắt đầu Task 4 | Protocol chia tập/đánh giá; môi trường và trang Book đầu tiên. |
| 4 — 3–6 giờ | Hoàn thành Task 4, Task 5 | Hai notebook EDA ban đầu chạy sạch; hướng dẫn tái lập. |

### Task 1: Chuyển đề thành checklist có thể nghiệm thu

**Files:** tạo `docs/requirements-matrix.md`; cập nhật `docs/project-brief.md` nếu cần.

**Đầu vào:** đề chính thức và tài liệu Google Docs trong brief.

**Đầu ra:** mỗi dòng có ID yêu cầu, nguồn, bắt buộc/nâng cao/đề xuất, notebook/module dự kiến, phép đo hoặc hình cần có, trạng thái.

- [ ] Ghi các yêu cầu nộp bài, dữ liệu và hai nhánh chuỗi thời gian/văn bản; không đưa yêu cầu riêng của dữ liệu bảng/ảnh vào checklist.
- [ ] Đánh dấu RF dự báo t+1, lag theo PACF và silhouette là các mục phải theo dõi, dù tài liệu mở rộng có thể chưa nhấn mạnh.
- [ ] Ghi điểm mơ hồ Granger/Sentence Transformer và tách LightGBM mở rộng khỏi phần cốt lõi.
- [ ] Kiểm tra từng yêu cầu có chỗ trình bày và bằng chứng định lượng tương ứng; các thuật toán về sau được gom thành chặng riêng, không triển khai tất cả ngay.

**Nghiệm thu:** đọc ngược từ đề sang bảng không bỏ sót nhóm yêu cầu; chưa tự đánh dấu hoàn thành thuật toán nào.

### Task 2: Hoàn thành audit dữ liệu đã chọn

**Files:** cập nhật `docs/dataset-cards/datathon-2026-retail.md`, tạo `docs/dataset-cards/uit-visfd.md`; downloader hoàn thiện ở Task 4.

**Đầu vào:** DATATHON 2026 và nguồn HF trong brief. Bắt đầu với `sales.csv`, mục tiêu `Revenue`.

- [ ] Ghi nguồn, trích dẫn, quyền sử dụng, phiên bản, checksum và dung lượng. Đối chiếu bản mirror với Kaggle khi có thể; chưa xác nhận giấy phép.
- [ ] Khảo sát mẫu, sau đó đọc đủ dữ liệu được chọn; ghi số liệu thực tế thay vì chép số từ mô tả nguồn.
- [ ] Parse `Date`, báo cáo ngày trùng/thiếu, NA/non-finite, số âm/0, độ phủ và đơn vị Revenue/COGS; xác nhận tối thiểu 2 năm theo ngày.
- [ ] Với UIT-ViSFD: dùng cột `type` để khôi phục train/dev/test; audit nhãn sao, nhãn khía cạnh và trùng lặp; xác định bài toán trước khi huấn luyện.
- [ ] Kết luận mỗi tập đạt/chưa đạt theo checklist và chỉ rõ xử lý cần thiết. Nếu không đạt, đề xuất tập thay thế trước Task 3.

**Nghiệm thu:** hai dataset card có audit, nguồn tải lại và vấn đề còn mở; DATATHON đã được chọn, UIT-ViSFD đã được chọn; quy tắc nhãn cần xác định.

### Task 3: Chốt cách đo trước khi tối ưu tiền xử lý

**Files:** tạo `docs/evaluation-protocol.md`.

**Đầu vào:** dữ liệu đạt audit, các yêu cầu định lượng từ Task 1.

- [ ] Cố định seed mặc định `42`, ghi phiên bản dữ liệu và quy tắc split; mọi phép so sánh dùng cùng tập đánh giá.
- [ ] Đề xuất split theo ngày target: train 04/07/2012–31/12/2020, validation năm 2021, test nội bộ năm 2022; khóa sau audit, không shuffle.
- [ ] Che MCAR 5% trên `Revenue` quan sát được; giữ thiếu tự nhiên, lưu seed/mask. So sánh MAE/RMSE trên tập chấm chung, báo coverage và lỗi; chọn phương pháp trên train/validation.
- [ ] Quy định Ljung–Box cần phần dư trên trục thời gian đều, giải thích cách tính và sự khác biệt với lỗi tại các vị trí che MCAR không liên tiếp; không coi chuỗi lỗi nén từ các vị trí ngẫu nhiên là chuỗi cách đều.
- [ ] Sau khi có dữ liệu ngày t dự báo `Revenue` ngày t+1; feature chỉ dùng thông tin đã sẵn có, không dùng COGS ngày t+1. Rolling/lag và phân rã dùng cho dự báo chỉ dựa trên lịch sử; fit scaler và chọn lag trên train.
- [ ] UIT-ViSFD: giữ test để đánh giá cuối, dev để chọn cấu hình; 5-fold CV trên train. Fit tokenizer/BPE/vocabulary/IDF/Word2Vec trong training fold; báo accuracy và macro-F1.
- [ ] Xác định đối chứng chặng kế tiếp: ffill so với linear cho điền khuyết hồi cứu; persistence cho dự báo; TF-IDF unigram + Logistic Regression cho văn bản. Đây là đề xuất baseline, chưa phải kết quả thực nghiệm.
- [ ] Ghi quy tắc log/Box–Cox cho dữ liệu không dương, ngưỡng kiểm định và cách diễn giải; không biến đổi chỉ để ép p-value đạt ngưỡng. Giữ negation khi thử stopwords để đánh giá tác động đến sentiment.

**Nghiệm thu:** người khác có thể tái tạo split/mask và biết chính xác dữ liệu nào được dùng để fit, chọn tham số và chấm điểm; không cần đoán cách xử lý NA hoặc test.

### Task 4: Dựng môi trường và Book tối thiểu

**Files:** tạo `README.md`, `.gitignore`, `environment.yml`, `src/data_loading.py`, `book/index.md`, cấu hình builder; bổ sung hai notebook ở Task 5.

**Giao diện dự kiến:** `load_datathon_sales(data_dir: Path) -> pandas.DataFrame` trả `Date`, `Revenue`, `COGS`; `load_visfd(data_dir: Path) -> dict[str, pandas.DataFrame]` trả train/test. Loader không điền khuyết hay fit vocabulary.

- [ ] Tạo môi trường Python độc lập; chọn một phiên bản builder tương thích, khóa phiên bản đã kiểm tra. Thêm tài nguyên NLP tải bằng mã khi đến chặng cần dùng.
- [ ] Tạo downloader theo nguồn DATATHON và cache; nếu Kaggle yêu cầu đăng nhập/chấp nhận điều khoản, ghi cách tải chính thức, không nhúng credential.
- [ ] Kiểm tra loader từ thư mục dữ liệu trống: tải/import lại được theo hướng dẫn; gọi lại không làm đổi số hàng; file sai schema, ngày trùng hoặc dữ liệu không parse được báo lỗi rõ. Kiểm tra schema/timestamp/nhãn bằng assertion cần thiết.
- [ ] Cấu hình import `src` ổn định, không phụ thuộc đường dẫn máy của Đăng hoặc thứ tự mở notebook.
- [ ] Book có trang giới thiệu và điều hướng; README ghi lệnh cài, tải dữ liệu và build đúng với phiên bản đã chọn. Thêm tên/MSSV khi có thông tin, không tự điền giả.
- [ ] `.gitignore` bỏ qua `data/`, cache, môi trường và output build. Kiểm tra danh sách file dự kiến commit trước khi khởi tạo/push GitHub trong một chặng riêng.

**Nghiệm thu:** môi trường mới mở được Book và tải được dữ liệu qua mã; chưa cần GitHub Pages để hoàn thành chặng này.

### Task 5: Hai notebook EDA ban đầu và kiểm tra tái lập

**Files:** tạo `book/03_time_series_preprocessing.ipynb`, `book/04_text_preprocessing.ipynb`; cập nhật `README.md` và `artifacts/` nếu cần.

- [ ] Notebook chuỗi thời gian: mô tả dữ liệu mô phỏng, `Revenue`/`COGS`, bảng audit, time plot, missingness, ACF/PACF và rolling 7/30/90 ngày. Khảo sát mùa vụ; không lấp NA âm thầm.
- [ ] Notebook văn bản: mô tả split/nhãn, độ dài ký tự/từ theo lớp và Mann–Whitney; bảng ví dụ HTML, review rỗng/trùng. Các phần EDA sâu còn lại nằm trong checklist chặng tiếp theo.
- [ ] Mỗi notebook có câu hỏi, kết quả được tính và nhận xét ban đầu; không chỉ xuất hình. EDA phục vụ chọn pipeline ưu tiên trên train, không dùng test để quyết định tiền xử lý.
- [ ] Restart kernel và chạy toàn bộ theo thứ tự. Sau đó build Book với thực thi notebook từ đầu bằng lệnh đã ghi ở README; sửa lỗi path, dữ liệu/tài nguyên thiếu và cảnh báo ảnh hưởng kết luận.
- [ ] Lưu thời gian thực thi, các vấn đề dữ liệu còn mở, và cập nhật checklist. Không ghi kết quả giả cho các thuật toán chưa chạy.

**Nghiệm thu:** một Book tối thiểu chứa hai chương EDA có thể tái lập; người đọc biết dữ liệu có phù hợp không và chặng sau sẽ đo điều gì.

## Điều kiện kết thúc chặng đầu

- [ ] Ma trận yêu cầu đối chiếu được với đề; điểm nâng cao/mơ hồ được ghi rõ.
- [ ] Hai dataset card có audit thật và lựa chọn dữ liệu có căn cứ.
- [ ] Protocol quy định split, mask, metric và cách ngăn rò rỉ thông tin.
- [ ] Môi trường, loader và hai notebook EDA chạy được trong Book tối thiểu.
- [ ] README đủ hướng dẫn tái lập; phần thông tin cá nhân còn thiếu được ghi nhận.

Sau chặng này mới lập kế hoạch chi tiết hai pipeline: chuỗi thời gian trước, văn bản sau; rồi tích hợp Book đầy đủ và triển khai GitHub Pages. Chưa cần Autoencoder, LightGBM hay tối ưu mô hình trong chặng đầu.

## Tự rà soát kế hoạch

- Chặng đầu là nền tảng và EDA; không đánh đồng với hoàn thành toàn đồ án.
- Các yêu cầu chưa triển khai vẫn có trong checklist toàn đồ án của brief.
- Năm rủi ro ở Review Focus đều có bước kiểm tra tương ứng trong Task 2–5.
- Chưa tạo code, môi trường, dữ liệu hay repository GitHub; tài liệu này mô tả đầu ra dự kiến.
