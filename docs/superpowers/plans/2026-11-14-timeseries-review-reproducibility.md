# Kế hoạch rà soát và tái lập phần time series

> **For agentic workers:** Dùng skill `executing-plans` khi thực thi từng bước. Các ô `- [ ]` là việc chưa làm, không phải kết quả đã đạt.

**Goal:** Có phần time series được đối chiếu với đề, đánh giá độ ổn định hợp lý và có thể chạy lại trên môi trường mới.

**Architecture:** Giữ các notebook hiện tại làm nguồn Book; mã tính toán chung ở `src/`, protocol và bằng chứng tại `docs/`. Bổ sung đánh giá trên các giai đoạn lịch sử trước 2022, tách khỏi báo cáo test đã xem; không tự xóa dữ liệu hay chỉnh FIM.

**Tech Stack:** Python 3.12, NumPy, pandas, SciPy, statsmodels, arch, scikit-learn, Jupyter Book và các phiên bản trong `requirements.txt`.

**Spec:** [Quy trình DATATHON](../../quy-trinh-datathon-2026.md), [ma trận yêu cầu](../../requirements-matrix.md), [protocol đánh giá](../../evaluation-protocol.md), [dataset card](../../dataset-cards/datathon-2026-retail.md).

## Global Constraints

- DATATHON 2026 là dữ liệu mô phỏng, mục tiêu `Revenue` hằng ngày; đơn vị doanh thu chưa được xác minh.
- Phần văn bản UIT-ViSFD tạm gác; không triển khai hay chọn quy tắc nhãn trong kế hoạch này.
- Giữ file thô, credential, môi trường và output build khỏi Git. Chỉ dùng bản dữ liệu có quyền truy cập; không công khai dữ liệu khi chưa rõ điều khoản.
- Phân tích hồi cứu và dự báo t+1 có quy tắc thông tin khác nhau; chỉ sử dụng feature dự báo đã biết tại thời điểm t.
- **Test năm 2022 đã được xem**: không sử dụng nó làm tập test hoàn toàn mù sau khi điều chỉnh mô hình. Mọi kết quả mới trên 2022 phải ghi đã bị xem; nếu dùng để chọn tiếp thì ghi đã dùng cho phát triển.
- Book cần chạy sạch; một repo cá nhân chứa mã và nguồn Book. Việc tạo repo hoặc xuất bản là chặng riêng sau khi chuẩn bị đầy đủ.

## Review Focus

1. Ngày qua ranh giới split: target t+1 phải nằm trong đúng tập, feature chỉ dùng đến t — kiểm tra ở Task 1 và 3.
2. Mask MCAR gần biên hoặc gặp NA tự nhiên: không chấm giá trị không biết và phải báo coverage — Task 1 và 2.
3. STL/phân rã hoặc tiền xử lý dùng tương lai: chỉ dùng trong mô tả hồi cứu; feature dự báo cần bất biến khi thay đổi tương lai — Task 1 và 3.
4. Chọn cấu hình sau khi đã xem test 2022: không quảng bá test này là mù; báo cáo đúng vai trò — Task 3.
5. Nguồn Kaggle cần đăng nhập hoặc quyền dữ liệu: thiết lập hướng dẫn tái lập, không lưu token hoặc giả định được tái phân phối — Task 4.

## Đầu ra dự kiến

| File | Vai trò |
|---|---|
| `docs/requirements-matrix.md` | Trạng thái từng yêu cầu và link bằng chứng cụ thể |
| `docs/review-timeseries.md` | Phát hiện, mức độ, cách xử lý và giới hạn còn lại |
| `book/03b_imputation_stationarity.ipynb` | Thêm đánh giá nhiều mask và diễn giải |
| `book/03c_decomposition_forecasting.ipynb` | Rà soát phân rã/dị thường/dự báo, bổ sung so sánh lịch sử |
| `src/imputation.py`, `src/forecasting.py` | Sửa hoặc mở rộng tính toán nếu phát hiện thiếu sót |
| `tests/test_imputation.py`, `tests/test_forecasting.py` | Kiểm tra các hành vi có nguy cơ rò rỉ hoặc sai metric |
| `docs/evaluation-protocol.md`, `docs/dataset-cards/datathon-2026-retail.md` | Quy tắc đo, nguồn, đơn vị và điều khoản đã xác minh |
| `README.md`, `requirements.txt`, `book/` | Cài đặt, tái lập và build Book |

## Ước lượng thứ tự

Khoảng **4–6 buổi làm việc**, tùy thời gian chạy và khả năng truy cập tài liệu Kaggle. Đây là ước lượng, chưa có hạn nộp cụ thể.

1. Rà soát yêu cầu và rò rỉ dữ liệu.
2. Đánh giá độ ổn định của điền khuyết.
3. Đánh giá dự báo trên các giai đoạn lịch sử.
4. Xác minh nguồn dữ liệu và chạy lại trên môi trường mới.
5. Hoàn thiện diễn giải và build Book.

### Task 1 — Rà soát yêu cầu và tính đúng đắn

**Files:** `docs/requirements-matrix.md`, `docs/review-timeseries.md`, bốn notebook `book/03*.ipynb`, `src/imputation.py`, `src/forecasting.py`, `tests/`.

**Đầu vào:** đề, protocol và trạng thái code/notebook hiện có. **Đầu ra:** bảng T1–T9 có trạng thái `đạt bằng chứng`, `cần bổ sung` hoặc `chưa xác minh`, đường dẫn notebook/ô và lý do.

- [x] Đối chiếu từng yêu cầu của đề với lý thuyết, công thức, mã, kết quả và nhận xét; ghi điểm còn thiếu thay vì suy ra đã hoàn tất từ việc notebook chạy được.
- [x] Kiểm tra mask, phép đo và Ljung–Box; kiểm tra công thức phân rã nhân, định nghĩa residual variance ratio, cách chọn PACF, lịch ngày lễ và gán target t+1.
- [x] Xem code/tests để xác minh tính bất biến của feature khi thay đổi giá trị tương lai và cách tính split tại ngày 31/12; bổ sung kiểm thử có ý nghĩa nếu còn khoảng trống.
- [x] Rà soát Granger, giả định và hiệu chỉnh nhiều phép thử; ghi nhãn nâng cao theo nội dung đề, lưu ý rubric cũng nêu mục này.
- [x] Tạo `docs/review-timeseries.md` ghi phát hiện có vị trí, mức ảnh hưởng, trạng thái và cách kiểm chứng. Sửa lỗi được phát hiện theo TDD khi có thay đổi mã, sau đó chạy test liên quan.

**Nghiệm thu:** mọi mục T1–T9 có bằng chứng hoặc việc còn thiếu; không có kết luận “hoàn thành” chỉ dựa trên số lượng notebook. Rủi ro 1–3 có bằng chứng kiểm tra.

### Task 2 — Đánh giá độ ổn định điền khuyết

**Files:** `book/03b_imputation_stationarity.ipynb`, `src/imputation.py`, `tests/test_imputation.py`, `docs/evaluation-protocol.md`.

**Đầu vào:** `Revenue` train/validation và năm phương pháp sẵn có. **Đầu ra:** bảng MAE, RMSE, coverage và số vị trí chấm chung cho mỗi mask/seed.

- [x] Cố định trước 10 seed `0..9`, tạo mask MCAR 5% riêng trong từng split; cùng mask giữa các phương pháp. Không dùng tập 2022 để chọn lại phương pháp.
- [x] Báo từng seed và mean/std của MAE, RMSE, coverage; kiểm tra tình huống tập giao rỗng, điểm biên không điền được và NA tự nhiên. Không tự bỏ các thất bại.
- [x] So sánh kết quả lựa chọn theo MAE và RMSE; ghi biến thiên và giới hạn vì dữ liệu thiếu mô phỏng MCAR, không thay đổi pipeline dự báo chỉ dựa trên nội suy hồi cứu.
- [x] Rà soát Ljung–Box trên các đoạn che liên tiếp: định nghĩa seed/chọn đoạn, độ dài, lag, số quan sát và cách tóm tắt. Không áp dụng lên chuỗi các điểm MCAR được nén.
- [x] Chạy kiểm thử cho `src/imputation.py` và thực thi notebook từ kernel sạch; ghi thời gian chạy.

**Nghiệm thu:** bảng kết quả có thể tái lập và giải thích được; metric giữa các phương pháp trên cùng seed dùng cùng tập chấm; mọi lỗi thiếu coverage được công bố.

### Task 3 — Đánh giá dự báo theo thời gian

**Files:** `book/03c_decomposition_forecasting.ipynb`, `src/forecasting.py`, `tests/test_forecasting.py`, `docs/evaluation-protocol.md`.

**Đầu vào:** các feature và baseline hiện tại. **Đầu ra:** bảng MAE/RMSE và số mẫu từng giai đoạn cùng điều kiện áp dụng.

- [x] Trước khi chạy, ghi cấu hình cố định: persistence, seasonal naive 7 ngày, RF hiện tại; cùng feature, metric và quy tắc xử lý NA. Không lấy kết quả 2022 để chọn thêm biến hoặc siêu tham số.
- [x] Tạo ba phép đánh giá mở rộng trên dữ liệu quá khứ: train đến 31/12/2017 dự báo năm 2018; train đến 31/12/2018 dự báo năm 2019; train đến 31/12/2019 dự báo năm 2020. Lựa chọn lag/transform phải fit lại chỉ trên train tương ứng; dự báo rolling one-step dùng quan sát thực tế đã qua khi sẵn có.
- [x] Dùng cùng các ngày có đủ feature và target thực giữa baseline và RF; báo số mẫu, MAE, RMSE, thời gian và các năm bị thiếu/giảm mẫu. Các fold đã nằm trong train gốc nên là **đánh giá lịch sử**, không phải test độc lập hoàn toàn cho phương pháp đã thiết kế.
- [x] Ghi riêng validation 2021 và test 2022 đã công bố. Nếu điều chỉnh sau khi xem các kết quả, ghi lại lựa chọn và không gọi 2022 là test mù; chỉ công bố test mới khi thực sự có nhãn và chưa dùng để phát triển.
- [x] Chạy kiểm thử thay đổi tương lai không ảnh hưởng feature hiện tại và ngày biên split; chạy notebook, kiểm tra đồ thị/bảng và bổ sung nhận xét về sai số từng giai đoạn.

**Nghiệm thu:** không rò rỉ tương lai theo kiểm thử, không trộn tập chấm giữa mô hình; báo cáo phân biệt validation, test đã xem và các fold lịch sử.

### Task 4 — Nguồn dữ liệu và môi trường tái lập

**Files:** `docs/dataset-cards/datathon-2026-retail.md`, `README.md`, `requirements.txt`, `.gitignore`, có thể thêm helper tải vào `src/` nếu kiểm chứng được nguồn.

**Đầu vào:** `datathon-2026-round-1/sales.csv`, checksum đã ghi và thông tin cuộc thi. **Đầu ra:** cách một người có quyền truy cập đặt đúng file để chạy lại Book.

- [x] Đối chiếu đơn vị `Revenue`/`COGS`, định nghĩa hoàn tiền và điều khoản sử dụng với tài liệu của ban tổ chức; ghi link bằng chứng. Nếu không tìm thấy, giữ nhãn “chưa xác minh”, không đoán đơn vị hay giấy phép.
- [x] Ghi cách tải trực tiếp từ Kaggle và đặt file, các bước xác thực chỉ trong hướng dẫn chính thức; không ghi hoặc in credential. Đã bổ sung helper và xác minh tải thực bằng tài khoản có quyền, file tải khớp checksum.
- [ ] Trên bản sao project cô lập chưa có `sales.csv`, xác thực Kaggle và chạy build Book đầu-cuối để xác minh notebook tự tải file. Đã kiểm tra riêng helper tải thực và build với file có sẵn; chưa khẳng định kiểm tra tích hợp này đã đạt.
- [x] Kiểm tra `.gitignore` bao phủ ZIP, thư mục dữ liệu, môi trường và build; rà soát danh sách file dự định chia sẻ, không commit dữ liệu thô.
- [x] Tạo môi trường kiểm tra riêng theo `requirements.txt` và README mà không xóa hoặc sửa môi trường người dùng; chạy `python -m pip check`, test và build. Ghi phiên bản Python, hệ điều hành, kết quả, lỗi nếu có.
- [x] Làm rõ tên/MSSV còn thiếu trong README; chỉ điền khi người dùng cung cấp, không tự tạo thông tin cá nhân.

**Nghiệm thu:** hướng dẫn đúng với phương án truy cập thực tế; môi trường mới chạy lại được hoặc có blocker xác định cụ thể, không lộ dữ liệu/token.

### Task 5 — Hoàn thiện Book và kiểm tra tổng thể

**Files:** `book/index.md`, `book/03_time_series_preprocessing.ipynb`, `book/03b_imputation_stationarity.ipynb`, `book/03c_decomposition_forecasting.ipynb`, `book/03d_granger_exploratory.ipynb`, `docs/requirements-matrix.md`, `README.md`.

- [x] Bổ sung nhận xét gắn với số liệu thực nghiệm, công thức và giả định cho từng mục; loại các kết luận tĩnh bị lỗi thời nếu dữ liệu hoặc protocol thay đổi.
- [x] Ghi rõ Book hiện chỉ bao phủ time series và dữ liệu mô phỏng; trình bày hạn chế về một holdout 2022 đã được xem, nhãn dị thường, Granger và đơn vị chưa rõ.
- [x] Chạy toàn bộ test, `pip check` và `jupyter-book build book --all`; kiểm tra các trang có trong `_toc.yml`, ảnh và kết quả tính được. Ghi command, exit code, thời gian và cảnh báo có ý nghĩa.
- [x] Cập nhật ma trận yêu cầu bằng trạng thái có chứng cứ; liệt kê những mục chưa làm và quyết định nào cần hỏi Đăng.

**Nghiệm thu:** Book cục bộ chạy sạch với kết quả và nhận xét nhất quán; tồn đọng được ghi rõ. Đề nghị triển khai GitHub Pages ở chặng sau, khi repo và dữ liệu tái lập đã sẵn sàng.

## Các điểm chỉ cần ý kiến Đăng khi đến bước phụ thuộc

- Hạn nộp, tên hiển thị và MSSV để xếp lịch/hoàn thiện README.
- Nếu muốn đổi mục tiêu phân tích, giai đoạn dự báo, hoặc dùng dữ liệu khác sau khi thấy kết quả, cần thống nhất mục đích trước khi thay protocol.
- Khi khởi động phần văn bản: chọn bài toán nhãn UIT-ViSFD và xác minh với giảng viên yêu cầu stemming tiếng Anh; không cản trở phần time series hiện tại.

## Tự rà soát

- T1–T9 có bước đối chiếu; các lỗi phát hiện trong Task 1 được xử lý trước khi tuyên bố đạt.
- Các phép thử độ ổn định được thiết kế trước và không sử dụng 2022 để tối ưu tiếp.
- Không tự giả định giấy phép, đơn vị, tên/MSSV hoặc quyền chia sẻ dataset.
- Đây là kế hoạch thực thi, chưa có kết quả mới hoặc thay đổi code.
