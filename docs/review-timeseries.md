# Rà soát phần time series — 14/11/2026

## Phát hiện và cách xử lý

| Mức độ | Vị trí | Phát hiện | Trạng thái |
|---|---|---|---|
| Cao | `src/imputation.py`, `tests/test_imputation.py` | Tập điểm chấm chung rỗng từng trả MAE/RMSE NaN mà không báo rõ. | Đã thêm lỗi tường minh và test red/green. Trường hợp che điểm biên cũng có test coverage. |
| Cao | `book/03b_imputation_stationarity.ipynb` | Mở đầu từng ghi test chưa xem dù cuối notebook đã đánh giá 2022. | Đã sửa; test 2022 được coi là đã xem, không phải test mù cho điều chỉnh tiếp theo. |
| Cao | `book/03c_decomposition_forecasting.ipynb`, `src/forecasting.py`, `tests/test_forecasting.py` | STL dùng toàn train là hồi cứu; dùng thành phần đó trực tiếp cho dự báo sẽ rò rỉ. | Feature dự báo dùng phân rã trailing riêng. Test xác nhận sửa giá trị tương lai không đổi feature hiện tại và split dựa trên ngày target. Đây là phân rã nhân quả xấp xỉ, không phải STL. |
| Trung bình | `book/03b_imputation_stationarity.ipynb` | Một mask và một đoạn Ljung–Box chưa thể hiện độ ổn định. | Đã thêm 10 mask và 10 đoạn che 30 ngày trên train/validation; các đoạn có thể chồng nhau, không xem các phép thử là độc lập. |
| Trung bình | `book/03e_historical_robustness.ipynb` | Đánh giá dự báo trước đây chỉ trên một split. | Đã thêm fold 2018–2020. Các fold nằm trong tập train gốc, cấu hình đầy đủ đã chọn theo validation 2021 nên là phân tích lịch sử thăm dò, không phải test mù. |
| Trung bình | `book/03c_decomposition_forecasting.ipynb` | Chu kỳ 7 và lịch VN là giả thuyết thực nghiệm; Z-score sau bỏ mùa vụ vẫn chịu ảnh hưởng xu hướng. | Đã ghi giới hạn. Cần tiếp tục khảo sát chu kỳ và độ nhạy ngưỡng trước kết luận mạnh; điểm được đánh dấu không phải nhãn sai thật. |
| Trung bình | `book/03d_granger_exploratory.ipynb` | ADF không đủ xác nhận mọi giả định, Revenue/COGS liên quan nghiệp vụ, các lag là nhiều phép kiểm định. | Đã dùng Holm và ghi không suy ra nhân quả; còn cần kiểm tra chẩn đoán phần dư nếu muốn kết luận sâu hơn. |
| Đã xử lý, cần duy trì | `README.md`, `src/data_access.py` | Đề yêu cầu mã chuẩn bị dữ liệu gồm tải về trong notebook hoặc helper. | Đã thêm downloader Kaggle, kiểm thử giả lập và tải thực với tài khoản có quyền; file tải khớp checksum. Không dùng mirror để tự công bố lại dữ liệu. |
| Cao trước khi nộp | `docs/dataset-cards/datathon-2026-retail.md` | Đơn vị tiền tệ, quy tắc hoàn tiền và quyền tái phân phối chưa xác nhận từ ban tổ chức. | Một repo đội tham gia ghi VNĐ nhưng không đủ thẩm quyền để kết luận. Giữ “chưa xác minh”. |
| Trung bình | `datathon-2026-round-1/sales.csv` | Có 382 ngày COGS lớn hơn Revenue trên toàn bộ dữ liệu; điều này không tự chứng minh cột nhập ngược vì doanh thu, chi phí và hoàn tiền chưa rõ định nghĩa. | Không thay đổi dữ liệu; báo số lượng trong dataset card, kiểm tra tài liệu ban tổ chức trước khi diễn giải. |
| Cao trước khi nộp | `book/`, `README.md` | Book hiện chỉ chứa time series, chưa có nội dung văn bản, chưa xuất bản Pages; README thiếu tên đầy đủ/MSSV. | Phần văn bản người dùng tạm gác; còn hoàn thiện trước khi nộp. |

## Đối chiếu T1–T9

| Mục | Bằng chứng | Kết luận rà soát |
|---|---|---|
| T1 | `docs/dataset-cards/datathon-2026-retail.md` | 3.833 ngày liên tục, 2012–2022; nguồn được người dùng cung cấp, điều khoản/đơn vị còn mở. |
| T2 | `book/03_time_series_preprocessing.ipynb` | Có time plot, ACF/PACF và rolling 7/30/90; nhận xét mùa vụ vẫn cần xem sâu. |
| T3 | `book/03b_imputation_stationarity.ipynb`, `src/imputation.py` | Có 5 cấu hình, MAE/RMSE/coverage và Ljung–Box riêng trên đoạn liên tiếp; đang bổ sung nhận xét các seed và giới hạn. |
| T4 | `book/03b_imputation_stationarity.ipynb` | ADF/KPSS/PP và các biến đổi trên train; KPSS chạm biên bảng tra, không khẳng định chắc chắn tính dừng. |
| T5 | `book/03c_decomposition_forecasting.ipynb` | Additive, multiplicative, STL với period 7; phần dư nhân được đổi về đơn vị gốc trước tỷ lệ phương sai; period giả định, cần phân tích độ nhạy. |
| T6 | `src/forecasting.py`, `book/03c_decomposition_forecasting.ipynb` | Có sin/cos, ngày lễ VN và rolling mean/std/min/max/skew; ngày lễ của target đã biết trước, dữ liệu mô phỏng. |
| T7 | `book/03c_decomposition_forecasting.ipynb` | Có Z-score, Isolation Forest và ngưỡng phần dư STL, số lượng và Jaccard; chưa có nhãn để xác nhận độ chính xác. |
| T8 | `src/forecasting.py`, `book/03c_decomposition_forecasting.ipynb`, `tests/test_forecasting.py` | Có lag PACF, rolling, phân rã nhân quả và RF; test 2022 đã xem, fold bổ sung là lịch sử thăm dò. |
| T9 | `book/03d_granger_exploratory.ipynb` | Hai hướng, 7 lag, điều chỉnh Holm và đồ thị; nâng cao, chưa chẩn đoán đầy đủ phần dư. |

## Bằng chứng kiểm tra ngày 14/11/2026

- `sales.csv` trùng checksum trong dataset card. Kiểm thử trước thay đổi: 9 test, `pip check` thành công.
- Sau sửa chấm điểm, test có thêm trường hợp tập giao rỗng và giá trị biên; kết quả xác nhận trong lần chạy kiểm thử cuối của lượt làm việc.
- Mỗi seed MCAR train/validation dùng cùng mask cho tất cả phương pháp; số điểm chấm chung ở validation có seed giảm do điểm biên. Bảng gốc và biến số được lưu trong notebook, không dùng để chọn lại từ test 2022.
- Phương pháp đầy đủ được chọn từ validation 2021 trước khi chạy fold 2018–2020; các fold không hoàn toàn độc lập. Không suy ra tổng quát hóa từ ba năm dữ liệu mô phỏng.
- Với 10 seed validation, linear có MAE thấp nhất ở 7/10 mask; kết quả thay đổi theo vị trí che và không chứng minh linear luôn tốt hơn trên missing tự nhiên. Các phương pháp đồng hạng được đếm riêng trong bảng notebook.
- Môi trường riêng `.verification-venv` được dựng bằng Python 3.12.10 trên Windows 11 từ `requirements.txt`; kernel trỏ vào chính môi trường này. Sau khi thêm Kaggle CLI, 16 test và `pip check` đạt, `jupyter-book build book --all` chạy 5 notebook thành công. Kernel có cảnh báo event loop/TCP cục bộ; ADF/KPSS có cảnh báo tương thích/biên bảng tra được giữ trong output để diễn giải.
- Khi thử tải Kaggle thực tế lần đầu, CLI không khởi động vì thiếu `six` dù `pip check` không phát hiện. Đã bổ sung và khóa `six==1.17.0`, thêm test khởi động CLI; chạy lại môi trường kiểm tra có 17 test đạt và `pip check` thành công.
- Lần thử lại đã tải `sales.csv` từ cuộc thi bằng Kaggle API vào thư mục kiểm tra riêng; 129.634 bytes, SHA-256 `081d539f50d41f202edfb064a2cf218d44e3ac1429c6c34fd1869ae060aa882d`, khớp file được Đăng cung cấp. Không ghi thông tin xác thực vào project.
- Đã chạy helper tải thực khi thư mục kiểm tra chưa có dữ liệu và build Book bằng file đã có. Chưa chạy một lượt build Book hoàn chỉnh bắt đầu từ thư mục dự án không có file `sales.csv`; đây là kiểm tra tích hợp còn lại trước khi công bố quy trình nộp.

## Cần tiếp tục

1. Xác minh đơn vị, quy tắc Revenue/COGS và quyền dùng dữ liệu từ nguồn ban tổ chức.
2. Duy trì hướng dẫn xác thực Kaggle và kiểm tra khả năng build trên máy/tài khoản có quyền khi chuẩn bị nộp.
3. Hoàn thiện phần văn bản khi Đăng tiếp tục; thêm tên đầy đủ/MSSV trước nộp.
4. Chuẩn bị một repo cá nhân và Pages sau khi bảo đảm build và nguồn dữ liệu tái lập; không công khai dữ liệu thô.
