# Dataset card — DATATHON 2026, bán lẻ thời trang Việt Nam

**Trạng thái:** Đăng đã chọn lại DATATHON 2026 và cung cấp bản giải nén để khảo sát. Quy trình hiện hành: [tiền xử lý DATATHON 2026](../quy-trinh-datathon-2026.md).

## Nguồn và bản chất

- [Cuộc thi DATATHON 2026 — The Gridbreakers](https://www.kaggle.com/competitions/datathon-2026-round-1).
- [Mô tả bối cảnh và giai đoạn dữ liệu](https://www.kaggle.com/competitions/datathon-2026-round-1/overview/evaluation).
- [Trang dữ liệu chính thức](https://www.kaggle.com/competitions/datathon-2026-round-1/data).
- [Bản `sales.csv` công khai đã dùng kiểm tra sơ bộ](https://raw.githubusercontent.com/vin-datathon-2026/round1/main/dataset/sales.csv), từ repo của một đội tham gia; không coi đây là nguồn phát hành chính thức.

Dữ liệu mô phỏng hoạt động của một doanh nghiệp thương mại điện tử thời trang trong bối cảnh Việt Nam. Kết quả phân tích phản ánh bộ mô phỏng, không đại diện cho toàn bộ thị trường hay hành vi tiêu dùng thực tế ở Việt Nam. Chưa xác minh giấy phép tái phân phối; không tự gán CC BY hoặc đưa dữ liệu thô lên repo đồ án.

## Phạm vi sử dụng đã chọn

- File khởi đầu: `sales.csv`.
- Trục thời gian: `Date`, một quan sát mỗi ngày.
- Mục tiêu chính: `Revenue`, dự báo một ngày tiếp theo.
- Biến phụ: `COGS`; chỉ thêm vào mô hình khi xác định thời điểm biến này sẵn có.
- Đơn vị tiền tệ và định nghĩa cụ thể của hai cột phải được đối chiếu tài liệu gốc trước khi gắn nhãn biểu đồ.
- Các bảng orders, promotions, web traffic và bảng nghiệp vụ khác để mở rộng sau baseline; không cần tải/join toàn bộ ngay.

## Kết quả kiểm tra sơ bộ

Kiểm tra trong phiên làm việc ngày 12/11/2026 bằng cách đọc bản mirror vào bộ nhớ, parse CSV và ngày. Không lưu bản dữ liệu tại project ở bước này.

| Hạng mục | Kết quả |
|---|---|
| Cột | `Date`, `Revenue`, `COGS` |
| Số dòng | 3.833 |
| Ngày đầu | 04/07/2012 |
| Ngày cuối | 31/12/2022 |
| Số ngày lịch kỳ vọng trong khoảng | 3.833 |
| Nhóm ngày trùng | 0 |
| Ô rỗng trong Revenue | 0 |
| Ô rỗng trong COGS | 0 |
| Revenue min / max | 279.813,94 / 20.905.271,35 |
| COGS min / max | 236.576,31 / 16.535.857,67 |
| Số âm, số 0 và số không hữu hạn ở mỗi cột | 0 |
| Kích thước nội dung UTF-8 đã đọc | 125.800 byte |
| SHA-256 nội dung UTF-8 đã đọc | `55f196984500a50ec3b02a901922383219136c725f5a1048f1de22c8fca1863e` |

Số hàng và ngày duy nhất khớp lịch ngày trong khoảng khảo sát, đáp ứng yêu cầu dữ liệu ít nhất 2 năm theo ngày. Cả hai cột parse được thành số hữu hạn và dương; chưa kiểm tra đầy đủ ngoại lai, tính nhất quán hoặc nguồn gốc file. Hash được tính trên nội dung phản hồi đã giải mã rồi mã hóa lại UTF-8, không khẳng định là hash của file tải từ Kaggle. Chưa kết luận về trend, mùa vụ hay dị thường.

## Đối chiếu file Đăng cung cấp

Đăng đã cung cấp `datathon-2026-round-1/sales.csv` sau khi giải nén dữ liệu cuộc thi. Kiểm tra trực tiếp file này cho thấy:

- 129.634 bytes; SHA-256 trên bytes gốc: `081d539f50d41f202edfb064a2cf218d44e3ac1429c6c34fd1869ae060aa882d`.
- 3.833 dòng dữ liệu, đủ từng ngày từ 04/07/2012 đến 31/12/2022, không trùng ngày; schema `Date`, `Revenue`, `COGS`.
- Các giá trị Revenue/COGS đều đọc được thành số hữu hạn, lớn hơn 0; min/max khớp bảng phía trên.
- Có 382 ngày `COGS > Revenue`: 257 train, 74 validation và 51 test 2022 đã xem. Quan sát này tự nó không chứng minh nhập ngược hay sai dữ liệu; không tự đổi chỗ hai cột. Cần đối chiếu định nghĩa giá vốn, doanh thu và nguồn tạo dữ liệu.
- Từng dòng và từng trường khớp bản mirror. Checksum bytes khác vì file người dùng dùng CRLF, mirror dùng LF; sau chuẩn hóa CRLF thành LF, bytes khớp nhau. Không khẳng định hai file gốc có checksum giống nhau.
- Split dự kiến có 3.103 ngày train, 365 ngày validation, 365 ngày test. Đây là số ngày trước bước tạo lag hoặc loại mẫu không có target hợp lệ.

Thư mục giải nén đã được đưa vào `.gitignore`. Điều khoản sử dụng, phiên bản phát hành và đơn vị tiền tệ vẫn cần đối chiếu tài liệu chính thức; các giá trị trên là audit dữ liệu, chưa phải EDA hay kết quả mô hình.

Khi rà soát bổ sung, notebook `baseline.ipynb` đi kèm mô tả doanh thu/COGS theo ngày nhưng không xác định đơn vị hay cách xử lý hoàn tiền. [Một repo của đội tham gia](https://github.com/vin-datathon-2026/round1) ghi VNĐ, nhưng đây là nguồn thứ cấp và cũng mô tả số dòng khác với file đã kiểm tra; chưa đủ để coi đơn vị hay cách tính được ban tổ chức xác nhận. Hướng dẫn tải thủ công và kiểm tra checksum nằm trong README.

## Thiết kế thực nghiệm dự kiến

Split theo ngày của target, không shuffle:

| Tập | Khoảng thời gian |
|---|---|
| Train | 04/07/2012–31/12/2020 |
| Validation | 01/01/2021–31/12/2021 |
| Test nội bộ | 01/01/2022–31/12/2022 |

Đây là split đề xuất của trợ lý, chưa khóa thành protocol cuối. Test ẩn của cuộc thi từ năm 2023 không dùng để báo cáo MAE/RMSE đồ án khi không có nhãn công khai đã xác minh.

- Điền khuyết: tạo mask MCAR 5% trên `Revenue` vốn quan sát được; cùng mask cho mọi phương pháp; không coi dữ liệu thiếu tự nhiên là ground truth.
- Dự báo: ở cuối ngày t, dự báo Revenue ngày t+1. Feature chỉ dùng thông tin đến t; không dùng COGS ngày t+1 hoặc nội suy dựa vào tương lai.
- Rolling EDA: 7, 30, 90 ngày; khảo sát mùa vụ tuần/năm trước khi chọn period phân rã.
- Đối chứng dự kiến: persistence và seasonal naive theo tuần cho dự báo; forward fill và linear cho bài điền khuyết hồi cứu. Chưa có kết quả thực nghiệm.

## Công việc tiếp theo

- [x] Nhận file do Đăng cung cấp, tính checksum và đối chiếu nội dung với bản mirror.
- [ ] Xác minh điều khoản sử dụng và phiên bản phát hành trên nguồn chính thức.
- [ ] Lưu quy trình tải/import tái lập, không cần tải toàn bộ bảng nghiệp vụ ngay.
- [x] Kiểm tra kiểu số, NaN/Inf, số âm/0, ngày trùng/thiếu của `sales.csv`.
- [ ] Xác minh đơn vị Revenue/COGS theo tài liệu gốc.
- [ ] Xác định rõ quy tắc doanh thu/chi phí/hoàn hàng theo tài liệu, không suy diễn từ tên cột.
- [ ] Lập EDA ban đầu và kiểm tra dấu hiệu mùa vụ/dị thường trên train.
- [ ] Khóa split, mask, metric và protocol trước khi so sánh phương pháp.
