# Dataset card — Coin Metrics Ethereum

**Trạng thái tham khảo:** Đăng đã chọn lại [DATATHON 2026](datathon-2026-retail.md) cho phần chuỗi thời gian.

- [Nguồn Coin Metrics Community](https://github.com/coinmetrics/data), [CSV Ethereum](https://github.com/coinmetrics/data/blob/master/csv/eth.csv) và [giải thích chỉ số mạng](https://docs.coinmetrics.io/network-data/network-data-overview/transactions/transactions).
- Dữ liệu mạng blockchain thực tế, được Coin Metrics tổng hợp; không diễn giải mọi giao dịch là thanh toán bán lẻ hay người dùng duy nhất.
- Giấy phép [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/); trích dẫn nguồn và ghi rõ điều kiện phi thương mại.
- Chuỗi chính: `TxCnt`, số giao dịch Ethereum mỗi ngày UTC; dự báo ngày tiếp theo. Có thể khảo sát `AdrActCnt`, `FeeTotNtv` hoặc `PriceUSD` sau khi xác minh định nghĩa và thời điểm phát hành.

## Kiểm tra sơ bộ

Đọc CSV nguồn công khai vào bộ nhớ trong phiên, chưa lưu file dự án. Bản phản hồi có 3.952 dòng; trong đó 3.951 dòng có `TxCnt`, trải từ 30/07/2015 đến 23/05/2026. Có 3.951 ngày lịch trong khoảng, không có ngày trùng; min = 0, max = 3.627.491, có 8 ngày bằng 0. Cần kiểm tra ngày trống ngoài khoảng này, ý nghĩa giá trị 0 và snapshot/revision trước khi dùng làm dữ liệu cố định. Không tự coi ngày bằng 0 là thiếu.

## Quy trình dự kiến

Quy trình chi tiết: [tiền xử lý Coin Metrics Ethereum](../quy-trinh-coinmetrics-ethereum.md).

- Đề xuất chia theo ngày của target: train 30/07/2015–31/12/2022, validation năm 2023, test năm 2024; khóa sau audit. Dữ liệu sau 2024 được giữ ngoài bộ đánh giá chính.
- Che MCAR 5% các giá trị quan sát được để so sánh điền khuyết hồi cứu, cùng mask và tập chấm; báo cáo coverage.
- Cuối ngày t dự báo `TxCnt` ngày t+1, chỉ dùng biến đã công bố tại thời điểm ra dự báo; kiểm tra thời điểm sẵn có vì số liệu daily có thể được công bố hoặc sửa sau đó.
- Khảo sát rolling 7/30/90 ngày, ACF/PACF và mùa vụ; xử lý log/Box–Cox phù hợp với giá trị 0. Không áp đặt lịch ngày lễ Việt Nam lên mạng toàn cầu.

## Cần thực hiện

- [ ] Cố định commit/snapshot và checksum trên bytes tải về; ghi cách tái lập, không commit dữ liệu thô.
- [ ] Audit kiểu số, giá trị rỗng/không hữu hạn, ngày trùng/thiếu, 8 giá trị 0 và thời điểm công bố; xác định quy tắc ngày UTC.
- [ ] Kiểm tra các chuỗi phụ, định nghĩa và điều kiện sẵn có trước khi sử dụng trong dự báo hoặc Granger.
- [ ] Hoàn thành EDA và protocol split/mask, sau đó so sánh baseline.
