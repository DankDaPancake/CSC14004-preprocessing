# UIT-ViSFD

UIT-ViSFD là tập bình luận tiếng Việt về điện thoại. Dữ liệu gốc có điểm sao và nhãn cảm xúc theo khía cạnh. Dự án dùng `comment` làm đầu vào và `n_star` làm nhãn dự báo từ 1 đến 5. Cột `type` xác định split gốc. Ngày đăng và nhãn cảm xúc theo khía cạnh không được đưa vào mô hình. [Kho dữ liệu gốc](https://github.com/LuongPhan/UIT-ViSFD) · [Bản CSV theo revision](https://huggingface.co/datasets/visolex/ViSFD/tree/7923cbb5dd0ae95d8016828accceb70e4a22daa5)

| Split | Số bình luận |
|---|---:|
| Train | 7.786 |
| Dev | 1.112 |
| Test | 2.224 |
| Tổng | 11.122 |

Nhãn 5 sao có 5.185 mẫu trên toàn bộ dữ liệu. Vì số mẫu giữa các mức sao chênh lệch, báo cáo dùng macro-F1 khi chọn mô hình và kèm kết quả theo từng lớp trên test.

Book tải CSV khi thực thi. Phần đánh giá báo song song split test gốc và tập con bỏ chuỗi đã xuất hiện trong train hoặc dev sau làm sạch. Kiểm tra này phát hiện bản trùng theo chuỗi. [Chương khảo sát](../../book/04_text_preprocessing.md) · [Chương đánh giá](../../book/04b_text_representations.md)
