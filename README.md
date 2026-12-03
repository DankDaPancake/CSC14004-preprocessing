# Đồ án cá nhân — Tiền xử lý dữ liệu

**Sinh viên:** Lý Huỳnh Minh Đăng · **MSSV:** 24127272

[Jupyter Book công khai](https://dankdapancake.github.io/CSC14004-preprocessing/)

Phần chuỗi thời gian khảo sát `Revenue` theo ngày của dữ liệu DATATHON 2026 mô phỏng một doanh nghiệp thương mại điện tử thời trang Việt Nam. Phần văn bản dùng [UIT-ViSFD](https://huggingface.co/datasets/visolex/ViSFD) để dự báo số sao từ nội dung đánh giá điện thoại.

Nguồn: [DATATHON 2026](https://www.kaggle.com/competitions/datathon-2026-round-1), [đề bài](https://hcmus-cs-ta.github.io/lab-book/data-mining/projects/preprocessing/). Dữ liệu đã giải nén trong `datathon-2026-round-1/`, không đưa dữ liệu thô vào Git. [Dataset card](docs/dataset-cards/datathon-2026-retail.md) có checksum và các điểm cần xác minh.

[Dataset card UIT-ViSFD](docs/dataset-cards/uit-visfd.md) ghi nguồn, nhãn và cách chia dữ liệu.

## Chuẩn bị dữ liệu

1. Đăng nhập vào [trang dữ liệu cuộc thi](https://www.kaggle.com/competitions/datathon-2026-round-1/data), xem và chấp nhận điều khoản nếu trang yêu cầu.
2. Sau khi cài môi trường ở mục dưới, xác thực Kaggle CLI theo hướng dẫn chính thức, ví dụ `.\.venv\Scripts\python -m kaggle auth login`. Không ghi token vào notebook, repo hay log.
3. Khi build, notebook gọi `src/data_access.py`: nếu `datathon-2026-round-1/sales.csv` đã có và đúng checksum thì dùng lại; nếu chưa có thì gọi Kaggle CLI tải file vào vùng tạm và xác minh SHA-256 trước khi dùng. Nếu không có quyền truy cập hoặc checksum không khớp thì báo lỗi, không tự thay file khác.
4. Có thể nhập file chính thức thủ công vào `datathon-2026-round-1/sales.csv`; kiểm tra bằng `Get-FileHash .\datathon-2026-round-1\sales.csv -Algorithm SHA256`. Bản dùng trong dự án có SHA-256 `081d539f50d41f202edfb064a2cf218d44e3ac1429c6c34fd1869ae060aa882d`. Nếu khác, dừng và kiểm tra phiên bản hoặc kiểu xuống dòng.

Đường tải tự động đã được kiểm thử bằng tài khoản có quyền: file trả về khớp checksum với bản đã dùng. Khi build trên máy khác, tài khoản chạy build cần có quyền truy cập cuộc thi. Không chia sẻ lại file dữ liệu khi chưa xác định quyền sử dụng.

## Cài môi trường trên Windows

Trong PowerShell tại thư mục dự án, với Python 3.12:

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m ipykernel install --prefix .venv --name python3 --display-name "Python (DATATHON)"
.\.venv\Scripts\python -m unittest discover -s tests
.\.venv\Scripts\jupyter-book build book --all
```

Sau khi build, mở `book/_build/html/index.html`. Các chương UIT-ViSFD trình bày làm sạch, so sánh biểu diễn và đánh giá test hồi cứu. Word2Vec skip-gram được tự cài bằng NumPy. Chương nâng cao dùng Sentence Transformers với PyTorch CPU và tải checkpoint ghim revision vào cache Hugging Face khi cần. Manifest có index wheel PyTorch CPU. Book xác minh SHA-256 của CSV UIT-ViSFD và lưu cache ở `data/raw/ViSFD.csv`. WordNet được tải vào `data/nltk_data` nếu thiếu. Bản HTML công khai được xuất bản từ nhánh `gh-pages`. [Protocol đánh giá](docs/evaluation-protocol.md)
