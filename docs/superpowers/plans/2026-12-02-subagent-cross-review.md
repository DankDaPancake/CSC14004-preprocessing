# Phân công subagents và chấm chéo

> Thực thi theo hướng dẫn dispatching-parallel-agents và subagent-driven-development. Mỗi lượt review là một nhiệm vụ mới, đọc bản đã hoàn thành của người khác.

**Mục tiêu:** Thay các thư viện ngoài danh sách của TA, chấm chéo từng phần và nghiệm thu một bản Book tích hợp.

**Căn cứ:** [Kế hoạch tuân thủ thư viện](2026-12-02-library-compliance.md) và [ma trận yêu cầu](../../requirements-matrix.md). Phillips–Perron đã thay arch và sẽ được kiểm tra lại ở vòng tích hợp.

**Phạm vi:** CSC14004-preprocessing. Hiện là thư mục thường, nên phân quyền file theo từng agent trong workspace chung. Mỗi agent dùng venv riêng khi cần cài gói hoặc chạy notebook. Build kiểm tra phải có thư mục output riêng.

## Đợt 1 · Ba nhiệm vụ triển khai chạy song song

| Agent | Phần phụ trách | Đầu ra và điều kiện bàn giao |
|---|---|---|
| A · Tokenizer | src/text_representations.py, book/04_text_preprocessing.md, tests/test_text_preprocessing.py | Chuẩn hóa nltk_words(text) trả list[str]. Bỏ Underthesea khỏi module và chương EDA. Kiểm tra dấu tiếng Việt, dấu câu, đầu vào rỗng, vocab và OOV dev. |
| B · Word2Vec | src/word2vec.py, tests/test_word2vec.py | Tự cài SGNS bằng NumPy. Viết lớp MeanWord2Vec dùng tokenizer được truyền vào. Kiểm tra gradient có ID lặp, seed, vocab chỉ học từ X khi fit, vector 0 cho mẫu không có token đã học. Bàn giao cách import và cấu hình mẫu cho 04b. |
| C · Sentence Transformer | book/04c_sentence_transformer.md | Bỏ ONNX, dùng sentence-transformers trên PyTorch CPU với checkpoint và revision đã chốt. Dùng nltk_words cho TF-IDF. Giữ chung mẫu phân tầng và xuất các chỉ số theo kế hoạch. Bàn giao cặp phiên bản, lệnh cài và thời gian chạy. |
| GPT‑6.2 Sol · Điều phối | requirements.txt, book/04b_text_representations.md, tài liệu và cấu hình build | Chốt hợp đồng trước khi chạy. Hợp nhất dependency, notebook và báo cáo. Giữ quyền sửa manifest và chạy Book chính. |

- [x] Chốt nltk_words(text) và giao diện Word2Vec nhận tokenizer trước khi tích hợp.
- [x] A chuyển tokenizer, B bàn giao lớp mới, C chạy Transformer trên CPU. Điều phối viên xóa lớp và alias cũ rồi nối 04b vào lớp mới.
- [x] Nhận bằng chứng triển khai từ ba agent. Chạy Word2Vec và cả bảng so sánh chỉ trên train/dev trước khi mở ô test.

## Đợt 2 · Chấm chéo chỉ đọc

| Người chấm | Bản chấm | Câu hỏi bắt buộc |
|---|---|---|
| A → B | Word2Vec | Cặp dương và negative sampling có đúng không? Gradient có cộng đúng với ID lặp? Từ dev có vô tình lọt vocab không? |
| B → C | Sentence Transformer | Hai pipeline có dùng đúng cùng train/dev? Revision, thư viện, backend CPU và số chiều có thể tái lập không? Số đo có cùng ý nghĩa được mô tả không? |
| C → A | Tokenizer | Còn import Underthesea không? Vocab và OOV có dùng bộ từ vựng train không? Ví dụ tiếng Việt có nhất quán với quy tắc làm sạch và tokenizer không? |

- [x] Hoàn thành ba lượt chấm chỉ đọc. Mỗi lượt báo mức độ, vị trí và kết quả kiểm tra.
- [x] Kiểm chứng các mục P0/P1, gồm runtime CPU của 04c. Điều phối viên xử lý các góp ý tài liệu P2 có ảnh hưởng đến diễn giải.

## Đợt 3 · Hợp nhất và nghiệm thu

- [x] GPT‑6.2 Sol tích hợp cả ba phần, bỏ gói cũ khỏi requirements và kiểm tra import của toàn Book. BoW được chọn trên dev trước lần đánh giá test hồi cứu.
- [x] Cài đúng phiên bản trong venv Python 3.12 sạch. 36 unittest và pip check đạt. Build đủ 8 notebook, cập nhật báo cáo và xác minh 12 trang HTML không lộ đường dẫn máy và không thiếu tài nguyên tương đối.
- [x] Reviewer độc lập đã kiểm tra bản tích hợp theo rubric. Không phát hiện P0/P1 trong phần đã kiểm chứng. Build khi thiếu CSV DATATHON và URL Pages được theo dõi riêng.
- [ ] Bàn giao theo phase 5 khi có thông tin repo, họ tên và MSSV. Xuất bản khi được giao thực hiện.

## Biên bản kiểm tra

- **A → B:** Đạt. Đối chiếu SGNS với phép tính độc lập, gồm chỉ số trùng, sampling có hoàn lại, seed và OOV. Kiểm thử hiện có chưa khóa riêng số mũ 0,75, nhưng phép kiểm tra độc lập đã xác minh hành vi này.
- **B → C:** Đạt với kiểm tra bổ sung của C. B xác nhận split, checkpoint, tham số CPU và kiểm tra riêng nhánh TF-IDF. C chạy đủ hai nhánh trên CPU. Đã bổ sung diễn giải sự khác biệt giữa cụm và dự đoán sao trong 04c.
- **C → A:** Đạt. Kiểm tra Unicode, mã máy, OOV dev và BPE fit trên train. Đã bổ sung chú thích rằng EDA giữ cách mã hóa Unicode nguồn, trong khi đầu vào mô hình được chuẩn hóa NFC.
- **Reviewer tích hợp:** Không phát hiện vấn đề P0 liên quan whitelist, thuật toán hoặc dùng test. Ba mục P2 được xử lý là công thức Phillips–Perron Z-t, định nghĩa coverage và diễn giải thí nghiệm Transformer.
