# Kiểm tra: Starfarm có thật sự dùng AgriSignal 3.5 và các khuyến nghị của 3.5 không?

Phiên bản kiểm tra: Starfarm **1.7.1** so với gói gốc **AgriSignal_STARFARM_v3.5**. Phiên bản sửa: **1.8.0**.

## 1. Kết luận ngắn

| Câu hỏi | Trả lời | Bằng chứng |
|---|---|---|
| Lõi engine 1.7 có đúng là engine 3.5 không? | **Có, giống hệt về hành vi.** | Chạy hai engine trên cùng dữ liệu: mọi đầu ra trùng từng byte (bảng 2). |
| 1.7 đã áp dụng **đủ** các khuyến nghị phương pháp của 3.5 chưa? | **Chưa đủ.** Thiếu 5 điểm, trong đó 1 lỗi phương pháp. | Bảng 3. |
| 1.8.0 đã sửa chưa? | **Đã sửa cả 5**, có test tự động. | `tests/app/test_agrisignal_35_conformance.py` (9 test). |
| Còn gì chưa làm? | Phân tích độ nhạy và `rank_learned` chưa có trên web; bộ lọc học máy chưa thử với mô hình BGE thật ở đây. | Mục 5. |

## 2. Engine: giống hệt 3.5

So sánh mã: `agrisignal/agri_signal_engine.py` khác bản 3.5 chỉ ở phần cache và đường dẫn import (để chạy trong web). Các tệp `evaluation.py`, `international_export.py`, backend transformer, lexicon, dữ liệu Battambang và `verify_classifier.joblib` **giống hệt từng byte**.

So sánh hành vi (chạy cả hai engine, cùng tham số):

| Dữ liệu | Đầu ra | Số dòng | Kết quả |
|---|---|---|---|
| sample_data.csv (tiếng Việt) | đặc trưng / VERIFY | 5 / 4 | Giống hệt |
| sample_data_en.csv (tiếng Anh) | đặc trưng / VERIFY | 5 / 4 | Giống hệt |
| Bộ đơn vị Battambang (pool) | đặc trưng / VERIFY | 929 / 200 | Giống hệt |

Benchmark R1 của 3.5 tái lập đúng trong Starfarm: **F1 0,832 · Precision 0,912 · Recall 0,764** (test tự động). `engine selftest` trả về 0 lỗi.

## 3. Khuyến nghị của 3.5: trước và sau

| # | Khuyến nghị của 3.5 | Trong 1.7.1 | Trong 1.8.0 |
|---|---|---|---|
| 1 | **Hybrid H1**: dùng bộ lọc học máy (BGE-small + đặc trưng luật, hồi quy logistic) làm lớp kiểm tra thứ hai để tăng recall; luật vẫn là quyết định. | Không có trên web (chỉ có trong `research/`). | Có: `run_learned_screen()`; thẻ "Learned screen" ở Signals và kết quả Pipeline; liệt kê tài liệu "learned-only" để người duyệt; đánh dấu tài liệu nằm trong dữ liệu huấn luyện. |
| 2 | **Hai người gán nhãn độc lập**, báo cáo mức đồng thuận trước khi tin F1. | Mẫu Gold chỉ có một cột `gold_verify`; không đo đồng thuận. | Mẫu Gold có `annotator_1`, `annotator_2`, `gold_verify` (đã thống nhất). Báo cáo **Cohen κ**, tỉ lệ đồng thuận, các tài liệu bất đồng; cảnh báo khi chưa đủ hai nhãn. |
| 3 | **Ngày đăng và nguồn** phải là siêu dữ liệu thật của bài; thiếu thì emergence (tăng trưởng, độ mới, xác nhận độc lập) yếu đi. | **Lỗi phương pháp**: khi thiếu ngày đăng, dùng *thời điểm lưu* vào Starfarm; khi thiếu nguồn, dùng *tên người dùng*. Điều này làm sai tăng trưởng và "nguồn độc lập". | Bỏ hai giá trị thay thế; chỉ dùng `published_at` và `source`. Báo cáo độ phủ siêu dữ liệu và cảnh báo rõ trên giao diện. Tệp tải lên: tự nhận cột ngày/nguồn. |
| 4 | Lexicon đi kèm chỉ là **danh sách khởi đầu**; mỗi chương trình cần lexicon riêng. | Chỉ chọn được lexicon đóng gói sẵn. | Admin tải lexicon JSON lên (`practice`, `actor`, `problem`, `result_word`, `place`), có kiểm tra định dạng; dùng được ở Signals, Spaces, Pipeline. |
| 5 | Đánh giá Gold cho **cả luật và bộ học máy** để so sánh. | Chỉ đánh giá luật. | Chọn chế độ `rules`, `learned`, `rules_or_learned`; cảnh báo khi Gold trùng dữ liệu huấn luyện. |

Các khuyến nghị đã có sẵn từ 1.7 và vẫn giữ:

- Gold đánh giá trên **mọi** tài liệu, không chỉ các tài liệu hệ thống chọn. Gold từ chối tệp nếu văn bản đã đổi (`text_sha256`).
- Khoảng tin cậy Wilson 95%.
- Ứng viên chỉ từ ngữ nghĩa không bao giờ thành VERIFY.
- Gộp tin trùng (MinHash).
- Cổng VERIFY điều chỉnh được.
- Kết quả được trình bày là tín hiệu mô tả, không phải bằng chứng tác động.

## 4. Bật bộ lọc học máy (H1)

```bash
uv sync --inexact --extra embeddings
uv run python research/download_models.py     # tải bge-small-en-v1.5 (~130 MB) vào research/models/
uv run starfarm demo                          # thẻ "Learned screen" chuyển sang Ready
```

Nếu chưa cài, giao diện nêu đúng lý do (thiếu extra, chưa tải mô hình, thiếu classifier), các phần khác vẫn chạy.

## 5. Giới hạn cần nói rõ

1. **Bộ lọc học máy chưa được kiểm chứng cho tiếng Việt.** Nó được huấn luyện trên phỏng vấn tiếng Anh ở Battambang, nên điểm trên tin tức tiếng Việt chỉ là gợi ý để duyệt. Muốn dùng làm số liệu, phải gán nhãn Gold tiếng Việt và đánh giá ở chế độ `learned`.
2. Ở môi trường kiểm tra này không tải được mô hình BGE (Hugging Face bị chặn). Bộ lọc học máy được kiểm tra bằng giả lập và qua thông báo trạng thái, **chưa chạy với mô hình thật**. Cần chạy lệnh ở mục 4 trên máy của bạn một lần.
3. **Phân tích độ nhạy** (sensitivity) và xếp hạng `rank_learned` của 3.5 vẫn chỉ có ở dashboard nghiên cứu (`uv run starfarm research`), chưa có trên web.
4. DISCOVER dùng TF-IDF (giống mặc định của 3.5); backend transformer là tùy chọn.

## 6. Tự kiểm tra lại

```bash
uv run pytest tests/app/test_agrisignal_35_conformance.py -v   # 9 test bám theo các điểm ở bảng 3
uv run pytest                                                  # toàn bộ
```
