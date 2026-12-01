# Starfarm 1.9.2: nhập nhiều link một lần và đầy đủ dashboard AgriSignal 3.5

1.9.2 = 1.9.1 (đã gồm toàn bộ 1.9.0: Explain LIME/SHAP, learned screen H1, hai người gán nhãn và Cohen κ,
lexicon riêng, báo thiếu ngày/nguồn) + hai phần mới dưới đây. Không có file hay route nào của 1.9.0 bị bỏ.
Toàn bộ test: 129 đạt, 2 bỏ qua (11 test mới trong `tests/app/test_release_192.py`); `ruff check .` sạch.
Benchmark R1 trên Battambang không đổi (F1 0.832, P 0.912, R 0.764).

Giao diện dùng tiếng Anh, kể cả các ví dụ (văn bản mẫu, file link mẫu, corpus mẫu, lexicon mẫu).

## 1. Pipeline: nhập nhiều link từ một file

Trang **Pipeline → Import many links from a file**.

| | Trước (1.9.1) | 1.9.2 |
|---|---|---|
| Cách đưa nguồn | Dán từng link vào ô Web links / YouTube | Tải lên **một file** CSV, Excel, TXT, Markdown hoặc HTML; mọi link trong mọi cột được tìm ra |
| Link YouTube | Chỉ link video; playlist/kênh bị từ chối | Video, `youtu.be`, `shorts`, `embed`, link có `&t=` hoặc `&list=` đều đưa về một dạng chuẩn. **Playlist và kênh** (`/playlist?list=`, `/@kenh`, `/channel/…`) được mở ra thành danh sách video (tối đa N video mỗi playlist, mặc định 25, chỉ đọc danh sách, không tải) |
| Link YouTube dán nhầm vào ô Web links | Bị đọc như một trang web và thất bại | Tự chuyển sang YouTube |
| Trùng lặp | Không kiểm tra giữa hai ô | Bỏ link trùng, báo số link trùng và link không hợp lệ |
| Số nguồn mỗi lần chạy | 50 | **200** (`STARFARM_PIPELINE_MAX_ITEMS`) |
| Tốc độ | Xử lý tuần tự | Trang web và văn bản chạy **song song** (4 cùng lúc, `STARFARM_PIPELINE_WEB_CONCURRENCY`); video YouTube vẫn 1 cùng lúc vì Whisper nặng (`STARFARM_PIPELINE_YOUTUBE_CONCURRENCY`) |

Sau khi nhập, các link hiện trong hai ô để người dùng xem và sửa trước khi bấm **Run pipeline**.
File mẫu tiếng Anh: nút *Download an example file* (6 bài báo tiếng Anh về tưới ướt khô xen kẽ và drone
cho lúa, 3 video YouTube).

Mã: `src/services/links.py` (mới), `src/routes/pipeline.py` (`/api/pipeline/links/import`,
`/api/pipeline/links/example.csv`), `src/services/pipeline.py`, `src/templates/pipeline.html`.

## 2. Signals → Upload corpus = dashboard AgriSignal 3.5

| Tùy chọn của dashboard 3.5 | 1.9.1 | 1.9.2 |
|---|---|---|
| Chọn cột văn bản / ngày đăng / nguồn | Gõ tên cột | **Menu chọn** lấy từ file, tự đoán sẵn, xem trước số dòng và câu đầu; cảnh báo khi không có cột ngày |
| Minimum verified adoption | Cố định Pilot | **Pilot / Implemented** |
| Recent window | Cố định 6 tháng | **3, 4, 6, 9, 12 tháng** |
| Text representation | Chỉ TF-IDF | TF-IDF hoặc **transformer đã tải về** (`research/models/…`, chạy không cần PyTorch) |
| Semantic candidate budget | Cố định 2% | **1%, 2%, 5%** |
| Resolve adoption in the next sentence | Luôn bật | **Bật/tắt** |
| Learned screen | Chỉ ở tab Spaces corpus | Chạy được trên **file vừa tải lên** |
| Adoption × emergence landscape | Không có | **Biểu đồ** mỗi ứng viên (bậc triển khai × độ nổi, kích thước = điểm tín hiệu) + bảng chéo |
| Sensitivity | Không có | Kiểm tra độ nhạy như 3.5: 100 bộ trọng số ngẫu nhiên (Jaccard@k) và chạy lại với cửa sổ 4 và 9 tháng |
| Gold evaluation | Chỉ cho tài liệu đã lưu trong Spaces | Tải **mẫu Gold của chính file này**, gán nhãn hai người, tải lên: P/R/F1, khoảng tin cậy 95%, Cohen κ, danh sách lỗi; chế độ rules / learned / rules OR learned |
| Benchmark 3.5 (996 đơn vị Battambang) | Chỉ trong `research/` | Bảng trong tab **Method** |
| Ví dụ | Văn bản tiếng Việt | Văn bản mẫu, corpus mẫu và lexicon mẫu **tiếng Anh** (có nút tải) |

Mặc định vẫn là giá trị khuyến nghị của 3.5 (Pilot, 6 tháng, TF-IDF, 2%, bật câu kế tiếp), nên kết quả mặc định
giống 1.9.1. Giá trị không hợp lệ bị từ chối kèm thông báo.

Mã: `src/services/signals.py` (`available_backends`, `_settings`, `landscape`, `sensitivity_check`,
`benchmark_table`, `upload_frame`), `src/routes/signals.py` (`/api/signals/upload`, `/upload/columns`,
`/upload/gold-template`, `/upload/evaluate`, `/examples/corpus.csv`, `/examples/lexicon.json`),
`src/templates/signals.html`.

## Giới hạn

- Môi trường kiểm thử không vào được YouTube: phần mở playlist/kênh được kiểm tra bằng giả lập. Cần thử một
  playlist thật trên máy có mạng.
- Transcribe YouTube vẫn cần extra `transcribe` (Whisper) và tốn thời gian: 200 video sẽ chạy nhiều giờ.
  Nên chạy từng đợt 20–50 video.
- Phân tích độ nhạy theo trọng số cần ít nhất 8 ứng viên; cửa sổ thời gian chỉ có tác dụng khi file có ngày đăng.
