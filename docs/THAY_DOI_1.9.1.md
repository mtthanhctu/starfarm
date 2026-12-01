# Starfarm 1.9.1: các sửa lỗi sau khi review

Mỗi mục có test hồi quy trong `tests/app/test_review_fixes_191.py` (các test này đều sai trên 1.9.0).
Toàn bộ test: 118 đạt, 2 bỏ qua; `ruff check .` sạch. Kết quả benchmark R1 trên Battambang không đổi
(F1 0.832, P 0.912, R 0.764, `test_rules_reproduce_the_35_benchmark_r1`).

## Tín hiệu đổi mới

| # | Lỗi ở 1.9.0 | Sửa ở 1.9.1 | File |
|---|---|---|---|
| 1 | Khi điểm emergence bằng nhau (không có ngày đăng, corpus nhỏ), `v >= q2` xếp **mọi** practice vào "cao", nên mọi dòng thành "Emerging innovation". | Không có biến thiên thì độ nổi là **"chưa xác định"** (EN: *Undetermined*). Nhãn tín hiệu chỉ còn bậc triển khai, ví dụ "Implemented; emergence undetermined". Giá trị trùng với mức thấp nhất không bao giờ được xếp "cao". Giao diện hiện "—" thay cho 50%. | `agrisignal/agri_signal_engine.py` (`emergence_classes`, `classify`), `international_export.py`, `pipeline.html`, `signals.html` |
| 2 | Văn bản YouTube lưu với `published_at=None` và `source="YouTube"`, nên mọi video bị coi là cùng **một** nguồn. | Lấy `upload_date` làm ngày đăng và tên kênh làm nguồn (`YouTube: <kênh>`). | `src/services/transcribe.py` (`youtube_metadata`), `src/services/pipeline.py` |
| 3 | `detect_text_language` trả về "vi" cho tiếng Khmer, Thái, Trung và câu tiếng Anh ngắn, nên pipeline bỏ qua bước dịch. | Nhận dạng chữ viết theo khối Unicode (`km`, `th`, `lo`, `my`, `zh`, `ja`, `ko`). Văn bản chữ Latin dùng tỉ lệ dấu tiếng Việt (≥ 12% số chữ cái). Bài tiếng Anh chỉ nhắc tên "Cần Thơ" vẫn là `en`. | `src/core/utils.py` |
| 4 | Nguồn không phải tiếng Việt hoặc tiếng Anh đi thẳng vào AgriSignal và cho 0 tín hiệu, không có cảnh báo. | Pipeline **tự dịch sang tiếng Anh** (ghi "automatic" ở bước Translate). Nếu không có dịch vụ dịch thì hiện cảnh báo rõ ràng. | `src/services/pipeline.py` |
| 5 | Câu Khmer (dấu ។) không được tách. | Bộ tách câu nhận thêm ។ ៕ 。！？ | `agri_signal_engine.py` (`sentences`) |
| 6 | "The **use** of drones is still rare" bị coi là drone "đã triển khai". | Từ "use/uses" đứng sau mạo từ hoặc từ hạn định, hoặc đứng trước "of", được hiểu là danh từ và không còn là dấu hiệu áp dụng. | `agri_signal_engine.py` (`_is_noun_use`) |
| 7 | Thiếu "sử dụng", "dùng" đứng riêng: "Nông dân **không sử dụng** drone" chỉ ra "nhắc tới". | Thêm vào danh sách dấu hiệu áp dụng, nên câu trên nay ra "phủ định". | `agri_signal_engine.py` (`IMPL_CUES`) |
| 8 | `num("1,200") = 1.2`, nên độ lớn thay đổi trong văn bản tiếng Anh bị sai. | Đọc đúng cả dấu nghìn kiểu Anh (`1,200`, `1,200.5`) và kiểu Việt (`1.200`, `2,5`). | `agri_signal_engine.py` (`num`) |
| 9 | PRAI-A kiểm tra bằng chuỗi con: "rice" được coi là có trong "price". | Khớp nguyên từ, dùng cùng bộ khớp với engine. | `src/services/signals.py` (`_present`) |

## Bảo mật và độ ổn định

- **XSS**: `transcribe.html` chèn `{{ video_title | safe }}` vào JavaScript; nay dùng `| tojson`.
- **yt-dlp**: thêm `noplaylist` (link có `&list=` trước đây tải cả playlist), giới hạn độ dài video
  (`STARFARM_YT_MAX_MINUTES`, mặc định 120) và dung lượng 500 MB. Link playlist hoặc kênh bị từ chối, kèm thông báo rõ ràng.
- **Whisper**: `model_size` được kiểm tra theo danh sách cho phép (trước đây có thể khiến server tải một model bất kỳ).
  Model được giữ trong bộ nhớ giữa các lần chạy. Pipeline dùng `small` thay cho `base`
  (`STARFARM_WHISPER_MODEL` để đổi). Thư mục tạm chứa audio được xoá hẳn.
- **URL Extractor**: từ chối địa chỉ nội bộ (localhost, 10.x, 169.254.169.254…). Đặt
  `STARFARM_ALLOW_PRIVATE_URLS=true` nếu cần đọc trang intranet. Lưu ý: chưa kiểm tra chuyển hướng (redirect).

## Giao diện

- **Điện thoại**: thêm thanh điều hướng cuộn ngang dưới header; ẩn "Hello, …", huy hiệu và nút Admin Panel trên màn hình nhỏ.
  Trang không còn tràn ngang (390px trên iPhone 13).
- **Pipeline**: gửi nguồn ở **cả ba tab** (trước đây chỉ gửi tab đang mở, phần còn lại bị bỏ mà không báo). Mỗi tab hiện số nguồn đang có.
  Văn bản mẫu chuyển thành nút "Insert an example". Khi mất mạng, trang tự thử lại thay vì đứng yên.
- **Trang Space**: hiện Nguồn, Ngày đăng, link gốc và ngôn ngữ gốc nếu đã dịch. Thông tin còn thiếu được tô màu cam.
  Bảng Entity Summary có dòng thông báo khi trống. Các tab không còn bị cắt chữ.

## Chưa sửa (cần quyết định của nhóm)

- **Đánh giá Battambang**: `battambang.json` và các từ "grew/planted/used…" được xây từ chính 996 đoạn dùng để tính F1.
  Cần tách theo cuộc phỏng vấn và giữ riêng một tập kiểm tra trước khi công bố F1.
- **Endpoint mặc định**: `CONDUCTOR_API_BASE` và `TRANSLATE_API_BASE` vẫn trỏ tới máy chủ bên thứ ba (quockhang.io.vn).
  Với dữ liệu phỏng vấn, nên đặt endpoint riêng trong `.env`.
- **Gold khi phạm vi = toàn bộ Spaces**: chỉ cần người khác thêm văn bản là file Gold không dùng được nữa. Nên dùng "mine_only" khi gán nhãn.
- Chưa giới hạn số lần thử đăng nhập; `/api/capabilities` xem được khi chưa đăng nhập; font Google tải từ bên ngoài; giao diện chỉ có tiếng Anh.
