# Starfarm 1.9.3: đánh giá ngoài miền, open vocabulary, sửa lỗi bộ nhớ và ngày tháng

1.9.3 = 1.9.2 (đã gồm toàn bộ AgriSignal 3.5, 1.9.0 và 1.9.1) + các thay đổi dưới đây.
Test: 145 đạt, 2 bỏ qua (thêm `tests/agrisignal/test_scaling_193.py`, `test_open_vocab_193.py`,
`tests/app/test_release_193.py`); `ruff check .` sạch. Benchmark R1 Battambang không đổi (F1 0.832).

## 1. Lỗi bộ nhớ khi corpus lớn (nghiêm trọng)

| | 1.9.2 | 1.9.3 |
|---|---|---|
| `story_novelty_map` | kNN cosine dựng ma trận n × n và TF-IDF dày n × 60.000 | kNN theo khối 512 dòng trên TF-IDF thưa; kết quả trùng bản cũ (996 đơn vị Battambang: thứ hạng giống 100%) |
| Semantic discovery | 20.000 cụm × 60.000 đặc trưng dày ≈ 4,8 GB | Ma trận thưa |
| 11.493 đơn vị VAAS | Bị hệ điều hành kill (hết 8 GB RAM) | 56 giây, 1 CPU |

Web app nhận tới 20.000 tài liệu nên lỗi này làm sập server với corpus thật. File: `agrisignal/agri_signal_engine.py`
(`encode_matrix`, `knn_mean_cosine_distance`).

## 2. Ngày kiểu Việt Nam bị đọc sai

`pd.to_datetime("01/02/2024")` cho ra 2 tháng 1. Mọi ngày có ngày ≤ 12 bị chuyển sang tháng khác, làm sai trục
emergence/recency. Nay `parse_dates` tự nhận cột day-first (có giá trị ngày > 12). Áp dụng cho engine và trang Signals.

## 3. Open vocabulary tiếng Anh (`Settings.open_vocab`)

Khi câu không có practice trong lexicon, practice là cụm danh từ đi với động từ triển khai
("invested in **dryers**", "**new lotus varieties** have been put into production"). Bộ lọc: thể chưa thực hiện
(to/need to/can), danh động từ ("the process of applying"), phủ định tiếng Anh ("no … certified"), tân ngữ chung chung.

- Engine: mặc định **tắt** (để tái lập đúng benchmark 3.5).
- Web app: mặc định **bật**, có ô chọn *Open vocabulary* ở Upload corpus; `STARFARM_OPEN_VOCAB=false` để tắt.

Kết quả (chi tiết: `research/docs/CROSS_CORPUS_EVALUATION.md`):

| | Battambang | VAAS test (bài báo chưa dùng khi phát triển) |
|---|---|---|
| R1 (1.9.2) | 0.832 | **0.156** |
| R1 + open (1.9.3) | 0.821 (khác biệt không có ý nghĩa) | **0.453** (+0.296 [0.257; 0.334]) |

## 4. Đánh giá mới (`research/cross_corpus/`)

Chia VAAS theo bài báo (dev/test), đánh giá chéo hai corpus, kiểm định cặp, đường cong số nhãn cần thiết,
case study emergence trên VAAS có ngày đăng.

## Chưa làm (cần nhóm quyết định)

- Gán nhãn độc lập hai người (~150 đơn vị mỗi corpus) để có κ trước khi công bố F1.
- Giấy phép: `pyproject.toml` ghi "Proprietary"; COLING demo yêu cầu nêu license (đề xuất Apache-2.0, cần đồng ý của tác giả STAR-FRAM).
- Bộ tách câu cắt sau "Mr."/"Ms."/"Dr." (giữ nguyên để không đổi số liệu đã báo cáo).
- Chạy H1 (BGE) trên VAAS ở máy tải được model.
