# Starfarm 1.9.4: dữ liệu Drive (Deliverables / STARFARM-150examples), YouTube và chấm đồng thuận

1.9.4 = 1.9.3 + các thay đổi dưới đây. Test: 150 đạt, 2 bỏ qua; `ruff check .` sạch.
Benchmark R1 Battambang không đổi (F1 0.832).

## Kiểm tra dữ liệu Drive (29/11/2026)

| Tập | Trên Drive | So với repo |
|---|---|---|
| 1_Cambodia_Battambang | pool 996 đơn vị, nhãn gold, câu, codebook, mẫu 150 (50 dương / 100 âm), coordinator | Trùng byte với `research/data/` |
| 2_VAAS | 11.493 đơn vị, nhãn gold, codebook, mẫu 150, coordinator | Trùng byte (đã so `STARFARM_gold_verify_VAAS_11493.csv`) |
| 4_YouTube | 1.238 đoạn từ 24 video, nhãn **silver** (tự động, 152 dương), câu, codebook, mẫu 150, coordinator | **Mới**, thêm vào `research/data/YouTube/` (hash văn bản khớp 100%) |
| 3_Evaluation_results | bảng B0–H2 trên Battambang và VAAS (CV 5 fold toàn corpus) | Dùng số BGE/H1 trên VAAS (0.577) cho bài báo |

**Chưa có nhãn người**: cột `annotator_2 (Raphaëlle)` (và `annotator_1` của YouTube) còn trống ở cả 3 coordinator.

## Mới

- `research/agreement_sample/score_agreement.py`: đọc 3 coordinator; khi đã dán nhãn người thì tính Cohen κ
  (mọi cặp nguồn nhãn, Set A và toàn bộ) và P/R/F1 của R0, R1, R0+open, R1+open so với nhãn người,
  có **trọng số theo tỉ lệ lấy mẫu** (mẫu lấy 50 dương + 100 âm theo nhãn file). VAAS chỉ tính trên bài thuộc nửa test.
- `research/cross_corpus/youtube_case_study.py`: R1 xác nhận 2 đoạn; R1+open xác nhận 163 đoạn ở 23/24 video
  (Vitazim, Vian, Bessena, phân bón, giống kháng rầy, chuyển đổi cây trồng).
- `research/cross_corpus/vaas_full_and_errors.py`: R1+open trên toàn VAAS F1 0.464 (để so với bảng CV của nhóm).

## Sửa engine (chế độ open vocabulary)

Lỗi lộ ra trên lời nói tư vấn của YouTube: "**if fertiliser** is applied", "grows **too fast**",
"raises commercial **value**", "**quite a lot**". Cụm danh từ bị động nay dừng ở liên từ điều kiện/thời gian
(if, unless, once, as…); bỏ từ chỉ mức độ và danh từ đo lường (value, amount, dose, yield…).
VAAS test chấm lại: 0.451 (trước 0.453); Battambang 0.820.

## Việc còn lại (người phải làm)

1. Raphaëlle (và một người thứ hai cho YouTube) gán nhãn 3 file `*_agreement_sample_blind.xlsx` (150 đơn vị/tập; Set A = 50 dòng đầu),
   dán vào coordinator, chạy `score_agreement.py`, điền κ vào bài.
2. License, danh sách tác giả, URL demo, video 2 phút, GitHub công khai.
