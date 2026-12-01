# Báo cáo tích hợp STAR-FRAM × AgriSignal: nền tảng Starfarm

*Ngày 09/11/2026 · nhánh `integrate-agrisignal`*

## 1. Tóm tắt

Hai bộ code được hợp nhất thành **một nền tảng Starfarm duy nhất**:

- **STAR-FRAM** (`itsquockhang/STAR-FRAM`, commit `f6830a1`, 23/07/2026) giữ vai trò nền tảng web: người dùng, NER bằng GLiNER2, Spaces, đồ thị tri thức, PRAI bằng GLiNER2 và LLM.
- **AgriSignal STARFARM v3.5** trở thành tầng **kiểm chứng "đã áp dụng hay chưa"** và tầng **đánh giá định lượng**.

Kết quả:

1. **PRAI-A**: PRAI có thêm trục **Adoption** và **Evidence**. Mỗi Practice do GLiNER2 hoặc LLM trích ra được kiểm tra ba điều:
   - có nằm nguyên văn trong bài không (chống bịa);
   - là đã triển khai, thí điểm, kế hoạch/khuyến nghị hay phủ định;
   - kết quả có số liệu kèm mốc so sánh hay không.
2. **NER → từ điển luật.** Thực thể GLiNER2 của từng tài liệu tự mở rộng từ điển của AgriSignal. Đây là điểm then chốt, vì benchmark cho thấy **từ điển, chứ không phải luật, là nút thắt** (xem mục 6).
3. **Đánh giá chuẩn mực ngay trong web.** Có Gold template, Precision/Recall/F1 cấp tài liệu kèm khoảng tin cậy Wilson 95%, và danh sách lỗi FP/FN để rà soát.
4. **Triển khai chuyên nghiệp, dễ cài.**
   - Demo một cú nhấp đúp, không cần Docker.
   - Docker Compose cho production.
   - Tính năng nặng (PyTorch, Whisper, LLM) là tuỳ chọn.
   - Phiên bản thư viện được khoá (`uv.lock`).
   - CI chạy trên cả ba hệ điều hành.
5. **Sửa 11 lỗi** của STAR-FRAM, trong đó 1 lỗi logic, 6 lỗi bảo mật/phân quyền và 1 lỗi làm hỏng bản build Docker.

## 2. Vì sao chọn kiến trúc "một nền tảng"

Ba phương án đã được cân nhắc:

| Phương án | Ưu | Nhược | Kết luận |
|---|---|---|---|
| Ghép lỏng (hai app riêng, trao đổi CSV) | Ít sửa code | Hai bộ cài đặt, hai giao diện; không có PRAI-A; dữ liệu lệch nhau | Loại |
| Chuyển hết sang Streamlit | Đơn giản cho nghiên cứu | Mất quản lý người dùng, đồ thị tri thức, đa người dùng | Loại |
| **Một nền tảng FastAPI + engine AgriSignal là thư viện** | Một lần cài, một giao diện; PRAI-A; đánh giá trên chính dữ liệu Spaces; vẫn giữ Streamlit cho nghiên cứu | Phải tái cấu trúc phần lõi | **Chọn** |

Để nền tảng "dễ cài trên Mac và mọi máy", phần lõi chỉ dùng thư viện cài bằng pip thuần (không torch, không GPU). Chế độ **demo** thay MongoDB/Redis bằng bản giả lập trong tiến trình (mongomock-motor, fakeredis), nên chạy được ngay không cần Docker.

## 3. Kiến trúc

```mermaid
flowchart LR
  subgraph Ingest["Thu thập (STAR-FRAM)"]
    URL[URL Extractor<br/>trafilatura]
    YT[YouTube → Whisper]
    TR[TranslateGemma]
  end
  subgraph Extract["Trích xuất (STAR-FRAM)"]
    NER[GLiNER2 NER]
    PRAI[PRAI: GLiNER2 / LLM]
    KG[Quan hệ KG]
  end
  subgraph Verify["Kiểm chứng (AgriSignal)"]
    LEX[Từ điển động<br/>NER + PRAI + lexicon]
    ADO[Thang Adoption<br/>-1 … 4 + modality]
    EVI[Evidence tier 0–3]
    EMG[Emergence<br/>novelty · growth · corroboration]
  end
  subgraph Eval["Đánh giá"]
    GOLD[Gold template]
    F1[P / R / F1 + Wilson CI]
    BENCH[Benchmark Battambang<br/>+ thí nghiệm NER-lexicon]
  end
  URL & YT & TR --> NER --> Spaces[(Spaces<br/>MongoDB)]
  Spaces --> PRAI & KG
  NER --> LEX
  PRAI --> LEX
  LEX --> ADO --> EVI
  ADO --> PRAIA[PRAI-A grounding]
  PRAI --> PRAIA
  EVI --> EMG --> SIG[/signals: VERIFY · DISCOVER · Excel/]
  Spaces --> GOLD --> F1
  SIG --> F1
```

**Tổ chức mã nguồn:**

| Thư mục / file | Nội dung |
|---|---|
| `agrisignal/` | Engine AgriSignal 3.5, đóng gói thành thư viện. Gần như giữ nguyên; chỉ thêm giới hạn bộ nhớ đệm regex cho máy chủ chạy lâu |
| `src/services/signals.py` | Cầu nối: NER/PRAI → từ điển, phân tích tài liệu, PRAI-A, chạy trên kho Spaces, Gold |
| `src/routes/signals.py` | API và trang `/signals`; tab *Adoption & Evidence* trong `space_detail.html` |
| `src/core/appconfig.py` | Ba chế độ demo / development / production và kiểm tra cấu hình an toàn |
| `src/services/llm.py` | Dịch vụ LLM dùng chung (circuit breaker, chạy DSPy trong threadpool, hỗ trợ Ollama/API key) |
| `src/cli.py` | Lệnh `starfarm demo | serve | env | research | check` |
| `research/` | Streamlit, benchmark, dữ liệu Battambang, `benchmark_ner_lexicon.py` |

Mọi lần chạy trên kho Spaces đều **không lưu trạng thái** (engine tất định, backend TF-IDF). Nhờ vậy file Excel, Gold template và lượt đánh giá luôn ứng với cùng một cấu hình, và chạy đúng khi có nhiều worker.

## 4. PRAI-A: đóng góp khoa học

PRAI trả lời câu hỏi *"bài viết nói về vấn đề, biện pháp, tác nhân, tác động nào?"*. PRAI **không** phân biệt được ba câu sau, dù cả ba đều có Practice = "chế phẩm Trichoderma":

| Câu | PRAI | PRAI-A |
|---|---|---|
| "Nông dân Sóc Trăng **đã áp dụng** chế phẩm Trichoderma trên 300 ha, năng suất tăng 15% so với vụ trước." | R = Trichoderma | **Implemented**, evidence 3 (số liệu + mốc so sánh) → **VERIFY** |
| "Sở Nông nghiệp **dự kiến triển khai** chế phẩm Trichoderma trong vụ tới." | R = Trichoderma | **Planned/recommended** → không VERIFY |
| "Nhiều hộ **chưa áp dụng** chế phẩm Trichoderma do thiếu vốn." | R = Trichoderma | **Negated** → rào cản |

PRAI-A còn bắt lỗi đặc thù của LLM. Nếu LLM trả về Practice "phun thuốc bằng drone" nhưng cụm này không có trong bài, hệ thống đánh dấu **Not found in text** (diễn giải lại hoặc bịa). Đây là bộ lọc có thể đo được cho quy tắc *anti-hallucination* mà prompt của STAR-FRAM chỉ yêu cầu suông.

Mọi quyết định đều đọc được: cụm từ triển khai nào được gắn với practice nào, thì/thể nào, con số nào là bằng chứng. Điều này giúp trả lời phản biện "vì sao mô hình kết luận như vậy".

## 5. Lỗi đã sửa trong STAR-FRAM

| # | Mức | Lỗi | Sửa |
|---|---|---|---|
| 1 | Logic | `is_similar_triple()` bị cụt, không có `return` (luôn trả `None`), nên gợi ý quan hệ không bao giờ được đánh dấu "đã có trong bảng" | Hoàn thiện hàm, có test |
| 2 | Build | Dockerfile cài `gliner2` từ nhánh mặc định trên GitHub, nay đã là bản 2.x đổi API, nên image mới build sẽ hỏng | Ghim commit `8f3fc39` (đúng bản app được viết); Docker cài đúng `uv.lock` |
| 3 | Phân quyền | Mọi người dùng đều sửa/xoá được quan hệ, PRAI của tài liệu người khác | Chỉ tác giả hoặc admin |
| 4 | Phân quyền | `/settings/predicates/add_auto` không kiểm tra admin | Chỉ admin |
| 5 | Bảo mật | Ô tìm kiếm Spaces đưa thẳng chuỗi vào `$regex` (ReDoS, lỗi 500) | `re.escape` |
| 6 | Bảo mật | XSS: Markdown từ web được `marked.parse` rồi gán `innerHTML` không lọc | DOMPurify |
| 7 | Bảo mật | XSS: tên quan hệ, gợi ý LLM, truy vấn RAG chèn vào `onclick="…('…')"` | Chuyển sang `data-*` attribute |
| 8 | Bảo mật | `SECRET_KEY` và mật khẩu admin mặc định; cookie không `Secure` | Production từ chối khởi động với giá trị mặc định; `starfarm env` sinh khoá ngẫu nhiên; `COOKIE_SECURE` |
| 9 | Bảo mật | MongoDB/Redis mở cổng ra mọi giao diện mạng, không xác thực | Chỉ bind `127.0.0.1` |
| 10 | Hiệu năng | GLiNER2, Whisper, trafilatura, DSPy chạy đồng bộ trong hàm `async`, chặn toàn bộ server | `run_in_threadpool`; DSPy context đặt trong thread |
| 11 | Vận hành | App không khởi động nếu thiếu torch; giao diện phụ thuộc CDN (không chạy offline) | Import lười, báo tính năng thiếu; vendor JS vào `static/vendor` |

Ngoài ra:

- Gom 4 bản sao danh sách predicate mặc định về một chỗ (`DEFAULT_PREDICATES`).
- Gom các hàm LLM về `src/services/llm.py`.
- Thêm index MongoDB, `/healthz` và `/api/capabilities`.
- Log prompt DSPy chuyển xuống mức DEBUG để không ghi toàn văn tài liệu vào log.

## 6. Kiểm chứng

**Test tự động: 64 đạt, 1 bỏ qua.** Test bị bỏ qua cần tải mô hình MiniLM thật. Bộ test gồm:

- 44 test gốc của AgriSignal;
- 18 test web chạy toàn luồng ở chế độ demo: đăng nhập, phân tích, PRAI-A, phân quyền, XSS, Excel, Gold F1, upload;
- 2 test cho thí nghiệm NER-lexicon.

**Tái lập benchmark Battambang** (996 đơn vị, 62 phỏng vấn):

| Mô hình | F1 | Precision | Recall | Ghi chú |
|---|---|---|---|---|
| R0 luật + từ điển chung | 0.031 | 1.000 | 0.016 | trùng báo cáo gốc |
| **R1 luật + từ điển Battambang** | **0.832** | **0.912** | 0.764 | trùng báo cáo gốc |
| S0 TF-IDF + hồi quy logistic | 0.809 | 0.872 | 0.754 | báo cáo gốc 0.803 (khác phiên bản scikit-learn) |

Từ điển nâng F1 từ 0.03 lên 0.83. Đó là lý do tích hợp NER → từ điển là hướng nghiên cứu đúng.

**Giao diện:** đã chạy server thật ở chế độ demo, thao tác bằng trình duyệt tự động (Playwright) qua toàn bộ trang, không có lỗi JavaScript. Ảnh chụp nằm trong `docs/img/`. Dashboard Streamlit cũng đã chạy thử với dữ liệu mẫu.

**Chưa kiểm chứng trong môi trường build** (môi trường này chặn mạng ngoài PyPI/npm/GitHub):

- build Docker thật (không có Docker daemon);
- MongoDB thật (đã kiểm bằng mongomock);
- mô hình GLiNER2 thật (không tải được từ Hugging Face);
- máy chủ LLM;
- chạy `start_demo.bat` trên Windows.

CI trong `.github/workflows/ci.yml` sẽ kiểm build Docker và ba hệ điều hành ngay lần push đầu tiên. **Nên chạy `make install-full && make dev` trên một máy Mac để thử NER thật trước khi triển khai.**

## 7. Kế hoạch nghiên cứu đề xuất

**Câu hỏi nghiên cứu:**

- **RQ1 – Từ điển tự động.** Thực thể GLiNER2 có thay được từ điển làm tay không? So sánh N1/N1-cf với R1 bằng `research/benchmark_ner_lexicon.py`.
  - Giả thuyết: N1 > R0 rất xa; N2 (cả hai từ điển) ≥ R1 về recall.
  - **N1-cf** (từ điển lấy từ các phỏng vấn khác) là thước đo trung thực cho dữ liệu mới.
- **RQ2 – PRAI-A giảm ảo giác.** Bao nhiêu % Practice do LLM trích ra *không có trong văn bản*, hoặc chỉ là kế hoạch/khuyến nghị?
  - So sánh GLiNER2 với LLM trên cùng tài liệu Spaces.
  - Chỉ số: tỉ lệ `not_in_text`; tỉ lệ planned/negated trong các Practice được coi là "đổi mới".
- **RQ3 – Lai luật + học máy.** Theo báo cáo gốc, H1 (BGE + đặc trưng luật) đạt 0.844 nhưng chưa phân biệt được thống kê với R1.
  - Trên dữ liệu tiếng Việt từ Spaces, cần lặp lại với mô hình đa ngôn ngữ (multilingual-e5, BGE-M3).

**Thiết kế gán nhãn**, để F1 có giá trị công bố:

1. Lấy mẫu khoảng 150–300 tài liệu Spaces tiếng Việt, phân tầng theo nguồn (báo, phỏng vấn, YouTube).
2. Hai người gán `gold_verify` độc lập theo định nghĩa đã đóng băng: thí điểm trở lên = 1. Tính Cohen's κ, rồi thống nhất các chỗ bất đồng.
3. Tách tập phát triển và tập kiểm tra *theo nguồn/phỏng vấn*. Chỉ chỉnh từ điển và luật trên tập phát triển.
4. Báo cáo P/R/F1 kèm khoảng tin cậy (Wilson cho trong web; bootstrap theo nhóm trong script), và so sánh cặp bằng bootstrap.

**Lưu ý trung thực** (cũng là lưu ý của báo cáo AgriSignal): nhãn Battambang hiện có nhiều dấu hiệu được sinh bằng quy trình giống luật. Vì vậy F1 trên tập đó đo *mức đồng thuận với file nhãn*, chưa phải độ chính xác so với chuyên gia độc lập. Bộ nhãn tiếng Việt độc lập ở bước 2 là đóng góp quan trọng nhất cho bài báo.

## 8. Việc nên làm tiếp

> Cập nhật v1.8.0: đã đối chiếu từng khuyến nghị của AgriSignal 3.5. Xem [KIEM_TRA_TICH_HOP_3.5.md](KIEM_TRA_TICH_HOP_3.5.md). Đã có trên web: bộ lọc học máy H1, Cohen κ cho hai người gán nhãn, tải lexicon riêng, đánh giá Gold theo chế độ luật/học máy. Ngày đăng và nguồn không còn bị thay bằng thời điểm lưu hay tên người dùng.

1. Thử NER thật trên Mac (`make install-full`), chạy `benchmark_ner_lexicon.py --model gliner2-base-v1`, rồi đưa kết quả vào báo cáo.
2. Mở rộng `agrisignal/lexicons/` thành bộ từ điển tiếng Việt cho ĐBSCL, do chuyên gia nông học rà soát (AGROVOC làm gốc).
3. Thêm trường `source_url` và ngày xuất bản khi lưu tài liệu từ URL Extractor vào Spaces, để trục emergence (tăng trưởng, độ mới) có ý nghĩa.
4. Huấn luyện lại `research/models/verify_classifier.joblib` bằng scikit-learn hiện tại (`research/train_verify_classifier.py`). File cũ được tạo bằng scikit-learn 1.8 và vẫn nạp được, kèm cảnh báo.
5. Đưa Qdrant vào sử dụng thật: tìm tài liệu theo truy vấn RAG đã sinh trong Settings.
