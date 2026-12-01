# Giải thích mô hình bằng LIME và SHAP (Starfarm 1.9.0)

## 1. Định nghĩa positive / negative: đã có những gì?

**Có định nghĩa, nhưng chưa thành bộ hướng dẫn gán nhãn hoàn chỉnh. Hiện mới có một người gán nhãn.**

### Định nghĩa đang dùng

Định nghĩa nằm trong `research/docs/SEMANTIC_EVALUATION_README.md`, phần nhãn `gold_verify`.

- **Positive (`gold_verify = 1`):** đoạn văn cho thấy một thực hành nông nghiệp **đã được thử, áp dụng hoặc nhân rộng**. Tương ứng với ngưỡng *Pilot* của engine.
- **Negative (`gold_verify = 0`):** chỉ là ý định hoặc kế hoạch, lời khuyên tập huấn, áp dụng thất bại, nhắc lại chuyện cũ mà không mô tả việc thử, hoặc mô tả thói quen sẵn có.
  - Đã ngừng một thực hành là tín hiệu thay đổi, nhưng **không** phải positive cho thực hành đó.
  - Khi không chắc, gán 0.

Cùng tài liệu đó còn có định nghĩa **rộng hơn**, `gold_signal`: có **thay đổi** về thực hành, kể cả đang dự định hoặc đã dừng. Bộ 504/492 dùng `gold_verify`, **không** dùng `gold_signal`.

### Tám loại ghi chú trong bộ 996 đoạn

Mỗi loại ghi chú tương ứng cố định với một nhãn:

| Loại ghi chú (annotator_notes) | Số đoạn | Nhãn |
|---|---|---|
| A focal practice was used or tested… | 380 | 1 |
| Evidence of an observed practice and a change or innovation cue | 62 | 1 |
| Reviewed passage: an agricultural practice or innovation was implemented | 62 | 1 |
| No evidence of an implemented innovation in this passage | 375 | 0 |
| A wish, plan, or hypothetical practice without observed implementation | 60 | 0 |
| Reviewed passage: insufficient evidence of a relevant implemented innovation | 47 | 0 |
| Source color suggests a candidate, but implementation is not evidenced | 8 | 0 |
| No agricultural practice in this passage | 2 | 0 |

### Những gì còn thiếu (cần trước khi đo Kappa với Raphaëlle)

1. **Đơn vị gán nhãn là đoạn văn**, gồm 2–4 câu (trung bình khoảng 300 ký tự), lấy từ 62 cuộc phỏng vấn. Đơn vị không phải là câu.
2. **Chỉ có một người gán nhãn**, chưa đo đồng thuận.
3. **Mức tự tin:** 308 đoạn ghi `confidence=low` (300 trong số đó là "No evidence…"), 677 đoạn `medium`, 11 đoạn `high`.
4. Các ghi chú đều theo mẫu cố định, và luật tái tạo gần đúng các nhóm lớn. Benchmark 3.5 tự cảnh báo: phần lớn nhãn có thể được tạo theo một quy trình giống luật. Vì vậy F1 hiện tại đo **mức khớp với file nhãn này**, chưa phải độ chính xác so với đánh giá độc lập của con người.
5. Chưa có tài liệu hướng dẫn kèm ví dụ và các ca khó (dự định, đã dừng, tập huấn, thói quen sẵn có) cho người gán nhãn thứ hai.
6. "Weak signal" theo nghĩa nghiên cứu dự báo (mới, hiếm, đang nổi) gần với `gold_signal` / DISCOVER hơn là `gold_verify`. Cần chốt với nhóm.

### Các yếu tố đẩy về positive / negative ở cấp từ ngữ

Phần này **đã có từ 1.9.0**.

- **Luật:** các yếu tố đã được viết sẵn trong lexicon và bộ tín hiệu (cue) áp dụng, phủ định, dự định. Trang *Analyze* tô sáng đúng các tín hiệu này.
- **Mô hình học máy:** trước đây không có lời giải thích. Nay có LIME/SHAP cho từng đoạn, và bảng hệ số toàn cục của mô hình TF-IDF (mục 4).

## 2. Đã làm gì

| Thành phần | Tệp |
|---|---|
| LIME và Kernel SHAP theo từ, không phụ thuộc mô hình, có seed cố định | `agrisignal/explain.py` |
| Ba mô hình giải thích được: luật (R1), TF-IDF + hồi quy logistic (S0), lai BGE + đặc trưng luật (H1) | `agrisignal/explain.py`, `src/services/explain.py` |
| Mô hình TF-IDF đi kèm repo (không cần tải về), F1 grouped-CV theo phỏng vấn = 0,814 | `research/models/tfidf_verify.joblib`, `research/train_tfidf_classifier.py` |
| Tab **Signals → Explain (LIME / SHAP)**: tô màu từng từ, biểu đồ từ đẩy về positive/negative, các chỉ số tin cậy, hệ số toàn cục | `src/templates/signals.html` |
| API `POST /api/signals/explain`, `GET /api/signals/explain/models` | `src/routes/signals.py` |
| Script đánh giá: độ trung thực, độ hợp lý so với vùng tô màu của người, độ ổn định, đối chiếu với thư viện chuẩn | `research/explain_eval.py` |
| 9 test | `tests/app/test_explain.py` |

### Cách hoạt động

**Đặc trưng.** Mỗi từ khác nhau (không phân biệt hoa thường) là một đặc trưng. Bỏ một từ nghĩa là bỏ mọi lần xuất hiện của nó. Dấu câu được giữ lại để luật vẫn tách mệnh đề đúng.

**LIME** (Ribeiro và cộng sự, 2016):

- dùng đúng các giá trị mặc định của `LimeTextExplainer`: khoảng cách cosin ×100, kernel mũ với độ rộng 25, ridge với alpha = 1;
- chỉ số **local R²** cho biết mô hình tuyến tính thay thế bắt chước mô hình thật tốt đến đâu quanh đoạn văn đó.

**Kernel SHAP** (Lundberg & Lee, 2017):

- nền (base value) là điểm của đoạn văn rỗng;
- tổng các giá trị SHAP **bằng đúng** điểm của mô hình trừ base;
- với ≤ 11 từ khác nhau, mọi tổ hợp đều được duyệt, nên kết quả là **giá trị Shapley chính xác**;
- với đoạn dài hơn, các tổ hợp được lấy mẫu theo kernel Shapley, có lấy cặp bù.

**Độ trung thực** theo ERASER (DeYoung và cộng sự, 2020), tính AOPC trên 5/10/20/50% số từ:

- *comprehensiveness*: bỏ các từ được xếp hạng cao nhất thì điểm phải giảm **nhiều hơn** khi bỏ ngẫu nhiên cùng số từ;
- *sufficiency*: chỉ giữ các từ đó thì điểm phải **giữ được**, tức giá trị thấp hơn so với chọn ngẫu nhiên.

### Đối chiếu với thư viện chuẩn

Chạy `uv run --with lime --with shap python research/explain_eval.py --crosscheck` trên 20 câu ngắn:

- **SHAP:** khớp `shap.KernelExplainer` (tham số `l1_reg=False`), sai lệch lớn nhất 2,5e-16.
  - Lưu ý: với giá trị mặc định `l1_reg="auto"`, thư viện `shap` có thể bỏ hẳn một từ và gán cho nó giá trị 0. Test của chúng tôi đã phát hiện trường hợp này.
- **LIME:** thứ hạng các từ khớp `lime.LimeTextExplainer` với Spearman trung bình 0,98 (thấp nhất 0,85). Hai bên dùng mẫu ngẫu nhiên khác nhau nên không thể trùng tuyệt đối.

## 3. Kết quả trên Battambang

200 đoạn chọn phân tầng, 600 nhiễu mỗi lần giải thích, seed 0. Kết quả nằm trong `research/explain_output/`.

| Mô hình · phương pháp | Comprehensiveness (ngẫu nhiên) | Sufficiency (ngẫu nhiên) | Tốt hơn ngẫu nhiên | AP so với vùng tô vàng/đỏ (tỉ lệ nền) | LIME so với SHAP (ρ) | Ổn định giữa hai seed (ρ) |
|---|---|---|---|---|---|---|
| Luật · LIME | 0,93 (0,35) | 0,27 (0,87) | 94% | 0,42 (0,21) | 0,30 | 0,24 |
| Luật · SHAP | 0,95 (0,35) | 0,27 (0,88) | 95% | 0,42 (0,21) | 0,30 | 0,23 |
| TF-IDF · LIME | 0,19 (0,04) | −0,11 (0,14) | 100% | 0,48 (0,22) | 0,94 | 0,97 |
| TF-IDF · SHAP | 0,19 (0,04) | −0,12 (0,14) | 100% | 0,49 (0,22) | 0,94 | 0,94 |

Đọc kết quả:

- **Trung thực:** cả hai phương pháp đều vượt xa mức ngẫu nhiên, với cả hai mô hình.
- **Hợp lý:** các từ được xếp hạng cao rơi vào vùng người đã tô vàng/đỏ khoảng **gấp đôi mức ngẫu nhiên** (AP 0,42–0,49 so với nền 0,21–0,22). Mức này trung bình chứ chưa cao: mô hình dựa một phần vào những từ con người không coi là bằng chứng.
- **TF-IDF:** LIME và SHAP gần như đồng ý (ρ 0,94) và ổn định (ρ ≥ 0,94).
- **Luật:** luật chỉ cho ra 0 hoặc 1, nên LIME/SHAP chỉ thấy được những từ mà **thiếu chúng thì quyết định đổi**. Kết quả kém ổn định (ρ khoảng 0,24). Để giải thích luật, nên đọc các tín hiệu được tô sáng ở *Analyze*; LIME/SHAP chỉ bổ sung.
  - Luật chỉ phản ứng (khác hằng số) trên 92 trong 200 đoạn.
- **H1 chưa có trong bảng này,** vì môi trường của tôi không tải được mô hình BGE gốc (bản int8). Đường chạy H1 đã được kiểm tra với một bản BGE fp32 tương đương; mất khoảng 7 giây mỗi phương pháp cho mỗi đoạn. Trên máy bạn, chạy:
  ```bash
  uv sync --inexact --extra embeddings
  uv run python research/download_models.py
  uv run python research/explain_eval.py --models rules,tfidf,hybrid
  ```

## 4. Phát hiện cần báo với nhóm

Phần này rút từ hệ số toàn cục của TF-IDF (giải thích chính xác, vì mô hình tuyến tính) và từ LIME/SHAP của H1.

**Từ đẩy về positive:**

- động từ hành động ở thì quá khứ: *grew, used, harvested, broadcasted, using*;
- mốc thời gian cụ thể: *2023, 2024, September*;
- tên giống lúa: *Sra Ngae*.

**Từ đẩy về negative:**

- mô tả tĩnh: *rice plot, size is, located, photo, picture*;
- mong muốn hoặc giả định: *would, hope, wants to, in case*;
- lời kể gián tiếp: *said, they*.

Nhìn chung, các yếu tố này khớp với định nghĩa: "đã làm" so với "muốn làm" hoặc "chỉ mô tả".

**Các yếu tố giả (artefact) cần lưu ý:**

- **Ngôi kể.** Phỏng vấn Battambang được ghi ở ngôi thứ ba (*he, she*). Từ "we" chỉ xuất hiện trong 15 đoạn, và chỉ 20% số đó là positive (mức trung bình là 51%). Cả TF-IDF lẫn H1 đều đã học "we" là yếu tố **negative**.
  - Hệ quả: transcript YouTube thường là lời kể ngôi thứ nhất ("we started…"), nên các mô hình học máy có thể **chấm thấp một cách hệ thống**. Đây là lý do cụ thể để không dùng điểm học máy làm quyết định trên kho YouTube khi chưa có Gold riêng.
- **Tên giống lúa** (*Sra Ngae*) có trọng số positive lớn nhất. Đây là đặc thù của kho dữ liệu, không chuyển được sang ĐBSCL.

## 5. Cách dùng

1. Chạy `uv run starfarm demo`, rồi mở **Signals → Explain (LIME / SHAP)**.
2. Dán **một đoạn** (tối đa 150 từ khác nhau). Chọn mô hình, phương pháp và số nhiễu (600 là mặc định; 1500 cho kết quả ổn định hơn). Lexicon `battambang` dùng cho luật và H1.
3. Đọc kết quả:
   - xanh = đẩy về positive, đỏ = đẩy về negative;
   - với LIME, xem local R²: dưới khoảng 0,5 thì đọc trọng số thận trọng;
   - với SHAP, tổng các giá trị phải bằng điểm của mô hình;
   - dòng *Faithfulness* phải có nhãn "better than random".
4. Có thể bấm **Use the Analyze text** để lấy đoạn văn đang có ở tab *Analyze*.

## 6. Giới hạn

- Lời giải thích cho biết **mô hình** dựa vào từ nào. Nó không cho biết nhãn đúng hay sai.
- TF-IDF và H1 được huấn luyện trên chính 996 đoạn này và chỉ trên tiếng Anh. Với tiếng Việt, giao diện hiện cảnh báo.
- LIME/SHAP theo từ đơn: chưa tách cụm từ tiếng Việt (ví dụ "sạ cụm" bị tách thành hai âm tiết).
- Đây mới là đánh giá tự động. Muốn công bố độ hợp lý, nên có người đánh giá lời giải thích, hoặc dùng vùng tô màu đã được hai người thống nhất.

## Tài liệu tham khảo

- Ribeiro, Singh, Guestrin (2016). "Why Should I Trust You?": Explaining the Predictions of Any Classifier. KDD.
- Lundberg, Lee (2017). A Unified Approach to Interpreting Model Predictions. NeurIPS.
- DeYoung et al. (2020). ERASER: A Benchmark to Evaluate Rationalized NLP Models. ACL.
