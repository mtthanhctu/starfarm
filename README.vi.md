<div align="center">

<img src="src/static/logo.svg" width="72" alt="Starfarm logo">

# Starfarm

**Phân biệt đổi mới nông nghiệp đã được áp dụng với những lần chỉ được nhắc tới — trong tin tức, phỏng vấn và video đa ngôn ngữ**

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11–3.14](https://img.shields.io/badge/python-3.11%E2%80%933.14-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)
[![Version](https://img.shields.io/badge/version-1.9.4-2e7d32.svg)](docs/THAY_DOI_1.9.4.md)
[![COLING 2027 Demo](https://img.shields.io/badge/paper-COLING%202027%20demo-8e24aa.svg)](paper/starfarm_coling2027_demo.pdf)

[English](README.md) · [Tiếng Việt](README.vi.md)

</div>

---

Theo dõi đổi mới nông nghiệp từ văn bản thường chỉ đếm **số lần** một kỹ thuật được nhắc tới. Nhưng trong tin tức, báo cáo dự án và phỏng vấn nông dân, phần lớn các lần nhắc là kế hoạch, khuyến nghị, tập huấn hoặc phủ định — không phải bằng chứng rằng nông dân thật sự đã dùng kỹ thuật đó. Trong kho tin tức nông nghiệp Việt Nam của chúng tôi, chỉ 17% đoạn văn mô tả một kỹ thuật đã thật sự được thử hoặc áp dụng.

**Starfarm** là hệ thống web mã nguồn mở: thu thập trang web, tài liệu và video YouTube ở mọi ngôn ngữ, dịch, trích thực thể và khung **Vấn đề · Kỹ thuật · Tác nhân · Tác động (PRAI)**, rồi quyết định với từng kỹ thuật xem văn bản cho biết nó **bị phủ định, chỉ được nhắc, mới là kế hoạch, đang thí điểm, đã triển khai hay đã nhân rộng** — kèm bằng chứng về kết quả. Mức độ áp dụng được tách riêng khỏi **độ nổi lên** (mới lạ, tăng trưởng, số nguồn độc lập, độ gần đây), nên một kỹ thuật được bàn nhiều sẽ không bị nhầm là đã được áp dụng.

<p align="center">
  <img src="docs/img/signals_text.jpg" width="92%" alt="Phân tích văn bản">
  <br><sub><b>Analyze Text.</b> Bốn kỹ thuật trong cùng một đoạn văn nhận bốn bậc khác nhau (Đã triển khai kèm kết quả 21% và đối chứng, Kế hoạch, Phủ định). Kỹ thuật và từ tín hiệu được tô sáng.</sub>
</p>

## Điểm nổi bật

- **Lược đồ PRAI-A**: thêm trục **Áp dụng** (thang 6 bậc + mức bằng chứng) vào trích xuất PRAI. Mọi quyết định là một luật đọc được trên một đoạn văn bản được tô sáng.
- **Từ vựng mở**: lấy kỹ thuật từ cụm danh từ mà động từ áp dụng chi phối, nên chạy được trên kho mới **không cần từ điển viết tay**.
- **Hệ thống trọn vẹn**: thu thập (web, tệp, tới 200 liên kết, playlist/kênh YouTube) → nhận dạng tiếng nói → dịch → NER → đồ thị tri thức → tín hiệu áp dụng → giải thích → gán nhãn đôi và đánh giá.
- **Kiểm chứng được**: giải thích LIME / Kernel SHAP ở mức từ, bộ sàng học máy để tăng recall, quy trình Gold ngay trong ứng dụng (Cohen κ, P/R/F1 với khoảng Wilson, danh sách lỗi).
- **Chạy trên CPU laptop, không cần mạng**: chế độ demo một cú nhấp trên macOS, Windows, Linux; Docker CPU/GPU; triển khai VPS có HTTPS bằng một lệnh.

## Hình ảnh

<table>
  <tr>
    <td width="50%" align="center"><img src="docs/img/apps.jpg" alt="Dashboard"><br><sub><b>Dashboard.</b> Các công cụ NER, chép lời YouTube, trích URL, dịch, Spaces và Innovation Signals.</sub></td>
    <td width="50%" align="center"><img src="paper/figures/fig-ner-extraction.png" alt="NER"><br><sub><b>NER (GLiNER2).</b> Vấn đề, kỹ thuật, tác nhân, tác động trong lời kể của nông dân.</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="paper/figures/fig-annotated-document.png" alt="Tài liệu đã gán nhãn"><br><sub><b>Spaces.</b> Tài liệu lưu trữ với chú thích thực thể ngay trong văn bản.</sub></td>
    <td align="center"><img src="paper/figures/fig-prai-extraction.png" alt="PRAI"><br><sub><b>Khung PRAI.</b> Trích xuất có cấu trúc bằng GLiNER2 hoặc LLM, kèm độ tin cậy.</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="paper/figures/fig-graph-in-app.png" alt="Đồ thị tri thức"><br><sub><b>Đồ thị tri thức.</b> Quan hệ (applies, improves, targets, threatens…) dựng từ tài liệu.</sub></td>
    <td align="center"><img src="paper/figures/fig-adoption-evidence.png" alt="Áp dụng và bằng chứng"><br><sub><b>Adoption &amp; Evidence.</b> Chấm bậc từng kỹ thuật và kiểm tra kỹ thuật PRAI có đúng là một đoạn nguyên văn (chống ảo giác).</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/img/signals_corpus.jpg" alt="Tín hiệu trên kho"><br><sub><b>Spaces corpus &amp; Gold F1.</b> Bảng VERIFY, độ nổi lên, xuất Excel và đánh giá Gold mức tài liệu.</sub></td>
    <td align="center"><img src="docs/img/space_adoption.jpg" alt="Chỉ nhắc tới"><br><sub><b>Nhắc tới ≠ áp dụng.</b> "Hội thảo giới thiệu IoT và drone": cả hai chỉ được nhắc (L1), tài liệu không được VERIFY.</sub></td>
  </tr>
</table>

<details>
<summary><b>Innovation Pipeline</b> (bấm để mở)</summary>
<p align="center"><img src="docs/img/pipeline.jpg" width="420" alt="Innovation Pipeline"></p>
</details>

## Cách hoạt động

```mermaid
flowchart LR
    A["Nguồn<br/>web · tệp · ≤200 liên kết<br/>YouTube"] --> B["Thu thập<br/>Trafilatura · Whisper"]
    B --> C["Dịch<br/>TranslateGemma / LLM"]
    C --> D["NER + quan hệ<br/>GLiNER2"]
    D --> E["Spaces +<br/>đồ thị tri thức"]
    E --> F["Khung PRAI<br/>GLiNER2 / LLM"]
    F --> G["Bộ máy áp dụng<br/>AgriSignal 3.5"]
    G --> H["Độ nổi lên"]
    H --> I["Tín hiệu<br/>VERIFY · DISCOVER"]
    I --> J["Gold: 2 người gán nhãn<br/>κ · P/R/F1"]
```

| Bậc | −1 Phủ định | 0 Chỉ nhắc | 1 Kế hoạch / khuyến nghị | 2 Thí điểm | 3 Đã triển khai | 4 Nhân rộng |
|---|---|---|---|---|---|---|
| Ví dụ | *nhiều hộ **chưa áp dụng** biofloc* | *tưới ngập khô xen kẽ giúp tiết kiệm nước* | *tỉnh **sẽ thí điểm** drone* | *trang trại **đã thí điểm** camera nhiệt* | *HTX Tân Phú **đã áp dụng** AWD trên 120 ha* | *mô hình **được nhân rộng** ra 5 tỉnh* |

Tín hiệu thì/thể (*sẽ, dự kiến, nên, nếu*) chỉ được đọc ở mệnh đề **trước** từ áp dụng; phủ định phải nằm trong hai từ quanh từ áp dụng (nên *máy bay **không** người lái* không làm câu bị phủ định). Mỗi kết quả có mức bằng chứng: không có, định tính, có số liệu, hoặc số liệu kèm so sánh/đối chứng.

## Kết quả

F1 mức tài liệu (VERIFY). VAAS chia **theo bài báo** thành nửa phát triển và nửa kiểm tra; luật từ vựng mở chỉ được viết trên nửa phát triển.

| Phương pháp | Battambang (cùng miền) | VAAS test (giữ riêng) |
|---|:---:|:---:|
| Luôn dương | .672 | .289 |
| R1 + từ điển Battambang | **.832** [.80, .86] | .156 [.13, .19] |
| R0 + từ vựng mở | .783 [.75, .82] | .449 [.42, .48] |
| **R1 + từ vựng mở** | .820 [.79, .85] | **.451** [.42, .48] |
| TF-IDF LR, cùng miền | .826 | .611 |
| BGE + đặc trưng luật, CV theo nhóm | .850 | .577 |

- Luật dựa từ điển **không chuyển miền được** (0.832 → 0.156); từ vựng mở tăng F1 trên tin tức thêm **+0.295** mà không giảm đáng kể trong miền.
- Bộ sàng TF-IDF cần khoảng **400** nhãn trong miền mới bằng luật không cần nhãn; thêm đặc trưng luật thì khoảng **200**.
- Trên **24 video nông dân** (1.238 đoạn): luật từ điển chỉ VERIFY 2 đoạn; luật từ vựng mở VERIFY **163 đoạn trong 23 video**.

Báo cáo đầy đủ: [`research/docs/CROSS_CORPUS_EVALUATION.md`](research/docs/CROSS_CORPUS_EVALUATION.md).

## Bắt đầu nhanh

```bash
git clone https://github.com/<OWNER>/<REPO>.git starfarm
cd starfarm
```

**1. Demo (không Docker, không CSDL):** nhấp đúp `start_demo.command` (macOS), `start_demo.bat` (Windows) hoặc chạy `./start_demo.sh` (Linux). Trình duyệt mở <http://127.0.0.1:8081>, đăng nhập `admin` / `adminpassword`. Hoặc:

```bash
uv sync --extra llm --extra translate --extra research
uv run starfarm demo
```

**2. Production bằng Docker (app + MongoDB + Redis):**

```bash
python3 src/cli.py env          # tạo .env với SECRET_KEY và mật khẩu admin ngẫu nhiên (in một lần)
docker compose up -d --build    # http://localhost:8081
```

**3. Triển khai lên VPS có HTTPS bằng một lệnh:**

```bash
./deploy/make-package.sh                        # trên máy của bạn -> ../starfarm-deploy.zip
scp ../starfarm-deploy.zip root@<IP-VPS>:/root/
# trên VPS
unzip starfarm-deploy.zip && cd starfarm && sudo ./deploy/setup-vps.sh
```

Mặc định dùng tên miền miễn phí `<IP>.sslip.io` với chứng chỉ Let's Encrypt; xem [`deploy/README.md`](deploy/README.md) cho DuckDNS hoặc tên miền riêng. Hướng dẫn chi tiết: [`docs/HUONG_DAN_TRIEN_KHAI.md`](docs/HUONG_DAN_TRIEN_KHAI.md).

**LLM:** bất kỳ máy chủ tương thích OpenAI (Ollama, vLLM, gateway có API key), cấu hình trong `.env` qua `CONDUCTOR_API_BASE`, `CONDUCTOR_MODEL`, `CONDUCTOR_API_KEY`, `CONDUCTOR_FALLBACKS`. Kiểm tra: `uv run starfarm llm-check`.

## Dữ liệu

| Kho | Số đơn vị | Tỷ lệ dương | Nguồn |
|---|---:|---:|---|
| **Battambang** | 996 đơn vị, 62 cuộc phỏng vấn | 50,6% | Phỏng vấn nông dân Campuchia (bản dịch tiếng Anh, đã ẩn danh) |
| **VAAS** | 11.493 đơn vị, 707 bài báo (2021–2025) | 17,1% | Tin nông nghiệp Việt Nam bản tiếng Anh |
| **YouTube** | 1.238 đoạn, 24 video | chỉ nhãn tự động | Chương trình nông nghiệp Việt Nam (ASR → dịch máy) |

Dữ liệu trong `research/data/` chỉ dùng cho mục đích nghiên cứu, không thuộc phạm vi giấy phép Apache của mã nguồn. Lệnh tái tạo số liệu bài báo: xem mục *Reproducing the paper* trong [README.md](README.md#reproducing-the-paper).

## Kiểm thử

```bash
uv run pytest           # chạy ở chế độ demo, không cần dịch vụ mạng
uv run ruff check .
```

## Trích dẫn

```bibtex
@inproceedings{ma2027starfarm,
  title     = {Starfarm: Telling Adopted Agricultural Innovations from Mere Mentions
               in Multilingual News, Interviews and Videos},
  author    = {Ma, Thanh and others},
  booktitle = {Proceedings of COLING 2027: System Demonstrations},
  year      = {2027},
  note      = {Under review}
}
```

## Giấy phép và ghi nhận

Mã nguồn: [Apache License 2.0](LICENSE); thành phần bên thứ ba giữ giấy phép riêng, xem [NOTICE](NOTICE). Starfarm kết hợp nền tảng web **STAR-FRAM** (Quoc-Khang Tran) với bộ máy tín hiệu áp dụng **AgriSignal 3.5**, phát triển tại Trường Công nghệ Thông tin và Truyền thông, Đại học Cần Thơ.

Liên hệ: Mã Trường Thành — <mtthanh@ctu.edu.vn>
