# Hướng dẫn cài đặt và triển khai Starfarm

Tài liệu này dành cho người cài đặt và vận hành. Starfarm chạy được theo ba cách, từ đơn giản đến đầy đủ:

| Cách | Khi nào dùng | Cần gì | Dữ liệu |
|---|---|---|---|
| **1. Demo** | Trình diễn, chấm bài, thử nhanh | Chỉ cần Internet lần đầu | Lưu trong RAM, mất khi tắt |
| **2. Docker (production)** | Máy chủ phòng thí nghiệm, triển khai thật | Docker Desktop / Docker Engine | MongoDB + Redis, lưu bền |
| **3. Phát triển** | Lập trình, sửa code | uv + Docker (cho CSDL) | MongoDB + Redis |

---

## 1. Chạy Demo: không cần Docker

**macOS:** nhấp đúp `start_demo.command`. Lần đầu macOS sẽ chặn: nhấp chuột phải → **Open** → **Open**.
**Windows:** nhấp đúp `start_demo.bat`.
**Linux:** `./start_demo.sh`.

Script tự cài **uv** (trình quản lý Python của Astral) nếu máy chưa có, rồi cài Starfarm và mở trình duyệt tại <http://127.0.0.1:8081>. Đăng nhập bằng **admin / adminpassword**.

Lần đầu mất khoảng 2–5 phút vì phải tải Python 3.12 và các thư viện. Các lần sau khởi động trong vài giây.

Chạy bằng dòng lệnh, kết quả tương đương:

```bash
uv sync --extra llm --extra translate --extra research
uv run starfarm demo
```

> Chế độ demo dùng MongoDB/Redis giả lập ngay trong tiến trình. Mọi tài liệu Spaces sẽ mất khi tắt server (Ctrl+C). Không dùng chế độ này cho dữ liệu thật.

### Cài bằng pip (nếu không muốn dùng uv)

Cách này cần Python 3.11–3.14:

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # phiên bản đã khoá, giống uv.lock
python src/cli.py demo
```

Nếu cần NER, chạy thêm `pip install -r requirements-ner.txt`. Không cài lẻ từng gói bằng tay, nhất là `bson`.

### Tạo môi trường mới hoàn toàn

```bash
./new_env.sh            # xoá starfarm/.venv cũ, tạo mới bằng Python 3.12, cài bản chuẩn
./new_env.sh --full     # thêm GLiNER2/PyTorch và Whisper (~2–3 GB; Mac Intel không có NER)
source .venv/bin/activate
starfarm demo
```

Hỗ trợ macOS 13 Ventura trở lên.

## 2. Triển khai bằng Docker (khuyên dùng cho máy chủ)

### Bước 1: Cài Docker

- macOS / Windows: [Docker Desktop](https://www.docker.com/products/docker-desktop/).
- Ubuntu: `sudo apt install docker.io docker-compose-v2`.

### Bước 2: Tạo file cấu hình `.env` có khoá bí mật ngẫu nhiên

```bash
python3 src/cli.py env
```

Lệnh in ra mật khẩu admin **một lần duy nhất**. Hãy lưu lại. Không đưa `.env` lên Git.

### Bước 3: Khởi động

```bash
docker compose up -d --build        # bản đầy đủ: NER + LLM + dịch + chép lời
docker compose logs -f app          # xem log; đợi dòng "Application startup complete"
```

Mở <http://localhost:8081>.

| Việc cần làm | Lệnh |
|---|---|
| Image nhẹ, không PyTorch/NER (build nhanh, ~1 GB) | `STARFARM_EXTRAS=llm,translate,embeddings docker compose up -d --build` |
| Có GPU NVIDIA | `docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build` |
| Bật Qdrant | `docker compose --profile vector up -d` |
| Dừng (dữ liệu vẫn giữ) | `docker compose down` |
| Cập nhật code mới | `git pull && docker compose up -d --build` |
| Sao lưu MongoDB | `docker compose exec mongodb mongodump --archive > backup_$(date +%F).archive` |
| Khôi phục MongoDB | `docker compose exec -T mongodb mongorestore --archive < backup_YYYY-MM-DD.archive` |

**Lưu ý vận hành:**

- Lần chạy NER đầu tiên, mô hình GLiNER2 (~1 GB) được tải về volume `model_cache`. Các lần sau không phải tải lại.
- Mỗi worker uvicorn nạp riêng một mô hình NER. Đặt `WORKERS=1` hoặc `2` trong `.env`, tuỳ RAM (mỗi worker cần khoảng 2 GB).
- MongoDB và Redis chỉ mở trên `127.0.0.1`, không lộ ra mạng ngoài.
- Khi đưa lên Internet, đặt Starfarm sau một reverse proxy có HTTPS (Caddy, Nginx…) và đặt `COOKIE_SECURE=true` trong `.env`.

Ví dụ `Caddyfile` (Caddy tự lấy chứng chỉ HTTPS):

```
starfarm.example.edu.vn {
    reverse_proxy 127.0.0.1:8081
}
```

## 3. Môi trường phát triển

```bash
uv sync --all-extras                # đầy đủ, gồm PyTorch + GLiNER2 + Whisper
docker compose up -d mongodb redis
uv run starfarm serve               # http://127.0.0.1:8081, tự tải lại khi sửa code
uv run pytest                       # chạy test
uv run ruff check .                 # kiểm tra code
```

Trên macOS/Linux có thể dùng `make dev`, `make test`, `make help`.

## 4. Cấu hình LLM (cho các nút "AI Suggest", "AI Extract", "Synthesize")

Starfarm gọi bất kỳ máy chủ nào tương thích OpenAI API. Mặc định là máy chủ của dự án (`CONDUCTOR_API_BASE`). Ba lựa chọn:

**a) LLM chạy ngay trên máy Mac (Ollama, miễn phí):**

```bash
brew install ollama && ollama serve &
ollama pull qwen3:8b
```

Rồi thêm vào `.env`:

```
CONDUCTOR_API_BASE=http://localhost:11434/v1
CONDUCTOR_MODEL=qwen3:8b
```

**b) Máy chủ vLLM của dự án:** xem `scripts/serve_gemma4b.sh`.

**c) Dịch vụ trả phí (OpenRouter, DeepSeek…):** đặt `CONDUCTOR_API_BASE`, `CONDUCTOR_MODEL` và `CONDUCTOR_API_KEY`.

Khi LLM không kết nối được, các nút AI báo lỗi rõ ràng. Phần còn lại của app vẫn chạy, kể cả toàn bộ AgriSignal.

## 5. Kiểm tra cài đặt

```bash
uv run starfarm check
```

Lệnh này in ra tính năng nào đã bật và lệnh để bật tính năng còn thiếu. Bảng "Installed features" ở trang Apps cũng hiển thị thông tin tương tự.

Healthcheck dùng cho giám sát: `curl http://localhost:8081/healthz`.

## 6. Innovation Pipeline: chạy liền mạch từ nguồn đến tín hiệu đổi mới

Menu **Pipeline**, hoặc thẻ **Start here** ở trang Apps, chạy toàn bộ chuỗi trong một lần. Kết quả của bước trước là đầu vào của bước sau:

| Bước | Đầu vào | Đầu ra (dùng cho bước sau) |
|---|---|---|
| 1. Ingest | link báo / văn bản / YouTube | văn bản, tiêu đề, ngày đăng, nguồn |
| 2. Translate (tuỳ chọn) | văn bản | văn bản để phân tích |
| 3. NER (GLiNER2) | văn bản | thực thể → thành từ điển cho bước 7 |
| 4. Save to Spaces | văn bản + thực thể | tài liệu Space (ngày/nguồn dùng cho độ nổi) |
| 5. PRAI | tài liệu | Problem / Practice / Actor / Impact |
| 6. KG relations (tuỳ chọn) | thực thể | quan hệ đồ thị tri thức |
| 7. Adoption & evidence | văn bản + thực thể + PRAI | bậc áp dụng, bằng chứng, PRAI-A |
| 8. Innovation signals | mọi tài liệu của lượt chạy (hoặc toàn bộ Spaces) | **VERIFY** (đã áp dụng, có bằng chứng) · **DISCOVER** (đang nổi) · Excel |

Bước nào thiếu công cụ (chưa cài GLiNER2, không kết nối được LLM hay máy dịch) sẽ được **bỏ qua kèm lý do**, và chuỗi vẫn chạy tiếp đến bước 8. Nhập nhiều link (mỗi dòng một link) để so sánh độ nổi giữa các bài.

**Dịch là tuỳ chọn.** AgriSignal đọc trực tiếp tiếng Việt và tiếng Anh. Khi cần dịch:

- máy chủ TranslateGemma (`TRANSLATE_API_BASE`) đang hoạt động thì dùng nó;
- máy chủ đó offline thì app **tự dùng LLM** (`CONDUCTOR_API_BASE`, ví dụ Ollama trên Mac, xem mục 4).

## 7. Quy trình nghiên cứu điển hình

1. **Thu thập:** URL Extractor, YouTube Transcriber hoặc dán văn bản.
2. **NER:** Entity Extractor → **Save to Spaces**.
3. **Mỗi tài liệu Space:**
   - tab **PRAI Framework** → trích PRAI bằng GLiNER2 hoặc LLM;
   - tab **Adoption & Evidence** → **Analyze adoption** và **Ground PRAI practices** (PRAI-A).
4. **Toàn bộ kho:** **Signals → Spaces corpus & Gold F1** → **Run on Spaces**, rồi tải Excel.
5. **Đánh giá:**
   - tải **Gold template**;
   - hai người gán nhãn độc lập vào cột `annotator_1` và `annotator_2` cho **mọi** dòng, rồi ghi kết quả đã thống nhất vào `gold_verify`;
   - tải file lên **Evaluate** để nhận Precision/Recall/F1 kèm khoảng tin cậy 95% và mức đồng thuận Cohen κ; chọn chế độ *Rules*, *Learned screen* hoặc *Rules OR learned*.
   - **Ngày đăng và nguồn**: khi tải tệp corpus lên, nên có cột ngày đăng và nguồn (báo/đơn vị). Thiếu chúng thì Starfarm cảnh báo; trục emergence yếu đi.
   - **Lexicon riêng** (admin): tab **Method → Lexicons**, tải JSON `{"practice": [...], "problem": [...], "actor": [...], "result_word": [...], "place": [...]}`.
   - **Bộ lọc học máy H1** (tuỳ chọn): `uv sync --inexact --extra embeddings` rồi `uv run python research/download_models.py`. Bộ lọc này huấn luyện trên dữ liệu tiếng Anh; với tiếng Việt chỉ dùng để gợi ý duyệt. Chi tiết: [KIEM_TRA_TICH_HOP_3.5.md](KIEM_TRA_TICH_HOP_3.5.md).

   Giữ nguyên các tuỳ chọn (gate, lexicon) từ lúc gán nhãn đến lúc đánh giá.
6. **Benchmark luận văn/bài báo:** `make benchmark` (Battambang), rồi `uv run python research/benchmark_ner_lexicon.py` (cần extra `ner`).

## 8. Xử lý sự cố

| Triệu chứng | Nguyên nhân / cách xử lý |
|---|---|
| Cập nhật bản mới nhưng giao diện không đổi | Server bản cũ vẫn chạy ở một cửa sổ Terminal khác, hoặc trình duyệt còn giữ tab cũ. Xem số phiên bản ở chân trang (ví dụ `v1.7.1`). Từ v1.7.1, `starfarm demo` tự tắt Starfarm cũ trên cùng cổng; hoặc chạy `starfarm stop`, rồi bấm Cmd+Shift+R trên trình duyệt |
| "Translation Server Offline … timed out" | Không kết nối được máy dịch của dự án. Pipeline và Signals không cần dịch. Muốn dịch: bật Ollama và đặt `CONDUCTOR_API_BASE=http://localhost:11434/v1`, `CONDUCTOR_MODEL=qwen3:8b` trong `.env` (mục 4); trang Translate sẽ tự dùng LLM |
| Trình duyệt báo `ERR_CONNECTION_REFUSED` / "127.0.0.1 đã từ chối kết nối" | Server chưa khởi động xong (lần đầu trên Mac có thể mất 10–60 giây) hoặc đã dừng vì lỗi. Từ v1.4, trình duyệt chỉ mở khi server sẵn sàng. Nếu vẫn gặp: xem cửa sổ Terminal; nếu có dòng `!! The server stopped` thì chụp các dòng lỗi phía trên gửi nhóm phát triển |
| Cổng 8081 đang bị chương trình khác dùng | `starfarm demo` tự chuyển sang cổng trống kế tiếp và in địa chỉ mới; hoặc chọn cổng: `starfarm demo --port 8090` |
| `mlx==0.32.4 can't be installed ... macosx_13_0_arm64` (hoặc torch / onnxruntime) | Máy chạy macOS 13 Ventura; các bản mới nhất chỉ hỗ trợ macOS 14+. Từ bản v1.3 các gói này được ghim về bản cuối còn hỗ trợ macOS 13. Dùng v1.3 và chạy `./new_env.sh` |
| `zsh: command not found: starfarm` | Lệnh `uv sync` trước đó bị lỗi nên app chưa được cài. Chạy lại `./new_env.sh` và đọc dòng lỗi đầu tiên |
| `Failed building wheel for bson` / `pkgutil has no attribute find_loader` | Ai đó đã chạy `pip install bson`. Gói `bson` trên PyPI là một dự án khác, đã bỏ, không chạy trên Python 3.14 và làm hỏng pymongo. **Không bao giờ cài nó**: module `bson` đúng đi kèm `pymongo`. Gỡ: `pip uninstall -y bson`, rồi cài bằng `./start_demo.sh` hoặc `uv sync` |
| `Missing packages ... belongs to ANOTHER project` / `No module named 'bson'` | Terminal đang bật `.venv` của một dự án khác (dấu `(.venv)` trước dấu nhắc lệnh). Gõ `deactivate`, rồi `./start_demo.sh`. Starfarm luôn dùng môi trường riêng `starfarm/.venv`; không cần, và không nên, cài lẻ gói nào |
| `Cannot reach MongoDB` | Chưa bật CSDL: `docker compose up -d mongodb redis`, hoặc chạy `uv run starfarm demo` |
| App không khởi động, báo `SECRET_KEY` | Đang ở chế độ production mà thiếu khoá: chạy `python3 src/cli.py env` |
| Đăng nhập xong lại bị đẩy về trang login | Đang dùng `COOKIE_SECURE=true` trên HTTP thường: đặt `COOKIE_SECURE=false` hoặc dùng HTTPS |
| Trang NER báo "GLiNER2 is not installed" | `uv sync --inexact --extra ner` (hoặc build Docker bản đầy đủ) |
| Nút AI báo "LLM server … offline" | Kiểm tra `CONDUCTOR_API_BASE`, xem mục 4 |
| Chép lời YouTube lỗi | Cài `ffmpeg` (`brew install ffmpeg`) và `uv sync --inexact --extra transcribe` |
| macOS chặn `start_demo.command` | Nhấp chuột phải → Open; hoặc `chmod +x start_demo.command` |
