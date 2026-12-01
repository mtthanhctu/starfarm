# Triển khai Starfarm lên VPS trong một lệnh

Hai script trong thư mục này lo toàn bộ phần từ "có file zip" đến "có HTTPS chạy được".

| Script | Chạy ở đâu | Việc nó làm |
|---|---|---|
| `make-package.sh` | máy của bạn | Đóng gói dự án thành `starfarm-deploy.zip` (~15 MB), bỏ `.env`, `.venv`, model tải về |
| `setup-vps.sh` | VPS (root) | Cài Docker, tạo `.env` + secret, dựng Caddy + HTTPS, build và chạy |

## 1. Trên máy của bạn

```bash
./deploy/make-package.sh                 # -> ../starfarm-deploy.zip
```

Copy `starfarm-deploy.zip` lên VPS:

```bash
scp starfarm-deploy.zip root@<IP-VPS>:/root/
```

## 2. Trên VPS

```bash
apt-get update && apt-get install -y unzip
unzip starfarm-deploy.zip
cd starfarm
sudo ./deploy/setup-vps.sh
```

Mặc định script dùng tên miền miễn phí `<IP-công-khai>.sslip.io` — không cần mua
domain, không cần cấu hình DNS, Let's Encrypt vẫn cấp chứng chỉ HTTPS.

Kết thúc script in ra URL và mật khẩu admin (chỉ in **một lần**; đồng thời lưu trong
`.env`, quyền `600`).

### Ba chế độ tên miền

```bash
# a) sslip.io, mặc định: https://203.0.113.9.sslip.io
sudo ./deploy/setup-vps.sh

# b) DuckDNS, tên ổn định, script tự cập nhật bản ghi DNS
#    Lấy token tại https://www.duckdns.org (miễn phí, đăng nhập Google/GitHub)
sudo ./deploy/setup-vps.sh --duckdns ten-cua-toi:TOKEN

# c) domain thật đã trỏ A record về IP VPS
sudo ./deploy/setup-vps.sh --domain farm.example.edu.vn

# d) không HTTPS, chỉ http://<IP>:8081 (để xem nhanh; mật khẩu đi dạng rõ)
sudo ./deploy/setup-vps.sh --no-tls
```

Tuỳ chọn thêm: `--email ban@example.com` (Let's Encrypt gửi cảnh báo hết hạn),
`--acme-staging` (dùng CA thử nghiệm, không tính vào hạn mức thật — nên dùng khi test
đi test lại), `--no-cron` (không cài cron cập nhật DuckDNS, xem mục 3).

### DuckDNS tự hết hạn sau 30 ngày

DuckDNS **xoá** subdomain không được cập nhật trong 30 ngày. Nếu tên biến mất thì
website mất luôn và chứng chỉ Let's Encrypt không gia hạn được (gia hạn phải xác thực
qua HTTP trên tên đó).

Vì vậy với `--duckdns`, script cài thêm một job cron của root chạy **04:17 mỗi ngày**:

```
17 4 * * * r=$(curl ... 'https://www.duckdns.org/update?domains=<ten>&token=<TOKEN>&verbose=true' ...); [ "$r" = OK ] || { ...; exit 1; } # starfarm-duckdns-keepalive
```

- Chạy xong script là biết ngay token có đúng không: script gọi thử API một lần và in
  `ok  DuckDNS accepted the token (dry run: OK)`. Nếu token sai, nó cảnh báo `!!` thay vì
  để 30 ngày sau mới phát hiện.
- Chạy lại script bao nhiêu lần cũng chỉ có **một** dòng cron: dòng cũ có nhãn
  `starfarm-duckdns-keepalive` bị gỡ trước khi ghi dòng mới.
- Chạy lại **không** kèm `--duckdns` (ví dụ chuyển sang domain thật) thì job cũ tự bị gỡ.
- Gỡ tay:

```bash
crontab -l | grep -v 'starfarm-duckdns-keepalive' | crontab -   # chạy bằng root
```

- Token nằm trong crontab của root (quyền `600`). Muốn đổi token: chạy lại script với
  `--duckdns <ten>:<TOKEN-MOI>`.

Với `sslip.io` hoặc domain thật thì không cần cron: `sslip.io` suy ra IP từ chính tên
miền, còn domain thật do bạn tự quản lý bản ghi.

## 3. Chạy lại nhiều lần

`setup-vps.sh` idempotent. Chạy lần hai sẽ:

- giữ nguyên `SECRET_KEY` và `ADMIN_PASSWORD` trong `.env` (không đổi mật khẩu admin),
- cập nhật `COOKIE_SECURE`, `STARFARM_BIND`, `WORKERS` theo cấu hình mới,
- cài lại (không nhân đôi) job cron cập nhật DuckDNS nếu chạy với `--duckdns`,
- dựng lại `deploy/Caddyfile`, build lại nếu code đổi, và chờ app healthy.

Đổi từ HTTP sang HTTPS sau này: chạy lại với `--domain ...`; script tự bật
`COOKIE_SECURE=true` và bind app về `127.0.0.1`.

## 4. Sau khi chạy

```bash
docker compose -f docker-compose.yml -f docker-compose.prod.yml logs -f app   # log
docker compose -f docker-compose.yml -f docker-compose.prod.yml ps            # trạng thái
docker compose -f docker-compose.yml -f docker-compose.prod.yml down          # dừng (giữ dữ liệu)

# Sao lưu / khôi phục MongoDB
docker compose exec mongodb mongodump --archive > backup_$(date +%F).archive
docker compose exec -T mongodb mongorestore --archive < backup_2026-11-29.archive
```

Nếu đã `unzip` vào `/root/starfarm`, thêm `sudo` trước các lệnh `docker compose`, hoặc
`sudo usermod -aG docker $USER` rồi đăng nhập lại.

## 5. Cấu hình LLM (AI Suggest / AI Extract / Translate)

Ba nhóm tính năng này gọi `CONDUCTOR_API_BASE` và `TRANSLATE_API_BASE` trong `.env`.
Không cần tự dựng LLM trên VPS: khi bên cung cấp bật server trở lại, chỉ cần hai dòng đó
trỏ đúng là các nút AI hoạt động.

Khi server đó chưa sống, các nút AI báo lỗi rõ ràng trong dưới 1 giây; **mọi thứ khác
vẫn chạy**: NER, Spaces, toàn bộ AgriSignal, Pipeline, Transcribe, Extract URL.

### Dùng một dịch vụ OpenAI-compatible bên ngoài (ví dụ vilao.ai)

Starfarm gọi LLM đúng như OpenAI SDK: `base_url` → `CONDUCTOR_API_BASE`,
`api_key` → `CONDUCTOR_API_KEY`, `model` → `CONDUCTOR_MODEL`. Với đoạn code mẫu

```python
client = OpenAI(api_key="YOUR_API_KEY", base_url="https://api.vilao.ai/v1")
client.chat.completions.create(model="chib/deepseek-v4.1-flash", messages=[...])
```

thì ba dòng tương ứng trong `.env` là:

```bash
CONDUCTOR_API_BASE=https://api.vilao.ai/v1
CONDUCTOR_API_KEY=sk-...
CONDUCTOR_MODEL=chib/deepseek-v4.1-flash
```

Rồi test ngay, không cần khởi động lại app:

```bash
docker compose -f docker-compose.yml -f docker-compose.prod.yml exec app \
  python src/cli.py llm-check
```

Kết quả mong đợi (key KHÔNG in ra đầy đủ, chỉ dạng `sk-abc...wxyz`):

```
providers: 1 (primary only)
  [OK  ] primary     https://api.vilao.ai/v1
         key sk-abc...wxyz  model chib/deepseek-v4.1-flash  412 ms
         reply 'ok'

status   : OK in 413 ms — served by the primary provider
```

Nếu sai, nó nói rõ sai ở đâu: `HTTP 401: ... needs an API key. Set CONDUCTOR_API_KEY in
.env.` (chưa truyền key) hoặc `HTTP 401: the key for primary (...) was rejected
(sk-abc...wxyz). Check the key.` (key sai/hết hạn), hay `primary: ... Name or service not
known` (sai base URL / mạng).

### Tự chuyển sang nhà cung cấp dự phòng (fallback)

Khi server chính chết — hoặc key bị thu hồi, hoặc bị chặn tần suất — Starfarm tự thử
nhà cung cấp tiếp theo thay vì báo lỗi cho người dùng. Khai báo danh sách bằng
`CONDUCTOR_FALLBACKS`, mỗi nhà cung cấp một mục dạng `base|model|key`, các mục cách nhau
bằng `;`:

```bash
# Server của dự án chết thì dùng vilao.ai
CONDUCTOR_API_BASE=https://www-conductor.quockhang.io.vn/v1
CONDUCTOR_FALLBACKS=https://api.vilao.ai/v1|chib/deepseek-v4.1-flash|sk-...

# Hoặc nhiều mục: thử lần lượt a rồi b
CONDUCTOR_FALLBACKS=https://a.example/v1|model-a|key-a;https://b.example/v1|model-b|key-b
```

- Để trống `model` thì Starfarm tự đọc từ `/models`; để trống `key` thì coi như server
  không cần key. Vì vậy chỉ riêng `base` cũng hợp lệ: `https://ollama.local:11434/v1`.
- `|` và `;` không được xuất hiện trong key (hiếm gặp với key của các gateway).
- Nhà cung cấp vừa lỗi được **bỏ qua trong 15 giây** rồi thử lại — sự cố ngắn không làm
  app mắc kẹt ở phương án dự phòng (và không tiêu tiền ở đó) mãi mãi.
- Chỉ các lỗi *thuộc về server* mới chuyển sang mục tiếp theo: không kết nối được, quá
  thời gian, 401/403/404/408/409/425/429, 5xx. Lỗi *thuộc về yêu cầu* (400, 422, không
  parse được đầu ra) thì báo luôn, vì server khác cũng sẽ từ chối y hệt.
- `llm-check` kiểm tra **tất cả** các mục và chỉ rõ mục nào trả lời:

```
providers: 2 (primary + 1 fallback)
  [FAIL] primary     https://www-conductor.quockhang.io.vn/v1
         key <none>  model <unknown>  154 ms
         error Name or service not known
  [OK  ] fallback 1  https://api.vilao.ai/v1
         key sk-a8a...3303  model chib/deepseek-v4.1-flash  451 ms
         reply 'ok'

status   : OK in 606 ms — served by fallback 1
```

  Thêm `--keep-breaker` nếu muốn giữ trạng thái "vừa lỗi" đang có trong tiến trình thay
  vì thử lại mọi mục.

Lưu ý:

- **`top_k` / `min_p` không được gửi mặc định.** Đó là tham số riêng của vLLM; gateway
  như vilao.ai có thể trả HTTP 400 khi gặp field lạ. Chỉ bật khi server thật sự hỗ trợ:
  `CONDUCTOR_SEND_VLLM_PARAMS=1`. `temperature`/`top_p` luôn được gửi (field chuẩn).
- **Model "reasoning"** (như `deepseek-v4.1-flash`) viết phần suy luận vào
  `reasoning_content` trước khi viết `content`. Vì vậy `llm-check` dùng 64 token cho câu
  trả lời thử; nếu `content` vẫn rỗng nó đọc `reasoning_content` để không báo "reply ''".
- litellm mặc định thử lại 3 lần trước khi báo lỗi; Starfarm đặt lại thành 0 để chuyển
  sang mục dự phòng ngay (đổi bằng `CONDUCTOR_NUM_RETRIES`).
- **Translate** dùng `TRANSLATE_API_KEY`, và rơi về `CONDUCTOR_API_KEY` nếu để trống —
  nên nếu dùng chung một nhà cung cấp thì không phải khai hai lần. Khi TranslateGemma
  không sống, bản dịch dùng LLM và cũng đi theo chuỗi dự phòng này.
- Key chỉ có trong `.env` trên VPS (quyền 600). Không commit `.env`, không đưa key vào
  `docker-compose.yml`. Log chỉ hiện dạng che `sk-abc...wxyz`.
- Khi đổi key/model không cần build lại image, chỉ cần `up -d app` để container đọc lại
  `.env`.

Sau khi sửa các dòng đó:

```bash
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d app
```

## 6. Những gì script KHÔNG làm

- Không mở firewall của nhà cung cấp VPS (phải mở 80/443 trong bảng điều khiển của họ).
  Nếu VPS dùng `ufw` và nó đang bật, script tự mở đúng cổng.
- Không cài gì lên host ngoài Docker. Ứng dụng chỉ chạy trong image.
- Không dựng LLM/Translate server.
- Không cấu hình sao lưu định kỳ (xem mục 4).

## 7. Yêu cầu tối thiểu

| | Tối thiểu | Khuyến nghị |
|---|---|---|
| RAM | 4 GB (script tự tạo swap 2 GB nếu dưới 4 GB) | 8 GB (`setup-vps.sh` tự đặt `WORKERS=2`) |
| CPU | 2 vCPU | 4 vCPU |
| Đĩa | 20 GB | 40 GB (image ~3.7 GB + model ~2 GB + dữ liệu) |
| Mạng | Ra được `huggingface.co` lúc build | — |

Nếu VPS không ra được `huggingface.co`, build offline:

```bash
DOWNLOAD_MODELS=0 docker compose -f docker-compose.yml -f docker-compose.prod.yml build app
```

Khi đó Explain "Hybrid" và Evaluate "learned" bị tắt (báo lý do rõ ràng); NER vẫn tải
model lúc chạy lần đầu nên vẫn cần mạng, chỉ không cần lúc build.

## 8. Khi có sự cố

| Hiện tượng | Nguyên nhân thường gặp | Cách xử lý |
|---|---|---|
| `env file .env not found` | Zip cũ thiếu `.env`, hoặc chưa chạy `setup-vps.sh` | Chạy `sudo ./deploy/setup-vps.sh` |
| `port 80 is already in use` | nginx/apache đang chạy | `systemctl stop nginx apache2`, hoặc dùng `--no-tls` |
| Caddy không lấy được chứng chỉ | DNS chưa trỏ về IP, hoặc cổng 80 bị chặn | Kiểm tra `dig +short <tên>`, mở 80 ở firewall nhà cung cấp |
| `too many failed authorizations` | Đã test nhiều lần với CA thật | Thêm `--acme-staging` khi test, bỏ đi khi chạy thật |
| App không healthy | Thiếu RAM | Thêm swap, hoặc giảm `WORKERS=1` |
| Các nút AI báo lỗi kết nối | Server LLM chưa bật | Bình thường; xem mục 5 |
