<div align="center">

<img src="src/static/logo.svg" width="72" alt="Starfarm logo">

# Starfarm

**Telling adopted agricultural innovations from mere mentions — in multilingual news, interviews and videos**

[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)
[![Python 3.11–3.14](https://img.shields.io/badge/python-3.11%E2%80%933.14-3776AB.svg?logo=python&logoColor=white)](pyproject.toml)
[![Version](https://img.shields.io/badge/version-1.9.4-2e7d32.svg)](docs/THAY_DOI_1.9.4.md)
[![FastAPI](https://img.shields.io/badge/FastAPI-server--rendered-009688.svg?logo=fastapi&logoColor=white)](main.py)
[![Docker](https://img.shields.io/badge/docker-CPU%20%7C%20GPU-2496ED.svg?logo=docker&logoColor=white)](docker-compose.yml)
[![COLING 2027 Demo](https://img.shields.io/badge/paper-COLING%202027%20demo-8e24aa.svg)](paper/starfarm_coling2027_demo.pdf)

[English](README.md) · [Tiếng Việt](README.vi.md)

</div>

---

Most text-based monitoring of agricultural innovation counts **how often** a practice is mentioned. But in news, project reports and farmer interviews, most mentions are plans, recommendations, trainings or negations — not evidence that farmers actually use the practice.

**Starfarm** is an open-source web system that ingests web pages, documents and YouTube videos in any language, translates them, extracts entities and **Problem · Practice · Actor · Impact** frames, and decides for every practice whether the text reports it as **negated, mentioned, planned, piloted, implemented or scaled** — together with the evidence for its outcome. Adoption is kept separate from **emergence** (novelty, growth, independent sources, recency), so a heavily discussed practice is never mistaken for an adopted one.

<p align="center">
  <img src="docs/img/signals_text.jpg" width="92%" alt="Analyze Text: four practices in one passage receive four different adoption stages">
  <br><sub><b>Analyze Text.</b> Four practices in one Vietnamese–English passage receive four different stages (Implemented with a 21% result and a comparison baseline, Planned, Negated). Practice and cue are highlighted; actor, place, problem and result spans are listed under each card.</sub>
</p>

## Highlights

- **PRAI-A schema** — adds an **Adoption** axis (a six-stage ladder plus an evidence grade) to Problem–Practice–Actor–Impact extraction. Every decision is a readable rule over a highlighted text span.
- **Open vocabulary** — takes the practice from the noun phrase an adoption verb governs, so the engine works on a new corpus **without a hand-built lexicon**.
- **End-to-end system** — ingest (web, files, up to 200 links, YouTube playlists/channels) → speech recognition → translation → NER → knowledge graph → adoption signals → explanation → double annotation and evaluation.
- **Auditable** — LIME / Kernel SHAP word-level explanations, a learned screen for recall, and an in-app Gold workflow (Cohen's κ, P/R/F1 with Wilson intervals, error list).
- **Runs on a laptop CPU, offline** — one-click demo mode on macOS, Windows and Linux; Docker images for CPU and GPU; one-command VPS deployment with HTTPS.

## Screenshots

<table>
  <tr>
    <td width="50%" align="center"><img src="docs/img/apps.jpg" alt="Apps dashboard"><br><sub><b>Dashboard.</b> NER, YouTube transcriber, URL extractor, translation, Spaces and Innovation Signals, with the installed optional features.</sub></td>
    <td width="50%" align="center"><img src="paper/figures/fig-ner-extraction.png" alt="Named entity recognition"><br><sub><b>NER (GLiNER2).</b> Problem, practice, actor and impact spans in a Vietnamese farmer statement.</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="paper/figures/fig-annotated-document.png" alt="Annotated document in a Space"><br><sub><b>Spaces.</b> A saved document with inline entity annotations and an entity summary.</sub></td>
    <td align="center"><img src="paper/figures/fig-prai-extraction.png" alt="PRAI structured extraction"><br><sub><b>PRAI framework.</b> Structured extraction with GLiNER2 or an LLM, with confidence per item.</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="paper/figures/fig-graph-in-app.png" alt="Knowledge graph in the app"><br><sub><b>Visual graph.</b> Knowledge-graph relations (applies, improves, targets, threatens…) built from the document.</sub></td>
    <td align="center"><img src="paper/figures/fig-adoption-evidence.png" alt="Adoption and evidence tab"><br><sub><b>Adoption &amp; Evidence.</b> Each practice is graded (here: mention only) and every PRAI practice is checked for being a verbatim span (hallucination check).</sub></td>
  </tr>
  <tr>
    <td align="center"><img src="docs/img/signals_corpus.jpg" alt="Signals over a corpus"><br><sub><b>Spaces corpus &amp; Gold F1.</b> VERIFY rows ranked by adoption → evidence → impact, practice emergence, Excel workbook and document-level Gold evaluation.</sub></td>
    <td align="center"><img src="docs/img/space_adoption.jpg" alt="Space adoption view"><br><sub><b>Mention ≠ adoption.</b> A workshop "introduced IoT and drones": both practices are only mentioned (L1), so the document is not VERIFY.</sub></td>
  </tr>
</table>

<details>
<summary><b>Innovation Pipeline (one connected run)</b> — click to expand</summary>
<p align="center"><img src="docs/img/pipeline.jpg" width="420" alt="Innovation Pipeline"></p>
</details>

<details>
<summary><b>Knowledge graph extracted from one farmer statement</b> — click to expand</summary>
<p align="center"><img src="paper/figures/fig-knowledge-graph.png" width="85%" alt="Knowledge graph"></p>
</details>

## How it works

```mermaid
flowchart LR
    A["Sources<br/>web · files · ≤200 links<br/>YouTube videos / playlists"] --> B["Ingest<br/>Trafilatura · Whisper ASR"]
    B --> C["Translate<br/>TranslateGemma / LLM<br/>(non-VI/EN, e.g. Khmer)"]
    C --> D["NER + relations<br/>GLiNER2"]
    D --> E["Spaces +<br/>knowledge graph"]
    E --> F["PRAI frames<br/>GLiNER2 / LLM"]
    F --> G["Adoption engine<br/>AgriSignal 3.5<br/>ladder + evidence"]
    G --> H["Emergence<br/>novelty · growth<br/>sources · recency"]
    H --> I["Signals<br/>VERIFY · DISCOVER<br/>Excel · explanations"]
    I --> J["Gold workflow<br/>2 annotators · κ<br/>P/R/F1 · errors"]
```

**Adoption ladder.** For each sentence the engine finds practices (lexicon, Vietnamese open patterns such as *mô hình X*, or the open-vocabulary extractor) and binds each to the nearest adoption cue within a clause. The cue's verb class gives the stage (*piloted* → Pilot, *scaled up* → Scaled, *applied* → Implemented). Modality is read in the clause before the cue (*sẽ*, *will*, *plans to*, *should*, *if*); negation must be within two words of the cue (so *máy bay **không** người lái* — "drone" — does not negate the sentence). Each hit gets an evidence grade: none, qualitative, a number, or a number with a comparison or control. A document is **VERIFY** when some practice reaches the chosen stage (Pilot by default).

| Stage | −1 Negated | 0 Mention | 1 Planned / recommended | 2 Pilot | 3 Implemented | 4 Scaled |
|---|---|---|---|---|---|---|
| Example | *many households have **not yet applied** biofloc* | *AWD saves water* | *the province **will pilot** drones* | *the cooperative **piloted** thermal cameras* | *HTX Tân Phú **applied** AWD on 120 ha* | *the model was **scaled up** to 5 provinces* |

Stage and evidence tier are combined into a readable **signal level**: L4 implemented/scaled with a quantified outcome · L3 implemented, or piloted with a quantified outcome · L2 pilot · L1 planned, recommended or mention only · L0 negated or discontinued.

**Emergence, kept apart.** Near-duplicate reprints are merged with MinHash; emergence combines percentile ranks of novelty, growth, independent sources and recency. The final label crosses both axes — e.g. *implemented × high emergence = emerging adopted innovation*, *mention × high = weak signal*. Without dates, emergence is reported as *undetermined*, never "high".

| | Keyword emergence | BERTopic | GLiNER2 | INCEpTION | **Starfarm** |
|---|:---:|:---:|:---:|:---:|:---:|
| Adoption stage / factuality | – | – | – | – | ✓ |
| Evidence span and grade | – | – | – | – | ✓ |
| Emergence ranking | ✓ | ✓ | – | – | ✓ |
| Entities, relations | – | – | ✓ | manual | ✓ |
| Web, files, YouTube (ASR) | – | – | – | files | ✓ |
| Translation of any language | – | – | – | – | ✓ |
| Double annotation, κ, P/R/F1 | – | – | – | partial | ✓ |
| Word-level explanations | – | – | – | – | ✓ |
| Runs offline on a CPU | ✓ | ✓ | ✓ | ✓ | ✓ |

## Results

Document-level F1 for VERIFY. VAAS is split **by article** into development and test halves; the open-vocabulary rules were written on the development half only. Brackets: 95% bootstrap intervals over interviews / articles.

| Method | Battambang (in-domain) | VAAS test (held out) |
|---|:---:|:---:|
| Always positive | .672 | .289 |
| R0 rules, generic lexicon | .031 | .102 |
| R1 + Battambang lexicon | **.832** [.80, .86] | .156 [.13, .19] |
| R0 + open vocabulary | .783 [.75, .82] | .449 [.42, .48] |
| **R1 + open vocabulary** | .820 [.79, .85] | **.451** [.42, .48] |
| TF-IDF LR, trained on the other corpus | .709 | .023 |
| TF-IDF LR, in-domain | .826 | .611† |
| BGE + rule features, grouped CV | .850 | .577 |

† trained on the 5,702 VAAS development units.

- Lexicon rules **do not transfer** (0.832 → 0.156): 72% of positive news passages contain no lexicon practice.
- Open vocabulary raises news F1 by **+0.295** [+0.257, +0.332] at no measurable in-domain cost (−0.011 [−0.034, +0.013]).
- A TF-IDF screen needs ~**400** in-domain labels to match the label-free rules; with rule features as inputs, ~**200**.
- On **24 Vietnamese farmer videos** (1,238 passages), lexicon rules verify 2 passages; open-vocabulary rules verify **163 in 23 videos**.
- The rule engine needs about **2 ms per passage** on one CPU core; all 11,493 VAAS passages including emergence take 56 s.

Full reports: [`research/docs/CROSS_CORPUS_EVALUATION.md`](research/docs/CROSS_CORPUS_EVALUATION.md), [`research/docs/BENCHMARK_REPORT.md`](research/docs/BENCHMARK_REPORT.md), [`research/docs/BATTAMBANG_EVALUATION.md`](research/docs/BATTAMBANG_EVALUATION.md).

## Quick start

```bash
git clone https://github.com/<OWNER>/<REPO>.git starfarm
cd starfarm
```

### 1. Demo — no Docker, no database (macOS · Windows · Linux)

Double-click **`start_demo.command`** (macOS), **`start_demo.bat`** (Windows) or run `./start_demo.sh` (Linux). On macOS, the first time, right-click the file and choose **Open**.

The script installs [uv](https://docs.astral.sh/uv/) if needed, installs Starfarm, starts it and opens <http://127.0.0.1:8081>. Log in as `admin` / `adminpassword`. Data is kept in memory and is lost when you stop the server.

```bash
uv sync --extra llm --extra translate --extra research
uv run starfarm demo
```

Without uv (Python 3.11–3.14):

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt      # pins generated from uv.lock
python src/cli.py demo
```

> Never `pip install bson`. The `bson` module comes with `pymongo`; the unrelated PyPI package `bson` breaks MongoDB access. The app checks for this at startup.

### 2. Production with Docker (app + MongoDB + Redis)

```bash
python3 src/cli.py env          # creates .env with a random SECRET_KEY and admin password (printed once)
docker compose up -d --build    # http://localhost:8081
docker compose logs -f app
```

- `STARFARM_EXTRAS=llm,translate,embeddings docker compose up -d --build` builds a small image without PyTorch/NER.
- NVIDIA GPU: `docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --build`.
- MongoDB and Redis listen on `127.0.0.1` only; data lives in named Docker volumes.

### 3. Deploy to a VPS with HTTPS in one command

```bash
./deploy/make-package.sh                       # on your machine -> ../starfarm-deploy.zip
scp ../starfarm-deploy.zip root@<VPS-IP>:/root/
# on the VPS
unzip starfarm-deploy.zip && cd starfarm && sudo ./deploy/setup-vps.sh
```

The script installs Docker, generates `.env` and secrets, and puts Caddy with Let's Encrypt in front of the app. By default it uses the free `<public-ip>.sslip.io` name; `--duckdns name:TOKEN` or `--domain farm.example.edu.vn` use a stable name. See [`deploy/README.md`](deploy/README.md).

### 4. Development (hot reload)

```bash
uv sync --all-extras            # or: make install-full
docker compose up -d mongodb redis
uv run starfarm serve           # or: make dev
```

`make help` lists every shortcut.

## Optional features

The core installs from plain wheels on any machine, including macOS 13. Heavy features are extras; when one is missing, the app keeps running and the dashboard shows the command that enables it (`uv run starfarm check` prints the same list).

| Extra | Enables | Install |
|---|---|---|
| *(core)* | Web app, Spaces, AgriSignal signals, Gold evaluation, URL extraction | `uv sync` |
| `ner` | GLiNER2 entities, relations, PRAI (PyTorch, ~2 GB) | `uv sync --inexact --extra ner` |
| `llm` | LLM suggestions, PRAI "AI Extract", narrative synthesis (DSPy) | `uv sync --inexact --extra llm` |
| `translate` | TranslateGemma translation | `uv sync --inexact --extra translate` |
| `transcribe` | YouTube → Whisper (faster-whisper; MLX on Apple silicon) + ffmpeg | `uv sync --inexact --extra transcribe` |
| `embeddings` | Torch-free BGE/MiniLM embeddings (learned screen, Explain "Hybrid") | `uv sync --inexact --extra embeddings` |
| `research` | Streamlit research dashboard | `uv sync --inexact --extra research` |

**LLM endpoint.** Any OpenAI-compatible server works — a local Ollama, a vLLM server or a hosted gateway:

```bash
# .env
CONDUCTOR_API_BASE=http://localhost:11434/v1     # e.g. Ollama: ollama pull qwen3:8b
CONDUCTOR_MODEL=qwen3:8b
CONDUCTOR_API_KEY=                               # required for hosted providers
CONDUCTOR_FALLBACKS=                             # base|model|key;base|model|key  (tried in order)
```

Check the configuration without starting the app: `uv run starfarm llm-check`. For sensitive material use a local model — the core adoption engine never sends text off the machine.

## Data

| Corpus | Units | Positive | Language / source | Files |
|---|---:|---:|---|---|
| **Battambang** | 996 multi-sentence units, 62 interviews | 50.6% | Cambodian farmer interviews (English translation, pseudonymised) | `research/data/AgriSignal_Battambang_*.csv`, `research/data/STARFARM_gold_verify_semantic_996.csv` |
| **VAAS** | 11,493 units, 707 articles (2021–2025) | 17.1% | Vietnamese agricultural news in English | `research/data/VAAS/` (incl. the fixed article split) |
| **YouTube** | 1,238 passages, 24 videos | silver labels only | Vietnamese farming programmes (ASR → MT) | `research/data/YouTube/` |

A unit is positive when it reports a focal practice as **actually tried or implemented by an identified actor**. Each corpus has a codebook with the same three conditions (practice named, realised, actor) and corpus-specific negatives. The YouTube labels are automatic (rules OR learned screen) — do not report accuracy against them. Blind 150-unit agreement samples and the κ scoring script are in [`research/agreement_sample/`](research/agreement_sample/).

The datasets are provided **for research use only** and are not covered by the Apache License of the code. *.csv files are stored byte-exact (`.gitattributes`) because text hashes are part of the Gold files.

## Reproducing the paper

```bash
uv sync --extra research --extra embeddings
python research/download_models.py                       # BGE-small int8 ONNX (~34 MB, SHA-256 checked)

make benchmark                                           # Battambang benchmark (rules / TF-IDF)
uv run python research/cross_corpus/cross_corpus.py . research/cross_corpus/output
uv run python research/cross_corpus/dev_eval.py . test research/cross_corpus/output
uv run python research/cross_corpus/paired.py . research/cross_corpus/output
uv run python research/cross_corpus/adapt_curve.py . research/cross_corpus/output
uv run python research/explain_eval.py                   # LIME / SHAP faithfulness and plausibility
uv run starfarm research                                 # Streamlit research dashboard
```

Step-by-step commands and expected outputs: [`research/cross_corpus/README.md`](research/cross_corpus/README.md). `research/cross_corpus/output/engine_sha_at_test.txt` records the SHA-256 of the engine used for the reported numbers.

## Project layout

```
main.py                 FastAPI app, lifespan, /healthz, /api/capabilities
src/core/               config, database (Mongo/Redis or in-memory), auth (JWT + Redis sessions), preflight
src/routes/             auth, settings, ner, spaces, signals, pipeline, extract, translate, transcribe
src/services/           ner (GLiNER2), llm (DSPy, fallback providers), signals (AgriSignal bridge),
                        pipeline, prai, explain (LIME/SHAP), translate, transcribe
src/templates/ static/  Jinja2 pages; front-end libraries vendored in static/vendor (works offline)
agrisignal/             AgriSignal 3.5 engine, evaluation, export, classifier, explain, lexicons/
research/               benchmarks, cross-corpus evaluation, agreement samples, datasets, reports
tests/                  app tests (demo mode) + AgriSignal tests
deploy/                 one-command VPS deployment (Docker + Caddy + Let's Encrypt)
paper/                  COLING 2027 demo paper (LaTeX, PDF, figures)
docs/                   deployment guide, integration report, changelogs (Vietnamese), screenshots
```

## Tests

```bash
uv run pytest           # demo mode, no network services needed
uv run ruff check .
```

CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs the tests on Linux, macOS and Windows, then builds the Docker image and checks `/healthz`.

## Security notes

- In production the app refuses to start with a default or short `SECRET_KEY`, or with the default admin password.
- Session cookies are `HttpOnly` and `SameSite=Lax`; set `COOKIE_SECURE=true` behind HTTPS.
- Only a document's author, or an admin, can modify or delete a Space document. Global predicates are admin-only.
- User text is escaped before highlighting; extracted web Markdown is sanitised with DOMPurify.
- API keys are never logged (`llm-check` prints them masked).

## Documentation

| Document | Content |
|---|---|
| [docs/HUONG_DAN_TRIEN_KHAI.md](docs/HUONG_DAN_TRIEN_KHAI.md) | Deployment guide (Vietnamese) |
| [deploy/README.md](deploy/README.md) | VPS deployment with HTTPS (Vietnamese) |
| [docs/BAO_CAO_TICH_HOP.md](docs/BAO_CAO_TICH_HOP.md) | Integration report and research plan (Vietnamese) |
| [docs/GIAI_THICH_LIME_SHAP.md](docs/GIAI_THICH_LIME_SHAP.md) | LIME / SHAP explanations and results (Vietnamese) |
| [docs/KIEM_TRA_TICH_HOP_3.5.md](docs/KIEM_TRA_TICH_HOP_3.5.md) | Audit of AgriSignal 3.5 recommendations (Vietnamese) |
| [docs/THAY_DOI_1.9.4.md](docs/THAY_DOI_1.9.4.md) · [1.9.3](docs/THAY_DOI_1.9.3.md) · [1.9.2](docs/THAY_DOI_1.9.2.md) · [1.9.1](docs/THAY_DOI_1.9.1.md) | Changelogs (Vietnamese) |
| [research/docs/](research/docs/) | AgriSignal README, benchmark, Battambang and cross-corpus evaluations |
| [DESIGN.md](DESIGN.md) | UI design language |

## Citation

If you use Starfarm, please cite:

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

## License

Code: [Apache License 2.0](LICENSE). Third-party components keep their own licenses — see [NOTICE](NOTICE). Datasets under `research/data/`: research use only.

## Acknowledgements

Starfarm combines the **STAR-FRAM** web platform (Quoc-Khang Tran) with the **AgriSignal 3.5** adoption-signal engine. It is developed at the College of ICT, Can Tho University, Vietnam. Starfarm supports SDG 2 (zero hunger) and SDG 13 (climate action) by tracking climate-smart practices.

Contact: Thanh Ma — <mtthanh@ctu.edu.vn>
