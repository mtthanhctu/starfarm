# STAR-FARM AgriSignal Intelligence Dashboard 3.5

An English-language Streamlit research dashboard for finding agricultural innovation **signals** in reports, news, interviews and field notes. VERIFY lists detected adoption; DISCOVER independently ranks emerging-practice candidates, including candidates that also appear in VERIFY. This is a research prototype, not a verified measure of agricultural impact.

Runs locally on macOS, Windows and Linux (Python 3.10–3.12, pure-Python/pip dependencies — no compiled toolchain needed on Mac). On first launch of `run_mac.command`, macOS Gatekeeper may say it "cannot verify the developer" — right-click (or Control-click) the file and choose **Open** once to allow it; after that it opens normally.

## Quick start

Use Python 3.10–3.12. Unzip the archive, open a terminal inside `AgriSignal_STARFARM_v3`, then:

```bash
python -m venv .venv
# macOS/Linux: source .venv/bin/activate
# Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

Alternatively, double-click `run_mac.command` or `run_windows.bat` (Python must already be installed). Open the localhost URL printed by Streamlit. The app runs locally: the ZIP is not a deployed public website.

The default TF-IDF backend runs without a model download. For BERT-family embeddings, double-click `run_mac_bert.command` (or `run_windows_bert.bat`), or install `requirements-semantic.txt` in the virtual environment, then pick a model under **Text representation** in the sidebar. The first use of each model downloads it once (see sizes below). If a model cannot be loaded, the dashboard says why and runs on TF-IDF instead. Semantic-only phrase candidates are always human-review DISCOVER items, never automatically promoted to VERIFY.

## Choosing an embedding model

| Model | Language | Size (approx.) | Notes |
|---|---|---|---|
| BGE small (`BAAI/bge-small-en-v1.5`) | English | 130 MB | Fastest; good first try on a laptop |
| **BGE base** (`BAAI/bge-base-en-v1.5`) | English | 440 MB | Suggested starting point for an English corpus |
| MPNet base (`sentence-transformers/all-mpnet-base-v2`) | English | 420 MB | General-purpose English encoder |
| E5 base v2 (`intfloat/e5-base-v2`) | English | 440 MB | The required `query: ` prefix is added automatically |
| Multilingual E5 base (`intfloat/multilingual-e5-base`) | Many | 1.1 GB | For corpora mixing English with Vietnamese/Khmer |
| BGE-M3 (`BAAI/bge-m3`) | 100+ | 2.2 GB | Heaviest; broadest language coverage |
| MiniLM multilingual (legacy default) | Many | 470 MB | The v3.0/v3.1 default (2021) |

`python agri_signal_engine.py --list-models` prints the same list; `--embed-model <id-or-folder>` selects one on the command line, and the sidebar accepts any Hugging Face id or a local folder (for offline use).

**What an embedding model changes, and what it doesn't.**
- It changes DISCOVER: semantic discovery of practice phrases that are not in the lexicon, and the novelty score.
- It does **not** change VERIFY. VERIFY comes from the lexicon plus adoption cues and modality, and semantic-only candidates are excluded from it by design (a unit test checks that VERIFY is identical with and without a BERT backend). It therefore does **not** change the Gold-evaluation F1, so that F1 cannot tell you which model is better.
- English-only models embed Vietnamese/Khmer text poorly. With one selected, Vietnamese lexicon terms are left out of the semantic prototype. Use a multilingual model for mixed-language corpora.
- Nothing here is trained on agriculture. Which model is best for your corpus is an empirical question. To compare, run the same corpus with two backends and read the DISCOVER rows whose practice source is "Semantic candidate": count how many are real practices and how many are awkward fragments. That review is the only meaningful benchmark this tool offers for the embedding layer.
- Long documents are truncated to each model's input limit when novelty is computed (about 128 tokens for MiniLM, 384 to 512 for MPNet/BGE/E5).

## Input and analysis

Upload UTF-8 CSV or XLSX with one document per row and a text column. A publication date and independent-source column are recommended. Two five-document examples are bundled (English, Cambodia-style reporting; and the original Vietnamese corpus this engine was first regression-tested against) — useful to see the workflow, but neither is a validation dataset. Optional lexicon JSON adds terms under the same keys shown in the downloadable lexicon example; upload does not mutate the bundled code or dictionary.

**On the bundled lexicon:** it is a hand-built starter list, not sourced from an established agricultural thesaurus (e.g. FAO AGROVOC, CABI, or a CGIAR ontology) and not reviewed by a domain expert for any specific program or geography. It will always miss real phrasings — that is normal for an exact-phrase lexicon, not a defect to chase away entirely. Two things bound the damage: DISCOVER's semantic-similarity layer catches many candidates the exact lexicon misses (always flagged for human review, never auto-promoted to VERIFY), and the lexicon-JSON upload lets a program's own agronomist or M&E lead add the exact practice/problem/result terms for your crops and interventions without touching code. Treat the shipped list as a draft to extend, not a finished taxonomy.

The extraction template is `Actor / Place · Problem · Practice · Adoption · Result / Evidence`. The interface highlights extracted text, explains the adoption decision and evidence tier, and displays two 0–100 descriptive scores: template coverage and balanced signal score. Neither is a probability of truth, nor proof that a practice caused a result. VERIFY ranking is lexicographic (adoption, evidence, impact, completeness, emergence), without hand-picked feature weights. Discovery assesses corpus-relative novelty, growth, corroboration and recency. A missing date or independent source makes temporal/source claims weaker; the dashboard warns about this.

The user-facing dashboard and exported workbook are in English. Extracted source quotations remain in their original language. The deterministic extraction engine supports Vietnamese and a starter English agricultural lexicon, but multilingual coverage requires annotation-based testing and domain adaptation. Internal engine names/comments retain some Vietnamese for compatibility with the predecessor; the Streamlit interface and research export do not require them.

## How to measure F1 correctly

1. Freeze the corpus, selected text column, lexicon, backend and minimum adoption gate. Hold out documents that were not used to adjust the system.
2. In **Gold evaluation**, download the **full-corpus Gold template**. Independently label **every original document**, including those with no detected candidates, as `gold_verify=1` if it contains an actually piloted/implemented/scaled practice under the frozen gate; otherwise `0`. Add notes for ambiguous cases. Ideally use two annotators and adjudicate disagreements before evaluating.
3. Upload the completed CSV/XLSX. The evaluator rejects missing labels, duplicate/missing document IDs and changed source texts. It calculates TP, FP, FN, TN, `Precision=TP/(TP+FP)`, `Recall=TP/(TP+FN)`, and `F1=2PR/(P+R)`, treating undefined scores as zero. It also shows Wilson confidence intervals for precision and recall, and exports an error audit for inspection.

This F1 measures **document-level VERIFY detection** over all documents and all extracted candidates, before Top-N display truncation. It does **not** measure exact practice or template span extraction, type classification, innovation novelty, or effectiveness. Those require separately annotated span-/practice-level Gold sets, independent sources and methodological review. The included self-test is synthetic and cannot substantiate real-world F1.

## Output

Download one English Excel workbook with VERIFY, DISCOVER, Practice Emergence, All Candidates, Annotation Sample, Adoption x Emergence, and Run Metadata sheets. Gold evaluation provides a separate TP/FP/FN/TN CSV when labels have been supplied. Save the original corpus and completed Gold labels separately; no label file is shipped with this example.

## Battambang evaluation bundle

This build also contains the Battambang interview corpus and `evaluate_battambang.py`; see `BATTAMBANG_EVALUATION.md`, including the transformer options (`--embed-model`, `--priority`).

## Local checks

```bash
python agri_signal_engine.py --selftest --no-st
python -m unittest discover -s tests -v   # includes transformer-backend and classifier tests
```

The self-test checks pipeline regressions on small synthetic sentences. Treat it as a software test, not an external performance estimate.

## Changes since 3.0

Tested against realistic English adoption-reporting sentences (Cambodia/Mekong style), v3.0 had six defects that directly distorted VERIFY. All are fixed and locked in as regression cases in `--selftest`:

- **English plural forms didn't match at all.** The lexicon added singular English nouns ("soil moisture sensor", "solar-powered pump"), but real text pluralizes them ("sensors", "pumps") and the exact-string matcher silently missed every one — a pure recall hole unique to English, since Vietnamese doesn't inflect. Matching now allows a regular plural/3rd-person-singular suffix on a term's last word (`sensor(s)?`, `communit(y|ies)`), for every lexicon category, not just Practice.
- **Bare "introduced" produced false positives.** "The workshop introduced X to farmers" (a demonstration, not adoption) was read as Implemented. Removed the bare cue; kept only unambiguous compound phrasing ("introduced on farms").
- **English recommendation phrasing was missing.** "Farmers are **encouraged** to implement X" / officials **urged** farmers to adopt X" had no matching modal pattern, so recommendations were counted as real implementation. Added encourage/urge/advise/call on/call for/push for.
- **Bare "pilot" (the noun) was read as a verb.** "The **pilot** project team plans to introduce X" bound "pilot" as an adoption cue for whatever practice followed. Removed; "piloted" (unambiguous verb) stays.
- **"installed" only existed as "installed on".** "farmers had **installed** solar water pumps" (no "on") matched nothing. Added the bare verb.
- **Scale-up cues only existed in the past tense.** "plans to **roll out**" / "plans to **scale up**" matched nothing (only "rolled out"/"scaled up" existed), so a real plan fell all the way to "mention only" instead of "planned". Added the base forms, plus "expand to" and "replicate in".

Also: a small set of common international practice terms was added (drought/flood/salt-tolerant **variety** — the CGIAR/IRRI term, not just "seed" — plus organic farming, biogas digester, hydroponics, farmer field school, conservation/zero tillage, salinity sensor); an English sample corpus (`sample_data_en.csv`) was added alongside the original Vietnamese one, selectable from the sidebar; and a source-counting bug (`Series.replace("", nan)` silently matching more than empty strings) was fixed.

## What is new in 3.5: transformer models and a benchmark

- **BERT-family models without PyTorch.** `transformer_backend.py` runs a local model
  folder with ONNX Runtime (e.g. `bge-small-en-v1.5`, int8) or plain NumPy
  (e.g. `all-MiniLM-L6-v2`). `python download_models.py` fetches both from the official
  Hugging Face repositories into `models/`; they then appear in the sidebar as
  "Local · …". sentence-transformers remains supported (`run_mac_bert.command`).
- **Learned screen.** `semantic_classifier.py` combines a transformer embedding of each
  document with rule-engine features in a logistic regression. The trained model
  (`models/verify_classifier.joblib`, trained on the 996 Battambang units) is shown in
  the *Learned screen* tab, next to the rule decision, with its cross-validated
  performance. It is a second screen for recall; the explainable VERIFY decision is
  still the rules. The dashboard refuses to score the classifier on documents it was
  trained on.
- **Benchmark.** `benchmark_v35.py` compares rules, TF-IDF, zero-shot embeddings,
  embedding classifiers and hybrids on the pool and its label file, with F1, precision,
  recall, accuracy, AUC, interview-bootstrap confidence intervals and time. Results
  are in `benchmark_output/`, in the *Benchmark* tab and in **`BENCHMARK_REPORT.md`**.
  Short version: the hybrid BGE model has the highest F1 (0.844) but is statistically
  indistinguishable from the rules with the Battambang lexicon (0.832), which have the
  best precision (0.912) and run in 2 seconds.
- Merged from the semantic-evaluation bundle: the Battambang pool, lexicon, cue
  additions and `evaluate_semantic_units.py`. Fixed a bug those cues exposed: a cue
  word inside the practice name ("**raised** bed farming") was read as an adoption verb.

## Signal levels and the balanced score (3.3)

Every candidate gets a **signal level** from two axes only, adoption stage and evidence tier. There are no weights, no score and no data-tuned cut-off in it. Emergence is a separate axis on purpose: how solid a signal is and how new or fast-growing it is are different questions.

| Level | Name | Rule |
|---|---|---|
| L4 | Adopted, quantified outcome | implemented or scaled, evidence tier ≥ 2 |
| L3 | Adopted, or piloted with quantified outcome | implemented/scaled with tier 0–1, or pilot with tier ≥ 2 |
| L2 | Pilot | pilot with tier < 2 |
| L1 | Intent / watch | planned, recommended, or mention only |
| L0 | Not adopted | negated or discontinued |

The line between L3 and L2 (a pilot with numbers versus an implemented practice without numbers) is a judgement call; decide it with your team and freeze it before evaluation. A level says nothing about VERIFY: VERIFY membership is still decided by the adoption gate and by the practice source (semantic-only candidates are never VERIFY, whatever their level).

**The balanced score keeps the median, with no user-adjustable weights.** The median can drop any one axis, including adoption, so v3.1/3.2 could show a rejected practice at 75/100 and a real pilot with a quantified outcome at 63/100. Since 3.3, for stages *below* the adoption gate the score is capped at the adoption axis itself, `100 × (adoption + 1) / 5` (negated 0, mention 20, planned 40). That is the ladder's own value, not a tuned number. The uncapped median stays in `signal_score_raw`, and `score_capped` marks affected rows. The dashboard's score slider is replaced by a level filter. No weight control was added: nothing in the Gold evaluation measures ranking quality, so there is no evidence to choose weights from, and a weight box would let a reader tune the ranking toward a preferred answer.

The cap reduces the contradiction with the adoption-first order but does not remove it. Over the 480 possible axis profiles, the share of pairs where a stage-and-evidence-dominant item scores lower fell from 10.2% to 3.0%. Rank order in VERIFY has always been lexicographic and is unchanged.

## Changes in 3.2 (embedding models)

- Selectable BERT-family encoders (BGE small/base, MPNet, E5, multilingual E5, BGE-M3) plus a custom model id or local folder. v3.1 could only load one fixed 2021 MiniLM model.
- Model-specific input prefixes (E5 needs `query: `) are applied automatically.
- English-only models no longer receive the Vietnamese lexicon terms in the semantic prototype, where they would have averaged in as noise.
- A model that fails to load now reports the reason (missing package, no network, wrong name). In v3.1 the failure was swallowed, and the dashboard cached the TF-IDF stand-in, so one failure persisted until the app was restarted.
- The run metadata and Excel export record the exact model and device used.
- 9 new unit tests cover the model plumbing, using a fake encoder. They verify our code, not any real model's quality. **No real BERT model was downloaded or benchmarked in building this version**: the build environment could not reach Hugging Face. Please run one model on your own machine and read its semantic candidates before relying on it.

What this does **not** fix: an exact-phrase lexicon will always have a long tail of real phrasings it doesn't recognize (see the lexicon note above), and DISCOVER's semantic-discovery layer can still surface an awkward candidate phrase when it stitches together the wrong span — it is explicitly gated out of VERIFY for exactly this reason, but still worth a human glance before reading too much into a semantic candidate's exact wording.
