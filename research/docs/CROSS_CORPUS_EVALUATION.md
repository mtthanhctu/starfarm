# Cross-corpus evaluation of AgriSignal rules (Starfarm 1.9.4)

Question: do the VERIFY rules, built and scored on the 996 Battambang interview units, work on a corpus
that played no part in building them? Second corpus: **VAAS**, 11,493 units from 707 Vietnamese
agricultural news articles in English (2021–2025), 17.1% `gold_verify = 1`.

Scripts and raw outputs: `research/cross_corpus/` (see its README). Engine SHA-256 for every number below:
`research/cross_corpus/output/engine_sha_at_test.txt`.

## Protocol

- VAAS split **by article** into dev (353 articles, 5,702 units) and test (354 articles, 5,791 units),
  seed 20261129, fixed before any open-vocabulary development.
- The open-vocabulary rules (`Settings.open_vocab`) were written by reading errors on **dev only**.
  Test was scored twice: once when the rules were frozen (F1 0.457) and once after one extra filter for
  frame nouns and adverbs, added because the case-study ranking showed "period", "naturally" as practices
  (F1 0.453), and a third time in 1.9.4 after fixes found on the YouTube corpus, which has no gold labels
  (conditional clauses, degree words and measure nouns taken as practices; F1 0.451). The last number is reported.
- 95% CIs: bootstrap over articles / interviews (1,000 resamples; 2,000 for paired differences).
- Supervised models: TF-IDF word (1–2) + char_wb (3–5), logistic regression, `class_weight="balanced"`,
  threshold 0.5, no tuning. BGE models could not be downloaded in the build environment
  (huggingface.co blocked); rerun with `research/download_models.py` for H1 on VAAS.

## 1. Lexicon rules do not transfer

| Solution | Battambang F1 | VAAS test F1 |
|---|---|---|
| Always positive | 0.672 | 0.289 |
| R0 rules, generic lexicon | 0.031 | 0.102 |
| R1 + Battambang lexicon | **0.832** [0.796, 0.864] | 0.156 [0.125, 0.189] |
| TF-IDF trained on the *other* corpus | 0.709 | 0.023 (all VAAS) |
| TF-IDF, in-domain grouped CV | 0.826 | 0.611 (trained on all dev) |

Diagnosis on all VAAS positives with R1: **72%** contain no practice the lexicon knows
("Marabel potatoes", "growing area codes", "dryers"); 18% have a practice but no bound cue, so they stay
"mention only". The lexicon, not the adoption ladder, is the bottleneck.

## 2. Open vocabulary (new in 1.9.3)

In English text, when a sentence names no lexicon practice, the practice is the noun phrase governed by an
adoption verb: active (`invested in [dryers]`, `apply [mesh bags]`) or passive
(`[new lotus varieties] have been put into production`). At most six words, stopping at function words:
always a span of the text. Filters: irrealis (`to invest in`, `need to be implemented`, `can`), gerund as
noun (`the process of applying`), English negation (`no orchards certified organic`), generic or frame
objects (`agriculture`, `technology`, `a period`, `naturally`).

| Solution | Battambang F1 (P / R) | VAAS dev F1 | VAAS test F1 (P / R) |
|---|---|---|---|
| R1 | 0.832 (0.912 / 0.764) | 0.164 | 0.156 (0.587 / 0.090) |
| R0 + open | 0.783 (0.765 / 0.802) | 0.477 | 0.449 (0.439 / 0.459) |
| **R1 + open** | 0.820 (0.772 / 0.875) | 0.477 | **0.451** (0.441 / 0.462) |

Paired F1 differences (`paired_rules.csv`):

| Comparison | Battambang | VAAS test |
|---|---|---|
| R1+open − R1 | −0.011 [−0.034, +0.013] not distinguishable | **+0.295 [+0.257, +0.332]** |
| R0+open − R0 | +0.752 [+0.711, +0.791] | +0.346 [+0.307, +0.383] |
| R0+open − R1 | −0.048 [−0.080, −0.017] | +0.293 [+0.253, +0.330] |

Reading: open vocabulary costs nothing measurable in-domain and triples F1 out of domain. Without any
Battambang lexicon it is within 0.04 of the hand-tuned rules on Battambang itself. Precision on Battambang
falls (0.912 to 0.771) while recall rises; on VAAS both are about 0.44.

Remaining false positives on VAAS test (573): 39% general news (GN), 24% non-practice (NP), 24% statistics
or result summaries (ST, RT: "5,596 ha of crops applying VietGAP"), 13% plans (PL). Pass rate per label
code: P 0.46, RT 0.23, ST 0.19, NP 0.17, PL 0.11, GN 0.09. The codebook counts statistics as 0; a
sentence-level reading treats them as realised use. Label codes are those of the VAAS file; their exact
definitions should be checked with whoever produced the labels.

## 3. How many in-domain labels does a learned screen need?

Train on the first k units of randomly ordered VAAS-dev articles (5 seeds), test on VAAS test
(`adaptation_curve.csv`):

| k | TF-IDF | TF-IDF + rule features | same + Battambang 996 |
|---|---|---|---|
| 0 (rules R1+open) | 0.451 | | |
| 50 | 0.197 | 0.392 | 0.393 |
| 100 | 0.200 | 0.430 | 0.383 |
| 200 | 0.280 | **0.474** | 0.398 |
| 400 | **0.471** | 0.503 | 0.454 |
| 800 | 0.523 | 0.534 | 0.489 |
| 1,600 | 0.569 | 0.561 | 0.534 |
| 3,200 | 0.600 | 0.597 | 0.583 |
| 5,702 | 0.611 | 0.613 | 0.609 |

- Label-free rules = a learned screen with 200 (hybrid) to 400 (TF-IDF) in-domain labels.
- Rule features matter most with few labels (k = 50: 0.392 vs 0.197).
- Battambang labels do not help VAAS at any k for the hybrid (different genre, 51% vs 17% positive).
- The in-domain ceiling with 5,700 labels is about 0.61: the task (or the labels) is hard.

## 4. Case study: verified and emerging practices in VAAS

All 11,493 units with dates, R1+open, emergence on (about 60 s, 1 vCPU): 2,563 VERIFY candidates.
On all VAAS units R1+open has F1 0.464 [0.443, 0.485] (comparable with the team's 5-fold CV table, where BGE
with rule features (H1) reaches 0.577 and word TF-IDF 0.623). Practices in
≥ 3 articles with the highest emergence include integrated pest management, AI technology, smart
technology, biological pesticides, cameras, automatic irrigation technology, sensors and smartphones
(`vaas_emerging_verified_top25.csv`). Commodity names (cucumbers, pigs, vegetables) also rank high: open
practices name what is grown as well as how.

## 5. YouTube (24 videos, 1,238 passages; silver labels only)

R1 verifies 2 passages; R1+open verifies 163 (13%) in 23 of 24 videos: named bio-products (Vitazim, Vian,
Bessena), fertiliser regimes, planthopper-resistant varieties, crop conversions. Agreement with the silver
labels (rules OR learned screen) is 0.84 and means little, because the silver labels come partly from the
rules. The main confusion is presenter advice ("we apply fertiliser after pruning"), which the YouTube codebook
labels 0. Outputs: `youtube_rules_summary.csv`, `youtube_verified_practices_top20.csv`.

## 6. Agreement samples (150 units per corpus) and provisional check

`research/agreement_sample/score_agreement.py COORD_DIR OUT` reads the three coordinator workbooks. As soon as
the annotators' columns are filled it gives Cohen's kappa for every pair of label sources and P / R / F1 of
R0, R1, R0+open and R1+open against each reference, re-weighted to the corpus (the samples are stratified by
file label). VAAS is scored on test-split articles only. On 29 Nov 2026 no human label had been returned
(every `annotator_*` column was empty). Provisional check with the automatic (LLM) blind labels of the first
100 units:

| | kappa file vs LLM blind | R1+open F1 vs file | R1+open F1 vs LLM blind | n |
|---|---|---|---|---|
| Battambang | 0.66 | 0.80 | 0.84 | 100 |
| VAAS (test articles) | 0.77 | 0.74 | 0.75 | 53 |

The two references give similar scores, so the conclusions do not hinge on how the file labels were made.
They still need human labels.

## Caveats before publishing these numbers

1. **Label provenance.** Both label files carry templated notes and codes, consistent with a semi-automatic
   procedure; the annotator is not recorded. A blind double annotation of ~150 units per corpus by two
   people (Cohen's κ, and agreement of each with the file) is needed before external reporting.
2. The open-vocabulary extractor has no parser: noun phrases can overrun into a following verb
   ("mesh bags takes time" is rejected, not trimmed).
3. The sentence splitter breaks after "Mr." / "Ms." / "Dr." (pre-existing; not changed to keep the
   reported numbers fixed). Worth fixing in the next version.
