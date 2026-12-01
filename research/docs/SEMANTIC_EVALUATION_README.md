# Battambang multi-sentence evaluation pool

## Data provenance and construction

`data/AgriSignal_Battambang_semantic_evaluation_pool.csv` was rebuilt from the
62 DOCX interviews in the previously available `battambang_data(1).zip`.
The newly attached `battambang_data(2).zip` could not be retrieved for byte
comparison. The same reported byte size alone does not establish identity.
If `(2)` contains revisions, rerun extraction on that archive before citing
this pool as based on the latest source.

There are **996 nonoverlapping units** from 7,433 extracted source sentences:

| Review group | Units | Meaning |
| --- | ---: | --- |
| `color_target` | 239 | Contains at least one yellow or red Word span; collectively includes **all 299** earlier yellow/red sentence annotations. |
| `context_or_change` | 69 | Grey/purple material with relevant practice/change cues. |
| `implicit_practice_change` | 321 | Change/practice language without yellow/red. |
| `agricultural_hard_negative_review` | 367 | Topical agricultural descriptions for careful negative/implicit-positive adjudication. |

Source paragraphs are retained when short. Long paragraphs are cut at weak
adjacent similarity in an unsupervised 64-dimensional LSA representation of
the transcripts (word/bigram TF-IDF and truncated SVD, fixed seed 42).
One-sentence neighboring paragraphs are merged only with local topical
continuity. Each unit has 1–5 original sentences, plus separate previous and
next context columns for review. The model sees only the unmodified `Content`;
the context columns and colored span offsets support auditing. There is no
sentence duplication between selected units. Non-agricultural metadata and
isolated location/feeling lines are excluded from this review pool.

**Selection changes the evaluation population.** Metrics on these units do
not estimate recall for all 7,433 sentences or all 62 complete interviews.
Review additional excluded source material or use a separately annotated
random source sample for corpus-wide recall claims.

## What the labels mean

`source_signal_silver=1` means a yellow/red span occurs in the unit. It is
traceable to `color_spans` and `annotated_evidence`; it is not an adjudicated
binary Gold label. All `gold_signal` and `gold_verify` fields are blank.

Annotate the separate `semantic_eval_output/gold_review_template.csv`:

- `gold_signal=1`: an explicit or context-supported agricultural practice
  change or relevant institutional innovation, whether farmer-led, project-led,
  started, stopped or clearly planned. A red future intervention may qualify.
  Routine practice with no evidenced change, unrelated feelings/places, and
  standalone infrastructure context get `0`. FWUC may qualify when its
  governance practice actually changes.
- `gold_verify=1`: an agricultural practice was actually piloted, implemented
  or scaled in this unit, matching the v3.1 Pilot gate. Pure intentions,
  training recommendations, failed adoption and merely historical references
  without a clearly described trial/implementation get `0` when uncertain.
  A completed cessation is a change signal but is not positive adoption of
  the stopped practice.
- Optionally record `gold_category` as `farmer`, `project`, `institutional` or
  `contextual` and add a short rationale to `annotator_notes`. Check the
  colored phrase against the full multi-sentence passage and context.

The exact definition should be frozen before annotation. Two independent
readers should label disagreements before reporting research metrics. Never
turn blanks into zeros or copy silver labels into either Gold column.

## Run on macOS

Use Python 3.10–3.12 in this directory:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run streamlit_app.py
```

Select **Battambang semantic evaluation pool**, keep **TF-IDF · fast**, leave
semantic discovery **off** for a run matching the CLI evaluator, choose the
**Pilot** gate and click **Analyze corpus**. The dedicated Battambang lexicon
loads automatically. Both VERIFY and DISCOVER retain links to `unit_id` and
the source annotation colors. The app's standard Gold tab uses each unit as a
"document"; the separate CLI below evaluates both target definitions and
rejects missing labels.

```bash
python evaluate_semantic_units.py
# Complete BOTH binary columns in semantic_eval_output/gold_review_template.csv,
# save it under another name, then:
python evaluate_semantic_units.py --gold completed_gold.csv
```

Outputs include `unit_prediction_audit.csv`, `detected_practices.csv`,
`run_summary.csv` and the review template. After complete Gold is provided,
`gold_error_audit.csv` records TP/FP/FN/TN for both screening candidates and
VERIFY adoption, with precision, recall and F1. Unit IDs and text hashes
prevent accidental use of stale or mismatched annotation files.

With the bundled adaptations, the exploratory run has **646 units containing
at least one v3.1 practice candidate** and **422 units predicted VERIFY
positive**. These are predicted counts, not accuracy metrics. The adaptations
were motivated by this corpus; freeze them on separate development interviews
and test on held-out interviews before making an external performance claim.
