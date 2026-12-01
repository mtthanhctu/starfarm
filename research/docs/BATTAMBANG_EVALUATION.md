# Evaluate Battambang with AgriSignal STARFARM v3.2

The bundled CSV contains 7,433 sentences from 62 interviews. Its Word colors
are preserved as span evidence. `innovation_binary_silver` is a provisional
color-derived label; every `gold_label` is intentionally blank. Yellow includes
farmer-led practice; red includes expected or project practices, including
plans that have **not** necessarily been adopted. Do not copy the silver label
into Gold or report a Gold F1 from it.

## Run on macOS

In Terminal, inside this folder, using Python 3.10–3.12:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python evaluate_battambang.py --csv data/AgriSignal_Battambang_sentence_annotations.csv --out battambang_eval
```

The script runs the actual v3.1 candidate generator and adoption gate with its
bundled English lexicon; semantic discovery is off because semantic-only
candidates are never VERIFY positives in v3.1. It scans all input rows before
any Top-N display limit. `--min-adoption 2` means pilot or stronger; use
`--min-adoption 3` for implemented or stronger. Freeze this choice before
final annotation and evaluation.

## Outputs

| File | Purpose |
| --- | --- |
| `sentence_audit.csv` | All sentences, color evidence, v3.1 prediction and review priority; investigate misses and false alarms. |
| `candidate_evidence.csv` | Detected practice, adoption level, cue and original sentence for each candidate. |
| `gold_template_sentence.csv` | Sentence IDs, source file, text hashes and blank Gold labels. |
| `interview_corpus_for_dashboard.csv` | One entire interview per row for the original Streamlit app. |
| `interview_gold_template.csv` | Blank document-level labels for all 62 interviews. |
| `interview_audit.csv` | Interview-level predictions, candidate counts and blank labels. |
| `run_summary.csv` | Coverage and output counts; F1 only if every sentence has confirmed Gold. |

## Choose the evaluation unit

**Interview-level (native v3.1):** launch `python -m streamlit run
streamlit_app.py`, upload `battambang_eval/interview_corpus_for_dashboard.csv`,
select `Content` as text and leave publication date empty. The app's **Gold
evaluation** tab will provide a template for all 62 interviews. Independently
adjudicate *every* `gold_verify`: `1` if the interview documents at least one
actually piloted/implemented/scaled agricultural practice under the chosen
adoption gate, otherwise `0`. Upload the completed template to the same run.
This gives native document-level VERIFY precision, recall and F1. It does not
test the exact sentence or whether the innovation is farmer-led.

**Sentence-level (additional analysis):** review `sentence_audit.csv`, writing
`1` or `0` to `gold_label` in the **input** CSV for every one of its 7,433 rows.
`1` denotes an actually piloted/implemented/scaled target practice according
to the frozen definition; future wishes, recommendations and mere mentions
receive `0`. Save the reviewed input under a new filename and rerun the
command with `--csv reviewed.csv`. If any sentence has an empty Gold label,
the script exports an audit but intentionally withholds whole-corpus F1.
Completed Gold yields `gold_errors_sentence.csv` with TP/FP/FN/TN.

For a scientific test set, have two readers independently annotate both
detected and undetected items and resolve disagreement. Keep interviews grouped
when separating development and held-out evaluation; do not tune the lexicon
or adoption rules on the test interviews. Records flagged as FWUC, rice-variety
change, soil removal, rice-cycle change or stopped practice deserve contextual
review even when v3.1 returns zero.

## Frozen v3.1 diagnostic on the supplied data

With bundled lexicon, `--min-adoption 2` and no lexicon edits, v3.1 found
37 sentence-level candidates and **zero VERIFY positives**. It found 20
interview-level practice candidates and likewise zero VERIFY positives.
This is a coverage diagnostic, **not** a measured recall/F1: Gold labels are
still empty. The starter lexicon and adoption cues miss many expressions in
these Cambodian-English transcripts. Expand them using separate development
interviews, freeze, and then evaluate held-out interviews.

## Transformer (BERT-family) models on this data (v3.2)

Everything above runs unchanged by default. The options below use a
sentence-transformers model, so first run `run_mac_bert.command` (or
`python -m pip install -r requirements-semantic.txt` in the venv). List the
built-in choices with `python agri_signal_engine.py --list-models`.

```bash
# semantic discovery: phrases the lexicon misses, for lexicon development
python evaluate_battambang.py --csv data/AgriSignal_Battambang_sentence_annotations.csv \
  --out battambang_eval_bert --embed-model BAAI/bge-base-en-v1.5

# plus an annotation-priority score and a ready-made annotation queue
python evaluate_battambang.py --csv data/AgriSignal_Battambang_sentence_annotations.csv \
  --out battambang_eval_bert --embed-model BAAI/bge-base-en-v1.5 --priority
```

| New output | Purpose |
| --- | --- |
| `semantic_candidates.csv` | Phrases found near an adoption cue that are not in the lexicon, with similarity, sentence and interview. |
| `semantic_phrase_counts.csv` | The same phrases grouped, with how many sentences and interviews contain each. Start lexicon expansion here. |
| `sentence_audit.csv` (extra columns) | `priority_score` and `priority_score_kind` for every sentence. |
| `annotation_queue.csv` | The top unlabeled sentences by priority, near-duplicates collapsed (`similar_sentences` says how many rows each stands for), with previous and next sentence. |
| `priority_report.csv` | Backend, number of silver labels, grouped cross-validated AUC against silver, and a cue-only baseline AUC. |

**These options do not change VERIFY.** Semantic-only candidates are never VERIFY
positives, and a test confirms that `predicted_positive` is identical with and
without a transformer. Gold-based precision, recall and F1 are therefore unaffected.
There is no silent fallback: if the model cannot be loaded the script stops with
the reason instead of quietly using another representation.

**How to read the priority score.** It is a logistic regression on sentence
embeddings, trained on the color-derived silver labels, with each interview kept
whole inside one cross-validation fold. It orders sentences for human review. It
is not a Gold label and not an adoption decision.

- The silver negatives are location and feeling sentences with no agricultural cue
  by construction, and the silver positives include planned or project practices.
  The score therefore separates "describes a farming practice" from "does not",
  which is easy; it does not separate "actually adopted" from "planned".
- With a plain word TF-IDF model (no transformer) the grouped cross-validated AUC
  against silver is **0.990**, against **0.803** for the agricultural-cue column
  alone. A transformer will also land near the ceiling, so **AUC against silver
  cannot show that one model is better than another.** The meaningful comparison is
  your own reading of `semantic_candidates.csv` and of the top of the queue.
- Do not copy `priority_score` into `gold_label`.

**What the transformer cannot do here.** VERIFY finds nothing in these interviews
because the lexicon and cue list do not contain the way they are written ("grew
paddy rice 3 times using the Sra Ngae variety", "pumped water", "broadcast").
Whether such sentences count as innovation is a definition decision for your team,
not something an embedding decides. Use `semantic_phrase_counts.csv` on separate
development interviews, extend the lexicon and cues, freeze them, and evaluate on
held-out interviews. This build did not touch the lexicon, so the frozen v3.1
diagnostic (37 candidates, zero VERIFY positives) is reproduced exactly.

**Not yet run with a real model.** The build environment could not reach Hugging
Face, so no real BERT model was downloaded or run on this corpus. The word-TF-IDF
numbers above were measured; every transformer number is yours to measure.
