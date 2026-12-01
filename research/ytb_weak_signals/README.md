# YouTube weak signals (13 Nov 2026)

Weak signal = learned screen p >= 0.80 AND not rule VERIFY (AgriSignal 3.5 rules on the English translation
with the Battambang lexicon, or on the Vietnamese transcript with the bundled lexicon).

1. `segment.py REPO ytb_videos OUT` - passages (~3 sentences) from the Vietnamese transcripts -> `data/ytb_units_vi.csv`
2. Translation to English (automatic, large language model; literal; [unclear] for unintelligible ASR) -> `data/ytb_units_translated.csv`
   (all 24 videos, 1,238 passages; Ag0sYT6Yrqk cut every 25 words: no punctuation)
3. `train_screen.py DATASETS OUT` - S2 of code/best_run.py (TF-IDF word+char, LR) trained on VAAS 11,493 + Battambang 996
   gold units; grouped CV -> `data/learned_screen_validation.csv`; model -> `model/screen_s2.joblib` (copy it into OUT before steps 4-5)
   DATASETS = AgriSignal_datasets_results/datasets
4. `score.py REPO OUT` - learned probability + rules -> `data/ytb_scored.csv`
5. `sentences.py REPO OUT` - sentence-level automatic labels -> `data/ytb_sentences_labelled.csv`
6. `build_extract.py REPO OUT workbook.xlsx` - extract with the codebook check (`review_checks.py`)

New videos: `research/fetch_youtube_corpus.py` (needs a machine that can reach YouTube), then steps 1-5
(new passages must be translated before scoring).
