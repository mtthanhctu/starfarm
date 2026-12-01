# Cross-corpus evaluation (Starfarm 1.9.3)

Report: `research/docs/CROSS_CORPUS_EVALUATION.md`. All scripts take the repository root as first argument.

| Step | Command | Output |
|---|---|---|
| 0. Fixed VAAS split by article (seed 20261129), made before any open-vocabulary development | `python research/cross_corpus/make_vaas_split.py` (run from the repo root) | `research/data/VAAS/vaas_article_split_20261129.csv` (SHA-256 `943a6e97…f126`) |
| 1. Rules and TF-IDF, in-domain and across corpora (open vocabulary off) | `uv run python research/cross_corpus/cross_corpus.py . research/cross_corpus/output` | `cross_corpus_results.csv` |
| 2. Rules with and without open vocabulary on one VAAS split + Battambang | `uv run python research/cross_corpus/dev_eval.py . dev OUT` and `... test OUT` | `rules_dev.csv`, `rules_test.csv` |
| 3. Paired bootstrap of F1 differences (2,000 resamples of articles / interviews) | `uv run python research/cross_corpus/paired.py . OUT` | `paired_rules.csv` |
| 4. Label-efficiency curve on VAAS (train on k dev units, test on VAAS-test, 5 seeds) | `uv run python research/cross_corpus/adapt_curve.py . OUT` | `adaptation_curve.csv`, `adaptation_curve_raw.csv` |
| 5. Case study: VERIFY + emergence on all VAAS units with dates | `uv run python research/cross_corpus/case_study_vaas.py . OUT` | `vaas_emerging_verified_top25.csv` |

`engine_sha_at_test.txt` is the SHA-256 of `agrisignal/agri_signal_engine.py` used for the reported numbers.
The open-vocabulary rules were developed on the dev split only; the test split was scored twice
(once before and once after the frame-noun filter that cleaned the case-study ranking; F1 0.457 then 0.453).
