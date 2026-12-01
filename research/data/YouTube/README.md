# YouTube corpus (Drive: Deliverables/STARFARM-150examples/4_YouTube, 18 Nov 2026)

- `AgriSignal_YouTube_semantic_evaluation_pool.csv`: 1,238 passages (about 3 sentences) from 24 videos of
  Vietnamese agricultural TV programmes (mostly *Farmers to the Field*), Vietnamese speech recognition then
  automatic translation into English; same columns as the Battambang pool, plus `video_url`.
- `STARFARM_silver_verify_YouTube_1238.csv`: **SILVER** labels (152 positives) = rules VERIFY OR learned screen
  p >= 0.5. Automatic, not human. Do not report accuracy against it: it is partly produced by the system under test.
  `text_sha256` matches every pool `Content` (checked).
- `AgriSignal_YouTube_sentence_annotations.csv`: 3,829 sentences with automatic labels and scores.

Human labels: the 150-passage agreement sample (`YouTube_agreement_sample_blind.xlsx`, codebook
`Codebook_gold_verify_YouTube.md`) is stratified by the automatic score (10 weak signals, 15 rule-VERIFY,
25 with 0.5 <= p < 0.8, 100 with p < 0.5). Use it for kappa and for the precision of the weak signals, not to
estimate the share of positives. Score it with `research/agreement_sample/score_agreement.py`.
