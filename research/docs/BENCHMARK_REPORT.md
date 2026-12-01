# AgriSignal STARFARM v3.5 — benchmark report

Data: `data/AgriSignal_Battambang_semantic_evaluation_pool.csv` (996 multi-sentence
units, 62 interviews) and `data/STARFARM_gold_verify_semantic_996.csv` (one
`gold_verify` label per unit; 504 positive, 492 negative). The two files are
aligned row by row: every SHA-256 of `Content` equals the label file's
`text_sha256` (checked on every run by `benchmark_v35.py`).

Target: `gold_verify = 1` when a practice was actually tried or implemented in the
unit. One unit = one "document".

## Protocol (fixed before looking at the results)

- Supervised models: 5-fold cross-validation grouped by interview (`Source`), so a
  unit is always scored by a model that never saw its interview. No hyperparameter
  search: logistic regression, C = 1.0, `class_weight="balanced"`, threshold 0.5.
- Metrics on the pooled out-of-fold predictions. 95% confidence intervals by
  bootstrap over interviews (1,000 resamples; 2,000 for paired differences).
- Time: wall clock on a 1-vCPU x86-64 Linux container, Python 3.12, no GPU.
  Encoding is counted once per model. A Mac with Apple silicon, and
  sentence-transformers on PyTorch, will be faster.
- Models (both BERT-family, run without PyTorch by `transformer_backend.py`):
  - `bge-small-en-v1.5`: 12 layers, 384 dims, int8 ONNX (Xenova conversion), CLS pooling.
    File SHA-256 `6c9c6101…dbfe4`. Obtained from a GitHub mirror because
    huggingface.co was blocked in the build environment; not byte-compared with the
    official file. `download_models.py` fetches the official copy and reports whether it is identical.
  - `all-MiniLM-L6-v2`: 6 layers, 384 dims, fp32 safetensors, mean pooling, NumPy.
    SHA-256 `53aa5117…d9db`. Its output for "This is an example sentence"
    matches the published sentence-transformers output to 7 decimal places (unit test).

## Results

| ID | Solution | F1 [95% CI] | Precision | Recall | Accuracy | AUC | Time (996 units) | ms/unit |
|---|---|---|---|---|---|---|---|---|
| B0 | Always positive (floor) | 0.672 [0.644, 0.699] | 0.506 | 1.000 | 0.506 | – | 0 s | 0 |
| R0 | Rules, generic lexicon | 0.031 [0.009, 0.057] | 1.000 | 0.016 | 0.502 | – | 1.6 s | 1.6 |
| R1 | Rules + Battambang lexicon | 0.832 [0.796, 0.864] | **0.912** | 0.764 | **0.843** | – | 2.1 s | 2.1 |
| S0 | TF-IDF + logistic regression | 0.803 [0.763, 0.835] | 0.863 | 0.750 | 0.813 | **0.905** | **0.1 s** | 0.1 |
| Z1 | Zero-shot similarity, BGE | 0.683 [0.654, 0.708] | 0.520 | 0.992 | 0.533 | 0.708 | 17.3 s | 17.4 |
| S1 | BGE + logistic regression | 0.829 [0.799, 0.855] | 0.821 | 0.837 | 0.825 | 0.891 | 17.8 s | 17.9 |
| **H1** | **Hybrid: BGE + rule features** | **0.844** [0.818, 0.869] | 0.839 | **0.849** | 0.841 | 0.897 | 19.7 s | 19.8 |
| Z2 | Zero-shot similarity, MiniLM | 0.689 [0.663, 0.715] | 0.530 | 0.986 | 0.550 | 0.660 | 40.9 s | 41.1 |
| S2 | MiniLM + logistic regression | 0.820 [0.790, 0.847] | 0.824 | 0.816 | 0.818 | 0.890 | 41.3 s | 41.4 |
| H2 | Hybrid: MiniLM + rule features | 0.833 [0.804, 0.860] | 0.829 | 0.837 | 0.830 | 0.894 | 43.4 s | 43.5 |

Model load time: 0.2 s (BGE), 0.1 s (MiniLM). Training + prediction across the
5 folds takes under 0.5 s for every supervised model; the rest is encoding.

### Paired differences in F1 (bootstrap over interviews)

| Comparison | All 996 units | "Reviewed passage" labels (109) |
|---|---|---|
| H1 − R1 | +0.012 [−0.018, +0.043] not distinguishable | **+0.270 [+0.115, +0.427]** |
| S1 − R1 | −0.003 [−0.036, +0.031] not distinguishable | +0.224 [+0.061, +0.385] |
| H1 − S0 | **+0.041 [+0.010, +0.074]** | – |
| S1 − S0 | +0.026 [−0.004, +0.056] not distinguishable | – |
| R1 − S0 | +0.029 [+0.000, +0.057] | – |

Full table: `benchmark_output/paired_f1_differences.csv`.

## What the numbers say

1. **Overall, the best transformer solution is not distinguishable from the rules.**
   H1 has the highest F1 (0.844) and recall (0.849); R1 has the highest precision
   (0.912) and accuracy. Their F1 difference is within noise.
2. **BERT helps as part of a hybrid, not alone and not zero-shot.** H1 beats TF-IDF
   (+0.041, clear). Plain BGE + LR does not clearly beat TF-IDF. Zero-shot similarity
   predicts nearly everything positive and lands on the always-positive floor.
3. **BGE is better and faster than MiniLM here** (0.844 vs 0.833; 17 vs 41 ms per unit),
   though the MiniLM speed partly reflects its NumPy backend.
4. **Rules and learned models make different errors.** By review group, the rules have
   the higher F1 in three of four groups (`agricultural_hard_negative_review` 0.915 vs
   0.877, `implicit_practice_change` 0.917 vs 0.900, `context_or_change` 0.625 vs 0.511),
   while the hybrid wins clearly on `color_target` (0.810 vs 0.685), the passages with
   yellow/red annotation. See `per_group_metrics.csv`.

## The label file shapes these results

Every label carries one of eight fixed note templates, and each template maps to a
single label value (`per_label_note_metrics.csv`):

| Note family | Units | Positive |
|---|---|---|
| "A focal practice was used or tested…" | 380 | 380 |
| "No evidence of an implemented innovation…" | 375 | 0 |
| "A wish, plan, or hypothetical practice…" | 60 | 0 |
| "Evidence of an observed practice and a change or innovation cue" | 62 | 62 |
| "Reviewed passage: …" (implemented / insufficient evidence) | 109 | 62 |
| other two templates | 10 | 0 |

The rules reproduce the three large templates almost exactly (R1 predicts positive
for 356 of 380 "focal practice" units and for 0 of 60 "wish/plan" units), but
reproduce the "Reviewed passage" labels poorly (recall 0.18). A plausible reading
is that most labels were produced by a rule-like procedure and a smaller part by a
different review; the file does not say. **Until the labelling procedure is known,
these metrics measure agreement with this file, not accuracy against independent
human judgement.**

On the 109 "Reviewed passage" units no solution is convincing: always-positive has
F1 0.725 and accuracy 0.569; H1 has F1 0.558 and accuracy 0.578; the best accuracy
is zero-shot MiniLM at 0.642, because it predicts almost everything positive. The
subset is small, but it says the hard cases are still unsolved.

## Recommendation

- Keep the **rules (R1)** as the explainable VERIFY decision: nearly the same F1,
  best precision, 2 seconds, and every decision can be read.
- Use the **hybrid (H1)** as a second, learned screen for recall: it recovers
  practices the lexicon misses, mainly in colour-annotated passages. The dashboard's
  *Learned screen* tab lists "learned positive, not rule VERIFY" for review.
- Before reporting any F1 externally: have two people label a random sample
  (about 100–150 units, stratified by note family and review group) blind to these
  labels, measure their agreement with each other and with this file, and evaluate on
  interviews that were not used to build the lexicon or train the classifier.

## Reproduce

```bash
python -m pip install -r requirements.txt
python download_models.py                 # official Hugging Face copies, ~125 MB
python benchmark_v35.py --models models/bge-small-en-v1.5 models/all-MiniLM-L6-v2
python train_verify_classifier.py --model models/bge-small-en-v1.5
```

Outputs in `benchmark_output/`: `benchmark_results.csv`, `paired_f1_differences.csv`,
`per_group_metrics.csv`, `per_label_note_metrics.csv`, `per_unit_predictions.csv`
(out-of-fold score and prediction of every solution for every unit),
`benchmark_environment.json`.
