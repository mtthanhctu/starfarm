# Explanation evaluation (LIME / Kernel SHAP)

Units: 200 stratified from the 996 Battambang units (seed 0); 600 perturbations per explanation; stability on 30 units.
Models trained on these units (TF-IDF, H1): explanations describe the fitted models.

| model | method | units | explained (non-constant) | comp | comp_ci | comp_random | suff | suff_ci | suff_random | ap | ap_ci | base_rate | r_precision | local_r2 | lime_shap_spearman | lime_shap_top5 | seed_spearman | better_than_random | plausibility_units | sec_per_unit |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| rules | lime | 200 | 92 | 0.929 | [0.889, 0.962] | 0.349 | 0.274 | [0.236, 0.310] | 0.873 | 0.422 | [0.337, 0.503] | 0.209 | 0.339 | 0.676 | 0.304 | 0.746 | 0.236 | 0.935 | 23 | 0.51 |
| rules | shap | 200 | 91 | 0.951 | [0.918, 0.978] | 0.353 | 0.272 | [0.236, 0.305] | 0.882 | 0.424 | [0.344, 0.500] | 0.209 | 0.307 |  | 0.304 | 0.752 | 0.234 | 0.945 | 23 | 0.55 |
| tfidf | lime | 200 | 200 | 0.194 | [0.182, 0.206] | 0.037 | -0.114 | [-0.127, -0.101] | 0.139 | 0.484 | [0.414, 0.554] | 0.218 | 0.421 | 0.914 | 0.938 | 0.835 | 0.972 | 1.0 | 39 | 0.03 |
| tfidf | shap | 200 | 200 | 0.192 | [0.180, 0.204] | 0.037 | -0.116 | [-0.129, -0.104] | 0.139 | 0.489 | [0.419, 0.557] | 0.218 | 0.429 |  | 0.938 | 0.835 | 0.943 | 1.0 | 39 | 0.03 |

## Global terms of the TF-IDF model (exact: linear coefficients)

Positive: sra ngae (+2.30), ngae (+2.30), sra (+2.24), ngae variety (+2.23), variety (+2.14), the sra (+2.07), broadcasted (+1.92), grew (+1.68), cycle broadcasted (+1.58), times (+1.54), used (+1.35), she grew (+1.31), and harvested (+1.22), harvested (+1.19), used the (+1.19), in 2023 (+1.15), 2023 (+1.10), using (+1.06), harvested in (+1.05), he (+1.03), broadcasted the (+0.94), variety the (+0.91), 2024 he (+0.91), cover (+0.90), using the (+0.88), grew the (+0.85), september (+0.85), 3rd (+0.82), she (+0.81), in 2024 (+0.80)

Negative: rice plot (-1.30), in the (-0.89), photo (-0.84), fwuc (-0.77), plot the (-0.70), picture (-0.70), size is (-0.69), would (-0.68), have (-0.67), her (-0.62), plot is (-0.58), canals (-0.57), they (-0.56), her rice (-0.52), hope (-0.51), is (-0.51), land size (-0.50), said (-0.49), village (-0.48), located (-0.47), wants to (-0.47), came (-0.46), size (-0.46), in case (-0.46), rice (-0.45), of her (-0.44), plot was (-0.44), case (-0.44), ripen (-0.43), sub (-0.43)

## Cross-check with the reference packages

```json
{
  "tfidf": {
    "shap": {
      "package": "shap 0.54.1",
      "sentences": 20,
      "max_abs_diff": 2.498001805406602e-16,
      "mean_abs_diff": 7.177686537471111e-17
    },
    "lime": {
      "package": "lime 0.2",
      "sentences": 20,
      "samples": 2000,
      "mean_spearman": 0.9806709956709956,
      "min_spearman": 0.8499999999999999
    }
  }
}
```
