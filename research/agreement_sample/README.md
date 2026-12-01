# Battambang agreement sample (Cohen's kappa with a second annotator)

1. `draw_sample.py` -> `data/all_units.csv`, `data/sample.csv` (100 units: 50 positive / 50 negative in the gold file,
   stratified by label note family, <= 3 units per interview, seed 20261113; Set A = S001-S050).
2. `build_workbooks.py OUT/` -> `Battambang_agreement_sample_blind.xlsx` (codebook + 100 units, no labels, for the second
   annotator) and `Battambang_gold996_and_kappa_coordinator.xlsx` (all 996 units, sample key, kappa sheet).
   The kappa sheet needs a recalculation by Excel/LibreOffice after building.
3. `auto_labels.py`: labels of the automatic annotator (large language model) on the 100 units, blind and after the
   codebook; agreement with the gold file 83% (kappa 0.66) blind, 96% (kappa 0.92) with the codebook.
