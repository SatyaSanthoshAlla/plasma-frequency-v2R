# v2-R formula-grouped 5-fold CV (2026-12-19)

Same pipeline as cv5_v2r/ (random KFold), but folds come from GroupKFold on the reduced
chemical formula, and the inner 85/15 train/val split inside each fold is also grouped
(GroupShuffleSplit). Formula overlap held-out vs fit = 0 and val vs train = 0 in every fold.
GNN retrained per fold (seed 44), GBM refit per fold, blend re-selected on each fold's val.
Code: cv5_cell_v2R_grouped.py (run after the main v2-R cell). Log: grouped_cv_run.log.

| Model  | Random CV MAE x / y | Grouped CV MAE x / y | Grouped R2 x / y |
|--------|---------------------|----------------------|------------------|
| Hybrid | 0.921±0.018 / 1.000±0.058 | 0.900±0.078 / 0.970±0.085 | 0.832 / 0.848 |
| GBM-28 | 0.914±0.034 / 0.991±0.050 | 0.930±0.060 / 1.005±0.084 | 0.826 / 0.843 |
| GINE   | 1.046±0.073 / 1.151±0.113 | 1.023±0.064 / 1.148±0.061 | 0.768 / 0.780 |

Grouped CV, paired t-test on mean MAE over folds: hybrid better than GBM in 5/5 folds
(diff 0.032, p = 0.012) and better than GINE in 5/5 folds (diff 0.150, p < 0.001).
