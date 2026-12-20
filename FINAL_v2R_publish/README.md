# CH-GNN-96 v2-R — final (publication) model

Rerun and verified on 2026-12-16. The saved checkpoint reproduces the original v2-R run exactly.

## Files
- `FINAL_CHGNN96_v2R_clean.ipynb` — final model code (training + evaluation). Set C2DB_ROOT to a folder with index.csv and cif/.
- `best_plasma_hybrid_chgnn96_v2r_random_seed44.pt` — trained GINE–ANN (seed 44, best epoch 34, 211,749 parameters). Set REUSE_TRAINED = True to reload it; the GBM is refit in about 1 min.
- `CHGNN96_v2R_5fold_CV.ipynb` + `cv5_fold_models/` — 5-fold CV; the fold models are reused if they are placed in $C2DB_ROOT/cv5_v2r/.
- `predict_unlabelled_standalone_v2R.py` — predictions for the 9,572 unlabelled materials (blend weight w_y = 0.4 for the y axis).
- `plasma_predictions_unlabelled_chgnn96_v2r_seed44_wy04.csv` — the unlabelled predictions used in the paper (w_y = 0.4). Sr4Mn2Cl2O6: Px = Py = 5.93 eV Å^0.5.
- `application_screening_MLonly_v2R.py` + `screening_wy04/` — application screening used in the paper (Table III): 222 screened, 187 in at least one application. Re-run with `python application_screening_MLonly_v2R.py plasma_predictions_unlabelled_chgnn96_v2r_seed44_wy04.csv index.csv screening_wy04`; it reproduces these files exactly.
- The w_y = 0.3 predictions and screening (227 screened, 198 candidates) are kept in `../rerun_2026-12-16/` for reference.
- `v2R_rerun_seed44.log`, `v2R_rerun_summary.json`, `v2R_rerun_test_predictions.csv` — rerun output.
- Graph cache (optional, skips graph building): ../v2R_artifacts/plasma_graph_cache_00325893.tar

## Test results of the 2026-12-16 rerun (417 test materials; 416 x / 410 y labelled)
Hybrid: MAE 0.897 / 0.994, RMSE 1.420 / 1.585, R² 0.850 / 0.856, accuracy 96.2% / 96.3% (x / y).
GINE–ANN (hard): MAE 1.050 / 1.132. HistGBM: MAE 0.936 / 1.049.
Blend weight (GINE–ANN): w = 0.3 for both axes, hard gating, X = Y averaging on isotropic lattices.
5-fold CV MAE: hybrid 0.921 ± 0.018 / 1.000 ± 0.058; GINE–ANN 1.046 / 1.151; HistGBM 0.914 / 0.991.

## Paper numbers not reproduced by the files in this repo
The manuscript's Table II reports numbers from a separate run that is not in this repo. No file here reproduces them:

| | Paper | This repo (rerun / cv5_v2r) |
|---|---|---|
| Hybrid test MAE x / y | 0.895 / 0.987 | 0.897 / 0.994 |
| Hybrid test R² x / y | 0.849 / 0.857 | 0.850 / 0.856 |
| Hybrid test accuracy x / y | 96.6% / 96.1% | 96.2% / 96.3% |
| Hybrid 5-fold CV MAE x / y | 0.916 / 0.975 | 0.921 / 1.000 |
| GBM test MAE x / y | 1.061 / 1.159 | 0.936 / 1.049 |
| GBM 5-fold CV MAE x / y | 1.001 / 1.102 | 0.914 / 0.991 |
| Graph network test MAE x / y | 1.608 / 1.876 | 1.050 / 1.132 |
| Graph network 5-fold CV MAE x / y | 1.845 / 2.099 | 1.046 / 1.151 |

The paper also says the hybrid beats both baselines on every fold with paired t-tests at p < 0.001. In `cv5_v2r/cv5_paired_ttests.csv` the hybrid beats the graph network on 5/5 folds (p = 0.014) and the GBM on only 3/5 folds (p = 0.62).

The unlabelled predictions and screening above (w_y = 0.4) are the paper's files and do match Table III.
