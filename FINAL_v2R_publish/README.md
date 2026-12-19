# CH-GNN-96 v2-R — final (publication) model

Rerun and verified on 2026-12-16. The saved checkpoint reproduces the original v2-R run exactly.

## Files
- `FINAL_CHGNN96_v2R_clean.ipynb` — final model code (training + evaluation). Set C2DB_ROOT to a folder with index.csv and cif/.
- `best_plasma_hybrid_chgnn96_v2r_random_seed44.pt` — trained GINE–ANN (seed 44, best epoch 34, 211,749 parameters). Set REUSE_TRAINED = True to reload it; the GBM is refit in about 1 min.
- `CHGNN96_v2R_5fold_CV.ipynb` + `cv5_fold_models/` — 5-fold CV; the fold models are reused if they are placed in $C2DB_ROOT/cv5_v2r/.
- `predict_unlabelled_standalone_v2R.py` — predictions for the 9,572 unlabelled materials. NOTE: it hard-codes w_y = 0.4; the training run selects w_y = 0.3 on validation. The file here, `plasma_predictions_unlabelled_chgnn96_v2r_seed44_wy03.csv`, was made with w_y = 0.3.
- `application_screening_MLonly_v2R.py` + `screening_wy03/` — screening (227 screened, 198 in at least one application at w_y = 0.3).
- `v2R_rerun_seed44.log`, `v2R_rerun_summary.json`, `v2R_rerun_test_predictions.csv` — rerun output.
- Graph cache (optional, skips graph building): ../v2R_artifacts/plasma_graph_cache_00325893.tar

## Test results (417 test materials; 416 x / 410 y labelled)
Hybrid: MAE 0.897 / 0.994, RMSE 1.420 / 1.585, R² 0.850 / 0.856, accuracy 96.2% / 96.3% (x / y).
GINE–ANN (hard): MAE 1.050 / 1.132. HistGBM: MAE 0.936 / 1.049.
Blend weight (GINE–ANN): w = 0.3 for both axes, hard gating, X = Y averaging on isotropic lattices.
5-fold CV MAE: hybrid 0.921 ± 0.018 / 1.000 ± 0.058; GINE–ANN 1.046 / 1.151; HistGBM 0.914 / 0.991.
