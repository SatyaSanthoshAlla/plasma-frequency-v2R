# CH-GNN-96 v2-R: final model

## Files
- `FINAL_CHGNN96_v2R_clean.ipynb` : hybrid model code (training and evaluation). Set `C2DB_ROOT` to a folder with `index.csv` and `cif/`.
- `best_plasma_hybrid_chgnn96_v2r_random_seed44.pt` : trained GINE network (seed 44). Set `REUSE_TRAINED = True` to reload it; the GBM is refit in about 1 min.
- `CHGNN96_v2R_5fold_CV.ipynb` + `cv5_fold_models/` : 5-fold CV (shuffled, seed 42). The fold models are reused if placed in `$C2DB_ROOT/cv5_v2r/`.
- `baselines/gbm_index19_v2R.py` : GBM baseline on the 19 C2DB descriptors (hard gating, paper Eq. 6). Standalone, no PyTorch.
- `baselines/gnn_graph_only_single.py` : graph-network baseline on the crystal graph only.
- `predict_unlabelled_standalone_v2R.py` : predictions for the 9,572 unlabelled materials (GNN blend weight w_y = 0.4 for the y axis).
- `plasma_predictions_unlabelled_chgnn96_v2r_seed44_wy04.csv` : the paper's unlabelled predictions (w_y = 0.4).
- `application_screening_MLonly_v2R.py` : application screening. Filters: dynamically stable, Px > 0 and Py > 0, heat of formation <= 0, p_active > 0.8 on both axes, PBE band gap available, E_hull <= 0.2 eV/atom.
- `screening_wy04/` : its output for the paper (Table III): `screening_pool_MLonly_v2R.csv` (222 screened), `application_rankings_7apps_MLonly_v2R.csv` (187 candidates, ranked per application), `table_apptop_7apps_MLonly_v2R.tex` (top-3 table).
- `shap/` : SHAP analysis of the hybrid model.

## Run the screening
```bash
python application_screening_MLonly_v2R.py plasma_predictions_unlabelled_chgnn96_v2r_seed44_wy04.csv <C2DB folder>/index.csv screening_out
```
Prints `screened: 222 | in at least one application: 187`.

## Note on Table II
The test and cross-validation numbers in the paper's Table II come from the authors' final run. Re-training or reloading with the code and checkpoint here gives close but not identical values (for example hybrid test MAE 0.897 / 0.994 for x / y, against 0.895 / 0.987 in the paper). The GBM baseline gives test MAE 1.061 / 1.170 against 1.061 / 1.159.
