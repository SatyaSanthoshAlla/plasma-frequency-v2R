# CH-GNN-96 v2-R: plasma frequency of 2D materials (C2DB)

Code, trained model and data behind the paper's hybrid GINE + GBM model for the in-plane plasma frequencies (ħω_px, ħω_py) of 2D monolayers.

## Layout
- `FINAL_v2R_publish/FINAL_CHGNN96_v2R_clean.ipynb` : hybrid model, training and test evaluation.
- `FINAL_v2R_publish/CHGNN96_v2R_5fold_CV.ipynb` + `cv5_fold_models/` : 5-fold cross-validation.
- `FINAL_v2R_publish/baselines/` : the single-branch baselines (GBM on tabular descriptors only, graph network on the crystal graph only).
- `FINAL_v2R_publish/best_plasma_hybrid_chgnn96_v2r_random_seed44.pt` : trained model (seed 44).
- `FINAL_v2R_publish/predict_unlabelled_standalone_v2R.py` : predictions for the 9,572 unlabelled monolayers.
- `FINAL_v2R_publish/plasma_predictions_unlabelled_chgnn96_v2r_seed44_wy04.csv` : the paper's predictions for those 9,572 monolayers (w_y = 0.4).
- `FINAL_v2R_publish/application_screening_MLonly_v2R.py` + `screening_wy04/` : the application screening (Table III): 222 screened, 187 candidates.
- `FINAL_v2R_publish/shap/` : SHAP analysis code (Fig. 3).
- `artifacts/graph_cache_parts/` : cached crystal graphs, split into 90 MB parts (optional, saves rebuilding graphs from the CIFs).
- `data/c2db/` : how to get the C2DB input data, which is not included here.

## Setup
```bash
# put C2DB index.csv and cif/ in c2db_data/ (see data/c2db/README.md)
cat artifacts/graph_cache_parts/plasma_graph_cache_00325893.tar.part* > plasma_graph_cache_00325893.tar
sha256sum -c artifacts/graph_cache_parts/plasma_graph_cache_00325893.tar.sha256
tar xf plasma_graph_cache_00325893.tar -C c2db_data/
export C2DB_ROOT=$PWD/c2db_data
```

## Reproduce the application screening (Table III: 222 screened, 187 candidates)
```bash
cd FINAL_v2R_publish
python application_screening_MLonly_v2R.py plasma_predictions_unlabelled_chgnn96_v2r_seed44_wy04.csv $C2DB_ROOT/index.csv screening_out
```
The last line printed is `screened: 222 | in at least one application: 187`, and `screening_out/` matches `screening_wy04/` exactly.

See `FINAL_v2R_publish/README.md` for details.

## Data credit
The structures and material properties used to train these models come from the
Computational 2D Materials Database (C2DB), Technical University of Denmark (https://2dhub.org/).
All credit for these data goes to the C2DB authors. If you use this work, please cite:

- S. Haastrup et al., "The Computational 2D Materials Database: high-throughput modeling and discovery of atomically thin crystals", *2D Mater.* **5**, 042002 (2018).
- M. N. Gjerding et al., "Recent progress of the Computational 2D Materials Database (C2DB)", *2D Mater.* **8**, 044002 (2021).

Use of the C2DB data is subject to the C2DB terms of use.
