# Machine Learning for Prediction of Plasma Frequencies in 2D Materials: A Hybrid Crystal-Graph Approach

Code, trained model and predictions for the paper

> S. S. Alla, T. M. Kumar, N. Abishek, V. S, A. R. Menon and A. Mahajan,
> "Machine Learning for Prediction of Plasma Frequencies in 2D Materials: A Hybrid Crystal-Graph Approach", submitted to *Scientific Reports*.

The hybrid model combines a GINE–ANN branch (crystal graph + 28 descriptors) and a HistGBM branch (the same 28 descriptors) to predict the in-plane plasma frequencies ħω_P,x and ħω_P,y of 2D monolayers from the Computational 2D Materials Database (C2DB). Each branch first predicts whether the plasma frequency is zero or finite, then its value; the two branches are blended with weights chosen on the validation set.

## Paper items and the files behind them

| Paper | Files |
|---|---|
| Fig. 1, hybrid model; Table I, descriptors | `FINAL_v2R_publish/FINAL_CHGNN96_v2R_clean.ipynb` |
| Table II, Hybrid row (test set) | `FINAL_v2R_publish/FINAL_CHGNN96_v2R_clean.ipynb`, `FINAL_v2R_publish/best_plasma_hybrid_chgnn96_v2r_random_seed44.pt` |
| Table II, five-fold CV | `FINAL_v2R_publish/CHGNN96_v2R_5fold_CV.ipynb`, `FINAL_v2R_publish/cv5_fold_models/` |
| Table II, "GBM C2DB descriptors only" | `FINAL_v2R_publish/baselines/gbm_index19_v2R.py`; its output (test predictions, per-fold CV, metrics) in `FINAL_v2R_publish/baselines/gbm_index19_v2R_results/` |
| Table II, "GNN crystal graph only" | `FINAL_v2R_publish/baselines/gnn_graph_only_single.py` |
| Fig. 3, SHAP analysis | `FINAL_v2R_publish/shap/` |
| Predictions for the 9,572 unlabelled monolayers | `FINAL_v2R_publish/predict_unlabelled_standalone_v2R.py`, `FINAL_v2R_publish/plasma_predictions_unlabelled_chgnn96_v2r_seed44_wy04.csv` |
| Table III, application screening (222 screened, 187 candidates) | `FINAL_v2R_publish/application_screening_MLonly_v2R.py`, `FINAL_v2R_publish/screening_wy04/` |
| 70:15:15 split and CV folds of the 2,770 labelled monolayers | `data/split_v2R.csv` |

Other files: `artifacts/graph_cache_parts/` (cached crystal graphs, optional), `data/c2db/README.md` (how to get the C2DB input data), `requirements.txt`, `LICENSE` (MIT).

## Setup
```bash
pip install -r requirements.txt
# put C2DB index.csv and cif/ in c2db_data/ (see data/c2db/README.md)
cat artifacts/graph_cache_parts/plasma_graph_cache_00325893.tar.part* > plasma_graph_cache_00325893.tar
sha256sum -c artifacts/graph_cache_parts/plasma_graph_cache_00325893.tar.sha256
tar xf plasma_graph_cache_00325893.tar -C c2db_data/
export C2DB_ROOT=$PWD/c2db_data
```

## Reproduce
**Hybrid model (Table II, Hybrid):** open `FINAL_v2R_publish/FINAL_CHGNN96_v2R_clean.ipynb`. Set `REUSE_TRAINED = True` to reload the trained GINE–ANN branch; the HistGBM branch is refit in about 1 min.

**GBM baseline (Table II, "GBM C2DB descriptors only"):**
```bash
python FINAL_v2R_publish/baselines/gbm_index19_v2R.py
```
Runs in under a minute and prints the test metrics and the five-fold CV. With scikit-learn 1.10.0 it gives test MAE 1.061 / 1.170 and CV MAE 1.004 ± 0.010 / 1.103 ± 0.046 (x / y), against 1.061 / 1.159 and 1.001 ± 0.012 / 1.102 ± 0.046 in Table II. Small differences come from library versions.

**Application screening (Table III):**
```bash
cd FINAL_v2R_publish
python application_screening_MLonly_v2R.py plasma_predictions_unlabelled_chgnn96_v2r_seed44_wy04.csv $C2DB_ROOT/index.csv screening_out
```
Prints `screened: 222 | in at least one application: 187`; `screening_out/` matches `screening_wy04/` exactly.

See `FINAL_v2R_publish/README.md` for details of each file.

## Data credit
The structures and material properties come from the Computational 2D Materials Database (C2DB), Technical University of Denmark (https://2dhub.org/). All credit for these data goes to the C2DB authors. If you use this work, please also cite:

- S. Haastrup et al., "The Computational 2D Materials Database: high-throughput modeling and discovery of atomically thin crystals", *2D Mater.* **5**, 042002 (2018).
- M. N. Gjerding et al., "Recent progress of the Computational 2D Materials Database (C2DB)", *2D Mater.* **8**, 044002 (2021).

Use of the C2DB data is subject to the C2DB terms of use.
