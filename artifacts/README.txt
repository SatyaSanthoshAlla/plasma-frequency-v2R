CH-GNN-96 v2-R (FINAL) - artifacts to continue without retraining
=================================================================
best_plasma_hybrid_chgnn96_v2r_random_seed44.pt
    Trained GNN of the final v2-R hybrid (seed 44, random split, lambda_cls 0.3 / lambda_reg 0.7).
    Contains model_state_dict, fingerprint, medians, t_mean, t_std, log_flags, feature_cols,
    train/val/test indices. Test MAE of the hybrid: 0.946 (Px 0.897, Py 0.994).

plasma_graph_cache_00325893.tar
    Cached periodic crystal graphs (one .pt per C2DB UID, 12,342 files: labelled + unlabelled),
    cutoff 5 A, 32 RBF. Saves rebuilding graphs from the CIFs.

scripts.tar.gz
    scripts/v2r_src.py      = the final notebook code (same as FINAL_CHGNN96_v2R.ipynb)
    scripts/v2r_reuse.py    = same with REUSE_TRAINED = True (reloads the checkpoint)
    cells/shap_hybrid_v2R.py = hybrid SHAP cell (run after v2r_reuse.py)
    cells/predict_unlabelled.py = unlabelled-material prediction cell (written for v1; for v2-R
                              the GBM input must be X_gbm = raw, and the 3 replacement columns built
                              as in v2r_src.py section 3)
    plus the other scripts/cells used in this work (v1, v2, v3, CV, seeds, screening).

HOW TO RELOAD
1. Make a data folder with index.csv and cif/ (from cif.zip in the uploads).
2. Copy the .pt checkpoint into that folder.
3. Extract the graph cache there:  tar xf plasma_graph_cache_00325893.tar -C <data folder>
4. Run v2r_reuse.py (or FINAL_CHGNN96_v2R.ipynb with REUSE_TRAINED = True) with
   C2DB_ROOT=<data folder> and C2DB_CV=0. The GNN is reloaded (fingerprint must match:
   same index.csv, same split, MODEL_VERSION "chgnn96_v2r_seed44"); the GBM is refit in ~1 min.
