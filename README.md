# CH-GNN-96 v2-R: plasma frequency of 2D materials (C2DB)

Private archive of the final v2-R hybrid model (CH-GNN-96 graph network + GBM), its data, and all results.

## Layout
- `data/c2db/` : how to get the C2DB input data (`index.csv` and `cif/`), which is not included here.
- `FINAL_v2R_publish/` : final notebooks, standalone prediction/screening scripts, trained checkpoint, 5-fold CV models, and the paper's unlabelled predictions and screening (w_y = 0.4: 222 screened, 187 candidates, Table III). See its README for which paper numbers the files reproduce.
- `*.ipynb` (root) : v2-R training, 5-fold CV and SHAP notebooks.
- `artifacts/` : trained checkpoint, scripts bundle, and the cached crystal graphs (split into 90 MB parts, see below). `artifacts/README.txt` explains how to reload without retraining.
- `cv5_v2r/`, `cv5_v2r_grouped/` : random and formula-grouped 5-fold CV results and fold models.
- `parity_plots_v2R*/`, `shap_v2R*/`, `figures/` : figures.
- `screening/` : full application screening outputs (w_y = 0.4, as in the paper).
- `rerun_2026-12-16/` : 16 Dec seed-44 rerun, with w_y = 0.3 and 0.4 predictions and screening for comparison.
- `dft_check/` : GPAW DFT spot-checks of predicted candidates vs ML.
- `magnetic_check/`, `csv_check/`, `literature/` : supporting checks.
- `cells/` : standalone Python cells used in the work.

## Running
```bash
# put C2DB index.csv and cif/ in c2db_data/ (see data/c2db/README.md)
cat artifacts/graph_cache_parts/plasma_graph_cache_00325893.tar.part* > plasma_graph_cache_00325893.tar
sha256sum -c artifacts/graph_cache_parts/plasma_graph_cache_00325893.tar.sha256
tar xf plasma_graph_cache_00325893.tar -C c2db_data/
export C2DB_ROOT=$PWD/c2db_data
```
Then open `FINAL_v2R_publish/FINAL_CHGNN96_v2R_clean.ipynb`.

## Data credit
The structures and material properties used to train these models come from the
Computational 2D Materials Database (C2DB), Technical University of Denmark (https://2dhub.org/).
All credit for these data goes to the C2DB authors. If you use this work, please cite:

- S. Haastrup et al., "The Computational 2D Materials Database: high-throughput modeling and discovery of atomically thin crystals", *2D Mater.* **5**, 042002 (2018).
- M. N. Gjerding et al., "Recent progress of the Computational 2D Materials Database (C2DB)", *2D Mater.* **8**, 044002 (2021).

Use of the C2DB data is subject to the C2DB terms of use.
