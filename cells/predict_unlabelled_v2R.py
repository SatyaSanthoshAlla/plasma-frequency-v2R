# ============================================================
# 16. PREDICT Px / Py FOR UNLABELLED C2DB MATERIALS (CH-GNN-96 hybrid only)
# ============================================================
# Run after the main model cell. Everything the hybrid needs is taken from its checkpoint
# (feature list, training medians / scaling, split, GNN weights) and rebuilt inside this cell,
# so other cells in the same kernel (e.g. GBM-only or GNN-only baselines) cannot change it.
# Uses from the main cell: the helper functions and the validation-chosen blend_cfg / sym_on.
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

print("\n" + "=" * 80 + "\nPREDICTING UNLABELLED MATERIALS (hybrid)\n" + "=" * 80)
HYB_CKPT = ROOT / "best_plasma_hybrid_chgnn96_v2r_random_seed44.pt"
if not HYB_CKPT.exists():
    raise FileNotFoundError(f"{HYB_CKPT} not found: run the main model cell first.")
_ck = torch.load(HYB_CKPT, map_location="cpu", weights_only=False)
H_FEAT = list(_ck["feature_cols"])
H_MED, H_MEAN, H_STD = _ck["medians"], _ck["t_mean"], _ck["t_std"]
H_LOG = np.asarray(_ck["log_flags"], bool)
H_TRAIN, H_VAL, H_TEST = (np.asarray(_ck[k]) for k in ("train_idx", "val_idx", "test_idx"))
assert len(H_FEAT) == 28, f"checkpoint has {len(H_FEAT)} features, expected 28"
H_BLEND, H_SYM = [dict(c) for c in blend_cfg], bool(sym_on)
print(f"Checkpoint: {HYB_CKPT.name} | {len(H_FEAT)} tabular inputs | best epoch {_ck.get('best_epoch')}")
print("Blend (validation-chosen): " + " | ".join(
    f"{ax}: w_gnn={c['w_gnn']:.2f}, {c['mode']}" for ax, c in zip(["X", "Y"], H_BLEND))
      + f" | X = Y rule on isotropic lattices: {H_SYM}")

# --- GNN: a fresh model loaded with the checkpoint weights ---
try:
    h_gnn = PlasmaHybridGINE().to(DEVICE)
    h_gnn.load_state_dict(_ck["model_state_dict"])
except Exception as e:
    raise RuntimeError("The model class in memory does not match the hybrid checkpoint (another "
                       "notebook cell redefined it). Restart the kernel, run the main model cell, "
                       f"then this cell.\n{e}")
h_gnn.eval()


def h_prepare(frame):
    """index.csv descriptors + CIF graph + composition features for the rows of frame."""
    frame = frame.reset_index(drop=True)
    for c in CANDIDATE_FEATURES:
        if c in frame.columns:
            frame[c] = pd.to_numeric(frame[c], errors="coerce")
    add_engineered_features(frame)
    frame["Inversion symmetry (yes=1)"] = frame["Inversion symmetry"].map({"Yes": 1.0, "No": 0.0})
    frame["Magnetic anisotropy energy, xz [meV/unit cell]"] = pd.to_numeric(
        frame["Magnetic anisotropy energy, xz [meV/unit cell]"], errors="coerce")
    frame["Total energy per atom [eV]"] = (pd.to_numeric(frame["Energy [eV]"], errors="coerce")
                                           / pd.to_numeric(frame["Number of atoms"], errors="coerce"))
    skipped_, ok_, gs = [], [], []
    for n in range(len(frame)):
        uid = frame.at[n, UID_COL]
        p = cif_files.get(norm_name(uid))
        if p is None:
            skipped_.append((uid, "no CIF file"))
            continue
        try:
            gs.append(get_graph(uid, p))
            ok_.append(n)
        except Exception as e:
            skipped_.append((uid, f"graph build failed: {e}"))
        if (n + 1) % 2000 == 0 or n == len(frame) - 1:
            print(f"  graphs {n + 1:,}/{len(frame):,}")
    frame = frame.iloc[ok_].reset_index(drop=True)
    comp_ = np.array([composition_features(g) for g in gs], dtype=np.float64)
    for k, name in enumerate(COMP_NAMES):
        frame[name] = comp_[:, k]
    for c in H_FEAT:
        if c not in frame.columns:
            frame[c] = np.nan
    raw_ = frame[H_FEAT].values.astype(np.float64)
    imp_ = np.where(np.isnan(raw_), H_MED, raw_)
    imp_[:, H_LOG] = sign_log(imp_[:, H_LOG])
    tab_ = np.clip((imp_ - H_MEAN) / H_STD, -CLIP_SCALED, CLIP_SCALED).astype(np.float32)
    y_ = frame[TARGET_COLS].apply(pd.to_numeric, errors="coerce").values.astype(np.float32)
    for n, g in enumerate(gs):
        g.tab_x = torch.tensor(tab_[n]).view(1, -1)
        g.y = torch.tensor(y_[n]).view(1, 2)
        g.target_mask = torch.tensor(np.isfinite(y_[n])).view(1, 2)
    cell_ = np.concatenate([g.cell_x.numpy() for g in gs], axis=0)
    return frame, gs, raw_, y_, cell_, skipped_


def h_gnn_predict(gs):
    prob, pos_log = [], []
    with torch.no_grad():
        for batch in DataLoader(gs, batch_size=64, shuffle=False):
            o = h_gnn(batch.to(DEVICE))
            prob.append(o["p_active"].cpu())
            pos_log.append(o["pos_log"].cpu())
    prob, pos_log = torch.cat(prob).numpy(), torch.cat(pos_log).numpy()
    return {"prob": prob, "pos_log": pos_log, "pos": np.expm1(pos_log)}


# --- GBM ensemble on the 28 descriptors, refit on train + val as for the test set ---
H_GBM_CONFIGS = [
    dict(learning_rate=0.05, max_depth=5, min_samples_leaf=15, l2_regularization=1.0),
    dict(learning_rate=0.03, max_depth=3, min_samples_leaf=20, l2_regularization=3.0),
    dict(learning_rate=0.05, max_depth=None, max_leaf_nodes=15, min_samples_leaf=10,
         l2_regularization=0.5),
]


def h_gbm_kwargs(n_rows, seed, **cfg):
    small = n_rows < 150
    kw = dict(max_iter=100 if small else 500, learning_rate=0.05, max_depth=5,
              min_samples_leaf=15, l2_regularization=1.0, early_stopping=not small,
              validation_fraction=0.15, n_iter_no_change=25, random_state=seed)
    kw.update(cfg)
    if small:
        kw["min_samples_leaf"] = min(kw["min_samples_leaf"], 10)
    return kw


def h_fit_gbm(X, Yv, fit_ids):
    models = []
    for j in range(2):
        lab = fit_ids[np.isfinite(Yv[fit_ids, j])]
        yj = Yv[lab, j]
        act = (yj > ZERO_TOL).astype(int)
        pos_rows = lab[act == 1]
        clfs, regs = [], []
        for k, cfg in enumerate(H_GBM_CONFIGS):
            if 0 < act.sum() < len(act):
                clfs.append(HistGradientBoostingClassifier(
                    **h_gbm_kwargs(len(lab), SEED + k, **cfg)).fit(X[lab], act))
            if len(pos_rows) >= 5:
                regs.append(HistGradientBoostingRegressor(
                    **h_gbm_kwargs(len(pos_rows), SEED + k, **cfg)).fit(
                    X[pos_rows], np.log1p(Yv[pos_rows, j])))
        models.append((clfs, regs, float(act.mean()),
                       float(np.log1p(yj[act == 1]).mean()) if act.any() else 0.0))
    return models


def h_gbm_predict(models, X):
    assert X.shape[1] == 28, f"GBM input has {X.shape[1]} columns, expected 28"
    prob = np.zeros((len(X), 2), np.float32)
    pos_log = np.zeros((len(X), 2), np.float32)
    for j, (clfs, regs, rate, mean_log) in enumerate(models):
        prob[:, j] = np.mean([c.predict_proba(X)[:, 1] for c in clfs], axis=0) if clfs else rate
        pos_log[:, j] = np.mean([r.predict(X) for r in regs], axis=0) if regs else mean_log
    pos_log = np.clip(pos_log, 0.0, 8.0)
    return {"prob": prob, "pos_log": pos_log, "pos": np.expm1(pos_log)}


def h_hybrid(gnn_r, gbm_r, y_, cell_):
    gnn_r = dict(gnn_r, y=y_, mask=np.isfinite(y_))
    res, pred = apply_blend(gnn_r, gbm_r, H_BLEND)
    iso = iso_flags(cell_)
    if H_SYM:
        pred = symmetrize(pred, iso)
    return res, pred, iso


full = pd.read_csv(INDEX_CSV, low_memory=False).replace([np.inf, -np.inf], np.nan)
full[UID_COL] = full[UID_COL].astype(str).str.strip()
for c in TARGET_COLS:
    full[c] = pd.to_numeric(full[c], errors="coerce")
has_label = full[TARGET_COLS].notna().any(axis=1)

# --- labelled materials: same rows and split as the main model; check the test MAE ---
print("\nLabelled materials (GBM training rows + test check):")
lab_df = full[has_label].drop_duplicates(subset=UID_COL)
lab_df, lab_graphs, lab_raw, lab_y, lab_cell, _ = h_prepare(lab_df)
if len(lab_df) != len(H_TRAIN) + len(H_VAL) + len(H_TEST):
    raise RuntimeError(f"Rebuilt {len(lab_df)} labelled materials, the checkpoint split has "
                       f"{len(H_TRAIN) + len(H_VAL) + len(H_TEST)}: check that index.csv / cif/ are "
                       "the ones used for training.")
h_gbm = h_fit_gbm(lab_raw, lab_y, np.concatenate([H_TRAIN, H_VAL]))
_res_t, _pred_t, _ = h_hybrid(h_gnn_predict([lab_graphs[i] for i in H_TEST]),
                              h_gbm_predict(h_gbm, lab_raw[H_TEST]), lab_y[H_TEST], lab_cell[H_TEST])
_mae = [float(np.nanmean(np.abs(lab_y[H_TEST, j] - _pred_t[:, j]))) for j in range(2)]
print(f"Hybrid test MAE (check): Px {_mae[0]:.4f} | Py {_mae[1]:.4f} | mean {np.mean(_mae):.4f}")

# --- unlabelled materials ---
new = full[~has_label].copy()
n_rows_unlab = len(new)
new = new[~new[UID_COL].isin(set(full.loc[has_label, UID_COL]))]   # UID labelled in another row
n_dup_labelled = n_rows_unlab - len(new)
new = new.drop_duplicates(subset=UID_COL)
print(f"\nRows without any plasma label: {n_rows_unlab:,} | UID labelled in another row: "
      f"{n_dup_labelled:,} | unique materials to predict: {len(new):,}")
new, new_graphs, raw_new, _, cell_new, skipped = h_prepare(new)
print(f"Graphs OK: {len(new_graphs):,} | skipped: {len(skipped):,}")

res_new, pred_new, iso_new = h_hybrid(h_gnn_predict(new_graphs), h_gbm_predict(h_gbm, raw_new),
                                      np.full((len(new), 2), np.nan, np.float32), cell_new)
a_new = anisotropy(pred_new[:, 0], pred_new[:, 1])   # A = (Px - Py) / (Px + Py), both axes metallic

# Materials without a PBE band gap in C2DB get the training median gap by imputation, which
# makes the model call them metallic. Their main prediction columns are left empty by default;
# the raw model output is kept in separate columns.
miss_new = np.isnan(raw_new)
gap_missing = miss_new[:, H_FEAT.index("Band gap (PBE) [eV]")]
PREDICT_NO_GAP = False
keep = (~gap_missing) | PREDICT_NO_GAP
pred_main = np.where(keep[:, None], pred_new, np.nan)
prob_main = np.where(keep[:, None], res_new["prob"], np.nan)

out = pd.DataFrame({
    UID_COL: new[UID_COL],
    "Formula": new["Formula"] if "Formula" in new.columns else "",
    "Predicted Px [eV Å0.5]": pred_main[:, 0],
    "Predicted Py [eV Å0.5]": pred_main[:, 1],
    "p_active X": prob_main[:, 0],
    "p_active Y": prob_main[:, 1],
    "A = (Px - Py) / (Px + Py)": np.where(keep, a_new, np.nan),
    "Predicted metallic X": np.where(keep, pred_new[:, 0] > ZERO_TOL, np.nan),
    "Predicted metallic Y": np.where(keep, pred_new[:, 1] > ZERO_TOL, np.nan),
    "Isotropic lattice (X = Y enforced)": iso_new & H_SYM,
    "Band gap (PBE) available": ~gap_missing,
    "N descriptors imputed (of 28)": miss_new.sum(axis=1),
    "Raw output Px (incl. no band gap)": pred_new[:, 0],
    "Raw output Py (incl. no band gap)": pred_new[:, 1],
    "Raw p_active X": res_new["prob"][:, 0],
    "Raw p_active Y": res_new["prob"][:, 1],
})
UNLAB_CSV = ROOT / "plasma_predictions_unlabelled_chgnn96_v2r_seed44.csv"
SKIP_CSV = ROOT / "plasma_predictions_unlabelled_chgnn96_v2r_seed44_skipped.csv"
out.to_csv(UNLAB_CSV, index=False)
pd.DataFrame(skipped, columns=[UID_COL, "Reason"]).to_csv(SKIP_CSV, index=False)

met = (pred_new > ZERO_TOL).any(axis=1)
print(f"\nMaterials predicted: {len(out):,} -> {UNLAB_CSV}")
print(f"  with a band gap (main columns filled): {int(keep.sum()):,} | no PBE band gap (left empty, "
      f"set PREDICT_NO_GAP = True to fill): {int((~keep).sum()):,}")
print(f"Skipped: {len(skipped):,} -> {SKIP_CSV}")
print(f"Predicted metallic (Px > 0 or Py > 0) among rows with a band gap: {int((met & keep).sum()):,} "
      f"of {int(keep.sum()):,}")
print("\nPredicted Px / Py / A of predicted metals (rows with a band gap):")
print(out.loc[met & keep, ["Predicted Px [eV Å0.5]", "Predicted Py [eV Å0.5]",
                           "A = (Px - Py) / (Px + Py)"]].describe().round(3).to_string())
