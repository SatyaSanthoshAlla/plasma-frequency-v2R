# ============================================================
# 16. 5-FOLD CROSS-VALIDATION OF THE HYBRID (CH-GNN-96: GNN + GBM blend)
#     28 descriptors = 19 index.csv (incl. inversion symmetry, magnetic anisotropy xz,
#     total energy per atom) + 9 composition; the GNN also sees the CIF graph.
#     Folds: KFold(5, shuffle=True, random_state=42).
# ============================================================
# Run after the main cell. Every material is predicted exactly once by a model that
# never saw it. Inside each fold: 85% of the training part trains, 15% picks the epoch
# and the blend weights; tabular scaling is refit on the fold's training rows only.
from sklearn.model_selection import KFold
from scipy import stats

# The CV works on the full labelled material set of the main model (df, Y, raw, tab_all).
# The graph list is rebuilt here from df's UIDs and the graph cache, so the cell does not
# depend on the global `graphs` (another cell may have reused that name).
_uids = df[UID_COL].astype(str).tolist()
for _name, _arr in [("Y", Y), ("raw", raw), ("tab_all", tab_all)]:
    if len(_arr) != len(_uids):
        raise RuntimeError(f"{_name} has {len(_arr)} rows but df has {len(_uids)}: "
                           "run the main model cell again before this cell.")
if not np.array_equal(np.isnan(Y), df[TARGET_COLS].isna().to_numpy()) or \
        not np.allclose(np.nan_to_num(Y), np.nan_to_num(df[TARGET_COLS].to_numpy(np.float32))):
    raise RuntimeError("Y does not match df's targets: run the main model cell again before this cell.")
_graphs_before_cv = graphs
_cv_graphs = []
for _n, _uid in enumerate(_uids):
    _p = cif_files.get(norm_name(_uid))
    if _p is None:
        raise RuntimeError(f"No CIF found for {_uid}")
    _g = get_graph(_uid, _p)
    if str(_g.uid) != _uid:
        raise RuntimeError(f"Graph cache mismatch for {_uid} (got {_g.uid})")
    _g.tab_x = torch.tensor(tab_all[_n]).view(1, -1)
    _g.y = torch.tensor(Y[_n]).view(1, 2)
    _g.target_mask = torch.tensor(np.isfinite(Y[_n])).view(1, 2)
    _cv_graphs.append(_g)
graphs = _cv_graphs
print(f"CV material set: {len(graphs)} graphs (rebuilt from df UIDs and the graph cache)")

N_FOLDS = 5
CV_SEEDS = SEEDS                          # same single seed (44) as the main model
CV_GROUPED = False                      # True: folds never share a chemical formula (stricter)
CV_DIR = ROOT / "cv5_v2r"
CV_REUSE_FOLD_MODELS = True    # reload cv_fold{k}_seed44.pt from CV_DIR if present (the GNN does not depend on the GBM)
CV_DIR.mkdir(parents=True, exist_ok=True)

_saved = dict(train_loader=train_loader, val_loader=val_loader, BASE_RATE=BASE_RATE,
              MEAN_POS_LOG=MEAN_POS_LOG, RAW_SCALE=RAW_SCALE, LOG_SCALE=LOG_SCALE,
              members=members, ckpt_path=ckpt_path, tab_x=[g.tab_x for g in graphs])


def refit_tabular(fit_ids):
    """Median / signed-log / standardisation refit on fit_ids only (same recipe as section 7)."""
    med = np.nanmedian(raw[fit_ids], axis=0)
    med = np.where(np.isfinite(med), med, 0.0)
    imp = np.where(np.isnan(raw), med, raw)
    flags = np.abs(pd.DataFrame(imp[fit_ids]).skew().fillna(0).values) > 3.0
    tr_ = imp.copy()
    tr_[:, flags] = sign_log(tr_[:, flags])
    mu, sd = tr_[fit_ids].mean(axis=0), tr_[fit_ids].std(axis=0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    sc = np.clip((tr_ - mu) / sd, -CLIP_SCALED, CLIP_SCALED)
    tab = np.concatenate([sc, np.isnan(raw[:, miss_cols])], axis=1).astype(np.float32)
    for n, g in enumerate(graphs):
        g.tab_x = torch.tensor(tab[n]).view(1, -1)


def target_stats(ids):
    br, mpl, rs, ls = [], [], [], []
    for j in range(2):
        t = Y[ids, j]
        t = t[np.isfinite(t)]
        pos = t[t > ZERO_TOL]
        br.append(float(np.clip(len(pos) / max(len(t), 1), 0.02, 0.98)))
        mpl.append(float(np.log1p(pos).mean()) if len(pos) else 1.0)
        rs.append(float(max(t.std(), 1e-3)))
        ls.append(float(max(np.log1p(t).std(), 1e-3)))
    return br, mpl, rs, ls


all_ids = np.arange(len(graphs))
if CV_GROUPED:
    fold_iter = GroupKFold(n_splits=N_FOLDS).split(all_ids, groups=GROUPS)
else:
    fold_iter = KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(all_ids)

cv_rows = []
oof_pred = np.full((len(graphs), 2), np.nan, dtype=np.float32)
oof_gbm = np.full((len(graphs), 2), np.nan, dtype=np.float32)
oof_gnn = np.full((len(graphs), 2), np.nan, dtype=np.float32)
try:
    for fold, (fit_ids, hold_ids) in enumerate(fold_iter, start=1):
        t_fold = time.time()
        tr_ids, va_ids = train_test_split(fit_ids, test_size=0.15, random_state=SEED + fold)
        tr_ids, va_ids = np.sort(tr_ids), np.sort(va_ids)
        refit_tabular(tr_ids)
        BASE_RATE, MEAN_POS_LOG, RAW_SCALE, LOG_SCALE = target_stats(tr_ids)

        train_loader = DataLoader([graphs[i] for i in tr_ids], batch_size=BATCH_SIZE,
                                  shuffle=True, generator=loader_gen)
        val_loader = list(DataLoader([graphs[i] for i in va_ids], batch_size=BATCH_SIZE, shuffle=False))
        hold_loader = list(DataLoader([graphs[i] for i in hold_ids], batch_size=BATCH_SIZE, shuffle=False))
        ckpt_path = lambda s, _f=fold: CV_DIR / f"cv_fold{_f}_seed{s}.pt"

        print(f"\n===== CV fold {fold}/{N_FOLDS}: train {len(tr_ids)} | val {len(va_ids)} | held-out {len(hold_ids)} =====")
        members = []
        for s_ in CV_SEEDS:
            cp_ = ckpt_path(s_)
            if CV_REUSE_FOLD_MODELS and cp_.exists():
                m_ = PlasmaHybridGINE().to(DEVICE)
                m_.load_state_dict(torch.load(cp_, map_location=DEVICE, weights_only=False)["model_state_dict"])
                members.append(m_.eval())
                print(f"  reused fold model {cp_.name}")
            else:
                members.append(train_one_seed(s_)[0])
        g_val, g_hold = ensemble_predict(val_loader), ensemble_predict(hold_loader)
        b_val = gbm_predict(fit_gbm(tr_ids), va_ids)
        b_hold = gbm_predict(fit_gbm(fit_ids), hold_ids)
        cfg = pick_blend(g_val, b_val)
        f_res, f_pred = apply_blend(g_hold, b_hold, cfg)
        oof_pred[hold_ids] = f_pred
        oof_gbm[hold_ids] = b_hold["prob"] * b_hold["pos"]
        oof_gnn[hold_ids] = g_hold["prob"] * g_hold["pos"]

        for name, res, pred in [("GNN", g_hold, g_hold["prob"] * g_hold["pos"]),
                                ("GBM", b_hold, b_hold["prob"] * b_hold["pos"]),
                                ("Hybrid", f_res, f_pred)]:
            m = compute_metrics(res, pred)
            cv_rows.append({"fold": fold, "model": name, "mean_MAE": m["mean_MAE"],
                            "MAE_X": m["X"]["MAE"], "MAE_Y": m["Y"]["MAE"],
                            "RMSE_X": m["X"]["RMSE"], "RMSE_Y": m["Y"]["RMSE"],
                            "R2_X": m["X"]["R2"], "R2_Y": m["Y"]["R2"],
                            "F1_X": m["X"]["F1"], "F1_Y": m["Y"]["F1"]})
        print(pd.DataFrame(cv_rows[-3:]).round(4).to_string(index=False))
        print(f"fold {fold} done in {time.time() - t_fold:.0f}s")
finally:   # restore the main model's state so later cells are unaffected
    for n, g in enumerate(graphs):
        g.tab_x = _saved["tab_x"][n]
    train_loader, val_loader = _saved["train_loader"], _saved["val_loader"]
    BASE_RATE, MEAN_POS_LOG = _saved["BASE_RATE"], _saved["MEAN_POS_LOG"]
    RAW_SCALE, LOG_SCALE = _saved["RAW_SCALE"], _saved["LOG_SCALE"]
    members, ckpt_path = _saved["members"], _saved["ckpt_path"]
    graphs = _graphs_before_cv

cv_df = pd.DataFrame(cv_rows)
np.savez(CV_DIR / "cv5_oof.npz", y=Y, hybrid=oof_pred, gbm=oof_gbm, gnn=oof_gnn)
cv_df.to_csv(CV_DIR / "cv5_per_fold.csv", index=False)
metric_cols = ["mean_MAE", "MAE_X", "MAE_Y", "RMSE_X", "RMSE_Y", "R2_X", "R2_Y"]
cv_summary = cv_df.groupby("model")[metric_cols].agg(["mean", "std"])
print("\n" + "=" * 80 + f"\n{N_FOLDS}-FOLD CV SUMMARY (mean +/- std over folds)\n" + "=" * 80)
for model_name in ["GNN", "GBM", "Hybrid"]:
    r = cv_summary.loc[model_name]
    print(f"  {model_name:<7s} " + " | ".join(
        f"{c} {r[(c, 'mean')]:.4f}±{r[(c, 'std')]:.4f}" for c in ["mean_MAE", "R2_X", "R2_Y"]))
for model_name in ["GNN", "GBM", "Hybrid"]:
    r = cv_summary.loc[model_name]
    print(f"  {model_name:<7s} " + " | ".join(
        f"{c} {r[(c, 'mean')]:.4f}±{r[(c, 'std')]:.4f}" for c in ["MAE_X", "MAE_Y", "RMSE_X", "RMSE_Y"]))
cv_summary.to_csv(CV_DIR / "cv5_summary.csv")

# per-fold bar chart + out-of-fold parity plot
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 3, figsize=(17, 5))
piv = cv_df.pivot(index="fold", columns="model", values="mean_MAE")[["GNN", "GBM", "Hybrid"]]
piv.plot.bar(ax=axes[0], rot=0)
axes[0].set_ylabel("Mean MAE (eV Å$^{0.5}$)")
axes[0].set_title(f"{N_FOLDS}-fold CV: MAE per fold")
axes[0].grid(axis="y", alpha=0.25)
for ax, j, name in [(axes[1], 0, "Plasma X"), (axes[2], 1, "Plasma Y")]:
    ok = np.isfinite(Y[:, j]) & np.isfinite(oof_pred[:, j])
    t, p = Y[ok, j], oof_pred[ok, j]
    ax.scatter(t, p, s=10, alpha=0.5)
    lim = [0, max(t.max(), p.max())]
    ax.plot(lim, lim, "k--")
    ax.set_xlabel("Actual (eV Å$^{0.5}$)")
    ax.set_ylabel("Out-of-fold prediction (eV Å$^{0.5}$)")
    ax.set_title(f"{name} (all {ok.sum()} materials)\nR² = {r2(t, p):.4f} | MAE = {np.mean(np.abs(t - p)):.4f}")
    ax.grid(alpha=0.25)
plt.tight_layout()
plt.savefig(CV_DIR / "cv5_results.png", dpi=200, bbox_inches="tight")
plt.show()
print("CV results saved to:", CV_DIR)

# paired comparison over folds: is the hybrid better than GBM / GNN alone?
from scipy import stats
_p = cv_df.pivot(index="fold", columns="model", values="mean_MAE")
for other in ["GBM", "GNN"]:
    t = stats.ttest_rel(_p[other], _p["Hybrid"])
    print(f"Hybrid vs {other}: mean MAE diff {(_p[other] - _p['Hybrid']).mean():+.4f} | "
          f"hybrid better in {(_p['Hybrid'] < _p[other]).sum()}/{N_FOLDS} folds | paired t-test p = {t.pvalue:.3f}")




# ============================================================
# 17. RESULTS TABLE: per-fold and mean ± std, paired t-tests (hybrid vs GNN-only / GBM-only)
# ============================================================
cv_df["mean_RMSE"] = (cv_df["RMSE_X"] + cv_df["RMSE_Y"]) / 2
cv_df["mean_R2"] = (cv_df["R2_X"] + cv_df["R2_Y"]) / 2
cv_df.to_csv(CV_DIR / "cv5_per_fold.csv", index=False)
cols = ["mean_MAE", "mean_RMSE", "mean_R2", "MAE_X", "MAE_Y", "RMSE_X", "RMSE_Y", "R2_X", "R2_Y"]
print("Per-fold results:")
print(cv_df[["fold", "model"] + cols].round(4).to_string(index=False))

tab = cv_df.groupby("model")[cols].agg(["mean", "std"]).loc[["GNN", "GBM", "Hybrid"]]
paper = pd.DataFrame({c: [f"{tab.loc[m, (c, 'mean')]:.3f} ± {tab.loc[m, (c, 'std')]:.3f}"
                          for m in tab.index] for c in cols},
                     index=["GNN only", "GBM-28 only", "Hybrid v2-R"])
print("\nMean ± std over 5 folds:")
print(paper.to_string())
paper.to_csv(CV_DIR / "cv5_table.csv")

rows_t = []
for metric, better_low in [("mean_MAE", True), ("mean_RMSE", True), ("mean_R2", False)]:
    pv = cv_df.pivot(index="fold", columns="model", values=metric)
    for other in ["GNN", "GBM"]:
        d = pv[other] - pv["Hybrid"]
        t = stats.ttest_rel(pv[other], pv["Hybrid"])
        wins = int(((pv["Hybrid"] < pv[other]) if better_low else (pv["Hybrid"] > pv[other])).sum())
        rows_t.append({"metric": metric, "comparison": f"Hybrid vs {other}",
                       "mean_diff (other - hybrid)": round(d.mean(), 4), "std_diff": round(d.std(), 4),
                       "t": round(t.statistic, 3), "p_two_sided": round(t.pvalue, 4),
                       "hybrid_better_folds": f"{wins}/{N_FOLDS}"})
ttest_df = pd.DataFrame(rows_t)
print("\nPaired t-tests over folds (df = 4):")
print(ttest_df.to_string(index=False))
ttest_df.to_csv(CV_DIR / "cv5_paired_ttests.csv", index=False)

# reference: earlier 5-fold CV on the same folds
print("\nReference, v2 5-fold CV (interband polarizability as input): "
      "Hybrid 0.951 ± 0.033 | GBM-28 0.976 ± 0.032 | GNN 1.099 ± 0.080")
_v2 = ROOT / "cv5_v2" / "cv5_per_fold.csv"
if _v2.exists():
    p2 = pd.read_csv(_v2).pivot(index="fold", columns="model", values="mean_MAE")
    pr = cv_df.pivot(index="fold", columns="model", values="mean_MAE")
    for m in ["Hybrid", "GBM", "GNN"]:
        t = stats.ttest_rel(pr[m], p2[m])
        print(f"  v2-R vs v2 {m:<6s}: diff {(pr[m] - p2[m]).mean():+.4f} | paired t-test p = {t.pvalue:.3f}")
