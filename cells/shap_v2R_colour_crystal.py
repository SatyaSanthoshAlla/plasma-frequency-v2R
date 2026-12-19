# ============================================================
# Re-plot the hybrid SHAP figures with the "Crystal structure" dots coloured.
# Run after the SHAP cell (needs SV, EMB_ALL, test_idx, raw, FEAT_LABELS, HYB_DIR, ...).
# Crystal structure has no single raw value, so its dots are coloured by the first
# principal component of the 32 graph-embedding features (one number per material that
# summarises its crystal graph). Low/High = low/high position along that component.
# ============================================================
from sklearn.decomposition import PCA

_emb_test = EMB_ALL[test_idx]
_pc1 = PCA(n_components=1, random_state=SEED).fit_transform(
    (_emb_test - _emb_test.mean(0)) / (_emb_test.std(0) + 1e-12))[:, 0]
# orient PC1 so that "High" goes with a larger crystal-structure SHAP value (combined axes)
if np.corrcoef(_pc1, SV[:, -1, :].mean(axis=1))[0, 1] < 0:
    _pc1 = -_pc1
COLOR_VALS = np.concatenate([raw[test_idx], _pc1[:, None]], axis=1)
print(f"Crystal structure coloured by graph-embedding PC1 "
      f"(corr. with its SHAP value: {np.corrcoef(_pc1, SV[:, -1, :].mean(axis=1))[0, 1]:+.2f})")


def two_panel(s, title_sym, fname, imp=None):
    """Left: mean |SHAP| ranking (+ 'Sum of N other features'); right: beeswarm in the same order."""
    imp = np.abs(s).mean(axis=0) if imp is None else imp
    order = np.argsort(imp)[::-1]
    shown, rest = order[:TOP_ROWS], order[TOP_ROWS:]
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13, 7.5), gridspec_kw={"width_ratios": [1, 1.15]})
    # ---- left: ranking ----
    bar_vals = list(imp[shown])
    bar_labels = [FEAT_LABELS[k] for k in shown]
    if len(rest):
        bar_vals.append(float(imp[rest].sum()))
        bar_labels.append(f"Sum of {len(rest)} other features")
    vmax = max(bar_vals)
    ypos = np.arange(len(bar_vals))[::-1]
    colours = [BAR_CMAP(1 - v / vmax) for v in bar_vals]
    if len(rest):
        colours[-1] = "#7b1f8c"
    axL.barh(ypos, bar_vals, color=colours, edgecolor="none", height=0.75)
    for y_, v in zip(ypos, bar_vals):
        axL.text(v + vmax * 0.01, y_, f"+{v:.3f}", va="center", fontsize=9)
    axL.set_yticks(ypos)
    axL.set_yticklabels(bar_labels, fontsize=11)
    axL.set_xlim(0, vmax * 1.18)
    axL.set_xlabel(r"mean(|SHAP value|) (eV Å$^{1/2}$)")
    axL.set_title(rf"Hybrid — Mean |SHAP| ranking (${title_sym}$)")
    axL.spines[["top", "right"]].set_visible(False)
    # ---- right: beeswarm (dots spread vertically where they are dense) ----
    for r_, k in enumerate(shown):
        y0 = len(shown) - 1 - r_
        x = s[:, k]
        bins = np.digitize(x, np.linspace(x.min(), x.max() + 1e-9, 60))
        jitter = np.zeros_like(x)
        for b_ in np.unique(bins):
            m = np.where(bins == b_)[0]
            n = len(m)
            jitter[m] = (np.arange(n) - (n - 1) / 2) / max(n, 1) * min(0.8, 0.04 * n)
        c = COLOR_VALS[:, k]
        col = np.tile([0.55, 0.55, 0.55, 1.0], (len(x), 1))        # grey: missing value only
        ok = np.isfinite(c)
        if ok.any():
            lo, hi = np.nanpercentile(c, [5, 95])
            col[ok] = DOT_CMAP(np.clip((c[ok] - lo) / (hi - lo + 1e-12), 0, 1))
        axR.scatter(x, y0 + jitter, c=col, s=9, alpha=0.85, linewidths=0, rasterized=True)
    axR.axvline(0, color="#999999", lw=0.8)
    axR.set_yticks(np.arange(len(shown))[::-1])
    axR.set_yticklabels([FEAT_LABELS[k] for k in shown], fontsize=11)
    axR.set_ylim(-0.7, len(shown) - 0.3)
    axR.set_xlabel(r"SHAP value (impact on model output, eV Å$^{1/2}$)")
    axR.set_title(rf"Hybrid — SHAP beeswarm (${title_sym}$)")
    axR.spines[["top", "right"]].set_visible(False)
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=DOT_CMAP), ax=axR, fraction=0.04, pad=0.02, ticks=[0, 1])
    cb.ax.set_yticklabels(["Low", "High"])
    cb.set_label("Feature value  (Crystal structure: graph-embedding PC1)")
    plt.tight_layout()
    out = HYB_DIR / fname
    plt.savefig(out, dpi=600, bbox_inches="tight")
    plt.show()
    names = FEATURE_COLS + ["Crystal structure"]
    print(f"\n{title_sym}: top {TOP_ROWS} by mean |SHAP| (eV Å^0.5)")
    print(pd.Series(imp[shown], index=[names[k] for k in shown]).round(4).to_string())
    print("Saved:", out)
    return pd.Series(imp, index=names)


tables = {
    "omega_p_x": two_panel(SV[:, :, 0], r"\omega_p^{x}", "hybrid_shap_omega_p_x.png"),
    "omega_p_y": two_panel(SV[:, :, 1], r"\omega_p^{y}", "hybrid_shap_omega_p_y.png"),
}
# Combined Px + Py: ranking = mean |SHAP| averaged over both axes; beeswarm = per-material
# SHAP averaged over both axes (the contribution to (omega_p^x + omega_p^y) / 2).
imp_comb = (np.abs(SV[:, :, 0]).mean(axis=0) + np.abs(SV[:, :, 1]).mean(axis=0)) / 2
tables["combined"] = two_panel(SV.mean(axis=2), r"\omega_p^{x},\,\omega_p^{y}",
                               "hybrid_shap_combined.png", imp=imp_comb)
pd.DataFrame(tables).sort_values("combined", ascending=False).to_csv(HYB_DIR / "hybrid_shap_importance.csv")
print("Hybrid SHAP saved to:", HYB_DIR)