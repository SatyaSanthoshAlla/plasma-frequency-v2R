# ============================================================
# Actual vs predicted parity plots for CH-GNN-96: Px, Py and anisotropy A = (x - y) / (x + y)
# Input: the test predictions CSV written by projectfinal_CHGNN96.ipynb
#        (plasma_test_predictions_chgnn96_random.csv). Output: 600 dpi PNGs.
# ============================================================
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PRED_CSV = Path("/mnt/user-data/uploads/hearth/1209aa62-dd36-47fd-90b6-f3e964675ad5/1209aa62-dd36-47fd-90b6-f3e964675ad5.csv")
OUT_DIR = Path("/mnt/project-files/plasma/parity_plots_v2R_absA")
OUT_DIR.mkdir(parents=True, exist_ok=True)
ZERO_TOL = 1e-6          # same as the model: value > ZERO_TOL means the axis is active (metallic)
DPI = 600

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.linewidth": 1.1,
                     "xtick.direction": "in", "ytick.direction": "in",
                     "xtick.major.size": 4, "ytick.major.size": 4, "mathtext.default": "regular"})

df = pd.read_csv(PRED_CSV)


def metrics(t, p):
    mae = float(np.mean(np.abs(t - p)))
    rmse = float(np.sqrt(np.mean((t - p) ** 2)))
    r2 = float(1 - np.sum((t - p) ** 2) / np.sum((t - t.mean()) ** 2))
    return mae, rmse, r2


def anisotropy(x, y):
    """A = (x - y) / (x + y); NaN unless both axes are active."""
    ok = np.isfinite(x) & np.isfinite(y) & (x > ZERO_TOL) & (y > ZERO_TOL)
    a = np.full(len(x), np.nan)
    a[ok] = (x[ok] - y[ok]) / (x[ok] + y[ok])
    return np.abs(a)


# --- data for the three panels ---
panels = []
for ax_name, color in [("X", "#1f77b4"), ("Y", "#d62728")]:
    t = df[f"Actual Plasma {ax_name}"].to_numpy(float)
    p = df[f"Predicted Plasma {ax_name}"].to_numpy(float)
    ok = np.isfinite(t) & np.isfinite(p)
    panels.append(dict(key=f"P{ax_name.lower()}", t=t[ok], p=p[ok], color=color,
                       label=rf"$\omega_p^{{{ax_name.lower()}}}$",
                       unit=r"(eV $\AA^{0.5}$)", lo=0.0))

a_true = anisotropy(df["Actual Plasma X"].to_numpy(float), df["Actual Plasma Y"].to_numpy(float))
a_pred = anisotropy(df["Predicted Plasma X"].to_numpy(float), df["Predicted Plasma Y"].to_numpy(float))
m = np.isfinite(a_true)                       # rows where BOTH true axes are active
a_p = np.where(np.isfinite(a_pred[m]), a_pred[m], 0.0)   # model says an axis is inactive -> A = 0
n_pred_inactive = int((~np.isfinite(a_pred[m])).sum())
panels.append(dict(key="A", t=a_true[m], p=a_p, color="#2ca02c",
                   label=r"$|A| = |\omega_p^{x} - \omega_p^{y}| / (\omega_p^{x} + \omega_p^{y})$",
                   unit="", lo=None))


def anisotropy_00(x, y):
    """A on every row with both values present; 0/0 (x = y = 0) is taken as A = 0.
    If only one axis is zero, A = +1 or -1 as it comes."""
    a = np.full(len(x), np.nan)
    ok = np.isfinite(x) & np.isfinite(y)
    s_ = np.clip(x, 0, None) + np.clip(y, 0, None)
    d_ = np.clip(x, 0, None) - np.clip(y, 0, None)
    a[ok] = np.where(s_[ok] > ZERO_TOL, d_[ok] / np.where(s_[ok] > ZERO_TOL, s_[ok], 1.0), 0.0)
    return np.abs(a)


A_true_all = anisotropy_00(df["Actual Plasma X"].to_numpy(float), df["Actual Plasma Y"].to_numpy(float))
A_pred_all = anisotropy_00(df["Predicted Plasma X"].to_numpy(float), df["Predicted Plasma Y"].to_numpy(float))
m_all = np.isfinite(A_true_all) & np.isfinite(A_pred_all)     # both true labels present
panels.append(dict(key="A_all", t=A_true_all[m_all], p=A_pred_all[m_all], color="#9467bd",
                   label=r"$|A|$ (all rows, 0/0 = 0)", unit="", lo=None))


def draw(ax, d):
    t, p = d["t"], d["p"]
    mae, rmse, r2 = metrics(t, p)
    if d["lo"] is None:                       # anisotropy: fit the data range (C2DB has A <= 0)
        pad = 0.05 * (max(t.max(), p.max()) - min(t.min(), p.min()))
        lo, hi = min(t.min(), p.min()) - pad, max(t.max(), p.max()) + pad
    else:
        lo, hi = d["lo"], max(t.max(), p.max()) * 1.05
    ax.plot([lo, hi], [lo, hi], "k--", lw=1.2, zorder=1, label="y = x")
    ax.scatter(t, p, s=22, c=d["color"], alpha=0.6, edgecolors="white", linewidths=0.4, zorder=2)
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_aspect("equal")
    name = "|A|" if d["key"].startswith("A") else d["label"]
    ax.set_xlabel(f"Actual {name} {d['unit']}".strip())
    ax.set_ylabel(f"Predicted {name} {d['unit']}".strip())
    unit = "" if d["key"].startswith("A") else r" eV $\AA^{0.5}$"
    txt = (f"N = {len(t)}\nMAE = {mae:.3f}{unit}\nRMSE = {rmse:.3f}{unit}\n$R^2$ = {r2:.3f}")
    ax.text(0.04, 0.96, txt, transform=ax.transAxes, va="top", ha="left", fontsize=10,
            bbox=dict(boxstyle="round,pad=0.4", fc="white", ec="0.6", alpha=0.9))
    title = {"A": "Anisotropy (both axes metallic) " + d["label"],
             "A_all": "Anisotropy, all test rows, 0/0 = 0"}.get(d["key"], d["label"])
    ax.set_title(title, fontsize=10 if d["key"].startswith("A") else 11)
    ax.grid(alpha=0.25, lw=0.6)
    return mae, rmse, r2


# --- individual figures ---
rows = []
for d in panels:
    fig, ax = plt.subplots(figsize=(5.2, 5.2))
    mae, rmse, r2 = draw(ax, d)
    rows.append({"target": d["key"], "N": len(d["t"]), "MAE": mae, "RMSE": rmse, "R2": r2,
                 "MAE_baseline_A0": float(np.mean(np.abs(d["t"]))) if d["key"].startswith("A") else np.nan})
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"parity_{d['key']}.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)

# --- combined figures: (a) Px, (b) Py, (c) A on both-metallic rows; second one uses A with 0/0 = 0 ---
for a_key, fname in [("A", "parity_Px_Py_A_combined.png"), ("A_all", "parity_Px_Py_A00_combined.png")]:
    sel = [d for d in panels if d["key"] in ("Px", "Py", a_key)]
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.4))
    for k, (ax, d) in enumerate(zip(axes, sel)):
        draw(ax, d)
        ax.text(-0.14, 1.04, f"({'abc'[k]})", transform=ax.transAxes, fontsize=13, fontweight="bold")
    fig.suptitle("CH-GNN-96 hybrid: actual vs predicted (held-out test set)", fontsize=13, y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / fname, dpi=DPI, bbox_inches="tight")
    plt.close(fig)

summary = pd.DataFrame(rows)
summary.to_csv(OUT_DIR / "parity_metrics.csv", index=False)
print(summary.round(4).to_string(index=False))
print(f"A: {m.sum()} test materials with both true axes active; "
      f"{n_pred_inactive} of them predicted inactive on one axis (A set to 0).")
n00 = int(((A_true_all[m_all] == 0) & ~np.isfinite(a_true[m_all])).sum())
print(f"A (0/0 = 0): {m_all.sum()} rows with both labels; true A = 0 from 0/0 on {n00} rows, "
      f"true |A| = 1 on {int((np.abs(A_true_all[m_all]) == 1).sum())}, predicted |A| = 1 on "
      f"{int((np.abs(A_pred_all[m_all]) == 1).sum())}.")
print("Saved to", OUT_DIR.resolve())
