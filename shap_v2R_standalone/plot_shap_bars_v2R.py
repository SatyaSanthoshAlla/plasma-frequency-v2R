# ============================================================
# v2-R hybrid SHAP importance bars (omega_p^x and omega_p^y) from the saved values.
# No model, no SHAP recomputation: reads hybrid_shap_importance.csv and plots it.
# ============================================================
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

CSV = Path(r"shap_v2R/hybrid_shap_importance.csv")   # <-- path to the saved v2-R importance file
OUT = CSV.parent / "hybrid_shap_bar_XY.png"
TOP = 20                                             # features shown (None = all 29)

imp = pd.read_csv(CSV, index_col=0)[["omega_p_x", "omega_p_y"]]
imp = imp.loc[imp.mean(axis=1).sort_values(ascending=False).index]   # order: average of X and Y
top = imp if TOP is None else imp.head(TOP)

n, h = len(top), 0.38
y = range(n)[::-1]
fig, ax = plt.subplots(figsize=(9, 0.38 * n + 1.5))
ax.barh([v + h / 2 for v in y], top["omega_p_x"], h, color="#1f77b4", label=r"$\omega_p^{x}$")
ax.barh([v - h / 2 for v in y], top["omega_p_y"], h, color="#ff7f0e", label=r"$\omega_p^{y}$")
ax.set_yticks(list(y))
ax.set_yticklabels(top.index, fontsize=10)
ax.set_ylim(-0.6, n - 0.4)
ax.set_xlabel(r"mean |SHAP value| (eV Å$^{1/2}$)")
ax.set_title("Hybrid model (CH-GNN-96 v2-R): X and Y")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="lower right")
plt.tight_layout()
plt.savefig(OUT, dpi=600, bbox_inches="tight")
plt.show()
print(top.round(4).to_string())
print("Saved:", OUT)
