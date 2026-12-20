# ============================================================
# v2-R hybrid SHAP importance: omega_p^x and omega_p^y bars, read from an Excel (or CSV) file
# File columns: feature | omega_p_x | omega_p_y   (mean |SHAP|, eV Å^0.5)
# ============================================================
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

DATA_DIR = Path(r"C:\Users\satya\c2db\shap_v2R_standalone")   # folder with the saved SHAP results
# the standalone SHAP script writes hybrid_shap_importance.csv here; the Excel copy works too
DATA_FILE = next((DATA_DIR / f for f in ("hybrid_shap_importance.csv", "hybrid_shap_importance_v2R.xlsx")
                  if (DATA_DIR / f).exists()), None)
if DATA_FILE is None:
    raise FileNotFoundError(f"No hybrid_shap_importance.csv or hybrid_shap_importance_v2R.xlsx in {DATA_DIR}")
print("Reading:", DATA_FILE)
TOP = 20                                                                     # features shown (None = all)
OUT = DATA_DIR / "hybrid_shap_importance_XY_v2R.png"

if DATA_FILE.suffix.lower() in (".xlsx", ".xls"):
    imp = pd.read_excel(DATA_FILE, index_col=0)
else:
    imp = pd.read_csv(DATA_FILE, index_col=0)
imp = imp[["omega_p_x", "omega_p_y"]]
imp = imp.loc[imp.mean(axis=1).sort_values(ascending=False).index]   # order: average of X and Y
top = imp if TOP is None else imp.head(TOP)

n, h = len(top), 0.38
y = list(range(n))[::-1]
fig, ax = plt.subplots(figsize=(9, 0.38 * n + 1.5))
ax.barh([v + h / 2 for v in y], top["omega_p_x"], h, color="#1f77b4", label=r"$\omega_p^{x}$")
ax.barh([v - h / 2 for v in y], top["omega_p_y"], h, color="#ff7f0e", label=r"$\omega_p^{y}$")
ax.set_yticks(y)
ax.set_yticklabels(top.index, fontsize=10)
ax.set_ylim(-0.6, n - 0.4)
ax.set_xlabel(r"mean |SHAP value| (eV Å$^{1/2}$)")
ax.set_title("Hybrid model (CH-GNN-96 v2-R): X and Y")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="lower right")
plt.tight_layout()
plt.savefig(OUT, dpi=600, bbox_inches="tight")
plt.show()
print("Saved:", OUT)
