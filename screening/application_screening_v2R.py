# ============================================================
# APPLICATION SCREENING (Section D) -- standalone, run locally
# Input : c2db_with_plasma_predictions_v2R.csv (written by predict_unlabelled_standalone_v2R.py)
# Output: screening_candidates_v2R.csv (stable set) and screening_windows_v2R.csv (per window / axis)
# ============================================================
import numpy as np
import pandas as pd
from pathlib import Path

DB_CSV  = Path("c2db_with_plasma_predictions_v2R.csv")       # <- set your path
OUT_DIR = DB_CSV.parent

P_MIN      = 0.8     # p_active threshold, both axes
EPS_BAR    = 1.0     # (eps1 + eps2) / 2 ; 1 = suspended sheet
P_ON_DFT   = False   # True: also require p_active > P_MIN for rows whose value is DFT (C2DB)
CONFIDENT_ONLY = True  # drop ML-predicted rows flagged low confidence (no PBE band gap in C2DB)
W_RANGE_A  = (100.0, 1.0e5)   # realisable widths W_min, W_max in Angstrom (10 nm - 10 um)

# Application windows [E_min, E_max] in eV (photon energies of real applications)
WINDOWS = {
    "THz devices (1-10 THz)":                           (0.00414, 0.0414),
    "Mid-IR vibrational biosensing (3-10 um)":          (0.124, 0.413),
    "Telecom modulators/photodetectors (1.31-1.55 um)": (0.800, 0.946),
    "Visible SPR sensing (400-750 nm)":                 (1.653, 3.100),
}

db = pd.read_csv(DB_CSV, low_memory=False)
PX, PY = "Px final [eV Å0.5]", "Py final [eV Å0.5]"
num = lambda c: pd.to_numeric(db[c], errors="coerce")

stable   = db["Dynamically stable"].astype(str).str.strip().str.lower().eq("yes")
positive = (num(PX) > 0) & (num(PY) > 0)
hform_ok = num("Heat of formation [eV/atom]") <= 0

def p_ok(ax):
    p = num(f"ML p_active {ax}") > P_MIN
    if P_ON_DFT:
        return p
    return p | db[f"P{ax.lower()} source"].eq("DFT (C2DB)")      # DFT value: sign is known
p_both = p_ok("X") & p_ok("Y")

# most-confident data: an ML value is kept only if the material has a PBE band gap in C2DB
_any_ml = db["Px source"].eq("ML (CH-GNN-96)") | db["Py source"].eq("ML (CH-GNN-96)")
_lowc = db["ML low confidence (no PBE band gap)"].astype(str).str.strip().str.lower().isin(["true", "1", "1.0"])
conf_ok = ~(_any_ml & _lowc) if CONFIDENT_ONLY else pd.Series(True, index=db.index)

steps = [("all rows", pd.Series(True, index=db.index)),
         ("dynamically stable", stable),
         ("+ Px > 0 and Py > 0", stable & positive),
         ("+ heat of formation <= 0", stable & positive & hform_ok),
         (f"+ p_active > {P_MIN} (x and y)", stable & positive & hform_ok & p_both),
         ("+ confident (has PBE band gap)", stable & positive & hform_ok & p_both & conf_ok)]
for name, m in steps:
    print(f"{name:<32s} {int(m.sum()):>6,d}")
cand = db[steps[-1][1]].copy()

# Eq. (11)-(12): hbar*w_res = hbar*w_P*sqrt(pi/(W*eps)),  W = (pi/eps)*(hbar*w_P/E)^2
def wp_window(e_min, e_max, w_min=W_RANGE_A[0], w_max=W_RANGE_A[1], eps=EPS_BAR):
    return e_min * np.sqrt(w_min * eps / np.pi), e_max * np.sqrt(w_max * eps / np.pi)

rows = []
for app, (e_lo, e_hi) in WINDOWS.items():
    lo, hi = wp_window(e_lo, e_hi)
    in_x = cand[PX].astype(float).between(lo, hi)
    in_y = cand[PY].astype(float).between(lo, hi)
    cand[f"{app} | x"], cand[f"{app} | y"] = in_x, in_y
    rows.append({"application": app, "E_min [eV]": e_lo, "E_max [eV]": e_hi,
                 "wP_min [eV Å0.5]": round(lo, 3), "wP_max [eV Å0.5]": round(hi, 3),
                 "n_x": int(in_x.sum()), "n_y": int(in_y.sum()), "n_both": int((in_x & in_y).sum())})
    # width each material needs for the window centre (Angstrom), per axis
    e_c = 0.5 * (e_lo + e_hi)
    cand[f"{app} | W_x [Å]"] = np.pi / EPS_BAR * (cand[PX].astype(float) / e_c) ** 2
    cand[f"{app} | W_y [Å]"] = np.pi / EPS_BAR * (cand[PY].astype(float) / e_c) ** 2

win = pd.DataFrame(rows)
print("\n" + win.to_string(index=False))

keep = ["C2DB UID", "Formula", PX, PY, "Px source", "Py source", "ML p_active X", "ML p_active Y",
        "ML low confidence (no PBE band gap)", "Heat of formation [eV/atom]", "A final"]
keep = [c for c in keep if c in cand.columns] + [c for c in cand.columns if " | " in c]
cand[keep].to_csv(OUT_DIR / "screening_candidates_v2R.csv", index=False)
win.to_csv(OUT_DIR / "screening_windows_v2R.csv", index=False)
print(f"\n{len(cand):,} candidates -> {OUT_DIR / 'screening_candidates_v2R.csv'}")
