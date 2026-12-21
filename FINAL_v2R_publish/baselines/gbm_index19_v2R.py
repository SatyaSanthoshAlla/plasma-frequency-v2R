# ============================================================
# C2DB PLASMA FREQUENCY -- GBM-ONLY MODEL (v2-R), 19 index.csv DESCRIPTORS ONLY
# ------------------------------------------------------------
# The gradient-boosting branch of the CH-GNN-96 v2-R hybrid, run on its own.
# Code taken from FINAL_CHGNN96_v2R_clean.ipynb (sections 1-4, 6, 7, 12), with the
# graph network removed. No PyTorch needed.
#
# Inputs : the 19 tabular descriptors from index.csv only (incl. inversion symmetry,
#          magnetic anisotropy energy xz, total energy per atom; interband polarizability
#          removed). Nothing from the CIF is used as an input: the CIFs are read only so
#          that the material set and the train/val/test split are identical to v2-R.
# Model  : per axis (x, y), an ensemble of 3 HistGradientBoosting configs:
#          classifier  -> p(plasma frequency > 0)
#          regressor   -> log1p(magnitude), fitted on positive materials only
#          prediction  = 1[p >= 0.5] * magnitude ("hard", paper Eq. 6)
# Split  : stratified random 70/15/15, SEED = 42 (same materials and split as v2-R).
#          The test-set model is refit on train + validation.
# CV     : 5-fold CV, KFold(5, shuffle=True, random_state=42), the same folds as the
#          hybrid 5-fold CV. Set C2DB_CV_GROUPED=1 for formula-grouped folds instead.
#
#          Gating is hard by default, 1[p >= 0.5] x magnitude (paper Eq. 6); GBM_GATING=soft uses p x magnitude.
# Run    : C2DB_ROOT=/path/to/folder/with/index.csv+cif  python gbm_only_v2R.py
#          C2DB_CV=0 skips the 5-fold CV.
# Needs  : numpy, pandas, scikit-learn, ase
# ============================================================
import json
import math
import os
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from ase import Atoms
from ase.data import atomic_masses, chemical_symbols, covalent_radii
from ase.io import read
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, KFold, train_test_split

warnings.filterwarnings("ignore")

# ============================================================
# 1. CONFIG
# ============================================================
SEED = 42
ROOT = Path(os.environ.get("C2DB_ROOT", "./c2db")).expanduser().resolve()
INDEX_CSV = ROOT / "index.csv"
CIF_DIR = ROOT / "cif"
OUT_DIR = Path(os.environ.get("GBM_OUT", ROOT / "gbm_index19_v2R")).expanduser().resolve()
OUT_DIR.mkdir(parents=True, exist_ok=True)

TRAIN_RATIO, VAL_RATIO = 0.70, 0.15
RUN_CV = os.environ.get("C2DB_CV", "1") == "1"
CV_GROUPED = os.environ.get("C2DB_CV_GROUPED", "0") == "1"
CV_FOLDS = 5
GATING = os.environ.get("GBM_GATING", "hard")   # "hard": 1[p >= 0.5] x magnitude (paper Eq. 6) | "soft": p x magnitude
assert GATING in ("soft", "hard"), GATING
GBM_REFIT_TRAINVAL = True
MAX_MISSING_FRACTION = 0.35
ZERO_TOL = 1e-6

UID_COL = "C2DB UID"
TARGET_COLS = ["Plasma frequency (x) [eV Å0.5]", "Plasma frequency (y) [eV Å0.5]"]

# Plasma-frequency / optical-response columns are excluded (target leakage).
CANDIDATE_FEATURES = [
    "Energy above hull [eV/atom]", "Heat of formation [eV/atom]", "Band gap (PBE) [eV]",
    "Direct band gap (PBE) [eV]", "Fermi level wrt. vacuum (PBE) [eV]",
    "VBM wrt. vacuum (PBE) [eV]", "CBM wrt. vacuum (PBE) [eV]", "Number of atoms",
    "Number of species", "Layer group number", "Space group number (bulk in AA-stacking)",
    "Thickness [Å]", "Unit cell area [Å2]", "Total magnetic moment [μB]", "Vacuum level [eV]",
    "Out-of-plane dipole [e Å/unit cell]", "Interband polarizability (x) [Å]",
    "Interband polarizability (y) [Å]", "Interband polarizability (z) [Å]",
    "Static dielectric constant (x)", "Static dielectric constant (y)",
    "Static dielectric constant (z)", "Effective mass (electron) [m_e]",
    "Effective mass (hole) [m_e]", "Work function [eV]", "Formation energy [eV/atom]",
]

np.random.seed(SEED)
print("=" * 80 + "\nC2DB PLASMA FREQUENCY -- GBM-ONLY (19 index.csv descriptors)\n" + "=" * 80)

# ============================================================
# 2. ELEMENT PROPERTIES (for the 9 composition features)
# ============================================================
PAULING_EN = {
    "H": 2.20, "Li": 0.98, "Be": 1.57, "B": 2.04, "C": 2.55, "N": 3.04,
    "O": 3.44, "F": 3.98, "Na": 0.93, "Mg": 1.31, "Al": 1.61, "Si": 1.90,
    "P": 2.19, "S": 2.58, "Cl": 3.16, "K": 0.82, "Ca": 1.00, "Sc": 1.36,
    "Ti": 1.54, "V": 1.63, "Cr": 1.66, "Mn": 1.55, "Fe": 1.83, "Co": 1.88,
    "Ni": 1.91, "Cu": 1.90, "Zn": 1.65, "Ga": 1.81, "Ge": 2.01, "As": 2.18,
    "Se": 2.55, "Br": 2.96, "Kr": 3.00, "Rb": 0.82, "Sr": 0.95, "Y": 1.22,
    "Zr": 1.33, "Nb": 1.60, "Mo": 2.16, "Tc": 1.90, "Ru": 2.20, "Rh": 2.28,
    "Pd": 2.20, "Ag": 1.93, "Cd": 1.69, "In": 1.78, "Sn": 1.96, "Sb": 2.05,
    "Te": 2.10, "I": 2.66, "Xe": 2.60, "Cs": 0.79, "Ba": 0.89, "La": 1.10,
    "Ce": 1.12, "Pr": 1.13, "Nd": 1.14, "Pm": 1.13, "Sm": 1.17, "Eu": 1.20,
    "Gd": 1.20, "Tb": 1.10, "Dy": 1.22, "Ho": 1.23, "Er": 1.24, "Tm": 1.25,
    "Yb": 1.10, "Lu": 1.27, "Hf": 1.30, "Ta": 1.50, "W": 2.36, "Re": 1.90,
    "Os": 2.20, "Ir": 2.20, "Pt": 2.28, "Au": 2.54, "Hg": 2.00, "Tl": 1.62,
    "Pb": 2.33, "Bi": 2.02, "Po": 2.00, "At": 2.20, "Fr": 0.70, "Ra": 0.90,
    "Ac": 1.10, "Th": 1.30, "Pa": 1.50, "U": 1.38, "Np": 1.36, "Pu": 1.28,
}
_PERIOD_END = [2, 10, 18, 36, 54, 86, 118]


def group_period(z):
    """(group 1-18, period 1-7) from atomic number; f-block elements -> group 3."""
    prev = 0
    for p, end in enumerate(_PERIOD_END, start=1):
        if z <= end:
            k = z - prev
            if p == 1:
                return (1 if k == 1 else 18), p
            if p in (2, 3):
                return (k if k <= 2 else k + 10), p
            if p in (4, 5):
                return k, p
            return (k if k <= 2 else (3 if k <= 16 else k - 14)), p
        prev = end
    return 18, 7


def build_element_table():
    en_fill = float(np.mean(list(PAULING_EN.values())))
    tab = np.zeros((119, 7), dtype=np.float32)
    for z in range(1, 119):
        group, period = group_period(z)
        valence = 2 if z == 2 else (group if group <= 12 else group - 10)
        mass = float(atomic_masses[z]) if np.isfinite(atomic_masses[z]) else 2.0 * z
        radius = float(covalent_radii[z]) if np.isfinite(covalent_radii[z]) else 1.5
        tab[z] = [z / 118.0, PAULING_EN.get(chemical_symbols[z], en_fill) / 4.0,
                  group / 18.0, period / 7.0, valence / 12.0, radius / 2.5,
                  math.log(max(mass, 1.0)) / 6.0]
    return tab


ELEM_NP = build_element_table()

# ============================================================
# 3. LOAD INDEX + FEATURES (19 index.csv descriptors)
# ============================================================
for p in (INDEX_CSV, CIF_DIR):
    if not p.exists():
        raise FileNotFoundError(p)

df = pd.read_csv(INDEX_CSV).replace([np.inf, -np.inf], np.nan)
df[UID_COL] = df[UID_COL].astype(str).str.strip()
for c in TARGET_COLS:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df = df[df[TARGET_COLS].notna().any(axis=1)].reset_index(drop=True)
df = df.drop_duplicates(subset=UID_COL).reset_index(drop=True)
print(f"Materials with >=1 plasma target: {len(df):,}")

for c in CANDIDATE_FEATURES:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")


def add_engineered_features(frame):
    new = []
    gap, dgap = "Band gap (PBE) [eV]", "Direct band gap (PBE) [eV]"
    area, nat = "Unit cell area [Å2]", "Number of atoms"
    mom = "Total magnetic moment [μB]"
    if gap in frame:
        frame["Metal flag (gap<=0.05 eV)"] = np.where(
            frame[gap].isna(), np.nan, (frame[gap] <= 0.05).astype(float))
        new.append("Metal flag (gap<=0.05 eV)")
    if gap in frame and dgap in frame:
        frame["Gap indirectness [eV]"] = frame[dgap] - frame[gap]
        new.append("Gap indirectness [eV]")
    if area in frame and nat in frame:
        frame["Atoms per area [1/Å2]"] = frame[nat] / frame[area]
        new.append("Atoms per area [1/Å2]")
    if mom in frame:
        frame["|Magnetic moment| [μB]"] = frame[mom].abs()
        new.append("|Magnetic moment| [μB]")
        if nat in frame:
            frame["|Magnetic moment| per atom"] = frame[mom].abs() / frame[nat]
            new.append("|Magnetic moment| per atom")
    if new:
        frame[new] = frame[new].replace([np.inf, -np.inf], np.nan)
    return new


ENGINEERED = add_engineered_features(df)
availability = pd.DataFrame(
    [(c, df[c].isna().mean()) for c in CANDIDATE_FEATURES + ENGINEERED if c in df.columns],
    columns=["Feature", "Missing_frac"])
FEATURE_COLS = availability.loc[availability.Missing_frac <= MAX_MISSING_FRACTION, "Feature"].tolist()
FEATURE_COLS = [c for c in FEATURE_COLS if not c.startswith("Interband polarizability")]
df["Inversion symmetry (yes=1)"] = df["Inversion symmetry"].map({"Yes": 1.0, "No": 0.0})
df["Magnetic anisotropy energy, xz [meV/unit cell]"] = pd.to_numeric(
    df["Magnetic anisotropy energy, xz [meV/unit cell]"], errors="coerce")
df["Total energy per atom [eV]"] = (pd.to_numeric(df["Energy [eV]"], errors="coerce")
                                    / pd.to_numeric(df["Number of atoms"], errors="coerce"))
FEATURE_COLS += ["Inversion symmetry (yes=1)", "Magnetic anisotropy energy, xz [meV/unit cell]",
                 "Total energy per atom [eV]"]
print(f"index.csv descriptors: {len(FEATURE_COLS)}")

# ============================================================
# 4. CIF MATCHING (same material set as v2-R)
# ============================================================


def norm_name(s):
    return re.sub(r"[^a-z0-9]+", "", Path(str(s)).stem.lower())


cif_files = {}
for pat in ("*.cif", "*.CIF"):
    for p in CIF_DIR.glob(pat):
        cif_files.setdefault(norm_name(p.stem), p)
keep, cif_paths = [], []
for i, uid in enumerate(df[UID_COL]):
    p = cif_files.get(norm_name(uid))
    if p is not None:
        keep.append(i)
        cif_paths.append(p)
print(f"Matched CIFs: {len(keep):,} | missing: {len(df) - len(keep):,}")
df = df.iloc[keep].reset_index(drop=True)

# read the structures (v2-R drops materials whose CIF cannot be read)
COMP_NAMES = ["Comp: valence e- per cell", "Comp: valence e- per atom",
              "Comp: valence e- per area [1/Å2]", "Comp: mean group", "Comp: mean period",
              "Comp: d-block fraction", "Comp: mean covalent radius [Å]",
              "Comp: electronegativity spread", "Comp: max valence e-"]


def composition_features(z, area):
    t = ELEM_NP[z]
    valence, group = t[:, 4] * 12.0, t[:, 2] * 18.0
    return [valence.sum(), valence.mean(), valence.sum() / max(area, 1e-6),
            group.mean(), t[:, 3].mean() * 7.0, ((group >= 3) & (group <= 12)).mean(),
            t[:, 5].mean() * 2.5, (t[:, 1] * 4.0).std(), valence.max()]


comp, formulas, cells, ok_rows = [], [], [], []
for n in range(len(df)):
    try:
        atoms = read(str(cif_paths[n]))
        if len(atoms) == 0:
            raise ValueError("zero atoms")
        z = np.asarray(atoms.get_atomic_numbers(), dtype=np.int64)
        cell = atoms.get_cell().array
        area = float(np.float32(np.linalg.norm(np.cross(cell[0], cell[1]))))
        comp.append(composition_features(z, area))
        formulas.append(Atoms(numbers=z.tolist()).get_chemical_formula(empirical=True))
        ok_rows.append(n)
    except Exception as e:
        print("  FAIL", df.at[n, UID_COL], e)
df = df.iloc[ok_rows].reset_index(drop=True)
GROUPS = np.array(formulas)
print(f"Structures read: {len(df):,} | GBM inputs: {len(FEATURE_COLS)} index.csv descriptors "
      "(no CIF-derived features)")

X = df[FEATURE_COLS].values.astype(np.float64)        # NaNs are handled natively by HistGBM
Y = df[TARGET_COLS].values.astype(np.float32)

# ============================================================
# 5. SPLIT (stratified on missing / zero / positive per axis)
# ============================================================


def state(col):
    v = df[col].values
    s = np.zeros(len(v), dtype=int)
    s[np.isfinite(v)] = 1
    s[np.isfinite(v) & (np.nan_to_num(v) > ZERO_TOL)] = 2
    return s


sx, sy = state(TARGET_COLS[0]), state(TARGET_COLS[1])
idx = np.arange(len(df))
test_ratio = 1.0 - TRAIN_RATIO - VAL_RATIO
for strata in [sx * 3 + sy, (sx == 2).astype(int) * 2 + (sy == 2).astype(int), None]:
    try:
        tr, tmp = train_test_split(idx, test_size=1 - TRAIN_RATIO, random_state=SEED,
                                   stratify=None if strata is None else strata)
        va, te = train_test_split(tmp, test_size=test_ratio / (VAL_RATIO + test_ratio),
                                  random_state=SEED, stratify=None if strata is None else strata[tmp])
        break
    except ValueError:
        continue
train_idx, val_idx, test_idx = np.sort(tr), np.sort(va), np.sort(te)
print(f"Split -> train {len(train_idx):,} | val {len(val_idx):,} | test {len(test_idx):,}")
_split = np.empty(len(df), dtype=object)
_split[train_idx], _split[val_idx], _split[test_idx] = "train", "val", "test"
_cvfold = np.zeros(len(df), dtype=int)
for _k, (_, _hold) in enumerate(KFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED).split(idx), start=1):
    _cvfold[_hold] = _k
pd.DataFrame({UID_COL: df[UID_COL].values, "split": _split, "cv_fold": _cvfold}).to_csv(
    OUT_DIR / "split_v2R.csv", index=False)

# ============================================================
# 6. GBM ENSEMBLE
# ============================================================
GBM_CONFIGS = [
    dict(learning_rate=0.05, max_depth=5, min_samples_leaf=15, l2_regularization=1.0),
    dict(learning_rate=0.03, max_depth=3, min_samples_leaf=20, l2_regularization=3.0),
    dict(learning_rate=0.05, max_depth=None, max_leaf_nodes=15, min_samples_leaf=10,
         l2_regularization=0.5),
]


def gbm_kwargs(n_rows, seed, **cfg):
    small = n_rows < 150
    kw = dict(max_iter=100 if small else 500, learning_rate=0.05, max_depth=5,
              min_samples_leaf=15, l2_regularization=1.0, early_stopping=not small,
              validation_fraction=0.15, n_iter_no_change=25, random_state=seed)
    kw.update(cfg)
    if small:
        kw["min_samples_leaf"] = min(kw["min_samples_leaf"], 10)
    return kw


def fit_gbm(fit_ids):
    models = []
    for j in range(2):
        lab = fit_ids[np.isfinite(Y[fit_ids, j])]
        yj = Y[lab, j]
        act = (yj > ZERO_TOL).astype(int)
        pos_rows = lab[act == 1]
        clfs, regs = [], []
        for k, cfg in enumerate(GBM_CONFIGS):
            if 0 < act.sum() < len(act):
                clfs.append(HistGradientBoostingClassifier(
                    **gbm_kwargs(len(lab), SEED + k, **cfg)).fit(X[lab], act))
            if len(pos_rows) >= 5:
                regs.append(HistGradientBoostingRegressor(
                    **gbm_kwargs(len(pos_rows), SEED + k, **cfg)).fit(
                    X[pos_rows], np.log1p(Y[pos_rows, j])))
        models.append((clfs, regs, float(act.mean()),
                       float(np.log1p(yj[act == 1]).mean()) if act.any() else 0.0))
    return models


def gbm_predict(models, ids):
    prob = np.zeros((len(ids), 2), dtype=np.float32)
    pos_log = np.zeros((len(ids), 2), dtype=np.float32)
    for j, (clfs, regs, rate, mean_log) in enumerate(models):
        prob[:, j] = np.mean([c.predict_proba(X[ids])[:, 1] for c in clfs], axis=0) if clfs else rate
        pos_log[:, j] = np.mean([r.predict(X[ids]) for r in regs], axis=0) if regs else mean_log
    pos_log = np.clip(pos_log, 0.0, 8.0)
    yy = Y[ids]
    return {"y": yy, "mask": np.isfinite(yy), "prob": prob, "pos": np.expm1(pos_log)}


def r2(t, p):
    ss_tot = np.sum((t - t.mean()) ** 2)
    return float("nan") if ss_tot <= 0 else float(1.0 - np.sum((t - p) ** 2) / ss_tot)


def gated(res):
    return res["prob"] * res["pos"] if GATING == "soft" else (res["prob"] >= 0.5) * res["pos"]


def metrics(res):
    pred = gated(res)
    out = {}
    for j, ax in enumerate("XY"):
        m = res["mask"][:, j]
        t, p = res["y"][m, j], pred[m, j]
        ta, pa = (t > ZERO_TOL).astype(int), (res["prob"][m, j] >= 0.5).astype(int)
        out[ax] = {"N": int(len(t)), "MAE": float(np.mean(np.abs(t - p))),
                   "RMSE": float(math.sqrt(np.mean((t - p) ** 2))), "R2": r2(t, p),
                   "Acc": float(accuracy_score(ta, pa)), "F1": float(f1_score(ta, pa, zero_division=0))}
    out["mean_MAE"] = float(np.mean([out["X"]["MAE"], out["Y"]["MAE"]]))
    return out


def show(title, m):
    print(f"  {title}: mean MAE {m['mean_MAE']:.4f}")
    for ax in "XY":
        d = m[ax]
        print(f"    {ax}: N={d['N']} MAE={d['MAE']:.4f} RMSE={d['RMSE']:.4f} R2={d['R2']:.4f} "
              f"Acc={d['Acc']:.4f} F1={d['F1']:.4f}")


print("\nFitting GBM ensemble (3 configs per axis)...")
val_res = gbm_predict(fit_gbm(train_idx), val_idx)
refit_ids = np.concatenate([train_idx, val_idx]) if GBM_REFIT_TRAINVAL else train_idx
test_res = gbm_predict(fit_gbm(refit_ids), test_idx)
summary = {"gating": GATING, "validation": metrics(val_res), "test": metrics(test_res),
           "n_train": int(len(train_idx)), "n_val": int(len(val_idx)), "n_test": int(len(test_idx)),
           "features": FEATURE_COLS}
print(f"\nRESULTS (gating: {GATING})")
show("VALIDATION (fit on train)", summary["validation"])
show("TEST (fit on train+val)", summary["test"])

test_pred = gated(test_res)
pd.DataFrame({UID_COL: df[UID_COL].iloc[test_idx].values,
              "Actual Plasma X": test_res["y"][:, 0], "Predicted Plasma X": test_pred[:, 0],
              "X Active Probability": test_res["prob"][:, 0], "Positive Magnitude X": test_res["pos"][:, 0],
              "Actual Plasma Y": test_res["y"][:, 1], "Predicted Plasma Y": test_pred[:, 1],
              "Y Active Probability": test_res["prob"][:, 1], "Positive Magnitude Y": test_res["pos"][:, 1],
              }).to_csv(OUT_DIR / "gbm_index19_v2R_test_predictions.csv", index=False)

# ============================================================
# 7. 5-FOLD CROSS-VALIDATION
# ============================================================
if RUN_CV:
    ids = np.arange(len(Y))
    if CV_GROUPED:
        folds = GroupKFold(n_splits=CV_FOLDS).split(ids, groups=GROUPS)
        print(f"\n{CV_FOLDS}-fold CV (formula-grouped folds)")
    else:
        folds = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=SEED).split(ids)
        print(f"\n{CV_FOLDS}-fold CV (KFold, shuffle=True, random_state={SEED})")
    rows = []
    for k, (fit_ids, hold_ids) in enumerate(folds, start=1):
        m = metrics(gbm_predict(fit_gbm(fit_ids), hold_ids))
        rows.append({"fold": k, "mean_MAE": m["mean_MAE"],
                     **{f"{s}_{ax}": m[ax][s] for ax in "XY" for s in ("MAE", "RMSE", "R2")}})
        print(f"  fold {k}: MAE X {m['X']['MAE']:.4f} Y {m['Y']['MAE']:.4f} | "
              f"R2 X {m['X']['R2']:.4f} Y {m['Y']['R2']:.4f}")
    cv = pd.DataFrame(rows)
    cv.to_csv(OUT_DIR / "gbm_index19_v2R_cv5_per_fold.csv", index=False)
    summary["cv5"] = {c: {"mean": float(cv[c].mean()), "std": float(cv[c].std(ddof=0))}
                      for c in cv.columns if c != "fold"}
    summary["cv5"]["grouped"] = CV_GROUPED
    print(f"  CV MAE X {cv.MAE_X.mean():.4f} +/- {cv.MAE_X.std(ddof=0):.4f} | "
          f"Y {cv.MAE_Y.mean():.4f} +/- {cv.MAE_Y.std(ddof=0):.4f}")

with open(OUT_DIR / "gbm_index19_v2R_summary.json", "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2)
print("\nSaved to", OUT_DIR)
