# ============================================================
# C2DB PLASMA FREQUENCY PREDICTION — GBM-ONLY BASELINE (19 index.csv descriptors, nothing from CIF)
# Gradient-boosting ensemble (same 3 configs as CH-GNN-96) on the 19 index.csv descriptors used
# by CH-GNN-96 (incl. inversion symmetry, magnetic anisotropy energy xz and total energy per atom;
# optical-response columns are excluded). The 9 composition features counted from the CIF atoms
# are left out. The CIFs are read only so the material set and the train/val/test split are
# identical to CH-GNN-96. Prediction = p(active) * magnitude, fitted on train + validation.
# Section 10 runs a 5-fold CV on the same folds as the CH-GNN-96 5-fold CV.
# ============================================================

import copy
import hashlib
import json
import math
import os
import random
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from ase.data import atomic_masses, chemical_symbols, covalent_radii
from ase.io import read
from ase.neighborlist import neighbor_list
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupKFold, GroupShuffleSplit, train_test_split
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINEConv, global_add_pool, global_max_pool, global_mean_pool
from torch_geometric.utils import softmax as pyg_softmax

warnings.filterwarnings("ignore")

# ============================================================
# 1. CONFIG
# ============================================================
SEED = 42                                   # controls the data split
SEEDS = [44]                                # single model, seed 44
QUICK = os.environ.get("C2DB_QUICK", "0") == "1"   # tiny smoke-test mode

# Data folder containing index.csv and cif/. Set C2DB_ROOT, or place the data in ./c2db
ROOT = Path(os.environ.get("C2DB_ROOT", "./c2db")).expanduser().resolve()
INDEX_CSV = ROOT / "index.csv"
CIF_DIR = ROOT / "cif"

MAX_MATERIALS = None                        # e.g. 1000 for a quick experiment
TRAIN_RATIO, VAL_RATIO = 0.70, 0.15         # test = 15%

# graph
CUTOFF = 5.0
NUM_RBF = 32
HIDDEN_DIM = 96
GRAPH_EMB_DIM = 32                          # graph embedding features
TAB_ENC_DIM = 64                            # tabular encoder width
FUSION_IN = GRAPH_EMB_DIM + TAB_ENC_DIM     # 96
NUM_GINE_LAYERS = 3
DROPOUT = 0.20
SHORT_BOND = 3.5                            # Å, "first-shell" bonds for geometry features

# training
BATCH_SIZE = 16
NUM_EPOCHS = 150
WARMUP_EPOCHS = 5
LEARNING_RATE = 5e-4                        # peak LR (after warm-up)
MIN_LR_FRAC = 0.02                          # cosine floor = 2% of peak
WEIGHT_DECAY = 1e-2
GRAD_CLIP = 2.0
EARLY_STOPPING_PATIENCE = 30
EMA_DECAY = 0.995
EDGE_DROP = 0.10                            # DropEdge probability (train only)
TAB_NOISE = 0.05                            # Gaussian noise on scaled tabular features (train only)
REUSE_TRAINED = False                       # True: reload matching per-seed checkpoints, False: train

# loss = CLS_WEIGHT * classification (BCE) + REG_WEIGHT * regression (log-scale Huber)
# the two lambdas sum to 1
CLS_WEIGHT = 0.3                            # best on validation in the lambda sweep
REG_WEIGHT = 1.0 - CLS_WEIGHT
assert abs(CLS_WEIGHT + REG_WEIGHT - 1.0) < 1e-9
USE_POS_WEIGHT = False                      # keep False: preserves calibrated probabilities
ZERO_TOL = 1e-6                             # target > ZERO_TOL => "active"

# gradient-boosting baseline / blend
RUN_GBM = True
SPLIT_MODE = os.environ.get("C2DB_SPLIT", "random")     # "random" or "group"
RUN_CV = os.environ.get("C2DB_CV", "1") == "1"
CV_FOLDS = 5
assert SPLIT_MODE in ("random", "group"), SPLIT_MODE
GBM_REFIT_TRAINVAL = True                   # test-time GBM sees train+val rows

# feature selection
MAX_MISSING_FRACTION = 0.35
CLIP_SCALED = 5.0

if QUICK:
    SEEDS, NUM_EPOCHS, WARMUP_EPOCHS, EARLY_STOPPING_PATIENCE = [44], 6, 1, 6

UID_COL = "C2DB UID"
TARGET_COLS = ["Plasma frequency (x) [eV Å0.5]",
               "Plasma frequency (y) [eV Å0.5]"]

# Plasma-frequency / optical-response columns are deliberately excluded (target leakage).
CANDIDATE_FEATURES = [
    "Energy above hull [eV/atom]",
    "Heat of formation [eV/atom]",
    "Band gap (PBE) [eV]",
    "Direct band gap (PBE) [eV]",
    "Fermi level wrt. vacuum (PBE) [eV]",
    "VBM wrt. vacuum (PBE) [eV]",
    "CBM wrt. vacuum (PBE) [eV]",
    "Number of atoms",
    "Number of species",
    "Layer group number",
    "Space group number (bulk in AA-stacking)",
    "Thickness [Å]",
    "Unit cell area [Å2]",
    "Total magnetic moment [μB]",
    "Vacuum level [eV]",
    "Out-of-plane dipole [e Å/unit cell]",
    "Interband polarizability (x) [Å]",
    "Interband polarizability (y) [Å]",
    "Interband polarizability (z) [Å]",
    "Static dielectric constant (x)",
    "Static dielectric constant (y)",
    "Static dielectric constant (z)",
    "Effective mass (electron) [m_e]",
    "Effective mass (hole) [m_e]",
    "Work function [eV]",
    "Formation energy [eV/atom]",
]

TAG = hashlib.md5(f"{CUTOFF}-{NUM_RBF}-v4".encode()).hexdigest()[:8]   # graph cache folder name
CACHE_DIR = ROOT / f"plasma_graph_cache_{TAG}"
CACHE_DIR.mkdir(parents=True, exist_ok=True)
PLOT_DIR = ROOT / f"plasma_plots_chgnn96_{SPLIT_MODE}"
PLOT_DIR.mkdir(parents=True, exist_ok=True)
PRED_CSV = ROOT / f"plasma_test_predictions_chgnn96_{SPLIT_MODE}.csv"
SUMMARY_JSON = ROOT / f"plasma_chgnn96_{SPLIT_MODE}_summary.json"
MODEL_VERSION = "chgnn96_seed44"


def ckpt_path(seed):
    return ROOT / f"best_plasma_hybrid_chgnn96_{SPLIT_MODE}_seed{seed}.pt"


DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CELL_DIM, CHEM_DIM, GEO_DIM, ELEM_DIM = 14, 10, 6, 7
EDGE_DIM = NUM_RBF + 1 + 3


def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


set_seed()
print("=" * 80)
print(f"C2DB PLASMA FREQUENCY HYBRID GNN V5 | device: {DEVICE} | seeds: {SEEDS}"
      f"{' | QUICK MODE' if QUICK else ''}")
print("=" * 80)

# ============================================================
# 2. ELEMENT PROPERTIES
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
    tab = np.zeros((119, ELEM_DIM), dtype=np.float32)
    for z in range(1, 119):
        group, period = group_period(z)
        valence = 2 if z == 2 else (group if group <= 12 else group - 10)
        mass = float(atomic_masses[z]) if np.isfinite(atomic_masses[z]) else 2.0 * z
        radius = float(covalent_radii[z]) if np.isfinite(covalent_radii[z]) else 1.5
        tab[z] = [z / 118.0, PAULING_EN.get(chemical_symbols[z], en_fill) / 4.0,
                  group / 18.0, period / 7.0, valence / 12.0, radius / 2.5,
                  math.log(max(mass, 1.0)) / 6.0]
    return torch.tensor(tab)


ELEMENT_TABLE = build_element_table()

# ============================================================
# 3. LOAD INDEX + FEATURE ENGINEERING
# ============================================================
for p in (INDEX_CSV, CIF_DIR):
    if not p.exists():
        raise FileNotFoundError(p)

df = pd.read_csv(INDEX_CSV).replace([np.inf, -np.inf], np.nan)
print(f"index.csv: {len(df):,} rows x {df.shape[1]} cols")

missing_req = [c for c in [UID_COL] + TARGET_COLS if c not in df.columns]
if missing_req:
    raise ValueError(f"Missing required columns: {missing_req}")

df[UID_COL] = df[UID_COL].astype(str).str.strip()
for c in TARGET_COLS:
    df[c] = pd.to_numeric(df[c], errors="coerce")

df = df[df[TARGET_COLS].notna().any(axis=1)].reset_index(drop=True)
df = df.drop_duplicates(subset=UID_COL).reset_index(drop=True)
print(f"Materials with >=1 plasma target: {len(df):,}")

for c in TARGET_COLS:
    v = df[c].dropna().values
    print(f"  {c}: valid={len(v):,} zero={(v <= ZERO_TOL).sum():,} "
          f"positive={(v > ZERO_TOL).sum():,} mean={v.mean():.4f} max={v.max():.4f}")

for c in CANDIDATE_FEATURES:
    if c in df.columns:
        df[c] = pd.to_numeric(df[c], errors="coerce")


def add_engineered_features(frame):
    """Cheap physics-motivated columns; NaN whenever their inputs are missing."""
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

rows = []
for c in CANDIDATE_FEATURES + ENGINEERED:
    if c in df.columns:
        rows.append((c, df[c].isna().mean()))
availability = pd.DataFrame(rows, columns=["Feature", "Missing_frac"])
print("\nFeature availability on plasma dataset:")
print(availability.sort_values("Missing_frac").to_string(index=False))

FEATURE_COLS = availability.loc[
    availability.Missing_frac <= MAX_MISSING_FRACTION, "Feature"].tolist()
FEATURE_COLS = [c for c in FEATURE_COLS if not c.startswith("Interband polarizability")]
df["Inversion symmetry (yes=1)"] = df["Inversion symmetry"].map({"Yes": 1.0, "No": 0.0})
df["Magnetic anisotropy energy, xz [meV/unit cell]"] = pd.to_numeric(
    df["Magnetic anisotropy energy, xz [meV/unit cell]"], errors="coerce")
df["Total energy per atom [eV]"] = (pd.to_numeric(df["Energy [eV]"], errors="coerce")
                                    / pd.to_numeric(df["Number of atoms"], errors="coerce"))
EXTRA_INPUTS = ["Inversion symmetry (yes=1)", "Magnetic anisotropy energy, xz [meV/unit cell]",
                "Total energy per atom [eV]"]
FEATURE_COLS = FEATURE_COLS + EXTRA_INPUTS
if not FEATURE_COLS:
    raise RuntimeError("No usable index.csv features found.")
TAB_BASE_DIM = len(FEATURE_COLS)
print(f"\nSelected {TAB_BASE_DIM} features (<= {MAX_MISSING_FRACTION:.0%} missing; "
      f"{len([c for c in FEATURE_COLS if c in ENGINEERED])} engineered)")

# ============================================================
# 4. CIF MATCHING
# ============================================================


def norm_name(s):
    return re.sub(r"[^a-z0-9]+", "", Path(str(s)).stem.lower())


cif_files = {}
for pat in ("*.cif", "*.CIF"):
    for p in CIF_DIR.glob(pat):
        cif_files.setdefault(norm_name(p.stem), p)
print(f"CIF files found: {len(cif_files):,}")

cif_paths, keep = [], []
for i, uid in enumerate(df[UID_COL]):
    p = cif_files.get(norm_name(uid))
    if p is not None:
        keep.append(i)
        cif_paths.append(p)
print(f"Matched CIFs: {len(keep):,} | missing: {len(df) - len(keep):,}")
if not keep:
    raise RuntimeError("No CIF files matched C2DB UIDs.")
df = df.iloc[keep].reset_index(drop=True)

if MAX_MATERIALS is not None and MAX_MATERIALS < len(df):
    sel = np.sort(np.random.default_rng(SEED).choice(len(df), MAX_MATERIALS, replace=False))
    df = df.iloc[sel].reset_index(drop=True)
    cif_paths = [cif_paths[i] for i in sel]

# ============================================================
# 5. GRAPH CONSTRUCTION (periodic, cached)
# ============================================================
_centers = np.linspace(0, CUTOFF, NUM_RBF, dtype=np.float32)
_width = float(_centers[1] - _centers[0])


def rbf_expand(d):
    return np.exp(-((d.reshape(-1, 1) - _centers) ** 2) / _width ** 2).astype(np.float32)


def build_graph(cif_path, uid):
    atoms = read(str(cif_path))
    n = len(atoms)
    if n == 0:
        raise ValueError("zero atoms")

    z = np.asarray(atoms.get_atomic_numbers(), dtype=np.int64)
    en = np.array([PAULING_EN.get(s, np.nan) for s in atoms.get_chemical_symbols()],
                  dtype=np.float32)
    fallback = float(np.nanmean(en)) if np.isfinite(en).any() else 2.0
    en = np.where(np.isfinite(en), en, fallback).astype(np.float32)

    node_numeric = np.stack([z / 118.0, en / 4.0], axis=1).astype(np.float32)

    chem = np.array([z.mean(), z.std(), z.min(), z.max(), z.max() - z.min(),
                     en.mean(), en.std(), en.min(), en.max(), en.max() - en.min()],
                    dtype=np.float32)

    i, j, S = neighbor_list("ijS", atoms, cutoff=CUTOFF)
    if len(i) == 0:   # isolated atoms: self-loops keep message passing valid
        i = j = np.arange(n, dtype=np.int64)
        S = np.zeros((n, 3), dtype=np.int64)

    pos, cell = atoms.get_positions(), atoms.get_cell().array
    disp = pos[j] + S @ cell - pos[i]
    dist = np.linalg.norm(disp, axis=1)
    direction = disp / np.maximum(dist, 1e-8)[:, None]
    edge_attr = np.concatenate(
        [rbf_expand(dist), (dist / CUTOFF)[:, None], direction], axis=1
    ).astype(np.float32)

    lengths, angles = atoms.cell.lengths(), atoms.cell.angles()
    area = float(np.linalg.norm(np.cross(cell[0], cell[1])))
    vol = float(abs(np.linalg.det(cell)))
    cell_feat = np.array([*lengths, *angles, area, area / n, vol, vol / n,
                          float(n), z.mean(), z.std(), z.max()], dtype=np.float32)

    return Data(
        z=torch.tensor(z),
        node_numeric=torch.tensor(node_numeric),
        edge_index=torch.tensor(np.stack([i, j]), dtype=torch.long),
        edge_attr=torch.tensor(edge_attr),
        cell_x=torch.tensor(cell_feat).view(1, -1),
        chem_x=torch.tensor(chem).view(1, -1),
        uid=str(uid),
        num_nodes=n,
    )


def get_graph(uid, path):
    f = CACHE_DIR / (re.sub(r"[^A-Za-z0-9_.-]", "_", str(uid)) + ".pt")
    if f.exists():
        try:
            return torch.load(f, map_location="cpu", weights_only=False)
        except Exception:
            pass
    g = build_graph(path, uid)
    torch.save(g, f)
    return g


print("\nBuilding / loading graphs...")
graphs, ok_rows, failed = [], [], []
for n in range(len(df)):
    uid = df.at[n, UID_COL]
    try:
        graphs.append(get_graph(uid, cif_paths[n]))
        ok_rows.append(n)
    except Exception as e:
        failed.append((uid, str(e)))
    if (n + 1) % 500 == 0 or n == len(df) - 1:
        print(f"  processed {n + 1:,}/{len(df):,}")

print(f"Graphs OK: {len(graphs):,} | failed: {len(failed):,}")
for uid, err in failed[:10]:
    print("  FAIL", uid, err)
if not graphs:
    raise RuntimeError("No graphs built.")

df = df.iloc[ok_rows].reset_index(drop=True)
assert len(df) == len(graphs)

# ============================================================
# 6. SPLIT (stratified on missing / zero / positive per axis)
# ============================================================


def state(col):
    v = df[col].values
    s = np.zeros(len(v), dtype=int)               # 0 = missing
    s[np.isfinite(v)] = 1                         # 1 = zero
    s[np.isfinite(v) & (np.nan_to_num(v) > ZERO_TOL)] = 2   # 2 = positive
    return s


sx, sy = state(TARGET_COLS[0]), state(TARGET_COLS[1])
strata_options = [sx * 3 + sy, (sx == 2).astype(int) * 2 + (sy == 2).astype(int), None]

idx = np.arange(len(df))
test_ratio = 1.0 - TRAIN_RATIO - VAL_RATIO
for strata in strata_options:
    try:
        tr, tmp = train_test_split(
            idx, test_size=1 - TRAIN_RATIO, random_state=SEED,
            stratify=None if strata is None else strata)
        va, te = train_test_split(
            tmp, test_size=test_ratio / (VAL_RATIO + test_ratio), random_state=SEED,
            stratify=None if strata is None else strata[tmp])
        break
    except ValueError:
        continue
train_idx, val_idx, test_idx = np.sort(tr), np.sort(va), np.sort(te)


def formula_groups(graphs_):
    """Reduced chemical formula per structure (e.g. MoS2); materials sharing it share a group."""
    from ase import Atoms
    return np.array([Atoms(numbers=g.z.numpy().tolist()).get_chemical_formula(empirical=True)
                     for g in graphs_])


def group_split(groups, train_ratio, val_ratio, seed):
    """Disjoint-group train/val/test split with approximately the requested row ratios."""
    outer = GroupShuffleSplit(n_splits=1, train_size=train_ratio, random_state=seed)
    tr_, tmp_ = next(outer.split(np.zeros(len(groups)), groups=groups))
    inner = GroupShuffleSplit(n_splits=1, train_size=val_ratio / (1 - train_ratio), random_state=seed)
    va_, te_ = next(inner.split(np.zeros(len(tmp_)), groups=groups[tmp_]))
    return np.sort(tr_), np.sort(tmp_[va_]), np.sort(tmp_[te_])


GROUPS = formula_groups(graphs)
if SPLIT_MODE == "group":
    train_idx, val_idx, test_idx = group_split(GROUPS, TRAIN_RATIO, VAL_RATIO, SEED)
    print(f"SPLIT_MODE=group: {len(set(GROUPS))} distinct formulas; split is disjoint by formula.")
    for _a, _b, _n in [(train_idx, val_idx, "train/val"), (train_idx, test_idx, "train/test"),
                       (val_idx, test_idx, "val/test")]:
        assert not (set(GROUPS[_a]) & set(GROUPS[_b])), f"formula overlap {_n}"
else:
    _tr_f = set(GROUPS[train_idx])
    print(f"SPLIT_MODE=random: {np.mean([g in _tr_f for g in GROUPS[test_idx]]):.1%} of test materials "
          f"share a formula with a training material (use C2DB_SPLIT=group for a stricter test).")
print(f"\nSplit -> train {len(train_idx):,} | val {len(val_idx):,} | test {len(test_idx):,}")
for split_name, split_ids in [("train", train_idx), ("val", val_idx), ("test", test_idx)]:
    counts = []
    for target_col in TARGET_COLS:
        vals = df[target_col].to_numpy()[split_ids]
        valid = np.isfinite(vals)
        counts.append(f"{valid.sum()} labelled / {(valid & (vals > ZERO_TOL)).sum()} positive")
    print(f"  {split_name}: X {counts[0]} | Y {counts[1]}")

# ============================================================
# 7. TABULAR PREPROCESSING (train-only statistics)
# ============================================================
ELEM_NP = ELEMENT_TABLE.numpy()
COMP_NAMES = ["Comp: valence e- per cell", "Comp: valence e- per atom",
              "Comp: valence e- per area [1/Å2]", "Comp: mean group", "Comp: mean period",
              "Comp: d-block fraction", "Comp: mean covalent radius [Å]",
              "Comp: electronegativity spread", "Comp: max valence e-"]


def composition_features(g):
    """Electron-count / chemistry descriptors from the atoms of one structure (no labels used)."""
    t = ELEM_NP[g.z.numpy()]
    valence, group = t[:, 4] * 12.0, t[:, 2] * 18.0
    area = float(g.cell_x[0, 6])                                  # cell area (see build_graph)
    return [valence.sum(), valence.mean(), valence.sum() / max(area, 1e-6),
            group.mean(), t[:, 3].mean() * 7.0, ((group >= 3) & (group <= 12)).mean(),
            t[:, 5].mean() * 2.5, (t[:, 1] * 4.0).std(), valence.max()]


comp = np.array([composition_features(g) for g in graphs], dtype=np.float64)
for k, name in enumerate(COMP_NAMES):
    df[name] = comp[:, k]
FEATURE_COLS = FEATURE_COLS + COMP_NAMES
TAB_BASE_DIM = len(FEATURE_COLS)
print(f"Added {len(COMP_NAMES)} composition features -> {TAB_BASE_DIM} base tabular features")

raw = df[FEATURE_COLS].values.astype(np.float64)
train_raw = raw[train_idx]

medians = np.nanmedian(train_raw, axis=0)
medians = np.where(np.isfinite(medians), medians, 0.0)

miss_cols = np.array([], dtype=int)          # no missing-value indicator columns
imputed = np.where(np.isnan(raw), medians, raw)

skew = pd.DataFrame(imputed[train_idx]).skew().fillna(0).values
log_flags = np.abs(skew) > 3.0


def sign_log(x):
    return np.sign(x) * np.log1p(np.abs(x))


transformed = imputed.copy()
transformed[:, log_flags] = sign_log(transformed[:, log_flags])

t_mean = transformed[train_idx].mean(axis=0)
t_std = transformed[train_idx].std(axis=0)
t_std = np.where(t_std < 1e-8, 1.0, t_std)

scaled = np.clip((transformed - t_mean) / t_std, -CLIP_SCALED, CLIP_SCALED)
indicators = np.isnan(raw[:, miss_cols]).astype(np.float64)
tab_all = np.concatenate([scaled, indicators], axis=1).astype(np.float32)
TAB_DIM = tab_all.shape[1]
print(f"Tabular dim = {TAB_DIM} ({TAB_BASE_DIM} features + {len(miss_cols)} missing flags, "
      f"{int(log_flags.sum())} signed-log)")

Y = df[TARGET_COLS].values.astype(np.float32)
for n, g in enumerate(graphs):
    g.tab_x = torch.tensor(tab_all[n]).view(1, -1)
    g.y = torch.tensor(Y[n]).view(1, 2)
    g.target_mask = torch.tensor(np.isfinite(Y[n])).view(1, 2)

train_graphs = [graphs[i] for i in train_idx]
val_graphs = [graphs[i] for i in val_idx]
test_graphs = [graphs[i] for i in test_idx]

loader_gen = torch.Generator()
loader_gen.manual_seed(SEED)
train_loader = DataLoader(train_graphs, batch_size=BATCH_SIZE, shuffle=True, generator=loader_gen)
# val/test order never changes, so their batches are collated once
val_loader = list(DataLoader(val_graphs, batch_size=BATCH_SIZE, shuffle=False))
test_loader = list(DataLoader(test_graphs, batch_size=BATCH_SIZE, shuffle=False))

b = next(iter(train_loader))
assert b.cell_x.shape[1] == CELL_DIM and b.chem_x.shape[1] == CHEM_DIM
assert b.tab_x.shape[1] == TAB_DIM and b.edge_attr.shape[1] == EDGE_DIM
print("Batch shape check passed.")

# training-set statistics used for head initialisation and checkpoint scoring
BASE_RATE, MEAN_POS_LOG, RAW_SCALE, LOG_SCALE = [], [], [], []
for j in range(2):
    t = Y[train_idx, j]
    t = t[np.isfinite(t)]
    pos = t[t > ZERO_TOL]
    BASE_RATE.append(float(np.clip(len(pos) / max(len(t), 1), 0.02, 0.98)))
    MEAN_POS_LOG.append(float(np.log1p(pos).mean()) if len(pos) else 1.0)
    RAW_SCALE.append(float(max(t.std(), 1e-3)))
    LOG_SCALE.append(float(max(np.log1p(t).std(), 1e-3)))
print(f"Train active rate X/Y: {BASE_RATE[0]:.3f} / {BASE_RATE[1]:.3f}")

# ============================================================
# 8. GRADIENT-BOOSTING ENSEMBLE (same 3 configs as the hybrid)
# ============================================================
IDX19 = [k for k, c in enumerate(FEATURE_COLS) if not c.startswith("Comp:")]
X_gbm = raw[:, IDX19]                             # 19 index.csv descriptors, nothing from the CIF
print(f"GBM inputs: {X_gbm.shape[1]} index.csv descriptors (no CIF-derived values):")
print("  " + ", ".join(FEATURE_COLS[k] for k in IDX19))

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
                    **gbm_kwargs(len(lab), SEED + k, **cfg)).fit(X_gbm[lab], act))
            if len(pos_rows) >= 5:
                regs.append(HistGradientBoostingRegressor(
                    **gbm_kwargs(len(pos_rows), SEED + k, **cfg)).fit(
                    X_gbm[pos_rows], np.log1p(Y[pos_rows, j])))
        models.append((clfs, regs, float(act.mean()),
                       float(np.log1p(yj[act == 1]).mean()) if act.any() else 0.0))
    return models

def gbm_predict(models, ids):
    prob = np.zeros((len(ids), 2), dtype=np.float32)
    pos_log = np.zeros((len(ids), 2), dtype=np.float32)
    for j, (clfs, regs, rate, mean_log) in enumerate(models):
        prob[:, j] = np.mean([c.predict_proba(X_gbm[ids])[:, 1] for c in clfs], axis=0) if clfs else rate
        pos_log[:, j] = np.mean([r.predict(X_gbm[ids]) for r in regs], axis=0) if regs else mean_log
    pos_log = np.clip(pos_log, 0.0, 8.0)
    yy = Y[ids]
    return {"y": yy, "mask": np.isfinite(yy), "prob": prob,
            "pos_log": pos_log, "pos": np.expm1(pos_log)}


# ============================================================
# 9. GBM-ONLY EVALUATION: predict Px and Py on the test set
# ============================================================
# Fitted on train + validation (as in the hybrid), prediction = p(active) * magnitude.
gbm_test = gbm_predict(fit_gbm(np.concatenate([train_idx, val_idx])), test_idx)
gbm_pred = gbm_test["prob"] * gbm_test["pos"]


def report_and_save(model_name, pred_test, file_tag):
    """Test MAE / RMSE / R2 for Px and Py, a predictions CSV and parity plots."""
    import matplotlib.pyplot as plt
    yt = Y[test_idx]
    rows, out = [], pd.DataFrame({"C2DB UID": df[UID_COL].to_numpy()[test_idx]})
    print("\n" + "=" * 80 + f"\n{model_name} — TEST SET\n" + "=" * 80)
    for j, (axis, short) in enumerate([("X", "Px"), ("Y", "Py")]):
        m = np.isfinite(yt[:, j])
        t, p = yt[m, j], pred_test[m, j]
        mae = float(np.mean(np.abs(t - p)))
        rmse = float(np.sqrt(np.mean((t - p) ** 2)))
        r2_ = float(1 - np.sum((t - p) ** 2) / np.sum((t - t.mean()) ** 2))
        rows.append({"target": short, "N": int(m.sum()), "MAE": mae, "RMSE": rmse, "R2": r2_})
        out[f"Actual {short}"] = yt[:, j]
        out[f"Predicted {short}"] = pred_test[:, j]
    res = pd.DataFrame(rows)
    print(res.round(4).to_string(index=False))
    print(f"Mean MAE (Px, Py): {res.MAE.mean():.4f}")
    csv = ROOT / f"plasma_test_predictions_chgnn96_{file_tag}_{SPLIT_MODE}.csv"
    out.to_csv(csv, index=False)
    res.to_csv(ROOT / f"plasma_test_metrics_chgnn96_{file_tag}_{SPLIT_MODE}.csv", index=False)
    print("Predictions saved:", csv)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, short, r in zip(axes, ["Px", "Py"], rows):
        a, p = out[f"Actual {short}"].to_numpy(), out[f"Predicted {short}"].to_numpy()
        ok = np.isfinite(a) & np.isfinite(p)
        ax.scatter(a[ok], p[ok], alpha=0.7, s=22)
        lim = [0, max(a[ok].max(), p[ok].max())]
        ax.plot(lim, lim, "k--", label="Ideal prediction")
        ax.set_xlabel("Actual Plasma Frequency (eV Å$^{0.5}$)")
        ax.set_ylabel("Predicted Plasma Frequency (eV Å$^{0.5}$)")
        ax.set_title(f"{short}\nR² = {r['R2']:.4f} | MAE = {r['MAE']:.4f} | RMSE = {r['RMSE']:.4f}")
        ax.legend()
        ax.grid(alpha=0.25)
    plt.suptitle(f"{model_name} — Actual vs Predicted (Test Set)")
    plt.tight_layout()
    plt.savefig(ROOT / f"chgnn96_{file_tag}_parity.png", dpi=300, bbox_inches="tight")
    plt.show()
    return res


gbm_only_metrics = report_and_save("GBM only (19 index.csv descriptors)", gbm_pred, "gbm19_only")





# ============================================================
# 10. 5-FOLD CROSS-VALIDATION (GBM on the 19 index.csv descriptors)
# ============================================================
# Folds: KFold(5, shuffle=True, random_state=42), the same folds as the CH-GNN-96 5-fold CV.
# Each fold fits the GBM ensemble on the other 4 folds and predicts the held-out fold.
from sklearn.model_selection import KFold


def fold_metrics(y, pred, mask):
    """Per-axis MAE / RMSE / R2 on labelled rows, and their means over Px and Py."""
    row = {}
    for j, short in enumerate(["Px", "Py"]):
        m = mask[:, j]
        t, p = y[m, j], pred[m, j]
        row[f"MAE_{short}"] = float(np.mean(np.abs(t - p)))
        row[f"RMSE_{short}"] = float(np.sqrt(np.mean((t - p) ** 2)))
        row[f"R2_{short}"] = float(1 - np.sum((t - p) ** 2) / np.sum((t - t.mean()) ** 2))
    for k in ["MAE", "RMSE", "R2"]:
        row[f"mean_{k}"] = (row[f"{k}_Px"] + row[f"{k}_Py"]) / 2
    return row


# CH-GNN-96 hybrid on the same folds: read from its 5-fold run (cv5_v2r/cv5_per_fold.csv);
# the values below are that run's per-fold results and are used when the file is not present.
HYBRID_FOLDS = pd.DataFrame({
    "fold": [1, 2, 3, 4, 5],
    "mean_MAE": [0.98996, 0.969846, 0.94906, 0.983835, 0.911582],
    "mean_RMSE": [1.569797, 1.629429, 1.522649, 1.597069, 1.479261],
    "mean_R2": [0.825264, 0.829122, 0.841417, 0.826526, 0.848779]}).set_index("fold")


def compare_with_hybrid(cv_df, name):
    from scipy import stats
    hyb = HYBRID_FOLDS
    f = ROOT / "cv5_v2r" / "cv5_per_fold.csv"
    if f.exists():
        h = pd.read_csv(f)
        h = h[h["model"] == "Hybrid"].set_index("fold")
        h["mean_RMSE"] = (h["RMSE_X"] + h["RMSE_Y"]) / 2
        h["mean_R2"] = (h["R2_X"] + h["R2_Y"]) / 2
        hyb = h[["mean_MAE", "mean_RMSE", "mean_R2"]]
        print(f"Hybrid per-fold results read from {f}")
    me = cv_df.set_index("fold")
    print(f"\nPer-fold comparison, {name} vs CH-GNN-96 hybrid:")
    print(pd.DataFrame({f"{name} MAE": me["mean_MAE"], "Hybrid MAE": hyb["mean_MAE"],
                        f"{name} R2": me["mean_R2"], "Hybrid R2": hyb["mean_R2"]}).round(4).to_string())
    rows = []
    for metric, low_better in [("mean_MAE", True), ("mean_RMSE", True), ("mean_R2", False)]:
        d = me[metric] - hyb[metric]
        t = stats.ttest_rel(me[metric], hyb[metric])
        wins = int(((hyb[metric] < me[metric]) if low_better else (hyb[metric] > me[metric])).sum())
        rows.append({"metric": metric, f"{name} mean": round(me[metric].mean(), 4),
                     "hybrid mean": round(hyb[metric].mean(), 4),
                     f"diff ({name} - hybrid)": round(d.mean(), 4), "t": round(t.statistic, 3),
                     "p_two_sided": round(t.pvalue, 4), "hybrid_better_folds": f"{wins}/{len(d)}"})
    out = pd.DataFrame(rows)
    print(f"\nPaired t-tests over folds (df = {len(me) - 1}):")
    print(out.to_string(index=False))
    return out



N_FOLDS = 5
CV_DIR = ROOT / "cv5_gbm_index_only"
CV_DIR.mkdir(parents=True, exist_ok=True)
all_ids = np.arange(len(df))
cv_rows = []
oof = np.full((len(df), 2), np.nan, dtype=np.float32)
for fold, (fit_ids, hold_ids) in enumerate(
        KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(all_ids), start=1):
    res = gbm_predict(fit_gbm(fit_ids), hold_ids)
    pred = res["prob"] * res["pos"]
    oof[hold_ids] = pred
    row = {"fold": fold, **fold_metrics(res["y"], pred, res["mask"])}
    cv_rows.append(row)
    print(f"fold {fold}: mean MAE {row['mean_MAE']:.4f} | Px {row['MAE_Px']:.4f} (R2 {row['R2_Px']:.3f}) | "
          f"Py {row['MAE_Py']:.4f} (R2 {row['R2_Py']:.3f})")

cv_gbm = pd.DataFrame(cv_rows)
cv_gbm.to_csv(CV_DIR / "cv5_per_fold.csv", index=False)
np.savez(CV_DIR / "cv5_oof.npz", y=Y, pred=oof)
summary = cv_gbm.drop(columns="fold").agg(["mean", "std"])
summary.to_csv(CV_DIR / "cv5_summary.csv")
print(f"\n{N_FOLDS}-FOLD CV, GBM on index.csv only ({X_gbm.shape[1]} descriptors): mean ± std")
for c in ["mean_MAE", "mean_RMSE", "mean_R2", "MAE_Px", "MAE_Py", "RMSE_Px", "RMSE_Py", "R2_Px", "R2_Py"]:
    print(f"  {c:<10s} {summary.loc['mean', c]:.4f} ± {summary.loc['std', c]:.4f}")

ttests = compare_with_hybrid(cv_gbm, "GBM index.csv")
ttests.to_csv(CV_DIR / "cv5_paired_ttests_vs_hybrid.csv", index=False)
print("CV results saved to:", CV_DIR)
