# ============================================================
# C2DB PLASMA FREQUENCY PREDICTION — GRAPH-ONLY GNN (CIF structure only)
# Periodic GINE on the CIF crystal graph -> 32-feature graph embedding -> X / Y heads.
# No tabular descriptors (no index.csv columns, no tabular encoder), no gradient boosting, no blend.
#
# The graph encoder, heads, loss and training are those of CH-GNN-96: per-element property
# table, mean/max/sum + attention pooling, independent X / Y classifier and magnitude heads,
# loss = 0.3 * classification + 0.7 * regression, warm-up + cosine LR, AdamW, EMA, DropEdge.
# Single model, seed 44; stratified random 70/15/15 split (SEED=42), the same split as CH-GNN-96.
# Section 13 runs a 5-fold CV on the same folds as the CH-GNN-96 5-fold CV.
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
FUSION_IN = GRAPH_EMB_DIM                   # graph-only: 32 (no tabular encoder)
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
EARLY_STOPPING_PATIENCE = 10                # epochs without validation improvement before stopping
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
RUN_GBM = False                             # GNN only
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
MODEL_VERSION = "graph_only_gnn_seed44"


def ckpt_path(seed):
    return ROOT / f"best_plasma_graph_only_gnn_{SPLIT_MODE}_seed{seed}.pt"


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
# 8. MODEL
# ============================================================


class PlasmaHybridGINE(nn.Module):
    """Shared structural encoder + independent X / Y classifier and magnitude heads."""

    def __init__(self):
        super().__init__()
        H = HIDDEN_DIM
        self.register_buffer("elem_table", ELEMENT_TABLE.clone())
        self.element_embedding = nn.Embedding(119, H)
        self.node_numeric_encoder = nn.Sequential(
            nn.Linear(ELEM_DIM, H), nn.SiLU(), nn.Linear(H, H))

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(NUM_GINE_LAYERS):
            mlp = nn.Sequential(nn.Linear(H, H), nn.SiLU(), nn.Linear(H, H))
            self.convs.append(GINEConv(mlp, edge_dim=EDGE_DIM))
            self.norms.append(nn.LayerNorm(H))

        self.att_gate = nn.Sequential(nn.Linear(H, H // 2), nn.SiLU(), nn.Linear(H // 2, 1))
        self.graph_proj = nn.Sequential(nn.Linear(H * 4, GRAPH_EMB_DIM), nn.SiLU(), nn.Dropout(DROPOUT))
        # graph-only: no tabular encoder

        self.fusion = nn.Sequential(
            nn.Linear(FUSION_IN, 256), nn.SiLU(), nn.Dropout(DROPOUT),
            nn.Linear(256, 128), nn.SiLU(), nn.LayerNorm(128), nn.Dropout(DROPOUT))

        def make_head():
            return nn.Sequential(
                nn.Linear(128, 64), nn.SiLU(), nn.LayerNorm(64), nn.Dropout(DROPOUT),
                nn.Linear(64, 32), nn.SiLU(), nn.Dropout(DROPOUT), nn.Linear(32, 1))

        self.classifier_x, self.classifier_y = make_head(), make_head()
        self.regressor_x, self.regressor_y = make_head(), make_head()

    def forward(self, d):
        x = self.element_embedding(d.z) + self.node_numeric_encoder(self.elem_table[d.z])

        ei, ea = d.edge_index, d.edge_attr
        if self.training and EDGE_DROP > 0:
            keep = torch.rand(ei.size(1), device=ei.device) >= EDGE_DROP
            ei, ea = ei[:, keep], ea[keep]
        for conv, norm in zip(self.convs, self.norms):
            h = norm(F.silu(conv(x, ei, ea)))
            x = F.dropout(x + h, p=DROPOUT, training=self.training)

        att = pyg_softmax(self.att_gate(x), d.batch, num_nodes=x.size(0))
        g = torch.cat([global_mean_pool(x, d.batch),
                       global_max_pool(x, d.batch),
                       global_add_pool(x, d.batch) / 10.0,
                       global_add_pool(att * x, d.batch)], dim=1)
        g = self.graph_proj(g)

        h = self.fusion(g)                     # graph-only: the descriptors (d.tab_x) are not used

        logits = torch.cat([self.classifier_x(h), self.classifier_y(h)], dim=1)
        raw_pos = torch.cat([self.regressor_x(h), self.regressor_y(h)], dim=1)
        pos_log = 8.0 * torch.tanh(F.softplus(raw_pos) / 8.0)      # smooth, bounded in (0, 8)
        pos_value = torch.expm1(pos_log)
        p_active = torch.sigmoid(logits)
        return {"logits": logits, "pos_log": pos_log, "pos_value": pos_value,
                "p_active": p_active, "soft_pred": p_active * pos_value}


def inv_softplus(y):
    y = max(y, 1e-3)
    return math.log(math.expm1(y))


def init_heads(model):
    """Start every head at the training-set base rate / mean positive magnitude."""
    with torch.no_grad():
        for j, (cls, reg) in enumerate([(model.classifier_x, model.regressor_x),
                                        (model.classifier_y, model.regressor_y)]):
            cls[-1].bias.fill_(math.log(BASE_RATE[j] / (1 - BASE_RATE[j])))
            reg[-1].bias.fill_(inv_softplus(MEAN_POS_LOG[j]))


_n_params = sum(p.numel() for p in PlasmaHybridGINE().parameters())
print(f"Graph-only GNN | graph embedding {GRAPH_EMB_DIM} = fusion input {FUSION_IN} | "
      f"tabular inputs used: 0 | model parameters: {_n_params:,}")


# ============================================================
# 9. LOSS
# ============================================================
if USE_POS_WEIGHT:
    _pw = []
    for j in range(2):
        t = Y[train_idx, j]
        t = t[np.isfinite(t)]
        p_ = int((t > ZERO_TOL).sum())
        _pw.append(min(max((len(t) - p_) / max(p_, 1), 1.0), 10.0))
    POS_WEIGHTS = torch.tensor(_pw, dtype=torch.float32, device=DEVICE)
else:
    POS_WEIGHTS = None

huber_log = nn.SmoothL1Loss(beta=0.5, reduction="none")


def masked_axis_mean(values, mask):
    """Average each axis over its observed labels, then average the available axes."""
    mask = mask.float()
    cnt = mask.sum(dim=0)
    per_axis = (values * mask).sum(dim=0) / cnt.clamp(min=1.0)
    valid = (cnt > 0).float()
    return (per_axis * valid).sum() / valid.sum().clamp(min=1.0)


def compute_loss(out, y, mask):
    mask = mask.bool() & torch.isfinite(y)
    y_safe = torch.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0).clamp(min=0.0)
    active = (y_safe > ZERO_TOL) & mask
    target_log = torch.log1p(y_safe)

    cls = F.binary_cross_entropy_with_logits(
        out["logits"], active.float(), pos_weight=POS_WEIGHTS, reduction="none")
    cls_loss = masked_axis_mean(cls, mask)
    reg_loss = masked_axis_mean(huber_log(out["pos_log"], target_log), active)

    total = CLS_WEIGHT * cls_loss + REG_WEIGHT * reg_loss
    return total, cls_loss, reg_loss


# ============================================================
# 10. TRAIN / EVAL HELPERS
# ============================================================


class EMA:
    """Exponential moving average of weights; the EMA copy is what we validate and save."""

    def __init__(self, model, decay):
        self.module = copy.deepcopy(model).eval()
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.decay, self.steps = decay, 0
        # state_dict() tensors share storage with the modules, so they are paired once
        # and reused on every optimiser step.
        pairs = list(zip(self.module.state_dict().values(), model.state_dict().values()))
        self._ema_f = [e for e, m in pairs if e.dtype.is_floating_point]
        self._src_f = [m for e, m in pairs if e.dtype.is_floating_point]
        self._ema_o = [e for e, m in pairs if not e.dtype.is_floating_point]
        self._src_o = [m for e, m in pairs if not e.dtype.is_floating_point]

    @torch.no_grad()
    def update(self, model):
        self.steps += 1
        d = min(self.decay, (1 + self.steps) / (10 + self.steps))   # warm EMA
        torch._foreach_mul_(self._ema_f, d)
        torch._foreach_add_(self._ema_f, self._src_f, alpha=1 - d)
        for e, m in zip(self._ema_o, self._src_o):
            e.copy_(m)


@torch.no_grad()
def evaluate(m, loader):
    m.eval()
    tot, cnt = 0.0, 0
    store = {k: [] for k in ("y", "mask", "prob", "pos", "pos_log")}
    uids = []
    for batch in loader:
        batch = batch.to(DEVICE)
        out = m(batch)
        y, mk = batch.y.view(-1, 2), batch.target_mask.view(-1, 2)
        loss = compute_loss(out, y, mk)[0]
        n = y.shape[0]
        tot += loss.item() * n
        cnt += n
        store["y"].append(y.cpu())
        store["mask"].append(mk.cpu())
        store["prob"].append(out["p_active"].cpu())
        store["pos"].append(out["pos_value"].cpu())
        store["pos_log"].append(out["pos_log"].cpu())
        uids.extend(batch.uid if isinstance(batch.uid, list) else [batch.uid])
    res = {k: torch.cat(v).numpy() for k, v in store.items()}
    res["mask"] = res["mask"].astype(bool)
    res["uids"] = uids
    return tot / max(cnt, 1), res


def r2(t, p):
    ss_tot = np.sum((t - t.mean()) ** 2)
    return float("nan") if ss_tot <= 0 else float(1.0 - np.sum((t - p) ** 2) / ss_tot)


def compute_metrics(res, pred):
    """pred: [N,2] array of final predictions; res supplies targets, mask, prob, pos."""
    out, maes = {}, []
    for j, name in enumerate("XY"):
        m = res["mask"][:, j]
        t, p = res["y"][m, j], pred[m, j]
        prob, pos = res["prob"][m, j], res["pos"][m, j]
        if len(t) == 0:
            out[name] = dict(N=0, MAE=np.nan, RMSE=np.nan, R2=np.nan, Acc=np.nan,
                             F1=np.nan, MAE_pos=np.nan, R2_pos=np.nan)
            continue
        ta, pa = (t > ZERO_TOL).astype(int), (prob >= 0.5).astype(int)
        pm = ta == 1
        out[name] = {
            "N": int(len(t)),
            "MAE": float(np.mean(np.abs(t - p))),
            "RMSE": float(math.sqrt(np.mean((t - p) ** 2))),
            "R2": r2(t, p),
            "Acc": float(accuracy_score(ta, pa)),
            "F1": float(f1_score(ta, pa, zero_division=0)),
            "MAE_pos": float(np.mean(np.abs(t[pm] - pos[pm]))) if pm.any() else np.nan,
            "R2_pos": r2(t[pm], pos[pm]) if pm.sum() > 1 else np.nan,
        }
        maes.append(out[name]["MAE"])
    out["mean_MAE"] = float(np.mean(maes)) if maes else float("inf")
    return out


def selection_score(res):
    """Checkpoint score: raw- and log-scale MAE of the soft prediction, each normalised
    by the training-target spread so neither scale dominates. Lower is better."""
    soft = res["prob"] * res["pos"]
    s = []
    for j in range(2):
        m = res["mask"][:, j]
        if m.sum() == 0:
            continue
        t, p = res["y"][m, j], soft[m, j]
        s.append(0.5 * np.mean(np.abs(t - p)) / RAW_SCALE[j]
                 + 0.5 * np.mean(np.abs(np.log1p(t) - np.log1p(p))) / LOG_SCALE[j])
    return float(np.mean(s)) if s else float("inf")


FINGERPRINT = hashlib.md5(json.dumps({
    "version": MODEL_VERSION, "features": FEATURE_COLS, "tab_dim": TAB_DIM,
    "hidden": HIDDEN_DIM, "layers": NUM_GINE_LAYERS, "graph_emb": GRAPH_EMB_DIM, "tab_enc": TAB_ENC_DIM,
    "train": df[UID_COL].iloc[train_idx].tolist()}).encode()).hexdigest()


def train_one_seed(seed):
    set_seed(seed)
    loader_gen.manual_seed(seed)
    model = PlasmaHybridGINE().to(DEVICE)
    init_heads(model)
    ema = EMA(model, EMA_DECAY)
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)

    steps_per_epoch = max(len(train_loader), 1)
    total_steps, warm_steps = NUM_EPOCHS * steps_per_epoch, max(WARMUP_EPOCHS * steps_per_epoch, 1)

    def lr_lambda(step):
        if step < warm_steps:
            return (step + 1) / warm_steps
        prog = (step - warm_steps) / max(1, total_steps - warm_steps)
        return MIN_LR_FRAC + (1 - MIN_LR_FRAC) * 0.5 * (1 + math.cos(math.pi * min(prog, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)

    best_score, best_epoch, best_state, stale, history = float("inf"), 0, None, 0, []
    for epoch in range(1, NUM_EPOCHS + 1):
        t0 = time.time()
        model.train()
        tot, cnt = 0.0, 0
        for batch in train_loader:
            batch = batch.to(DEVICE)
            opt.zero_grad(set_to_none=True)
            out = model(batch)
            loss = compute_loss(out, batch.y.view(-1, 2), batch.target_mask.view(-1, 2))[0]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            opt.step()
            sched.step()
            ema.update(model)
            n = batch.y.shape[0]
            tot += loss.item() * n
            cnt += n
        tr_loss = tot / max(cnt, 1)

        va_loss, va_res = evaluate(ema.module, val_loader)
        score = selection_score(va_res)
        vm = compute_metrics(va_res, va_res["prob"] * va_res["pos"])
        history.append({"epoch": epoch, "train_loss": tr_loss, "val_loss": va_loss, "score": score})
        print(f"[seed {seed}] ep {epoch:03d} | train {tr_loss:.4f} | val {va_loss:.4f} | "
              f"score {score:.4f} | MAE X {vm['X']['MAE']:.4f} Y {vm['Y']['MAE']:.4f} | "
              f"R2 X {vm['X']['R2']:.3f} Y {vm['Y']['R2']:.3f} | "
              f"F1 X {vm['X']['F1']:.3f} Y {vm['Y']['F1']:.3f} | "
              f"lr {opt.param_groups[0]['lr']:.1e} | {time.time() - t0:.0f}s")

        if np.isfinite(score) and score < best_score:
            best_score, best_epoch, stale = score, epoch, 0
            best_state = copy.deepcopy(ema.module.state_dict())
            print(f"  >>> new best (epoch {epoch}, score {best_score:.5f})")
        else:
            stale += 1
            if stale >= EARLY_STOPPING_PATIENCE:
                print(f"  Early stopping at epoch {epoch} (best epoch {best_epoch}).")
                break

    ema.module.load_state_dict(best_state)
    torch.save({
        "model_state_dict": best_state, "fingerprint": FINGERPRINT, "seed": seed,
        "best_epoch": best_epoch, "best_score": best_score, "history": history,
        "feature_cols": FEATURE_COLS, "tab_dim": TAB_DIM, "medians": medians,
        "t_mean": t_mean, "t_std": t_std, "log_flags": log_flags, "miss_cols": miss_cols,
        "cutoff": CUTOFF, "num_rbf": NUM_RBF, "hidden_dim": HIDDEN_DIM, "graph_emb_dim": GRAPH_EMB_DIM,
        "num_layers": NUM_GINE_LAYERS, "target_cols": TARGET_COLS, "zero_tol": ZERO_TOL,
        "train_idx": train_idx, "val_idx": val_idx, "test_idx": test_idx,
        "model_version": MODEL_VERSION,
    }, ckpt_path(seed))
    return ema.module, history, best_epoch, best_score


# ============================================================
# 11. TRAIN THE ENSEMBLE
# ============================================================
print("\n" + "=" * 80 + "\nTRAINING\n" + "=" * 80)
members, histories = [], {}
for seed in SEEDS:
    cp = ckpt_path(seed)
    reused = False
    if REUSE_TRAINED and cp.exists():
        ck = torch.load(cp, map_location=DEVICE, weights_only=False)
        if ck.get("fingerprint") == FINGERPRINT:
            m = PlasmaHybridGINE().to(DEVICE)
            m.load_state_dict(ck["model_state_dict"])
            members.append(m.eval())
            histories[seed] = ck.get("history", [])
            print(f"[seed {seed}] reused checkpoint (best epoch {ck['best_epoch']}).")
            reused = True
    if not reused:
        m, hist, be, bs = train_one_seed(seed)
        members.append(m)
        histories[seed] = hist
        print(f"[seed {seed}] finished: best epoch {be}, score {bs:.5f}\n")


def ensemble_predict(loader):
    """Average member probabilities and log-magnitudes."""
    results = [evaluate(m, loader)[1] for m in members]
    base = results[0]
    pos_log = np.mean([r["pos_log"] for r in results], axis=0)
    return {"y": base["y"], "mask": base["mask"], "uids": base["uids"],
            "prob": np.mean([r["prob"] for r in results], axis=0),
            "pos_log": pos_log, "pos": np.expm1(pos_log)}


gnn_val, gnn_test = ensemble_predict(val_loader), ensemble_predict(test_loader)
assert gnn_val["uids"] == df[UID_COL].iloc[val_idx].tolist()
assert gnn_test["uids"] == df[UID_COL].iloc[test_idx].tolist()

# ============================================================
# 12. GNN-ONLY EVALUATION: predict Px and Py on the test set
# ============================================================
# Prediction = p(active) * magnitude (the "soft" output the GNN is trained on).
gnn_test = ensemble_predict(test_loader)
gnn_pred = gnn_test["prob"] * gnn_test["pos"]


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


gnn_only_metrics = report_and_save("Graph-only GNN (CIF only)", gnn_pred, "graph_only")


# ============================================================
# 13. 5-FOLD CROSS-VALIDATION (GNN on the CIF graph only)
# ============================================================
# Folds: KFold(5, shuffle=True, random_state=42), the same folds as the CH-GNN-96 5-fold CV.
# Inside each fold: 85% of the training part trains, 15% picks the epoch (same inner split
# as the hybrid CV); the held-out fold is predicted once.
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
CV_DIR = ROOT / "cv5_gnn_graph_only"
CV_REUSE_FOLD_MODELS = True        # reload cv_fold{k}_seed44.pt from CV_DIR if present
CV_DIR.mkdir(parents=True, exist_ok=True)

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

_saved = dict(train_loader=train_loader, val_loader=val_loader, BASE_RATE=BASE_RATE,
              MEAN_POS_LOG=MEAN_POS_LOG, RAW_SCALE=RAW_SCALE, LOG_SCALE=LOG_SCALE,
              members=members, ckpt_path=ckpt_path)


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


all_ids = np.arange(len(_cv_graphs))
cv_rows = []
oof = np.full((len(_cv_graphs), 2), np.nan, dtype=np.float32)
try:
    for fold, (fit_ids, hold_ids) in enumerate(
            KFold(n_splits=N_FOLDS, shuffle=True, random_state=SEED).split(all_ids), start=1):
        t_fold = time.time()
        tr_ids, va_ids = train_test_split(fit_ids, test_size=0.15, random_state=SEED + fold)
        tr_ids, va_ids = np.sort(tr_ids), np.sort(va_ids)
        BASE_RATE, MEAN_POS_LOG, RAW_SCALE, LOG_SCALE = target_stats(tr_ids)
        train_loader = DataLoader([graphs[i] for i in tr_ids], batch_size=BATCH_SIZE,
                                  shuffle=True, generator=loader_gen)
        val_loader = list(DataLoader([graphs[i] for i in va_ids], batch_size=BATCH_SIZE, shuffle=False))
        hold_loader = list(DataLoader([graphs[i] for i in hold_ids], batch_size=BATCH_SIZE, shuffle=False))
        ckpt_path = lambda s, _f=fold: CV_DIR / f"cv_fold{_f}_seed{s}.pt"

        print(f"\n===== CV fold {fold}/{N_FOLDS}: train {len(tr_ids)} | val {len(va_ids)} | "
              f"held-out {len(hold_ids)} =====")
        members = []
        for s_ in SEEDS:
            cp_ = ckpt_path(s_)
            if CV_REUSE_FOLD_MODELS and cp_.exists():
                m_ = PlasmaHybridGINE().to(DEVICE)
                m_.load_state_dict(torch.load(cp_, map_location=DEVICE, weights_only=False)["model_state_dict"])
                members.append(m_.eval())
                print(f"  reused fold model {cp_.name}")
            else:
                members.append(train_one_seed(s_)[0])
        res = ensemble_predict(hold_loader)
        pred = res["prob"] * res["pos"]
        oof[hold_ids] = pred
        row = {"fold": fold, **fold_metrics(res["y"], pred, res["mask"])}
        cv_rows.append(row)
        print(f"fold {fold}: mean MAE {row['mean_MAE']:.4f} | Px {row['MAE_Px']:.4f} (R2 {row['R2_Px']:.3f}) | "
              f"Py {row['MAE_Py']:.4f} (R2 {row['R2_Py']:.3f}) | {time.time() - t_fold:.0f}s")
finally:   # restore the single-split model's state so later cells are unaffected
    train_loader, val_loader = _saved["train_loader"], _saved["val_loader"]
    BASE_RATE, MEAN_POS_LOG = _saved["BASE_RATE"], _saved["MEAN_POS_LOG"]
    RAW_SCALE, LOG_SCALE = _saved["RAW_SCALE"], _saved["LOG_SCALE"]
    members, ckpt_path = _saved["members"], _saved["ckpt_path"]
    graphs = _graphs_before_cv

cv_gnn = pd.DataFrame(cv_rows)
cv_gnn.to_csv(CV_DIR / "cv5_per_fold.csv", index=False)
np.savez(CV_DIR / "cv5_oof.npz", y=Y, pred=oof)
summary = cv_gnn.drop(columns="fold").agg(["mean", "std"])
summary.to_csv(CV_DIR / "cv5_summary.csv")
print(f"\n{N_FOLDS}-FOLD CV, GNN on the CIF graph only: mean ± std")
for c in ["mean_MAE", "mean_RMSE", "mean_R2", "MAE_Px", "MAE_Py", "RMSE_Px", "RMSE_Py", "R2_Px", "R2_Py"]:
    print(f"  {c:<10s} {summary.loc['mean', c]:.4f} ± {summary.loc['std', c]:.4f}")

ttests = compare_with_hybrid(cv_gnn, "GNN graph-only")
ttests.to_csv(CV_DIR / "cv5_paired_ttests_vs_hybrid.csv", index=False)
print("CV results saved to:", CV_DIR)
