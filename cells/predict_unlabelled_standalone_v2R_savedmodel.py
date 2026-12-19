# ============================================================
# C2DB PLASMA FREQUENCY — PREDICT Px / Py FOR UNLABELLED MATERIALS WITH THE SAVED CH-GNN-96 HYBRID
# ============================================================
# Standalone: run in a fresh notebook. No training. Needs in C2DB_ROOT (default ./c2db):
#   index.csv, cif/, best_plasma_hybrid_chgnn96_v2r_random_seed44.pt
#   and optionally plasma_graph_cache_00325893/ (skips building graphs from the CIFs).
# Steps: data / features / split / model definition (as in the final notebook), GNN weights
# from the checkpoint; GBM loaded from gbm_chgnn96_v2r_seed44.joblib if present, else GNN only. NOTHING IS FITTED; fixed blend
# and X = Y rule, then predictions for every material without a plasma-frequency label.
import os
os.environ.setdefault("C2DB_ROOT", r"C:\Users\satya\c2db")
os.environ.setdefault("C2DB_CV", "0")

# ============================================================
# C2DB PLASMA FREQUENCY PREDICTION — Compact Hybrid GNN (CH-GNN-96)
# Hybrid periodic GINE (32-feature graph embedding) + tabular descriptors + gradient boosting
#
# INPUTS
#   28 tabular descriptors, used by both branches:
#     19 index.csv descriptors (incl. inversion symmetry, magnetic anisotropy energy xz and
#     total energy per atom; optical-response columns are excluded) + 9 composition
#     descriptors computed from the structure (valence electrons per cell / atom / area,
#     mean group and period, d-block fraction, ...).
#   The GNN branch also sees the periodic CIF crystal graph (cutoff 5 Å, 32 RBF), with a
#   per-element property table (group, period, valence e-, covalent radius, mass,
#   electronegativity) looked up inside the model.
#
# MODEL
#   Fusion input 96 = 32-feature graph embedding (mean/max/sum + attention pooling)
#   + 64-feature tabular encoder; independent X / Y classifier and magnitude heads with
#   biases initialised from training statistics and soft (tanh) saturation.
#   Loss = 0.3 * classification (unweighted BCE) + 0.7 * regression (log-scale Huber,
#   plus a raw-scale Huber term).
#
# TRAINING
#   Single model, seed 44. Linear warm-up + cosine LR, AdamW, EMA of weights,
#   DropEdge and Gaussian noise on tabular features. The checkpoint score blends
#   raw-scale and log-scale normalised validation MAE.
#
# GRADIENT BOOSTING + BLEND
#   Ensemble of 3 gradient-boosting models on the same 28 descriptors, refit on
#   train+val for the test set. Blend weight and soft/hard gating are chosen per axis
#   on the validation set only. For in-plane isotropic lattices (hexagonal / square)
#   X and Y predictions are averaged when this helps on validation.
#
# SPLIT / EVALUATION
#   Stratified random 70/15/15 split (SEED=42); SPLIT_MODE=group (env C2DB_SPLIT=group)
#   keeps materials sharing a reduced formula in one split. Optional grouped K-fold CV
#   of the GBM side (env C2DB_CV).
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
PLOT_DIR = ROOT / f"plasma_plots_chgnn96_v2r_{SPLIT_MODE}"
PLOT_DIR.mkdir(parents=True, exist_ok=True)
PRED_CSV = ROOT / f"plasma_test_predictions_chgnn96_v2r_{SPLIT_MODE}.csv"
SUMMARY_JSON = ROOT / f"plasma_chgnn96_v2r_{SPLIT_MODE}_summary.json"
MODEL_VERSION = "chgnn96_v2r_seed44"


def ckpt_path(seed):
    return ROOT / f"best_plasma_hybrid_chgnn96_v2r_{SPLIT_MODE}_seed{seed}.pt"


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
print("v2-R: interband polarizability (x, y, z) removed from the inputs")
df["Inversion symmetry (yes=1)"] = df["Inversion symmetry"].map({"Yes": 1.0, "No": 0.0})
df["Magnetic anisotropy energy, xz [meV/unit cell]"] = pd.to_numeric(
    df["Magnetic anisotropy energy, xz [meV/unit cell]"], errors="coerce")
df["Total energy per atom [eV]"] = (pd.to_numeric(df["Energy [eV]"], errors="coerce")
                                    / pd.to_numeric(df["Number of atoms"], errors="coerce"))
REPLACEMENTS = ["Inversion symmetry (yes=1)", "Magnetic anisotropy energy, xz [meV/unit cell]",
                "Total energy per atom [eV]"]
FEATURE_COLS = FEATURE_COLS + REPLACEMENTS
print("v2-R: added " + ", ".join(REPLACEMENTS))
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
        self.tab_enc = nn.Sequential(
            nn.Linear(TAB_DIM, TAB_ENC_DIM), nn.SiLU(), nn.LayerNorm(TAB_ENC_DIM), nn.Dropout(DROPOUT),
            nn.Linear(TAB_ENC_DIM, TAB_ENC_DIM), nn.SiLU())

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

        tab_in = d.tab_x
        if self.training and TAB_NOISE > 0:
            noise = torch.zeros_like(tab_in)
            noise[:, :TAB_BASE_DIM] = TAB_NOISE * torch.randn_like(tab_in[:, :TAB_BASE_DIM])
            tab_in = tab_in + noise
        tab = self.tab_enc(tab_in)
        h = self.fusion(torch.cat([g, tab], dim=1))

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
print(f"CH-GNN-96 (Compact Hybrid GNN) | graph embedding {GRAPH_EMB_DIM}  + tabular encoder {TAB_ENC_DIM} "
      f"= fusion input {FUSION_IN} | tabular inputs {TAB_DIM} | model parameters: {_n_params:,}")

# ============================================================
# 9. BLEND / PHYSICS RULE (values chosen on validation in the training run)
# ============================================================
BLEND = [dict(w_gnn=0.3, mode="hard"),        # Px
         dict(w_gnn=0.4, mode="hard")]        # Py
XY_RULE = True                                # average X and Y on in-plane isotropic lattices
HYB_CKPT = ROOT / "best_plasma_hybrid_chgnn96_v2r_random_seed44.pt"


def iso_flags(c):
    """In-plane isotropic lattices: a == b, right-angle out-of-plane axes, gamma in {60, 90, 120}.
    For these cells the X and Y plasma frequencies should coincide."""
    a, b, al, be, ga = c[:, 0], c[:, 1], c[:, 3], c[:, 4], c[:, 5]
    return ((np.abs(a - b) < 1e-3 * a) & (np.abs(al - 90) < 0.5) & (np.abs(be - 90) < 0.5)
            & ((np.abs(ga - 120) < 0.5) | (np.abs(ga - 90) < 0.5) | (np.abs(ga - 60) < 0.5)))


def anisotropy(x, y):
    """A = (x - y) / (x + y). Defined only where both axes are active (> ZERO_TOL)."""
    ok = np.isfinite(x) & np.isfinite(y) & (x > ZERO_TOL) & (y > ZERO_TOL)
    a = np.full(x.shape, np.nan, dtype=np.float64)
    a[ok] = (x[ok] - y[ok]) / (x[ok] + y[ok])
    return a


def symmetrize(pred, iso):
    """Average the X and Y predictions on isotropic rows (uses no labels)."""
    out = pred.copy()
    if iso.any():
        out[iso] = out[iso].mean(axis=1, keepdims=True)
    return out


def blend_axis(res_a, res_b, w, j):
    if res_b is None or w >= 1.0:
        return res_a["prob"][:, j], res_a["pos_log"][:, j]
    prob = w * res_a["prob"][:, j] + (1 - w) * res_b["prob"][:, j]
    pos_log = w * res_a["pos_log"][:, j] + (1 - w) * res_b["pos_log"][:, j]
    return prob, pos_log


def to_prediction(prob, pos_log, mode):
    pos = np.expm1(pos_log)
    return prob * pos if mode == "soft" else (prob >= 0.5).astype(np.float32) * pos


def apply_blend(res_a, res_b, cfg):
    prob = np.zeros_like(res_a["prob"])
    pos_log = np.zeros_like(res_a["pos_log"])
    pred = np.zeros_like(res_a["prob"])
    for j in range(2):
        prob[:, j], pos_log[:, j] = blend_axis(res_a, res_b, cfg[j]["w_gnn"], j)
        pred[:, j] = to_prediction(prob[:, j], pos_log[:, j], cfg[j]["mode"])
    out = {"y": res_a["y"], "mask": res_a["mask"], "prob": prob,
           "pos_log": pos_log, "pos": np.expm1(pos_log)}
    return out, pred


# ============================================================
# 10. PREDICT
# ============================================================
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

print("\n" + "=" * 80 + "\nPREDICTING UNLABELLED MATERIALS (hybrid)\n" + "=" * 80)
if not HYB_CKPT.exists():
    raise FileNotFoundError(f"{HYB_CKPT} not found: copy the checkpoint into C2DB_ROOT.")
_ck = torch.load(HYB_CKPT, map_location="cpu", weights_only=False)
H_FEAT = list(_ck["feature_cols"])
H_MED, H_MEAN, H_STD = _ck["medians"], _ck["t_mean"], _ck["t_std"]
H_LOG = np.asarray(_ck["log_flags"], bool)
H_TRAIN, H_VAL, H_TEST = (np.asarray(_ck[k]) for k in ("train_idx", "val_idx", "test_idx"))
assert len(H_FEAT) == 28, f"checkpoint has {len(H_FEAT)} features, expected 28"
H_BLEND, H_SYM = BLEND, XY_RULE
print(f"Checkpoint: {HYB_CKPT.name} | {len(H_FEAT)} tabular inputs | best epoch {_ck.get('best_epoch')}")
print("Blend: " + " | ".join(
    f"{ax}: w_gnn={c['w_gnn']:.2f}, {c['mode']}" for ax, c in zip(["X", "Y"], H_BLEND))
      + f" | X = Y rule on isotropic lattices: {H_SYM}")

# --- GNN: a fresh model loaded with the checkpoint weights ---
try:
    h_gnn = PlasmaHybridGINE().to(DEVICE)
    h_gnn.load_state_dict(_ck["model_state_dict"])
except Exception as e:
    raise RuntimeError(f"The checkpoint does not match the model definition above.\n{e}")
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
# NO TRAINING: nothing is fitted in this script.
# GNN = saved checkpoint. GBM = loaded from GBM_PKL if that file exists; otherwise GNN only.
import joblib
GBM_PKL = ROOT / "gbm_chgnn96_v2r_seed44.joblib"
if GBM_PKL.exists():
    h_gbm = joblib.load(GBM_PKL)
    print(f"GBM loaded from {GBM_PKL.name} (no fitting) -> hybrid prediction")
else:
    h_gbm = None
    H_BLEND = [dict(c, w_gnn=1.0) for c in H_BLEND]   # GNN weight 1 -> GBM unused
    print("No saved GBM: predicting with the saved GNN checkpoint ONLY (no fitting).")
_h_gbm_predict_fit = h_gbm_predict
def h_gbm_predict(models, X):
    return None if models is None else _h_gbm_predict_fit(models, X)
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
# tends to make the model call them metallic: they are predicted but flagged as low confidence.
# Set PREDICT_NO_GAP = True to leave their main prediction columns empty instead.
miss_new = np.isnan(raw_new)
gap_missing = miss_new[:, H_FEAT.index("Band gap (PBE) [eV]")]
PREDICT_NO_GAP = True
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
UNLAB_CSV = ROOT / ("plasma_predictions_unlabelled_chgnn96_v2r_seed44.csv" if h_gbm is not None else "plasma_predictions_unlabelled_chgnn96_v2r_seed44_gnnonly.csv")
SKIP_CSV = ROOT / "plasma_predictions_unlabelled_chgnn96_v2r_seed44_skipped.csv"
out.to_csv(UNLAB_CSV, index=False)
pd.DataFrame(skipped, columns=[UID_COL, "Reason"]).to_csv(SKIP_CSV, index=False)

met = (pred_new > ZERO_TOL).any(axis=1)
print(f"\nMaterials predicted: {len(out):,} -> {UNLAB_CSV}")
print(f"  with a PBE band gap: {int((~gap_missing).sum()):,} | without (predicted, low confidence): "
      f"{int(gap_missing.sum()):,}")
print(f"Skipped: {len(skipped):,} -> {SKIP_CSV}")
print(f"Predicted metallic (Px > 0 or Py > 0) among rows kept: {int((met & keep).sum()):,} "
      f"of {int(keep.sum()):,}")
print("\nPredicted Px / Py / A of predicted metals:")
print(out.loc[met & keep, ["Predicted Px [eV Å0.5]", "Predicted Py [eV Å0.5]",
                           "A = (Px - Py) / (Px + Py)"]].describe().round(3).to_string())


# ============================================================
# 11. DATABASE: full index.csv + plasma-frequency columns
# ============================================================
# Every row and every original column of index.csv is kept unchanged. Added columns:
#   ML Px / ML Py / ML p_active X / Y / ML A   hybrid output for every material with a structure
#   ML split                 train / validation / test (labelled) or unlabelled
#   ML low confidence        no PBE band gap in index.csv (band gap imputed)
#   Px final / Py final      DFT value from C2DB where it exists, otherwise the ML prediction
#   Px source / Py source    "DFT (C2DB)", "ML (CH-GNN-96)" or "none" (row has no C2DB UID / structure)
#   A final                  (Px final - Py final) / (Px final + Py final), both axes > 0
_res_l, pred_lab, _ = h_hybrid(h_gnn_predict(lab_graphs), h_gbm_predict(h_gbm, lab_raw), lab_y, lab_cell)
split_lab = np.full(len(lab_df), "train", dtype=object)
split_lab[H_VAL], split_lab[H_TEST] = "validation", "test"
ml = pd.concat([
    pd.DataFrame({UID_COL: lab_df[UID_COL].to_numpy(), "ML Px [eV Å0.5]": pred_lab[:, 0],
                  "ML Py [eV Å0.5]": pred_lab[:, 1], "ML p_active X": _res_l["prob"][:, 0],
                  "ML p_active Y": _res_l["prob"][:, 1], "ML split": split_lab,
                  "ML low confidence (no PBE band gap)": np.isnan(lab_raw[:, H_FEAT.index("Band gap (PBE) [eV]")])}),
    pd.DataFrame({UID_COL: new[UID_COL].to_numpy(), "ML Px [eV Å0.5]": pred_main[:, 0],
                  "ML Py [eV Å0.5]": pred_main[:, 1], "ML p_active X": prob_main[:, 0],
                  "ML p_active Y": prob_main[:, 1], "ML split": "unlabelled",
                  "ML low confidence (no PBE band gap)": gap_missing}),
], ignore_index=True)
ml["ML A"] = anisotropy(ml["ML Px [eV Å0.5]"].to_numpy(float), ml["ML Py [eV Å0.5]"].to_numpy(float))
ml = ml.drop_duplicates(subset=UID_COL).set_index(UID_COL)

db = pd.read_csv(INDEX_CSV, low_memory=False)               # original rows / columns, untouched
_uid = db[UID_COL].astype(str).str.strip()
for c in ml.columns:
    db[c] = _uid.map(ml[c]).to_numpy()
for ax, tcol in zip(["Px", "Py"], TARGET_COLS):
    dft = pd.to_numeric(db[tcol], errors="coerce")
    mlv = db[f"ML {ax} [eV Å0.5]"].astype(float)
    db[f"{ax} final [eV Å0.5]"] = dft.where(dft.notna(), mlv)
    db[f"{ax} source"] = np.where(dft.notna(), "DFT (C2DB)", np.where(mlv.notna(), "ML (CH-GNN-96)", "none"))
db["A final"] = anisotropy(db["Px final [eV Å0.5]"].to_numpy(float), db["Py final [eV Å0.5]"].to_numpy(float))

DB_CSV = ROOT / ("c2db_with_plasma_predictions_v2R.csv" if h_gbm is not None else "c2db_with_plasma_predictions_v2R_gnnonly.csv")           # new file; index.csv is never written
assert DB_CSV.resolve() != INDEX_CSV.resolve()
db.to_csv(DB_CSV, index=False)
print(f"\nDatabase: {len(db):,} rows x {db.shape[1]} columns -> {DB_CSV}")
for ax in ["Px", "Py"]:
    print(f"  {ax} source: " + " | ".join(f"{k}: {v:,}" for k, v in db[f"{ax} source"].value_counts().items()))
print(f"  ML low confidence (no PBE band gap): {int(db['ML low confidence (no PBE band gap)'].fillna(False).astype(bool).sum()):,} rows")
