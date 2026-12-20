# ============================================================
# STANDALONE HYBRID SHAP — final CH-GNN-96 v2-R (seed 44)
# ============================================================
# Run top to bottom in a NEW kernel (one cell or `python shap_v2R_standalone.py`).
# Needs in the data folder (C2DB_ROOT below):
#   index.csv
#   cif/                                         (from cif.zip)
#   best_plasma_hybrid_chgnn96_v2r_random_seed44.pt   (saved GNN, from v2R_artifacts/)
#   plasma_graph_cache_00325893/                 (optional: tar xf plasma_graph_cache_00325893.tar)
# pip: torch torch_geometric ase scikit-learn shap pandas matplotlib
#
# What it does
#   1-14  final v2-R pipeline: data, 28 descriptors, graphs, same split, GNN RELOADED from the
#         checkpoint (no training), GBM refit (~1 min), validation-chosen blend + X/Y rule,
#         test predictions (CSV) = the hybrid's prediction values.
#   SHAP  explains those hybrid prediction values (omega_p^x, omega_p^y, eV Å^0.5) on the test
#         set. Inputs: 28 descriptors + "Crystal structure" (the 32 graph-embedding features
#         swapped as one block). Permutation SHAP, 50 training materials as background.
#   Plots (600 dpi, in <C2DB_ROOT>/shap_v2R_standalone/):
#         hybrid_shap_bar_XY.png            mean |SHAP| bars for omega_p^x and omega_p^y
#         hybrid_shap_beeswarm_omega_p_x.png, hybrid_shap_beeswarm_omega_p_y.png
#   Values: hybrid_shap_values.npy [N_test, 29, 2], hybrid_shap_importance.csv
# ============================================================
import os
os.environ.setdefault("C2DB_ROOT", r"C:\Users\satya\c2db")   # <-- your data folder
os.environ.setdefault("C2DB_CV", "0")                         # skip the GBM cross-validation

# ============================================================
# C2DB PLASMA FREQUENCY PREDICTION — Compact Hybrid GNN (CH-GNN-96)
# Hybrid periodic GINE (32-feature graph embedding) + tabular descriptors + gradient boosting
# v2-R: as v2, but the 3 interband polarizability columns (same RPA optical calculation as the
#       plasma frequency) are replaced by 3 non-optical index.csv inputs chosen on VALIDATION:
#       inversion symmetry (yes=1), magnetic anisotropy energy xz, total energy per atom.
#       Both branches use 28 descriptors; only the GNN sees the CIF graph.
# v2: unused inputs removed. Both branches see only the 28 tabular descriptors; the GNN also sees
#     the CIF crystal graph. The GBM no longer gets the 14 cell + 10 chemistry extras.
#     (Cell lengths/angles are kept only for the X/Y symmetry rule on isotropic lattices.)
# ============================================================
# Compact Hybrid GNN (CH-GNN-96): fusion input 96 = 32 graph embedding + 64 tabular encoder.
#       No missing-value flags (28 tabular inputs); cell / chemistry / bond-geometry encoders removed.
#       Loss = 0.3 * classification + 0.7 * regression (lambdas sum to 1); single model, seed 44.
# V6.1: graph embedding reduced from 192 to 32 features (GRAPH_EMB_DIM).
#       Speed-ups (same maths): val/test
#       batches collated once, EMA update uses fused foreach ops.
#
# V6 additions on top of V5:
#   D. SPLIT_MODE=group (env C2DB_SPLIT=group): train/val/test never share a reduced
#      chemical formula, a stricter test of generalisation than the random split.
#   E. Grouped K-fold cross-validation of the GBM side (env C2DB_CV=0 to skip), reported
#      as mean +/- std MAE, so differences between versions can be judged against noise.
#
# V5 additions on top of V4 (torch model / training code unchanged):
#   A. Composition descriptors computed from the structures (valence electrons per cell,
#      per atom and PER AREA, mean group/period, d-block fraction, ...). Plasma frequency
#      scales with free-carrier density, so electron count per area is a direct proxy.
#   B. Gradient-boosting baseline is now an ensemble of 3 differently-configured models,
#      and the test-time GBM is refit on train+val (val is never used to score it).
#   C. Physics rule: for in-plane isotropic lattices (hexagonal / square) X and Y plasma
#      frequencies must coincide, so predictions are averaged for those rows. The script
#      checks the rule on your training data and keeps it only if it helps on VALIDATION.
#
# What changed in V4 relative to V3 (all aimed at better generalisation):
#   DATA / FEATURES
#     1. Per-element property table (group, period, valence e-, covalent radius,
#        mass, electronegativity) looked up inside the model, so the V3 graph
#        cache is reused unchanged.
#     2. Bond-direction anisotropy + coordination features computed per graph
#        from the cached edges (helps the X-vs-Y heads on non-hexagonal lattices).
#     3. Engineered tabular columns (metal flag, gap indirectness, atoms/area,
#        |magnetic moment|) -- plasma frequency is non-zero essentially only for metals.
#   MODEL
#     4. Attention pooling added to mean/max/sum pooling.
#     5. Head biases initialised from training statistics (faster, steadier start).
#     6. Soft saturation (tanh) instead of a hard clamp, so gradients never die.
#   TRAINING
#     7. Unweighted BCE: V3's pos_weight inflated p(active), which biased
#        soft = p * magnitude upwards. Probabilities are now calibrated.
#     8. Linear warm-up + cosine LR schedule (V3's plateau scheduler reacted to a
#        noisy validation MAE), higher peak LR, AdamW weight decay.
#     9. Exponential moving average (EMA) of weights; EMA model is validated/saved.
#    10. Light augmentation: DropEdge and Gaussian noise on tabular features.
#    11. Extra raw-scale Huber term so the loss is aligned with the MAE you report.
#    12. Checkpoint score blends raw-scale and log-scale normalised MAE.
#   INFERENCE
#    13. Seed ensemble (average probabilities and log-magnitudes).
#    14. Gradient-boosting baseline on the same descriptors, blended with the GNN;
#        blend weight and soft/hard gating chosen per axis on the VALIDATION set only.
#   The split (SEED=42, stratified) is identical to V3, so numbers are comparable.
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
SEED = 42                                   # controls the data split (same as V3)
SEEDS = [44]                                # single model, seed 44
QUICK = os.environ.get("C2DB_QUICK", "0") == "1"   # tiny smoke-test mode

# Data folder containing index.csv and cif/. Set C2DB_ROOT, or place the data in ./c2db
ROOT = Path(os.environ.get("C2DB_ROOT", "./c2db")).expanduser().resolve()
INDEX_CSV = ROOT / "index.csv"
CIF_DIR = ROOT / "cif"

MAX_MATERIALS = None                        # e.g. 1000 for a quick experiment
TRAIN_RATIO, VAL_RATIO = 0.70, 0.15         # test = 15%

# graph (unchanged -> V3 cache is reused)
CUTOFF = 5.0
NUM_RBF = 32
HIDDEN_DIM = 96
GRAPH_EMB_DIM = 32                          # graph embedding features (was 192)
TAB_ENC_DIM = 64                            # tabular encoder width (was 128)
FUSION_IN = GRAPH_EMB_DIM + TAB_ENC_DIM     # 96 (was 448)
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
REUSE_TRAINED = True                        # reload the saved v2-R GNN (no training)

# loss = CLS_WEIGHT * classification (BCE) + REG_WEIGHT * regression (log-scale Huber)
# the two lambdas sum to 1
CLS_WEIGHT = 0.3                            # best on validation in the lambda sweep
REG_WEIGHT = 1.0 - CLS_WEIGHT
assert abs(CLS_WEIGHT + REG_WEIGHT - 1.0) < 1e-9
USE_POS_WEIGHT = False                      # keep False: preserves calibrated probabilities
ZERO_TOL = 1e-6                             # target > ZERO_TOL => "active"

# gradient-boosting baseline / blend
RUN_GBM = True
SPLIT_MODE = os.environ.get("C2DB_SPLIT", "random")     # "random" (as V3-V5) or "group"
RUN_CV = os.environ.get("C2DB_CV", "0") == "1"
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

TAG = hashlib.md5(f"{CUTOFF}-{NUM_RBF}-v4".encode()).hexdigest()[:8]   # same graph cache as V3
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
# 5. GRAPH CONSTRUCTION (periodic, cached; identical to V3)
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
# 6. SPLIT (identical to V3: stratified on missing / zero / positive per axis)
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

miss_cols = np.array([], dtype=int)          # CH-GNN-96: no missing-value indicator columns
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
# val/test order never changes, so collate their batches once instead of every epoch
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
print(f"CH-GNN-96 (Compact Hybrid GNN) | graph embedding {GRAPH_EMB_DIM} (was 192) + tabular encoder {TAB_ENC_DIM} (was 128) "
      f"= fusion input {FUSION_IN} (was 448) | tabular inputs {TAB_DIM} | model parameters: {_n_params:,}")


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
        # state_dict() tensors share storage with the modules, so pair them up once
        # instead of rebuilding both state dicts on every optimiser step.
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
        raise FileNotFoundError(
            f"Saved v2-R model not found or fingerprint mismatch: {cp}\n"
            "Copy best_plasma_hybrid_chgnn96_v2r_random_seed44.pt into C2DB_ROOT and use the same "
            "index.csv / cif folder as the final run (this script does not retrain).")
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
# 12. GRADIENT-BOOSTING BASELINE (same descriptors, NaN-aware)
# ============================================================
cell_arr = np.concatenate([g.cell_x.numpy() for g in graphs], axis=0)   # used only by iso_flags (X/Y symmetry)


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


def anisotropy_report(y_true, y_pred, a_train_mean=0.0):
    """Anisotropy of the TRUE active materials vs the model, with trivial baselines.
    Evaluated on rows where both true axes are active; predicted A uses the predicted axes."""
    a_t = anisotropy(y_true[:, 0], y_true[:, 1])
    a_p = anisotropy(y_pred[:, 0], y_pred[:, 1])
    m = np.isfinite(a_t)
    a_p = np.where(np.isfinite(a_p), a_p, 0.0)          # model says an axis is inactive -> no anisotropy
    t, p = a_t[m], a_p[m]
    if len(t) < 2:
        return {"N": int(len(t))}
    return {"N": int(len(t)), "MAE": float(np.mean(np.abs(t - p))),
            "RMSE": float(math.sqrt(np.mean((t - p) ** 2))), "R2": r2(t, p),
            "MAE_baseline_zero": float(np.mean(np.abs(t))),
            "MAE_baseline_train_mean": float(np.mean(np.abs(t - a_train_mean))),
            "frac_true_isotropic(|A|<0.02)": float(np.mean(np.abs(t) < 0.02))}


def symmetrize(pred, iso):
    """Average the X and Y predictions on isotropic rows (uses no labels)."""
    out = pred.copy()
    if iso.any():
        out[iso] = out[iso].mean(axis=1, keepdims=True)
    return out


_iso_tr = iso_flags(cell_arr[train_idx])
_ytr = Y[train_idx]
_metal2 = np.isfinite(_ytr).all(axis=1) & (np.nan_to_num(_ytr).max(axis=1) > ZERO_TOL)


def _xy_agreement(sel):
    yy = _ytr[sel & _metal2]
    return float(np.mean(np.abs(yy[:, 0] - yy[:, 1]) <= 0.02 * yy.max(axis=1) + 1e-6)) if len(yy) else float("nan")


print(f"\nIsotropic lattices in train: {int(_iso_tr.sum())} | X≈Y (within 2%) among metals: "
      f"isotropic {_xy_agreement(_iso_tr):.3f} vs other {_xy_agreement(~_iso_tr):.3f}")

gbm_val = gbm_test = None
if RUN_GBM:
    print("\n" + "=" * 80 + "\nGRADIENT-BOOSTING ENSEMBLE BASELINE\n" + "=" * 80)
    X_gbm = raw                                    # the same 28 tabular descriptors as the GNN
    print(f"GBM inputs: {X_gbm.shape[1]} tabular descriptors")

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

    gbm_val = gbm_predict(fit_gbm(train_idx), val_idx)          # train-only -> honest validation
    refit_ids = np.concatenate([train_idx, val_idx]) if GBM_REFIT_TRAINVAL else train_idx
    gbm_test = gbm_predict(fit_gbm(refit_ids), test_idx)
    print(f"GBM ensemble fitted ({len(GBM_CONFIGS)} configs/axis); test model refit on "
          f"{'train+val' if GBM_REFIT_TRAINVAL else 'train'}.")

    def gbm_cv(n_folds=CV_FOLDS):
        """Formula-grouped K-fold CV of the GBM ensemble over every labelled material."""
        ids = np.arange(len(Y))
        maes = []
        for k, (tr_, te_) in enumerate(GroupKFold(n_splits=n_folds).split(ids, groups=GROUPS)):
            p = gbm_predict(fit_gbm(ids[tr_]), ids[te_])
            soft = p["prob"] * p["pos"]
            maes.append([float(np.mean(np.abs(p["y"][p["mask"][:, j], j] - soft[p["mask"][:, j], j])))
                         for j in range(2)])
            print(f"  CV fold {k + 1}/{n_folds}: MAE X {maes[-1][0]:.4f} Y {maes[-1][1]:.4f}")
        return np.array(maes)

    CV_RESULT = None
    if RUN_CV:
        print("\nGrouped K-fold CV of the GBM ensemble (same descriptors, no GNN):")
        _m = gbm_cv()
        CV_RESULT = {"mae_x_mean": float(_m[:, 0].mean()), "mae_x_std": float(_m[:, 0].std()),
                     "mae_y_mean": float(_m[:, 1].mean()), "mae_y_std": float(_m[:, 1].std()),
                     "folds": CV_FOLDS}
        print(f"  CV MAE X {CV_RESULT['mae_x_mean']:.4f} +/- {CV_RESULT['mae_x_std']:.4f} | "
              f"Y {CV_RESULT['mae_y_mean']:.4f} +/- {CV_RESULT['mae_y_std']:.4f}")

# ============================================================
# 13. BLEND SELECTION (validation only) + FINAL EVALUATION
# ============================================================


def blend_axis(res_a, res_b, w, j):
    if res_b is None or w >= 1.0:
        return res_a["prob"][:, j], res_a["pos_log"][:, j]
    prob = w * res_a["prob"][:, j] + (1 - w) * res_b["prob"][:, j]
    pos_log = w * res_a["pos_log"][:, j] + (1 - w) * res_b["pos_log"][:, j]
    return prob, pos_log


def to_prediction(prob, pos_log, mode):
    pos = np.expm1(pos_log)
    return prob * pos if mode == "soft" else (prob >= 0.5).astype(np.float32) * pos


def pick_blend(val_a, val_b):
    cfg = []
    weights = [1.0] if val_b is None else np.round(np.linspace(0, 1, 11), 2)
    for j in range(2):
        m = val_a["mask"][:, j]
        t = val_a["y"][m, j]
        best = None
        for w in weights:
            prob, pos_log = blend_axis(val_a, val_b, float(w), j)
            for mode in ("soft", "hard"):
                mae = float(np.mean(np.abs(t - to_prediction(prob, pos_log, mode)[m]))) \
                    if len(t) else float("inf")
                if best is None or mae < best["val_MAE"] - 1e-9:
                    best = {"w_gnn": float(w), "mode": mode, "val_MAE": mae}
        cfg.append(best)
    return cfg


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


blend_cfg = pick_blend(gnn_val, gbm_val)
iso_split = {"VALIDATION": iso_flags(cell_arr[val_idx]), "TEST": iso_flags(cell_arr[test_idx])}
_rv, _pv = apply_blend(gnn_val, gbm_val, blend_cfg)
_mae_plain = compute_metrics(_rv, _pv)["mean_MAE"]
_mae_sym = compute_metrics(_rv, symmetrize(_pv, iso_split["VALIDATION"]))["mean_MAE"]
sym_on = bool(iso_split["VALIDATION"].any() and _mae_sym < _mae_plain - 1e-6)
print(f"X/Y symmetry on isotropic lattices: val MAE {_mae_plain:.5f} -> {_mae_sym:.5f} "
      f"=> {'ENABLED' if sym_on else 'disabled'} ({int(iso_split['VALIDATION'].sum())} val rows affected)")
print("\nBlend chosen on VALIDATION only:")
for j, ax in enumerate("XY"):
    c = blend_cfg[j]
    print(f"  {ax}: GNN weight {c['w_gnn']:.1f} | gating '{c['mode']}' | val MAE {c['val_MAE']:.5f}")


def show(title, res, pred):
    m = compute_metrics(res, pred)
    print(f"  {title:<28s} mean MAE {m['mean_MAE']:.5f}")
    for ax in "XY":
        d = m[ax]
        print(f"      {ax}: N={d['N']} MAE={d['MAE']:.5f} RMSE={d['RMSE']:.5f} R2={d['R2']:.4f} | "
              f"Acc={d['Acc']:.4f} F1={d['F1']:.4f} | positive-only MAE={d['MAE_pos']:.5f} "
              f"R2={d['R2_pos']:.4f}")
    return m


summary = {"model_version": MODEL_VERSION, "seeds": SEEDS, "blend": blend_cfg, "xy_symmetry": sym_on}
for split, g_res, b_res in [("VALIDATION", gnn_val, gbm_val), ("TEST", gnn_test, gbm_test)]:
    print("\n" + "=" * 80 + f"\nFINAL {split}\n" + "=" * 80)
    soft_pred = g_res["prob"] * g_res["pos"]
    hard_pred = (g_res["prob"] >= 0.5) * g_res["pos"]
    s = {"gnn_soft": show("GNN ensemble (soft)", g_res, soft_pred),
         "gnn_hard": show("GNN ensemble (hard)", g_res, hard_pred)}
    if b_res is not None:
        s["gbm_soft"] = show("GBM baseline (soft)", b_res, b_res["prob"] * b_res["pos"])
    final_res, final_pred = apply_blend(g_res, b_res, blend_cfg)
    if sym_on:
        final_pred = symmetrize(final_pred, iso_split[split])
    s["final"] = show("FINAL (val-selected blend)", final_res, final_pred)
    summary[split.lower()] = s

with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, default=lambda o: None if (isinstance(o, float) and math.isnan(o)) else float(o))
print("\nSummary saved:", SUMMARY_JSON)

# ============================================================
# 14. SAVE PREDICTIONS
# ============================================================
test_final_res, test_final_pred = apply_blend(gnn_test, gbm_test, blend_cfg)
if sym_on:
    test_final_pred = symmetrize(test_final_pred, iso_split["TEST"])
_ytr_a = anisotropy(Y[train_idx, 0], Y[train_idx, 1])
aniso_rep = anisotropy_report(gnn_test["y"], test_final_pred,
                              float(np.nanmean(_ytr_a)) if np.isfinite(_ytr_a).any() else 0.0)
print("\nAnisotropy A = (x-y)/(x+y) on TEST (rows where both true axes are active):")
for k, v in aniso_rep.items():
    print(f"  {k}: {v:.5f}" if isinstance(v, float) else f"  {k}: {v}")
print("  -> compare MAE with the two baselines; if it barely beats 'zero', R2 is misleading.")
summary["test"]["anisotropy"] = aniso_rep
summary["split_mode"] = SPLIT_MODE
summary["gbm_cv"] = CV_RESULT if RUN_GBM else None
summary["run_info"] = {"python": __import__("sys").version.split()[0], "torch": torch.__version__,
                       "numpy": np.__version__, "pandas": pd.__version__,
                       "split_seed": SEED, "ensemble_seeds": SEEDS, "n_train": int(len(train_idx)),
                       "n_val": int(len(val_idx)), "n_test": int(len(test_idx))}
with open(SUMMARY_JSON, "w", encoding="utf-8") as f:
    json.dump(summary, f, indent=2, default=lambda o: None if (isinstance(o, float) and math.isnan(o)) else float(o))
rows = []
for i, uid in enumerate(gnn_test["uids"]):
    r = {UID_COL: uid}
    for j, ax in enumerate("XY"):
        ok = gnn_test["mask"][i, j]
        r[f"Actual Plasma {ax}"] = gnn_test["y"][i, j] if ok else np.nan
        r[f"Predicted Plasma {ax}"] = test_final_pred[i, j]
        r[f"Predicted Plasma {ax} (GNN soft)"] = gnn_test["prob"][i, j] * gnn_test["pos"][i, j]
        if gbm_test is not None:
            r[f"Predicted Plasma {ax} (GBM soft)"] = gbm_test["prob"][i, j] * gbm_test["pos"][i, j]
        r[f"Positive Magnitude {ax}"] = test_final_res["pos"][i, j]
        r[f"{ax} Active Probability"] = test_final_res["prob"][i, j]
    rows.append(r)
pd.DataFrame(rows).to_csv(PRED_CSV, index=False)
print("Predictions saved:", PRED_CSV)


# ============================================================
# 15. HYBRID SHAP ON THE PREDICTION VALUES (test set)
# ============================================================
import shap
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.decomposition import PCA

print("\n" + "=" * 80 + "\nHYBRID SHAP\n" + "=" * 80)
SHAP_DIR = ROOT / "shap_v2R_standalone"
SHAP_DIR.mkdir(parents=True, exist_ok=True)
N_BACKGROUND = 50                   # training materials used as SHAP background
TOP_BAR = 20                        # features shown in the bar plot (None = all 29)
TOP_SWARM = 15                      # rows in each beeswarm (the rest -> "Sum of N other features")
gnn = members[0].eval()
NAMES = FEATURE_COLS + ["Crystal structure"]
N_TAB = len(FEATURE_COLS)


@torch.no_grad()
def graph_features_all(model):
    """32 graph-embedding features of every material (the GNN's crystal-structure block)."""
    rows = []
    for d in DataLoader(graphs, batch_size=64, shuffle=False):
        d = d.to(DEVICE)
        x = model.element_embedding(d.z) + model.node_numeric_encoder(model.elem_table[d.z])
        for conv, norm in zip(model.convs, model.norms):
            x = x + norm(F.silu(conv(x, d.edge_index, d.edge_attr)))
        att = pyg_softmax(model.att_gate(x), d.batch, num_nodes=x.size(0))
        g = torch.cat([global_mean_pool(x, d.batch), global_max_pool(x, d.batch),
                       global_add_pool(x, d.batch) / 10.0, global_add_pool(att * x, d.batch)], dim=1)
        rows.append(model.graph_proj(g).cpu())
    return torch.cat(rows).numpy()


EMB_ALL = graph_features_all(gnn)
ISO_ALL = iso_flags(cell_arr)
gbm_final = fit_gbm(refit_ids)            # the same test-time GBM as the hybrid (train + val)


def scale_tab(raw_tab):
    """Same tabular preprocessing as section 7 (train statistics)."""
    x = np.where(np.isnan(raw_tab), medians, raw_tab)
    x[:, log_flags] = sign_log(x[:, log_flags])
    return np.clip((x - t_mean) / t_std, -CLIP_SCALED, CLIP_SCALED).astype(np.float32)


@torch.no_grad()
def hybrid_predict(Z):
    """Z = [28 raw descriptors | index of the material whose crystal structure is used] -> [N, 2]."""
    raw_tab = Z[:, :N_TAB].astype(np.float64)
    idx = Z[:, N_TAB].astype(int)
    # GNN branch
    h = gnn.fusion(torch.cat([torch.tensor(EMB_ALL[idx]).to(DEVICE),
                              gnn.tab_enc(torch.tensor(scale_tab(raw_tab)).to(DEVICE))], dim=1))
    g_prob = torch.sigmoid(torch.cat([gnn.classifier_x(h), gnn.classifier_y(h)], dim=1)).cpu().numpy()
    raw_pos = torch.cat([gnn.regressor_x(h), gnn.regressor_y(h)], dim=1)
    g_log = (8.0 * torch.tanh(F.softplus(raw_pos) / 8.0)).cpu().numpy()
    # GBM branch (v2-R: the 28 descriptors only)
    b_prob = np.zeros((len(Z), 2), dtype=np.float32)
    b_log = np.zeros((len(Z), 2), dtype=np.float32)
    for j, (clfs, regs, rate, mean_log) in enumerate(gbm_final):
        b_prob[:, j] = np.mean([c.predict_proba(raw_tab)[:, 1] for c in clfs], axis=0) if clfs else rate
        b_log[:, j] = np.mean([r.predict(raw_tab) for r in regs], axis=0) if regs else mean_log
    b_log = np.clip(b_log, 0.0, 8.0)
    # blend exactly as section 13
    pred = np.zeros((len(Z), 2), dtype=np.float32)
    for j in range(2):
        w = blend_cfg[j]["w_gnn"]
        pred[:, j] = to_prediction(w * g_prob[:, j] + (1 - w) * b_prob[:, j],
                                   w * g_log[:, j] + (1 - w) * b_log[:, j], blend_cfg[j]["mode"])
    if sym_on:
        pred = symmetrize(pred, ISO_ALL[idx])
    return pred


Z_test = np.concatenate([raw[test_idx], test_idx[:, None]], axis=1)
_diff = np.nanmax(np.abs(hybrid_predict(Z_test) - test_final_pred))
print(f"SHAP model reproduces the hybrid test predictions: max |diff| = {_diff:.2e}")
assert _diff < 1e-3, "hybrid_predict does not match the pipeline's predictions"

rng = np.random.default_rng(SEED)
bg_ids = rng.choice(train_idx, size=N_BACKGROUND, replace=False)
Z_bg = np.concatenate([raw[bg_ids], bg_ids[:, None]], axis=1)
explainer = shap.PermutationExplainer(hybrid_predict,
                                      shap.maskers.Independent(Z_bg, max_samples=N_BACKGROUND), seed=SEED)
t0 = time.time()
expl = explainer(Z_test, max_evals=4 * (N_TAB + 1) + 1, silent=True)
SV = np.asarray(expl.values)                                   # [N_test, 29, 2]
np.save(SHAP_DIR / "hybrid_shap_values.npy", SV)
for j, ax in enumerate("XY"):
    pd.DataFrame(SV[:, :, j], columns=NAMES, index=gnn_test["uids"]).to_csv(
        SHAP_DIR / f"hybrid_shap_values_{ax}.csv", index_label=UID_COL)
print(f"SHAP computed for {len(test_idx)} test materials in {time.time() - t0:.0f}s")

imp = pd.DataFrame({"omega_p_x": np.abs(SV[:, :, 0]).mean(0),
                    "omega_p_y": np.abs(SV[:, :, 1]).mean(0)}, index=NAMES)
imp = imp.loc[imp.mean(axis=1).sort_values(ascending=False).index]   # order: average of X and Y
imp.to_csv(SHAP_DIR / "hybrid_shap_importance.csv")
print("\nMean |SHAP| (eV Å^0.5):")
print(imp.round(4).to_string())

# ---------------- plot 1: grouped bars X / Y ----------------
top = imp if TOP_BAR is None else imp.head(TOP_BAR)
n = len(top)
yb = np.arange(n)[::-1]
hgt = 0.38
fig, ax = plt.subplots(figsize=(9, 0.38 * n + 1.5))
ax.barh(yb + hgt / 2, top["omega_p_x"], hgt, color="#1f77b4", label=r"$\omega_p^{x}$")
ax.barh(yb - hgt / 2, top["omega_p_y"], hgt, color="#ff7f0e", label=r"$\omega_p^{y}$")
ax.set_yticks(yb)
ax.set_yticklabels(top.index, fontsize=10)
ax.set_ylim(-0.6, n - 0.4)
ax.set_xlabel(r"mean |SHAP value| (eV Å$^{1/2}$)")
ax.set_title("Hybrid model (CH-GNN-96 v2-R): X and Y")
ax.spines[["top", "right"]].set_visible(False)
ax.legend(frameon=False, loc="lower right")
plt.tight_layout()
plt.savefig(SHAP_DIR / "hybrid_shap_bar_XY.png", dpi=600, bbox_inches="tight")
plt.show()

# ---------------- plots 2-3: beeswarms (X, Y) ----------------
# Dot colour = the material's raw descriptor value (5-95 % range, grey = missing).
# "Crystal structure" has no single value: coloured by PC1 of its 32 graph-embedding features,
# oriented so that High goes with a larger crystal-structure SHAP value.
_emb = EMB_ALL[test_idx]
pc1 = PCA(n_components=1, random_state=SEED).fit_transform(
    (_emb - _emb.mean(0)) / (_emb.std(0) + 1e-12))[:, 0]
if np.corrcoef(pc1, SV[:, -1, 0] + SV[:, -1, 1])[0, 1] < 0:
    pc1 = -pc1
COLOR_VALS = np.concatenate([raw[test_idx], pc1[:, None]], axis=1)
pd.DataFrame(COLOR_VALS, columns=NAMES, index=gnn_test["uids"]).to_csv(
    SHAP_DIR / "hybrid_shap_color_values.csv", index_label=UID_COL)   # beeswarm dot colours
DOT_CMAP = LinearSegmentedColormap.from_list("blue_pink", ["#1e88e5", "#8e44ad", "#ff0052"])


def beeswarm(s, order_imp, title, fname):
    order = np.argsort(order_imp)[::-1]
    shown, rest = order[:TOP_SWARM], order[TOP_SWARM:]
    rows = [(NAMES[k], s[:, k], COLOR_VALS[:, k]) for k in shown]
    if len(rest):
        rows.append((f"Sum of {len(rest)} other features", s[:, rest].sum(axis=1), None))
    fig, ax = plt.subplots(figsize=(9.5, 0.45 * len(rows) + 1.6))
    for r_, (_, x, c) in enumerate(rows):
        y0 = len(rows) - 1 - r_
        bins = np.digitize(x, np.linspace(x.min(), x.max() + 1e-9, 60))
        jit = np.zeros_like(x)
        for b_ in np.unique(bins):                       # spread dots where they are dense
            m = np.where(bins == b_)[0]
            jit[m] = (np.arange(len(m)) - (len(m) - 1) / 2) / len(m) * min(0.8, 0.04 * len(m))
        col = np.tile([0.55, 0.55, 0.55, 1.0], (len(x), 1))
        if c is not None and np.isfinite(c).any():
            ok = np.isfinite(c)
            lo, hi = np.nanpercentile(c, [5, 95])
            col[ok] = DOT_CMAP(np.clip((c[ok] - lo) / (hi - lo + 1e-12), 0, 1))
        ax.scatter(x, y0 + jit, c=col, s=9, alpha=0.85, linewidths=0, rasterized=True)
    ax.axvline(0, color="#999999", lw=0.8)
    ax.set_yticks(np.arange(len(rows))[::-1])
    ax.set_yticklabels([r[0] for r in rows], fontsize=10)
    ax.set_ylim(-0.7, len(rows) - 0.3)
    ax.set_xlabel(r"SHAP value (impact on predicted $\omega_p$, eV Å$^{1/2}$)")
    ax.set_title(title)
    ax.spines[["top", "right"]].set_visible(False)
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=DOT_CMAP), ax=ax, fraction=0.035, pad=0.02, ticks=[0, 1])
    cb.ax.set_yticklabels(["Low", "High"])
    cb.set_label("Feature value  (Crystal structure: graph-embedding PC1)")
    plt.tight_layout()
    plt.savefig(SHAP_DIR / fname, dpi=600, bbox_inches="tight")
    plt.show()


imp_x, imp_y = np.abs(SV[:, :, 0]).mean(0), np.abs(SV[:, :, 1]).mean(0)
beeswarm(SV[:, :, 0], imp_x, r"Hybrid SHAP beeswarm ($\omega_p^{x}$)", "hybrid_shap_beeswarm_omega_p_x.png")
beeswarm(SV[:, :, 1], imp_y, r"Hybrid SHAP beeswarm ($\omega_p^{y}$)", "hybrid_shap_beeswarm_omega_p_y.png")
print("SHAP outputs saved to:", SHAP_DIR)
