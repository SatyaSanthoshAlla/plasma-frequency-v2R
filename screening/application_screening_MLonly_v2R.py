# ============================================================
# APPLICATION SCREENING (Section II-D / Table III) -- ML-predicted materials only
# Inputs : plasma_predictions_unlabelled_chgnn96_v2r_seed44.csv  (hybrid v2-R predictions)
#          index.csv                                             (C2DB: stability, heat of formation, E_hull)
# Outputs: screening_pool_MLonly_v2R.csv           (all materials passing the filters)
#          application_rankings_7apps_MLonly_v2R.csv (ranked candidates per application)
#          table_apptop_7apps_MLonly_v2R.tex         (top-3 LaTeX table)
# Expected: 222 screened, 187 in at least one application.
# Run: python application_screening_MLonly_v2R.py <predictions.csv> <index.csv> [output_dir]
# ============================================================
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

PRED_CSV = Path(sys.argv[1] if len(sys.argv) > 1 else "plasma_predictions_unlabelled_chgnn96_v2r_seed44.csv")
INDEX_CSV = Path(sys.argv[2] if len(sys.argv) > 2 else "index.csv")
OUT_DIR = Path(sys.argv[3] if len(sys.argv) > 3 else ".")
OUT_DIR.mkdir(parents=True, exist_ok=True)

# ---- settings ----
P_MIN = 0.8                   # p_active threshold, both axes
EHULL_MAX = 0.2               # eV/atom
EPS = 1.0                     # (eps1 + eps2) / 2 ; 1 = suspended sheet
W_MIN, W_MAX = 100.0, 1.0e5   # realisable widths in Angstrom (10 nm .. 10 um)
A_ISO = 0.1                   # |A| < A_ISO for the window applications
A_ANI, WP_ANI_MIN = 0.2, 1.0  # anisotropic row: |A| >= 0.2 and both axes >= 1 eV A^0.5

# photon-energy windows [E_min, E_max] in eV, and the table text
APPS = {
    "Photodetectors":      (0.496, 1.240, "1.0--2.5 $\\mu$m (0.50--1.24 eV): near/short-wave IR detection."),
    "Infrared biosensing": (0.124, 0.413, "3--10 $\\mu$m (0.12--0.41 eV): molecular vibrational fingerprints (SEIRA)."),
    "SPR sensors":         (1.378, 2.066, "600--900 nm (1.38--2.07 eV): refractive-index sensing. Marginal: needs $W$ close to 10 nm."),
    "Modulators":          (0.800, 0.946, "1.31--1.55 $\\mu$m (0.80--0.95 eV): telecom electro-optic modulation."),
    "THz metamaterials":   (0.00414, 0.0414, "1--10 THz (4.1--41 meV): THz filters, absorbers and modulators."),
    "Light harvesting":    (1.653, 3.100, "400--750 nm (1.65--3.10 eV): solar visible."),
}
AN = "In-plane anisotropic"
AN_TEXT = "$|A|\\geq0.2$, both axes $\\geq1$~\\wunit: polarization-resolved detection, directional plasmons. Drude response only, so not hyperbolic."
ORDER = ["Photodetectors", "Infrared biosensing", "SPR sensors", "Modulators", "THz metamaterials", AN, "Light harvesting"]

# ---- load and join ----
UID = "C2DB UID"
pred = pd.read_csv(PRED_CSV)
idx = pd.read_csv(INDEX_CSV, low_memory=False)
pred[UID] = pred[UID].astype(str).str.strip()
idx[UID] = idx[UID].astype(str).str.strip()
idx = idx[idx[UID].ne("nan")].drop_duplicates(subset=UID)
for c in ["Energy above hull [eV/atom]", "Heat of formation [eV/atom]"]:
    idx[c] = pd.to_numeric(idx[c], errors="coerce")
d = pred.merge(idx[[UID, "Dynamically stable", "Heat of formation [eV/atom]", "Energy above hull [eV/atom]"]],
               on=UID, how="left")
d["Px"] = pd.to_numeric(d["Predicted Px [eV Å0.5]"], errors="coerce")
d["Py"] = pd.to_numeric(d["Predicted Py [eV Å0.5]"], errors="coerce")
d["Ehull"] = d["Energy above hull [eV/atom]"]
d["Hf"] = d["Heat of formation [eV/atom]"]
d["absA"] = (d.Px - d.Py).abs() / (d.Px + d.Py)
yes = lambda s: s.astype(str).str.strip().str.lower()

# ---- filters (Section II-D) ----
steps = [("all predicted", pd.Series(True, index=d.index))]
m = yes(d["Dynamically stable"]).eq("yes");                               steps.append(("dynamically stable", m))
m = m & (d.Px > 0) & (d.Py > 0);                                          steps.append(("+ Px > 0 and Py > 0", m))
m = m & (d.Hf <= 0);                                                      steps.append(("+ heat of formation <= 0", m))
m = m & (d["p_active X"] > P_MIN) & (d["p_active Y"] > P_MIN);            steps.append((f"+ p_active > {P_MIN} (x and y)", m))
m = m & yes(d["Band gap (PBE) available"]).isin(["true", "1", "1.0"]);    steps.append(("+ PBE band gap available", m))
m = m & (d.Ehull <= EHULL_MAX);                                           steps.append((f"+ E_hull <= {EHULL_MAX}", m))
for name, s in steps:
    print(f"{name:<32s}{int(s.sum()):>6,d}")
pool = d[m].copy()
pool.to_csv(OUT_DIR / "screening_pool_MLonly_v2R.csv", index=False)
lo = pool[["Px", "Py"]].min(axis=1)
hi = pool[["Px", "Py"]].max(axis=1)

# ---- windows via Eqs. (11)-(12) and ranking ----
rows = []
for app, (e0, e1, _) in APPS.items():
    wp_lo, wp_hi = e0 * np.sqrt(W_MIN * EPS / np.pi), e1 * np.sqrt(W_MAX * EPS / np.pi)
    c = pool[(lo >= wp_lo) & (hi <= wp_hi) & (pool.absA < A_ISO)].copy()
    w = 0.5 * (c.Px + c.Py)
    c["W_min in window [nm]"] = np.maximum(np.pi / EPS * (w / e1) ** 2, W_MIN) / 10
    c["W_max in window [nm]"] = np.minimum(np.pi / EPS * (w / e0) ** 2, W_MAX) / 10
    c = c.sort_values(["Ehull", "absA", "Hf"])                       # lowest E_hull, then |A|, then H_f
    c.insert(0, "Rank", np.arange(1, len(c) + 1)); c.insert(0, "Application", app)
    rows.append(c)
c = pool[(pool.absA >= A_ANI) & (lo >= WP_ANI_MIN)].copy()
c = c.assign(_negA=-c.absA).sort_values(["Ehull", "_negA", "Hf"]).drop(columns="_negA")  # highest |A|
c["W_min in window [nm]"] = np.nan; c["W_max in window [nm]"] = np.nan
c.insert(0, "Rank", np.arange(1, len(c) + 1)); c.insert(0, "Application", AN)
rows.append(c)

r = pd.concat(rows)
r["Application"] = pd.Categorical(r["Application"], ORDER)
r = r.sort_values(["Application", "Rank"])
out = r[["Application", "Rank", UID, "Formula", "Ehull", "Hf", "Px", "Py", "absA", "p_active X", "p_active Y",
         "W_min in window [nm]", "W_max in window [nm]"]].rename(columns={
    "Ehull": "E_hull [eV/atom]", "Hf": "Heat of formation [eV/atom]",
    "Px": "Px [eV Å0.5]", "Py": "Py [eV Å0.5]", "absA": "|A|"})
out.to_csv(OUT_DIR / "application_rankings_7apps_MLonly_v2R.csv", index=False)

counts = out.groupby("Application", observed=False).size()
print("\ncandidates per application:"); print(counts.to_string())
print(f"\nscreened: {len(pool)} | in at least one application: {out[UID].nunique()}")

# ---- LaTeX top-3 table ----
tex = lambda f: re.sub(r"(\d+)", r"$_{\1}$", str(f))
fw = lambda x: f"{x:.3g}" if x < 1000 else f"{x / 1000:.3g}\\,k"
text = {k: v[2] for k, v in APPS.items()}; text[AN] = AN_TEXT
L = []
for app in ORDER:
    t = out[out.Application == app].head(3); n = int(counts[app]); k = len(t)
    if k == 0:
        need = APPS[app][0] * np.sqrt(W_MIN * EPS / np.pi)
        L.append(f"{app} & -- & -- & -- & -- & -- & -- & {text[app]} No predicted candidate: both axes would need "
                 f"$\\hbar\\wP\\geq{need:.1f}$~\\wunit\\ at $W=10$ nm. \\\\")
    for i, (_, x) in enumerate(t.iterrows()):
        W = "--" if app == AN else f"{fw(x['W_min in window [nm]'])}--{fw(x['W_max in window [nm]'])}"
        first = f"\\multirow{{{k}}}{{2.3cm}}{{{app}}}" if i == 0 else ""
        why = f"\\multirow{{{k}}}{{5.0cm}}{{{text[app]} {n} candidates.}}" if i == 0 else ""
        L.append(f"{first} & {tex(x.Formula)} & {x['E_hull [eV/atom]']:.3f} & {x['Px [eV Å0.5]']:.2f} & "
                 f"{x['Py [eV Å0.5]']:.2f} & {x['|A|']:.3f} & {W} & {why} \\\\")
    L.append("\\midrule")
L[-1] = "\\bottomrule"
table = rf"""\begin{{table*}}[!t]
\centering
\caption{{Top three monolayer candidates (fewer where fewer qualify) for each of the seven plasmonic applications among the {len(pool)} screened monolayers,
using the hybrid-model predictions for materials without DFT plasma frequencies in C2DB.
A material qualifies when both $\hbar\wPx$ and $\hbar\wPy$ lie in the range obtained from Eq.~\eqref{{eq:wp_window}}
for the application's photon-energy window, with $\bar{{\varepsilon}}=1$, $10~\mathrm{{nm}}\leq W\leq10~\mu\mathrm{{m}}$ and $|A|<0.1$
(anisotropic row: $|A|\geq0.2$). Candidates are ranked by lowest $E_{{\mathrm{{hull}}}}$, then $|A|$ (highest for the anisotropic row),
then lowest heat of formation. $W$ is the range of resonator widths (nm; k = $10^3$) that places the
resonance inside the window. All candidates lie within $E_{{\mathrm{{hull}}}}\leq0.2$~eV/atom.}}
\label{{tab:apptop}}
\footnotesize
\setlength{{\tabcolsep}}{{3.5pt}}
\renewcommand{{\arraystretch}}{{1.15}}
\begin{{tabular}}{{p{{2.3cm}} l c c c c c p{{5.0cm}}}}
\toprule
Application & Monolayer & $E_\mathrm{{hull}}$ (eV/atom) & $\hbar\wPx$ (\wunit) & $\hbar\wPy$ (\wunit) & $|A|$ & $W$ (nm) & Window and use \\
\midrule
"""
(OUT_DIR / "table_apptop_7apps_MLonly_v2R.tex").write_text(table + "\n".join(L) + "\n\\end{tabular}\n\\end{table*}\n")
print(f"\nwritten to {OUT_DIR.resolve()}")
