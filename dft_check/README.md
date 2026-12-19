# DFT check of one ML-predicted candidate: HfSi2As4 (C2DB UID 1HfSi2As4-1)

## Result

| Quantity | ML (CH-GNN-96 v2-R, seed 44) | DFT (GPAW PBE, this run) | ML − DFT |
|---|---|---|---|
| ω_P,x [eV Å^0.5] | 8.000 | 7.555 | +0.445 (+5.9 %) |
| ω_P,y [eV Å^0.5] | 8.000 | 7.555 | +0.445 (+5.9 %) |

* The deviation (0.45 eV Å^0.5) is under half the model's 5-fold CV MAE
  (0.92 ± 0.02 for x, 1.00 ± 0.06 for y; `cv5_v2r/cv5_table.csv`).
* DFT confirms the material is metallic (non-zero Drude weight) and isotropic in-plane
  (the computed tensor is diagonal with xx = yy, as the trigonal P-3m1 symmetry requires),
  matching the model's metal classification (p_active 0.985) and its X = Y output.
* 3D Drude plasma frequency: 1.835 eV (in-plane, for the 33.92 Å cell).
  Out-of-plane component is ~0 as expected for a 2D sheet.
* Fermi level (24×24 SCF): −0.488 eV. Wall time: 17 min on 4 CPU cores.

## Why this material
Top-7 application candidate in `screening/table_apptop_7apps_MLonly_v2R.tex`,
non-magnetic and metallic in C2DB (PBE gap 0), 7 atoms, no labelled plasma frequency
in C2DB, and none of its MA2Z4 relatives (MoSi2N4 family) has a label either, so this
is a genuine out-of-label test.

## Method (C2DB / ASR 0.4.1 recipe, `c2db_plasmafrequency.py`)
1. Structure: the C2DB CIF (from your upload). The CIF carries ~0.01 Å noise that drops
   it to P1; it was re-symmetrised with spglib (tol 0.03 Å, max atom shift 0.009 Å) to
   P-3m1, and the origin moved onto Hf so GPAW uses all 12 point operations.
2. Ground state: GPAW 26.11, PW 800 eV, PBE, Γ-centred 24×24 k-mesh (density 12 Å⁻¹),
   Fermi–Dirac 0.05 eV, spin-paired (C2DB lists it as non-magnetic).
3. Non-SCF on Γ-centred 42×42 mesh (density 20 Å⁻¹ rounded up to a multiple of 6, as ASR).
4. Drude tensor: `gpaw.response` DielectricFunction, tetrahedron integration, 2D truncation,
   ecut 1 eV. ω_P,2D = sqrt(ω_P,3D² · L/2) in eV Å^0.5, x/y = ascending eigenvalues of
   the in-plane 2×2 tensor (exactly as `asr.plasmafrequency`).

Deviations from ASR, and why they should not move the number:
* 40 bands in the non-SCF step instead of 2 × n_valence = 80. The intraband term only
  involves bands crossing E_F (20 bands are occupied); the top 4 bands were not converged.
* Newer GPAW (26.11) than C2DB used; T = 0 Fermi level recomputed on the dense mesh.
* No k-point convergence test beyond the C2DB setting (the point is to match C2DB's protocol).

## Note for the paper
C2DB's `plasmafrequency_x/y` are the sorted eigenvalues of the in-plane tensor, not the
xx/yy Cartesian components, so "x" ≤ "y" always in C2DB. This matters for the anisotropy
A = (Px − Py)/(Px + Py): its sign is fixed by construction (A ≤ 0).

## Rerun / more materials on HPC
    conda create -n gpaw -c conda-forge gpaw spglib   # or your site's GPAW module
    mpiexec -n 32 gpaw python -- c2db_plasmafrequency.py 1VSi2N4-1.cif --tag VSi2N4
    # magnetic entries: add --spinpol ; ASR band count: omit --nbands
Output: `<tag>_plasma.json`. Launch through `gpaw python --` (or `srun gpaw python -- ...`);
plain `python` under mpiexec fails with GPAW ≥ 25.

## Files
* `c2db_plasmafrequency.py` — the script that produced the numbers
* `HfSi2As4_plasma.json` — tensor and ω_P,x/y
* `HfSi2As4_gs.txt`, `HfSi2As4_es_plasma.txt`, `HfSi2As4_df.txt`, `HfSi2As4_run.log` — GPAW logs
* `HfSi2As4_structure.json` — the symmetrised structure used
* `paper_dft_check_v2R.tex` — paragraph + table for the manuscript

## Calibration on a labelled material: NbSe2 (C2DB 1NbSe2-1), run 2026-12-19

| | C2DB label | DFT (same script, 20 bands) | ML (test-set prediction file) |
|---|---|---|---|
| ω_P,x = ω_P,y [eV Å^0.5] | 5.411 | 5.415 | 5.555 |

The script reproduces the C2DB value to 0.004 eV Å^0.5 (0.07 %), so the recipe matches C2DB.
ML values for NbSe2 are from the uploaded test-prediction CSV (Actual/Predicted Plasma X), not recomputed.

VSi2N4 was started and then stopped at the user's request (group validation first); no result.

## Table III campaign (2026-12-19) — live results in `dft_vs_ml.md` / `dft_vs_ml.csv`
* Hf4Cl2C3: DFT 8.953 / 8.953 vs ML 8.438 / 8.438 (ML − DFT = −0.52, −5.8 %).
* VSi2N4 (non-magnetic, as C2DB): DFT 4.770 / 4.770 vs ML 8.403 / 8.403 (+3.63, +76 %).
  k-check: 36×36 mesh gives 4.749 vs 4.770 at 54×54 (0.4 %), so converged.
  Literature reports VSi2N4 ferromagnetic; a spin-polarised run is queued (`VSi2N4_spin`).
* HfSi2As4 structure is P-3m1 (centrosymmetric, T-type), not the H (P-6m2) phase.
* x and y are both computed for every material (C2DB convention: x = smaller, y = larger
  eigenvalue); for the trigonal/hexagonal ones symmetry forces x = y.
* Remaining heavy runs: `run_remaining_hpc.sh` (Slurm array) for HPC; refresh the table with
  `python update_table.py <v2R prediction CSV> <C2DB index CSV>`.

## Stopped 2026-12-19 11:15 UTC at the user's request
NiTa2S6 was stopped during its ground state (no result). Not run: NiTa2S6, NiNb2S6, the three
Sr oxyhalides, Na4O8 and spin-polarised VSi2N4; `run_remaining_hpc.sh` covers them (add the
NiTa2S6 line). `paper_dft_check_v2R.tex` now holds all finished checks; the earlier
HfSi2As4-only version is kept as `paper_dft_check_v2R_HfSi2As4only.tex`.

## Magnetic check (2026-12-19): Sr4Mn2Cl2O6 (C2DB 2ClMnSr2O3-1), spin-polarised
DFT 3.388 / 3.388 vs ML 5.934 / 5.934 eV Å^0.5 (+2.55, +75 %). Ferromagnetic, 8.0 μB/cell.
Settings reduced to fit 15 GB: ecut 600 eV (C2DB 800), non-SCF mesh 24×24 (C2DB 36×36);
ground-state mesh as C2DB. Na4O8 not run: P2_1/c with no symmorphic operations → ~27 GB.
Wall time 97 min on 4 cores.
