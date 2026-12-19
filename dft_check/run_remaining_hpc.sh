#!/bin/bash
# Slurm array job: C2DB-style DFT plasma frequency for the remaining Table III materials.
# Edit the #SBATCH lines and the module/conda lines for your cluster, then:
#     sbatch run_remaining_hpc.sh
# Needs in this folder: c2db_plasmafrequency.py and the C2DB CIFs listed below
# (from C2DB_ROOT/cif, e.g. cp $C2DB_ROOT/cif/1NiNb2S6-1.cif .).
#SBATCH --job-name=c2db_wp
#SBATCH --array=0-5
#SBATCH --nodes=1
#SBATCH --ntasks=32
#SBATCH --cpus-per-task=1
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --output=wp_%A_%a.out

# --- environment (pick one) -------------------------------------------------
# module load GPAW            # site module (GPAW >= 24 recommended)
# source activate gpaw        # or: conda create -n gpaw -c conda-forge gpaw spglib
export OMP_NUM_THREADS=1

# --- materials: UID  tag  extra flags ---------------------------------------
JOBS=(
  "1NiNb2S6-1    NiNb2S6"
  "2ClMnSr2O3-1  Sr4Mn2Cl2O6  --spinpol"
  "2BrNiSr2O3-1  Sr4Ni2Br2O6  --spinpol"
  "2BrMnSr2O3-1  Sr4Mn2Br2O6  --spinpol"
  "4NaO2-1       Na4O8        --spinpol"
  "1VSi2N4-1     VSi2N4_spin  --spinpol"
)
read UID TAG FLAGS <<< "${JOBS[$SLURM_ARRAY_TASK_ID]}"
# NiTa2S6 was not finished in the Claude container: add "1NiTa2S6-1 NiTa2S6" and set --array=0-6.

mkdir -p "run_$TAG" && cd "run_$TAG"
cp ../c2db_plasmafrequency.py ../"$UID".cif .
srun gpaw python -- c2db_plasmafrequency.py "$UID".cif --tag "$TAG" \
     --extra-bands 20 $FLAGS
rm -f "${TAG}_es_plasma.gpw"      # 1-10 GB wavefunction file, not needed after
# Result: run_$TAG/${TAG}_plasma.json  (plasmafrequency_x / _y in eV Å^0.5)
# Copy the *_plasma.json files back into plasma/dft_check/ and run
#     python update_table.py <v2R prediction CSV> <C2DB index CSV>
# to refresh dft_vs_ml.csv / .md.
