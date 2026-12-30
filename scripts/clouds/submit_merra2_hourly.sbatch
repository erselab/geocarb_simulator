#!/bin/bash
#SBATCH --partition=carbon
#SBATCH --account=scrowel3_lab
#SBATCH --job-name=m2hourly
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=12:00:00
#SBATCH --output=slurm_out/m2hourly_%j.out
# Hourly MERRA-2 aerosol/cloud/met subsets for all window-model training days plus the GeoCarb grid days.
# DAYS=results/clouds/record_days_2022_2025.txt fills the 4-year hourly record (existing days are skipped).
set -euo pipefail
cd /scratch/scrowel3_lab/geocarb_simulator
/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python -u scripts/clouds/merra2_hourly.py \
    --days ${DAYS:-results/clouds/training_days.txt} --threads 6 --tmp "${TMPDIR:-/tmp}" --extra ${EXTRA_DATES:-}
