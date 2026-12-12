#!/bin/bash
#SBATCH --partition=atmos
#SBATCH --account=ltmurray_lab
#SBATCH --job-name=jrcadd
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=96G
#SBATCH --time=8:00:00
#SBATCH --output=slurm_out/jrcadd_%j.out
# Add JRC open-water fractions to the OCO-3 matchup windows (all shapes) and the GeoCarb footprint files (2022, 2026).
# Runs last in the chain (it rewrites files that the training, sampling and sigma steps read or write):
#   sbatch --dependency=afterany:<sigma job> scripts/clouds/submit_add_jrc_water.sbatch
set -euo pipefail
cd /scratch/scrowel3_lab/geocarb_simulator
/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python -u scripts/clouds/add_jrc_water.py
