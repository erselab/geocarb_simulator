#!/bin/bash
#SBATCH --partition=atmos2
#SBATCH --account=ltmurray_lab
#SBATCH --job-name=mcd43
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=3:00:00
#SBATCH --output=slurm_out/mcd43_%j.out
# MODIS MCD43C3 band 2/6/7 albedo over the Americas, every 8 days Dec 2021 - Nov 2022 (Earthdata login in ~/.netrc)
set -euo pipefail
cd /scratch/scrowel3_lab/geocarb_simulator
TMP=${TMPDIR:-/tmp}/mcd43_${SLURM_JOB_ID}; mkdir -p "$TMP"; trap 'rm -rf "$TMP"' EXIT
/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python -u scripts/clouds/modis_albedo.py --threads 4 --tmp "$TMP" ${EXTRA_ARGS:-}
