#!/bin/bash
#SBATCH --partition=atmos
#SBATCH --account=ltmurray_lab
#SBATCH --job-name=gcsnr
#SBATCH --nodes=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=96G
#SBATCH --time=1:00:00
#SBATCH --output=slurm_out/gcsnr_%A_%a.out
# GeoCarb-footprint (85 W view) clear probability + per-band SNR on a 0.05 deg grid at every ABI scan, one day per task (Earthdata login for MERRA-2):
#   DATES="2022-01-10 ..." sbatch --array=0-27%4 scripts/clouds/submit_geocarb_snr.sbatch
set -euo pipefail
cd /scratch/scrowel3_lab/geocarb_simulator
read -ra D <<< "${DATES}"
DATE=${D[$SLURM_ARRAY_TASK_ID]}
TMP=${TMPDIR:-/tmp}/gcsnr_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}; mkdir -p "$TMP"; trap 'rm -rf "$TMP"' EXIT
echo "$DATE on $(hostname)"
/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python -u scripts/clouds/geocarb_clear_snr_grid.py \
    --date "$DATE" --workers "$SLURM_CPUS_PER_TASK" --tmp "$TMP" ${EXTRA_ARGS:-}
