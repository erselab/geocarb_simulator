#!/bin/bash
#SBATCH --partition=atmos
#SBATCH --account=ltmurray_lab
#SBATCH --job-name=gchourly
#SBATCH --nodes=1
#SBATCH --cpus-per-task=12
#SBATCH --mem=120G
#SBATCH --time=2:00:00
#SBATCH --output=slurm_out/gchourly_%A_%a.out
# Hourly P(clear) maps (ABI-only, + band-2 texture, + texture + MERRA-2 models) on the 0.05 deg GeoCarb grid, one day
# per task (geocarb_hourly_grid.py). Days whose output exists are skipped.
#   DATES="2022-01-10 ..." [OUT=dir EXTRA_ARGS="--models ..."] sbatch --array=0-86%4 scripts/clouds/submit_geocarb_hourly.sbatch
set -euo pipefail
cd /scratch/scrowel3_lab/geocarb_simulator
read -ra D <<< "${DATES}"
DATE=${D[$SLURM_ARRAY_TASK_ID]}
OUT=${OUT:-results/clouds/geocarb_hourly}
[ -f $OUT/hourly_${DATE}.nc ] && { echo "skip $DATE"; exit 0; }
TMP=${TMPDIR:-/tmp}/gchourly_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}; mkdir -p "$TMP"; trap 'rm -rf "$TMP"' EXIT
echo "$DATE on $(hostname)"
/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python -u scripts/clouds/geocarb_hourly_grid.py \
    --date "$DATE" --workers "$SLURM_CPUS_PER_TASK" --tmp "$TMP" --out-dir "$OUT" ${EXTRA_ARGS:-}
