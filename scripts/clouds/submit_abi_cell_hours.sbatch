#!/bin/bash
#SBATCH --partition=atmos
#SBATCH --account=ltmurray_lab
#SBATCH --job-name=cellhrs
#SBATCH --nodes=1
#SBATCH --cpus-per-task=6
#SBATCH --mem=64G
#SBATCH --time=6:00:00
#SBATCH --output=slurm_out/cellhrs_%A_%a.out
# Hourly model + raw-ABI clear fractions over whole 1 deg cells (abi_cell_hours.py), one month per task;
# task 0 = FIRST (default 2022-01). Months whose output exists are skipped.
#   sbatch --array=0-11%4 scripts/clouds/submit_abi_cell_hours.sbatch
# Other cells: OUT_DIR=results/clouds/cell_hours_atlantic EXTRA_ARGS="--cells-csv results/clouds/csplus/atlantic_forest_cells.csv"
set -euo pipefail
cd /scratch/scrowel3_lab/geocarb_simulator
FIRST=${FIRST:-2022-01}
MONTH=$(date -d "${FIRST}-01 +${SLURM_ARRAY_TASK_ID} month" +%Y-%m)
OUT_DIR=${OUT_DIR:-results/clouds/cell_hours}
[ -f ${OUT_DIR}/abi_cell_hours_${MONTH}.nc ] && { echo "skip $MONTH"; exit 0; }
TMP=${TMPDIR:-/tmp}/cellhrs_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}; mkdir -p "$TMP"; trap 'rm -rf "$TMP"' EXIT
echo "$MONTH on $(hostname)"
/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python -u scripts/clouds/abi_cell_hours.py \
    --month "$MONTH" --out-dir "$OUT_DIR" --workers 5 --tmp "$TMP" ${EXTRA_ARGS:-}
