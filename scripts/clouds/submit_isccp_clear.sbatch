#!/bin/bash
#SBATCH --partition=atmos2
#SBATCH --account=ltmurray_lab
#SBATCH --job-name=isccpclear
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
#SBATCH --time=8:00:00
#SBATCH --output=slurm_out/isccpclear_%A_%a.out
# ISCCP-H HXG pixel clear-sky statistics, one month-of-year (all YEARS) per array task:
#   sbatch --array=0-3%4 scripts/clouds/submit_isccp_clear.sbatch        # MONTHS="1 4 7 10", YEARS=2007-2016
set -euo pipefail
cd /scratch/scrowel3_lab/geocarb_simulator
read -ra M <<< "${MONTHS:-1 4 7 10}"
MONTH=${M[$SLURM_ARRAY_TASK_ID]}
TMP=${TMPDIR:-/tmp}/isccpclear_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}; mkdir -p "$TMP"; trap 'rm -rf "$TMP"' EXIT
echo "month $MONTH years ${YEARS:-2007-2016} on $(hostname)"
/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python -u scripts/clouds/isccp_clear_pixels.py \
    --month "$MONTH" --years "${YEARS:-2007-2016}" --workers "$SLURM_CPUS_PER_TASK" --tmp "$TMP" --out-dir results/clouds ${EXTRA_ARGS:-}
