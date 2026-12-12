#!/bin/bash
#SBATCH --partition=debug
#SBATCH --account=scrowel3_lab
#SBATCH --job-name=jrcwater
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=1:00:00
#SBATCH --output=slurm_out/jrcwater_%A_%a.out
# JRC Global Surface Water aggregated to 0.005 deg: task 0 = occurrence, tasks 1-12 = monthly recurrence (month = task)
#   sbatch --array=0-12%2 scripts/clouds/submit_jrc_water.sbatch
set -euo pipefail
cd /scratch/scrowel3_lab/geocarb_simulator
TMP=${TMPDIR:-/tmp}/jrc_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}; mkdir -p "$TMP"; trap 'rm -rf "$TMP"' EXIT
if [ "$SLURM_ARRAY_TASK_ID" = 0 ]; then L="--layer occurrence"; else L="--layer recurrence --month $SLURM_ARRAY_TASK_ID"; fi
/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python -u scripts/clouds/jrc_water.py $L --workers 8 --tmp "$TMP"
