#!/bin/bash
#SBATCH --partition=atmos
#SBATCH --account=ltmurray_lab
#SBATCH --job-name=abimatch
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=3:00:00
#SBATCH --output=slurm_out/abimatch_%A_%a.out
# Coincident ABI clear-sky-mask features for OCO-3 3x4 windows, one month per array task:
#   sbatch --array=0-11%4 scripts/clouds/submit_abi_matchups.sbatch
set -euo pipefail
cd /scratch/scrowel3_lab/geocarb_simulator
read -ra M <<< "${MONTHS:-2021-12 2022-01 2022-02 2022-03 2022-04 2022-05 2022-06 2022-07 2022-08 2022-09 2022-10 2022-11}"
MONTH=${M[$SLURM_ARRAY_TASK_ID]}
TMP=${TMPDIR:-/tmp}/abimatch_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}; mkdir -p "$TMP"; trap 'rm -rf "$TMP"' EXIT
echo "$MONTH on $(hostname)"
/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python -u scripts/clouds/oco3_abi_matchups.py \
    --month "$MONTH" --threads 6 --tmp "$TMP" ${EXTRA_ARGS:-}
