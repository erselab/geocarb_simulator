#!/bin/bash
#SBATCH --partition=atmos2
#SBATCH --account=ltmurray_lab
#SBATCH --job-name=oco3lite
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=2:00:00
#SBATCH --output=slurm_out/oco3lite_%A_%a.out
# OCO-3 Lite selection + quality flags, one month per array task (needs Earthdata login in ~/.netrc):
#   sbatch --array=0-11%2 scripts/clouds/submit_oco3_lite.sbatch
set -euo pipefail
cd /scratch/scrowel3_lab/geocarb_simulator
read -ra M <<< "${MONTHS:-2021-12 2022-01 2022-02 2022-03 2022-04 2022-05 2022-06 2022-07 2022-08 2022-09 2022-10 2022-11}"
MONTH=${M[$SLURM_ARRAY_TASK_ID]}
TMP=${TMPDIR:-/tmp}/oco3lite_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}; mkdir -p "$TMP"; trap 'rm -rf "$TMP"' EXIT
echo "$MONTH on $(hostname)"
cd scripts/clouds
/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python -u oco3_lite_soundings.py \
    --month "$MONTH" --threads "$SLURM_CPUS_PER_TASK" --tmp "$TMP" --out-dir ../../results/clouds
