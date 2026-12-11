#!/bin/bash
#SBATCH --partition=atmos2
#SBATCH --account=ltmurray_lab
#SBATCH --job-name=oco3dl
#SBATCH --nodes=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=4:00:00
#SBATCH --output=slurm_out/oco3dl_%A_%a.out
# OCO-3 per-sounding preprocessor flags, one month per array task (needs Earthdata login in ~/.netrc):
#   PRODUCT=OCO3_L2_IMAPDOAS sbatch --array=0-3%4 scripts/clouds/submit_oco3.sbatch   # MONTHS="2022-01 2022-04 ..."
set -euo pipefail
cd /scratch/scrowel3_lab/geocarb_simulator
read -ra M <<< "${MONTHS:-2022-01 2022-04 2022-07 2022-10}"
MONTH=${M[$SLURM_ARRAY_TASK_ID]}
TMP=${TMPDIR:-/tmp}/oco3dl_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}; mkdir -p "$TMP"; trap 'rm -rf "$TMP"' EXIT
echo "$MONTH ${PRODUCT:-OCO3_L2_ABand} on $(hostname)"
/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python -u scripts/clouds/oco3_aband_soundings.py \
    --month "$MONTH" --short-name "${PRODUCT:-OCO3_L2_ABand}" --threads "$SLURM_CPUS_PER_TASK" --tmp "$TMP" ${EXTRA_ARGS:-}
