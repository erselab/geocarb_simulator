#!/bin/bash
#SBATCH --partition=carbon
#SBATCH --account=scrowel3_lab
#SBATCH --job-name=tres
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=3:00:00
#SBATCH --output=slurm_out/tres_%A_%a.out
# Climatology vs latest-image re-targeting by footprint size (cloud_targeting_resolution.py).
#   STEP=prep sbatch --array=0,6 scripts/clouds/submit_targeting_resolution.sbatch   (2023-01, 2023-07)
#   STEP=sim  sbatch --dependency=afterok:<prep> scripts/clouds/submit_targeting_resolution.sbatch
set -euo pipefail
cd /scratch/scrowel3_lab/geocarb_simulator
PY=/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python
if [ "${STEP:?prep|sim}" = prep ]; then
    MONTH=$(date -d "2023-01-01 +${SLURM_ARRAY_TASK_ID} month" +%Y-%m)
    $PY -u scripts/clouds/cloud_targeting_resolution.py prep --month "$MONTH" 2>&1 | grep -v getfattr
else
    $PY -u scripts/clouds/cloud_targeting_resolution.py sim ${EXTRA_ARGS:-} 2>&1 | grep -v getfattr
fi
