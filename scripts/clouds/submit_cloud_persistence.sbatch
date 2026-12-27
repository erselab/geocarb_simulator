#!/bin/bash
#SBATCH --partition=standard
#SBATCH --account=ltmurray_lab
#SBATCH --job-name=cpersist
#SBATCH --nodes=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=24G
#SBATCH --time=4:00:00
#SBATCH --output=slurm_out/cpersist_%A_%a.out
# cloud_persistence.py over the hourly record (array task i = month FIRST + i) or the 10-min sample.
#   STEP=prep FIRST=2022-01 sbatch --array=0-47%8 scripts/clouds/submit_cloud_persistence.sbatch
#   STEP=clim sbatch --array=0 ...          (after all prep tasks)
#   STEP=lags FIRST=2022-01 sbatch --array=0-47%8 ...
#   other variables into another directory: EXTRA_ARGS="--vars p_qf0_1km_ext,p_qf0_all_1x1_c02 --out results/clouds/persistence_1km"
#   10-min: STEP=prep SRC=10min FIRST=2023-01 sbatch --array=0,3,6,9 --mem=48G ...  (then STEP=lags, same)
set -euo pipefail
cd /scratch/scrowel3_lab/geocarb_simulator
PY=/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python
STEP=${STEP:?STEP=prep|clim|lags}
SRC=${SRC:-record}
if [ "$STEP" = clim ]; then
    $PY -u scripts/clouds/cloud_persistence.py clim ${EXTRA_ARGS:-} 2>&1 | grep -v getfattr
else
    MONTH=$(date -d "${FIRST:?}-01 +${SLURM_ARRAY_TASK_ID} month" +%Y-%m)
    $PY -u scripts/clouds/cloud_persistence.py "$STEP" --month "$MONTH" --src "$SRC" ${EXTRA_ARGS:-} 2>&1 | grep -v getfattr
fi
