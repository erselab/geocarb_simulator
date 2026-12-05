#!/bin/bash
#SBATCH --partition=atmos
#SBATCH --account=ltmurray_lab
#SBATCH --job-name=calexp
#SBATCH --nodes=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=180G
#SBATCH --time=3:00:00
#SBATCH --output=slurm_out/calexp_%A_%a.out
# Instrument-calibration experiments: one array task = one line of slurm_out/calexp_tasks.tsv
# (scripts/make_calibration_experiment_tasks.py). Submit with a concurrency cap so at most 4 tasks
# (hence at most 4 nodes) run at once (TASKS=slurm_out/calexp3_tasks.tsv for experiment 3):   sbatch --array=0-129%4 scripts/submit_calibration_experiments.sbatch
set -euo pipefail
cd /scratch/scrowel3_lab/geocarb_simulator
export PYTHONPATH="/scratch/scrowel3_lab/geocarb_simulator:/scratch/scrowel3_lab/gert"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export GEOCARB_ANCHOR_POOL_MAXTASKS="${MAXTASKS:-15}"
SHM_NAME="/dev/shm/geocarb_L_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}"
trap 'rm -f "${SHM_NAME}"*' EXIT
LINE=$(sed -n "$((SLURM_ARRAY_TASK_ID + 1))p" "${TASKS:-slurm_out/calexp_tasks.tsv}")
LABEL=${LINE%%$'\t'*}; ARGS=${LINE#*$'\t'}
echo "task ${SLURM_ARRAY_TASK_ID}: ${LABEL}"; echo "args: ${ARGS}"
/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python -u scripts/gd_multiband_window.py ${ARGS} --anchor-workers "${SLURM_CPUS_PER_TASK}"
