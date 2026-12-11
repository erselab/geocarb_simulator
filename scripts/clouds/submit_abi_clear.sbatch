#!/bin/bash
#SBATCH --partition=atmos
#SBATCH --account=ltmurray_lab
#SBATCH --job-name=abiclear
#SBATCH --nodes=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=200G
#SBATCH --time=6:00:00
#SBATCH --output=slurm_out/abiclear_%A_%a.out
# Footprint-scale clear-sky statistics from GOES-16 ABI Clear Sky Mask, one month per array task (one node each):
#   sbatch --array=0-3%4 scripts/clouds/submit_abi_clear.sbatch          # MONTHS="2022-01 2022-04 2022-07 2022-10"
set -euo pipefail
cd /scratch/scrowel3_lab/geocarb_simulator
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
read -ra M <<< "${MONTHS:-2022-01 2022-04 2022-07 2022-10}"
MONTH=${M[$SLURM_ARRAY_TASK_ID]}
TMP=${TMPDIR:-/tmp}/abiclear_${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID}; mkdir -p "$TMP"; trap 'rm -rf "$TMP"' EXIT
echo "month $MONTH on $(hostname), tmp $TMP"
curl -sfI https://noaa-goes16.s3.amazonaws.com/ >/dev/null || { echo "no internet access from $(hostname)"; exit 2; }
/gpfs/fs1/home/scrowel3/miniforge3/envs/analysis/bin/python -u scripts/clouds/abi_clear_footprints.py \
    --month "$MONTH" --workers "$SLURM_CPUS_PER_TASK" --tmp "$TMP" --out-dir results/clouds ${EXTRA_ARGS:-}
